"""Verify the offline NVTX atlas against the production annotation call sites."""

import json
import os
from pathlib import Path
import re
import subprocess
import tempfile
import unittest

from test_etw_reference import ReferenceParser, call_end


ROOT = Path(__file__).resolve().parents[1]
ENGINE = ROOT / "src" / "inference"
STRING = r'"(?:\\.|[^"\\])*"'


def strings(text):
    return [json.loads(value) for value in re.findall(STRING, text)]


def annotations():
    """Resolve literal/conditional labels, snprintf labels and profiling helpers."""
    header = (ENGINE / "profiling.h").read_text(encoding="utf-8")
    templates = strings(header)
    helper_labels = {
        "profiling_tensor_loaded": [next(label for label in templates if label.startswith("tensor.loaded[") and "%s" in label)],
        "profiling_token_begin": [next(label for label in templates if label.startswith("token[") and "%d" in label)],
        "profiling_selected_token": [next(label for label in templates if label.startswith("sampling.selected_token["))],
    }
    gpu_template = next(label for label in templates if label.startswith("tensor.gpu.") and "%s" in label)
    entries = []
    for path in sorted(ENGINE.iterdir()):
        if path.suffix not in (".c", ".cu", ".h") or path.name == "profiling.h":
            continue
        source = path.read_text(encoding="utf-8-sig")
        for match in re.finditer(r"\b(profiling_\w+)\s*\(", source):
            helper = match.group(1)
            if helper == "profiling_end":
                continue
            end = call_end(source, match.start())
            call = source[match.start():end]
            if helper in helper_labels:
                labels = helper_labels[helper]
            elif helper == "profiling_tensor_gpu":
                operation = strings(call)[0]
                direction = "direction=HtoD," if operation == "copy" else ""
                labels = [gpu_template.replace("%s", operation, 1).replace("%sdtype=", direction + "dtype=")]
            elif helper in ("profiling_begin", "profiling_mark"):
                labels = strings(call)
                if not labels:
                    variable = re.search(r"\(\s*(\w+)\s*\)", call).group(1)
                    assignments = list(re.finditer(r"\bsnprintf\(\s*" + variable + r"\s*,", source[:match.start()]))
                    assert assignments, call
                    labels = []
                    boundary = match.start()
                    for assignment in reversed(assignments):
                        assignment_end = call_end(source, assignment.start())
                        if re.search(r"\bprofiling_\w+\s*\(", source[assignment_end:boundary]):
                            break
                        formatted = source[assignment.start():assignment_end]
                        format_match = re.search(r",\s*((?:" + STRING + r"\s*)+),", formatted)
                        label = "".join(strings(format_match.group(1)))
                        if labels and label.split("[")[0] != labels[0].split("[")[0]:
                            break
                        labels.append(label)
                        boundary = assignment.start()
            else:
                raise AssertionError(f"Undocumented profiling helper: {helper}")
            for label in labels:
                entries.append({
                    "label": label, "helper": helper, "path": path.relative_to(ROOT).as_posix(),
                    "line": source.count("\n", 0, match.start()) + 1,
                    "end": source.count("\n", 0, end) + 1,
                })
    return entries


class NvtxReferenceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.page = ReferenceParser()
        cls.page.feed((ROOT / "nvtx.html").read_text(encoding="utf-8"))
        cls.annotations = annotations()

    def test_every_annotation_and_production_call_site_is_documented(self):
        expected = {}
        for entry in self.annotations:
            expected.setdefault(entry["label"], set()).add((entry["path"], entry["line"]))
        self.assertEqual(self.page.events.keys(), expected.keys())
        for label, sites in expected.items():
            with self.subTest(label=label):
                self.assertEqual(set(self.page.events[label]["sites"]), sites)
                properties = {name for name, _ in self.page.events[label]["fields"]}
                self.assertTrue(set(re.findall(r"(?:\[|,)(\w+)=", label)) <= properties)

    def test_navigation_and_complete_source_snapshots_are_offline(self):
        self.assertFalse(self.page.external_assets)
        self.assertEqual(len(self.page.ids), len(set(self.page.ids)))
        for fragment in self.page.fragments:
            self.assertIn(fragment, self.page.ids)
        sources = json.loads(self.page.scripts["source-data"])
        for path, lines in sources.items():
            self.assertEqual(lines, (ROOT / path).read_text(encoding="utf-8-sig").splitlines(), path)
        for path, line in self.page.source_links:
            self.assertIn(path, sources)
            self.assertTrue(1 <= line <= len(sources[path]))

    def test_phase_colors_are_emitted_without_changing_labels_or_range_balance(self):
        with tempfile.TemporaryDirectory(prefix="token-trail-nvtx-colors-") as directory:
            directory = Path(directory)
            include = directory / "nvtx3"
            include.mkdir()
            (include / "nvToolsExt.h").write_text(r'''
#include <stdint.h>
#include <string.h>
#define NVTX_VERSION 3
#define NVTX_EVENT_ATTRIB_STRUCT_SIZE sizeof(nvtxEventAttributes_t)
#define NVTX_COLOR_ARGB 1
#define NVTX_MESSAGE_TYPE_ASCII 1
#define NVTX_PAYLOAD_TYPE_UNSIGNED_INT64 1
typedef struct {
    uint16_t version, size;
    int colorType;
    uint32_t color;
    int messageType;
    union { const char *ascii; } message;
    int payloadType;
    union { uint64_t ullValue; } payload;
} nvtxEventAttributes_t;
static __declspec(thread) nvtxEventAttributes_t captured;
static __declspec(thread) char message[256];
static __declspec(thread) const char *plain;
static __declspec(thread) int depth;
static inline int nvtxRangePushA(const char *label) { plain = label; return ++depth; }
static inline int nvtxRangePushEx(const nvtxEventAttributes_t *event) {
    captured = *event;
    strcpy_s(message, sizeof(message), event->message.ascii);
    captured.message.ascii = message;
    return ++depth;
}
static inline int nvtxRangePop(void) { return --depth; }
static inline void nvtxMarkA(const char *label) { (void)label; }
static inline void nvtxMarkEx(const nvtxEventAttributes_t *event) {
    captured = *event;
    strcpy_s(message, sizeof(message), event->message.ascii);
    captured.message.ascii = message;
}
''', encoding="utf-8")
            source = directory / "colors.c"
            source.write_text(r'''
#include <assert.h>
#include <windows.h>
#include "profiling.h"
void check_child(uint32_t color);
static void check(const char *label, uint32_t color);
static DWORD WINAPI check_thread(void *argument) {
    (void)argument;
    assert(profiling_color_current() == 0);
    check("prefill", 0xFFFFFF00);
    return 0;
}
static void check(const char *label, uint32_t color) {
    profiling_begin(label);
    assert(depth == 1);
    assert(captured.version == NVTX_VERSION);
    assert(captured.size == NVTX_EVENT_ATTRIB_STRUCT_SIZE);
    assert(captured.colorType == NVTX_COLOR_ARGB);
    assert(captured.color == color);
    assert(captured.messageType == NVTX_MESSAGE_TYPE_ASCII);
    assert(strcmp(captured.message.ascii, label) == 0);
    profiling_end();
    assert(depth == 0);
}
int main(void) {
    check("prefill", 0xFFFFFF00);
    check("model.load", 0xFF0000FF);
    const uint64_t shape[] = {151936, 1024};
    profiling_begin("model.load");
    profiling_tensor_loaded("model.embed_tokens.weight", 2, shape, "FP32");
    assert(depth == 2 && captured.color == 0xFF0000FF);
    assert(strncmp(captured.message.ascii, "tensor.loaded[", 14) == 0);
    profiling_tensor_gpu("allocated", "model.embed_tokens.weight", 4096, true, "FP32");
    assert(depth == 2 && captured.colorType == NVTX_COLOR_ARGB && captured.color == 0xFF0000FF);
    assert(captured.payloadType == NVTX_PAYLOAD_TYPE_UNSIGNED_INT64 && captured.payload.ullValue == 4096);
    profiling_tensor_gpu("copy", "model.embed_tokens.weight", 4096, false, "FP32");
    assert(depth == 3 && captured.color == 0xFF0000FF);
    assert(strcmp(captured.message.ascii,
        "tensor.gpu.copy[name=model.embed_tokens.weight,direction=HtoD,dtype=FP32,bytes=4096]") == 0);
    profiling_end();
    profiling_end();
    profiling_end();
    assert(depth == 0);
    for (int index = 0; index < 3; ++index) {
        profiling_token_begin(index);
        assert(depth == 1 && captured.color == 0xFFFF0000);
        char expected[32];
        snprintf(expected, sizeof(expected), "token[%d]", index);
        assert(strcmp(captured.message.ascii, expected) == 0);
        profiling_end();
    }
    check("sampling", 0xFF00FF00);
    profiling_begin("uncolored");
    assert(depth == 1 && strcmp(plain, "uncolored") == 0);
    profiling_end();
    assert(depth == 0);
    profiling_begin("generation[thinking=true]");
    assert(captured.color == 0xFFFF0000);
    profiling_begin("thinking-tokens");
    assert(captured.color == 0xFFFFA500);
    check_child(0xFFFFA500);
    profiling_token_begin(0);
    profiling_begin("prefill");
    check_child(0xFFFFFF00);
    profiling_mark("kv.prefix[previous=0,reused=0,new=5]");
    assert(captured.color == 0xFFFFFF00);
    HANDLE thread = CreateThread(NULL, 0, check_thread, NULL, 0, NULL);
    assert(thread != NULL);
    assert(WaitForSingleObject(thread, INFINITE) == WAIT_OBJECT_0);
    CloseHandle(thread);
    assert(profiling_color_current() == 0xFFFFFF00);
    profiling_end();
    check_child(0xFFFF0000);
    profiling_begin("sampling");
    assert(captured.color == 0xFF00FF00);
    check_child(0xFF00FF00);
    profiling_selected_token(42);
    assert(captured.color == 0xFF00FF00 && captured.payload.ullValue == 42);
    profiling_end();
    assert(profiling_color_current() == 0xFFFF0000);
    profiling_end();
    assert(profiling_color_current() == 0xFFFFA500);
    profiling_mark("thinking.stop");
    assert(captured.color == 0xFFFFA500);
    profiling_end();
    assert(profiling_color_current() == 0xFFFF0000);
    profiling_begin("non-thinking-tokens");
    assert(captured.color == 0xFF00FFFF);
    check_child(0xFF00FFFF);
    profiling_token_begin(1);
    assert(captured.color == 0xFFFF0000);
    profiling_end();
    assert(profiling_color_current() == 0xFF00FFFF);
    profiling_mark("answer.token");
    assert(captured.color == 0xFF00FFFF);
    profiling_end();
    assert(profiling_color_current() == 0xFFFF0000);
    profiling_mark("generation.failed");
    assert(captured.color == 0xFFFF0000);
    profiling_end();
    assert(profiling_color_current() == 0 && depth == 0);
    return 0;
}
''', encoding="utf-8")
            child = directory / "child.c"
            child.write_text(r'''
#include <assert.h>
#include "profiling.h"
void check_child(uint32_t color) {
    assert(profiling_color_current() == color);
    profiling_begin("kernels execution");
    assert(captured.color == 0xFF800080 && strcmp(captured.message.ascii, "kernels execution") == 0);
    profiling_begin("kernel:rms_norm");
    assert(captured.colorType == NVTX_COLOR_ARGB && captured.color == 0xFF800080);
    assert(strcmp(captured.message.ascii, "kernel:rms_norm") == 0);
    profiling_mark("child.mark");
    assert(captured.color == 0xFF800080 && strcmp(captured.message.ascii, "child.mark") == 0);
    profiling_end();
    profiling_end();
    assert(profiling_color_current() == color);
}
''', encoding="utf-8")
            installer = Path(os.environ["ProgramFiles(x86)"]) / "Microsoft Visual Studio" / "Installer" / "vswhere.exe"
            installation = subprocess.check_output([
                str(installer), "-latest", "-products", "*",
                "-requires", "Microsoft.VisualStudio.Component.VC.Tools.x86.x64",
                "-property", "installationPath",
            ], text=True).strip()
            setup = Path(installation) / "VC" / "Auxiliary" / "Build" / "vcvars64.bat"
            command = ["cl", "/nologo", "/std:c17", "/W4", "/WX",
                       f"/I{directory}", f"/I{ENGINE}", str(source), str(child), "profiling.obj", "/Fe:colors.exe"]
            state_command = ["cl", "/nologo", "/std:c++17", "/EHsc", "/W4", "/WX", "/c",
                             f"/I{directory}", f"/I{ENGINE}", str(ENGINE / "profiling.cpp"), "/Fo:profiling.obj"]
            build = subprocess.run(
                f'"{os.environ["ComSpec"]}" /d /s /c '
                f'"call "{setup}" >nul && {subprocess.list2cmdline(state_command)} && {subprocess.list2cmdline(command)}"',
                cwd=directory, capture_output=True, text=True)
            self.assertEqual(build.returncode, 0, build.stdout + build.stderr)
            subprocess.run([str(directory / "colors.exe")], check=True, cwd=directory)


if __name__ == "__main__":
    unittest.main()
