"""Verify the offline NVTX atlas against the production annotation call sites."""

import json
from pathlib import Path
import re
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
        "profiling_tensor_loaded": [next(label for label in templates if label.startswith("tensor.loaded["))],
        "profiling_token_begin": [next(label for label in templates if label.startswith("token["))],
        "profiling_selected_token": [next(label for label in templates if label.startswith("sampling.selected_token["))],
    }
    gpu_template = next(label for label in templates if label.startswith("tensor.gpu."))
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


if __name__ == "__main__":
    unittest.main()
