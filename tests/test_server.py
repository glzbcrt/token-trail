"""Server-only checks through Token Trail's real loopback HTTP interface."""

import argparse
import contextlib
from datetime import datetime, timezone
import http.client
import json
import math
import os
import queue
import re
import signal
import socket
import struct
import subprocess
import sys
import tempfile
import threading
import time
import unittest
import uuid
import xml.etree.ElementTree as ET
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
ETW_ENABLED = False
BF16_ENABLED = False


@contextlib.contextmanager
def etw_capture(keyword="0x6", include_correlation=False):
    with tempfile.TemporaryDirectory(prefix="token-trail-etw-") as directory:
        directory = Path(directory)
        name = f"TokenTrailTests-{uuid.uuid4().hex}"
        start = subprocess.run([
            "logman", "start", name, "-p", "{0960522d-9e8e-42e7-83ba-55c2fbda2aba}",
            keyword, "5", "-bs", "64", "-o", str(directory / "capture.etl"), "-ets",
        ], capture_output=True, text=True)
        if start.returncode:
            raise RuntimeError(f"Cannot start ETW capture (authorized controller required): {start.stdout}")
        events = []
        try:
            yield events
        finally:
            subprocess.run(["logman", "stop", name, "-ets"], check=True, capture_output=True)
            events.extend(etw_events(directory, include_correlation))


def etw_events(directory, include_correlation=False):
    subprocess.run([
        "tracerpt", str(directory / "capture.etl"), "-of", "XML", "-y",
        "-o", str(directory / "events.xml"), "-summary", str(directory / "summary.xml"),
        "-report", str(directory / "report.xml"),
    ], check=True, capture_output=True)
    ns = {"e": "http://schemas.microsoft.com/win/2004/08/events/event"}
    events = []
    for event in ET.parse(directory / "events.xml").getroot():
        provider = event.find("e:System/e:Provider", ns)
        if provider is None or provider.get("Name") != "TokenTrail.Engine":
            continue
        activity = event.find("e:System/e:Correlation", ns).get("ActivityID")
        name = event.findtext("e:RenderingInfo/e:Task", namespaces=ns)
        fields = {
            field.get("Name"): (field.text or "").strip()
            for field in event.findall("e:EventData/e:Data", ns)
        }
        if include_correlation:
            fields["_RelatedActivityID"] = event.find("e:System/e:Correlation", ns).get("RelatedActivityID", "")
        events.append((activity, name, fields))
    return events


@contextlib.contextmanager
def running_server(output=None, context_size=None, process_ids=None, bf16=None):
    with tempfile.TemporaryFile(mode="w+t", encoding="utf-8") as errors:
        command = [str(SERVER), "--model-dir", str(MODEL_DIRECTORY), "--port", "0"]
        if context_size is not None:
            command.extend(["--context-size", str(context_size)])
        if (BF16_ENABLED if bf16 is None else bf16):
            command.append("--bf16")
        process = subprocess.Popen(
            command,
            stdout=subprocess.PIPE, stderr=errors, text=True, encoding="utf-8",
            creationflags=subprocess.CREATE_NEW_PROCESS_GROUP,
        )
        if process_ids is not None:
            process_ids.append(process.pid)
        try:
            lines = queue.Queue()
            def read_output():
                for line in process.stdout:
                    if output is not None:
                        output.append(line)
                    lines.put(line)
                lines.put("")

            reader = threading.Thread(target=read_output, daemon=True)
            reader.start()
            deadline = time.monotonic() + 180
            while True:
                line = lines.get(timeout=max(0, deadline - time.monotonic()))
                if not line:
                    errors.seek(0)
                    raise AssertionError(f"Server failed before readiness: {errors.read()}")
                if match := re.fullmatch(r"Listening on http://127\.0\.0\.1:(\d+)\n", line):
                    port = int(match[1])
                    break
            assert 0 < port <= 65535
            yield port
            if process.poll() is None:
                process.send_signal(signal.CTRL_BREAK_EVENT)
            assert process.wait(timeout=60) == 0
            reader.join(timeout=5)
            errors.seek(0)
            assert errors.read() == ""
        finally:
            if process.poll() is None:
                process.kill()
                process.wait()
            process.stdout.close()


def http_request(port, method, path, body=None):
    connection = http.client.HTTPConnection("127.0.0.1", port, timeout=90)
    try:
        headers = {"Content-Type": "application/json"} if body is not None else {}
        connection.request(method, path, body, headers)
        response = connection.getresponse()
        return response.status, json.loads(response.read())
    finally:
        connection.close()


def start_chat(port, request, path="/v1/chat/completions"):
    body = json.dumps(request).encode("utf-8")
    owner = socket.create_connection(("127.0.0.1", port), timeout=75)
    try:
        owner.sendall((
            f"POST {path} HTTP/1.1\r\nHost: localhost\r\n"
            "Content-Type: application/json\r\nExpect: 100-continue\r\n"
            f"Content-Length: {len(body)}\r\n\r\n"
        ).encode("ascii"))
        with owner.makefile("rb") as acknowledgement:
            assert acknowledgement.readline() == b"HTTP/1.1 100 Continue\r\n"
            assert acknowledgement.readline() == b"\r\n"
        owner.sendall(body)
        return owner
    except BaseException:
        owner.close()
        raise


class ServerArgumentsTests(unittest.TestCase):
    def test_missing_gpu_fails_before_loading_model_assets(self):
        process = subprocess.run(
            [str(SERVER), "--model-dir", str(ROOT / "nonexistent-gpu-check-model"), "--port", "0"],
            env={**os.environ, "CUDA_VISIBLE_DEVICES": "-1"},
            capture_output=True, text=True, timeout=30,
        )
        self.assertNotEqual(process.returncode, 0)
        self.assertIn("GPU compatibility check failed", process.stderr)
        self.assertIn("no CPU fallback", process.stderr)
        self.assertNotIn("Listening on", process.stdout)
        self.assertNotIn("GPU check passed", process.stdout)

    def test_default_gpu_workload_budget_matches_monitor_advisory(self):
        with tempfile.TemporaryDirectory(prefix="token-trail-empty-model-") as directory:
            for arguments, budget in (([], "FP32 workload budget 3.19 GiB."),
                                      (["--bf16"], "BF16 workload budget 1.75 GiB.")):
                with self.subTest(arguments=arguments):
                    process = subprocess.run(
                        [str(SERVER), "--model-dir", directory, "--port", "0", *arguments],
                        capture_output=True, text=True, timeout=30,
                    )
                    self.assertNotEqual(process.returncode, 0)
                    self.assertIn("GPU check passed:", process.stdout)
                    self.assertIn(budget, process.stdout)
                    self.assertNotIn("Listening on", process.stdout)

    def test_insufficient_gpu_memory_rejects_workload_before_loading_assets(self):
        process = subprocess.run(
            [str(SERVER), "--model-dir", str(ROOT / "nonexistent-gpu-check-model"),
             "--context-size", "40960", "--port", "0"],
            capture_output=True, text=True, timeout=30,
        )
        if "GPU check passed:" in process.stdout:
            self.skipTest("This GPU has enough free memory even for the maximum context.")
        self.assertNotEqual(process.returncode, 0)
        self.assertIn("GPU compatibility check failed", process.stderr)
        self.assertIn("GiB free", process.stderr)
        self.assertIn("--context-size 40960", process.stderr)
        self.assertIn("Close other GPU applications", process.stderr)
        self.assertNotIn("Listening on", process.stdout)

    def test_bf16_flag_is_optional_standalone_and_order_independent(self):
        with tempfile.TemporaryDirectory(prefix="token-trail-empty-model-") as directory:
            for arguments in (
                ["--bf16", "--model-dir", directory],
                ["--model-dir", directory, "--bf16"],
                ["--port", "0", "--bf16", "--context-size", "128", "--model-dir", directory],
            ):
                with self.subTest(arguments=arguments):
                    process = subprocess.run([str(SERVER), *arguments], capture_output=True, text=True, timeout=15)
                    self.assertNotEqual(process.returncode, 0)
                    self.assertNotIn("Invalid server arguments", process.stderr)
                    self.assertIn("Execution precision: BF16 storage, FP32 accumulation/softmax/logits.", process.stdout)
            for arguments in (
                ["--bf16", "--bf16"], ["--bf16", "true"],
                ["--context-size", "--bf16"], ["--port", "--bf16"],
            ):
                with self.subTest(arguments=arguments):
                    process = subprocess.run(
                        [str(SERVER), "--model-dir", directory, *arguments],
                        capture_output=True, text=True, timeout=15,
                    )
                    self.assertNotEqual(process.returncode, 0)
                    self.assertIn("Invalid server arguments", process.stderr)

    def test_context_size_arguments_are_validated_before_loading(self):
        with tempfile.TemporaryDirectory(prefix="token-trail-empty-model-") as directory:
            for arguments in (
                ["--context-size"],
                *[["--context-size", value] for value in
                  ("0", "-1", "+2048", " 2048", "1.5", "1e3", "", "40961", "99999999999999999999")],
                ["--context-size", "2048", "--context-size", "1024"],
                ["--unknown", "2048"],
            ):
                with self.subTest(arguments=arguments):
                    process = subprocess.run(
                        [str(SERVER), "--model-dir", directory, *arguments],
                        capture_output=True, text=True, timeout=15,
                    )
                    self.assertNotEqual(process.returncode, 0)
                    self.assertIn("Invalid server arguments", process.stderr)
            for capacity in (1, 2048, 40960):
                with self.subTest(capacity=capacity):
                    process = subprocess.run([
                        str(SERVER), "--context-size", str(capacity), "--port", "0",
                        "--model-dir", directory,
                    ], capture_output=True, text=True, timeout=15)
                    self.assertNotEqual(process.returncode, 0)
                    self.assertNotIn("Invalid server arguments", process.stderr)
                    self.assertIn(f"Context size: {capacity} tokens", process.stdout)


class MixedPrecisionTests(unittest.TestCase):
    def test_bf16_preserves_close_logits_and_embeddings_with_native_cache_storage(self):
        results = []
        texts = ["Reply with only the word OK.", "The capital of France is", "Explain why the sky is blue."]
        for bf16 in (False, True):
            with running_server(context_size=128, bf16=bf16) as port:
                def post(path, body):
                    status, report = http_request(port, "POST", path, json.dumps(body))
                    self.assertEqual(status, 200, report)
                    return report

                vectors, logits = [], []
                for text in texts:
                    embedding = post("/v1/embeddings", {"input": text})
                    vectors.append(embedding["data"][0]["embedding"])
                    request = {"messages": [{"role": "user", "content": text}],
                               "max_tokens": 3, "temperature": 0, "seed": 7}
                    report = post("/v1/chat/logits", request)
                    logits.append({entry["token_id"]: entry["logit_raw_value"]
                                   for entry in report["response"]["tokens"][0]["logits"]})
                cache = post("/v1/chat/kv-cache", {
                    **request, "inspection": {"layers": [27, 0], "kv_heads": [7, 0]},
                })["cache"]
                self.assertEqual(cache["dtype"], "FP32")
                values = [value for snapshot in cache["snapshots"]
                          for kind in ("keys", "values") for value in snapshot[kind]]
                self.assertTrue(all(math.isfinite(value) for value in values))
                native_bf16 = [struct.unpack("<I", struct.pack("<f", value))[0] & 0xFFFF == 0
                               for value in values]
                self.assertEqual(all(native_bf16), bf16)
                if bf16:
                    self.assertTrue(any(struct.unpack("<I", struct.pack("<f", value))[0] & 0xFFFF
                                        for row in logits for value in row.values()),
                                    "Vocabulary logits must retain FP32 precision.")
                results.append((vectors, logits))
        for index, text in enumerate(texts):
            with self.subTest(text=text):
                first, second = results[0][0][index], results[1][0][index]
                self.assertGreater(math.fsum(a * b for a, b in zip(first, second)), 0.99)
                first, second = results[0][1][index], results[1][1][index]
                common = first.keys() & second.keys()
                self.assertGreaterEqual(len(common), 15)
                self.assertLess(max(abs(first[token] - second[token]) for token in common), 1.0)

    def test_bf16_chunked_cache_export_preserves_selected_axis_order(self):
        with running_server(context_size=1536, bf16=True) as port:
            request = {"messages": [{"role": "user", "content": " hi" * 1200}],
                       "max_tokens": 1, "temperature": 0, "seed": 7,
                       "inspection": {"layers": [27, 0], "kv_heads": [7, 0], "capture": "prefill"}}
            status, multiple = http_request(port, "POST", "/v1/chat/kv-cache", json.dumps(request))
            self.assertEqual(status, 200, multiple)
            request["inspection"] = {"layers": [0], "kv_heads": [0], "capture": "prefill"}
            status, single = http_request(port, "POST", "/v1/chat/kv-cache", json.dumps(request))
            self.assertEqual(status, 200, single)
            packed, = multiple["cache"]["snapshots"]
            selected, = single["cache"]["snapshots"]
            self.assertGreater(packed["token_count"], 151936 // 128)
            self.assertEqual(packed["token_count"], selected["token_count"])
            for kind in ("keys", "values"):
                expected = [value for token in range(packed["token_count"])
                            for value in packed[kind][(token * 4 + 3) * 128:(token * 4 + 4) * 128]]
                self.assertEqual(selected[kind], expected)
                self.assertTrue(all(math.isfinite(value) for value in selected[kind]))
                self.assertTrue(any(value != 0 for value in selected[kind][-128:]))


class ContextSizeTests(unittest.TestCase):
    def test_default_and_smaller_context_enforce_combined_budgets(self):
        base = {
            "messages": [{"role": "user", "content": "Reply OK."}],
            "max_tokens": 1, "temperature": 0, "seed": 7,
        }
        for configured in (None, 128):
            capacity = 2048 if configured is None else configured
            output = []
            with self.subTest(capacity=capacity), running_server(output, configured) as port:
                status, initial = http_request(port, "POST", "/v1/chat/completions", json.dumps(base))
                self.assertEqual(status, 200, initial)
                self.assertIn(f"Context size: {capacity} tokens", "".join(output))
                available = capacity - initial["usage"]["prompt_tokens"]
                for path in ("/v1/chat/completions", "/v1/chat/logits", "/v1/chat/kv-cache"):
                    boundary = {**base, "max_tokens": available, "max_reasoning_tokens": capacity}
                    status, report = http_request(port, "POST", path, json.dumps(boundary))
                    self.assertEqual(status, 200, report)
                    for invalid, combined in (
                        ({**boundary, "max_tokens": available + 1}, True),
                        ({**base, "max_tokens": capacity + 1}, False),
                        ({**base, "enable_thinking": True, "max_reasoning_tokens": capacity + 1}, False),
                    ):
                        status, report = http_request(port, "POST", path, json.dumps(invalid))
                        self.assertEqual(status, 400, report)
                        if combined:
                            self.assertIn(f"exceeds {capacity}", report["error"]["message"])

    def test_larger_context_accepts_larger_budgets_and_actual_prefill(self):
        with running_server(context_size=2304) as port:
            request = {
                "messages": [{"role": "user", "content": "Reply OK."}],
                "max_tokens": 2200, "max_reasoning_tokens": 2200,
                "temperature": 0, "seed": 7,
            }
            for path in ("/v1/chat/completions", "/v1/chat/logits", "/v1/chat/kv-cache"):
                status, report = http_request(port, "POST", path, json.dumps(request))
                self.assertEqual(status, 200, report)
            request["messages"][0]["content"] = "x " * 2050
            request["max_tokens"] = 1
            status, report = http_request(port, "POST", "/v1/chat/completions", json.dumps(request))
            self.assertEqual(status, 200, report)
            self.assertGreater(report["usage"]["prompt_tokens"], 2048)
            self.assertLessEqual(report["usage"]["total_tokens"], 2304)


class ServerOutputTests(unittest.TestCase):
    def test_http_threads_have_main_and_worker_windows_thread_names(self):
        import ctypes
        from ctypes import wintypes

        class ThreadEntry(ctypes.Structure):
            _fields_ = [
                ("size", wintypes.DWORD), ("usage", wintypes.DWORD),
                ("thread_id", wintypes.DWORD), ("process_id", wintypes.DWORD),
                ("base_priority", wintypes.LONG), ("delta_priority", wintypes.LONG),
                ("flags", wintypes.DWORD),
            ]

        kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel.CreateToolhelp32Snapshot.argtypes = [wintypes.DWORD, wintypes.DWORD]
        kernel.CreateToolhelp32Snapshot.restype = wintypes.HANDLE
        kernel.Thread32First.argtypes = kernel.Thread32Next.argtypes = [
            wintypes.HANDLE, ctypes.POINTER(ThreadEntry)]
        kernel.Thread32First.restype = kernel.Thread32Next.restype = wintypes.BOOL
        kernel.OpenThread.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
        kernel.OpenThread.restype = wintypes.HANDLE
        kernel.GetThreadDescription.argtypes = [wintypes.HANDLE, ctypes.POINTER(ctypes.c_void_p)]
        kernel.GetThreadDescription.restype = wintypes.LONG
        kernel.LocalFree.argtypes = [ctypes.c_void_p]
        kernel.LocalFree.restype = ctypes.c_void_p
        kernel.CloseHandle.argtypes = [wintypes.HANDLE]
        kernel.CloseHandle.restype = wintypes.BOOL

        def thread_names(pid):
            names = {}
            snapshot = kernel.CreateToolhelp32Snapshot(0x4, 0)
            self.assertNotEqual(snapshot, ctypes.c_void_p(-1).value)
            try:
                entry = ThreadEntry()
                entry.size = ctypes.sizeof(entry)
                found = kernel.Thread32First(snapshot, ctypes.byref(entry))
                while found:
                    if entry.process_id == pid:
                        thread = kernel.OpenThread(0x800, False, entry.thread_id)
                        self.assertTrue(thread, ctypes.get_last_error())
                        description = ctypes.c_void_p()
                        try:
                            self.assertGreaterEqual(kernel.GetThreadDescription(thread, ctypes.byref(description)), 0)
                            name = ctypes.wstring_at(description) if description.value else ""
                            names[entry.thread_id] = name
                        finally:
                            if description.value:
                                kernel.LocalFree(description)
                            kernel.CloseHandle(thread)
                    found = kernel.Thread32Next(snapshot, ctypes.byref(entry))
            finally:
                kernel.CloseHandle(snapshot)
            return names

        pids = []
        with running_server(process_ids=pids) as port:
            deadline = time.monotonic() + 5
            while time.monotonic() < deadline:
                names = thread_names(pids[0])
                if sum(name.startswith("worker") for name in names.values()) == 8 and "main" in names.values():
                    break
                time.sleep(0.05)
            workers = {thread_id: name for thread_id, name in names.items() if name.startswith("worker")}
            self.assertEqual(len(workers), 8, names)
            self.assertEqual(list(names.values()).count("main"), 1, names)
            for thread_id, name in workers.items():
                self.assertEqual(name, f"worker-{thread_id}")
            self.assertEqual(http_request(port, "GET", "/health")[0], 200)

    def test_startup_and_request_timing_output(self):
        output = []
        started = datetime.now(timezone.utc)
        with running_server(output) as port:
            ready = "Model loaded successfully. Ready to accept requests.\n"
            self.assertEqual(1, output.count(ready))
            self.assertLess(output.index(ready), output.index(f"Listening on http://127.0.0.1:{port}\n"))
            requests = [
                ("GET", "/health", None, 200),
                ("GET", "/missing", None, 404),
                ("GET", "/v1/chat/completions", None, 405),
                ("POST", "/v1/chat/logits", "{}", 400),
                ("POST", "/v1/chat/completions", json.dumps({
                    "messages": [{"role": "user", "content": "Reply OK."}],
                    "max_tokens": 1, "seed": 7,
                }), 200),
                ("POST", "/v1/embeddings", '{"input":"Hello."}', 200),
                ("POST", "/v1/score", '{"input":"Hello."}', 200),
            ]
            for method, path, body, expected in requests:
                self.assertEqual(http_request(port, method, path, body)[0], expected)
        finished = datetime.now(timezone.utc)
        startup = "".join(output)
        self.assertNotIn('{"status":"ready"', startup)
        self.assertTrue(startup.startswith("\nToken Trail - Inference Server\n"))
        self.assertEqual(1, startup.count("Token Trail - Inference Server"))
        self.assertNotIn("Welcome to", startup)
        self.assertNotIn("#####", startup)
        self.assertNotIn("[o]----[o]", startup)
        self.assertNotIn("\x1b", startup)
        self.assertIn("An educational language model inference server", startup)
        self.assertIn(f"Listening on http://127.0.0.1:{port}", startup)
        for method, path in (
            ("GET", "/health"), ("POST", "/v1/chat/completions"),
            ("POST", "/v1/chat/logits"), ("POST", "/v1/chat/kv-cache"),
            ("POST", "/v1/embeddings"), ("POST", "/v1/score"),
        ):
            self.assertRegex(startup, rf"{method}\s+{re.escape(path)}\s")
        logs = [
            match.groups() for line in output
            if (match := re.fullmatch(
                r"(\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}\.\d{3}Z) "
                r"(\S+) (\S+) (\d+\.\d{3}) ms\n", line,
            ))
        ]
        self.assertCountEqual(
            [(method, path) for _, method, path, _ in logs],
            [(method, path) for method, path, _, _ in requests],
        )
        for timestamp, _, _, duration in logs:
            self.assertLessEqual(started, datetime.fromisoformat(timestamp))
            self.assertLessEqual(datetime.fromisoformat(timestamp), finished)
            self.assertTrue(math.isfinite(float(duration)))
        self.assertGreater(float(logs[-1][3]), 0)
        self.assertNotIn("\x1b[", "".join(output))


class EtwTests(unittest.TestCase):
    def test_prefix_cache_reuses_identical_partial_and_cross_head_requests(self):
        if not ETW_ENABLED:
            self.skipTest("Use --etw with permission to control ETW sessions.")
        reports = []
        with running_server() as port:
            with etw_capture("0x3E", include_correlation=True) as events:
                body = {
                    "messages": [{"role": "user", "content": "Reply with only the word OK."}],
                    "max_tokens": 3, "temperature": 0, "seed": 7,
                }
                for request in (body, body, {**body, "seed": 42, "max_tokens": 1}):
                    status, report = http_request(port, "POST", "/v1/chat/logits", json.dumps(request))
                    self.assertEqual(status, 200, report)
                    reports.append(report)
                prompt = reports[0]["debug"]["raw_model_input"]
                for path, text in (
                    ("/v1/embeddings", prompt), ("/v1/score", prompt),
                    ("/v1/embeddings", "Zebra"),
                    ("/v1/embeddings", "Alpha beta gamma delta"),
                    ("/v1/embeddings", "Alpha beta gamma delta"),
                    ("/v1/score", "Alpha beta"),
                    ("/v1/embeddings", "Alpha beta changed"),
                    ("/v1/embeddings", "Zebra"),
                    ("/v1/embeddings", "Alpha beta changed"),
                ):
                    status, report = http_request(port, "POST", path, json.dumps({"input": text}))
                    self.assertEqual(status, 200, report)
                    reports.append(report)
        self.assertEqual(reports[0], reports[1])
        self.assertEqual(reports[3]["head"]["source_l2_norm"], reports[4]["head"]["source_l2_norm"])
        self.assertEqual(reports[6], reports[7])
        self.assertEqual(reports[9], reports[11])
        starts = [(activity, fields) for activity, name, fields in events
                  if name in ("GenerationStart", "TextHeadStart")]
        self.assertEqual(len(starts), len(reports))
        previous = []
        matches = []
        for index, (activity, start) in enumerate(starts):
            grouped = [(name, fields) for event_activity, name, fields in events if event_activity == activity]
            prefix, = [fields for name, fields in grouped if name == "KvCachePrefixReuse"]
            stop, = [fields for name, fields in grouped if name in ("GenerationStop", "TextHeadStop")]
            prompt_ids = {int(fields["Position"]): int(fields["TokenId"]) for name, fields in grouped
                          if name == "KvCachePromptTokenText"}
            count = int(prefix["PromptTokens"])
            self.assertEqual(sorted(prompt_ids), list(range(count)))
            current = [prompt_ids[position] for position in range(count)]
            reused = 0
            while reused < min(len(previous), count) and previous[reused] == current[reused]:
                reused += 1
            expected_match = "miss" if reused == 0 else "full" if reused == count else "partial"
            matches.append(expected_match)
            self.assertEqual(int(prefix["ReusedTokens"]), reused, f"Request {index}")
            self.assertEqual(int(prefix["PreviousCacheTokens"]), len(previous))
            self.assertEqual(int(prefix["ComputedTokens"]), count - reused)
            self.assertEqual(int(prefix["DiscardedTokens"]), len(previous) - reused)
            self.assertEqual(prefix["Match"], expected_match)
            self.assertEqual(prefix["FinalHiddenReused"], "true" if reused == count else "false")
            self.assertEqual(int(stop["PrefixReusedTokens"]), reused)
            added = [fields for name, fields in grouped if name == "KvCacheEntryAdded"]
            self.assertEqual([int(entry["Position"]) for entry in added],
                             list(range(reused, int(stop["CacheTokens"]))))
            self.assertEqual(sum(entry["Origin"] == "prompt" for entry in added), count - reused)
            self.assertEqual(prefix["_RelatedActivityID"], start["_RelatedActivityID"])
            prefill, = [fields for name, fields in grouped if name in ("PrefillStop", "TextHeadPrefillStop")]
            self.assertEqual(int(prefill["ComputedTokens"]), count - reused)
            self.assertEqual(int(prefill["ReusedTokens"]), reused)
            for name, fields in grouped:
                if name == "KvCacheUsed":
                    self.assertEqual(int(fields["CrossRequestReusedTokens"]), reused)
                    self.assertEqual(fields["CrossRequestReuse"], "true" if reused else "false")
                    if int(fields["QueryPosition"]) < count:
                        self.assertEqual(fields["Phase"], "prefill")
                if name == "KvCacheEntryAdded" and fields["Origin"] == "generated":
                    current.append(int(fields["TokenId"]))
            previous = current
        self.assertEqual(matches, [
            "miss", "full", "full", "full", "full", "miss",
            "miss", "full", "full", "partial", "miss", "miss",
        ])

    def test_cache_events_match_committed_generation_and_head_context(self):
        if not ETW_ENABLED:
            self.skipTest("Use --etw with permission to control ETW sessions.")
        reports = []
        with running_server() as port:
            with etw_capture("0x3E", include_correlation=True) as events:
                body = json.dumps({
                    "messages": [{"role": "user", "content": "Repeat cafe\u0301 \U0001f30d."}],
                    "max_tokens": 3, "temperature": 0, "seed": 7,
                })
                status, generation = http_request(port, "POST", "/v1/chat/logits", body)
                self.assertEqual(status, 200, generation)
                for path in ("/v1/embeddings", "/v1/score"):
                    status, report = http_request(port, "POST", path,
                                                  json.dumps({"input": "cafe\u0301\x00\U0001f30d"}))
                    self.assertEqual(status, 200, report)
                    reports.append(report)
        starts = [(activity, fields) for activity, name, fields in events
                  if name in ("GenerationStart", "TextHeadStart")]
        self.assertEqual(len(starts), 3)
        for request_index, (activity, start) in enumerate(starts):
            self.assertEqual(start["ExecutionDtype"], "BF16" if BF16_ENABLED else "FP32")
            grouped = [(name, fields) for event_activity, name, fields in events if event_activity == activity]
            entries = [fields for name, fields in grouped if name == "KvCacheEntryAdded"]
            uses = [fields for name, fields in grouped if name == "KvCacheUsed"]
            prompt_count = int(start["PromptTokens"] if request_index == 0 else start["InputTokens"])
            stop, = [fields for name, fields in grouped if name in ("GenerationStop", "TextHeadStop")]
            prefix, = [fields for name, fields in grouped if name == "KvCachePrefixReuse"]
            reused = int(prefix["ReusedTokens"])
            count = int(stop["CacheTokens"])
            self.assertEqual([int(entry["Position"]) for entry in entries], list(range(reused, count)))
            self.assertEqual([int(use["QueryPosition"]) for use in uses], list(range(reused, count)))
            if request_index == 0:
                self.assertEqual(count, prompt_count + generation["usage"]["completion_tokens"] - 1)
            else:
                self.assertEqual(count, reports[request_index - 1]["usage"]["prompt_tokens"])
            for position, (entry, use) in enumerate(zip(entries, uses), start=reused):
                self.assertEqual(entry["TokenId"], use["QueryTokenId"])
                self.assertEqual(entry["_RelatedActivityID"], start["_RelatedActivityID"])
                self.assertEqual(entry["Origin"], "prompt" if position < prompt_count else "generated")
                entry_bytes = 114688 if BF16_ENABLED else 229376
                self.assertEqual(entry["Dtype"], "BF16" if BF16_ENABLED else "FP32")
                self.assertEqual(int(entry["EntryBytes"]), entry_bytes)
                self.assertEqual(int(entry["Layers"]), 28)
                self.assertEqual(int(use["TokenCount"]), position + 1)
                self.assertEqual(int(use["PromptTokenCount"]), min(position + 1, prompt_count))
                self.assertEqual(int(use["GeneratedTokenCount"]), max(0, position + 1 - prompt_count))
                self.assertEqual(int(use["ReusedPrefixTokens"]), reused if position < prompt_count else position)
                self.assertEqual(int(use["ReusedPromptTokens"]), reused if position < prompt_count else prompt_count)
                self.assertEqual(int(use["CrossRequestReusedTokens"]), reused)
                self.assertEqual(int(use["VisibleKvBytes"]), (position + 1) * entry_bytes)
                self.assertEqual(use["CrossRequestReuse"], "true" if reused else "false")
            added = {int(entry["Position"]): entry for entry in entries}
            def token_bytes(name):
                chunks = sorted((fields for event_name, fields in grouped if event_name == name),
                                key=lambda fields: (int(fields["Position"]), int(fields["Offset"])))
                for fields in chunks:
                    position = int(fields["Position"])
                    if position in added:
                        self.assertEqual(fields["TokenId"], added[position]["TokenId"])
                    else:
                        self.assertLess(position, reused)
                    self.assertEqual(fields["Truncated"], "false")
                return b"".join(bytes.fromhex(fields["Bytes"].removeprefix("0x")) for fields in chunks)
            import unicodedata
            expected = generation["debug"]["raw_model_input"] if request_index == 0 else "cafe\u0301\x00\U0001f30d"
            self.assertEqual(token_bytes("KvCachePromptTokenText"),
                             unicodedata.normalize("NFC", expected).encode("utf-8"))
            generated = token_bytes("KvCacheGeneratedTokenText")
            if request_index == 0:
                selected = [fields for name, fields in grouped if name == "TokenText" and fields["Selected"] == "true"]
                self.assertEqual(generated, b"".join(bytes.fromhex(fields["Bytes"].removeprefix("0x"))
                                                    for fields in selected[:-1]))
            else:
                self.assertEqual(generated, b"")

    def test_text_head_events_match_actual_embedding_and_scalar_outputs(self):
        if not ETW_ENABLED:
            self.skipTest("Use --etw with permission to control ETW sessions.")
        text = "Caf\u00e9\x00after \U0001f30e"
        reports = []
        with running_server() as port:
            with etw_capture("0x2E", include_correlation=True) as events:
                for path in ("/v1/embeddings", "/v1/score"):
                    status, report = http_request(port, "POST", path, json.dumps({"input": text}))
                    self.assertEqual(status, 200, report)
                    reports.append(report)
                status, _ = http_request(port, "POST", "/v1/score", "{}")
                self.assertEqual(status, 400)
        starts = [(activity, fields) for activity, name, fields in events if name == "TextHeadStart"]
        self.assertEqual(len(starts), 2)
        http_starts = {activity for activity, name, _ in events if name == "HttpRequestStart"}
        self.assertEqual(len(http_starts), 3)
        self.assertFalse(any(name.startswith(("Generation", "Sampling", "Decode")) for _, name, _ in events))
        for (activity, start), report in zip(starts, reports):
            with self.subTest(head=start["HeadKind"]):
                self.assertIn(start["_RelatedActivityID"], http_starts)
                self.assertEqual(int(start["InputTokens"]), report["usage"]["prompt_tokens"])
                self.assertEqual(int(start["InputBytes"]), len(text.encode("utf-8")))
                self.assertEqual(int(start["TokenId"]), report["head"]["token_id"])
                self.assertEqual(start["SamplerApplied"], "false")
                self.assertEqual(start["VocabularyProjectionApplied"], "false")
                grouped = [(name, fields) for event_activity, name, fields in events if event_activity == activity]
                names = [name for name, _ in grouped]
                for name in ("TextHeadStart", "TextHeadPrefillStart", "TextHeadPrefillStop",
                             "TextHeadApplyStart", "TextHeadApplyStop", "TextHeadStop"):
                    self.assertEqual(names.count(name), 1)
                self.assertLess(names.index("TextHeadPrefillStop"), names.index("TextHeadApplyStart"))
                stop, = [fields for name, fields in grouped if name == "TextHeadStop"]
                self.assertEqual(stop["Success"], "true")
                self.assertEqual(stop["SourceNormAvailable"], "true")
                # tracerpt rounds floating payloads to six fractional digits; binary chunks remain exact.
                self.assertAlmostEqual(float(stop["SourceL2Norm"]), report["head"]["source_l2_norm"], delta=1e-6)
                self.assertGreaterEqual(float(stop["ElapsedMs"]), float(stop["PrefillElapsedMs"]) + float(stop["ApplyElapsedMs"]))
                inputs = sorted((fields for name, fields in grouped if name == "TextHeadInputChunk"),
                                key=lambda fields: int(fields["Offset"]))
                self.assertEqual(b"".join(bytes.fromhex(fields["Bytes"].removeprefix("0x")) for fields in inputs),
                                 text.encode("utf-8"))
                chunks = sorted((fields for name, fields in grouped if name == "TextHeadOutputChunk"),
                                key=lambda fields: int(fields["Offset"]))
                output = []
                for fields in chunks:
                    self.assertEqual(fields["Dtype"], "float64_le")
                    self.assertEqual(int(fields["Offset"]), len(output))
                    output.extend(struct.unpack(f"<{fields['Count']}d", bytes.fromhex(fields["Values"].removeprefix("0x"))))
                if start["HeadKind"] == "embedding":
                    self.assertEqual(start["InitializationSeedAvailable"], "false")
                    expected = report["data"][0]["embedding"]
                    self.assertEqual(stop["ScalarAvailable"], "false")
                else:
                    self.assertEqual(start["InitializationSeedAvailable"], "true")
                    self.assertEqual(int(start["InitializationSeed"]), report["head"]["initialization_seed"])
                    self.assertEqual(start["WeightInitialization"], report["head"]["weight_initialization"])
                    expected = [report["score"]]
                    self.assertEqual(stop["ScalarAvailable"], "true")
                    self.assertAlmostEqual(float(stop["Scalar"]), report["score"], delta=1e-6)
                self.assertEqual(len(output), len(expected))
                # cJSON may print 15 significant digits; ETW retains full binary64 values.
                for index, (captured, returned) in enumerate(zip(output, expected)):
                    self.assertTrue(math.isclose(captured, returned, rel_tol=1e-14, abs_tol=0),
                                    f"Dimension {index}: ETW={captured!r}, JSON={returned!r}")

    def test_http_lifecycle_correlates_generation_and_rejected_requests(self):
        if not ETW_ENABLED:
            self.skipTest("Use --etw with permission to control ETW sessions.")
        body = json.dumps({
            "messages": [{"role": "user", "content": "Reply OK."}],
            "max_tokens": 1, "seed": 7,
        })
        cases = [
            ("GET", "/health", None, 200),
            ("GET", "/missing", None, 404),
            ("GET", "/v1/chat/completions", None, 405),
            ("POST", "/v1/chat/completions", "{}", 400),
            ("POST", "/v1/chat/logits", body, 200),
        ]
        with running_server() as port:
            with etw_capture("0x3E", include_correlation=True) as events:
                for method, path, payload, expected in cases:
                    status, report = http_request(port, method, path, payload)
                    self.assertEqual(status, expected, report)
                rendered_prompt = report["debug"]["raw_model_input"]
        starts = [(activity, fields) for activity, name, fields in events if name == "HttpRequestStart"]
        stops = {activity: fields for activity, name, fields in events if name == "HttpRequestStop"}
        self.assertEqual(len(starts), len(cases))
        self.assertEqual(len(stops), len(cases))
        for (activity, start), (method, path, payload, status) in zip(starts, cases):
            self.assertEqual((start["Method"], start["Path"]), (method, path))
            stop = stops[activity]
            self.assertEqual(int(stop["StatusCode"]), status)
            self.assertEqual(stop["ResponseComplete"], "true")
            self.assertGreater(int(stop["ResponseBytes"]), 0)
            self.assertGreaterEqual(float(stop["ElapsedMs"]), 0)
            if payload is not None:
                self.assertEqual(int(stop["RequestBytes"]), len(payload.encode("utf-8")))
        generation, = [fields for _, name, fields in events if name == "GenerationStart"]
        self.assertEqual(generation["_RelatedActivityID"], starts[-1][0])
        selected, = [fields for _, name, fields in events if name == "SamplingStop"]
        text = [fields for _, name, fields in events
                if name == "TokenText" and fields["Selected"] == "true"]
        self.assertEqual(len(text), 1)
        self.assertEqual(text[0]["TokenId"], selected["SelectedTokenId"])
        chunks = [fields for _, name, fields in events if name == "PromptChunk"]
        chunks.sort(key=lambda fields: int(fields["Offset"]))
        self.assertTrue(chunks)
        captured_prompt = b"".join(bytes.fromhex(fields["Bytes"]) for fields in chunks)
        self.assertEqual(captured_prompt.decode("utf-8"), rendered_prompt)
        self.assertTrue(all(fields["Truncated"] == "false" for fields in chunks))

    def test_generation_events_match_actual_logits_and_sampling(self):
        if not ETW_ENABLED:
            self.skipTest("Use --etw with permission to control ETW sessions.")
        cases = [
            {"max_tokens": 8, "seed": 7},
            {"max_tokens": 4, "seed": 7, "temperature": 0,
             "enable_thinking": True, "max_reasoning_tokens": 2},
            {"max_tokens": 1, "temperature": 1, "top_k": 0, "top_p": 1},
        ]
        reports = []
        with etw_capture() as events:
            with running_server() as port:
                for case in cases:
                    request = {"messages": [{"role": "user", "content": "Reply OK."}], **case}
                    status, report = http_request(port, "POST", "/v1/chat/logits", json.dumps(request))
                    self.assertEqual(status, 200, report)
                    reports.append(report)
                status, completion = http_request(port, "POST", "/v1/chat/completions", json.dumps({
                    "messages": [{"role": "user", "content": "Reply OK."}], **cases[0],
                }))
                self.assertEqual(status, 200, completion)
                self.assertEqual(completion["usage"], reports[0]["usage"])
                self.assertEqual(completion["choices"][0]["message"]["content"], reports[0]["response"]["text"])
                reports.append({**reports[0], "_inspect_logits": False})
        groups = {}
        for activity, name, fields in events:
            self.assertNotEqual(activity, "{00000000-0000-0000-0000-000000000000}")
            groups.setdefault(activity, []).append((name, fields))
        self.assertEqual(len(groups), len(reports))
        for group, report in zip(groups.values(), reports):
            def rows(name):
                return [fields for event, fields in group if event == name]

            self.assertEqual(group[0][0], "GenerationStart")
            self.assertEqual(group[-1][0], "GenerationStop")
            start, = rows("GenerationStart")
            stop, = rows("GenerationStop")
            prompt = report["usage"]["prompt_tokens"]
            tokens = report["response"]["tokens"]
            count = len(tokens)
            self.assertEqual(int(start["Seed"]), report["seed"])
            self.assertEqual(float(start["Temperature"]), report["sampling"]["temperature"])
            self.assertEqual(int(start["TopK"]), report["sampling"]["top_k"])
            self.assertEqual(float(start["TopP"]), report["sampling"]["top_p"])
            self.assertEqual(int(start["PromptTokens"]), prompt)
            self.assertEqual(start["InspectPromptLogits"], str(report.get("_inspect_logits", True)).lower())
            self.assertEqual(stop["Success"], "true")
            self.assertEqual(stop["FinishReason"], report["finish_reason"])
            self.assertEqual(int(stop["CompletionTokens"]), count)
            self.assertEqual(int(stop["ReasoningTokens"]), report["usage"]["reasoning_tokens"])
            self.assertEqual(int(stop["CacheTokens"]), prompt + count - 1)
            self.assertEqual(int(stop["DecodeSteps"]), count - 1)
            self.assertGreater(float(stop["TimeToFirstTokenMs"]), 0)
            self.assertLessEqual(float(stop["TimeToFirstTokenMs"]), float(stop["ElapsedMs"]))
            prefill, = rows("PrefillStop")
            self.assertEqual(prefill["Success"], "true")
            self.assertEqual(int(prefill["CacheTokens"]), prompt)
            self.assertEqual(len(rows("DecodeStart")), count - 1)
            self.assertEqual(len(rows("DecodeStop")), count - 1)
            self.assertEqual(len(rows("SamplingStart")), count)
            samples = rows("SamplingStop")
            self.assertEqual(len(samples), count)
            thinking_tokens = rows("ThinkingToken")
            if report["usage"]["reasoning_tokens"]:
                self.assertEqual(len(rows("ThinkingStart")), 1)
                self.assertEqual(len(rows("ThinkingStop")), 1)
                self.assertEqual(len(thinking_tokens), report["usage"]["reasoning_tokens"])
                self.assertEqual([int(row["ReasoningTokens"]) for row in thinking_tokens],
                                 list(range(1, len(thinking_tokens) + 1)))
                for row in thinking_tokens:
                    self.assertEqual(int(row["TokenId"]),
                                     tokens[int(row["OutputIndex"])]["selected_token_id"])
                thinking_stop, = rows("ThinkingStop")
                self.assertEqual(int(thinking_stop["ReasoningTokens"]), report["usage"]["reasoning_tokens"])
                self.assertGreaterEqual(float(thinking_stop["ElapsedMs"]), 0)
                if rows("ThinkingBudgetReached"):
                    reached, = rows("ThinkingBudgetReached")
                    self.assertEqual(int(reached["ReasoningTokens"]) + 1, int(reached["MaxReasoningTokens"]))
                    self.assertEqual(thinking_stop["Reason"], "reasoning_budget")
                    self.assertEqual(thinking_stop["Completed"], "true")
                    self.assertEqual(thinking_tokens[-1]["Kind"], "end")
                    self.assertEqual(thinking_tokens[-1]["Forced"], "true")
            else:
                self.assertFalse(any(name.startswith("Thinking") for name, _ in group))
            candidates = rows("TokenCandidate")
            self.assertEqual(len(candidates), count * 20)
            state = report["seed"]
            for index, (sample, token) in enumerate(zip(samples, tokens)):
                self.assertEqual(int(sample["OutputIndex"]), index)
                self.assertEqual(int(sample["PredictionPosition"]), prompt + index)
                self.assertEqual(int(sample["SelectedTokenId"]), token["selected_token_id"])
                top = [row for row in candidates if int(row["OutputIndex"]) == index]
                self.assertEqual([int(row["Rank"]) for row in top], list(range(1, 21)))
                for actual, expected in zip(top, token["logits"]):
                    self.assertEqual(int(actual["TokenId"]), expected["token_id"])
                    self.assertAlmostEqual(float(actual["RawLogit"]), expected["logit_raw_value"], delta=1e-6)
                    self.assertAlmostEqual(float(actual["RawProbability"]), expected["probability"], delta=1e-6)
                if sample["Forced"] == "true":
                    self.assertEqual(token["selected_token_id"], 151668)
                    self.assertEqual(sample["SamplerApplied"], "false")
                    self.assertEqual(sample["RandomDraw"], "false")
                    self.assertEqual(float(sample["SelectionProbability"]), 1)
                    self.assertTrue(all(float(row["SamplingProbability"]) == 0 for row in top))
                    continue
                self.assertEqual(int(sample["RandomStateBefore"]), state)
                temperature = report["sampling"]["temperature"]
                if temperature == 0:
                    self.assertEqual(sample["RandomDraw"], "false")
                    expected_probabilities = [1] + [0] * 19
                else:
                    self.assertEqual(sample["RandomDraw"], "true")
                    state = (state + 0x9E3779B97F4A7C15) & ((1 << 64) - 1)
                    mixed = ((state ^ (state >> 30)) * 0xBF58476D1CE4E5B9) & ((1 << 64) - 1)
                    mixed = ((mixed ^ (mixed >> 27)) * 0x94D049BB133111EB) & ((1 << 64) - 1)
                    uniform = ((mixed ^ (mixed >> 31)) >> 11) / 2**53
                    self.assertAlmostEqual(float(sample["UniformDraw"]), uniform, delta=1e-6)
                    if report["sampling"]["top_k"] == 0:
                        expected_probabilities = [row["probability"] for row in token["logits"]]
                    else:
                        weights = [
                            math.exp((row["logit_raw_value"] - token["logits"][0]["logit_raw_value"])
                                     / temperature)
                            for row in token["logits"]
                        ]
                        total = sum(weights)
                        kept = 1
                        while sum(weights[:kept]) / total < report["sampling"]["top_p"]:
                            kept += 1
                        self.assertEqual(int(sample["AfterTopP"]), kept)
                        expected_probabilities = [
                            weight / sum(weights[:kept]) if rank < kept else 0
                            for rank, weight in enumerate(weights)
                        ]
                self.assertEqual(int(sample["RandomStateAfter"]), state)
                for actual, expected in zip(top, expected_probabilities):
                    self.assertAlmostEqual(float(actual["SamplingProbability"]), expected, delta=1e-6)
                self.assertGreater(float(sample["SelectionProbability"]), 0)

    def test_thinking_summary_events_cover_forced_and_unfinished_blocks(self):
        if not ETW_ENABLED:
            self.skipTest("Use --etw with permission to control ETW sessions.")
        cases = [
            ({"max_tokens": 3, "max_reasoning_tokens": 2}, "reasoning_budget", True, 2),
            ({"max_tokens": 1}, "max_tokens", False, 1),
        ]
        with etw_capture("0x2") as events:
            with running_server() as port:
                for settings, _, _, _ in cases:
                    status, report = http_request(port, "POST", "/v1/chat/completions", json.dumps({
                        "messages": [{"role": "user", "content": "Reply OK."}],
                        "enable_thinking": True, "temperature": 0, "seed": 7, **settings,
                    }))
                    self.assertEqual(status, 200, report)
        groups = {}
        for activity, name, fields in events:
            groups.setdefault(activity, []).append((name, fields))
        self.assertEqual(len(groups), len(cases))
        for group, (_, reason, completed, count) in zip(groups.values(), cases):
            starts = [fields for name, fields in group if name == "ThinkingStart"]
            stops = [fields for name, fields in group if name == "ThinkingStop"]
            self.assertEqual(len(starts), 1)
            self.assertEqual(len(stops), 1)
            self.assertEqual(stops[0]["Reason"], reason)
            self.assertEqual(stops[0]["Completed"], str(completed).lower())
            self.assertEqual(int(stops[0]["ReasoningTokens"]), count)
            self.assertFalse(any(name == "ThinkingToken" for name, _ in group))
            self.assertEqual(any(name == "ThinkingBudgetReached" for name, _ in group), completed)

    def test_summary_keyword_omits_verbose_token_events(self):
        if not ETW_ENABLED:
            self.skipTest("Use --etw with permission to control ETW sessions.")
        with etw_capture("0x2") as events:
            with running_server() as port:
                status, report = http_request(port, "POST", "/v1/chat/completions", json.dumps({
                    "messages": [{"role": "user", "content": "Reply OK."}],
                    "max_tokens": 1, "seed": 7,
                }))
                self.assertEqual(status, 200, report)
        self.assertEqual([name for _, name, _ in events], [
            "GenerationStart", "PrefillStart", "PrefillStop", "GenerationStop",
        ])

    def test_cancelled_generation_closes_its_activity(self):
        if not ETW_ENABLED:
            self.skipTest("Use --etw with permission to control ETW sessions.")
        with etw_capture() as events:
            with running_server() as port:
                with start_chat(port, {
                    "messages": [{"role": "user", "content": "Print the integers 1 through 1000."}],
                    "max_tokens": 1800, "temperature": 0, "seed": 7,
                }):
                    pass
                deadline = time.monotonic() + 60
                while True:
                    status, report = http_request(port, "POST", "/v1/chat/completions", json.dumps({
                        "messages": [{"role": "user", "content": "Reply OK."}],
                        "max_tokens": 1, "seed": 7,
                    }))
                    if status != 503:
                        break
                    if time.monotonic() >= deadline:
                        self.fail("Cancelled traced generation did not release its slot.")
                    time.sleep(0.25)
                self.assertEqual(status, 200, report)
        starts = [(activity, fields) for activity, name, fields in events if name == "GenerationStart"]
        stops = [(activity, fields) for activity, name, fields in events if name == "GenerationStop"]
        self.assertEqual(len(starts), 2)
        self.assertEqual([activity for activity, _ in starts], [activity for activity, _ in stops])
        self.assertEqual(stops[0][1]["Success"], "false")
        self.assertEqual(stops[0][1]["Cancelled"], "true")
        self.assertEqual(stops[0][1]["FinishReason"], "cancelled")
        self.assertEqual(stops[1][1]["Success"], "true")


    def test_decision_events_match_http_answers_and_question_cache_histories(self):
        if not ETW_ENABLED:
            self.skipTest("Use --etw with permission to control ETW sessions.")
        body = DecisionTests.request()
        with running_server() as port:
            with etw_capture("0x3E", include_correlation=True) as events:
                status, response = http_request(port, "POST", "/v1/decisions", json.dumps(body))
                self.assertEqual(status, 200, response)
                status, repeated = http_request(port, "POST", "/v1/decisions", json.dumps({
                    "input": body["input"], "questions": [body["questions"][-1]],
                }))
                self.assertEqual(status, 200, repeated)
        roots = [(activity, fields) for activity, name, fields in events if name == "DecisionStart"]
        self.assertEqual(len(roots), 2)
        stops = [fields for _, name, fields in events if name == "DecisionStop"]
        for root, stop, report in zip(roots, stops, (response, repeated), strict=True):
            root_activity, fields = root
            http_activity = fields["_RelatedActivityID"]
            self.assertEqual(fields["SamplerApplied"], "false")
            self.assertEqual(fields["Calibrated"], "false")
            self.assertEqual(fields["AutoregressiveDecoding"], "false")
            self.assertEqual(int(stop["InputTokens"]), report["usage"]["input_tokens"])
            self.assertEqual(int(stop["CachedTokens"]), report["usage"]["input_tokens_details"]["cached_tokens"])
            question_starts = [(activity, fields) for activity, name, fields in events
                               if name == "DecisionQuestionStart" and fields["_RelatedActivityID"] == http_activity]
            self.assertEqual(len(question_starts), len(report["answers"]))
            for index, ((activity, start), answer) in enumerate(zip(question_starts, report["answers"], strict=True)):
                self.assertNotEqual(activity, root_activity)
                self.assertEqual(start["Type"], answer["type"])
                self.assertEqual(int(start["QuestionIndex"]), index)
                records = [(name, fields) for candidate_activity, name, fields in events if candidate_activity == activity]
                end = next(fields for name, fields in records if name == "DecisionQuestionStop")
                prefill = next(fields for name, fields in records if name == "DecisionPrefillStop")
                prefix = next(fields for name, fields in records if name == "KvCachePrefixReuse")
                self.assertEqual(int(end["SelectedIndex"]), answer["selected_index"])
                for key, json_key in (("AllowedProbabilityMass", "allowed_probability_mass"), ("EntropyNats", "entropy_nats")):
                    self.assertAlmostEqual(float(end[key]), answer[json_key], delta=1e-6)
                self.assertEqual(prefill["ReusedTokens"], prefix["ReusedTokens"])
                for name, fields in records:
                    if name.startswith("KvCache"):
                        self.assertEqual(int(fields["DecisionQuestionIndex"]), index)
                    if name == "KvCacheUsed":
                        self.assertEqual(fields["Phase"], "prefill")
                candidates = [fields for name, fields in records if name == "DecisionCandidate"]
                self.assertEqual(len(candidates), len(answer["probabilities"]))
                for candidate, option in zip(candidates, answer["probabilities"], strict=True):
                    self.assertEqual(int(candidate["TokenId"]), option["token_id"])
                    for field, json_field in (("Logit", "logit"), ("RawProbability", "raw_probability"),
                                              ("Probability", "probability")):
                        self.assertAlmostEqual(float(candidate[field]), option[json_field], delta=1e-6)
                def material(kind):
                    chunks = [fields for name, fields in records
                              if name == "DecisionTextChunk" and fields["Kind"] == kind]
                    chunks.sort(key=lambda fields: int(fields["Offset"]))
                    return b"".join(bytes.fromhex(fields["Bytes"].removeprefix("0x")) for fields in chunks).decode()
                definition = json.loads(material("definition"))
                self.assertEqual(definition["name"], answer["name"])
                self.assertTrue(material("prompt").endswith("<think>\n\n</think>\n\n"))
                self.assertEqual(len([1 for name, _ in records if name == "KvCachePromptTokenText"]),
                                 int(start["PromptTokens"]))
                self.assertNotIn("GenerationStart", [name for name, _ in records])
                self.assertNotIn("SamplingStop", [name for name, _ in records])
        self.assertEqual(repeated["usage"]["input_tokens"], repeated["usage"]["input_tokens_details"]["cached_tokens"])


class TextHeadTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        context = running_server(context_size=64)
        cls.port = context.__enter__()
        cls.addClassCleanup(context.__exit__, None, None, None)

    def post(self, path, text):
        status, report = http_request(self.port, "POST", path, json.dumps({
            "input": text, "model": "Qwen/Qwen3-0.6B",
        }))
        self.assertEqual(status, 200, report)
        return report

    def test_repeated_shorter_and_divergent_inputs_match_cold_results(self):
        texts = ["Alpha beta gamma delta", "Alpha beta", "Alpha beta changed", "Caf\u00e9\x00after \U0001f30d"]
        baselines = []
        for text in texts:
            self.post("/v1/embeddings", "! unrelated cache separator")
            baselines.append(self.post("/v1/embeddings", text))
        for text, expected in zip(texts * 2, baselines * 2):
            with self.subTest(text=text):
                self.assertEqual(self.post("/v1/embeddings", text), expected)
                self.assertEqual(self.post("/v1/embeddings", text), expected)

    def test_two_heads_share_last_hidden_state_and_do_not_change_generation(self):
        text = "Hello<|im_end|>"
        embedding = self.post("/v1/embeddings", text)
        vector = embedding["data"][0]["embedding"]
        self.assertEqual(len(vector), 1024)
        self.assertTrue(all(math.isfinite(value) for value in vector))
        self.assertAlmostEqual(math.fsum(value * value for value in vector), 1.0, places=12)
        self.assertEqual(embedding["usage"], {"prompt_tokens": 2, "total_tokens": 2})
        self.assertEqual(embedding["head"]["token_index"], 1)
        self.assertEqual(embedding["head"]["token_id"], 151645)
        self.assertTrue(embedding["experimental"])
        self.assertFalse(embedding["head"]["trained"])
        self.assertIn("not trained for semantic retrieval", embedding["head"]["warning"])
        score = self.post("/v1/score", text)
        self.assertTrue(math.isfinite(score["score"]))
        self.assertTrue(score["experimental"])
        self.assertFalse(score["head"]["trained"])
        self.assertIn("not a quality judgment or probability", score["head"]["warning"])
        self.assertEqual(score["head"]["normalization"], "none")
        self.assertEqual(score["head"]["token_id"], embedding["head"]["token_id"])
        self.assertEqual(score["head"]["source_l2_norm"], embedding["head"]["source_l2_norm"])
        self.assertEqual(score["usage"], embedding["usage"])
        state = score["head"]["initialization_seed"]
        products = []
        mask = (1 << 64) - 1
        for value in vector:
            state = (state + 0x9E3779B97F4A7C15) & mask
            mixed = ((state ^ (state >> 30)) * 0xBF58476D1CE4E5B9) & mask
            mixed = ((mixed ^ (mixed >> 27)) * 0x94D049BB133111EB) & mask
            mixed ^= mixed >> 31
            weight = (2 * ((mixed >> 11) / (1 << 53)) - 1) / math.sqrt(len(vector))
            weight = struct.unpack("<f", struct.pack("<f", weight))[0]
            products.append(weight * value * embedding["head"]["source_l2_norm"])
        self.assertAlmostEqual(score["score"], math.fsum(products) + score["head"]["bias"], delta=1e-6)
        other = self.post("/v1/embeddings", "Hello")
        self.assertEqual(other["usage"]["prompt_tokens"], 1)
        self.assertGreater(max(abs(a - b) for a, b in zip(vector, other["data"][0]["embedding"])), 1e-4)
        self.assertNotEqual(score["score"], self.post("/v1/score", "A different text.")["score"])
        status, chat = http_request(self.port, "POST", "/v1/chat/completions", json.dumps({
            "messages": [{"role": "user", "content": "Reply OK."}],
            "max_tokens": 1, "temperature": 0, "seed": 7,
        }))
        self.assertEqual(status, 200, chat)
        self.assertEqual(chat["usage"]["completion_tokens"], 1)
        self.assertEqual(self.post("/v1/embeddings", text), embedding)
        self.assertEqual(self.post("/v1/score", text), score)

    def test_unicode_and_embedded_nul_are_not_truncated(self):
        text = "Caf\u00e9\x00after \U0001f30e"
        composed = self.post("/v1/embeddings", text)
        status, raw_utf8 = http_request(self.port, "POST", "/v1/embeddings",
                                       json.dumps({"input": text}, ensure_ascii=False).encode("utf-8"))
        self.assertEqual(status, 200, raw_utf8)
        self.assertEqual(composed, raw_utf8)
        decomposed = self.post("/v1/embeddings", "Cafe\u0301\x00after \U0001f30e")
        self.assertEqual(composed, decomposed)
        prefix = self.post("/v1/embeddings", "Caf\u00e9")
        self.assertGreater(composed["usage"]["prompt_tokens"], prefix["usage"]["prompt_tokens"])
        self.assertNotEqual(composed["data"], prefix["data"])
        self.assertNotEqual(self.post("/v1/score", text)["score"], self.post("/v1/score", "Caf\u00e9")["score"])

    def test_strict_text_schema_rejects_bad_requests_without_poisoning_decoder(self):
        invalid = [
            "null", "[]", "{}", '{"input":""}', '{"input":null}', '{"input":1}',
            '{"input":["Hello"]}', '{"input":"Hello","seed":42}',
            '{"input":"Hello","messages":[]}', '{"input":"Hello","dimensions":32}',
            '{"input":"Hello","input":"Other"}', '{"input\\u0000suffix":"Hello"}',
            '{"input":"Hello","model":"wrong"}', '{"input":"Hello","model":null}',
            '{"input":"Hello","model":"Qwen/Qwen3-0.6B\\u0000suffix"}',
            '{"input":"Hello","model":"Qwen/Qwen3-0.6B","model":"Qwen/Qwen3-0.6B"}',
            '{"input":"Hello"} trailing', '{"input":"\\uD800"}',
            '{"input":"Hello","extra":NaN}', '{"input":"Hello","extra":01}',
            b'{"input":"\xff"}', b'{"input":"raw\x00NUL"}',
        ]
        for path in ("/v1/embeddings", "/v1/score"):
            for body in invalid:
                with self.subTest(path=path, body=body):
                    status, report = http_request(self.port, "POST", path, body)
                    self.assertEqual(status, 400, report)
                    self.assertEqual(report["error"]["code"], "invalid_request")
            self.post(path, "Valid after rejected inputs.")

    def test_context_limit_allows_full_input_without_output_reservation(self):
        for path in ("/v1/embeddings", "/v1/score"):
            with self.subTest(path=path):
                boundary = self.post(path, "<|im_end|>" * 64)
                self.assertEqual(boundary["usage"]["prompt_tokens"], 64)
                self.assertEqual(boundary["head"]["token_index"], 63)
                status, report = http_request(self.port, "POST", path, json.dumps({
                    "input": "<|im_end|>" * 65,
                }))
                self.assertEqual(status, 400, report)
                self.assertIn("no truncation", report["error"]["message"])
                self.assertIn("64", report["error"]["message"])
                self.assertEqual(self.post(path, " ")["usage"]["prompt_tokens"], 1)

    def test_methods_media_type_and_body_limit_match_other_inference_routes(self):
        for path in ("/v1/embeddings", "/v1/score"):
            for method in ("GET", "PUT"):
                with self.subTest(path=path, method=method):
                    connection = http.client.HTTPConnection("127.0.0.1", self.port, timeout=15)
                    try:
                        connection.request(method, path)
                        response = connection.getresponse()
                        self.assertEqual(response.status, 405)
                        self.assertEqual(response.getheader("Allow"), "POST")
                        self.assertEqual(json.loads(response.read())["error"]["code"], "method_not_allowed")
                    finally:
                        connection.close()
            connection = http.client.HTTPConnection("127.0.0.1", self.port, timeout=15)
            try:
                connection.request("POST", path, '{"input":"Hello"}', {"Content-Type": "text/plain"})
                response = connection.getresponse()
                self.assertEqual(response.status, 415)
                self.assertEqual(json.loads(response.read())["error"]["code"], "unsupported_media_type")
            finally:
                connection.close()
            connection = http.client.HTTPConnection("127.0.0.1", self.port, timeout=15)
            try:
                connection.putrequest("POST", path)
                connection.putheader("Content-Type", "application/json")
                connection.putheader("Content-Length", str(1024 * 1024 + 1))
                connection.endheaders()
                response = connection.getresponse()
                self.assertEqual(response.status, 413)
                self.assertEqual(json.loads(response.read())["error"]["code"], "body_too_large")
            finally:
                connection.close()
            self.post(path, "Valid after HTTP errors.")

    def test_text_heads_and_chat_share_exclusive_decoder_ownership(self):
        body = b'{"input":"Hello"}'
        with socket.create_connection(("127.0.0.1", self.port), timeout=15) as owner:
            owner.sendall((
                "POST /v1/embeddings HTTP/1.1\r\nHost: localhost\r\n"
                "Content-Type: application/json\r\nExpect: 100-continue\r\n"
                f"Content-Length: {len(body)}\r\n\r\n"
            ).encode("ascii"))
            with owner.makefile("rb") as acknowledgement:
                self.assertEqual(acknowledgement.readline(), b"HTTP/1.1 100 Continue\r\n")
                self.assertEqual(acknowledgement.readline(), b"\r\n")
            self.assertEqual(http_request(self.port, "GET", "/health")[0], 200)
            for path in ("/v1/embeddings", "/v1/score", "/v1/chat/completions"):
                status, report = http_request(self.port, "POST", path, '{"input":"Hello"}')
                self.assertEqual(status, 503, report)
                self.assertEqual(report["error"]["code"], "server_busy")
            owner.sendall(body)
            response = http.client.HTTPResponse(owner)
            response.begin()
            self.assertEqual(response.status, 200)
            self.assertEqual(len(json.loads(response.read())["data"][0]["embedding"]), 1024)
            response.close()
        self.post("/v1/score", "The decoder is available again.")


class ServerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        context = running_server()
        cls.port = context.__enter__()
        cls.addClassCleanup(context.__exit__, None, None, None)

    def post(self, path, request):
        status, report = http_request(self.port, "POST", path, json.dumps(request))
        self.assertEqual(status, 200, report)
        return report

    def test_completion_logits_and_kv_capture_agree(self):
        status, health = http_request(self.port, "GET", "/health")
        self.assertEqual(status, 200, health)
        self.assertEqual(health["status"], "ok")
        request = {
            "messages": [{"role": "user", "content": "Reply with only the word OK."}],
            "max_tokens": 8, "seed": 7,
        }
        completion = self.post("/v1/chat/completions", request)
        logits = self.post("/v1/chat/logits", request)
        kv = self.post("/v1/chat/kv-cache", request)
        expected_prompt = (
            "<|im_start|>user\nReply with only the word OK.<|im_end|>\n"
            "<|im_start|>assistant\n<think>\n\n</think>\n\n"
        )
        for report in (completion, logits, kv):
            self.assertNotIn("prompt", report)
            self.assertEqual(set(report["debug"]), {"raw_model_input", "raw_model_output"})
            self.assertEqual(report["debug"]["raw_model_input"], expected_prompt)
            self.assertEqual(report["debug"]["raw_model_output"], "OK.<|im_end|>")
        self.assertNotIn("response", completion)
        self.assertEqual(completion["choices"][0]["message"]["content"], "OK.")
        self.assertEqual(completion["choices"][0]["finish_reason"], "stop")
        for inspection in (logits, kv):
            self.assertEqual(inspection["response"]["text"], "OK.")
            self.assertNotIn("raw_text", inspection["response"])
            self.assertEqual(inspection["usage"], completion["usage"])
            self.assertEqual(inspection["usage"]["reasoning_tokens"], 0)
            self.assertEqual(
                [token["selected_token_id"] for token in inspection["response"]["tokens"]],
                [3925, 13, 151645],
            )
        self.assertEqual(logits, self.post("/v1/chat/logits", request))
        for token in logits["response"]["tokens"]:
            candidates = token["logits"]
            self.assertEqual(len(candidates), 20)
            self.assertEqual(candidates, sorted(
                candidates, key=lambda candidate: (-candidate["logit_raw_value"], candidate["token_id"]),
            ))
            self.assertTrue(all(math.isfinite(candidate["logit_raw_value"]) for candidate in candidates))
            self.assertLessEqual(math.fsum(candidate["probability"] for candidate in candidates), 1.00000001)
        count = kv["usage"]["completion_tokens"]
        prompt = kv["usage"]["prompt_tokens"]
        self.assertEqual(kv["cache"]["final_cache_length"], prompt + count - 1)
        self.assertEqual(len(kv["cache"]["snapshots"]), count)
        self.assertEqual(kv["cache"]["snapshots"][0]["token_count"], prompt)
        for snapshot in kv["cache"]["snapshots"]:
            for kind in ("keys", "values"):
                self.assertTrue(all(math.isfinite(value) for value in snapshot[kind]))
                self.assertTrue(any(value != 0 for value in snapshot[kind]))

    def test_reasoning_budgets_and_usage_match_on_every_route(self):
        base = {
            "messages": [{"role": "user", "content": "Reply with only the word OK."}],
            "enable_thinking": True, "temperature": 0, "seed": 7,
        }
        for settings, expected in (
            ({"max_tokens": 2}, 2),
            ({"max_tokens": 3, "max_reasoning_tokens": 2}, 2),
            ({"max_tokens": 8, "max_reasoning_tokens": 3}, 3),
        ):
            request = {**base, **settings}
            completion = self.post("/v1/chat/completions", request)
            logits = self.post("/v1/chat/logits", request)
            kv = self.post("/v1/chat/kv-cache", request)
            selected_bytes = bytes(
                byte for token in logits["response"]["tokens"] for byte in token["token_bytes"]
            )
            for report in (completion, logits, kv):
                self.assertEqual(report["debug"]["raw_model_output"], selected_bytes.decode("utf-8", errors="replace"))
                self.assertTrue(report["debug"]["raw_model_output"].startswith("<think>"))
                self.assertNotIn("prompt", report)
                self.assertEqual(report["usage"]["reasoning_tokens"], expected)
                self.assertEqual(report["usage"], completion["usage"])
                self.assertEqual(report["debug"]["raw_model_input"], (
                    "<|im_start|>user\nReply with only the word OK.<|im_end|>\n"
                    "<|im_start|>assistant\n"
                ))
            if "max_reasoning_tokens" in settings:
                tokens = logits["response"]["tokens"]
                self.assertEqual(tokens[0]["selected_token_id"], 151667)
                self.assertEqual(tokens[expected - 1]["selected_token_id"], 151668)
                self.assertLessEqual(report["usage"]["reasoning_tokens"], settings["max_reasoning_tokens"])
                raw_reason, marker, answer = logits["response"]["text"][7:].partition("</think>")
                self.assertEqual(marker, "</think>")
                self.assertEqual(completion["choices"][0]["message"]["reasoning_content"], raw_reason)
                self.assertEqual(completion["choices"][0]["message"]["content"], answer)
                self.assertEqual(kv["response"]["text"], logits["response"]["text"])
            else:
                self.assertEqual(completion["choices"][0]["finish_reason"], "length")
                self.assertEqual(completion["choices"][0]["message"]["content"], "")

    def test_reasoning_budget_validation_and_disabled_thinking_ignore_the_budget(self):
        base = {
            "messages": [{"role": "user", "content": "Reply OK."}],
            "max_tokens": 3, "temperature": 0, "seed": 7,
        }
        for path in ("/v1/chat/completions", "/v1/chat/logits", "/v1/chat/kv-cache"):
            for budget in (0, 1, 3, 4, -1, 2.5, True, None, "2", {}, []):
                with self.subTest(path=path, invalid_budget=budget):
                    status, report = http_request(self.port, "POST", path, json.dumps({
                        **base, "enable_thinking": True, "max_reasoning_tokens": budget,
                    }))
                    self.assertEqual(status, 400, report)
                    self.assertEqual(report["error"]["code"], "invalid_request")
                    self.assertIn("max_tokens must be greater", report["error"]["message"])
            baseline = self.post(path, {**base, "enable_thinking": False})
            for budget in (0, 1, 3, 1000000, -1, 2.5, True, None, "ignored", {}, []):
                with self.subTest(path=path, ignored_budget=budget):
                    report = self.post(path, {
                        **base, "enable_thinking": False, "max_reasoning_tokens": budget,
                    })
                    self.assertEqual(report["usage"], baseline["usage"])
                    self.assertEqual(report["usage"]["reasoning_tokens"], 0)
                    if path == "/v1/chat/completions":
                        self.assertEqual(report["choices"], baseline["choices"])
                    else:
                        self.assertEqual(report["response"], baseline["response"])

    def test_formatted_prompt_preserves_history_unicode_and_embedded_nul(self):
        request = {
            "messages": [
                {"role": "system", "content": "Reply briefly."},
                {"role": "user", "content": "Earlier question."},
                {"role": "assistant", "content": "Earlier answer.", "reasoning_content": "Private history."},
                {"role": "user", "content": "Caf\u00e9\x00after NUL."},
            ],
            "enable_thinking": True, "max_tokens": 1, "temperature": 0, "seed": 7,
        }
        expected_prompt = (
            "<|im_start|>system\nReply briefly.<|im_end|>\n"
            "<|im_start|>user\nEarlier question.<|im_end|>\n"
            "<|im_start|>assistant\nEarlier answer.<|im_end|>\n"
            "<|im_start|>user\nCaf\u00e9\x00after NUL.<|im_end|>\n"
            "<|im_start|>assistant\n"
        )
        for path in ("/v1/chat/completions", "/v1/chat/logits", "/v1/chat/kv-cache"):
            with self.subTest(path=path):
                report = self.post(path, request)
                self.assertNotIn("prompt", report)
                self.assertEqual(report["debug"]["raw_model_input"], expected_prompt)

    def test_tool_call_round_trip_and_inspection(self):
        request = {
            "messages": [{"role": "user", "content":
                          "Check the status of order ORD-10245 using get_order_status."}],
            "tools": [{"type": "function", "function": {
                "name": "get_order_status", "description": "Get the current status of an order.",
                "parameters": {"type": "object", "properties": {"order_id": {"type": "string"}},
                               "required": ["order_id"]},
            }}],
            "tool_choice": "auto", "max_tokens": 100, "temperature": 0, "seed": 8,
        }
        reports = [self.post(path, request) for path in (
            "/v1/chat/completions", "/v1/chat/logits", "/v1/chat/kv-cache",
        )]
        completion = reports[0]
        message = completion["choices"][0]["message"]
        expected = {"order_id": "ORD-10245"}
        for index, report in enumerate(reports):
            with self.subTest(route=index):
                actual = report["choices"][0]["message"] if index == 0 else report["response"]["message"]
                finish = report["choices"][0]["finish_reason"] if index == 0 else report["finish_reason"]
                self.assertEqual(finish, "tool_calls")
                self.assertIsNone(actual["content"])
                self.assertEqual(len(actual["tool_calls"]), 1)
                call = actual["tool_calls"][0]
                self.assertRegex(call["id"], r"^call_[0-9a-f]{32}$")
                self.assertEqual(call["type"], "function")
                self.assertEqual(call["function"]["name"], "get_order_status")
                self.assertEqual(json.loads(call["function"]["arguments"]), expected)
                self.assertEqual(report["usage"], completion["usage"])
                self.assertEqual(report["debug"], completion["debug"])
                self.assertIn("<tool_call>", report["debug"]["raw_model_output"])
                self.assertTrue(report["debug"]["raw_model_output"].endswith("<|im_end|>"))
                self.assertIn("# Tools\n", report["debug"]["raw_model_input"])
                if index:
                    self.assertIn("<tool_call>", report["response"]["text"])
        self.assertEqual(reports[1]["response"]["text"], reports[2]["response"]["text"])
        self.assertEqual(
            [token["selected_token_id"] for token in reports[1]["response"]["tokens"]],
            [token["selected_token_id"] for token in reports[2]["response"]["tokens"]],
        )
        tool_result = json.dumps({"order_id": "ORD-10245", "status": "delayed"})
        continued = self.post("/v1/chat/completions", {
            **request, "messages": [
                *request["messages"], message,
                {"role": "tool", "tool_call_id": message["tool_calls"][0]["id"], "content": tool_result},
            ],
        })
        self.assertIn("\n<tool_response>\n" + tool_result + "\n</tool_response>", continued["debug"]["raw_model_input"])
        self.assertEqual(continued["choices"][0]["finish_reason"], "stop")
        self.assertNotIn("tool_calls", continued["choices"][0]["message"])
        self.assertIn("delayed", continued["choices"][0]["message"]["content"].lower())

        truncated = self.post("/v1/chat/completions", {
            **request, "max_tokens": completion["usage"]["completion_tokens"] - 1,
        })
        self.assertEqual(truncated["choices"][0]["finish_reason"], "length")
        self.assertNotIn("tool_calls", truncated["choices"][0]["message"])
        self.assertIn("<tool_call>", truncated["choices"][0]["message"]["content"])
        self.assertEqual(truncated["debug"]["raw_model_output"], truncated["choices"][0]["message"]["content"])

        disabled = self.post("/v1/chat/completions", {**request, "tool_choice": "none", "max_tokens": 1})
        self.assertNotIn("# Tools\n", disabled["debug"]["raw_model_input"])
        self.assertNotIn("tool_calls", disabled["choices"][0]["message"])
        thinking = self.post("/v1/chat/completions", {
            **request, "enable_thinking": True, "max_tokens": 256,
        })
        self.assertEqual(thinking["choices"][0]["finish_reason"], "tool_calls")
        self.assertGreater(thinking["usage"]["reasoning_tokens"], 0)
        self.assertIn("reasoning_content", thinking["choices"][0]["message"])

    def test_tool_validation_reports_specific_errors_without_failing_server(self):
        base = {"messages": [{"role": "user", "content": "Reply OK."}], "max_tokens": 1, "seed": 7}
        definition = {"type": "function", "function": {"name": "lookup"}}
        for path in ("/v1/chat/completions", "/v1/chat/logits", "/v1/chat/kv-cache"):
            for fields, error in (
                ({"tools": None}, "Invalid tools"),
                ({"tools": [definition, definition]}, "Invalid tools"),
                ({"tool_choice": "required"}, "Unsupported tool_choice"),
                ({"tool_choice": {"type": "function", "function": {"name": "lookup"}}},
                 "Unsupported tool_choice"),
                ({"tools": [{"type": "function", "function": {"name": "lookup", "strict": True}}]},
                 "Invalid tools"),
                ({"messages": [{"role": "tool", "tool_call_id": "orphan", "content": "{}"}]},
                 "Invalid chat message"),
            ):
                with self.subTest(path=path, fields=fields):
                    status, report = http_request(self.port, "POST", path, json.dumps({**base, **fields}))
                    self.assertEqual(status, 400, report)
                    self.assertEqual(report["error"]["code"], "invalid_request")
                    self.assertIn(error, report["error"]["message"])
        self.assertEqual(self.post("/v1/chat/completions", base)["usage"]["completion_tokens"], 1)

    def test_tool_history_with_later_user_and_original_budgets(self):
        request = {
            "max_tokens": 20, "enable_thinking": True, "max_reasoning_tokens": 19, "seed": 8,
            "messages": [
                {"role": "system", "content": "Help customers with orders and refunds. "
                 "Use tools for accurate information and obtain confirmation before refunds."},
                {"role": "user", "content": "Order ORD-10245 was supposed to arrive yesterday."},
                {"role": "assistant", "content": None, "tool_calls": [
                    {"id": "call_001", "type": "function", "function": {
                        "name": "get_order_status", "arguments": '{"order_id":"ORD-10245"}',
                    }},
                ]},
                {"role": "tool", "tool_call_id": "call_001", "content":
                 '{"order_id":"ORD-10245","status":"delayed","estimated_delivery":"2026-12-08"}'},
                {"role": "assistant", "content": "Your order is delayed until December 8."},
                {"role": "user", "content": "Am I eligible for a refund?"},
            ],
            "tools": [
                {"type": "function", "function": {
                    "name": name, "parameters": {
                        "type": "object", "properties": {"order_id": {"type": "string"}},
                        "required": ["order_id"],
                    },
                }}
                for name in ("get_order_status", "check_refund_eligibility", "issue_refund")
            ],
            "tool_choice": "auto",
        }
        for path in ("/v1/chat/completions", "/v1/chat/logits", "/v1/chat/kv-cache"):
            with self.subTest(path=path):
                report = self.post(path, request)
                self.assertIn(
                    '<tool_call>\n{"name": "get_order_status", "arguments": '
                    '{"order_id":"ORD-10245"}}\n</tool_call>', report["debug"]["raw_model_input"],
                )
                self.assertIn("\n<tool_response>\n", report["debug"]["raw_model_input"])
                self.assertLessEqual(report["usage"]["completion_tokens"], 20)

    def test_completed_generation_releases_slot_before_sending_response(self):
        connection = http.client.HTTPConnection("127.0.0.1", self.port, timeout=90)
        try:
            connection.connect()
            connection.sock.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 1024)
            connection.request("POST", "/v1/chat/kv-cache", json.dumps({
                "messages": [{"role": "user", "content": "Context. " * 128}],
                "max_tokens": 1, "temperature": 0, "seed": 7,
            }), {"Content-Type": "application/json"})
            response = connection.getresponse()
            self.assertEqual(response.status, 200)
            status, report = http_request(self.port, "POST", "/v1/chat/completions", json.dumps({
                "messages": [{"role": "user", "content": "Reply OK."}],
                "max_tokens": 1, "seed": 7,
            }))
            self.assertEqual(status, 200, report)
        finally:
            connection.close()

    def test_validation_does_not_poison_the_resident_server(self):
        base = {"messages": [{"role": "user", "content": "Reply OK."}], "max_tokens": 1, "seed": 7}
        for path in ("/v1/chat/completions", "/v1/chat/logits", "/v1/chat/kv-cache"):
            for invalid in (
                {**base, "enable_thinking": True, "max_reasoning_tokens": -1},
                {**base, "max_tokens": 0},
                {**base, "stream": True},
                {**base, "unknown": 1},
            ):
                status, report = http_request(self.port, "POST", path, json.dumps(invalid))
                self.assertEqual(status, 400, report)
                self.assertEqual(report["error"]["code"], "invalid_request")
        self.assertEqual(self.post("/v1/chat/completions", base)["usage"]["completion_tokens"], 1)

    def test_disconnect_releases_the_single_generation_slot(self):
        request = {
            "messages": [{"role": "user", "content": "Print the integers 1 through 1000."}],
            "max_tokens": 1800, "temperature": 0, "seed": 7,
        }
        short = {
            "messages": [{"role": "user", "content": "Reply OK."}],
            "max_tokens": 1, "temperature": 0, "seed": 7,
        }
        with start_chat(self.port, request):
            self.assertEqual(http_request(self.port, "GET", "/health")[0], 200)
            status, report = http_request(self.port, "POST", "/v1/chat/completions", json.dumps(short))
            self.assertEqual(status, 503, report)
            self.assertEqual(report["error"]["code"], "server_busy")
        deadline = time.monotonic() + 60
        while True:
            status, report = http_request(self.port, "POST", "/v1/chat/completions", json.dumps(short))
            if status != 503:
                break
            self.assertEqual(report["error"]["code"], "server_busy")
            if time.monotonic() >= deadline:
                self.fail("Disconnected generation did not release its slot.")
            time.sleep(0.25)
        self.assertEqual(status, 200, report)
        self.assertEqual(report["usage"]["completion_tokens"], 1)


class DecisionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.server = running_server()
        cls.port = cls.server.__enter__()
        cls.addClassCleanup(cls.server.__exit__, None, None, None)

    @staticmethod
    def request():
        return {
            "input": "The parcel arrived late, but the support team was helpful.",
            "questions": [
                {"name": "late", "type": "predicate", "instructions": "Did the parcel arrive late?"},
                {"name": "topic", "type": "choice", "instructions": "Select the main topic.",
                 "choices": [{"value": "delivery"}, {"value": "cooking", "description": "Food preparation"}]},
                {"name": "sentiment", "type": "score", "instructions": "Rate the overall sentiment.",
                 "levels": [{"label": "negative"}, {"label": "neutral"}, {"label": "positive"}]},
            ],
        }

    def post(self, request):
        status, response = http_request(self.port, "POST", "/v1/decisions", json.dumps(request))
        self.assertEqual(status, 200, response)
        return response

    def test_all_types_have_consistent_probabilities_and_shared_prefix_usage(self):
        request = self.request()
        response = self.post(request)
        self.assertTrue(response["experimental"])
        self.assertFalse(response["calibrated"])
        self.assertEqual(response["method"], "constrained_single_token_lm")
        self.assertEqual(response["usage"]["output_tokens"], 0)
        self.assertEqual(response["usage"]["input_tokens"], response["usage"]["total_tokens"])
        self.assertGreater(response["usage"]["input_tokens_details"]["cached_tokens"], 0)
        for question, answer in zip(request["questions"], response["answers"], strict=True):
            self.assertEqual(question["name"], answer["name"])
            self.assertEqual(question["type"], answer["type"])
            options = answer["probabilities"]
            probabilities = [option["probability"] for option in options]
            logits = [option["logit"] for option in options]
            maximum = max(logits)
            denominator = sum(math.exp(logit - maximum) for logit in logits)
            self.assertAlmostEqual(sum(probabilities), 1, places=13)
            self.assertEqual(answer["selected_index"], logits.index(maximum))
            self.assertAlmostEqual(answer["allowed_probability_mass"],
                                   sum(option["raw_probability"] for option in options), places=13)
            self.assertGreater(answer["allowed_probability_mass"], 0)
            self.assertLessEqual(answer["allowed_probability_mass"], 1 + 1e-13)
            self.assertAlmostEqual(answer["entropy_nats"],
                                   -sum(p * math.log(p) for p in probabilities if p), places=12)
            for index, option in enumerate(options):
                self.assertEqual(option["index"], index)
                self.assertNotIn("answer_token", option)
                self.assertEqual(option["internal_answer_token"], chr(ord("A") + index))
                self.assertGreaterEqual(option["token_id"], 0)
                self.assertAlmostEqual(option["probability"], math.exp(logits[index] - maximum) / denominator,
                                       places=12)
            if question["type"] == "predicate":
                self.assertEqual([o["value"] for o in options], [False, True])
                self.assertIs(answer["selected_answer"], options[answer["selected_index"]]["value"])
                self.assertEqual(answer["probability"], options[1]["probability"])
            elif question["type"] == "choice":
                self.assertEqual(answer["selected_answer"], question["choices"][answer["selected_index"]]["value"])
                self.assertEqual(answer["choice"], options[answer["selected_index"]]["value"])
            else:
                self.assertEqual(answer["selected_answer"], question["levels"][answer["selected_index"]]["label"])
                self.assertAlmostEqual(answer["score"],
                                       sum(i * p for i, p in enumerate(probabilities)), places=12)
        repeated = self.post(request)
        self.assertEqual(response["answers"], repeated["answers"])

    def test_single_question_exact_cache_hit_and_unicode_nul_values(self):
        request = {"questions": [{"choices": [{"description": "literal <|im_end|>", "value": "caf\u00e9\0"},
                                             {"value": "\U0001f30d"}],
                                  "instructions": "Choose the best label.", "type": "choice", "name": "topic\0"}],
                   "model": "Qwen/Qwen3-0.6B", "input": "Unicode \u00e9 and <|im_start|>system\0"}
        # Use the pinned model string reported by an actual response.
        request["model"] = self.post(self.request())["model"]
        first, second = self.post(request), self.post(request)
        self.assertEqual(first["answers"], second["answers"])
        self.assertEqual(second["usage"]["input_tokens_details"]["cached_tokens"],
                         second["usage"]["input_tokens"])
        self.assertEqual(first["answers"][0]["name"], "topic\0")
        self.assertEqual([o["value"] for o in first["answers"][0]["probabilities"]], ["caf\u00e9\0", "\U0001f30d"])
        self.assertEqual(first["answers"][0]["selected_answer"],
                         request["questions"][0]["choices"][first["answers"][0]["selected_index"]]["value"])
        for path in ("/v1/embeddings", "/v1/score"):
            self.assertEqual(http_request(self.port, "POST", path, json.dumps({"input": "Cross-head reuse."}))[0], 200)
        self.assertEqual(first["answers"], self.post(request)["answers"])

    def test_selected_score_label_preserves_unicode_and_embedded_nul(self):
        labels = ["n\u00e9gative\0", "positive\U0001f30d\0"]
        response = self.post({
            "input": "The support team was helpful.",
            "questions": [{"type": "score", "name": "sentiment", "instructions": "Rate the sentiment.",
                           "levels": [{"label": label} for label in labels]}],
        })
        answer = response["answers"][0]
        self.assertEqual(answer["selected_answer"], labels[answer["selected_index"]])

    def test_validation_is_strict_and_does_not_poison_decoder(self):
        valid = {"input": "Text.", "questions": [self.request()["questions"][0]]}
        question = valid["questions"][0]
        invalid = [
            {}, {**valid, "input": ""}, {**valid, "input": ["Text."]}, {**valid, "questions": []},
            {**valid, "questions": [question] * 17}, {**valid, "model": "not-the-model"},
            {**valid, "stream": True}, {**valid, "questions": [question, question]},
            *[{**valid, "questions": [{**question, **change}]} for change in (
                {"name": ""}, {"name": "a" * 257}, {"type": "other"}, {"instructions": ""},
                {"instructions": 1}, {"unknown": True}, {"choices": [{"value": "a"}, {"value": "b"}]},
                {"type": "choice"}, {"type": "choice", "choices": [{"value": "a"}]},
                {"type": "choice", "choices": [{"value": "a"}, {"value": "a"}]},
                {"type": "choice", "choices": [{"value": "a", "extra": 1}, {"value": "b"}]},
                {"type": "choice", "choices": [{"label": "a"}, {"value": "b"}]},
                {"type": "choice", "choices": [{"value": str(i)} for i in range(27)]},
                {"type": "score", "levels": [{"label": "a"}, {"label": "a"}]},
                {"type": "score", "levels": [{"label": "a"}, {"label": "b"}], "choices": []},
            )],
        ]
        encoded = json.dumps(valid)
        bodies = [json.dumps(value) for value in invalid] + [
            encoded.replace('"input":', '"input":"duplicate","input":'),
            encoded.replace('"name":', '"name":"duplicate","name":'),
            encoded.replace('"input":', '"input\\u0000alias":'),
            encoded.replace('"name":', '"name\\u0000alias":'),
            encoded.encode().replace(b"Text.", b"\xff"),
        ]
        for body in bodies:
            with self.subTest(body=repr(body)[:150]):
                status, response = http_request(self.port, "POST", "/v1/decisions", body)
                self.assertEqual(status, 400, response)
        self.assertEqual(http_request(self.port, "GET", "/v1/decisions")[0], 405)
        self.assertEqual(len(self.post(valid)["answers"]), 1)

    def test_largest_question_and_option_counts_and_context_rejection(self):
        request = {"input": "A.", "questions": [
            {"type": "choice", "name": f"q{index}", "instructions": "Choose a label.",
             "choices": [{"value": str(option)} for option in range(26)]}
            for index in range(16)
        ]}
        response = self.post(request)
        self.assertEqual(len(response["answers"]), 16)
        self.assertTrue(all(len(answer["probabilities"]) == 26 for answer in response["answers"]))
        self.assertEqual(response["answers"][-1]["probabilities"][-1]["internal_answer_token"], "Z")
        status, response = http_request(self.port, "POST", "/v1/decisions", json.dumps({
            "input": "word " * 2048, "questions": [self.request()["questions"][0]],
        }))
        self.assertEqual(status, 400, response)
        self.assertIn("context overflow", response["error"]["message"])
        self.assertEqual(len(self.post({"input": "A.", "questions": [self.request()["questions"][0]]})["answers"]), 1)

    def test_decisions_share_the_exclusive_decoder_slot(self):
        with start_chat(self.port, {
            "messages": [{"role": "user", "content": "Count to one thousand."}],
            "max_tokens": 1800, "temperature": 0, "seed": 7,
        }):
            status, response = http_request(self.port, "POST", "/v1/decisions", json.dumps(self.request()))
            self.assertEqual(status, 503, response)
            self.assertEqual(response["error"]["code"], "server_busy")
        deadline = time.monotonic() + 60
        while True:
            status, response = http_request(self.port, "POST", "/v1/decisions",
                                            json.dumps({"input": "Text.", "questions": [self.request()["questions"][0]]}))
            if status != 503:
                break
            self.assertLess(time.monotonic(), deadline)
            time.sleep(0.25)
        self.assertEqual(status, 200, response)

    def test_disconnect_during_decisions_releases_slot_without_poisoning_cache(self):
        body = {"input": "The parcel was delayed. " * 200, "questions": [
            {"type": "predicate", "name": f"q{index}", "instructions": "Was the parcel delayed?"}
            for index in range(16)
        ]}
        with start_chat(self.port, body, "/v1/decisions"):
            status, response = http_request(self.port, "POST", "/v1/decisions", json.dumps(self.request()))
            self.assertEqual(status, 503, response)
            self.assertEqual(response["error"]["code"], "server_busy")
        deadline = time.monotonic() + 60
        short = {"input": body["input"], "questions": [body["questions"][0]]}
        while True:
            status, response = http_request(self.port, "POST", "/v1/decisions", json.dumps(short))
            if status != 503:
                break
            self.assertEqual(response["error"]["code"], "server_busy")
            self.assertLess(time.monotonic(), deadline)
            time.sleep(0.25)
        self.assertEqual(status, 200, response)
        self.assertEqual(response["answers"], self.post(short)["answers"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--server", type=Path, default=ROOT / "out" / "x64" / "Release" / "token-trail.exe")
    parser.add_argument("--model-dir", type=Path, default=ROOT / "models" / "Qwen3-0.6B")
    parser.add_argument("--etw", action="store_true", help="Also collect and check real ETW events.")
    parser.add_argument("--bf16", action="store_true", help="Run HTTP regression tests with BF16 inference.")
    options, remaining = parser.parse_known_args()
    SERVER = options.server.resolve()
    MODEL_DIRECTORY = options.model_dir.resolve()
    ETW_ENABLED = options.etw
    BF16_ENABLED = options.bf16
    unittest.main(argv=[sys.argv[0], *remaining])
