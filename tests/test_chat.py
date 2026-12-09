"""Exercise the production chat formatter and tool parser without a model or GPU."""

import ctypes
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[1]


class ChatPrompt(ctypes.Structure):
    _fields_ = [
        ("text", ctypes.c_void_p),
        ("length", ctypes.c_size_t),
        ("tools", ctypes.c_void_p),
    ]


class ChatTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        directory = tempfile.TemporaryDirectory(prefix="token-trail-chat-tests-")
        cls.addClassCleanup(directory.cleanup)
        directory = Path(directory.name)
        sources = [
            ROOT / "src" / "inference" / "chat.c", ROOT / "src" / "inference" / "json_input.c",
            ROOT / "src" / "vendor" / "cjson" / "cJSON.c",
            ROOT / "src" / "vendor" / "utf8proc" / "utf8proc.c",
        ]
        command = [
            "cl", "/nologo", "/std:c17", "/utf-8", "/w", "/MD", "/LD",
            "/DUTF8PROC_EXPORTS", "/D_CRT_SECURE_NO_WARNINGS",
            f"/I{ROOT / 'src' / 'inference'}", f"/I{ROOT / 'src' / 'vendor' / 'cjson'}",
            f"/I{ROOT / 'src' / 'vendor' / 'utf8proc'}",
            *map(str, sources), "/Fe:chat-tests.dll", "/link", "bcrypt.lib",
            "/EXPORT:chat_format", "/EXPORT:chat_prompt_free",
            "/EXPORT:chat_parse_tool_calls", "/EXPORT:cJSON_Parse",
            "/EXPORT:cJSON_Delete", "/EXPORT:cJSON_PrintUnformatted",
            "/EXPORT:cJSON_free",
        ]
        environment = os.environ.copy()
        if shutil.which("cl") is None:
            installer = Path(os.environ["ProgramFiles(x86)"]) / "Microsoft Visual Studio" / "Installer"
            installation = subprocess.check_output([
                str(installer / "vswhere.exe"), "-latest", "-products", "*",
                "-requires", "Microsoft.VisualStudio.Component.VC.Tools.x86.x64",
                "-property", "installationPath",
            ], text=True).strip()
            if not installation:
                raise RuntimeError("Visual Studio C++ build tools are required.")
            environment["PATH"] = str(installer) + os.pathsep + environment["PATH"]
            setup = Path(installation) / "VC" / "Auxiliary" / "Build" / "vcvars64.bat"
            command = (
                f'"{os.environ["ComSpec"]}" /d /s /c '
                f'"call "{setup}" >nul && {subprocess.list2cmdline(command)}"'
            )
        build = subprocess.run(command, cwd=directory, env=environment, capture_output=True, text=True)
        if build.returncode:
            raise AssertionError(build.stdout + build.stderr)
        cls.library = ctypes.CDLL(str(directory / "chat-tests.dll"))
        cls.addClassCleanup(cls.unload_library)
        cls.library.cJSON_Parse.argtypes = [ctypes.c_char_p]
        cls.library.cJSON_Parse.restype = ctypes.c_void_p
        cls.library.cJSON_Delete.argtypes = [ctypes.c_void_p]
        cls.library.cJSON_PrintUnformatted.argtypes = [ctypes.c_void_p]
        cls.library.cJSON_PrintUnformatted.restype = ctypes.c_void_p
        cls.library.cJSON_free.argtypes = [ctypes.c_void_p]
        cls.library.chat_format.argtypes = [
            ctypes.c_char_p, ctypes.c_size_t, ctypes.c_bool,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.POINTER(ChatPrompt), ctypes.c_char_p,
        ]
        cls.library.chat_format.restype = ctypes.c_bool
        cls.library.chat_prompt_free.argtypes = [ctypes.POINTER(ChatPrompt)]
        cls.library.chat_parse_tool_calls.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.POINTER(ctypes.c_size_t),
            ctypes.POINTER(ctypes.c_void_p), ctypes.c_char_p,
        ]
        cls.library.chat_parse_tool_calls.restype = ctypes.c_bool

    @classmethod
    def unload_library(cls):
        kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel.FreeLibrary.argtypes = [ctypes.c_void_p]
        if not kernel.FreeLibrary(cls.library._handle):
            raise ctypes.WinError(ctypes.get_last_error())
        del cls.library

    def json_value(self, value):
        pointer = self.library.cJSON_Parse(json.dumps(value, ensure_ascii=False).encode("utf-8"))
        self.assertTrue(pointer)
        self.addCleanup(self.library.cJSON_Delete, pointer)
        return pointer

    def format(self, messages, tools=None, choice=None, thinking=False, valid=True):
        source = json.dumps(messages, ensure_ascii=False).encode("utf-8")
        prompt = ChatPrompt()
        self.addCleanup(self.library.chat_prompt_free, ctypes.byref(prompt))
        error = ctypes.create_string_buffer(1024)
        success = self.library.chat_format(
            source, len(source), thinking,
            self.json_value(tools) if tools is not None else None,
            self.json_value(choice) if choice is not None else None,
            ctypes.byref(prompt), error,
        )
        self.assertEqual(success, valid, error.value.decode("utf-8"))
        if not valid:
            self.assertTrue(error.value)
            self.assertFalse(prompt.text)
            self.assertFalse(prompt.tools)
            return None
        return ctypes.string_at(prompt.text, prompt.length).decode("utf-8"), prompt

    @staticmethod
    def tools():
        return [{"type": "function", "function": {
            "name": "lookup", "description": "Retrieve a value.",
            "parameters": {"type": "object", "properties": {"key": {"type": "string"}}},
        }}]

    @staticmethod
    def call(identifier="call_1", arguments='{"key":"value"}'):
        return {"id": identifier, "type": "function", "function": {
            "name": "lookup", "arguments": arguments,
        }}

    def parse(self, text, enabled=True):
        content = ctypes.create_string_buffer(text.encode("utf-8"))
        length = ctypes.c_size_t(len(text.encode("utf-8")))
        calls = ctypes.c_void_p()
        error = ctypes.create_string_buffer(1024)
        self.assertTrue(self.library.chat_parse_tool_calls(
            self.json_value(self.tools()) if enabled else None, content,
            ctypes.byref(length), ctypes.byref(calls), error,
        ), error.value.decode("utf-8"))
        self.addCleanup(self.library.cJSON_Delete, calls)
        decoded = None
        if calls.value:
            serialized = self.library.cJSON_PrintUnformatted(calls)
            self.assertTrue(serialized)
            try:
                decoded = json.loads(ctypes.string_at(serialized))
            finally:
                self.library.cJSON_free(serialized)
        return content.raw[:length.value].decode("utf-8"), decoded

    def test_tools_header_and_text_only_prompt(self):
        messages = [{"role": "system", "content": "Be accurate."},
                    {"role": "user", "content": "Caf\u00e9\x00after"}]
        ordinary, _ = self.format(messages)
        self.assertEqual(ordinary, (
            "<|im_start|>system\nBe accurate.<|im_end|>\n"
            "<|im_start|>user\nCaf\u00e9\x00after<|im_end|>\n"
            "<|im_start|>assistant\n<think>\n\n</think>\n\n"
        ))
        rendered, prompt = self.format(messages, self.tools(), "auto")
        self.assertTrue(prompt.tools)
        self.assertIn(
            "<|im_start|>system\nBe accurate.\n\n# Tools\n\n"
            "You may call one or more functions to assist with the user query.", rendered,
        )
        self.assertIn("\n<tools>\n" + json.dumps(self.tools()[0], ensure_ascii=False) + "\n</tools>", rendered)
        self.assertTrue(rendered.endswith(ordinary.split("<|im_start|>user", 1)[1]))
        disabled, prompt = self.format(messages, self.tools(), "none")
        self.assertEqual(disabled, ordinary)
        self.assertFalse(prompt.tools)

    def test_multiple_tool_results_and_assistant_reasoning_match_template(self):
        messages = [
            {"role": "user", "content": "Look up two keys."},
            {"role": "assistant", "content": None, "reasoning_content": "\nI need both.\n",
             "tool_calls": [self.call(), self.call("call_2", '{"key":"other"}')]},
            {"role": "tool", "tool_call_id": "call_2", "content": "Second\x00value"},
            {"role": "tool", "tool_call_id": "call_1", "content": "First value"},
        ]
        rendered, _ = self.format(messages, thinking=True)
        self.assertEqual(rendered, (
            "<|im_start|>user\nLook up two keys.<|im_end|>\n"
            "<|im_start|>assistant\n<think>\nI need both.\n</think>\n\n"
            '<tool_call>\n{"name": "lookup", "arguments": {"key":"value"}}\n</tool_call>\n'
            '<tool_call>\n{"name": "lookup", "arguments": {"key":"other"}}\n</tool_call><|im_end|>\n'
            "<|im_start|>user\n<tool_response>\nSecond\x00value\n</tool_response>"
            "\n<tool_response>\nFirst value\n</tool_response><|im_end|>\n"
            "<|im_start|>assistant\n"
        ))

    def test_invalid_tool_definitions_choices_and_history(self):
        user = {"role": "user", "content": "Look up a key."}
        for tools, choice in (
            ({}, None), ([{}], None), (self.tools() * 2, None),
            (self.tools(), "required"), (self.tools(), {"type": "function"}),
            ([{"type": "function", "function": {"name": "bad name"}}], None),
            ([{"type": "function", "function": {"name": "lookup", "strict": True}}], None),
        ):
            with self.subTest(tools=tools, choice=choice):
                self.format([user], tools, choice, valid=False)
        assistant = {"role": "assistant", "content": None, "tool_calls": [self.call()]}
        for messages in (
            [{"role": "assistant", "content": None}, user],
            [{"role": "tool", "content": "orphan", "tool_call_id": "call_1"}],
            [user, assistant, user],
            [user, assistant, {"role": "tool", "content": "bad", "tool_call_id": "unknown"}],
            [user, assistant, {"role": "tool", "content": "ok", "tool_call_id": "call_1"},
             {"role": "tool", "content": "duplicate", "tool_call_id": "call_1"}],
            [user, {**assistant, "tool_calls": [self.call(arguments="[]")]}, user],
        ):
            with self.subTest(messages=messages):
                self.format(messages, valid=False)

    def test_generated_multiple_calls_preserve_json_arguments_and_text(self):
        first = '{"key":"Caf\\u00e9","literal":"</tool_call>","nul":"\\u0000"}'
        text = (
            'Before\n<tool_call>\n{"name":"lookup","arguments":' + first + '}\n</tool_call>\n'
            '<tool_call>{"arguments":{"key":"other"},"name":"lookup"}</tool_call>\nAfter'
        )
        content, calls = self.parse(text)
        self.assertEqual(content, "Before\n\n\nAfter")
        self.assertEqual(len(calls), 2)
        self.assertNotEqual(calls[0]["id"], calls[1]["id"])
        self.assertTrue(all(call["id"].startswith("call_") for call in calls))
        self.assertEqual(calls[0]["function"]["arguments"], first)
        self.assertEqual(json.loads(calls[1]["function"]["arguments"]), {"key": "other"})

    def test_malformed_unknown_and_disabled_calls_remain_plain_text(self):
        valid = '<tool_call>{"name":"lookup","arguments":{}}</tool_call>'
        for text, enabled in (
            ("<tool_call>", True),
            (valid[:-5], True),
            ('<tool_call>{"name":"lookup","arguments":[]}</tool_call>', True),
            ('<tool_call>{"name":"unknown","arguments":{}}</tool_call>', True),
            ('<tool_call>{"name":"lookup","name":"other","arguments":{}}</tool_call>', True),
            ('<tool_call>{"name\\u0000suffix":"lookup","arguments":{}}</tool_call>', True),
            ('<tool_call>{"name":"lookup\\u0000suffix","arguments":{}}</tool_call>', True),
            ('<tool_call>{"name":"lookup","arguments":{"value":01}}</tool_call>', True),
            (valid + '\n<tool_call>{"name":', True),
            (valid, False),
        ):
            with self.subTest(text=text, enabled=enabled):
                self.assertEqual(self.parse(text, enabled), (text, None))


if __name__ == "__main__":
    unittest.main()
