"""Checks for the JSON HTTP client shared by the example notebooks."""

import contextlib
from http.server import BaseHTTPRequestHandler, HTTPServer
import importlib.util
import json
from pathlib import Path
import threading
import unittest
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("notebook_http_client", ROOT / "requests" / "http_client.py")
http_client = importlib.util.module_from_spec(spec)
spec.loader.exec_module(http_client)


@contextlib.contextmanager
def responding_server(status=200, response=None):
    received = {}
    response = {"result": "ok"} if response is None else response

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            received["path"] = self.path
            received["content_type"] = self.headers["Content-Type"]
            received["body"] = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            body = json.dumps(response, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, format, *args):
            pass

    with HTTPServer(("127.0.0.1", 0), Handler) as server:
        thread = threading.Thread(target=server.serve_forever)
        thread.start()
        try:
            yield f"http://127.0.0.1:{server.server_port}", received
        finally:
            server.shutdown()
            thread.join()


class HttpClientTests(unittest.TestCase):
    def test_posts_json_and_preserves_unicode_and_embedded_nul(self):
        payload = {"input": "caf\u00e9\0"}
        expected = {"answer": "\U0001f30d"}
        with responding_server(response=expected) as (base_url, received):
            actual = http_client.post("/v1/score", payload, base_url=base_url + "/")
        self.assertEqual(actual, expected)
        self.assertEqual(received, {
            "path": "/v1/score", "content_type": "application/json", "body": payload,
        })

    def test_uses_environment_address(self):
        with responding_server() as (base_url, received):
            with patch.dict("os.environ", {"TOKEN_TRAIL_URL": base_url}):
                self.assertEqual(http_client.post("v1/embeddings", {"input": "Text"}), {"result": "ok"})
        self.assertEqual(received["path"], "/v1/embeddings")

    def test_http_failure_includes_server_error_and_does_not_return_none(self):
        error = {"error": {"message": "Input exceeds the context limit."}}
        with responding_server(status=400, response=error) as (base_url, _):
            with self.assertRaisesRegex(RuntimeError, "HTTP 400.*Input exceeds the context limit"):
                http_client.post("/v1/score", {"input": "Text"}, base_url=base_url)


if __name__ == "__main__":
    unittest.main()
