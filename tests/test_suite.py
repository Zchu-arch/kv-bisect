import contextlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import io
import json
from pathlib import Path
import shutil
import tempfile
import threading
import unittest
from unittest.mock import patch
import xml.etree.ElementTree as ET

from kv_bisect.chat_http import chat_client, _stream_answer
from kv_bisect.cli import main
from kv_bisect.rag import capture_chat
from kv_bisect.suite import load_suite, run_suite


class SuiteTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name) / "suite"
        shutil.copytree(Path(__file__).resolve().parents[1] / "examples/rag-chat/tesla", self.root)
        self.manifest = self.root / "suite.json"

    @staticmethod
    def complete(body):
        if body["messages"][0]["content"].startswith("Answer only if"):
            return "1874" if "[Document 1]" in body["messages"][1]["content"] else "UNKNOWN"
        return "1879"

    def cmd(self, *args):
        with contextlib.redirect_stdout(io.StringIO()) as stream, contextlib.redirect_stderr(io.StringIO()):
            try:
                status = main([str(arg) for arg in args])
            except SystemExit as exc:
                return exc.code, None
        return status, stream.getvalue()

    def test_preflight_and_reports_on_pass_mismatch_and_error(self):
        check = self.cmd("suite", "check", self.manifest)
        self.assertEqual((check[0], json.loads(check[1])["planned_calls"]), (0, 8))
        self.assertEqual(run_suite(load_suite(self.manifest), self.complete)["exit_code"], 0)
        paths = [self.root / n for n in ("out.json", "out.xml", "out.html")]
        opts = ["suite", "run", self.manifest, "--base-url", "http://localhost/v1", "--json-out", paths[0],
                "--junit", paths[1], "--html", paths[2]]
        with patch("kv_bisect.suite_cli.chat_client", return_value=lambda _: "<unexpected>") as client:
            self.assertEqual(self.cmd(*opts, "--max-calls", 7)[0], 2)
            self.assertEqual(self.cmd(*opts, "--json-out", self.root / "fix.txt")[0], 2)
            client.assert_not_called()
            self.assertEqual(self.cmd(*opts)[0], 1)
        self.assertEqual(json.loads(paths[0].read_text())["counts"]["failed"], 2)
        self.assertEqual(len(ET.parse(paths[1]).findall(".//failure")), 2)
        self.assertIn("&lt;unexpected&gt;", paths[2].read_text(encoding="utf-8"))
        def partial_outage(body):
            if body["messages"][0]["content"].startswith("Answer only if"):
                return self.complete(body)
            raise OSError("service unavailable")
        with patch("kv_bisect.suite_cli.chat_client", return_value=partial_outage):
            self.assertEqual(self.cmd(*opts)[0], 2)
        report = json.loads(paths[0].read_text())
        self.assertEqual((report["counts"], report["calls"]), ({"error": 1, "failed": 0, "passed": 1}, 5))
        self.assertEqual(len(ET.parse(paths[1]).findall(".//error")), 1)

    def test_invalid_late_case_never_calls_endpoint(self):
        manifest = json.loads(self.manifest.read_text())
        for mutation in ({"system_prompt_file": "../elsewhere"}, {"name": manifest["cases"][0]["name"]},
                         {"reduced_answers": "typo"}, {"bundle": "missing.json"}):
            bad = json.loads(json.dumps(manifest))
            bad["cases"][-1].update(mutation)
            self.manifest.write_text(json.dumps(bad))
            with patch("kv_bisect.suite_cli.chat_client") as client:
                self.assertEqual(self.cmd("suite", "run", self.manifest, "--base-url", "http://localhost")[0], 2)
                client.assert_not_called()

    def test_initialize_and_export(self):
        dest_example = self.root / "starter"
        self.assertEqual(self.cmd("suite", "example", dest_example)[0], 0)
        self.assertEqual(self.cmd("suite", "check", dest_example / "suite.json")[0], 0)
        self.assertEqual(self.cmd("suite", "example", dest_example)[0], 2)
        new = self.root / "other.json"
        self.assertEqual(self.cmd("suite", "init", new, self.root / "case.json")[0], 0)
        self.assertEqual(self.cmd("suite", "init", new, self.root / "case.json")[0], 2)
        self.assertEqual(load_suite(new).cases[0].expected["full"], "1879")
        dest = self.root / "promptfoo"
        self.assertEqual(self.cmd("suite", "export-promptfoo", self.manifest, "--out", dest)[0], 0)
        cfg = json.loads((dest / "promptfooconfig.json").read_text())
        records = json.loads((dest / "requests.json").read_text())
        self.assertEqual({row["vars"]["target"] for row in cfg["tests"]}, set(records))
        for record in records.values():
            self.assertEqual(self.complete(record["request"]), record["expected"])
        self.assertEqual(self.cmd("suite", "export-promptfoo", self.manifest, "--out", dest)[0], 2)

    def test_first_mode_stops_without_claiming_complete_coverage(self):
        request = json.loads((self.root / "case.json").read_text())["request"]
        def complete(body):
            return "wrong" if "[Document 4]" in body["messages"][1]["content"] else "correct"
        first = capture_chat(request, None, "wrong", complete, search="first")
        coverage = capture_chat(request, None, "wrong", complete)
        self.assertEqual(first["indices"], [3])
        self.assertLess(first["calls"], coverage["calls"])
        self.assertFalse(first["diagnosis"]["witnesses_complete"])
        self.assertEqual(first["diagnosis"]["status"], "diagnosed")


class StreamTests(unittest.TestCase):
    def events(self, text, reason="stop"):
        delta = {"index": 0, "delta": {"content": text}, "finish_reason": reason}
        return ("data: " + json.dumps({"choices": [delta]}, ensure_ascii=False) + "\n\n").encode()

    def test_usage_keepalives_unicode_and_terminal_frames_over_http(self):
        data = (b": keepalive\r\n\r\n" + self.events(" \u96ea", None) + self.events("!") +
                b'data: {"choices":[],"usage":{"total_tokens":10}}\n\ndata: [DONE]\n\n')
        observed = []
        class StreamHandler(BaseHTTPRequestHandler):
            def do_POST(self):
                observed.append(json.loads(self.rfile.read(int(self.headers["Content-Length"]))))
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream; charset=utf-8")
                self.end_headers()
                self.wfile.write(data)
            def log_message(self, *args):
                pass
        with ThreadingHTTPServer(("127.0.0.1", 0), StreamHandler) as server:
            worker = threading.Thread(target=server.handle_request)
            worker.start()
            body = {"stream": True, "stream_options": {"include_usage": True}}
            try:
                self.assertEqual(chat_client(f"http://127.0.0.1:{server.server_port}/v1")(body), " \u96ea!")
            finally:
                worker.join(3)
            self.assertEqual(observed, [body])

    def test_incomplete_streams_never_count_as_model_answers(self):
        for raw in (self.events("yes"), self.events("yes", None) + b"data: [DONE]\n\n",
                    self.events("yes", "length") + b"data: [DONE]\n\n",
                    b'data: {"error":{"message":"unavailable"}}\n\n',
                    b'data: {"choices":[{"delta":{"tool_calls":[{}]},"finish_reason":null}]}\n\n'):
            with self.subTest(raw=raw), self.assertRaises(ValueError):
                _stream_answer(io.BytesIO(raw))
