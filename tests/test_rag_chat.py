"""End-to-end checks against an in-process Chat Completions HTTP fixture."""
import contextlib
from copy import deepcopy
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import io
import json
from pathlib import Path
import tempfile
from threading import Thread
import unittest
from unittest.mock import patch

from kv_bisect.cli import main
from kv_bisect.rag import PassageRequest, capture_chat


PASSAGES = ["[Document 2]\r\n报销 “甲”\r\n\r\n", "[Document 4]\r\n弯引号\\n\r\n",
            "[Document 10]\r\n字面 🙂\r\n"]
PREFIX = "以下是原样文本：\n"
SUFFIX = "Question: Which policy applies?\r\n\tAnswer:"


def request_body():
    return {
        "model": "fixture-model",
        "messages": [
            {"role": "system", "content": "Answer in one line."},
            {"role": "user", "content": PREFIX + "".join(PASSAGES) + SUFFIX, "name": "requester"},
        ],
        "temperature": 0,
        "seed": 42,
        "max_tokens": 81,
        "stop": ["\n", "END"],
        "response_format": {"type": "text"},
        "metadata": {"release": "冬"},
    }


def response(answer):
    return {"choices": [{"finish_reason": "stop", "message": {"role": "assistant", "content": answer}}]}


class Handler(BaseHTTPRequestHandler):
    def do_POST(self):
        size = int(self.headers["Content-Length"])
        body = json.loads(self.rfile.read(size))
        self.server.calls.append((self.path, self.headers.get("Authorization"), body))
        if self.server.redirect:
            self.send_response(307)
            self.send_header("Location", "/redirect-target")
            self.end_headers()
            return
        data = json.dumps(self.server.reply(body)).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, format, *args):
        pass


class RagChatTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        thread = Thread(target=cls.server.serve_forever, kwargs={"poll_interval": 0.025}, daemon=True)
        thread.start()
        cls.addClassCleanup(thread.join)
        cls.addClassCleanup(cls.server.server_close)
        cls.addClassCleanup(cls.server.shutdown)
        cls.base = f"http://127.0.0.1:{cls.server.server_port}/v1"

    def setUp(self):
        self.server.calls = []
        self.server.redirect = False
        self.source = request_body()

        def answer(body):
            content = body["messages"][1]["content"]
            reaches_error = PASSAGES[0] in content and PASSAGES[2] in content
            return response(" Wrong Answer\n" if reaches_error else "OK")
        self.server.reply = answer
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        directory = Path(temporary.name)
        self.input = directory / "input.json"
        self.out = directory / "bundle.json"
        self.reduced = directory / "reduced.json"
        self.parts = directory / "parts.json"
        self.system_prompt = directory / "replacement.txt"
        self.input.write_text(json.dumps(self.source), encoding="utf-8")
        self.parts.write_text(json.dumps(PASSAGES), encoding="utf-8")
        self.system_prompt.write_text("新的 system prompt。", encoding="utf-8")
        self.env = patch.dict("os.environ", {"OPENAI_API_KEY": "offline-fixture-only"})
        self.env.start()
        self.addCleanup(self.env.stop)

    def cli(self, args):
        stdout = io.StringIO()
        with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(io.StringIO()):
            try:
                code = main([str(a) for a in args])
            except SystemExit as e:
                code = e.code
        return code, json.loads(stdout.getvalue()) if stdout.getvalue().strip() else None

    def capture(self, *opts):
        return self.cli(["rag-capture", self.input, "--base-url", self.base,
                         "--wrong-answer", "wrong answer", "--out", self.out, *opts])

    def replay(self, *opts):
        return self.cli(["rag-replay", self.out, "--base-url", self.base, *opts])

    def test_native_requests_and_minimized_output_retain_all_other_data(self):
        for options in ((), ("--passages", self.parts, "--message-index", 1)):
            with self.subTest(options=options):
                self.server.calls.clear()
                code, report = self.capture(*options, "--reduced-out", self.reduced)
                self.assertEqual(code, 0)
                self.assertEqual(report["calls"], 10)  # all eight subsets plus two fresh checks
                self.assertEqual(report["witnesses"], [[0, 2]])
                self.assertEqual([x["index"] for x in report["full_deletions"] if not x["reproduces"]], [0, 2])
                requests = [req for _, _, req in self.server.calls]
                self.assertEqual(requests[0], self.source)
                for path, auth, req in self.server.calls:
                    self.assertEqual(path, "/v1/chat/completions")
                    self.assertEqual(auth, "Bearer offline-fixture-only")
                    content = req["messages"][1]["content"]
                    self.assertTrue(content.startswith(PREFIX) and content.endswith(SUFFIX))
                    selected = [p for p in PASSAGES if p in content]
                    self.assertEqual(content, PREFIX + "".join(selected) + SUFFIX)
                    original = deepcopy(self.source)
                    original["messages"][1]["content"] = content
                    self.assertEqual(req, original)
                minimal = json.loads(self.reduced.read_text(encoding="utf-8"))
                self.assertEqual(minimal["messages"][1]["content"], PREFIX+PASSAGES[0]+PASSAGES[2]+SUFFIX)
                self.assertEqual(json.loads(self.input.read_text(encoding="utf-8")), self.source)
                text = self.out.read_text(encoding="utf-8")
                self.assertNotIn("offline-fixture-only", text)
                self.assertNotIn(self.base, text)
                self.assertEqual(json.loads(text)["request"], self.source)

    def test_custom_passages_and_ambiguous_spans(self):
        source = request_body()
        source["messages"][1]["content"] = "pre/ α字 / β🙂 /post"
        mapped = PassageRequest(source, ["α字", "β🙂"])
        self.assertEqual(mapped.candidate([0])["messages"][1]["content"], "pre/ α字 /  /post")
        for text, parts in (("XX", ["X"]), ("abc", ["ab", "bc"]), ("b a", ["a", "b"]),
                            ("abc", ["x"]), ("abc", ["abc", "abc"])):
            with self.subTest(text=text, parts=parts), self.assertRaises(ValueError):
                source["messages"][1]["content"] = text
                PassageRequest(source, parts)
        source["messages"] = [self.source["messages"][1].copy() for _ in range(2)]
        with self.assertRaises(ValueError):
            PassageRequest(source)
        self.assertEqual(PassageRequest(source, message_index=1).message_index, 1)
        source["messages"][1]["content"] += "\nQuestion: conflicting question?"
        with self.assertRaises(ValueError):
            PassageRequest(source, message_index=1)

    def test_empty_witness_and_budget_exhaustion(self):
        code, report = self.capture("--max-calls", 3)
        self.assertEqual((code, report["bundle_saved"], len(self.server.calls)), (1, False, 1))
        self.assertFalse(self.out.exists())
        self.server.calls.clear()
        self.assertEqual(self.capture("--max-calls", 2)[0], 2)
        self.assertEqual(self.server.calls, [])
        self.server.reply = lambda _: response("wrong answer")
        code, report = self.capture("--reduced-out", self.reduced)
        self.assertEqual((code, report["status"], report["selected_indices"]), (0, "empty_reproduces", []))
        minimal = json.loads(self.reduced.read_text(encoding="utf-8"))
        self.assertEqual(minimal["messages"][1]["content"], PREFIX + SUFFIX)

    def test_seven_passages_require_130_calls_for_exhaustive_search_and_fresh_replays(self):
        spans = [f"<passage-{i}>正文</passage-{i}>\n" for i in range(7)]
        body = request_body()
        body["messages"][1]["content"] = PREFIX + "".join(spans) + SUFFIX
        observed = []

        def complete(req):
            text = req["messages"][1]["content"]
            observed.append(text)
            return "wrong" if spans[0] in text and spans[-1] in text else "ok"

        limited = capture_chat(body, spans, "wrong", complete)
        self.assertFalse(limited["diagnosis"]["exhaustive"])
        self.assertEqual(limited["calls"], len(observed))
        self.assertLessEqual(limited["calls"], 128)
        observed.clear()
        exact = capture_chat(body, spans, "wrong", complete, max_calls=130)
        self.assertTrue(exact["diagnosis"]["exhaustive"])
        self.assertEqual(exact["indices"], [0, 6])
        self.assertEqual(exact["calls"], 130)
        self.assertEqual(len(observed), 130)

    def test_replay_uses_fresh_full_and_reduced_checks_with_separate_expectations(self):
        self.assertEqual(self.capture()[0], 0)
        captured = self.out.read_bytes()
        self.assertEqual(self.replay()[0], 0)
        self.assertEqual(self.replay("--expect-answer", "correct")[0], 1)
        self.server.calls.clear()

        def patched(body):
            self.assertEqual(body["model"], "updated")
            self.assertEqual(body["messages"][0]["content"], "新的 system prompt。")
            return response("correct" if PASSAGES[1] in body["messages"][1]["content"] else "abstain")
        self.server.reply = patched
        opts = ["--expect-answer", "correct", "--reduced-answer", "abstain", "--model", "updated",
                "--system-prompt-file", self.system_prompt]
        self.assertEqual(self.replay(*opts)[0], 0)
        self.assertEqual(len(self.server.calls), 4)
        self.assertEqual(self.out.read_bytes(), captured)
        self.server.reply = lambda _: {"choices": []}
        self.assertEqual(self.replay(*opts)[0], 2)

    def test_refused_partial_and_nontxt_responses_never_become_negative_observations(self):
        cases = [
            {"finish_reason": "length", "message": {"content": "wrong answer"}},
            {"finish_reason": None, "message": {"content": "wrong answer"}},
            {"message": {"content": "wrong answer"}},
            {"finish_reason": "stop", "message": {"content": "wrong answer", "refusal": "declined"}},
            {"finish_reason": "stop", "message": {"content": [{"type": "text", "text": "wrong answer"}]}},
            {"finish_reason": "tool_calls", "message": {"content": "wrong answer", "tool_calls": [{}]}},
            {"finish_reason": "stop", "message": {"content": ""}},
        ]
        for choice in cases:
            with self.subTest(choice=choice):
                self.server.reply = lambda _, c=choice: {"choices": [c]}
                self.assertEqual(self.capture()[0], 2)
                self.assertFalse(self.out.exists())
        self.server.calls.clear()
        self.server.redirect = True
        self.assertEqual(self.capture()[0], 2)
        self.assertEqual([path for path, _, _ in self.server.calls], ["/v1/chat/completions"])

    def test_unstable_reproduction_keeps_existing_outputs_untouched(self):
        self.out.write_text("previous case", encoding="utf-8")
        self.reduced.write_text("previous reduced", encoding="utf-8")

        def answers(body):
            text = body["messages"][1]["content"]
            fails = PASSAGES[0] in text and PASSAGES[2] in text
            if len(self.server.calls) > 8:
                fails = False
            return response("wrong answer" if fails else "different")
        self.server.reply = answers
        code, report = self.capture("--reduced-out", self.reduced)
        self.assertEqual(code, 1)
        self.assertEqual(report["status"], "unstable_reproduction")
        self.assertFalse(report["bundle_saved"])
        self.assertEqual(self.out.read_text(), "previous case")
        self.assertEqual(self.reduced.read_text(), "previous reduced")

    def test_ambiguous_system_override_fails_without_contacting_server(self):
        self.assertEqual(self.capture()[0], 0)
        record = json.loads(self.out.read_text(encoding="utf-8"))
        record["request"]["messages"].append({"role": "system", "content": "Second system message."})
        self.out.write_text(json.dumps(record), encoding="utf-8")
        self.server.calls.clear()
        self.assertEqual(self.replay("--system-prompt-file", self.system_prompt)[0], 2)
        self.assertEqual(self.server.calls, [])

    def test_outputs_and_auth_fields_are_validated_before_api_calls(self):
        for opts in (("--reduced-out", self.input), ("--reduced-out", self.out),
                     ("--passages", self.parts, "--reduced-out", self.parts)):
            with self.subTest(opts=opts):
                self.assertEqual(self.capture(*opts)[0], 2)
        self.input.write_text(json.dumps({**self.source, "api_key": "inline-fixture-only"}), encoding="utf-8")
        self.assertEqual(self.capture()[0], 2)
        self.assertEqual(self.server.calls, [])
        self.assertFalse(self.out.exists())
