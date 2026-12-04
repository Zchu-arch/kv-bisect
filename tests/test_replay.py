import contextlib
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest

from kv_bisect.cli import main
from kv_bisect.replay import RecordArray


class ReplayTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.input = self.root / "input.json"
        self.bundle = self.root / "data.json"
        self.check = self.root / "check.py"
        self.check.write_text(
            "import json, sys\n"
            "q = json.load(sys.stdin)\n"
            "assert q['fixed_field'] == '雪'\n"
            "items = q['payload'][0]['a/b']['~']\n"
            "ids = [r['id'] for r in items]\n"
            "verdict = 'reproduced' if ids.count(9) == 2 else 'healthy'\n"
            "if '--fixed' in sys.argv: verdict = 'healthy'\n"
            "if '--wrong' in sys.argv and len(items) == 2: verdict = 'other'\n"
            "print(verdict)\n"
            "if '--crash' in sys.argv: sys.exit(3)\n",
            encoding="utf-8")
        self.values = [{"id": i} for i in (3, 9, 1, 9)]
        self.request = {"fixed_field": "雪", "payload": [{"a/b": {"~": self.values}}]}
        self.input.write_text(json.dumps(self.request), encoding="utf-8")
        self.capture = ["capture", str(self.input), "--at", "/payload/0/a~1b/~0", "--out", str(self.bundle)]
        self.replay = ["replay", str(self.bundle), "--expect"]

    def invoke(self, args, *checker_args):
        with contextlib.redirect_stdout(io.StringIO()) as output, contextlib.redirect_stderr(io.StringIO()):
            status = main([*args, "--", sys.executable, str(self.check), *checker_args])
        return status, json.loads(output.getvalue())

    def test_native_records_and_paired_replay(self):
        code, report = self.invoke(self.capture)
        self.assertEqual((code, report["indices"]), (0, [1, 3]))
        bundle = json.loads(self.bundle.read_text())
        self.assertEqual(bundle["request"], self.request)
        self.input.unlink()
        self.assertEqual(self.invoke(self.replay + ["reproduced"])[0], 0)
        self.assertEqual(self.invoke(self.replay + ["healthy"], "--fixed")[0], 0)
        code, report = self.invoke(self.replay + ["healthy"], "--fixed", "--wrong")
        self.assertEqual((code, report["full"], report["reduced"]), (1, {"healthy": 2}, {"other": 2}))
        with self.assertRaises(SystemExit) as error:
            self.invoke(self.replay + ["healthy"], "--fixed", "--crash")
        self.assertEqual(error.exception.code, 2)

    def test_failed_capture_preserves_previous_bundle(self):
        self.bundle.write_text("previous")
        with self.assertRaises(SystemExit) as error:
            self.invoke(self.capture + ["--max-calls", "1"])
        self.assertEqual(error.exception.code, 2)
        self.assertEqual(self.bundle.read_text(), "previous")
        with self.assertRaises(SystemExit):
            self.invoke(self.capture[:-1] + [str(self.input)])
        self.assertEqual(json.loads(self.input.read_text()), self.request)

    def test_rejects_invalid_indices(self):
        for invalid in ([True], [-1], [0, 0], [1, 0], [4], [2.0]):
            with self.subTest(indices=invalid):
                self.bundle.write_text(json.dumps({"format": "kv-bisect/replay-v1", "request": self.values,
                                                   "at": "", "indices": invalid}))
                with self.assertRaises(SystemExit):
                    self.invoke(self.replay + ["healthy"])

    def test_timeout_and_wrong_protocol_never_write_bundle(self):
        self.check.write_text("import sys, time\ntime.sleep(3)\nprint('healthy')\n")
        self.input.write_text(json.dumps(["x" * 200000]))
        args = ["capture", str(self.input), "--at", "", "--out", str(self.bundle)]
        with contextlib.redirect_stderr(io.StringIO()) as err, self.assertRaises(SystemExit):
            main([*args, "--timeout", "0.15", "--", sys.executable, str(self.check)])
        self.assertIn("timed out", err.getvalue())
        self.assertFalse(self.bundle.exists())
        self.check.write_text("print('job log followed by reproduced')\n")
        with contextlib.redirect_stderr(io.StringIO()) as err, self.assertRaises(SystemExit):
            main([*args, "--", sys.executable, str(self.check)])
        self.assertIn("one verdict", err.getvalue())
        self.assertFalse(self.bundle.exists())

    def test_duplicate_keys_and_lossy_numbers_rejected(self):
        for raw in ('{"x":1,"x":2}', '[0.123456789123456789123]', '[1e900]', '[NaN]'):
            with self.subTest(raw=raw):
                self.input.write_text(raw)
                with contextlib.redirect_stderr(io.StringIO()) as err, self.assertRaises(SystemExit):
                    main(["capture", str(self.input), "--at", "", "--out", str(self.bundle),
                          "--", sys.executable, str(self.check)])
                self.assertRegex(err.getvalue(), "duplicate key|round-trip JSON number")
                self.assertFalse(self.bundle.exists())

    def test_pointer_handles_root_keys_and_arrays(self):
        self.assertIs(RecordArray([False, 0], "").candidate([0])[0], False)
        self.assertEqual(RecordArray({"": [0], "0": True}, "/").candidate([]), {"": [], "0": True})
        for pointer in ("/payload/00", "/payload/-", "/payload/1", "/payload/0/a~2b", "payload", "/fixed_field"):
            with self.subTest(pointer=pointer), self.assertRaises(ValueError):
                RecordArray(self.request, pointer)
