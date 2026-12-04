import json
from pathlib import Path
import tempfile
import unittest

from kv_bisect.cli import build_parser
from kv_bisect.promptfoo_cli import reduce_case, selection
from kv_bisect.promptfoo_project import Project


class PromptfooReductionTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.config = self.root / "project.json"
        self.tests = self.root / "tests.json"
        self.case = {"description": "refund", "vars": {"docs": ["A", "B", "C"], "region": "EU"},
                     "options": {"disableVarExpansion": True}}
        self.assertions = [{"type": "contains", "value": "30"}, {"type": "contains", "value": "days"}]
        self.config.write_text(json.dumps({"tests": "file://tests.json", "providers": ["echo"],
                                           "prompts": ["{{docs}}"], "defaultTest": {"assert": self.assertions}}))
        self.tests.write_text(json.dumps([self.case]))
        self.project = Project(self.config, "refund", None, None)

    def args(self, *flags):
        return build_parser().parse_args(["promptfoo-reduce", str(self.config), "--test", "refund",
                                          "--var", "docs", *flags])

    def run_case(self, case):
        docs = case["vars"]["docs"]
        # Distinct failures: a smaller input failing only the other assertion is an invalid witness.
        passed = ["B" not in docs, bool(docs)]
        return {"success": all(passed), "components": [
            {"pass": p, "assertion": a} for p, a in zip(passed, self.assertions)]}

    def test_same_assertion_and_atomic_idempotent_writeback(self):
        reduced, report = reduce_case(self.project, self.args(), self.run_case, None)
        self.assertEqual(report["indices"], [1])
        self.assertEqual(reduced["vars"], {"docs": ["B"], "region": "EU"})
        config_bytes = self.config.read_bytes()
        self.assertTrue(self.project.append(reduced))
        self.assertEqual(self.config.read_bytes(), config_bytes)
        self.assertEqual(json.loads(self.tests.read_text()), [self.case, reduced])
        refreshed = Project(self.config, "refund", None, None)
        self.assertFalse(refreshed.append(reduced))
        reduced["vars"]["docs"] = []
        with self.assertRaisesRegex(ValueError, "different test"):
            refreshed.append(reduced)

    def test_concurrent_source_change_rejected(self):
        reduced, _ = reduce_case(self.project, self.args(), self.run_case, None)
        new_source = self.tests.read_text() + "\n"
        self.tests.write_text(new_source)
        with self.assertRaisesRegex(ValueError, "changed during reduction"):
            self.project.append(reduced)
        self.assertEqual(self.tests.read_text(), new_source)

    def test_confirmation_uses_final_description(self):
        def unstable(case):
            if case["description"] != self.case["description"]:
                return self.run_case({**case, "vars": {"docs": ["A"]}})
            return self.run_case(case)
        with self.assertRaisesRegex(ValueError, "fresh check"):
            reduce_case(self.project, self.args(), unstable, None)
        self.assertEqual(json.loads(self.tests.read_text()), [self.case])

    def test_budget_and_matrix_fail_before_extra_evaluations(self):
        calls = []
        def counted(case):
            calls.append(case)
            return self.run_case(case)
        with self.assertRaisesRegex(ValueError, "budget"):
            reduce_case(self.project, self.args("--max-probes", "4"), counted, None)
        self.assertLessEqual(len(calls), 4)
        self.project.case.pop("options")
        with self.assertRaisesRegex(ValueError, "expands"):
            reduce_case(self.project, self.args(), counted, None)

    def test_saved_row_requires_assertion_failure(self):
        report = self.root / "results.json"
        report.write_text(json.dumps({"results": {"results": [{"testCase": self.case,
                                "success": False, "failureReason": 2, "response": {"error": "offline"}}]}}))
        args = build_parser().parse_args(["promptfoo-reduce", str(self.config), "--results", str(report),
                                          "--row", "1", "--var", "docs"])
        with self.assertRaisesRegex(ValueError, "completed assertion"):
            selection(args)

    def test_unnamed_case_from_result_index(self):
        a = {"vars": {"docs": "first"}}
        b = {"vars": {"docs": "second"}}
        self.tests.write_text(json.dumps([a, b]))
        project = Project(self.config, None, None, None, test_index=1)
        self.assertEqual(project.case, b)
        self.assertTrue(project.description.startswith("Promptfoo case "))
