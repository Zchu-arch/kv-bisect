"""Run against a project-local npm install when KV_BISECT_PROMPTFOO_PROJECT is set."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest


@unittest.skipUnless(os.environ.get("KV_BISECT_PROMPTFOO_PROJECT"), "requires project-local Promptfoo")
class PromptfooIntegration(unittest.TestCase):
    def test_native_cli_fail_reduce_writeback_and_fix(self):
        project = Path(os.environ["KV_BISECT_PROMPTFOO_PROJECT"]).resolve()
        package = project / "node_modules/promptfoo"
        cli = package / json.loads((package / "package.json").read_text())["bin"]["promptfoo"]
        with tempfile.TemporaryDirectory(dir=project) as tmp:
            root = Path(tmp)
            shutil.copytree(Path(__file__).resolve().parents[1] / "examples/promptfoo", root, dirs_exist_ok=True)
            env = dict(os.environ, CI="1", PROMPTFOO_DISABLE_TELEMETRY="1",
                       PROMPTFOO_CONFIG_DIR=str(root / ".promptfoo"), REFUND_FIX="0")

            def run(argv, expected=0):
                p = subprocess.run(argv, cwd=root, env=env, capture_output=True, text=True,
                                   encoding="utf-8", errors="replace", timeout=150)
                self.assertEqual(p.returncode, expected, (p.stdout + p.stderr)[-2300:])
                return p.stdout

            def evaluate(report, expected):
                run(["node", str(cli), "eval", "-c", "promptfooconfig.yaml", "--no-share",
                     "--no-cache", "--no-progress-bar", "--no-table", "--no-write", "-o", report], expected)
                return [r["success"] for r in json.loads((root / report).read_text(encoding="utf-8"))["results"]["results"]]

            self.assertEqual(evaluate("failed.json", 100), [False])
            command = [sys.executable, "-m", "kv_bisect", "promptfoo-reduce", "promptfooconfig.yaml",
                       "--results", "failed.json", "--row", "1", "--var", "context", "--write-back"]
            original_config = (root / "promptfooconfig.yaml").read_bytes()
            first = json.loads(run(command))
            self.assertEqual((first["added"], first["indices"]), (True, [1]))
            self.assertEqual((root / "promptfooconfig.yaml").read_bytes(), original_config)
            self.assertFalse(json.loads(run(command))["added"])
            self.assertEqual(evaluate("still-failed.json", 100), [False, False])
            env["REFUND_FIX"] = "1"
            self.assertEqual(evaluate("fixed.json", 0), [True, True])
            saved_cases = (root / "cases.yaml").read_bytes()
            run(command, 2)  # The previously captured failure no longer reproduces.
            (root / "provider.cjs").write_text(
                "module.exports=class {id(){return 'refund-service'} "
                "async callApi(){return {error:'fixture unavailable'}}};", encoding="utf-8")
            run(command, 2)
            self.assertEqual((root / "cases.yaml").read_bytes(), saved_cases)
