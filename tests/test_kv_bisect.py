"""Comprehensive test suite for kv-bisect (pure stdlib + exhaustive adversarial standalone_seal & Stage-0 checks)."""

from __future__ import annotations

from http.server import BaseHTTPRequestHandler, HTTPServer
from io import BytesIO
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import unittest
from unittest.mock import patch

from kv_bisect import (
    FunctionOracle,
    OpenAICompatibleOracle,
    ProbeStep,
    TruthTableOracle,
    bisect,
    ddmin,
    fifo_jointcore,
    full_loo,
    iterative_loo,
    linear_prefix,
    right_dfs_jointcore,
)


class TestKVBisect(unittest.TestCase):
    def test_search_requires_a_reproducing_full_case(self):
        oracle = FunctionOracle(["a"], lambda _: False, require_full_pass=False)
        for search in (bisect, lambda o: bisect(o, find_all=True), ddmin, iterative_loo):
            with self.subTest(search=search), self.assertRaisesRegex(ValueError, "full context"):
                search(oracle)
        with self.assertRaisesRegex(ValueError, "Unsupported mode"):
            bisect([], lambda _: True, mode="unknown")

    def test_model_requires_a_text_answer(self):
        for body in ({"choices": []}, {"choices": [{"message": {"content": None}}]},
                     {"choices": [{"message": {"content": "   "}}]}):
            with self.subTest(body=body), patch(
                "urllib.request.urlopen", return_value=BytesIO(json.dumps(body).encode())
            ), self.assertRaisesRegex(ValueError, "no text answer"):
                OpenAICompatibleOracle(["passage"], "question", api_key="test")
        with self.assertRaisesRegex(ValueError, "expected_substring"):
            OpenAICompatibleOracle(["passage"], "question", expected_substring="   ")

    def test_report_cannot_replace_its_input(self):
        with tempfile.TemporaryDirectory() as td:
            case = Path(td) / "case.json"
            case.write_bytes(b'["fact"]')
            proc = subprocess.run(
                [sys.executable, "-m", "kv_bisect", "run", str(case),
                 "--contains", "fact", "--json-out", str(case)],
                capture_output=True, text=True,
            )
            self.assertEqual(proc.returncode, 2)
            self.assertEqual(case.read_bytes(), b'["fact"]')

    def test_invalid_passages_and_witness_budget(self):
        for chunks in ("one passage", ["a", 3]):
            with self.assertRaises(ValueError):
                bisect(chunks, lambda ctx: True)
        for chunks in ([], ["a"]):
            for budget in (0, -1, True, 1.5):
                with self.assertRaisesRegex(ValueError, "max_witnesses"):
                    bisect(chunks, lambda ctx: True, find_all=True, max_witnesses=budget)

    def test_cli_rejects_malformed_cases(self):
        with tempfile.TemporaryDirectory() as td:
            case = Path(td) / "case.json"
            for data, rule in (("abc", "a"), ({"chunks": "abc"}, "a"), (["x"], " && "), (["x"], "x &&")):
                case.write_text(json.dumps(data), encoding="utf-8")
                proc = subprocess.run([sys.executable, "-m", "kv_bisect", "run", str(case), "--contains", rule],
                                      capture_output=True, text=True)
                self.assertEqual(proc.returncode, 2)
                self.assertNotIn("Traceback", proc.stderr)

    def test_zero_external_dependency_import(self) -> None:
        """Verify importing and running kv_bisect succeeds even when numpy and torch are completely absent!"""
        code = (
            "import builtins\n"
            "_real_import = builtins.__import__\n"
            "def _block(name, *a, **kw):\n"
            "    if name.split('.')[0] in {'numpy', 'torch', 'transformers', 'scipy'}:\n"
            "        raise ModuleNotFoundError(f'Blocked {name}')\n"
            "    return _real_import(name, *a, **kw)\n"
            "builtins.__import__ = _block\n"
            "from kv_bisect import bisect, ddmin, fifo_jointcore\n"
            "r = bisect(['A', 'B', 'C'], lambda ctx: 'B' in ctx)\n"
            "assert r.indices == (1,), r\n"
        )
        subprocess.run([sys.executable, "-c", code], check=True)

    def test_empty_and_zero_chunk_inputs_and_false_rejection(self) -> None:
        # Passing zero-chunk input MUST invoke the predicate!
        called: list[str] = []
        res_zero = bisect([], lambda ctx: (called.append(ctx), True)[1])
        self.assertEqual(called, [""])
        self.assertEqual(res_zero.indices, ())
        self.assertTrue(res_zero.empty_context_sufficient)
        self.assertFalse(res_zero.standalone_sealed)
        self.assertEqual(res_zero.standalone_mode, "none")

        # Audit Case 1: `bisect([], lambda _: False, standalone_seal=True)` MUST invoke predicate and fail!
        false_calls = 0

        def _always_false(_ctx: str) -> bool:
            nonlocal false_calls
            false_calls += 1
            return False

        with self.assertRaises(ValueError):
            bisect([], _always_false, standalone_seal=True)
        self.assertGreaterEqual(false_calls, 1)

        with self.assertRaises(ValueError):
            bisect([], lambda _: False, standalone_seal=False)

        with self.assertRaises(ValueError):
            bisect([], lambda _: True, standalone_check_fn=lambda _: False, standalone_seal=True)

        # Single-predicate `standalone_seal=True` reports `reused_memo` (`standalone_sealed=False`),
        # whereas distinct standalone predicate reports `recomputed` (`standalone_sealed=True`).
        res_zero_reuse = bisect([], lambda _: True, standalone_seal=True)
        self.assertEqual(res_zero_reuse.standalone_mode, "reused_memo")
        self.assertFalse(res_zero_reuse.standalone_sealed)

        sa_calls = 0

        def _sa_true(_ctx: str) -> bool:
            nonlocal sa_calls
            sa_calls += 1
            return True

        res_zero_sa = bisect([], lambda _: True, standalone_check_fn=_sa_true, standalone_seal=True)
        self.assertGreaterEqual(sa_calls, 1)
        self.assertEqual(res_zero_sa.standalone_mode, "recomputed")
        self.assertTrue(res_zero_sa.standalone_sealed)

        res_empty_gate = bisect(["Doc 1", "Doc 2"], lambda _ctx: True)
        self.assertEqual(res_empty_gate.indices, ())
        self.assertTrue(res_empty_gate.empty_context_sufficient)
        self.assertEqual(res_empty_gate.oracle_calls, 1)

    def test_stage0_standalone_empty_sufficiency_regression(self) -> None:
        """Audit Case 2: cached accepts only [A, B], standalone accepts [] and [A, B], rejects [A] and [B]."""
        chunks = ["A", "B"]

        for find_all in (False, True):
            res = bisect(
                chunks,
                index_check_fn=lambda s: s == (0, 1),
                standalone_index_check_fn=lambda s: s in ((), (0, 1)),
                find_all=find_all,
                standalone_seal=True,
            )
            self.assertEqual(res.indices, ())
            self.assertEqual(res.all_witnesses, [()])
            self.assertTrue(res.empty_context_sufficient)
            self.assertTrue(res.standalone_sealed)
            self.assertEqual(res.standalone_mode, "recomputed")

        # Also check subclass override + all 5 reference baselines
        class Stage0SubOracle(FunctionOracle):
            def verify_standalone(self, seq):
                return tuple(dict.fromkeys(seq)) in ((), (0, 1))

        orc_sub = Stage0SubOracle(chunks, index_check_fn=lambda s: s == (0, 1))
        res_sub = bisect(orc_sub, standalone_seal=True)
        self.assertEqual(res_sub.indices, ())
        self.assertTrue(res_sub.empty_context_sufficient)
        self.assertTrue(res_sub.standalone_sealed)

        for solver in (iterative_loo, linear_prefix, ddmin, fifo_jointcore, right_dfs_jointcore):
            orc_b = FunctionOracle(
                chunks,
                index_check_fn=lambda s: s == (0, 1),
                standalone_index_check_fn=lambda s: s in ((), (0, 1)),
            )
            res_b = solver(orc_b, standalone_seal=True)
            self.assertEqual(res_b.indices, ())
            self.assertTrue(res_b.empty_context_sufficient)
            self.assertTrue(res_b.standalone_sealed)

    def test_openai_compatible_standalone_reverification_vs_memo_reuse(self) -> None:
        """Audit Case 3: OpenAICompatibleOracle distinguishes fresh verification requests from memo reuse."""
        req_log: list[str] = []

        class MockHandler(BaseHTTPRequestHandler):
            def log_message(self, fmt, *args):
                pass

            def do_POST(self):
                n = int(self.headers.get("Content-Length", "0"))
                body = json.loads(self.rfile.read(n).decode("utf-8"))
                user_msg = body["messages"][-1]["content"]
                req_log.append(user_msg)
                has_a = "Fact_A" in user_msg
                has_b = "Fact_B" in user_msg
                ans = "PASS_TOKEN" if (has_a and has_b) else "UNKNOWN"
                usage = {"prompt_tokens": 20, "prompt_tokens_details": {"cached_tokens": 8}}
                raw = json.dumps({"choices": [{"message": {"content": ans}}], "usage": usage}).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

        srv = HTTPServer(("127.0.0.1", 0), MockHandler)
        port = srv.server_address[1]
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        try:
            chunks = ["Fact_A", "Noise", "Fact_B"]
            orc_default = OpenAICompatibleOracle(
                chunks,
                query="Q?",
                base_url=f"http://127.0.0.1:{port}/v1",
                api_key="test",
                expected_substring="PASS_TOKEN",
            )
            req_log.clear()
            r_unsealed = bisect(orc_default, standalone_seal=False)
            unsealed_reqs = list(req_log)
            self.assertEqual(r_unsealed.indices, (0, 2))
            self.assertFalse(r_unsealed.standalone_sealed)
            self.assertEqual(r_unsealed.standalone_mode, "none")
            self.assertEqual(r_unsealed.standalone_calls, 0)

            req_log.clear()
            r_sealed = bisect(orc_default, standalone_seal=True)
            sealed_reqs = list(req_log)
            self.assertEqual(r_sealed.indices, (0, 2))
            self.assertTrue(r_sealed.standalone_sealed)
            self.assertEqual(r_sealed.standalone_mode, "recomputed")
            self.assertGreater(r_sealed.standalone_calls, 0)
            self.assertGreater(len(sealed_reqs), len(unsealed_reqs))
            for result, requests in ((r_unsealed, unsealed_reqs), (r_sealed, sealed_reqs)):
                self.assertEqual(result.server_prompt_tokens, 20 * len(requests))
                self.assertEqual(result.server_cached_tokens, 8 * len(requests))

            # Explicit memo-reuse opt-in (`reverify_on_seal=False`) must NOT claim `standalone_sealed=True`!
            orc_noreverify = OpenAICompatibleOracle(
                chunks,
                query="Q?",
                base_url=f"http://127.0.0.1:{port}/v1",
                api_key="test",
                expected_substring="PASS_TOKEN",
                reverify_on_seal=False,
            )
            req_log.clear()
            r_reuse = bisect(orc_noreverify, standalone_seal=True)
            self.assertEqual(r_reuse.indices, (0, 2))
            self.assertFalse(r_reuse.standalone_sealed)
            self.assertEqual(r_reuse.standalone_mode, "reused_memo")
            self.assertEqual(r_reuse.standalone_calls, 0)
            self.assertEqual(len(req_log), len(unsealed_reqs))
        finally:
            srv.shutdown()
            srv.server_close()

    def test_non_monotone_retraction_and_callbacks(self) -> None:
        docs = [
            "Charter: HQ is in Linz.",
            "Notice: Move to Graz.",
            "Menu: Schnitzel.",
            "Retraction: Ignore Graz notice.",
        ]
        steps: list[ProbeStep] = []
        res = bisect(
            docs,
            check_fn=lambda ctx: ("Linz" in ctx) and ("Graz." not in ctx or "Ignore Graz" in ctx),
            mode="bisection",
            on_step=steps.append,
        )
        self.assertEqual(res.indices, (0,))
        self.assertEqual(res.one_based_docs, (1,))
        self.assertEqual(len(steps), res.oracle_calls)
        self.assertIn("[Document 1]", res.format_minimal_context(docs))

    def test_two_hop_64_chunks_duality_and_savings(self) -> None:
        chunks = [f"Filler {i}" for i in range(64)]
        chunks[2] = "Project Aurora"
        chunks[46] = "Zurich Quantum Lab"
        pred = lambda ctx: ("Project Aurora" in ctx) and ("Zurich Quantum Lab" in ctx)

        res_bis = bisect(chunks, pred, mode="bisection", chunk_tokens=[128] * 64)
        self.assertEqual(res_bis.indices, (2, 46))

        o_dnc = FunctionOracle(chunks, pred, chunk_tokens=[128] * 64)
        o_rdfs = FunctionOracle(chunks, pred, chunk_tokens=[128] * 64)
        r_dnc = bisect(oracle=o_dnc, mode="dnc")
        r_rdfs = right_dfs_jointcore(o_rdfs)
        self.assertEqual(r_dnc.indices, r_rdfs.indices)
        self.assertEqual(r_dnc.oracle_calls, r_rdfs.oracle_calls)
        self.assertEqual(r_dnc.newly_prefilled_tokens, r_rdfs.newly_prefilled_tokens)

        r_fifo = fifo_jointcore(FunctionOracle(chunks, pred, chunk_tokens=[128] * 64))
        self.assertGreater(r_fifo.newly_prefilled_tokens, 20 * res_bis.newly_prefilled_tokens)

    def test_find_all_backup_witnesses(self) -> None:
        docs = ["Primary Linz", "Filler", "Backup Linz", "Filler"]
        res = bisect(docs, lambda ctx: "Linz" in ctx, find_all=True, max_witnesses=4)
        self.assertEqual(set(res.all_witnesses), {(0,), (2,)})

    def test_standalone_seal_two_chunk_false_positive_regression(self) -> None:
        chunks = ["A", "B"]

        class SubclassOracle(FunctionOracle):
            def verify_standalone(self, seq):
                return tuple(dict.fromkeys(seq)) == (0, 1)

        for mode in ("bisection", "fwd_exp", "dnc", "galloping"):
            orc = SubclassOracle(chunks, index_check_fn=lambda s: 0 in s)
            res = bisect(oracle=orc, mode=mode, standalone_seal=True)
            self.assertEqual(res.indices, (0, 1), f"Failed on mode={mode}")
            self.assertTrue(res.standalone_sealed)
            self.assertTrue(res.seal_repaired)

        orc_mp = FunctionOracle(chunks, index_check_fn=lambda s: 0 in s)
        orc_mp.verify_standalone = lambda seq: tuple(dict.fromkeys(seq)) == (0, 1)  # type: ignore[method-assign]
        res_mp = bisect(oracle=orc_mp, standalone_seal=True)
        self.assertEqual(res_mp.indices, (0, 1))
        self.assertTrue(res_mp.standalone_sealed)
        self.assertTrue(res_mp.seal_repaired)

        res_fn = bisect(
            chunks,
            check_fn=lambda _ctx: True,
            standalone_check_fn=lambda ctx: ("A" in ctx) and ("B" in ctx),
            standalone_seal=True,
        )
        self.assertEqual(res_fn.indices, (0, 1))
        self.assertFalse(res_fn.empty_context_sufficient)
        self.assertTrue(res_fn.standalone_sealed)
        self.assertTrue(res_fn.seal_repaired)

        for solver in (iterative_loo, linear_prefix, ddmin, fifo_jointcore, right_dfs_jointcore):
            orc_b = FunctionOracle(
                chunks,
                index_check_fn=lambda s: 0 in s,
                standalone_index_check_fn=lambda s: s == (0, 1),
            )
            res_b = solver(orc_b, standalone_seal=True)
            self.assertEqual(res_b.indices, (0, 1), f"Baseline {solver.__name__} failed standalone_seal")

    def test_exhaustive_adversarial_standalone_seal_n2_and_n3(self) -> None:
        """Exhaustively verify sufficiency, 1-minimality, AND Stage-0 empty-context truth across 65,792 runs."""
        def _sa_bit(sa_bits: int, seq: tuple[int, ...]) -> bool:
            mask = 0
            for idx in seq:
                mask |= 1 << idx
            return bool((sa_bits >> mask) & 1)

        for cached_bits in range(8, 16):
            for sa_bits in range(8, 16):
                sa_empty = _sa_bit(sa_bits, ())
                for mode in ("bisection", "fwd_exp", "dnc", "galloping"):
                    orc = TruthTableOracle(2, cached_bits, standalone_truth_bits=sa_bits)
                    res = bisect(oracle=orc, mode=mode, standalone_seal=True)
                    w = res.indices
                    self.assertEqual(res.empty_context_sufficient, sa_empty)
                    self.assertEqual(w == (), sa_empty)
                    self.assertTrue(_sa_bit(sa_bits, w))
                    for pos in range(len(w)):
                        self.assertFalse(_sa_bit(sa_bits, w[:pos] + w[pos + 1 :]))

                orc_all = TruthTableOracle(2, cached_bits, standalone_truth_bits=sa_bits)
                res_all = bisect(oracle=orc_all, mode="bisection", find_all=True, standalone_seal=True)
                self.assertEqual(res_all.empty_context_sufficient, sa_empty)
                for w in res_all.all_witnesses:
                    self.assertEqual(w == (), sa_empty)
                    self.assertTrue(_sa_bit(sa_bits, w))
                    for pos in range(len(w)):
                        self.assertFalse(_sa_bit(sa_bits, w[:pos] + w[pos + 1 :]))

        for cached_bits in range(128, 256):
            for sa_bits in range(128, 256):
                sa_empty = _sa_bit(sa_bits, ())
                for mode in ("bisection", "fwd_exp", "dnc", "galloping"):
                    orc = TruthTableOracle(3, cached_bits, standalone_truth_bits=sa_bits)
                    res = bisect(oracle=orc, mode=mode, standalone_seal=True)
                    w = res.indices
                    self.assertEqual(res.empty_context_sufficient, sa_empty)
                    self.assertEqual(w == (), sa_empty)
                    self.assertTrue(_sa_bit(sa_bits, w))
                    for pos in range(len(w)):
                        self.assertFalse(_sa_bit(sa_bits, w[:pos] + w[pos + 1 :]))

    def test_exhaustive_n3_all_modes_and_cascade(self) -> None:
        for mode in ("bisection", "fwd_exp", "dnc", "galloping"):
            for bits in range(128, 256):
                orc = TruthTableOracle(3, bits)
                res = bisect(oracle=orc, mode=mode)
                w = res.indices
                self.assertEqual(res.empty_context_sufficient, bool(bits & 1))
                self.assertTrue(orc.evaluate(w))
                for pos in range(len(w)):
                    self.assertFalse(orc.evaluate(w[:pos] + w[pos + 1 :]))

        orc4 = TruthTableOracle(4, 0xC404)
        res4 = bisect(oracle=orc4, mode="bisection")
        self.assertTrue(orc4.evaluate(res4.indices))
        for pos in range(len(res4.indices)):
            self.assertFalse(orc4.evaluate(res4.indices[:pos] + res4.indices[pos + 1 :]))

    def test_cli_demo_and_run_subcommands(self) -> None:
        demo = subprocess.run(
            [sys.executable, "-m", "kv_bisect", "demo"],
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            check=True,
        )
        self.assertIn("[3, 47]", demo.stdout)

        with tempfile.TemporaryDirectory() as td:
            in_p = os.path.join(td, "in.json")
            out_p = os.path.join(td, "out.json")
            Path(in_p).write_text(
                json.dumps({"chunks": ["Noise 1", "Fact Alpha", "Noise 2", "Fact Beta"]}),
                encoding="utf-8",
            )
            subprocess.run(
                [sys.executable, "-m", "kv_bisect", "run", in_p, "--contains", "Alpha && Beta", "--standalone-seal", "--json-out", out_p, "-v"],
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                check=True,
            )
            saved = json.loads(Path(out_p).read_text(encoding="utf-8"))
            self.assertEqual(saved["one_based_docs"], [2, 4])
            self.assertEqual(saved["standalone_mode"], "reused_memo")
            self.assertFalse(saved["standalone_sealed"])

    def test_find_all_json_exports_every_witness(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            input_file = Path(td) / "backup.json"
            report_file = Path(td) / "result.json"
            input_file.write_text(json.dumps(["match A", "noise", "match B"]), encoding="utf-8")
            subprocess.run(
                [sys.executable, "-m", "kv_bisect", "run", str(input_file),
                 "--contains", "match", "--find-all", "--json-out", str(report_file)],
                check=True, capture_output=True,
            )
            report = json.loads(report_file.read_text(encoding="utf-8"))
            self.assertCountEqual(report["all_witnesses"], [[0], [2]])
            self.assertEqual(report["indices"], report["all_witnesses"][0])


if __name__ == "__main__":
    unittest.main()
