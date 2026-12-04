"""Command-line interface for kv-bisect."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from typing import List

from .algorithms import bisect, ddmin, fifo_jointcore, full_loo, iterative_loo
from . import __version__, local_cli, promptfoo_cli, rag_cli, replay, suite_cli
from .oracle import FunctionOracle, OpenAICompatibleOracle
from .types import ProbeStep


def _print_step(step: ProbeStep) -> None:
    verdict = "PASS" if step.passed else "FAIL"
    preview = (
        "()"
        if not step.indices
        else (
            f"[1..{step.prefix_chunks_reused}]"
            + (f" + {[i + 1 for i in step.indices[step.prefix_chunks_reused:]]}" if len(step.indices) > step.prefix_chunks_reused else "")
            if step.prefix_chunks_reused > 0
            else str([i + 1 for i in step.indices])
        )
    )
    print(
        f"  step {step.step:>2d}: {preview:<22} -> {verdict} "
        f"(reused {step.reused_tokens:>5,d} tok | new {step.newly_prefilled_tokens:>5,d} tok)",
        flush=True,
    )


def _cmd_demo() -> int:
    print("=" * 78)
    print("kv-bisect demo: reduce a reproducible RAG case")
    print("=" * 78)

    docs_vesper = [
        "Founding Charter: Project Vesper headquarters is permanently located in Linz.",
        "Interim Notice: Relocate temporary mail routing to Graz immediately.",
        "Cafeteria Menu: Wednesday lunch serves schnitzel and strudel.",
        "Official Retraction: The interim Graz notice is rescinded; follow the Charter.",
    ]

    def vesper_check(ctx: str) -> bool:
        has_linz = "located in Linz" in ctx
        has_graz = "routing to Graz" in ctx
        retracted = "Graz notice is rescinded" in ctx
        answer = "Graz" if (has_graz and not retracted) else ("Linz" if has_linz else "UNKNOWN")
        return answer == "Linz"

    print("\n[1] Non-Monotone Retraction Bug (4 passages, 128 tokens each)")
    print("    Doc 1 = Charter (Linz) | Doc 2 = Spoiling Memo (Graz) | Doc 3 = Menu | Doc 4 = Retraction")
    loo_res = full_loo(FunctionOracle(docs_vesper, vesper_check, chunk_tokens=[128] * 4))
    print(f"  * Single-pass leave-one-out -> {list(loo_res.one_based_docs)} (retains the redundant retraction)")
    res_vesper = bisect(
        docs_vesper,
        vesper_check,
        mode="bisection",
        chunk_tokens=[128] * 4,
        on_step=_print_step,
    )
    print(f"  * {res_vesper.summary()}")

    n_docs = 64
    haystack = [f"Unrelated background memo #{i + 1} regarding office supplies." for i in range(n_docs)]
    haystack[2] = "Clue A: Project Aurora is directed by Dr. Elena Rostova."
    haystack[46] = "Clue B: Dr. Elena Rostova operates out of the Zurich Quantum Lab."

    def two_hop_check(ctx: str) -> bool:
        return ("Project Aurora" in ctx) and ("Zurich Quantum Lab" in ctx)

    print(f"\n[2] 64-Passage 2-Hop RAG Bisection (True minimal witness: [Doc 3, Doc 47], 128 tok/doc)")
    print("  Token counts are estimates with a warm prefix and 128 tokens per passage.")
    print(f"  {'Method':<24} | {'Minimal Docs':<14} | {'Calls':>5} | {'New Tok':>9} | {'Reused Tok':>10}")
    print("  " + "-" * 72)
    for name, fn in [
        ("kv-bisect (bisection)", lambda o: bisect(oracle=o, mode="bisection")),
        ("kv-bisect (fwd_exp)", lambda o: bisect(oracle=o, mode="fwd_exp")),
        ("kv-bisect (dnc)", lambda o: bisect(oracle=o, mode="dnc")),
        ("iterative-loo", iterative_loo),
        ("fifo-jointcore (left)", fifo_jointcore),
        ("ddmin", ddmin),
        ("full-loo", full_loo),
    ]:
        orc = FunctionOracle(haystack, two_hop_check, chunk_tokens=[128] * n_docs)
        out = fn(orc)
        print(
            f"  {name:<24} | {str(list(out.one_based_docs)):<14} | {out.oracle_calls:>5d} | "
            f"{out.newly_prefilled_tokens:>9,d} | {out.reused_prefix_tokens:>10,d}"
        )
    print("=" * 78)
    return 0


def _cmd_run(args: argparse.Namespace) -> int:
    input_path = Path(args.input)
    if args.json_out and Path(args.json_out).exists() and input_path.samefile(args.json_out):
        raise ValueError("Choose a --json-out path different from the input case.")
    raw = json.loads(input_path.read_text(encoding="utf-8-sig"))
    chunks = raw.get("chunks") if isinstance(raw, dict) else raw
    if not isinstance(chunks, list) or not all(isinstance(c, str) for c in chunks):
        raise ValueError("Expected a JSON array of strings or an object with a 'chunks' array of strings.")
    if args.contains is not None and not args.contains.strip():
        raise ValueError("--contains needs a nonempty search term.")
    step_cb = _print_step if args.verbose else None

    if args.model:
        query = args.query or (raw.get("query") if isinstance(raw, dict) else None)
        if not query:
            raise ValueError("Pass `--query` or include `'query'` in the input JSON when using `--model`.")
        oracle = OpenAICompatibleOracle(
            chunks,
            query,
            model=args.model,
            base_url=args.base_url,
            expected_substring=args.contains,
            on_step=step_cb,
        )
        res = bisect(oracle=oracle, mode=args.mode, find_all=args.find_all, standalone_seal=args.standalone_seal)
    elif args.cmd:
        def run_shell_check(ctx_text: str) -> bool:
            with tempfile.NamedTemporaryFile("w", suffix=".txt", encoding="utf-8", delete=False) as tmp:
                tmp.write(ctx_text)
                tmp_path = tmp.name
            try:
                env = {**os.environ, "KV_BISECT_CONTEXT_FILE": tmp_path}
                proc = subprocess.run(
                    args.cmd,
                    shell=True,
                    env=env,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    text=True,
                )
                if args.contains is not None:
                    return args.contains in proc.stdout
                return proc.returncode == 0
            finally:
                if os.path.exists(tmp_path):
                    os.unlink(tmp_path)

        res = bisect(chunks, run_shell_check, mode=args.mode, find_all=args.find_all, standalone_seal=args.standalone_seal, on_step=step_cb)
    elif args.contains:
        terms = [t.strip() for t in args.contains.split("&&")]
        if not all(terms):
            raise ValueError("Each side of && must contain a search term.")
        res = bisect(
            chunks,
            lambda ctx: all(term in ctx for term in terms),
            mode=args.mode,
            find_all=args.find_all,
            standalone_seal=args.standalone_seal,
            on_step=step_cb,
        )
    else:
        raise ValueError("Specify one of `--contains`, `--cmd`, or `--model`.")

    if args.json_out:
        payload = {
            "method": res.method,
            "indices": list(res.indices),
            "one_based_docs": list(res.one_based_docs),
            "all_witnesses": res.all_witnesses,
            "empty_context_sufficient": res.empty_context_sufficient,
            "standalone_sealed": res.standalone_sealed,
            "standalone_mode": res.standalone_mode,
            "standalone_calls": res.standalone_calls,
            "seal_repaired": res.seal_repaired,
            "oracle_calls": res.oracle_calls,
            "server_prompt_tokens": res.server_prompt_tokens,
            "server_cached_tokens": res.server_cached_tokens,
            "reused_prefix_tokens": res.reused_prefix_tokens,
            "newly_prefilled_tokens": res.newly_prefilled_tokens,
            "selected_chunks": res.selected_chunks,
        }
        Path(args.json_out).write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    print(res.summary())
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="kv-bisect",
        description="Prefix-cache-preserving `git bisect` for RAG passages, tool logs, and long LLM prompts.",
    )
    parser.add_argument("--version", action="version", version=f"kv-bisect {__version__}")
    sub = parser.add_subparsers(dest="command")

    sub.add_parser("demo", help="Run zero-GPU interactive showcase on retraction & 64-passage RAG.")
    replay.add_parsers(sub)
    rag_cli.add_parsers(sub)
    suite_cli.add_parsers(sub)
    local_cli.add_parser(sub)
    promptfoo_cli.add_parser(sub)

    p_run = sub.add_parser("run", help="Bisect a JSON chunk file to a certified 1-minimal subset.")
    p_run.add_argument("input", help="Path to JSON file (`['chunk1', ...]` or `{'chunks': [...], 'query': '...'}`).")
    p_run.add_argument("--mode", default="bisection", choices=["bisection", "fwd_exp", "dnc", "galloping"])
    p_run.add_argument("--contains", default=None, help="Expected substring (use `A && B` for multi-hop checks).")
    backend = p_run.add_mutually_exclusive_group()
    backend.add_argument("--cmd", default=None, help="Shell test command reading `$KV_BISECT_CONTEXT_FILE` (exit 0 = pass).")
    backend.add_argument("--model", default=None, help="OpenAI / vLLM / SGLang / DeepSeek model ID.")
    p_run.add_argument("--base-url", default=None, help="OpenAI-compatible base URL (e.g., http://localhost:8000/v1).")
    p_run.add_argument("--query", default=None, help="Question appended after context chunks.")
    p_run.add_argument("--find-all", action="store_true", help="Enumerate backup minimal witnesses via hitting sets.")
    p_run.add_argument("--standalone-seal", action="store_true", help="Certify sufficiency and 1-minimality on exact standalone checks.")
    p_run.add_argument("--verbose", "-v", action="store_true", help="Print live step-by-step probe trace.")
    p_run.add_argument("--json-out", default=None, help="Save structured JSON report to path.")
    return parser


def main(argv: List[str] | None = None) -> int:
    parser = build_parser()
    argv = list(sys.argv[1:] if argv is None else argv)
    checker = []
    if argv[:1] in (["capture"], ["replay"]) and "--" in argv:
        split = argv.index("--")
        argv, checker = argv[:split], argv[split + 1:]
    args = parser.parse_args(argv)
    if args.command == "demo":
        return _cmd_demo()
    if args.command in ("run", "capture", "replay", "rag-capture", "rag-replay", "suite", "promptfoo-reduce", "localize"):
        try:
            if args.command == "localize":
                return local_cli.execute(args)
            if args.command == "promptfoo-reduce":
                return promptfoo_cli.execute(args)
            if args.command == "suite":
                return suite_cli.execute(args)
            if args.command.startswith("rag-"):
                return rag_cli.execute(args)
            if args.command != "run":
                return replay.execute(args, checker)
            return _cmd_run(args)
        except (ValueError, OSError) as exc:
            parser.error(str(exc))
    parser.print_help()
    return 0
