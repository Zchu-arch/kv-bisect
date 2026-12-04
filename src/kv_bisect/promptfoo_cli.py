"""Reduce an existing Promptfoo assertion failure using the project's evaluator."""
from contextlib import contextmanager
from dataclasses import dataclass
import json
import math
import os
from pathlib import Path
from queue import Empty, Queue
import secrets
import subprocess
import tempfile
from threading import Thread

from .promptfoo_project import Project
from .rag_search import diagnose


@dataclass
class ArchivedFailure:
    index: int
    assertion: dict
    provider: dict
    prompt: dict
    variables: dict
    test_index: int | None


@contextmanager
def evaluator(project, timeout):
    root = project.config.path.parent
    replies = Queue()
    worker = Path(__file__).with_name("promptfoo_worker.cjs")
    prefix = "KV_BISECT_" + secrets.token_hex(16) + " "
    with subprocess.Popen(["node", str(worker), prefix], cwd=root, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                          encoding="utf-8", errors="replace",
                          env={**os.environ, "PROMPTFOO_DISABLE_TELEMETRY": "1"}) as proc:
        def read():
            for line in proc.stdout:
                if line.startswith(prefix):
                    replies.put(line[len(prefix):])
            replies.put(None)
        reader = Thread(target=read, daemon=True)
        reader.start()
        external = project.source is not project.config
        path = None
        try:
            if external:
                with tempfile.NamedTemporaryFile(dir=project.source.path.parent, prefix=".kv-bisect-", suffix=".json", delete=False) as tmp:
                    path = Path(tmp.name)
            def run(case):
                tests = [case]
                if external:
                    path.write_text(json.dumps(tests, allow_nan=False), encoding="utf-8")
                    tests = ["file://" + path.as_posix()]
                try:
                    proc.stdin.write(json.dumps({**project.settings, "tests": tests}, allow_nan=False) + "\n")
                    proc.stdin.flush()
                    line = replies.get(timeout=timeout)
                except Empty as exc:
                    raise ValueError("Promptfoo evaluation timed out.") from exc
                if line is None:
                    raise ValueError("Promptfoo exited without a result. Check Node and the project's npm install.")
                reply = json.loads(line)
                if "error" in reply:
                    raise ValueError("Promptfoo: " + reply["error"])
                return reply
            yield run
        finally:
            try:
                proc.stdin.close()
            except BrokenPipeError:
                pass
            try:
                proc.wait(timeout=2)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
            reader.join(timeout=2)
            if path is not None:
                path.unlink(missing_ok=True)


def failed_assertion(row, number):
    parts = row.get("components")
    if row.get("success") is not False or not isinstance(parts, list):
        raise ValueError("The selected full case has no reproduced assertion failure.")
    failed = [i for i, c in enumerate(parts) if c.get("pass") is False]
    if number is None and len(failed) != 1:
        raise ValueError(f"Select one failed --assertion (one-based): {[i + 1 for i in failed]}.")
    index = failed[0] if number is None else number - 1
    if index not in failed or not isinstance(parts[index].get("assertion"), dict):
        raise ValueError("The requested assertion did not fail or has no recorded definition.")
    return index, parts[index]["assertion"]


def selection(args):
    if args.results is None:
        if args.row is not None:
            raise ValueError("--row requires --results.")
        return args.test, None
    if not args.row or args.row < 1:
        raise ValueError("Select a one-based --row from the exported Promptfoo results.")
    report = json.loads(args.results.read_text(encoding="utf-8-sig"))
    result = report.get("results") if isinstance(report, dict) else None
    rows = result.get("results") if isinstance(result, dict) else None
    if not isinstance(rows, list) or args.row > len(rows) or not isinstance(rows[args.row-1], dict):
        raise ValueError("The requested row is outside the Promptfoo results.")
    row = rows[args.row-1]
    name = row.get("testCase", {}).get("description")
    if (not name and type(row.get("testIdx")) is not int) or (row.get("response") or {}).get("error") or row.get("failureReason") == 2:
        raise ValueError("Select a test with a completed assertion failure.")
    checked = {"success": row.get("success"), "components": (row.get("gradingResult") or {}).get("componentResults")}
    index, assertion = failed_assertion(checked, args.assertion)
    return name, ArchivedFailure(index, assertion, row.get("provider"), row.get("prompt") or {},
                                 row.get("vars"), row.get("testIdx"))


def reduce_case(project, args, run, saved):
    variables = project.case.get("vars")
    defaults = project.settings.get("defaultTest") or {}
    if not isinstance(defaults, dict) or not isinstance(variables, dict) or args.var not in variables:
        raise ValueError("Select a variable declared in the named test and an inline defaultTest.")
    if any("providerOutput" in t for t in (defaults, project.case)):
        raise ValueError("Select a live provider test, without a precomputed providerOutput.")
    effective_vars = {**defaults.get("vars", {}), **variables}
    options = {**defaults.get("options", {}), **project.case.get("options", {})}
    if options.get("repeat", 1) != 1:
        raise ValueError("Choose a single-run test; use --repeat for independent confirmations.")
    if not options.get("disableVarExpansion"):
        for key, value in effective_vars.items():
            if isinstance(value, str) and value.startswith("file://") and any(ch in value for ch in "*?["):
                raise ValueError("Select a single file instead of an expanded variable glob.")
            if isinstance(value, list) and value:
                candidates = value if key == args.var else value[:1]
                if any(isinstance(item, str) for item in candidates):
                    raise ValueError("Promptfoo expands this string array into separate tests. Use a single case with options.disableVarExpansion: true.")
    original = variables[args.var]
    if isinstance(original, str) and original and not original.startswith("file://"):
        separator = args.separator if args.separator is not None else "\n\n"
        if not separator:
            raise ValueError("--separator must be nonempty.")
        records = original.split(separator)
        def assemble(indices):
            return separator.join(records[i] for i in indices)
    elif isinstance(original, list) and original and args.separator is None:
        records = original
        def assemble(indices):
            return [records[i] for i in indices]
    else:
        raise ValueError("Select a nonempty inline string or array variable; --separator applies to strings.")
    full = tuple(range(len(records)))
    number = args.assertion
    if saved is not None:
        number = saved.index + 1
    baseline = run(project.case)
    index, assertion = failed_assertion(baseline, number)
    if saved is not None:
        # Promptfoo's CLI labels a file prompt relative to the config; its SDK can use an absolute label.
        prompt = dict(baseline.get("prompt") or {})
        label = prompt.get("label")
        old_label = saved.prompt.get("label")
        if isinstance(label, str) and os.path.isabs(label) and isinstance(old_label, str):
            if Path(label) == project.config.path.parent / old_label:
                prompt["label"] = old_label
        if (assertion != saved.assertion or baseline.get("provider") != saved.provider
                or prompt != saved.prompt or baseline.get("vars") != saved.variables):
            raise ValueError("The saved failure and current test differ in assertion, provider, prompt or variables.")

    def reproduced(row):
        parts = row["components"]
        if len(parts) <= index or parts[index].get("assertion") != assertion or type(parts[index].get("pass")) is not bool:
            raise ValueError("The selected assertion changed or produced no verdict for a candidate.")
        return row.get("success") is False and not parts[index]["pass"]

    def probe(indices):
        if indices == full:
            return True  # diagnose counts this probe; the baseline was already run above.
        return reproduced(run(project.candidate(args.var, assemble(indices))))

    diagnosis = diagnose(len(records), probe, args.max_probes - 2 * args.repeat, search=args.search)
    witnesses = diagnosis["witnesses"]
    if not witnesses:
        raise ValueError("The probe budget ended without a verified reproduction.")
    kept = witnesses[0]
    if len(kept) == len(records):
        raise ValueError("No smaller input reproduced the selected failure.")
    reduced = project.candidate(args.var, assemble(kept), project.description + " [kv-bisect: " + args.var + "]")
    for case in (project.case, reduced):
        for _ in range(args.repeat):
            if not reproduced(run(case)):
                raise ValueError("The full or reduced test failed to reproduce on a fresh check.")
    return reduced, {"assertion": index + 1, "original_count": len(records), "indices": kept,
                     "probes": diagnosis["calls"] + 2 * args.repeat, "search": args.search,
                     "witnesses": witnesses, "witnesses_complete": diagnosis["witnesses_complete"]}


def execute(args):
    if args.repeat < 1 or args.max_probes < 2 + 2 * args.repeat or not math.isfinite(args.timeout) or args.timeout <= 0:
        raise ValueError("Supply a positive timeout and repeat count, and budget at least two probes plus final confirmations.")
    name, saved = selection(args)
    project = Project(args.config, name, args.provider_index, args.prompt_index,
                      test_index=saved.test_index if saved else None)
    with evaluator(project, args.timeout) as run:
        reduced, report = reduce_case(project, args, run, saved)
    added = project.append(reduced) if args.write_back else False
    print(json.dumps({**report, "source": str(project.source.path), "added": added, "reduced_test": reduced},
                     ensure_ascii=True, indent=2))
    return 0


def add_parser(sub):
    p = sub.add_parser("promptfoo-reduce", help="Reduce a failed assertion in an existing Promptfoo project.")
    p.add_argument("config", type=Path, help="Existing JSON or YAML Promptfoo config.")
    select = p.add_mutually_exclusive_group(required=True)
    select.add_argument("--test", help="Exact description of the original test.")
    select.add_argument("--results", type=Path, help="JSON output from promptfoo eval -o results.json.")
    p.add_argument("--row", type=int, help="One-based result row when using --results.")
    p.add_argument("--var", required=True, help="Test variable containing the ordered passages.")
    p.add_argument("--separator", help="Literal separator for text passages (default: blank line).")
    p.add_argument("--assertion", type=int, help="One-based component to track if multiple assertions fail.")
    p.add_argument("--provider-index", type=int, help="One-based provider for a matrix.")
    p.add_argument("--prompt-index", type=int, help="One-based prompt for a matrix.")
    p.add_argument("--search", choices=["first", "coverage"], default="first")
    p.add_argument("--max-probes", type=int, default=32, help="Maximum single-case evaluations, including confirmations.")
    p.add_argument("--repeat", type=int, default=1, help="Fresh confirmations each for full and reduced tests.")
    p.add_argument("--timeout", type=float, default=120, help="Seconds per evaluation.")
    p.add_argument("--write-back", action="store_true", help="Append the verified reduced test alongside its original.")
