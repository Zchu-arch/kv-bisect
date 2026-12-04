"""Load, validate and run a directory of regression cases without a hosted service."""
from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
import time

from .rag import _check_replay, _replay_inputs
from .replay import _load

FORMAT = "kv-bisect/suite-v1"


@dataclass
class Case:
    name: str
    expected: dict
    bodies: dict


@dataclass
class Suite:
    cases: list[Case]
    inputs: set[Path]


def _text(value, name):
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a nonempty string.")
    return value


def _prepare(manifest, root, model=None):
    if (not isinstance(manifest, dict) or manifest.get("format") != FORMAT
            or set(manifest) != {"format", "cases"} or not isinstance(manifest["cases"], list)
            or not manifest["cases"]):
        raise ValueError("Expected a kv-bisect/suite-v1 manifest with a nonempty cases array.")
    inputs = set()
    def local_file(raw):
        path = Path(_text(raw, "file path"))
        resolved = (root / path).resolve()
        if path.is_absolute() or path.drive or not resolved.is_relative_to(root):
            raise ValueError(f"Suite input must be relative to the manifest directory: {path}")
        inputs.add(resolved)
        return resolved

    cases = []
    names = set()
    for i, row in enumerate(manifest["cases"], start=1):
        try:
            if not isinstance(row, dict) or set(row) - {"name", "bundle", "expect_answer", "reduced_answer", "system_prompt_file"}:
                raise ValueError("Unexpected case fields.")
            name = _text(row.get("name"), "name")
            if name in names:
                raise ValueError(f"Duplicate case name: {name}")
            names.add(name)
            expected = _text(row.get("expect_answer"), "expect_answer")
            reduced = _text(row["reduced_answer"], "reduced_answer") if "reduced_answer" in row else expected
            prompt = local_file(row["system_prompt_file"]).read_text(encoding="utf-8-sig") if "system_prompt_file" in row else None
            bundle = _load(local_file(row.get("bundle")))
            answers, bodies = _replay_inputs(bundle, expected, reduced, model, prompt)
            cases.append(Case(name, answers, bodies))
        except (ValueError, OSError) as exc:
            raise ValueError(f"Case {i}: {exc}") from exc
    return Suite(cases, inputs)


def load_suite(path, *, model=None) -> Suite:
    path = Path(path).resolve()
    suite = _prepare(_load(path), path.parent, model)
    suite.inputs.add(path)
    return suite


def initialize(path, bundles):
    path = Path(path).resolve()
    if path.exists():
        raise ValueError(f"Manifest already exists: {path}")
    rows = []
    for bundle in bundles:
        bundle = Path(bundle).resolve()
        if not bundle.is_relative_to(path.parent):
            raise ValueError("Place bundles under the directory containing the manifest.")
        data = _load(bundle)
        if not isinstance(data, dict):
            raise ValueError(f"Expected a chat case in {bundle.name}.")
        relative = bundle.relative_to(path.parent)
        rows.append({"name": relative.with_suffix("").as_posix(), "bundle": relative.as_posix(),
                     "expect_answer": data.get("wrong_answer")})
    manifest = {"format": FORMAT, "cases": rows}
    _prepare(manifest, path.parent)
    with path.open("x", encoding="utf-8") as output:
        output.write(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n")


def call_budget(suite, repeat, max_calls=None):
    if type(repeat) is not int or repeat < 1:
        raise ValueError("repeat must be a positive integer.")
    planned = 2 * repeat * len(suite.cases)
    if max_calls is not None and (type(max_calls) is not int or max_calls < planned):
        raise ValueError(f"This suite requires up to {planned} calls; increase --max-calls or reduce --repeat.")
    return planned


def run_suite(suite: Suite, complete, *, repeat=2, max_calls=None):
    """Run all cases. Return status 0 for pass, 1 for mismatch, 2 for execution error in exit_code."""
    planned = call_budget(suite, repeat, max_calls)
    results = []
    count = 0
    def observed(body):
        nonlocal count
        count += 1
        return complete(body)
    totals = {"passed": 0, "failed": 0, "error": 0}
    for case in suite.cases:
        start = time.monotonic()
        before = count
        try:
            detail = _check_replay(case.expected, case.bodies, observed, repeat)
            status = "passed" if detail["matched"] else "failed"
        except Exception as exc:
            # A user-supplied model client can raise its own exception type.
            detail = {"error": f"{type(exc).__name__}: {exc}"}
            status = "error"
        totals[status] += 1
        results.append({"name": case.name, "status": status, **detail, "calls": count - before,
                        "seconds": round(time.monotonic() - start, 6)})
    return {"format": "kv-bisect/suite-result-v1", "cases": results, "counts": totals,
            "planned_calls": planned, "calls": count, "exit_code": 2 if totals["error"] else int(bool(totals["failed"]))}
