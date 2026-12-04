"""Reduce ordered JSON records and replay a failure against an application checker."""
from __future__ import annotations

import argparse
from collections import Counter
from contextlib import contextmanager
from decimal import Decimal
import json
import math
import os
from pathlib import Path
import re
import subprocess
import tempfile

from .algorithms import bisect
from .oracle import FunctionOracle


FORMAT = "kv-bisect/replay-v1"
VERDICTS = ("reproduced", "healthy", "other", "invalid")


def _unique_keys(pairs):
    obj = {}
    for key, value in pairs:
        if key in obj:
            raise ValueError(f"Ambiguous JSON object: duplicate key {key!r}")
        obj[key] = value
    return obj


def _number(token):
    # Reject a value if the standard JSON encoder would change its numeric value.
    value = float(token)
    if not math.isfinite(value) or Decimal(str(value)) != Decimal(token):
        raise ValueError(f"Cannot round-trip JSON number {token!r}")
    return value


def _load(path):
    return json.loads(path.read_text(encoding="utf-8-sig"), object_pairs_hook=_unique_keys,
                      parse_float=_number, parse_constant=_number)


class RecordArray:
    """Select one list by JSON Pointer, preserving all other fields and array order."""

    def __init__(self, request, pointer):
        if not isinstance(pointer, str) or (pointer and not pointer.startswith("/")):
            raise ValueError("Use a JSON Pointer starting with '/', or '' for the root array.")
        self.parents = []
        value = request
        for raw in pointer.split("/")[1:]:
            if re.search(r"~(?![01])", raw):
                raise ValueError(f"Invalid JSON Pointer escape in {pointer!r}")
            key = raw.replace("~1", "/").replace("~0", "~")
            if isinstance(value, list):
                if not re.fullmatch(r"0|[1-9][0-9]*", key) or int(key) >= len(value):
                    raise ValueError(f"No such array index in {pointer!r}")
                key = int(key)
            elif not isinstance(value, dict) or key not in value:
                raise ValueError(f"Cannot resolve JSON Pointer {pointer!r}")
            self.parents.append((value, key))
            value = value[key]
        if not isinstance(value, list):
            raise ValueError(f"Expected an array at {pointer!r}")
        self.records = value

    def candidate(self, indices):
        value = [self.records[i] for i in indices]
        for parent, key in reversed(self.parents):
            container = parent.copy()
            container[key] = value
            value = container
        return value


class Checker:
    def __init__(self, command, timeout, max_calls=None):
        self.command = command
        self.timeout = timeout
        self.max_calls = max_calls
        self.calls = 0

    def __call__(self, request):
        if self.max_calls is not None and self.calls >= self.max_calls:
            raise ValueError(f"Reached --max-calls {self.max_calls}; no new bundle was saved.")
        self.calls += 1
        data = json.dumps(request, allow_nan=False).encode("ascii")
        # Files avoid a blocked stdin write or a descendant keeping stdout
        # open after the checker times out, particularly on Windows.
        with tempfile.TemporaryFile() as source, tempfile.TemporaryFile() as output:
            source.write(data)
            source.seek(0)
            try:
                result = subprocess.run(self.command, stdin=source, stdout=output,
                                        timeout=self.timeout, check=False)
            except subprocess.TimeoutExpired:
                raise ValueError(f"Checker timed out after {self.timeout:g}s on call {self.calls}") from None
            if result.returncode:
                raise ValueError(f"Checker exited with code {result.returncode} on call {self.calls}")
            output.seek(0)
            reply = output.read(129)
        if len(reply) > 128:
            raise ValueError("Checker stdout is too long for a single verdict.")
        verdict = reply.strip().decode("ascii", errors="replace")
        if verdict not in VERDICTS:
            raise ValueError("Checker stdout must be exactly one verdict: " + ", ".join(VERDICTS))
        return verdict


def _observe(records, indices, checker, repeat):
    candidate = records.candidate(indices)
    return dict(Counter(checker(candidate) for _ in range(repeat)))


@contextmanager
def _staged_json(path, obj):
    stream = tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent,
                                          prefix=".kv-bisect-", delete=False)
    temp = Path(stream.name)
    try:
        with stream:
            json.dump(obj, stream, allow_nan=False, indent=2)
            stream.write("\n")
        yield temp
    finally:
        temp.unlink(missing_ok=True)


def _write_bundle(path, obj):
    with _staged_json(path, obj) as temp:
        os.replace(temp, path)


def _capture(args, checker):
    if args.input.resolve() == args.out.resolve() or (args.out.exists() and args.input.samefile(args.out)):
        raise ValueError("The output bundle must be a different file from the input.")
    request = _load(args.input)
    records = RecordArray(request, args.at)
    probes = Counter()

    def reproduces(indices):
        verdict = checker(records.candidate(indices))
        probes[verdict] += 1
        return verdict == "reproduced"

    oracle = FunctionOracle([""] * len(records.records), index_check_fn=reproduces)
    result = bisect(oracle=oracle)
    full = range(len(records.records))
    observed = {name: _observe(records, indices, checker, args.repeat)
                for name, indices in (("full", full), ("reduced", result.indices))}
    if any(counts != {"reproduced": args.repeat} for counts in observed.values()):
        raise ValueError(f"Fresh checks disagreed with capture: {observed}. No new bundle was saved.")
    bundle = {"format": FORMAT, "request": request, "at": args.at, "indices": list(result.indices),
              "capture": {"search_verdicts": dict(probes), "observed": observed, "calls": checker.calls}}
    _write_bundle(args.out, bundle)
    print(json.dumps({"original_count": len(records.records), "indices": bundle["indices"],
                      **bundle["capture"]}))
    return 0


def _replay(args, checker):
    bundle = _load(args.input)
    if not isinstance(bundle, dict) or bundle.get("format") != FORMAT:
        raise ValueError("Expected a kv-bisect/replay-v1 bundle.")
    if "request" not in bundle:
        raise ValueError("Bundle is missing its original request.")
    records = RecordArray(bundle["request"], bundle.get("at"))
    indices = bundle.get("indices")
    if (not isinstance(indices, list)
            or any(type(i) is not int or not 0 <= i < len(records.records) for i in indices)
            or indices != sorted(set(indices))):
        raise ValueError("Bundle indices must be distinct, increasing, zero-based positions in the array.")
    observed = {name: _observe(records, seq, checker, args.repeat)
                for name, seq in (("full", range(len(records.records))), ("reduced", indices))}
    matched = all(counts == {args.expect: args.repeat} for counts in observed.values())
    print(json.dumps({"expected": args.expect, "matched": matched, **observed, "calls": checker.calls}))
    return 0 if matched else 1


def add_parsers(sub):
    capture = sub.add_parser("capture", help="Reduce records in an original JSON request and save a replay case.")
    capture.add_argument("--at", required=True, help="JSON Pointer to the ordered array, e.g. /documents.")
    capture.add_argument("--out", required=True, type=Path, help="Output data-only replay bundle.")
    capture.add_argument("--max-calls", type=int, default=256, help="Maximum checker calls, including verification.")
    replay = sub.add_parser("replay", help="Check both original and reduced requests against an expectation.")
    replay.add_argument("--expect", required=True, choices=["healthy", "reproduced"])
    for parser in (capture, replay):
        parser.add_argument("input", type=Path)
        parser.add_argument("--repeat", type=int, default=2, help="Fresh checks per final input (default 2).")
        parser.add_argument("--timeout", type=float, default=60, help="Seconds per checker call, up to 86400 (default 60).")
        parser.epilog = "Append -- COMMAND [ARG ...]. The checker reads JSON on stdin and prints one verdict."


def execute(args: argparse.Namespace, command: list[str]) -> int:
    if not command:
        raise ValueError("Supply the checker after '--', for example: -- python check.py")
    if args.repeat < 1 or not 0 < args.timeout <= 86400:
        raise ValueError("--repeat must be positive and --timeout must be in (0, 86400] seconds.")
    limit = getattr(args, "max_calls", None)
    if limit is not None and limit < 1:
        raise ValueError("--max-calls must be positive.")
    checker = Checker(command, args.timeout, limit)
    if args.command == "capture":
        return _capture(args, checker)
    return _replay(args, checker)
