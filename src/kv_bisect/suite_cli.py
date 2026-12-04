"""CLI entry points for regression suites and local exports."""
import json
from importlib import metadata
from pathlib import Path
import shutil
import tempfile

from . import promptfoo_bridge
from .chat_http import chat_client
from .rag_cli import _distinct_paths
from .suite import call_budget, initialize, load_suite, run_suite
from .suite_reports import html, junit, write_report


def _new_directory(destination, populate):
    if destination.exists() or not destination.parent.is_dir():
        raise ValueError("Choose a new output directory under an existing directory.")
    with tempfile.TemporaryDirectory(dir=destination.parent) as temp:
        staged = Path(temp) / "output"
        staged.mkdir()
        populate(staged)
        staged.rename(destination)


def _example(destination):
    directory = Path(__file__).resolve().parents[2] / "examples/rag-chat/tesla"
    if not directory.is_dir():
        dist = metadata.distribution("kv-bisect")
        entry = next((p for p in dist.files or () if p.as_posix().endswith("share/kv-bisect/tesla/suite.json")), None)
        if entry is None:
            raise ValueError("The installed distribution is missing the Tesla example.")
        directory = Path(dist.locate_file(entry)).parent
    for name in ("case.json", "fix.txt", "source.json", "suite.json"):
        shutil.copyfile(directory / name, destination / name)


def _export(suite, destination):
    records = {}
    tests = []
    for i, case in enumerate(suite.cases):
        for side in ("full", "reduced"):
            key = f"case-{i+1}-{side}"
            records[key] = {"request": case.bodies[side], "expected": case.expected[side]}
            tests.append({"description": case.name + " / " + side, "vars": {"target": key}})
    config = {"description": "RAG regression cases", "prompts": ["{{target}}"],
              "providers": ["file://provider.py"],
              "defaultTest": {"assert": [{"type": "python", "value": "file://provider.py:get_assert"}]},
              "tests": tests}
    def populate(staged):
        shutil.copyfile(promptfoo_bridge.__file__, staged / "provider.py")
        for name, data in (("promptfooconfig.json", config), ("requests.json", records)):
            (staged / name).write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    _new_directory(destination, populate)


def execute(args):
    if args.action == "example":
        _new_directory(args.directory, _example)
        print(f"Created {args.directory / 'suite.json'}")
        return 0
    if args.action == "init":
        initialize(args.manifest, args.bundles)
        print(f"Created {args.manifest}")
        return 0
    suite = load_suite(args.manifest, model=getattr(args, "model", None))
    if args.action == "export-promptfoo":
        _export(suite, args.out)
        print(f"Created {args.out / 'promptfooconfig.json'}")
        return 0
    planned = call_budget(suite, args.repeat, args.max_calls)
    if args.action == "check":
        print(json.dumps({"cases": [c.name for c in suite.cases], "planned_calls": planned, "calls": 0}, indent=2))
        return 0
    _distinct_paths(suite.inputs, [args.json_out, args.junit, args.html])
    report = run_suite(suite, chat_client(args.base_url, args.timeout), repeat=args.repeat, max_calls=args.max_calls)
    for path, render in ((args.json_out, lambda r: json.dumps(r, indent=2)), (args.junit, junit), (args.html, html)):
        if path:
            write_report(path, render(report))
    print(json.dumps(report, indent=2))
    return report["exit_code"]


def add_parsers(sub):
    group = sub.add_parser("suite", help="Maintain a set of captured RAG regressions and run it in CI.")
    actions = group.add_subparsers(dest="action", required=True)
    example = actions.add_parser("example", help="Create an offline copy of the bundled Tesla regression suite.")
    example.add_argument("directory", type=Path)
    init = actions.add_parser("init", help="Create a manifest from saved bundles in the same directory or below.")
    init.add_argument("manifest", type=Path)
    init.add_argument("bundles", nargs="+", type=Path)
    check = actions.add_parser("check", help="Validate every case and show its call budget offline.")
    run = actions.add_parser("run", help="Replay every case and report mismatches and execution errors separately.")
    export = actions.add_parser("export-promptfoo", help="Create a local Promptfoo project from the suite.")
    export.add_argument("--out", required=True, type=Path, help="Create this new directory.")
    for parser in (check, run, export):
        parser.add_argument("manifest", type=Path)
        parser.add_argument("--model", help="Override the model in all requests.")
    for parser in (check, run):
        parser.add_argument("--repeat", type=int, default=2, help="Checks per full and reduced request (default 2).")
        parser.add_argument("--max-calls", type=int, help="Reject a suite exceeding this budget before making any calls.")
    run.add_argument("--base-url", required=True, help="Chat Completions API base.")
    run.add_argument("--timeout", type=float, default=60)
    run.add_argument("--json-out", type=Path)
    run.add_argument("--junit", type=Path, help="Write JUnit XML.")
    run.add_argument("--html", type=Path, help="Write a standalone, offline HTML report.")
