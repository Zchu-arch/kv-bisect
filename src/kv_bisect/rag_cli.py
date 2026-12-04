"""CLI and dependency-free transport for native RAG request replay."""
from __future__ import annotations

import http.client
import json
import os
from pathlib import Path
import urllib.error
import urllib.parse
import urllib.request

from .rag import PassageRequest, capture_chat, replay_chat
from .replay import _load, _staged_json


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def _client(url, timeout):
    parts = urllib.parse.urlsplit(url)
    if (parts.scheme not in {"http", "https"} or not parts.hostname or parts.username is not None
            or parts.password is not None or parts.query or parts.fragment):
        raise ValueError("Provide an HTTP(S) API base URL without credentials, query, or fragment.")
    if not 0 < timeout <= 86400:
        raise ValueError("--timeout must be in (0, 86400] seconds.")
    endpoint = url.rstrip("/") + "/chat/completions"
    opener = urllib.request.build_opener(_NoRedirect())
    headers = {"Content-Type": "application/json"}
    if key := os.environ.get("OPENAI_API_KEY"):
        headers["Authorization"] = "Bearer " + key

    def complete(body):
        request = urllib.request.Request(endpoint, data=json.dumps(body, allow_nan=False).encode(),
                                         headers=headers, method="POST")
        try:
            with opener.open(request, timeout=timeout) as response:
                result = json.load(response)
        except urllib.error.HTTPError as exc:
            with exc:
                raise ValueError(f"Chat endpoint returned HTTP {exc.code}. Check the API base, credentials and request.") from None
        except http.client.HTTPException as exc:
            raise ValueError(f"Chat endpoint connection failed: {exc}") from None
        choices = result.get("choices") if isinstance(result, dict) else None
        if not isinstance(choices, list) or len(choices) != 1 or not isinstance(choices[0], dict):
            raise ValueError("Chat endpoint must return one text completion.")
        choice = choices[0]
        msg = choice.get("message")
        if (choice.get("finish_reason") != "stop" or not isinstance(msg, dict)
                or msg.get("refusal") or msg.get("tool_calls") or msg.get("function_call")
                or not isinstance(msg.get("content"), str) or not msg["content"].strip()):
            raise ValueError("Chat endpoint did not return a finished text answer. Check output length and tool settings.")
        return msg["content"]

    return complete


def _distinct_paths(inputs, outputs):
    paths = list(inputs)
    for output in outputs:
        if output is None:
            continue
        if (not output.parent.is_dir() or output.is_dir()
                or any(path.resolve() == output.resolve()
                       or (path.exists() and output.exists() and path.samefile(output)) for path in paths)):
            raise ValueError("Outputs require separate files in existing directories, distinct from all inputs.")
        paths.append(output)


def execute(args):
    complete = _client(args.base_url, args.timeout)
    original = _load(args.input)
    if args.command == "rag-replay":
        system_prompt = args.system_prompt_file.read_text(encoding="utf-8-sig") if args.system_prompt_file else None
        result = replay_chat(original, complete, expect_answer=args.expect_answer, reduced_answer=args.reduced_answer,
                             model=args.model, system_prompt=system_prompt, repeat=args.repeat)
        print(json.dumps(result, indent=2))
        return 0 if result["matched"] else 1
    inputs = [args.input] + ([args.passages] if args.passages else [])
    _distinct_paths(inputs, [args.out, args.reduced_out])
    passages = _load(args.passages) if args.passages else None
    if args.passages and not isinstance(passages, list):
        raise ValueError("--passages must name a JSON array of rendered strings.")
    bundle = capture_chat(original, passages, args.wrong_answer, complete, message_index=args.message_index,
                          max_calls=args.max_calls, exact_limit=args.exact_limit, repeat=args.repeat)
    report = bundle["diagnosis"]
    ready = bundle["indices"] is not None and report["status"] != "unstable_reproduction"
    if ready:
        with _staged_json(args.out, bundle) as staged_case:
            if args.reduced_out is None:
                staged_case.replace(args.out)
            else:
                template = PassageRequest(original, bundle["passages"], bundle["message_index"])
                with _staged_json(args.reduced_out, template.candidate(bundle["indices"])) as staged_request:
                    staged_case.replace(args.out)
                    try:
                        staged_request.replace(args.reduced_out)
                    except OSError as exc:
                        raise ValueError(f"Case saved to {args.out}; could not write {args.reduced_out}: {exc}") from exc
    print(json.dumps({"status": report["status"], "original_count": report["original_count"],
                      "selected_indices": bundle["indices"], "witnesses": report["witnesses"],
                      "witnesses_complete": report["witnesses_complete"], "witness_guarantee": report["witness_guarantee"],
                      "full_answer": report["full_answer"], "full_deletions": report["full_deletions"],
                      "full_deletions_complete": report["full_deletions_complete"], "calls": bundle["calls"],
                      "bundle_saved": ready}, indent=2))
    return 0 if ready else 1


def add_parsers(sub):
    capture = sub.add_parser("rag-capture", help="Diagnose a wrong answer in a saved Chat Completions request.")
    capture.add_argument("--passages", type=Path, help="Ordered array of exact rendered spans. Auto-detect [Document N] blocks by default.")
    capture.add_argument("--message-index", type=int, help="Zero-based index of the message containing the passages.")
    capture.add_argument("--wrong-answer", required=True, help="Exact wrong text, ignoring case and outer whitespace.")
    capture.add_argument("--out", required=True, type=Path, help="Write a verified, replayable case.")
    capture.add_argument("--reduced-out", type=Path, help="Write the minimized Chat Completions request body.")
    capture.add_argument("--max-calls", type=int, default=128, help="Hard limit including fresh verification (default 128).")
    capture.add_argument("--exact-limit", type=int, default=8, help="Largest passage count to consider for exhaustive diagnosis (default 8, also subject to budget).")
    capture.add_argument("--repeat", type=int, default=1, help="Fresh checks per full and selected request (default 1).")
    replay = sub.add_parser("rag-replay", help="Rerun a recorded wrong answer or verify expected answers after a change.")
    replay.add_argument("--model", help="Override the model in the saved request.")
    replay.add_argument("--system-prompt-file", type=Path, help="Replace the single system message with this UTF-8 text.")
    replay.add_argument("--expect-answer", help="Expected answer on both inputs (default: recorded wrong answer).")
    replay.add_argument("--reduced-answer", help="Override the expected answer on the minimized input.")
    replay.add_argument("--repeat", type=int, default=2, help="Checks per full and minimized request (default 2).")
    for parser in (capture, replay):
        parser.add_argument("input", type=Path)
        parser.add_argument("--base-url", required=True, help="Chat Completions API base, e.g. http://localhost:8000/v1.")
        parser.add_argument("--timeout", type=float, default=60, help="Seconds per request (default 60).")
