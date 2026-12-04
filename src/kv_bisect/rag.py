"""Diagnose an observed wrong text answer in an original Chat Completions request."""
from __future__ import annotations

from collections.abc import Callable, Sequence
import re

from .rag_search import diagnose


FORMAT = "kv-bisect/rag-chat-v1"
Completion = Callable[[dict], str]
_DOCUMENT = re.compile(r"^\[Document [0-9]+\][ \t]*\r?$", re.MULTILINE)
_QUESTION = re.compile(r"^Question:[ \t]*\S", re.MULTILINE)


def _index_list(indices, size):
    if (not isinstance(indices, (tuple, list, range))
            or any(type(i) is not int or not 0 <= i < size for i in indices)
            or list(indices) != sorted(set(indices))):
        raise ValueError("Passage indices must be increasing, unique, zero-based positions.")


def _answer(text):
    if not isinstance(text, str) or not text.strip():
        raise ValueError("Expected a nonempty text answer.")
    return text.strip().casefold()


def _auto_passages(content):
    markers = list(_DOCUMENT.finditer(content))
    questions = list(_QUESTION.finditer(content))
    if not markers or len(questions) != 1 or questions[0].start() < markers[-1].end():
        return None
    bounds = [m.start() for m in markers] + [questions[0].start()]
    return [content[left:right] for left, right in zip(bounds, bounds[1:])]


class PassageRequest:
    """Remove exact rendered spans from one message, leaving all other content intact."""

    def __init__(self, request: dict, passages: Sequence[str] | None = None,
                 message_index: int | None = None):
        if not isinstance(request, dict) or not isinstance(request.get("model"), str) or not request["model"].strip():
            raise ValueError("Supply a Chat Completions request body with a model and messages.")
        if any(k.casefold() in {"headers", "api_key", "authorization", "base_url"} for k in request):
            raise ValueError("Supply only the chat request body. Configure authentication and the endpoint separately.")
        if type(request.get("stream", False)) is not bool or request.get("n", 1) != 1:
            raise ValueError("Supply one completion (n=1) with a boolean stream option.")
        messages = request.get("messages")
        if not isinstance(messages, list) or not messages or any(not isinstance(m, dict) for m in messages):
            raise ValueError("Expected a nonempty messages array.")
        if message_index is not None and (type(message_index) is not int or not 0 <= message_index < len(messages)):
            raise ValueError("The zero-based message index is outside messages.")
        if passages is not None and (not isinstance(passages, (list, tuple)) or not passages
                                     or any(not isinstance(p, str) or not p.strip() for p in passages)):
            raise ValueError("Passages must be a nonempty JSON array of nonblank rendered strings.")
        matches = []
        for i, message in enumerate(messages):
            if message_index is not None and i != message_index:
                continue
            content = message.get("content")
            if not isinstance(content, str):
                continue
            parts = passages if passages is not None else _auto_passages(content)
            if not parts:
                continue
            spans = []
            for part in parts:
                start = content.find(part)
                if (start < 0 or (spans and start < spans[-1][1])
                        or content.find(part, start + 1) != -1):
                    break
                spans.append((start, start + len(part)))
            if len(spans) == len(parts):
                matches.append((i, list(parts), spans))
        if len(matches) != 1:
            raise ValueError("Expected one text message containing each passage exactly once, in order. "
                             "Use --passages for custom formatting and --message-index for ambiguous messages.")
        self.request = request
        self.message_index, self.passages, self._spans = matches[0]

    def candidate(self, indices: Sequence[int]) -> dict:
        _index_list(indices, len(self.passages))
        keep = set(indices)
        messages = self.request["messages"].copy()
        message = messages[self.message_index].copy()
        content = message["content"]
        cursor = 0
        parts = []
        for i, (start, end) in enumerate(self._spans):
            if i not in keep:
                parts.append(content[cursor:start])
                cursor = end
        parts.append(content[cursor:])
        message["content"] = "".join(parts)
        messages[self.message_index] = message
        return {**self.request, "messages": messages}


def capture_chat(request: dict, passages: Sequence[str] | None, wrong_answer: str, complete: Completion,
                 *, message_index=None, max_calls=128, exact_limit=8, repeat=1, search="coverage") -> dict:
    """Return a data-only diagnosis. Calls include fresh checks of the full and selected inputs."""
    target = _answer(wrong_answer)
    if type(repeat) is not int or repeat < 1 or type(max_calls) is not int or max_calls <= 2 * repeat:
        raise ValueError("Reserve at least 1 search call and 2 × repeat fresh checks within --max-calls.")
    template = PassageRequest(request, passages, message_index)
    size = len(template.passages)
    full = tuple(range(size))
    observed = {}

    def probe(indices):
        reply = complete(template.candidate(indices))
        matches = _answer(reply) == target
        observed[tuple(indices)] = reply
        return matches

    report = diagnose(size, probe, max_calls=max_calls - 2 * repeat, exact_limit=exact_limit, search=search)
    for deletion in report["full_deletions"]:
        row = full[:deletion["index"]] + full[deletion["index"] + 1:]
        deletion["answer"] = observed[row]
    report["full_answer"] = observed[full]
    selected = report["witnesses"][0] if report["witnesses"] else None
    verification = {}
    if selected is not None:
        for label, indices in (("full", full), ("reduced", selected)):
            verification[label] = [complete(template.candidate(indices)) for _ in range(repeat)]
        if any(_answer(reply) != target for answers in verification.values() for reply in answers):
            report["status"] = "unstable_reproduction"
    return {"format": FORMAT, "request": request, "passages": template.passages,
            "message_index": template.message_index, "wrong_answer": wrong_answer,
            "indices": selected, "diagnosis": report, "verification": verification,
            "calls": report["calls"] + sum(map(len, verification.values())), "max_calls": max_calls}


def _replay_inputs(bundle, expect_answer=None, reduced_answer=None, model=None, system_prompt=None):
    if not isinstance(bundle, dict) or bundle.get("format") != FORMAT:
        raise ValueError("Expected a kv-bisect/rag-chat-v1 bundle.")
    if model is not None and (not isinstance(model, str) or not model.strip()):
        raise ValueError("Provide a nonempty model ID.")
    if not isinstance(bundle.get("passages"), list) or type(bundle.get("message_index")) is not int:
        raise ValueError("The bundle has no valid passage mapping.")
    template = PassageRequest(bundle.get("request"), bundle["passages"], bundle["message_index"])
    system_index = None
    if system_prompt is not None:
        positions = [i for i, item in enumerate(template.request["messages"]) if item.get("role") == "system"]
        if (not isinstance(system_prompt, str) or not system_prompt.strip() or len(positions) != 1
                or positions[0] == template.message_index):
            raise ValueError("A prompt override requires one separate system message and nonempty replacement text.")
        system_index = positions[0]
    indices = bundle.get("indices")
    _index_list(indices, len(template.passages))
    full_expected = bundle.get("wrong_answer") if expect_answer is None else expect_answer
    reduced_expected = full_expected if reduced_answer is None else reduced_answer
    expected = {"full": full_expected, "reduced": reduced_expected}
    for answer in expected.values():
        _answer(answer)
    bodies = {}
    for label, keep in (("full", range(len(template.passages))), ("reduced", indices)):
        body = template.candidate(keep)
        if model is not None:
            body["model"] = model
        if system_index is not None:
            body["messages"][system_index] = {**body["messages"][system_index], "content": system_prompt}
        bodies[label] = body
    return expected, bodies


def _check_replay(expected, bodies, complete, repeat):
    if type(repeat) is not int or repeat < 1:
        raise ValueError("--repeat must be positive.")
    actual = {label: [complete(body) for _ in range(repeat)] for label, body in bodies.items()}
    matched = all(_answer(answer) == _answer(expected[label]) for label in actual for answer in actual[label])
    return {"matched": matched, "expected": expected,
            "observed": actual, "calls": 2 * repeat}


def replay_chat(bundle: dict, complete: Completion, *, expect_answer=None, reduced_answer=None,
                model=None, system_prompt=None, repeat=2) -> dict:
    """Check original and minimized requests separately, optionally against an updated model."""
    expected, bodies = _replay_inputs(bundle, expect_answer, reduced_answer, model, system_prompt)
    return _check_replay(expected, bodies, complete, repeat)
