"""OpenAI-compatible transport for one finished assistant text answer."""
import http.client
import json
import os
import urllib.error
import urllib.parse
import urllib.request


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def _events(stream):
    data = []
    for line in stream:
        line = line.decode("utf-8").rstrip("\r\n")
        if not line and data:
            yield "\n".join(data)
            data.clear()
        elif line.startswith("data:"):
            data.append(line[5:].removeprefix(" "))
    if data:
        yield "\n".join(data)


def _stream_answer(stream):
    parts = []
    stopped = False
    for event in _events(stream):
        if event == "[DONE]":
            if stopped and "".join(parts).strip():
                return "".join(parts)
            break
        packet = json.loads(event)
        choices = packet.get("choices") if isinstance(packet, dict) else None
        if choices == [] and isinstance(packet.get("usage"), dict):
            continue
        if not isinstance(choices, list) or len(choices) != 1 or not isinstance(choices[0], dict):
            raise ValueError("Malformed chat stream: expected one choice.")
        choice = choices[0]
        delta = choice.get("delta")
        if (stopped or choice.get("index", 0) != 0 or not isinstance(delta, dict)
                or choice.get("finish_reason") not in (None, "stop") or delta.get("refusal")
                or delta.get("function_call") or delta.get("tool_calls")):
            raise ValueError("Chat stream did not return a finished text answer.")
        content = delta.get("content")
        if content is not None:
            if not isinstance(content, str):
                raise ValueError("Expected text content in chat stream.")
            parts.append(content)
        stopped = choice.get("finish_reason") == "stop"
    raise ValueError("Incomplete chat stream: expected text, a stop reason and [DONE].")


def chat_client(url: str, timeout: float = 60):
    """Return a text completion callable for the explicitly selected API base."""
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
                if body.get("stream"):
                    if response.headers.get_content_type() != "text/event-stream":
                        raise ValueError("Expected text/event-stream for a streaming chat request.")
                    return _stream_answer(response)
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
