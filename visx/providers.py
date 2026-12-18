"""OpenAI, Anthropic and xAI clients behind one call: create(items, tool) -> response.

Items and responses use the OpenAI Responses format; the other two clients translate. No client
sets temperature, top_p or reasoning effort, so every model runs at its provider's defaults.
"""
from __future__ import annotations

import copy
import json
import os
import random
import time
import urllib.error
import urllib.request
import uuid

RETRYABLE = {408, 409, 429, 500, 502, 503, 504}
ATTEMPTS = 4
TIMEOUT_S = 600.0


class ProviderError(RuntimeError):
    pass


def client_for(model: str):
    if model.startswith("claude-"):
        return Anthropic(model)
    if model.startswith("grok-"):
        return XAI(model)
    return OpenAI(model)


def _key(env: str) -> str:
    if key := os.environ.get(env):
        return key
    raise ProviderError(f"set {env}")


def _retry(send):
    for attempt in range(1, ATTEMPTS + 1):
        try:
            return send()
        except urllib.error.HTTPError as exc:
            if exc.code not in RETRYABLE or attempt == ATTEMPTS:
                raise ProviderError(f"HTTP {exc.code}: {exc.read().decode(errors='replace')[:300]}") from exc
        except (urllib.error.URLError, TimeoutError, ConnectionError) as exc:
            if attempt == ATTEMPTS:
                raise ProviderError(str(exc)) from exc
        time.sleep(min(2.0 ** attempt, 30.0) * (0.5 + random.random()))


def _request(url: str, headers: dict, body: dict) -> urllib.request.Request:
    return urllib.request.Request(url, data=json.dumps(body).encode(),
                                  headers={**headers, "content-type": "application/json"})


def _post(url: str, headers: dict, body: dict) -> dict:
    def send():
        with urllib.request.urlopen(_request(url, headers, body), timeout=TIMEOUT_S) as r:
            return json.loads(r.read())
    return _retry(send)


def _call(call_id: str, name: str, arguments: str) -> dict:
    return {"type": "function_call", "id": call_id, "call_id": call_id, "name": name, "arguments": arguments}


def _text(text: str) -> dict:
    return {"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": text}]}


class OpenAI:
    def __init__(self, model: str):
        self.model = model
        self.url = os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1").rstrip("/") + "/responses"

    def create(self, items: list[dict], tool: dict) -> dict:
        body = {"model": self.model, "input": items, "tools": [tool], "tool_choice": "required"}
        r = _post(self.url, {"authorization": f"Bearer {_key('OPENAI_API_KEY')}"}, body)
        u = r.get("usage") or {}
        return {"output": r.get("output") or [], "usage": {
            "input_tokens": u.get("input_tokens", 0), "output_tokens": u.get("output_tokens", 0),
            "cached_tokens": (u.get("input_tokens_details") or {}).get("cached_tokens", 0)}}


class Anthropic:
    """One forced tool call per turn. A tool that enumerates configurations is sent strict, because
    the Anthropic API does not enforce a schema otherwise; OpenAI enforces it by default."""

    STRICT_UNSUPPORTED = ("minimum", "maximum")
    url = "https://api.anthropic.com/v1/messages"

    def __init__(self, model: str, max_tokens: int = 8192):
        self.model = model
        self.max_tokens = max_tokens

    def create(self, items: list[dict], tool: dict) -> dict:
        body = {"model": self.model, "max_tokens": self.max_tokens, "messages": self._messages(items),
                "tools": [self._tool(tool)],
                "tool_choice": {"type": "tool", "name": tool["name"], "disable_parallel_tool_use": True}}
        r = _post(self.url, {"x-api-key": _key("ANTHROPIC_API_KEY"), "anthropic-version": "2023-06-01"}, body)
        out = []
        for block in r.get("content") or []:
            if block["type"] == "tool_use":
                out.append(_call(block["id"], block["name"], json.dumps(block.get("input") or {})))
            elif block["type"] == "text":
                out.append(_text(block["text"]))
        u = r.get("usage") or {}
        cached = u.get("cache_read_input_tokens") or 0
        return {"output": out, "usage": {"input_tokens": (u.get("input_tokens") or 0) + cached,
                                         "output_tokens": u.get("output_tokens", 0), "cached_tokens": cached}}

    def _tool(self, tool: dict) -> dict:
        params = copy.deepcopy(tool["parameters"])
        out = {"name": tool["name"], "description": tool["description"], "input_schema": params}
        if {"configuration", "candidate_id"} & set(params["properties"]):
            for prop in params["properties"].values():
                for k in self.STRICT_UNSUPPORTED:
                    prop.pop(k, None)
            out["strict"] = True
        return out

    @staticmethod
    def _messages(items: list[dict]) -> list[dict]:
        msgs: list[dict] = []

        def push(role, block):
            if msgs and msgs[-1]["role"] == role:
                msgs[-1]["content"].append(block)
            else:
                msgs.append({"role": role, "content": [block]})

        for item in items:
            if item["type"] == "message":
                role = "assistant" if item["role"] == "assistant" else "user"
                for part in item["content"]:
                    if part["type"] == "input_image":
                        head, _, data = part["image_url"].partition(",")
                        push(role, {"type": "image", "source": {
                            "type": "base64", "media_type": head[5:].split(";")[0], "data": data}})
                    else:
                        push(role, {"type": "text", "text": part["text"]})
            elif item["type"] == "function_call":
                push("assistant", {"type": "tool_use", "id": item["call_id"], "name": item["name"],
                                   "input": json.loads(item["arguments"])})
            elif item["type"] == "function_call_output":
                push("user", {"type": "tool_result", "tool_use_id": item["call_id"],
                              "content": [{"type": "text", "text": item["output"]}]})
        return msgs


class XAI:
    """Streaming chat completions. A non-streaming request sends nothing until the full answer is
    ready, and long Grok turns were dropped by the network while idle."""

    url = "https://api.x.ai/v1/chat/completions"
    STALL_S = 300.0

    def __init__(self, model: str):
        self.model = model
        self.cache_key = f"visx-{uuid.uuid4().hex[:16]}"

    def create(self, items: list[dict], tool: dict) -> dict:
        body = {"model": self.model, "messages": self._messages(items),
                "tools": [{"type": "function", "function": tool}],
                "tool_choice": {"type": "function", "function": {"name": tool["name"]}},
                "stream": True, "stream_options": {"include_usage": True}, "prompt_cache_key": self.cache_key}
        headers = {"authorization": f"Bearer {_key('XAI_API_KEY')}", "accept": "text/event-stream"}
        calls, text, usage = _retry(lambda: self._stream(_request(self.url, headers, body)))
        out = [_call(c["id"], c["name"], c["args"] or "{}") for _, c in sorted(calls.items())]
        if text:
            out.append(_text(text))
        cached = (usage.get("prompt_tokens_details") or {}).get("cached_tokens", 0)
        return {"output": out, "usage": {"input_tokens": usage.get("prompt_tokens", 0),
                                         "output_tokens": usage.get("completion_tokens", 0), "cached_tokens": cached}}

    def _stream(self, request):
        calls, text, usage = {}, [], {}
        with urllib.request.urlopen(request, timeout=self.STALL_S) as r:
            for raw in r:
                line = raw.decode("utf-8", "replace").strip()
                if not line.startswith("data:") or line == "data: [DONE]":
                    continue
                event = json.loads(line[5:])
                usage = event.get("usage") or usage
                for choice in event.get("choices") or []:
                    delta = choice.get("delta") or {}
                    text.append(delta.get("content") or "")
                    for tc in delta.get("tool_calls") or []:
                        slot = calls.setdefault(tc.get("index", 0), {"id": None, "name": None, "args": ""})
                        fn = tc.get("function") or {}
                        slot["id"] = tc.get("id") or slot["id"]
                        slot["name"] = fn.get("name") or slot["name"]
                        slot["args"] += fn.get("arguments") or ""
        return calls, "".join(text), usage

    @staticmethod
    def _messages(items: list[dict]) -> list[dict]:
        msgs = []
        for item in items:
            if item["type"] == "message":
                parts = [{"type": "image_url", "image_url": {"url": p["image_url"]}} if p["type"] == "input_image"
                         else {"type": "text", "text": p["text"]} for p in item["content"]]
                msgs.append({"role": "assistant" if item["role"] == "assistant" else "user", "content": parts})
            elif item["type"] == "function_call":
                msgs.append({"role": "assistant", "content": None, "tool_calls": [{
                    "id": item["call_id"], "type": "function",
                    "function": {"name": item["name"], "arguments": item["arguments"]}}]})
            elif item["type"] == "function_call_output":
                msgs.append({"role": "tool", "tool_call_id": item["call_id"], "content": item["output"]})
        return msgs
