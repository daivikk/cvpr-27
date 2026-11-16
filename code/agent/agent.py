"""Model adapter and tool schema for Sequential HPO.

Provider imports are lazy so random dry evaluation needs no OpenAI credentials.
Scripted FakeClient for tests lives in tests/ (imported by sequential tests).
"""

from __future__ import annotations

import hashlib
import json
import os
import random
import sys
import time
from pathlib import Path
from typing import Any, Mapping, Sequence


def _stable_json(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True)


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def format_sweep_options(search_space: Mapping[str, Sequence[object]]) -> str:
    lines = ["SWEEP OPTIONS", ""]
    for field, values in search_space.items():
        lines.append(f"{field}:")
        for v in values:
            lines.append(f"  {v}")
        lines.append("")
    return "\n".join(lines).rstrip() + "\n"


def resolve_prompt(template: str, rounds: int, search_space: Mapping[str, Sequence[object]]) -> str:
    text = template.replace("{{ROUNDS}}", str(int(rounds)))
    text = text.replace("{{SWEEP_OPTIONS}}", format_sweep_options(search_space).rstrip())
    if not text.endswith("\n"):
        text += "\n"
    return text


def build_tool_schema(search_space: Mapping[str, Sequence[object]]) -> dict[str, Any]:
    properties = {}
    for field, values in search_space.items():
        # JSON enums: keep JSON-native types (float/str).
        enum_vals = []
        for v in values:
            if isinstance(v, (int, float)) and not isinstance(v, bool):
                enum_vals.append(float(v) if not isinstance(v, int) else v)
            else:
                enum_vals.append(v)
        # Prefer number for numeric axes.
        if all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in enum_vals):
            properties[field] = {"type": "number", "enum": enum_vals}
        else:
            properties[field] = {"type": "string", "enum": [str(v) for v in enum_vals]}
    return {
        "type": "function",
        "name": "run_experiment",
        "description": "Run one unseen configuration from the allowed hyperparameter sweep.",
        "parameters": {
            "type": "object",
            "properties": properties,
            "required": list(search_space.keys()),
            "additionalProperties": False,
        },
    }


def tool_schema_hash(schema: Mapping[str, Any]) -> str:
    return sha256_text(_stable_json(schema))


# --------------------------------------------------------------------------------------
# Reported decision rationales.
#
# These are the agent's SELF-REPORTED justification for the action it proposes. They are not
# privileged reasoning and must never be described as chain-of-thought. They are action
# metadata, not part of the experimental world: they are logged, never rendered back into
# evidence, and they have no effect on candidate resolution, scoring or the oracle.
# --------------------------------------------------------------------------------------

ACTION_SCHEMA_VERSION = "run_experiment.rationale_v2"
RATIONALE_FIELDS = ("rationale", "confidence")
RATIONALE_MAX_WORDS = 120

RATIONALE_PROPERTIES: dict[str, Any] = {
    "rationale": {
        "type": "string",
        "description": (
            "Concise 3-4 sentence justification for this experiment, grounded in the evidence "
            "observed so far."
        ),
    },
    "confidence": {
        "type": "integer",
        "minimum": 0,
        "maximum": 100,
        "description": "Confidence in this choice, 0-100.",
    },
}

# v2 removed `evidence_refs`. It asked the model to cite which prior experiments it relied on,
# which cannot be validated against anything the model actually attended to -- it is a claim
# about its own process, not an observable -- while the accepted trajectory already records what
# evidence was available at each turn. It also constrained the action schema on every single
# turn in service of a field no analysis depended on.


class RationaleError(ValueError):
    """Reported-rationale metadata was missing or malformed. Never silently repaired."""


def with_rationale_fields(schema: Mapping[str, Any]) -> dict[str, Any]:
    """Append the rationale metadata to an adapter's action schema.

    One generic extension: candidate resolution is untouched, so every world keeps its own
    legal action fields and simply carries the same three metadata fields alongside them.
    """
    out = json.loads(json.dumps(schema))  # deep copy, schemas are plain JSON
    params = out["parameters"]
    for name, prop in RATIONALE_PROPERTIES.items():
        if name in params["properties"]:
            raise RationaleError(f"action schema already defines {name!r}")
        params["properties"][name] = dict(prop)
    params["required"] = list(params.get("required", [])) + list(RATIONALE_FIELDS)
    return out


def split_action(action: Mapping[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    """Separate candidate-selection fields from reported-rationale metadata."""
    selection = {k: v for k, v in action.items() if k not in RATIONALE_FIELDS}
    metadata = {k: v for k, v in action.items() if k in RATIONALE_FIELDS}
    return selection, metadata


def validate_rationale(metadata: Mapping[str, Any], *, turn: int) -> dict[str, Any]:
    """Validate reported rationale metadata for one proposed action.

    Malformed output is rejected through the normal invalid-action retry path. Nothing is
    clamped, truncated or repaired.
    """
    missing = [f for f in RATIONALE_FIELDS if f not in metadata]
    if missing:
        raise RationaleError(f"missing required fields: {missing}")

    rationale = metadata["rationale"]
    if not isinstance(rationale, str) or not rationale.strip():
        raise RationaleError("rationale must be a non-empty string")
    words = len(rationale.split())
    if words > RATIONALE_MAX_WORDS:
        raise RationaleError(
            f"rationale is {words} words; keep it to 3-4 concise sentences "
            f"(at most {RATIONALE_MAX_WORDS} words)"
        )

    confidence = metadata["confidence"]
    if isinstance(confidence, bool) or not isinstance(confidence, int):
        raise RationaleError("confidence must be an integer from 0 to 100")
    if not 0 <= confidence <= 100:
        raise RationaleError(f"confidence {confidence} is outside 0-100")

    return {
        "rationale": rationale,
        "confidence": confidence,
        "rationale_words": words,
    }


# Retry ONLY transient transport failures. A quota / auth / configuration error is a fact about
# the environment, not noise: retrying it hides the cause, so fail clearly.
RETRYABLE_STATUS = frozenset({408, 409, 429, 500, 502, 503, 504})
MAX_API_ATTEMPTS = 4
BACKOFF_BASE_S = 2.0
REQUEST_TIMEOUT_S = 600.0


def is_retryable(exc: Exception) -> bool:
    status = getattr(exc, "status_code", None)
    if status is None:
        status = getattr(getattr(exc, "response", None), "status_code", None)
    if isinstance(status, int):
        return status in RETRYABLE_STATUS
    # No status at all: a connection reset or read timeout.
    name = type(exc).__name__
    return "Timeout" in name or "Connection" in name or "APIConnection" in name


class OpenAIResponsesClient:
    """Thin OpenAI Responses API wrapper (Portkey-compatible)."""

    def __init__(
        self,
        model: str,
        *,
        api_key: str | None = None,
        base_url: str | None = None,
    ) -> None:
        self.model = model
        key = api_key or os.environ.get("AI_SANDBOX_KEY") or os.environ.get("OPENAI_API_KEY")
        if not key:
            raise RuntimeError(
                "Missing API key: set AI_SANDBOX_KEY or OPENAI_API_KEY"
            )
        url = base_url or os.environ.get("OPENAI_BASE_URL") or os.environ.get(
            "PORTKEY_BASE_URL"
        )
        from openai import OpenAI

        kwargs: dict[str, Any] = {"api_key": key}
        if url:
            kwargs["base_url"] = url
            if "portkey.ai" in url:
                kwargs["default_headers"] = {"x-portkey-api-key": key}
        self._client = OpenAI(**kwargs)
        # Recorded in the manifest so runs never mix transports.
        self.base_url = url or "https://api.openai.com/v1"
        self.transport = "portkey" if (url and "portkey.ai" in url) else "openai_direct"

    def create(
        self,
        *,
        input_items: list[dict[str, Any]],
        tools: list[dict[str, Any]],
        instructions: str | None = None,
    ) -> dict[str, Any]:
        kwargs: dict[str, Any] = {
            "model": self.model,
            "input": input_items,
            "tools": tools,
            "tool_choice": "required",
        }
        if instructions:
            kwargs["instructions"] = instructions

        last: Exception | None = None
        for attempt in range(1, MAX_API_ATTEMPTS + 1):
            try:
                response = self._client.with_options(
                    timeout=REQUEST_TIMEOUT_S
                ).responses.create(**kwargs)
                break
            except Exception as exc:  # noqa: BLE001 - re-raised below unless transient
                if not is_retryable(exc) or attempt == MAX_API_ATTEMPTS:
                    raise
                last = exc
                delay = BACKOFF_BASE_S * (2 ** (attempt - 1))
                delay += random.uniform(0.0, 0.5 * delay)
                print(
                    f"[agent] transient API error ({type(exc).__name__}), "
                    f"retry {attempt}/{MAX_API_ATTEMPTS - 1} in {delay:.1f}s: {exc}",
                    file=sys.stderr,
                    flush=True,
                )
                time.sleep(delay)
        else:  # pragma: no cover - loop always breaks or raises
            raise RuntimeError(f"unreachable retry state: {last}")

        # Convert to plain dict for logging/tests.
        if hasattr(response, "model_dump"):
            return response.model_dump()
        return json.loads(response.json())


def as_input_item(item: Mapping[str, Any]) -> dict[str, Any]:
    """Replay a Responses output item as input; drop output-only fields like status."""

    def _strip(obj: Any) -> Any:
        if isinstance(obj, dict):
            return {k: _strip(v) for k, v in obj.items() if k != "status"}
        if isinstance(obj, list):
            return [_strip(x) for x in obj]
        return obj

    return _strip(dict(item))


def extract_tool_call(response: Mapping[str, Any]) -> tuple[str, dict[str, Any], str | None]:
    """Return (call_id, parsed_args, assistant_text)."""
    assistant_text_parts: list[str] = []
    output = response.get("output") or []
    for item in output:
        if item.get("type") == "message":
            for part in item.get("content") or []:
                if part.get("type") in ("output_text", "text") and part.get("text"):
                    assistant_text_parts.append(part["text"])
        if item.get("type") == "function_call":
            name = item.get("name")
            if name != "run_experiment":
                raise ValueError(f"unexpected tool: {name}")
            args_raw = item.get("arguments") or "{}"
            if isinstance(args_raw, str):
                args = json.loads(args_raw)
            else:
                args = dict(args_raw)
            call_id = item.get("call_id") or item.get("id") or "call_0"
            text = "\n".join(assistant_text_parts) if assistant_text_parts else None
            return str(call_id), args, text
    raise ValueError("no run_experiment tool call in model response")


def usage_from_response(response: Mapping[str, Any]) -> dict[str, int]:
    """Token accounting, including CACHED input.

    Raw input_tokens is an upper bound on cost: a sequential episode resends its whole
    transcript every turn, so most of each request is a prefix the provider has already seen
    and bills at a large discount. Recording cached_tokens is what makes an episode's real
    cost knowable instead of estimable.
    """
    usage = response.get("usage") or {}
    details = usage.get("input_tokens_details") or usage.get("prompt_tokens_details") or {}
    cached = int(details.get("cached_tokens") or 0)
    return {
        "cached_input_tokens": cached,
        "input_tokens": int(usage.get("input_tokens") or usage.get("prompt_tokens") or 0),
        "output_tokens": int(
            usage.get("output_tokens") or usage.get("completion_tokens") or 0
        ),
        "total_tokens": int(usage.get("total_tokens") or 0),
    }


def append_choice_and_evidence(
    input_items: list[dict[str, Any]],
    *,
    choice_text: str,
    text: str,
    image_path: str | Path | None = None,
) -> None:
    """DIAGNOSTIC ONLY: record a completed turn as plain messages, with no tool-call protocol.

    The Responses API refuses a `function_call` that is not accompanied by its paired `reasoning`
    item, so a transcript cannot simply drop reasoning and keep the tool calls. A variant that
    withholds accepted reasoning must therefore represent the whole turn differently: an
    assistant message recording WHICH configuration was run, then a user message carrying the
    evidence. The agent's record of its own choice is preserved; only the tool-call machinery and
    the encrypted reasoning are absent.
    """
    input_items.append(
        {"type": "message", "role": "assistant",
         "content": [{"type": "output_text", "text": choice_text}]}
    )
    content: list[dict[str, Any]] = [{"type": "input_text", "text": text}]
    if image_path is not None:
        import base64

        b64 = base64.standard_b64encode(Path(image_path).read_bytes()).decode("ascii")
        content.append({"type": "input_image", "image_url": f"data:image/png;base64,{b64}"})
    input_items.append({"type": "message", "role": "user", "content": content})


def append_tool_result(
    input_items: list[dict[str, Any]],
    *,
    call_id: str,
    text: str,
    image_path: str | Path | None = None,
) -> None:
    """Append a function_call_output item; optionally attach a vision PNG."""
    if image_path is None:
        input_items.append(
            {
                "type": "function_call_output",
                "call_id": call_id,
                "output": text,
            }
        )
        return
    # Responses API: provide output text plus an input_image content list when needed.
    import base64

    data = Path(image_path).read_bytes()
    b64 = base64.standard_b64encode(data).decode("ascii")
    input_items.append(
        {
            "type": "function_call_output",
            "call_id": call_id,
            "output": text,
        }
    )
    input_items.append(
        {
            "type": "message",
            "role": "user",
            "content": [
                {
                    "type": "input_image",
                    "image_url": f"data:image/png;base64,{b64}",
                }
            ],
        }
    )
