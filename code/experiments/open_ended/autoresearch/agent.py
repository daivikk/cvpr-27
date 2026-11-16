"""OpenAI Responses loop and four tools. Identical across conditions."""

from __future__ import annotations

import base64
import time
import json
import os
from pathlib import Path

from harness.evidence import QueryError, VISION_STATUS
from harness import runner

INSPECT_EXPIRED_STUB = "Evidence expired from context. Re-call inspect_run for the full record."
DEFAULT_WORKING_SET_SIZE = 5

TOOLS = [
    {
        "type": "function",
        "name": "shell",
        "description": "Run a shell command in the research workspace. No GPU. prepare.py is read-only.",
        "parameters": {
            "type": "object",
            "properties": {
                "command": {"type": "string"},
                "timeout": {"type": "integer", "default": 120},
            },
            "required": ["command"],
        },
    },
    {
        "type": "function",
        "name": "apply_patch",
        "description": "Replace the first occurrence of old_str with new_str in train.py.",
        "parameters": {
            "type": "object",
            "properties": {
                "path": {"type": "string"},
                "old_str": {"type": "string"},
                "new_str": {"type": "string"},
            },
            "required": ["path", "old_str", "new_str"],
        },
    },
    {
        "type": "function",
        "name": "run_experiment",
        "description": (
            "Run scored training on the current train.py. Requires a short description of the idea. "
            "Success returns only run_id and status. Inspect that run_id before the next experiment."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "description": {
                    "type": "string",
                    "description": "Short description of the idea being tested.",
                },
            },
            "required": ["description"],
        },
    },
    {
        "type": "function",
        "name": "inspect_run",
        "description": (
            "Inspect the complete empirical record of one or more scored experiments, "
            "including the full per-step training trajectory and final evaluation "
            "(never a step crop). Pass at most 5 distinct run IDs to compare experiments. "
            "Fields: step, progress_pct, train_loss_ema, lrm (learning-rate multiplier), "
            "dt_ms, tok_per_sec, epoch, remaining_seconds; finals status, val_bpb, "
            "training_seconds, total_seconds, peak_vram_mb, total_tokens_M, "
            "num_steps, num_params_M, depth."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "run_ids": {
                    "type": "array",
                    "items": {"type": "string"},
                    "minItems": 1,
                    "maxItems": 5,
                    "description": "Scored runs to inspect together, e.g. ['run_000', 'run_004']. At most 5.",
                },
                "x_axis": {
                    "type": "string",
                    "enum": ["progress", "step"],
                    "default": "progress",
                },
            },
            "required": ["run_ids"],
        },
    },
]


# Default API gateway.
PORTKEY_BASE_URL = "https://api.portkey.ai/v1"


def load_sandbox_key(cfg: dict | None = None) -> str:
    """Host-only credential. Never mounted into a sandbox, never logged.

    Read from `api_key_file` in the config if set, else from AI_SANDBOX_KEY.
    """
    key_file = (cfg or {}).get("api_key_file")
    if key_file:
        path = Path(key_file).expanduser()
        if not path.is_file():
            raise RuntimeError(f"api_key_file {path} not found")
        key = path.read_text().strip().splitlines()[0].strip() if path.read_text().strip() else ""
        if not key:
            raise RuntimeError(f"api_key_file {path} is empty")
        return key
    key = os.environ.get("AI_SANDBOX_KEY")
    if key:
        return key
    env_path = Path.home() / ".ai_sandbox_env"
    if env_path.is_file():
        for line in env_path.read_text().splitlines():
            s_ = line.strip()
            if s_.startswith("export AI_SANDBOX_KEY="):
                s_ = s_.split("=", 1)[1].strip().strip("'\"")
            elif s_.startswith("AI_SANDBOX_KEY="):
                s_ = s_.split("=", 1)[1].strip().strip("'\"")
            else:
                continue
            if s_:
                return s_
    raise RuntimeError(
        "No API credential. Set api_key_file in config.yaml, or AI_SANDBOX_KEY / ~/.ai_sandbox_env."
    )


class QuotaExhausted(RuntimeError):
    """API quota/usage limit. Terminal for the arm; not a scientific outcome."""


class AmbiguousGenerationFailure(RuntimeError):
    """A failure that may have occurred AFTER the model began generating.

    Never retried: re-issuing could silently resample the agent's decision. The arm stops and its
    matched pair is replaced by a reserve.
    """


# Failure signatures that are provably pre-generation: the request never reached the model, so no
# tokens were produced and re-issuing cannot resample a decision.
_PRE_GENERATION = ("APIConnectionError", "APITimeoutError", "ConnectionError", "ConnectTimeout",
                   "RateLimitError", "InternalServerError", "ServiceUnavailable")
_QUOTA_MARKERS = ("usage limit", "quota", "error code: 04", "insufficient_quota", "billing")


def classify_api_failure(exc: Exception) -> str:
    """pre_generation | quota | ambiguous. Default is ambiguous: unknown failures are never retried."""
    name = type(exc).__name__
    blob = f"{name}: {exc}".lower()
    if any(m in blob for m in _QUOTA_MARKERS):
        return "quota"
    status = getattr(exc, "status_code", None) or getattr(getattr(exc, "response", None), "status_code", None)
    if name == "APITimeoutError":
        # A read timeout may have arrived after generation began. Connect timeouts are safe, but the
        # SDK does not distinguish them here, so this is deliberately treated as ambiguous.
        return "ambiguous"
    if name in _PRE_GENERATION or status in (429, 500, 502, 503, 504):
        return "pre_generation"
    return "ambiguous"


class OpenAIClient:
    def __init__(self, cfg: dict):
        self.api_failures: list[dict] = []
        self.max_pre_generation_retries = int(cfg.get("max_pre_generation_retries", 4))
        self.backoff_base = float(cfg.get("retry_backoff_base_seconds", 2.0))
        key = load_sandbox_key(cfg)
        from openai import OpenAI
        # api_base_url selects the route; the gateway header is sent only to the gateway.
        base = cfg.get("api_base_url") or cfg.get("portkey_base_url") or PORTKEY_BASE_URL
        headers = {"x-portkey-api-key": key} if "portkey" in base else None
        self.base_url = base
        self.client = OpenAI(api_key=key, base_url=base, default_headers=headers)
        self.model = cfg["model"]
        self.reasoning_effort = cfg.get("reasoning_effort")
        self.max_output_tokens = cfg.get("max_output_tokens")

    def respond(self, input_items: list, tools: list):
        """Retry ONLY failures that are provably pre-generation.

        Re-issuing a request that may already have produced tokens would silently resample the
        agent's scientific decision, and the probability of hitting such a failure scales with
        request payload size -- i.e. with the condition, since Text and Vision send very different
        payloads. An ambiguous failure is therefore terminal for the arm, not retried: it raises
        AmbiguousGenerationFailure, the arm stops with a recorded stopping reason, and its matched
        pair is replaced by a reserve rather than continued from a resampled decision.
        """
        kwargs = {"model": self.model, "input": input_items, "tools": tools}
        if self.max_output_tokens:
            kwargs["max_output_tokens"] = self.max_output_tokens
        if self.reasoning_effort:
            kwargs["reasoning"] = {"effort": self.reasoning_effort}
        attempt = 0
        while True:
            try:
                return self.client.responses.create(**kwargs)
            except Exception as exc:                                  # noqa: BLE001
                kind = classify_api_failure(exc)
                self.api_failures.append({"attempt": attempt, "kind": kind,
                                          "type": type(exc).__name__, "detail": str(exc)[:300]})
                if kind == "quota":
                    raise QuotaExhausted(str(exc)[:300]) from exc
                if kind != "pre_generation" or attempt >= self.max_pre_generation_retries:
                    raise AmbiguousGenerationFailure(
                        f"{kind}: {type(exc).__name__}: {str(exc)[:300]}") from exc
                attempt += 1
                time.sleep(min(self.backoff_base * (2 ** (attempt - 1)), 60.0))


def dispatch(traj: runner.Trajectory, name: str, arguments: dict) -> dict:
    if traj.pending_run_id and name != "inspect_run":
        return {
            "error": (
                f"inspect pending {traj.pending_run_id} before using {name}; "
                "inspect_run is the only allowed tool until that experiment is resolved"
            )
        }
    if name == "shell":
        return runner.shell(traj, arguments["command"], int(arguments.get("timeout") or 120))
    if name == "apply_patch":
        return runner.apply_patch(traj, arguments["path"], arguments["old_str"], arguments["new_str"])
    if name == "run_experiment":
        return runner.run_experiment(traj, description=arguments.get("description"))
    if name == "inspect_run":
        try:
            return runner.inspect_run(traj, arguments)
        except QueryError as exc:
            return {"error": str(exc)}
        except Exception as exc:
            return {"error": f"inspect failed: {exc}"}
    return {"error": f"unknown tool {name}"}


def _calls(response) -> list:
    out = []
    for item in getattr(response, "output", None) or []:
        if getattr(item, "type", None) in ("function_call", "tool_call"):
            out.append(item)
    return out


def _dump(item) -> dict:
    """Serialize a Responses output item for the next `input` list.

    The SDK stores the API field `async` as `async_`. Sending `async_` back
    is a 400. Use wire names and drop unset fields.
    """
    if hasattr(item, "model_dump"):
        try:
            data = item.model_dump(by_alias=True, exclude_none=True, exclude_unset=True)
        except TypeError:
            data = item.model_dump()
    elif isinstance(item, dict):
        data = dict(item)
    else:
        return {"type": getattr(item, "type", "message"), "content": str(item)}
    if "async_" in data:
        val = data.pop("async_")
        if val is not None:
            data["async"] = val
    return data


def _usage(response) -> dict:
    u = getattr(response, "usage", None)
    if u is None:
        return {}
    if hasattr(u, "model_dump"):
        return u.model_dump()
    return dict(getattr(u, "__dict__", {}) or {})


def _item_type(item) -> str:
    if isinstance(item, dict):
        return str(item.get("type") or "")
    return str(getattr(item, "type", "") or "")


def _item_call_id(item) -> str | None:
    if isinstance(item, dict):
        return item.get("call_id") or item.get("id")
    return getattr(item, "call_id", None) or getattr(item, "id", None)


def _item_name(item) -> str | None:
    if isinstance(item, dict):
        return item.get("name")
    return getattr(item, "name", None)


def _inspect_output_is_full(item) -> bool:
    if isinstance(item, dict):
        return item.get("output") != INSPECT_EXPIRED_STUB
    return True


def vision_output_parts(png_paths: list[str]) -> list[dict]:
    output: list[dict] = [{"type": "input_text", "text": VISION_STATUS}]
    for png_path in png_paths:
        b64 = base64.standard_b64encode(Path(png_path).read_bytes()).decode("ascii")
        output.append({"type": "input_image", "image_url": f"data:image/png;base64,{b64}"})
    return output


def _image_tool_output(call_id: str, png_paths: list[str]) -> dict:
    """One inspect → fixed summary/dynamics/systems pages on the same tool result."""
    return {
        "type": "function_call_output",
        "call_id": call_id,
        "output": vision_output_parts(png_paths),
    }


def _inspect_call_args(items: list) -> dict[str, dict]:
    args_by_cid: dict[str, dict] = {}
    for item in items:
        if _item_type(item) not in ("function_call", "tool_call"):
            continue
        if _item_name(item) != "inspect_run":
            continue
        cid = _item_call_id(item)
        if not cid:
            continue
        raw = item.get("arguments") if isinstance(item, dict) else getattr(item, "arguments", None)
        try:
            parsed = json.loads(raw) if isinstance(raw, str) else dict(raw or {})
        except (json.JSONDecodeError, TypeError):
            parsed = {}
        args_by_cid[str(cid)] = parsed
    return args_by_cid


def compact_rich_evidence(items: list, traj: runner.Trajectory, eligible_end: int) -> dict:
    """Cover-once compaction of already-shown inspect outputs.

    Each resident run may appear richly at most once. Newest inspects win.
    Items at index >= eligible_end have not yet been shown to the model.
    """
    from harness.state import render_inspect_bundle, working_set_run_ids

    resident = working_set_run_ids(traj)
    resident_set = set(resident)
    args_by_cid = _inspect_call_args(items)
    inspect_idxs: list[int] = []
    for i, item in enumerate(items):
        if i >= eligible_end:
            break
        if _item_type(item) != "function_call_output":
            continue
        cid = _item_call_id(item)
        if cid and str(cid) in args_by_cid:
            inspect_idxs.append(i)
    covered: list[str] = []
    covered_set: set[str] = set()
    pruned: list[str] = []
    rehydrated: list[str] = []
    stubbed = 0
    for i in reversed(inspect_idxs):
        item = items[i]
        cid = str(_item_call_id(item))
        q = args_by_cid.get(cid) or {}
        run_ids = list(q.get("run_ids") or [])
        x_axis = q.get("x_axis") or "progress"
        needed = [r for r in run_ids if r in resident_set and r not in covered_set]
        if not needed:
            if _inspect_output_is_full(item):
                item["output"] = INSPECT_EXPIRED_STUB
                stubbed += 1
            pruned.append(cid)
            continue
        if set(needed) != set(run_ids) or not _inspect_output_is_full(item):
            bundle = render_inspect_bundle(traj, needed, x_axis)
            if traj.condition == "vision":
                item["output"] = vision_output_parts(bundle["paths"])
            else:
                item["output"] = json.dumps({"content": bundle["text"]})
            rehydrated.extend(needed)
        covered.extend(needed)
        covered_set.update(needed)
    return {
        "resident_run_ids": resident,
        "rich_run_ids": covered,
        "pruned_call_ids": pruned,
        "rehydrated_run_ids": rehydrated,
        "stubbed": stubbed,
    }


def run_loop(traj: runner.Trajectory, prompt: str, client, resume_from: dict | None = None) -> None:
    from harness import v5
    max_turns = int(traj.cfg.get("max_agent_turns", 500))
    closing = False
    if resume_from is not None:
        # v5: restore the EXACT conversation. Image parts come back from content-addressed blobs,
        # so the model receives byte-identical bytes; nothing is ever re-rendered on resume.
        items = resume_from["items"]
        st = resume_from["state"]
        shown_end = int(st["shown_end"])
        start_turn = int(st["turn"])
        traj.event("resume", restored_turn=start_turn, restored_items=len(items),
                   attempts=traj.attempts, incumbent_run_id=traj.incumbent_run_id)
    else:
        items = [{"role": "user", "content": prompt}]
        shown_end = 0
        start_turn = 0
    for turn in range(start_turn, max_turns):
        v5.save_checkpoint(traj, items, turn=turn, shown_end=shown_end)
        stats = compact_rich_evidence(items, traj, shown_end)
        traj.event(
            "context_state",
            turn=turn,
            resident_run_ids=stats["resident_run_ids"],
            rich_run_ids=stats["rich_run_ids"],
            pruned_call_ids=stats["pruned_call_ids"],
            rehydrated_run_ids=stats["rehydrated_run_ids"],
            input_tokens_previous_turn=traj.last_input_tokens,
        )
        if stats["stubbed"]:
            traj.event(
                "context_prune",
                inspect_kept=len(stats["rich_run_ids"]),
                inspect_stubbed=stats["stubbed"],
            )
        response = client.respond(items, TOOLS)
        usage = _usage(response)
        traj.event("api_usage", turn=turn, model=traj.cfg["model"], usage=usage, id=getattr(response, "id", None))
        tok = usage.get("input_tokens") if isinstance(usage, dict) else None
        if isinstance(tok, int):
            traj.last_input_tokens = tok
        calls = _calls(response)
        for item in getattr(response, "output", None) or []:
            items.append(_dump(item))
        shown_end = len(items)
        text = getattr(response, "output_text", None) or ""
        traj.event("assistant", turn=turn, text=text, n_tool_calls=len(calls))
        if not calls:
            if traj.remaining > 0:
                msg = f"Continue autonomous research. You have {traj.remaining} scored experiment attempts remaining."
                traj.event("continuation", remaining=traj.remaining)
                items.append({"role": "user", "content": msg})
                continue
            break
        for call in calls:
            name = getattr(call, "name", None) or call.get("name")
            raw_args = getattr(call, "arguments", None) or call.get("arguments") or "{}"
            call_id = getattr(call, "call_id", None) or getattr(call, "id", None) or call.get("call_id")
            try:
                arguments = json.loads(raw_args) if isinstance(raw_args, str) else dict(raw_args)
            except json.JSONDecodeError:
                arguments, result = {}, {"error": "invalid JSON arguments"}
            else:
                result = dispatch(traj, name, arguments)
            traj.event("tool_call", turn=turn, name=name, arguments={k: v for k, v in arguments.items() if k != "content"})
            image_paths = list(result.get("image_paths") or [])
            if not image_paths and result.get("image_path"):
                image_paths = [result["image_path"]]
            public = {k: v for k, v in result.items() if k not in ("image_path", "image_paths")}
            traj.event("tool_result", turn=turn, name=name, keys=sorted(public.keys()), status=public.get("status"), error=public.get("error"))
            if image_paths:
                items.append(_image_tool_output(call_id, image_paths))
            else:
                items.append({"type": "function_call_output", "call_id": call_id, "output": json.dumps(public)})
        v5.save_checkpoint(traj, items, turn=turn + 1, shown_end=shown_end)
        if traj.remaining <= 0:
            if closing:
                break
            closing = True
            traj.event("post_budget_turn")
            continue
    else:
        traj.truncated = True
    runner.finish(traj)
