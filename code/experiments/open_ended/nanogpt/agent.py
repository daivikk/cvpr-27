"""OpenAI Responses loop and four tools. Identical across conditions.

Ported from ../autoresearch/harness/agent.py (branch autoresearch, edcaf0d).
Kept verbatim in behaviour: dispatch and its pending-inspect gate, _dump's
async_ fix, cover-once context compaction with rehydration, one post-budget
turn, continuation nudges.
Added:
  * a checkpoint after every model response and every tool result, so an
    interrupted trajectory resumes with the exact conversation, working set,
    pending state and counters (pair 16 lost a whole pair to a quota error);
  * retry with backoff on transient API failures.
"""

from __future__ import annotations

import base64
import hashlib
import json
import os
import shutil
import sys
import time
from pathlib import Path
from urllib.parse import urlparse

from harness import runner
from harness.evidence import VISION_STATUS, QueryError

INSPECT_EXPIRED_STUB = "Evidence expired from context. Re-call inspect_run for the full record."

TOOLS = [
    {
        "type": "function",
        "name": "shell",
        "description": (
            "Run a shell command in the research workspace. No GPU, no network. "
            "task_config.py, stream.py, harness_rt.py and wire.py are read-only."
        ),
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
        "description": (
            "Replace the first occurrence of old_str with new_str in model.py, train.py, "
            "or a file under scratch/."
        ),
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
            "Run scored training on the current model.py and train.py. Requires a short "
            "description of the idea. Success returns only run_id and status. Inspect that "
            "run_id before the next experiment."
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
            "Inspect the complete empirical record of one or more scored experiments: all 128 "
            "rows of the training record, indexed by token progress, and the final evaluation "
            "(never a cropped window). Pass at most 5 distinct run IDs to compare experiments. "
            "Per-row fields: bin, progress_pct, tokens_M, n_steps, train_loss_mean, "
            "train_loss_max, probe_loss (16 of 128 rows; a cheap mid-run measurement, not the "
            "score), lr, grad_norm_mean, grad_norm_max, dt_ms_mean, tok_per_sec_mean, "
            "update_ratio_mean. Finals: status, research_val_loss (the score), training_seconds, "
            "eval_seconds, total_seconds, tokens_M, num_steps, num_params_M, n_layer, n_embd, "
            "batch_tokens, peak_vram_mb, tok_per_sec_mean."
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
                    "enum": ["progress", "tokens"],
                    "default": "progress",
                },
            },
            "required": ["run_ids"],
        },
    },
]

PORTKEY_BASE_URL = "https://api.portkey.ai/v1"
_RETRY_STATUS = {408, 409, 425, 429, 500, 502, 503, 504}


class QuotaExhausted(RuntimeError):
    """Not transient on any timescale a job can wait out. Stop, keep the checkpoint."""


def _is_quota_error(exc) -> bool:
    text = str(exc).lower()
    return getattr(exc, "status_code", None) == 412 or "usage limit exceeded" in text


def load_sandbox_key(cfg: dict | None = None) -> str:
    """Host-only credential. Never mounted into sandboxes, never logged.

    Read from `api_key_file` in the config if set, else from AI_SANDBOX_KEY.
    """
    key_file = (cfg or {}).get("api_key_file")
    if key_file:
        path = Path(key_file).expanduser()
        if not path.is_file():
            raise RuntimeError(f"api_key_file {path} not found")
        key = path.read_text().strip()
        if not key:
            raise RuntimeError(f"api_key_file {path} is empty")
        return key
    key = os.environ.get("AI_SANDBOX_KEY")
    if key:
        return key
    env_path = Path.home() / ".ai_sandbox_env"
    if env_path.is_file():
        for line in env_path.read_text().splitlines():
            s = line.strip()
            if s.startswith("export AI_SANDBOX_KEY="):
                s = s.split("=", 1)[1].strip().strip("'\"")
            elif s.startswith("AI_SANDBOX_KEY="):
                s = s.split("=", 1)[1].strip().strip("'\"")
            else:
                continue
            if s:
                return s
    raise RuntimeError(
        "AI_SANDBOX_KEY is not set. Source ~/.ai_sandbox_env "
        "(Princeton Portkey sandbox key, not an api.openai.com key)."
    )


# Response headers worth keeping for auditability. Anything that could carry a
# secret is excluded by pattern, even if a gateway happens to echo it.
_ROUTE_HEADER_PREFIXES = ("x-portkey-", "openai-", "x-request-id", "x-ratelimit-limit")
_SECRET_MARKERS = ("key", "auth", "token", "secret", "cookie", "organization", "project")


def route_info(response, headers) -> dict:
    """Which model actually served this turn, with what settings, via which route.
    Never includes the credential."""
    reasoning = getattr(response, "reasoning", None)
    info = {
        "served_model": getattr(response, "model", None),
        "service_tier": getattr(response, "service_tier", None),
        "temperature": getattr(response, "temperature", None),
        "top_p": getattr(response, "top_p", None),
        "reasoning_effort": getattr(reasoning, "effort", None) if reasoning is not None else None,
        "system_fingerprint": getattr(response, "system_fingerprint", None),
    }
    route = {}
    try:
        for k, v in dict(headers or {}).items():
            lk = k.lower()
            prefix = next((p for p in _ROUTE_HEADER_PREFIXES if lk.startswith(p)), None)
            if prefix is None:
                continue
            # Check the part after the vendor prefix: "portkey" itself contains "key".
            suffix = lk[len(prefix):]
            if any(m in suffix for m in _SECRET_MARKERS):
                continue
            route[lk] = v
    except Exception:
        pass
    info["route_headers"] = route
    return info


class OpenAIClient:
    def __init__(self, cfg: dict):
        key = load_sandbox_key(cfg)
        from openai import OpenAI

        base = cfg.get("api_base_url") or cfg.get("portkey_base_url") or PORTKEY_BASE_URL
        # A gateway route authenticates on its own header; a direct provider route does not.
        headers = {"x-portkey-api-key": key} if "portkey" in base else None
        self.base_url = base
        self.client = OpenAI(api_key=key, base_url=base, default_headers=headers)
        self.model = cfg["model"]
        self.reasoning_effort = cfg.get("reasoning_effort")
        self.max_output_tokens = cfg.get("max_output_tokens")
        self.retries = int(cfg.get("api_retries", 6))
        self.backoff = float(cfg.get("api_backoff_seconds", 30))

    def respond(self, input_items: list, tools: list):
        import openai

        kwargs = {"model": self.model, "input": input_items, "tools": tools}
        if self.max_output_tokens:
            kwargs["max_output_tokens"] = self.max_output_tokens
        if self.reasoning_effort:
            kwargs["reasoning"] = {"effort": self.reasoning_effort}
        delay = self.backoff
        for attempt in range(self.retries + 1):
            try:
                raw = self.client.responses.with_raw_response.create(**kwargs)
                response = raw.parse()
                self.last_route = route_info(response, raw.headers)
                return response
            except openai.APIStatusError as exc:
                if _is_quota_error(exc):
                    raise QuotaExhausted(
                        f"API quota exhausted ({exc.status_code}): {str(exc)[:200]}. "
                        "Trajectory state is checkpointed; rerun with --resume once quota is restored."
                    ) from exc
                if exc.status_code not in _RETRY_STATUS or attempt == self.retries:
                    raise
                reason = f"HTTP {exc.status_code}"
            except (openai.APIConnectionError, openai.APITimeoutError) as exc:
                if attempt == self.retries:
                    raise
                reason = type(exc).__name__
            print(f"[api] {reason}; retry {attempt + 1}/{self.retries} in {delay:.0f}s",
                  file=sys.stderr, flush=True)
            time.sleep(delay)
            delay = min(delay * 2, 600.0)
        raise RuntimeError("unreachable")

    def preflight(self) -> None:
        """One tiny request before spending GPU time on a pair."""
        import openai

        try:
            self.client.responses.create(model=self.model, input="Reply with: ok", max_output_tokens=16)
        except openai.APIStatusError as exc:
            if _is_quota_error(exc):
                raise QuotaExhausted(f"API preflight: quota exhausted ({exc.status_code})") from exc
            raise


def dispatch(traj: runner.Trajectory, name: str, arguments: dict) -> dict:
    if traj.pending_run_id and name != "inspect_run":
        return {
            "error": (
                f"inspect pending {traj.pending_run_id} before using {name}; "
                "inspect_run is the only allowed tool until that experiment is resolved"
            )
        }
    try:
        if name == "shell":
            return runner.shell(traj, arguments["command"], int(arguments.get("timeout") or 120))
        if name == "apply_patch":
            return runner.apply_patch(traj, arguments["path"], arguments["old_str"], arguments["new_str"])
        if name == "run_experiment":
            return runner.run_experiment(traj, description=arguments.get("description"))
        if name == "inspect_run":
            return runner.inspect_run(traj, arguments)
    except QueryError as exc:
        return {"error": str(exc)}
    except KeyError as exc:
        return {"error": f"missing argument {exc}"}
    return {"error": f"unknown tool {name}"}


def _calls(response) -> list:
    return [it for it in (getattr(response, "output", None) or [])
            if getattr(it, "type", None) in ("function_call", "tool_call")]


def _dump(item) -> dict:
    """Serialize a Responses output item for the next `input` list.

    The SDK stores the API field `async` as `async_`. Sending `async_` back is a
    400. Use wire names, drop unset fields.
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
    if isinstance(u, dict):
        return dict(u)
    if hasattr(u, "model_dump"):
        return u.model_dump()
    return dict(getattr(u, "__dict__", {}) or {})


def _item_type(item) -> str:
    return str((item.get("type") if isinstance(item, dict) else getattr(item, "type", "")) or "")


def _item_call_id(item) -> str | None:
    if isinstance(item, dict):
        return item.get("call_id") or item.get("id")
    return getattr(item, "call_id", None) or getattr(item, "id", None)


def _item_name(item) -> str | None:
    return item.get("name") if isinstance(item, dict) else getattr(item, "name", None)


def _inspect_output_is_full(item) -> bool:
    return item.get("output") != INSPECT_EXPIRED_STUB if isinstance(item, dict) else True


def text_output_parts(text: str) -> list[dict]:
    """Text evidence as native text content with real newlines -- the same outer
    wrapper Vision uses (a content-part list), never a JSON-escaped string."""
    return [{"type": "input_text", "text": text}]


def vision_output_parts(png_paths: list[str]) -> list[dict]:
    output: list[dict] = [{"type": "input_text", "text": VISION_STATUS}]
    for png_path in png_paths:
        b64 = base64.standard_b64encode(Path(png_path).read_bytes()).decode("ascii")
        output.append({"type": "input_image", "image_url": f"data:image/png;base64,{b64}"})
    return output


def _inspect_call_args(items: list) -> dict[str, dict]:
    args_by_cid: dict[str, dict] = {}
    for item in items:
        if _item_type(item) not in ("function_call", "tool_call") or _item_name(item) != "inspect_run":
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


def compact_rich_evidence(items: list, traj: runner.Trajectory, eligible_end: int, turn: int = -1) -> dict:
    """Cover-once compaction of already-shown inspect outputs.

    Each resident run may appear richly at most once; newest inspects win.
    Items at index >= eligible_end have not yet been shown to the model.
    """
    from harness.state import render_inspect_bundle, working_set_run_ids

    resident = working_set_run_ids(traj)
    resident_set = set(resident)
    args_by_cid = _inspect_call_args(items)
    inspect_idxs = [
        i for i, item in enumerate(items[:eligible_end])
        if _item_type(item) == "function_call_output" and str(_item_call_id(item)) in args_by_cid
    ]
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
            try:
                bundle = render_inspect_bundle(traj, needed, x_axis)
            except QueryError:
                continue
            if traj.condition == "vision":
                item["output"] = vision_output_parts(bundle["paths"])
            else:
                item["output"] = text_output_parts(bundle["text"])
            transcript(traj, "rehydrate", turn, call_id=cid, run_ids=needed, output=item["output"])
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


# ---------------------------------------------------------------------------
# checkpoint / resume
# ---------------------------------------------------------------------------

_DATA_URL = "data:image/png;base64,"


def _ckpt_path(traj) -> Path:
    return traj.root / "private" / "checkpoint.json"


def _blob_dir(traj) -> Path:
    return traj.root / "private" / "ckpt_blobs"


def _externalize(obj, blob_dir: Path):
    """Replace inline PNG data URLs with content-addressed blob references.
    Exact: restore returns byte-identical strings."""
    if isinstance(obj, str) and obj.startswith(_DATA_URL):
        digest = hashlib.sha256(obj.encode()).hexdigest()
        path = blob_dir / f"{digest}.txt"
        if not path.exists():
            blob_dir.mkdir(parents=True, exist_ok=True)
            path.write_text(obj)
        return f"blob:{digest}"
    if isinstance(obj, list):
        return [_externalize(v, blob_dir) for v in obj]
    if isinstance(obj, dict):
        return {k: _externalize(v, blob_dir) for k, v in obj.items()}
    return obj


def _internalize(obj, blob_dir: Path):
    if isinstance(obj, str) and obj.startswith("blob:"):
        return (blob_dir / f"{obj[5:]}.txt").read_text()
    if isinstance(obj, list):
        return [_internalize(v, blob_dir) for v in obj]
    if isinstance(obj, dict):
        return {k: _internalize(v, blob_dir) for k, v in obj.items()}
    return obj


def _transcript_path(traj) -> Path:
    return traj.root / "private" / "transcript.jsonl"


def transcript(traj, kind: str, turn: int, **fields) -> None:
    """Append-only, full-fidelity record of everything that entered the model's
    context, in order, at the moment it first entered. events.jsonl deliberately
    omits payloads; this file keeps them. Images are content-addressed blobs in
    private/ckpt_blobs, so they are stored once however often they are shown.

    kinds: prompt | response | tool_output | continuation | rehydrate
    Together with context_state events (which call_ids were stubbed or
    rehydrated before each request) this reconstructs the exact input of every
    turn.
    """
    rec = {"kind": kind, "turn": turn, "sequence": traj.seq, **fields}
    rec = _externalize(rec, _blob_dir(traj))
    with _transcript_path(traj).open("a") as f:
        f.write(json.dumps(rec, default=str) + "\n")
    traj.transcript_lines += 1


def save_checkpoint(traj, items: list, *, turn: int, phase: str, calls: list[dict],
                    next_call: int, closing: bool, shown_end: int, stopped: bool = False) -> None:
    from harness import state as proto

    ws = traj.root / "workspace"
    payload = {
        "version": 1,
        "turn": turn,
        "phase": phase,
        "calls": calls,
        "next_call": next_call,
        "closing": closing,
        "shown_end": shown_end,
        "stopped": stopped,
        "items": _externalize(items, _blob_dir(traj)),
        "state": {f: getattr(traj, f) for f in runner.STATE_FIELDS},
        "workspace_head": proto.git_short_hash(ws),
        "workspace_files": {n: (ws / n).read_text() for n in runner.EDITABLE},
        "results_tsv": proto.private_tsv_path(traj).read_text(),
    }
    path = _ckpt_path(traj)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload, default=str))
    os.replace(tmp, path)


def _move_aside(src: Path, dest_root: Path) -> None:
    dest_root.mkdir(parents=True, exist_ok=True)
    shutil.move(str(src), str(dest_root / src.name))


def resume_trajectory(cfg: dict, pair_id: str, condition: str, runs_dir: Path):
    """Rebuild a trajectory exactly as of its last checkpoint.

    Anything written after that checkpoint -- run artifacts, evidence files,
    events, ledger rows, workspace edits -- is moved to private/interrupted/
    (never deleted), so the resumed trajectory continues from a state identical
    to the one the model last saw.
    """
    from harness import state as proto

    root = runner.trajectory_root(runs_dir, pair_id, condition)
    ckpt_file = root / "private" / "checkpoint.json"
    if not ckpt_file.exists():
        raise RuntimeError(f"no checkpoint to resume from: {ckpt_file}")
    ck = json.loads(ckpt_file.read_text())
    baseline = runs_dir / f"{runner.pair_tag(pair_id)}_baseline"
    base_manifest = json.loads((baseline / "manifest.json").read_text())
    traj = runner.Trajectory(
        cfg=cfg, pair_id=pair_id, condition=condition, root=root, baseline_root=baseline,
        seed=runner.research_seed(cfg, pair_id),
        evidence_schema_version=int(base_manifest["evidence_schema_version"]),
        task_source_hash=str(base_manifest["task_source_hash"]),
        dataset_hash=base_manifest.get("dataset_hash"),
    )
    for k, v in ck["state"].items():
        setattr(traj, k, v)

    stamp = time.strftime("%Y%m%dT%H%M%S")
    aside = root / "private" / "interrupted" / stamp

    # run artifacts beyond the checkpoint
    for sub in ("private/telemetry", "private/stdout", "snapshots"):
        d = root / sub
        if not d.is_dir():
            continue
        for p in list(d.iterdir()):
            idx = p.name[4:7] if p.name.startswith("run_") else ""
            if idx.isdigit() and int(idx) >= traj.next_index:
                _move_aside(p, aside / sub)
    # evidence beyond the checkpoint
    ev_dir = root / "evidence"
    if ev_dir.is_dir():
        for p in list(ev_dir.iterdir()):
            if p.name.startswith("q") and p.name[1:5].isdigit() and int(p.name[1:5]) > traj.evidence_seq:
                _move_aside(p, aside / "evidence")
    # events beyond the checkpoint
    events = root / "events.jsonl"
    if events.exists():
        keep, extra = [], []
        for line in events.read_text().splitlines():
            try:
                (keep if json.loads(line).get("sequence", 0) <= traj.seq else extra).append(line)
            except json.JSONDecodeError:
                extra.append(line)
        events.write_text("".join(l + "\n" for l in keep))
        if extra:
            aside.mkdir(parents=True, exist_ok=True)
            (aside / "events.jsonl").write_text("".join(l + "\n" for l in extra))

    # ledger, workspace, best/
    proto.private_tsv_path(traj).write_text(ck["results_tsv"])
    proto.sync_tsv_mirror(traj)
    ws = root / "workspace"
    proto.reset_to_commit(ws, ck["workspace_head"])
    for name, text in ck["workspace_files"].items():
        (ws / name).write_text(text)
    if traj.incumbent_run_id:
        proto.copy_sources(proto.snapshot_dir(traj, traj.incumbent_run_id), root / "best")
    if (root / "final").exists():
        _move_aside(root / "final", aside)

    tpath = root / "private" / "transcript.jsonl"
    if tpath.exists():
        lines = tpath.read_text().splitlines()
        keep, extra = lines[: traj.transcript_lines], lines[traj.transcript_lines:]
        tpath.write_text("".join(l + "\n" for l in keep))
        if extra:
            aside.mkdir(parents=True, exist_ok=True)
            (aside / "transcript.jsonl").write_text("".join(l + "\n" for l in extra))

    runner.load_store(traj)
    with (root / "private" / "resumes.jsonl").open("a") as f:
        f.write(json.dumps({"resumed_at": stamp, "turn": ck["turn"], "phase": ck["phase"],
                            "next_call": ck["next_call"], "seq": traj.seq}) + "\n")
    loop_state = {
        "items": _internalize(ck["items"], _blob_dir(traj)),
        "turn": ck["turn"],
        "phase": ck["phase"],
        "calls": ck["calls"],
        "next_call": ck["next_call"],
        "closing": ck["closing"],
        "shown_end": ck["shown_end"],
        "stopped": ck["stopped"],
    }
    return traj, loop_state


# ---------------------------------------------------------------------------
# loop
# ---------------------------------------------------------------------------

def _call_record(call) -> dict:
    get = (lambda k: call.get(k)) if isinstance(call, dict) else (lambda k: getattr(call, k, None))
    return {
        "name": get("name"),
        "arguments": get("arguments") or "{}",
        "call_id": get("call_id") or get("id"),
    }


def _run_tool(traj, items: list, call: dict, turn: int) -> None:
    name, raw_args, call_id = call["name"], call["arguments"], call["call_id"]
    try:
        arguments = json.loads(raw_args) if isinstance(raw_args, str) else dict(raw_args)
    except json.JSONDecodeError:
        arguments, result = {}, {"error": "invalid JSON arguments"}
    else:
        result = dispatch(traj, name, arguments)
    traj.event("tool_call", turn=turn, name=name,
               arguments={k: v for k, v in arguments.items() if k != "content"})
    image_paths = list(result.get("image_paths") or [])
    public = {k: v for k, v in result.items() if k not in ("image_path", "image_paths")}
    traj.event("tool_result", turn=turn, name=name, keys=sorted(public.keys()),
               status=public.get("status"), error=public.get("error"))
    if image_paths:
        output = vision_output_parts(image_paths)
    elif name == "inspect_run" and "content" in public and "error" not in public:
        output = text_output_parts(public["content"])
    else:
        # Non-evidence tool results (shell, patch, run status, errors) are the
        # same JSON in both conditions.
        output = json.dumps(public)
    items.append({"type": "function_call_output", "call_id": call_id, "output": output})
    transcript(traj, "tool_output", turn, call_id=call_id, name=name, output=items[-1]["output"])


def _complete_turn(traj, items, calls, start, turn, closing, shown_end) -> tuple[bool, bool]:
    """Everything after the model responded. Returns (closing, stop)."""
    if not calls:
        if traj.remaining > 0:
            traj.event("continuation", remaining=traj.remaining)
            items.append({"role": "user", "content": (
                f"Continue autonomous research. You have {traj.remaining} "
                "scored experiment attempts remaining.")})
            transcript(traj, "continuation", turn, content=items[-1]["content"])
            return closing, False
        return closing, True
    for i in range(start, len(calls)):
        _run_tool(traj, items, calls[i], turn)
        save_checkpoint(traj, items, turn=turn, phase="tool", calls=calls, next_call=i + 1,
                        closing=closing, shown_end=shown_end)
    if traj.remaining <= 0:
        if closing:
            return closing, True
        traj.event("post_budget_turn")
        return True, False
    return closing, False


def _apply_token_cap(traj, stop: bool) -> bool:
    """Hard spend guard, fair to the arm that hits it.

    Stopping while an experiment is pending would discard it as uninspected. So: once the
    cap is reached, no new experiment may start, but a pending run gets one
    more turn to be inspected. Every cap event is recorded and the arm is
    marked truncated.
    """
    cap = traj.cfg.get("api_input_token_cap")
    if stop or not cap or traj.input_tokens_total < int(cap):
        return stop
    if traj.stopping_reason is None:
        traj.stopping_reason = f"api input token cap {int(cap)} reached"
        traj.truncated = True
        grace = traj.pending_run_id is not None
        traj.event("api_token_cap", input_tokens_total=traj.input_tokens_total, cap=int(cap),
                   inspection_grace=grace, pending_run_id=traj.pending_run_id)
        return not grace
    return True  # the grace turn has been used


def run_loop(traj: runner.Trajectory, prompt: str | None, client, resume_state: dict | None = None) -> None:
    max_turns = int(traj.cfg.get("max_agent_turns", 500))
    if resume_state is None:
        items: list = [{"role": "user", "content": prompt}]
        closing, shown_end, first_turn, stop = False, 0, 0, False
        transcript(traj, "prompt", 0, content=prompt)
    else:
        items = resume_state["items"]
        closing = resume_state["closing"]
        shown_end = resume_state["shown_end"]
        turn = resume_state["turn"]
        stop = resume_state["stopped"]
        if not stop and resume_state["phase"] in ("response", "tool"):
            closing, stop = _complete_turn(traj, items, resume_state["calls"],
                                           resume_state["next_call"], turn, closing, shown_end)
            save_checkpoint(traj, items, turn=turn, phase="turn_end", calls=[], next_call=0,
                            closing=closing, shown_end=shown_end, stopped=stop)
        first_turn = turn + 1

    turn = first_turn
    while not stop and turn < max_turns:
        stats = compact_rich_evidence(items, traj, shown_end, turn)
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
            traj.event("context_prune", inspect_kept=len(stats["rich_run_ids"]),
                       inspect_stubbed=stats["stubbed"])
        response = client.respond(items, TOOLS)
        usage = _usage(response)
        route = getattr(client, "last_route", None) or {}
        served = route.get("served_model")
        if served and served not in traj.served_models:
            traj.served_models.append(served)
        # A gateway reports the upstream provider in a header; for a direct route, use the host.
        provider = (route.get("route_headers") or {}).get("x-portkey-provider") \
            or (f"direct:{urlparse(getattr(client, 'base_url', '') or '').netloc}" if getattr(client, "base_url", None) else None)
        if provider and provider not in traj.served_routes:
            traj.served_routes.append(provider)
        traj.event("api_usage", turn=turn, model=traj.cfg["model"], usage=usage, route=route,
                   id=getattr(response, "id", None))
        tok = usage.get("input_tokens") if isinstance(usage, dict) else None
        if isinstance(tok, int):
            traj.last_input_tokens = tok
            traj.input_tokens_total += tok
        out_tok = usage.get("output_tokens") if isinstance(usage, dict) else None
        if isinstance(out_tok, int):
            traj.output_tokens_total += out_tok
        calls = [_call_record(c) for c in _calls(response)]
        start = len(items)
        for item in getattr(response, "output", None) or []:
            items.append(_dump(item))
        shown_end = len(items)
        transcript(traj, "response", turn, response_id=getattr(response, "id", None),
                   usage=usage, items=items[start:])
        traj.event("assistant", turn=turn, text=getattr(response, "output_text", None) or "",
                   n_tool_calls=len(calls))
        save_checkpoint(traj, items, turn=turn, phase="response", calls=calls, next_call=0,
                        closing=closing, shown_end=shown_end)
        closing, stop = _complete_turn(traj, items, calls, 0, turn, closing, shown_end)
        stop = _apply_token_cap(traj, stop)
        save_checkpoint(traj, items, turn=turn, phase="turn_end", calls=[], next_call=0,
                        closing=closing, shown_end=shown_end, stopped=stop)
        turn += 1
    if not stop and turn >= max_turns:
        traj.truncated = True
    runner.finish(traj)
