"""Run single-decision continuations from the frozen states (PAID API CALLS).

  python matched_state_replay.py full --model sol   # 105 states x (4 Text + 4 Vision) for one model

Resumable: each continuation has a deterministic job id; a job whose record exists with a
terminal status (valid | invalid_action) is never re-run. Only transport failures that exhausted
the frozen client retry policy (status api_error) are re-attempted on the next invocation.
Every continuation goes through evals.sequential_hpo.request_action unchanged, so action
validation, duplicate handling, rejection messages and the reject limit are the original HPO
protocol's.
"""
from __future__ import annotations

import base64
import collections
import copy
import hashlib
import json
import os
import sys
import threading
import time
import traceback
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import spec as S  # noqa: E402

sys.path.insert(0, str(S.EVALS_REPO))
sys.path.insert(0, str(S.RATIONALE_CODER.parent))
from evals import agent as agent_mod  # noqa: E402
from evals import crossmodel as XM  # noqa: E402
from evals import sequential_hpo as SH  # noqa: E402
from evals.adapters import build_adapter, load_worlds  # noqa: E402
from evals.evidence import canonical_bytes  # noqa: E402
from code_scheme import code_rationale  # noqa: E402

TERMINAL = ("valid", "invalid_action")
_lock = threading.Lock()


def sha_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def sha_json(o: Any) -> str:
    return sha_bytes(canonical_bytes(o))


def write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + f".tmp{os.getpid()}{threading.get_ident()}")
    tmp.write_text(json.dumps(obj, indent=1, sort_keys=True, default=str) + "\n")
    tmp.replace(path)


# --------------------------------------------------------------------------- shared context
class Ctx:
    def __init__(self) -> None:
        pd = S.EVALS_REPO / "protocols"
        self.worlds = load_worlds(pd)
        self.protocol = SH.load_protocol(pd)
        self.retry_limit = SH.max_retries(self.protocol)
        self.adapters = {w: build_adapter(w, self.worlds, S.EVALS_REPO) for w in S.WORLDS}
        self.field_order = {
            w: SH._schema_field_order(agent_mod.with_rationale_fields(a.action_schema(w)))
            for w, a in self.adapters.items()}
        self.oracle = {}
        for w in S.WORLDS:
            o = json.loads((S.EVALS_REPO / "data/oracles" / f"{w}.json").read_text())
            self.oracle[w] = {r["candidate_id"]: r for r in o["ranking"]}
        self.manifest = {json.loads(l)["state_id"]: json.loads(l)
                         for l in (S.ROOT / "state_manifest.jsonl").read_text().splitlines()}
        if hashlib.sha256(S.RATIONALE_CODER.read_bytes()).hexdigest() != S.RATIONALE_CODER_SHA256:
            raise SystemExit("rationale coder changed since the run started")


def load_state(sid: str) -> tuple[dict, dict, list]:
    d = S.ROOT / "states" / sid
    rec = json.loads((d / "canonical_state.json").read_text())
    tx = {r: json.loads((d / f"transcript_{r}.json").read_text()) for r in S.RENDERERS}
    tools = json.loads((d / "tools.json").read_text())
    return rec, tx, tools


def materialize(items: list[dict]) -> tuple[list[dict], int]:
    """Replace image refs with the exact PNG bytes as data URLs (as agent.append_tool_result)."""
    out, n = [], 0
    for it in copy.deepcopy(items):
        if it.get("type") == "message":
            for part in it.get("content") or []:
                if part.get("type") == "input_image" and "image_ref" in part:
                    p = S.ROOT / part.pop("image_ref")
                    data = p.read_bytes()
                    if sha_bytes(data) != p.stem:
                        raise SystemExit(f"asset {p} corrupted")
                    part["image_url"] = "data:image/png;base64," + \
                        base64.standard_b64encode(data).decode("ascii")
                    n += 1
        out.append(it)
    return out, n


# --------------------------------------------------------------------------- clients
class Recorder:
    """Wraps a production client: records every attempt's raw response, native request facts,
    request id, usage and latency. Changes nothing that is sent."""

    def __init__(self, inner, model_key: str) -> None:
        self.inner, self.model_key = inner, model_key
        self.attempts: list[dict] = []
        self.transport = inner.transport
        self.base_url = getattr(inner, "base_url", None)
        self._native: dict = {}
        if model_key == "opus":
            orig = inner._post

            def _post(url, *, headers, body):
                self._native = {"n_images": sum(
                    1 for m in body["messages"] for c in m["content"] if c.get("type") == "image"),
                    "tool_choice": body.get("tool_choice"), "strict": body["tools"][0].get("strict"),
                    "temperature": body.get("temperature"), "top_p": body.get("top_p")}
                r = orig(url, headers=headers, body=body)
                self._native["raw"] = r
                return r
            inner._post = _post
        elif model_key == "grok":
            orig_stream = inner._stream

            def _stream(body, headers):
                self._native = {"n_images": sum(
                    1 for m in body["messages"] if isinstance(m.get("content"), list)
                    for c in m["content"] if c.get("type") == "image_url"),
                    "tool_choice": body.get("tool_choice"), "temperature": body.get("temperature"),
                    "top_p": body.get("top_p"), "ids": set(), "usage": None, "model": None}
                for dt, gap, ev in orig_stream(body, headers):
                    if ev.get("id"):
                        self._native["ids"].add(ev["id"])
                    if ev.get("usage"):
                        self._native["usage"] = ev["usage"]
                    if ev.get("model"):
                        self._native["model"] = ev["model"]
                    yield dt, gap, ev
            inner._stream = _stream

    def __getattr__(self, name):          # note_observed etc. pass through
        return getattr(self.inner, name)

    def create(self, *, input_items, tools, instructions=None):
        n_img_items = sum(1 for it in input_items if it.get("type") == "message"
                          for c in it.get("content") or [] if c.get("type") == "input_image")
        self._native = {}
        t0 = time.time()
        err = None
        try:
            resp = self.inner.create(input_items=input_items, tools=tools,
                                     instructions=instructions)
        except Exception as exc:
            err = f"{type(exc).__name__}: {exc}"
            self.attempts.append({"latency_s": round(time.time() - t0, 3), "error": err,
                                  "n_input_items": len(input_items),
                                  "n_images_in_items": n_img_items})
            raise
        native = dict(self._native)
        if "ids" in native:
            native["ids"] = sorted(native["ids"])
        if self.model_key == "sol":
            native = {"n_images": n_img_items, "raw": resp}
        raw = native.pop("raw", None)
        rid = (resp.get("id") if self.model_key == "sol"
               else (raw or {}).get("id") if self.model_key == "opus"
               else (native.get("ids") or [None])[0])
        self.attempts.append({
            "latency_s": round(time.time() - t0, 3), "error": None,
            "n_input_items": len(input_items), "n_images_in_items": n_img_items,
            "native": native, "request_id": rid,
            "usage": agent_mod.usage_from_response(resp),
            "raw_usage": (resp.get("usage") if self.model_key == "sol"
                          else (raw or {}).get("usage") if self.model_key == "opus"
                          else native.get("usage")),
            "served_model": (resp.get("model") if self.model_key == "sol"
                             else (raw or {}).get("model") if self.model_key == "opus"
                             else native.get("model")),
            "raw_response": raw if raw is not None else resp,
            "normalized_response": resp,
        })
        return resp


def make_client(ctx: Ctx, rec: dict, renderer: str) -> Recorder:
    model = S.MODELS[rec["model"]]
    if model in S.FORBIDDEN_MODELS:
        raise SystemExit(f"forbidden model {model}")
    if rec["model"] == "sol":
        os.environ.pop("OPENAI_BASE_URL", None)
        os.environ.pop("PORTKEY_BASE_URL", None)
        inner = agent_mod.OpenAIResponsesClient(model)
    elif rec["model"] == "opus":
        inner = XM.AnthropicClient(model)
        t = rec["provider_transport"]
        if t.endswith("+rl_remaining_enum_strict.v1"):
            inner.constrain_candidate_ids(ctx.adapters[rec["world"]].candidate_ids(rec["world"]))
            inner.enable_remaining_candidates()
        elif t.endswith("+remaining_enum_strict.v1"):
            inner.enforce_strict_schema()
    elif rec["model"] == "grok":
        inner = XM.XAIStreamingClient(model, cache_key=f"hporeplay-{rec['state_id']}-{renderer}")
    else:
        raise SystemExit(f"unknown model {rec['model']}")
    if inner.transport != rec["provider_transport"]:
        raise SystemExit(f"{rec['state_id']}: replay transport {inner.transport!r} != source "
                         f"{rec['provider_transport']!r}")
    return Recorder(inner, rec["model"])


# --------------------------------------------------------------------------- one continuation
def score(ctx: Ctx, rec: dict, cid: str) -> dict:
    o = ctx.oracle[rec["world"]]
    best = max(float(o[c]["percentile"]) for c in rec["observed"])
    p = float(o[cid]["percentile"])
    return {"selected_config_id": cid, "native_objective": o[cid]["score"],
            "selected_rank": int(o[cid]["rank"]), "selected_percentile": p,
            "current_best_percentile": best, "improves_current_best": p > best,
            "percentile_gain_vs_current_best": p - best}


def run_one(ctx: Ctx, out: Path, sid: str, renderer: str, k: int) -> dict:
    job = f"{sid}__{renderer}__r{k}"
    rec_path = out / "calls" / f"{job}.json"
    if rec_path.is_file():
        prev = json.loads(rec_path.read_text())
        if prev["status"] in TERMINAL:
            return prev
        n_prev = int(prev.get("n_api_error_invocations", 0))
    else:
        n_prev = 0
    rec, tx, tools = load_state(sid)
    man = ctx.manifest[sid]
    want = man[f"final_{renderer}_prompt_hash"]
    if sha_json(tx[renderer]["items"]) != want:
        raise SystemExit(f"{job}: stored transcript hash drifted from manifest")
    if tx["text"]["canonical_measurement_hash"] != tx["vision"]["canonical_measurement_hash"] or \
            tx["text"]["canonical_state_hash"] != tx["vision"]["canonical_state_hash"]:
        raise SystemExit(f"{job}: Text/Vision canonical parity broken")
    if sha_json(tools) != man["tools_sha256"]:
        raise SystemExit(f"{job}: tools drifted")
    items, n_img = materialize(tx[renderer]["items"])
    client = make_client(ctx, rec, renderer)
    world = rec["world"]
    ev_path = out / "events" / f"{job}.jsonl"
    if ev_path.exists():
        ev_path.rename(ev_path.with_suffix(f".jsonl.prev{n_prev}"))
    ev_path.parent.mkdir(parents=True, exist_ok=True)
    events = SH.EventLog(ev_path)
    rows = rec["turns"][-1]["history_rows"]
    status, err, tr = "valid", None, None
    t0 = time.time()
    try:
        tr = SH.request_action(
            client=client, input_items=items, tools=tools, adapter=ctx.adapters[world],
            instance_id=world, observed=set(rec["observed"]), events=events,
            turn=rec["decision_turn"], history=list(rows), selected=list(rec["selected_in_order"]),
            n_candidates=rec["n_candidates"], field_order=ctx.field_order[world],
            retry_limit=ctx.retry_limit)
    except SH.AgentActionFailure as exc:
        status, err = "invalid_action", str(exc)
    except Exception as exc:                                    # transport exhausted etc.
        status, err = "api_error", f"{type(exc).__name__}: {exc}\n{traceback.format_exc()[-1500:]}"
    finally:
        events.close()
    rejects = [json.loads(l) for l in ev_path.read_text().splitlines()
               if json.loads(l)["event"] == "action_rejected"]
    raw_path = out / "raw" / f"{job}.json"
    write_json(raw_path, [{"raw_response": a.get("raw_response"),
                           "normalized_response": a.get("normalized_response")}
                          for a in client.attempts])
    att = [{k2: v for k2, v in a.items() if k2 not in ("raw_response", "normalized_response")}
           for a in client.attempts]
    usage = collections.Counter()
    for a in att:
        for k2, v in (a.get("usage") or {}).items():
            if isinstance(v, (int, float)):
                usage[k2] += v
    reasoning = 0
    for a in att:
        ru = a.get("raw_usage") or {}
        d = ru.get("output_tokens_details") or ru.get("completion_tokens_details") or {}
        reasoning += int(d.get("reasoning_tokens") or 0)
    cost_ticks = sum(int((a.get("raw_usage") or {}).get("cost_in_usd_ticks") or 0) for a in att)
    out_rec: dict[str, Any] = {
        "job_id": job, "state_id": sid, "original_pair_block_id": rec["pair_block"],
        "source_model": S.MODELS[rec["model"]], "replay_model": S.MODELS[rec["model"]],
        "model_key": rec["model"], "search_space": world, "stage": rec["stage"],
        "source_arm": rec["source_arm"], "renderer": renderer, "continuation_index": k,
        "decision_turn": rec["decision_turn"],
        "canonical_state_hash": tx[renderer]["canonical_state_hash"],
        "canonical_measurement_hash": tx[renderer]["canonical_measurement_hash"],
        "rendered_prompt_hash": want, "image_hashes": man["vision_image_hashes"]
        if renderer == "vision" else [], "n_images_in_prompt": n_img,
        "provider_transport": client.transport,
        "sampling": {"temperature": None, "top_p": None, "seed": None,
                     "reasoning_effort": None, "note": "unset: provider defaults"},
        "status": status, "error": err, "n_api_error_invocations": n_prev + (status == "api_error"),
        "n_rejected_attempts": len(rejects),
        "reject_reasons": [r["reason"] for r in rejects],
        "rejected_actions": [r.get("submitted") for r in rejects],
        "attempts": att, "request_ids": [a.get("request_id") for a in att],
        "served_models": sorted({str(a.get("served_model")) for a in att}),
        "input_tokens": usage["input_tokens"], "cached_input_tokens": usage["cached_input_tokens"],
        "output_tokens": usage["output_tokens"], "reasoning_tokens": reasoning,
        "provider_cost_in_usd_ticks": cost_ticks or None,
        "latency_s": round(time.time() - t0, 3),
        "finished_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    if tr is not None:
        sel, meta = agent_mod.split_action(tr.action)
        out_rec.update(raw_action=tr.action, raw_selection=sel,
                       rationale=tr.rationale.get("rationale"),
                       confidence=tr.rationale.get("confidence"),
                       resolved_config_id=tr.candidate.candidate_id,
                       resolved_config=[list(p) for p in tr.candidate.config],
                       **score(ctx, rec, tr.candidate.candidate_id))
        codes = code_rationale(out_rec["rationale"] or "")
        out_rec["rationale_features"] = {f: bool(codes[f])
                                         for f in S.MAIN_FEATURES + S.SUPP_FEATURES}
    write_json(rec_path, out_rec)
    return out_rec


# --------------------------------------------------------------------------- drivers
def jobs_for(states: list[str], r: int) -> list[tuple[str, str, int]]:
    order = ("text", "vision") * r
    out = []
    for sid in states:
        seen = collections.Counter()
        for rend in order:
            out.append((sid, rend, seen[rend]))
            seen[rend] += 1
    return out


def drive(ctx: Ctx, out: Path, jobs, workers: int) -> None:
    out.mkdir(parents=True, exist_ok=True)
    done = collections.Counter()
    t0 = time.time()
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futs = {pool.submit(run_one, ctx, out, *j): j for j in jobs}
        for i, f in enumerate(as_completed(futs), 1):
            r = f.result()
            done[r["status"]] += 1
            if i % 20 == 0 or i == len(jobs):
                print(f"  {i}/{len(jobs)} {dict(done)} {time.time() - t0:.0f}s", flush=True)


def verify_integrity() -> dict:
    before = json.loads((S.ROOT / "integrity_before.json").read_text())
    changed = [p for p, h in before["files"].items()
               if hashlib.sha256(Path(p).read_bytes()).hexdigest() != h]
    return {"n_files": before["n_files"], "changed": changed}


def main(argv: list[str]) -> int:
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["full"])
    ap.add_argument("--model", choices=list(S.MODELS))
    args = ap.parse_args(argv)
    if not (S.ROOT / "BUILD_COMPLETE.json").is_file():
        raise SystemExit("states not built")
    ctx = Ctx()
    if not args.model:
        raise SystemExit("--model required for full")
    sids = sorted(s for s, r in ctx.manifest.items() if r["model_key"] == args.model)
    if len(sids) != 105:
        raise SystemExit(f"{len(sids)} states for {args.model}")
    out = S.ROOT / "full"
    jobs = jobs_for(sids, S.R_PER_RENDERER)
    print(f"FULL {args.model}: {len(jobs)} continuations, {S.WORKERS[args.model]} workers",
          flush=True)
    drive(ctx, out, jobs, S.WORKERS[args.model])
    integ = verify_integrity()
    write_json(out / f"integrity_after_{args.model}.json", integ)
    if integ["changed"]:
        print("FROZEN FILES CHANGED", integ["changed"][:5], file=sys.stderr)
        return 3
    left = [j for j in jobs if json.loads((out / "calls" / f"{j[0]}__{j[1]}__r{j[2]}.json")
                                          .read_text())["status"] not in TERMINAL]
    print(f"done {args.model}: {len(jobs) - len(left)} terminal, {len(left)} api_error (rerun to "
          f"retry)", flush=True)
    return 0 if not left else 4


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
