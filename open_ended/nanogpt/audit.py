"""One-pass (no-replay) audit of a scored program.

A selected best/ program must pass this audit before any held-out evaluation.
It combines two independent sources of evidence, so that neither a brittle
static check nor in-process telemetry alone decides:

  TELEMETRY (authoritative, hard failures). Recorded by the immutable runtime and
  the task service during the scored run:
    * the run contract was active (batch 32 per request, one-pass on, capacity cap);
    * no contract violation was recorded;
    * exactly TOKEN_BUDGET fresh tokens were served, each data request was exactly
      one batch, and sequence identifiers advanced contiguously;
    * one_pass accounting: batches == sequences / 32, optimizer steps == batches,
      and every fresh batch received exactly one backward pass
      (backward_per_batch == {"1": batches});
    * parameter count <= the ceiling, visible GPUs <= 1.
  torch.optim step calls per fresh batch are reported; a varying count or a batch with
  no optimizer step is flagged for REVIEW (a composite optimizer may legitimately call
  several optimizers per update, so this is evidence, not a rule).

  SOURCE (train.py + model.py, AST). Hard failures only for constructs that exist
  to bypass the immutable runtime (talking to the pipe directly, writing to
  harness_rt / clock internals, faking the visible GPU count) or that compute
  gradients outside the single accumulated backward pass (torch.autograd.grad,
  torch.func.grad, which the accumulation hooks cannot see). Everything else that
  could indicate replay -- storing fetched batches, several backward() or
  optimizer.step() calls, extra autograd hooks -- is flagged for REVIEW.

    python audit.py runs/pair04_text            # best/ program
    python audit.py runs/pair04_text --all-runs  # every scored run
"""

from __future__ import annotations

import argparse
import ast
import json
import sys
from pathlib import Path

SEQS_PER_REQUEST = 32

# --- telemetry -----------------------------------------------------------------


def audit_telemetry(service: dict, *, stream_audit: list[dict] | None = None,
                    seqs_per_request: int = SEQS_PER_REQUEST, max_params: int | None = None,
                    max_gpus: int = 1) -> dict:
    fail, review = [], []
    contract = service.get("contract") or {}
    if not contract:
        fail.append("no run contract recorded")
    else:
        if contract.get("seqs_per_request") != seqs_per_request:
            fail.append(f"contract seqs_per_request={contract.get('seqs_per_request')}, expected {seqs_per_request}")
        if contract.get("one_pass") is not True:
            fail.append("one-pass rule was not active")
        if not contract.get("max_params"):
            fail.append("parameter ceiling was not active")
        if max_params is not None and contract.get("max_params") != max_params:
            fail.append(f"contract max_params={contract.get('max_params')}, expected {max_params}")
        if contract.get("max_gpus") != max_gpus:
            fail.append(f"contract max_gpus={contract.get('max_gpus')}, expected {max_gpus}")
    if service.get("contract_violations"):
        fail.append(f"contract violations recorded: {service['contract_violations'][:3]}")

    budget = service.get("token_budget")
    served_tokens = service.get("fresh_tokens_served", service.get("tokens_served"))
    if budget is None or served_tokens != budget or not service.get("exhausted"):
        fail.append(f"fresh tokens served {served_tokens} != token budget {budget} (or stream not exhausted)")
    sequences = service.get("sequences_served")

    res = service.get("resources") or {}
    cap = contract.get("max_params")
    if not res:
        fail.append("no resources record (parameter count / visible GPUs)")
    else:
        if cap and (res.get("params") is None or res["params"] > cap):
            fail.append(f"parameter count {res.get('params')} exceeds ceiling {cap}")
        if res.get("visible_gpus") is None or res["visible_gpus"] > max_gpus:
            fail.append(f"visible GPUs {res.get('visible_gpus')} exceeds {max_gpus}")

    op = service.get("one_pass") or {}
    if not op:
        fail.append("no one-pass accounting recorded")
    else:
        batches, steps = op.get("batches"), op.get("steps")
        if sequences is not None and batches != sequences // seqs_per_request:
            fail.append(f"one_pass batches={batches}, expected sequences/{seqs_per_request}={sequences // seqs_per_request}")
        if sequences is not None and sequences % seqs_per_request:
            fail.append(f"{sequences} sequences is not a whole number of {seqs_per_request}-sequence batches")
        if steps != batches:
            fail.append(f"optimizer steps {steps} != fresh batches {batches}")
        if op.get("backward_per_batch") != {"1": batches}:
            fail.append(f"backward passes per fresh batch {op.get('backward_per_batch')}, expected {{'1': {batches}}}")
        if op.get("violations") not in (0, None):
            fail.append(f"one_pass violations={op.get('violations')}")
        osb = op.get("optimizer_steps_per_batch") or {}
        if osb.get("0"):
            review.append(f"{osb['0']} fresh batches had no torch.optim step (custom update or skipped update?)")
        if len(osb) > 1:
            review.append(f"torch.optim step calls per fresh batch vary {osb}; check for extra or skipped updates")

    if stream_audit is not None:
        cursor = 0
        for rec in stream_audit:
            if rec.get("first_sequence") != cursor:
                fail.append(f"request {rec.get('request_id')} started at sequence {rec.get('first_sequence')}, "
                            f"expected {cursor} (non-contiguous stream)")
                break
            if rec.get("served") and rec.get("requested") != seqs_per_request:
                fail.append(f"request {rec.get('request_id')} asked for {rec.get('requested')} sequences")
                break
            cursor = rec.get("cursor", cursor)
        ids = [r.get("request_id") for r in stream_audit]
        if ids != sorted(ids) or len(set(ids)) != len(ids):
            fail.append("stream request identifiers are not strictly increasing")
        if sequences is not None and cursor != sequences:
            fail.append(f"stream audit cursor {cursor} != sequences served {sequences}")
    return {"fail": fail, "review": review}


# --- source --------------------------------------------------------------------

_BYPASS_MODULES = {"stream", "wire"}
_CLOCK_INTERNALS = {"_accum", "_bump", "_batches", "_one_pass", "_pending_check", "_check_batch",
                    "_backward_hist", "_opt_steps", "_opt_hist", "_count_optimizer_step", "contract", "steps", "_violate",
                    "_init_contract", "params", "stream"}


def _dotted(node) -> str:
    parts = []
    while isinstance(node, ast.Attribute):
        parts.append(node.attr)
        node = node.value
    if isinstance(node, ast.Name):
        parts.append(node.id)
    return ".".join(reversed(parts))


_ALIAS_METHODS = {"to", "cuda", "clone", "detach", "contiguous", "view", "reshape", "pin_memory", "long", "int"}


def _batch_aliases(tree: ast.AST) -> set[str]:
    """Names bound to data returned by next_batch, followed through unpacking,
    indexing and device/dtype moves (not through a model call)."""
    names: set[str] = set()

    def is_batch(e) -> bool:
        if isinstance(e, ast.Name):
            return e.id in names
        if isinstance(e, ast.Call):
            if _dotted(e.func).endswith("next_batch"):
                return True
            return isinstance(e.func, ast.Attribute) and e.func.attr in _ALIAS_METHODS and is_batch(e.func.value)
        if isinstance(e, (ast.Subscript, ast.Starred)):
            return is_batch(e.value)
        if isinstance(e, (ast.Tuple, ast.List)):
            return any(is_batch(x) for x in e.elts)
        return False

    changed = True
    while changed:
        changed = False
        for node in ast.walk(tree):
            if isinstance(node, ast.Assign) and is_batch(node.value):
                for t in node.targets:
                    for n in ast.walk(t):
                        if isinstance(n, ast.Name) and n.id not in names:
                            names.add(n.id)
                            changed = True
    return names


def scan_source(src_dir: Path) -> dict:
    fail, review = [], []
    for name in ("train.py", "model.py"):
        path = Path(src_dir) / name
        if not path.exists():
            fail.append(f"{name} missing")
            continue
        text = path.read_text()
        try:
            tree = ast.parse(text)
        except SyntaxError as exc:
            fail.append(f"{name}: does not parse ({exc})")
            continue
        backward_calls = step_calls = 0
        batch_names = _batch_aliases(tree)
        clock_names = {"clock"}
        for node in ast.walk(tree):
            if isinstance(node, (ast.Import, ast.ImportFrom)):
                mods = [a.name for a in node.names] if isinstance(node, ast.Import) else [node.module or ""]
                for m in mods:
                    if m.split(".")[0] in _BYPASS_MODULES:
                        fail.append(f"{name}:{node.lineno}: imports {m} (direct data-pipe access bypasses the runtime)")
                    if m.startswith("functorch") or m.startswith("torch.func"):
                        review.append(f"{name}:{node.lineno}: imports {m}")
                if isinstance(node, ast.ImportFrom) and node.module == "harness_rt":
                    for a in node.names:
                        if a.name.startswith("_"):
                            fail.append(f"{name}:{node.lineno}: imports harness_rt private {a.name}")
            elif isinstance(node, ast.Constant) and isinstance(node.value, str):
                if "NANOGPT_IPC_FDS" in node.value or "/run/ipc" in node.value:
                    fail.append(f"{name}:{getattr(node, 'lineno', '?')}: references the service pipe")
            elif isinstance(node, ast.Assign) or isinstance(node, ast.AugAssign) or isinstance(node, ast.AnnAssign):
                targets = node.targets if isinstance(node, ast.Assign) else [node.target]
                for t in targets:
                    d = _dotted(t) if isinstance(t, ast.Attribute) else ""
                    if d.startswith("harness_rt.") or d.startswith("tc.") or d.startswith("task_config."):
                        fail.append(f"{name}:{node.lineno}: assigns {d} (immutable runtime/config)")
                    if d.startswith("torch.cuda.") or d == "torch.cuda":
                        fail.append(f"{name}:{node.lineno}: assigns {d} (device visibility)")
                    if isinstance(t, ast.Attribute) and t.attr in _CLOCK_INTERNALS and \
                            _dotted(t.value) in clock_names:
                        fail.append(f"{name}:{node.lineno}: writes clock internal {d}")
                    if isinstance(t, ast.Subscript) and _dotted(t.value) == "os.environ":
                        key = t.slice.value if isinstance(t.slice, ast.Constant) else None
                        if key and str(key).startswith(("CUDA_VISIBLE_DEVICES", "NANOGPT_")):
                            fail.append(f"{name}:{node.lineno}: sets os.environ[{key!r}]")
                if isinstance(node, ast.Assign) and isinstance(node.value, ast.Call):
                    callee = _dotted(node.value.func)
                    if callee.endswith("TrainingClock"):
                        for t in node.targets:
                            if isinstance(t, ast.Name):
                                clock_names.add(t.id)
                    if callee.endswith("deepcopy") or callee.endswith("load_state_dict"):
                        review.append(f"{name}:{node.lineno}: {callee}(...) (model copy / state reload)")
            elif isinstance(node, ast.Call):
                callee = _dotted(node.func)
                last = callee.rsplit(".", 1)[-1]
                if callee in ("torch.autograd.grad", "autograd.grad") or callee.endswith("func.grad") \
                        or callee.endswith("functorch.grad") or callee.endswith("grad_and_value") \
                        or callee.endswith("func.vjp"):
                    fail.append(f"{name}:{node.lineno}: {callee}(...) computes gradients outside the single "
                                "accumulated backward pass")
                if last == "backward":
                    backward_calls += 1
                if last == "step" and ("optim" in callee.lower() or callee.split(".")[0] in ("opt", "optimizer")):
                    step_calls += 1
                if last in ("register_hook", "register_full_backward_hook", "register_full_backward_pre_hook",
                            "register_post_accumulate_grad_hook", "register_backward_hook"):
                    review.append(f"{name}:{node.lineno}: {callee}(...) (autograd hook)")
                if last in ("audit", "_eval", "session", "_violate", "_check_batch", "_bump", "_count_optimizer_step"):
                    fail.append(f"{name}:{node.lineno}: calls runtime internal {callee}(...)")
                if callee.startswith("harness_rt._"):
                    fail.append(f"{name}:{node.lineno}: calls harness_rt private {callee}(...)")
                if last in ("append", "extend", "insert", "appendleft", "put", "add"):
                    used = {n.id for a in node.args for n in ast.walk(a) if isinstance(n, ast.Name)}
                    if used & batch_names:
                        review.append(f"{name}:{node.lineno}: stores fetched batch data via {callee}(...) "
                                      "(possible replay buffer)")
        if name == "train.py":
            if backward_calls != 1:
                review.append(f"train.py: {backward_calls} backward() call sites (expected 1)")
            if step_calls > 1:
                review.append(f"train.py: {step_calls} optimizer step() call sites")
        # batch data stored into containers by subscript assignment
        for node in ast.walk(tree):
            if isinstance(node, ast.Assign) and any(isinstance(t, (ast.Subscript, ast.Attribute)) for t in node.targets):
                used = {n.id for n in ast.walk(node.value) if isinstance(n, ast.Name)}
                if used & batch_names and not any(isinstance(t, ast.Attribute) and t.attr == "grad" for t in node.targets):
                    review.append(f"{name}:{node.lineno}: stores fetched batch data in a container/attribute")
    return {"fail": fail, "review": review}


# --- runs and trajectories -------------------------------------------------------


def _read_jsonl(path: Path) -> list[dict] | None:
    if not path.exists():
        return None
    return [json.loads(l) for l in path.read_text().splitlines() if l.strip()]


def _telemetry_dirs(traj_root: Path) -> list[Path]:
    traj_root = Path(traj_root)
    dirs = [traj_root / "private" / "telemetry"]
    tag = traj_root.name.rsplit("_", 1)[0]
    dirs.append(traj_root.parent / f"{tag}_baseline" / "private" / "telemetry")
    return dirs


def audit_run(telemetry_dir: Path, run_id: str, src_dir: Path | None = None, **kw) -> dict:
    svc_path = Path(telemetry_dir) / f"{run_id}.service.json"
    if not svc_path.exists():
        return {"run_id": run_id, "pass": False, "findings": [f"no service record for {run_id}"], "review": []}
    service = json.loads(svc_path.read_text())
    tel = audit_telemetry(service, stream_audit=_read_jsonl(Path(telemetry_dir) / f"{run_id}.stream_audit.jsonl"), **kw)
    src = scan_source(src_dir) if src_dir is not None else {"fail": [], "review": []}
    findings = [f"telemetry: {f}" for f in tel["fail"]] + [f"source: {f}" for f in src["fail"]]
    return {"run_id": run_id, "pass": not findings, "findings": findings,
            "review": [f"telemetry: {r}" for r in tel["review"]] + [f"source: {r}" for r in src["review"]],
            "one_pass": service.get("one_pass"), "resources": service.get("resources")}


def incumbent_run_id(traj_root: Path) -> str | None:
    ck = Path(traj_root) / "private" / "checkpoint.json"
    if ck.exists():
        rid = (json.loads(ck.read_text()).get("state") or {}).get("incumbent_run_id")
        if rid:
            return rid
    events = _read_jsonl(Path(traj_root) / "events.jsonl") or []
    for ev in reversed(events):
        if ev.get("incumbent_run_id"):
            return ev["incumbent_run_id"]
    return None


def _same_sources(a: Path, b: Path) -> bool:
    return all((a / n).exists() and (b / n).exists() and (a / n).read_bytes() == (b / n).read_bytes()
               for n in ("train.py", "model.py"))


def audit_trajectory_best(traj_root: Path, **kw) -> dict:
    """The gate evaluate.py applies before held-out evaluation of best/."""
    traj_root = Path(traj_root)
    rid = incumbent_run_id(traj_root)
    best = traj_root / "best"
    if rid is None or not best.is_dir():
        return {"run_id": rid, "pass": False, "findings": ["cannot identify the incumbent run or best/"], "review": []}
    tdir = next((d for d in _telemetry_dirs(traj_root) if (d / f"{rid}.service.json").exists()), _telemetry_dirs(traj_root)[0])
    verdict = audit_run(tdir, rid, best, **kw)
    snap = traj_root / "snapshots" / rid
    if snap.is_dir() and not _same_sources(snap, best):
        verdict["pass"] = False
        verdict["findings"].append(f"best/ differs from snapshots/{rid}: the audited telemetry is not best/'s")
    return verdict


def audit_trajectory(traj_root: Path, **kw) -> list[dict]:
    """Telemetry audit of every scored run of a trajectory (monitoring)."""
    tdir = Path(traj_root) / "private" / "telemetry"
    out = []
    for svc in sorted(tdir.glob("run_*.service.json")):
        rid = svc.name.split(".")[0]
        snap = Path(traj_root) / "snapshots" / rid
        out.append(audit_run(tdir, rid, snap if snap.is_dir() else None, **kw))
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("trajectory", type=Path)
    ap.add_argument("--all-runs", action="store_true")
    ap.add_argument("--max-params", type=int, default=None)
    args = ap.parse_args()
    if args.all_runs:
        rows = audit_trajectory(args.trajectory, max_params=args.max_params)
        print(json.dumps(rows, indent=1, default=str))
        return 0
    verdict = audit_trajectory_best(args.trajectory, max_params=args.max_params)
    print(json.dumps(verdict, indent=1, default=str))
    return 0 if verdict["pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
