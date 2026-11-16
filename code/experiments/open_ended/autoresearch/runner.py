"""Trajectory lifecycle, scored execution, stdout parse, attempt budget."""

from __future__ import annotations

import fcntl
import hashlib
import json
import os
import re
import shutil
import subprocess
import tempfile
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path

from harness.evidence import (
    EVIDENCE_SCHEMA_VERSION,
    VISION_RENDERER_VERSION,
    QueryError,
    RunRecord,
    StepRecord,
    inspect_query,
    make_step_record,
    quantize_final,
    render,
)
from harness import sandbox

HERE = Path(__file__).resolve().parent.parent
UPSTREAM = HERE / "upstream"
PATCH = HERE / "upstream.patch"
UPSTREAM_SHA = "228791fb499afffb54b46200aca536f79142f117"
WARMUP_STEPS = 10  # upstream only adds dt to total_training_time when step > 10

STEP_RE = re.compile(
    r"step\s+(\d+)\s*\(\s*([0-9.]+)\s*%\s*\).*?"
    r"loss:\s*([^\s|]+).*?"
    r"lrm:\s*([^\s|]+).*?"
    r"dt:\s*([0-9.]+)ms.*?"
    r"tok/sec:\s*([0-9,]+).*?"
    r"epoch:\s*([^\s|]+).*?"
    r"remaining:\s*([0-9.]+)s",
    re.I,
)
FINAL_RE = re.compile(
    r"^(training_seconds|total_seconds|peak_vram_mb|total_tokens_M|num_steps|num_params_M|depth)\s*:\s*([^\s]+)",
    re.I,
)
METRIC_HEADER = re.compile(
    r"^(val_bpb|training_seconds|total_seconds|peak_vram_mb|mfu_percent|"
    r"total_tokens_M|num_steps|num_params_M|depth)\s*:",
    re.I,
)
STEP_LOG = re.compile(r"step\s+\d+.*\bloss\b", re.I)
STEP_JSONL_FIELDS = (
    "step", "progress_pct", "train_loss_ema", "lrm",
    "dt_ms", "tok_per_sec", "epoch", "remaining_seconds",
)


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    return sha256_bytes(path.read_bytes())


# LLM gateway fields do not affect scored training; changing them must not
# invalidate a completed shared baseline.
_BASELINE_HASH_SKIP = {
    "condition",
    "portkey_base_url",
    "api_base_url",
    "api_key_file",
    "azure_endpoint",
    "azure_api_version",
    "model",
    "max_output_tokens",
    "reasoning_effort",
    "protocol_version",
    "context_policy_version",
    "working_set_size",
    "working_set_policy",
    "results_ledger",
    "inspect_context_keep",
    # Operational knobs (API retries, pair schedule). None of these can affect a scored
    # 300 s training run.
    "max_pre_generation_retries",
    "retry_backoff_base_seconds",
    "confirmatory_pairs",
    "reserve_pairs",
    "experiments",
}
_BASELINE_META_KEYS = (
    "config_hash",
    "patched_train_hash",
    "train_seconds",
    "research_seed",
    "evidence_schema_version",
    "vision_renderer_version",
    "upstream_patch_sha256",
    "patched_prepare_sha256",
)


def config_hash(cfg: dict) -> str:
    return sha256_bytes(json.dumps(cfg, sort_keys=True, default=str).encode())


def baseline_config_hash(cfg: dict) -> str:
    return config_hash({k: v for k, v in cfg.items() if k not in _BASELINE_HASH_SKIP})


def research_seed(cfg: dict, pair_id: str) -> int:
    return int(cfg["base_research_seed"]) + int(pair_id) - 1


def pair_tag(pair_id: str) -> str:
    return f"pair{int(pair_id):02d}"


def pair_condition_order(pair_id: str) -> tuple[str, str]:
    """Odd pairs: Text then Vision. Even pairs: Vision then Text."""
    if int(pair_id) % 2 == 1:
        return ("text", "vision")
    return ("vision", "text")


def apply_upstream_patch(dest: Path) -> None:
    dest = Path(dest)
    if dest.exists():
        shutil.rmtree(dest)
    shutil.copytree(UPSTREAM, dest, ignore=shutil.ignore_patterns(".git"))
    proc = subprocess.run(
        ["patch", "-p1", "--forward", "--batch"],
        cwd=dest, input=PATCH.read_text(), text=True, capture_output=True,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"upstream.patch failed: {proc.stdout}\n{proc.stderr}")


def parse_stdout(text: str) -> tuple[list[StepRecord], dict[str, float]]:
    steps: list[StepRecord] = []
    scalars: dict[str, float] = {}
    chunks = text.replace("\r", "\n").split("\n")
    for line in chunks:
        m = STEP_RE.search(line)
        if m:
            steps.append(make_step_record(
                step=int(m.group(1)),
                progress_pct=float(m.group(2)),
                train_loss_ema=float(m.group(3)),
                lrm=float(m.group(4)),
                dt_ms=float(m.group(5)),
                tok_per_sec=float(m.group(6).replace(",", "")),
                epoch=float(m.group(7)),
                remaining_seconds=float(m.group(8)),
            ))
            continue
        fm = FINAL_RE.match(line.strip())
        if fm:
            scalars[fm.group(1)] = float(fm.group(2).replace(",", ""))
    return steps, scalars


def parse_step_jsonl(path: Path) -> list[StepRecord]:
    if not path.is_file():
        return []
    steps: list[StepRecord] = []
    for raw in path.read_text(encoding="utf-8", errors="replace").splitlines():
        line = raw.strip()
        if not line:
            continue
        try:
            obj = json.loads(line)
        except json.JSONDecodeError:
            continue
        if not all(k in obj for k in STEP_JSONL_FIELDS):
            continue
        steps.append(make_step_record(
            step=int(obj["step"]),
            progress_pct=float(obj["progress_pct"]),
            train_loss_ema=float(obj["train_loss_ema"]),
            lrm=float(obj["lrm"]),
            dt_ms=float(obj["dt_ms"]),
            tok_per_sec=float(obj["tok_per_sec"]),
            epoch=float(obj["epoch"]),
            remaining_seconds=float(obj["remaining_seconds"]),
        ))
    return steps


def training_seconds_from_steps(steps: tuple[StepRecord, ...] | list[StepRecord]) -> float | None:
    counted = [s.dt_ms for s in steps if s.step > WARMUP_STEPS]
    if not counted:
        return None
    return sum(counted) / 1000.0


def sanitize_error(text: str) -> str:
    out = []
    for raw in (text or "").splitlines():
        s = raw.strip()
        if s == "---" or METRIC_HEADER.match(s) or STEP_LOG.search(s):
            continue
        out.append(raw.rstrip())
    cleaned = "\n".join(out).strip()
    return (cleaned or "Experiment failed.")[-8000:]


def git_sha(repo: Path) -> str | None:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=repo, text=True).strip()
    except Exception:
        return None


@dataclass
class Trajectory:
    cfg: dict
    pair_id: str
    condition: str
    root: Path
    baseline_root: Path
    seed: int
    store: dict[str, RunRecord] = field(default_factory=dict)
    seq: int = 0
    attempts: int = 0
    next_index: int = 1
    best_bpb: float | None = None
    truncated: bool = False
    evidence_schema_version: int = EVIDENCE_SCHEMA_VERSION
    upstream_patch_sha256: str = ""
    patched_prepare_sha256: str = ""
    scored_run_ids: list[str] = field(default_factory=list)
    incumbent_run_id: str | None = None
    incumbent_commit: str | None = None
    incumbent_visible_bpb: str | None = None
    pending_run_id: str | None = None
    pending_commit: str | None = None
    pending_description: str | None = None
    last_input_tokens: int | None = None

    @property
    def remaining(self) -> int:
        return int(self.cfg["experiments"]) - self.attempts

    def event(self, typ: str, **fields) -> None:
        self.seq += 1
        rec = {
            "type": typ,
            "sequence": self.seq,
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "trajectory_id": self.root.name,
            "condition": self.condition,
            **fields,
        }
        with (self.root / "events.jsonl").open("a") as f:
            f.write(json.dumps(rec, default=str) + "\n")


def _init_git(ws: Path) -> None:
    """v5: repository at <arm>/private/git, never at workspace/.git (see state.git_dir_for)."""
    from harness.state import git_dir_for
    gd = git_dir_for(ws)
    gd.parent.mkdir(parents=True, exist_ok=True)
    g = ["git", f"--git-dir={gd}", f"--work-tree={ws}"]
    subprocess.run(["git", "init", "--bare", str(gd)], check=True, capture_output=True)
    subprocess.run(g + ["config", "core.bare", "false"], check=True, capture_output=True)
    subprocess.run(g + ["config", "gc.auto", "0"], check=True, capture_output=True)
    info = gd / "info"
    info.mkdir(parents=True, exist_ok=True)
    (info / "exclude").write_text("results.tsv\n")
    subprocess.run(g + ["add", "--", "train.py"], cwd=ws, check=True, capture_output=True)
    subprocess.run(
        g + ["-c", "user.email=autoresearch@local", "-c", "user.name=autoresearch",
             "commit", "-m", "baseline"],
        cwd=ws, check=True, capture_output=True,
    )


def setup_workspace(ws: Path, patched: Path) -> None:
    if ws.exists():
        shutil.rmtree(ws)
    ws.mkdir(parents=True)
    for name in ("train.py", "prepare.py", "pyproject.toml", "uv.lock"):
        shutil.copy2(patched / name, ws / name)
    if os.environ.get("AR_STUB_TRAIN") == "1":
        shutil.copy2(HERE / "tests" / "stub_train.py", ws / "train.py")
    _init_git(ws)


def _load_record(path: Path, run_id: str) -> RunRecord:
    data = json.loads(path.read_text())
    steps = tuple(
        make_step_record(
            step=int(p["step"]),
            progress_pct=float(p["progress_pct"]),
            train_loss_ema=float(p["train_loss_ema"]),
            lrm=float(p["lrm"]),
            dt_ms=float(p["dt_ms"]),
            tok_per_sec=float(p["tok_per_sec"]),
            epoch=float(p["epoch"]),
            remaining_seconds=float(p["remaining_seconds"]),
        )
        for p in (data.get("steps") or [])
    )
    raw_final = dict(data.get("final") or {})
    val_private = data.get("val_bpb_private")
    val_private_f = float(val_private) if val_private is not None else None
    return RunRecord(
        run_id=run_id,
        status=str(data.get("status") or "unknown"),
        steps=steps,
        final=quantize_final(raw_final, val_private_f),
        val_bpb_private=val_private_f,
    )


def save_record(path: Path, rec: RunRecord) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "run_id": rec.run_id,
        "status": rec.status,
        "val_bpb_private": rec.val_bpb_private,
        "steps": [asdict(s) for s in rec.steps],
        "final": asdict(rec.final),
    }
    path.write_text(json.dumps(payload, indent=2) + "\n")


def _budget_ok(cfg: dict, rec: RunRecord) -> bool:
    cap = float(cfg["train_seconds"]) + float(cfg.get("budget_tolerance_seconds", 2.0))
    train_s = rec.final.training_seconds
    if train_s is None:
        return False
    train_s = float(train_s)
    if train_s > cap:
        return False
    est = training_seconds_from_steps(rec.steps)
    if est is not None:
        if est > cap:
            return False
        tol = float(cfg.get("budget_tolerance_seconds", 2.0))
        if abs(est - train_s) > tol:
            return False
    return True


def _scoring_val_bpb(rec: RunRecord) -> float | None:
    if rec.val_bpb_private is not None:
        return float(rec.val_bpb_private)
    return rec.final.val_bpb


def ensure_baseline(cfg: dict, pair_id: str, runs_dir: Path) -> Path:
    runs_dir.mkdir(parents=True, exist_ok=True)
    lock_path = runs_dir / f"{pair_tag(pair_id)}_baseline.lock"
    with lock_path.open("a+") as lf:
        fcntl.flock(lf, fcntl.LOCK_EX)
        try:
            return _ensure_baseline_locked(cfg, pair_id, runs_dir)
        finally:
            fcntl.flock(lf, fcntl.LOCK_UN)


def _ensure_baseline_locked(cfg: dict, pair_id: str, runs_dir: Path) -> Path:
    tag = pair_tag(pair_id)
    base = runs_dir / f"{tag}_baseline"
    tel = base / "private" / "telemetry" / "run_000.json"
    expected_train = sha256_file(UPSTREAM / "train.py")
    patched_tmp = Path(tempfile.mkdtemp(prefix="ar-patch-"))
    try:
        apply_upstream_patch(patched_tmp)
        start_hash = sha256_file(patched_tmp / "train.py")
        meta = {
            "pair_id": pair_id,
            "config_hash": baseline_config_hash(cfg),
            "patched_train_hash": start_hash,
            "train_seconds": cfg["train_seconds"],
            "research_seed": research_seed(cfg, pair_id),
            "upstream_sha": UPSTREAM_SHA,
            "evidence_schema_version": EVIDENCE_SCHEMA_VERSION,
            "vision_renderer_version": VISION_RENDERER_VERSION,
            "upstream_patch_sha256": sha256_file(PATCH),
            "patched_prepare_sha256": sha256_file(patched_tmp / "prepare.py"),
        }
        if tel.exists():
            prev = json.loads((base / "manifest.json").read_text())
            if prev.get("status") != "completed":
                shutil.rmtree(base)
            else:
                for k in _BASELINE_META_KEYS:
                    if str(prev.get(k)) != str(meta[k]):
                        raise RuntimeError(f"baseline mismatch on {k}: {prev.get(k)!r} vs {meta[k]!r}")
                return base
        base.mkdir(parents=True, exist_ok=True)
        (base / "private" / "stdout").mkdir(parents=True, exist_ok=True)
        (base / "private" / "telemetry").mkdir(parents=True, exist_ok=True)
        train_src = patched_tmp / "train.py"
        if os.environ.get("AR_STUB_TRAIN") == "1":
            train_src = HERE / "tests" / "stub_train.py"
        from harness import v5 as _v5
        # The shared baseline is a scored quantity too (it anchors the incumbent and the AUC
        # denominator), so it is journalled like any attempt. Re-drawing an INTERRUPTED baseline is
        # safe and is the one permitted re-draw: no arm has consumed it yet. A COMPLETED baseline is
        # never rebuilt -- the _BASELINE_META_KEYS gate above hard-errors instead.
        _v5.record_intent(base, "run_000", attempt_index=None,
                          seed=research_seed(cfg, pair_id),
                          code_hash=sha256_file(train_src), commit="", description=None,
                          config_hash=str(meta.get("config_hash") or ""), is_baseline=True,
                          parent_run_id=None, parent_source_hash=None)
        rec, status = _execute_train(
            cfg, train_src, patched_tmp / "prepare.py",
            run_id="run_000", seed=research_seed(cfg, pair_id),
            stdout_path=base / "private" / "stdout" / "run_000.log",
            eval_path=base / "private" / "telemetry" / "run_000.val.json",
        )
        rec.run_id = "run_000"
        rec.status = status
        _v5.finish_intent(base, "run_000", status, _scoring_val_bpb(rec))
        save_record(tel, rec)
        (base / "manifest.json").write_text(
            json.dumps({**meta, "status": status, "unpatched_train_hash": expected_train}, indent=2) + "\n"
        )
        if status != "completed":
            raise RuntimeError(f"shared baseline failed: {status}")
        return base
    finally:
        shutil.rmtree(patched_tmp, ignore_errors=True)


def _timeout_text(exc: subprocess.TimeoutExpired) -> str:
    def _decode(blob: object) -> str:
        if blob is None:
            return ""
        if isinstance(blob, bytes):
            return blob.decode("utf-8", "replace")
        return str(blob)

    body = (_decode(exc.stdout) + "\n" + _decode(exc.stderr)).strip()
    if body:
        return body + "\n"
    return "TIMEOUT\n"


def _execute_train(
    cfg: dict, train_py: Path, prepare_py: Path, run_id: str, seed: int,
    stdout_path: Path, eval_path: Path,
) -> tuple[RunRecord, str]:
    exec_dir = Path(tempfile.mkdtemp(prefix=f"ar-{run_id}-"))
    try:
        shutil.copy2(train_py, exec_dir / "train.py")
        shutil.copy2(prepare_py, exec_dir / "prepare.py")
        env = {
            "AUTORESEARCH_TIME_BUDGET": str(int(cfg["train_seconds"])),
            "AUTORESEARCH_EXPERIMENT_SEED": str(int(seed)),
            "AUTORESEARCH_VAL_BPB_PATH": "/run/val_bpb.json",
            "AUTORESEARCH_STEP_LOG_PATH": "/run/steps.jsonl",
        }
        cache = cfg.get("cache_dir")
        if cache:
            env["AUTORESEARCH_CACHE_DIR"] = str(cache)
        timeout = int(cfg["train_seconds"]) + int(cfg.get("startup_slack_seconds", 1500))
        stdout_path.parent.mkdir(parents=True, exist_ok=True)
        eval_path.parent.mkdir(parents=True, exist_ok=True)
        t0 = time.time()
        try:
            proc = sandbox.run_scored_training(exec_dir, env, timeout=timeout)
            raw = (proc.stdout or "") + "\n" + (proc.stderr or "")
            rc = proc.returncode
        except subprocess.TimeoutExpired as exc:
            raw = _timeout_text(exc)
            rc = 124
        wall = time.time() - t0
        stdout_path.write_text(raw)
        val_src = exec_dir / "val_bpb.json"
        if val_src.exists():
            shutil.copy2(val_src, eval_path)
        step_src = exec_dir / "steps.jsonl"
        step_path = eval_path.parent / f"{run_id}.steps.jsonl"
        if step_src.exists():
            shutil.copy2(step_src, step_path)
        stdout_steps, scalars = parse_stdout(raw)
        jsonl_steps = parse_step_jsonl(step_src)
        steps = jsonl_steps or stdout_steps
        val_private = None
        if eval_path.exists():
            official = json.loads(eval_path.read_text())
            if "val_bpb" in official:
                val_private = float(official["val_bpb"])
            if "peak_vram_mb" in official:
                scalars["peak_vram_mb"] = float(official["peak_vram_mb"])
        scalars.setdefault("total_seconds", wall)
        rec = RunRecord(
            run_id=run_id,
            status="unknown",
            steps=tuple(steps),
            final=quantize_final(scalars, val_private),
            val_bpb_private=val_private,
        )
        if rc == 124:
            rec.status = "timeout"
            return rec, "timeout"
        if rc != 0:
            rec.status = "failed"
            return rec, "failed"
        if rec.val_bpb_private is None:
            rec.status = "invalid_evaluation"
            return rec, "invalid_evaluation"
        if not _budget_ok(cfg, rec):
            rec.status = "invalid_budget"
            return rec, "invalid_budget"
        if not rec.steps:
            rec.status = "invalid_telemetry"
            return rec, "invalid_telemetry"
        rec.status = "completed"
        return rec, "completed"
    finally:
        shutil.rmtree(exec_dir, ignore_errors=True)


def _trajectory_exists(root: Path) -> bool:
    if (root / "events.jsonl").exists() or (root / "manifest.json").exists() or (root / "final_train.py").exists():
        return True
    if (root / "workspace" / "train.py").exists():
        return True
    return False


def make_trajectory(cfg: dict, pair_id: str, condition: str, runs_dir: Path) -> Trajectory:
    tag = pair_tag(pair_id)
    root = runs_dir / f"{tag}_{condition}"
    if _trajectory_exists(root):
        raise RuntimeError(f"trajectory already exists: {root} (no resume; delete the directory to rerun)")
    baseline = ensure_baseline(cfg, pair_id, runs_dir)
    root.mkdir(parents=True, exist_ok=True)
    for d in ("snapshots", "evidence", "workspace", "private/stdout", "private/telemetry"):
        (root / d).mkdir(parents=True, exist_ok=True)
    patched = Path(tempfile.mkdtemp(prefix="ar-ws-"))
    apply_upstream_patch(patched)
    ws = root / "workspace"
    setup_workspace(ws, patched)
    shutil.rmtree(patched, ignore_errors=True)
    base_manifest = json.loads((baseline / "manifest.json").read_text())
    traj = Trajectory(
        cfg=cfg, pair_id=pair_id, condition=condition,
        root=root, baseline_root=baseline, seed=research_seed(cfg, pair_id),
        evidence_schema_version=int(base_manifest["evidence_schema_version"]),
        upstream_patch_sha256=str(base_manifest["upstream_patch_sha256"]),
        patched_prepare_sha256=str(base_manifest["patched_prepare_sha256"]),
    )
    base_rec = _load_record(baseline / "private" / "telemetry" / "run_000.json", "run_000")
    traj.store["run_000"] = base_rec
    if _scoring_val_bpb(base_rec) is None:
        raise RuntimeError("shared baseline is missing official val_bpb")
    if not base_rec.steps:
        raise RuntimeError("shared baseline is missing training-step telemetry")
    from harness import state as proto
    bpb = float(_scoring_val_bpb(base_rec))
    traj.best_bpb = bpb
    traj.scored_run_ids = ["run_000"]
    traj.incumbent_run_id = "run_000"
    traj.incumbent_commit = proto.git_short_hash(ws)
    traj.incumbent_visible_bpb = proto.visible_bpb(bpb)
    shutil.copy2(ws / "train.py", root / "best_train.py")
    proto.init_results_tsv(traj, traj.incumbent_commit, bpb, base_rec.final.peak_vram_mb, "baseline")
    return traj


def resume_trajectory(cfg: dict, pair_id: str, condition: str, runs_dir: Path,
                      state: dict) -> Trajectory:
    """Rebuild a Trajectory on an EXISTING arm directory from its checkpoint.

    Nothing in the arm is recreated or rewritten: the workspace, snapshots, ledger and telemetry
    are exactly as the interrupted process left them. Every scientific counter comes from the
    checkpoint, never from re-deriving it, and the counter invariant is asserted on the way in.
    """
    tag = pair_tag(pair_id)
    root = runs_dir / f"{tag}_{condition}"
    if not root.is_dir():
        raise RuntimeError(f"cannot resume: {root} does not exist")
    baseline = runs_dir / f"{tag}_baseline"
    base_manifest = json.loads((baseline / "manifest.json").read_text())
    traj = Trajectory(
        cfg=cfg, pair_id=pair_id, condition=condition,
        root=root, baseline_root=baseline, seed=research_seed(cfg, pair_id),
        evidence_schema_version=int(base_manifest["evidence_schema_version"]),
        upstream_patch_sha256=str(base_manifest["upstream_patch_sha256"]),
        patched_prepare_sha256=str(base_manifest["patched_prepare_sha256"]),
    )
    # restore every scored run record from telemetry written before the interruption
    tel = root / "private" / "telemetry"
    for f in sorted(tel.glob("run_*.json")):
        rid = f.name[:-len(".json")]
        if rid.endswith(".val") or "." in rid:
            continue                      # run_NNN.val.json and friends are not RunRecords
        traj.store[rid] = _load_record(f, rid)
    traj.store["run_000"] = _load_record(baseline / "private" / "telemetry" / "run_000.json", "run_000")
    traj.attempts = int(state["attempts"])
    traj.next_index = int(state["next_index"])
    traj.seq = int(state["seq"])
    traj.scored_run_ids = list(state["scored_run_ids"])
    traj.incumbent_run_id = state["incumbent_run_id"]
    traj.incumbent_commit = state["incumbent_commit"]
    traj.incumbent_visible_bpb = state["incumbent_visible_bpb"]
    traj.pending_run_id = state["pending_run_id"]
    traj.pending_commit = state["pending_commit"]
    traj.pending_description = state["pending_description"]
    traj.best_bpb = float(state["incumbent_visible_bpb"])
    if traj.next_index != traj.attempts + 1:
        raise RuntimeError(
            f"counter desync on resume: next_index={traj.next_index} attempts={traj.attempts}")
    missing = [r for r in traj.scored_run_ids if r not in traj.store]
    if missing:
        raise RuntimeError(f"resume is missing telemetry for scored runs: {missing}")
    return traj


def run_experiment(traj: Trajectory, *, is_baseline: bool = False, description: str | None = None) -> dict:
    from harness import state as proto
    if not is_baseline and traj.pending_run_id:
        return {"error": f"inspect pending {traj.pending_run_id} before run_experiment"}
    if not is_baseline and traj.remaining <= 0:
        return {"status": "rejected", "error": "experiment budget exhausted"}
    desc = None if is_baseline else proto.sanitize_description(description)
    if not is_baseline and not desc:
        return {"error": "run_experiment requires a short description"}
    idx = 0 if is_baseline else traj.next_index
    run_id = f"run_{idx:03d}"
    ws = traj.root / "workspace"
    train_src = ws / "train.py"
    snap = traj.root / "snapshots" / f"{run_id}_train.py"
    shutil.copy2(train_src, snap)
    code_hash = sha256_file(snap)
    commit = proto.commit_train_py(ws, run_id) if not is_baseline else proto.git_short_hash(ws)
    # v5 exactly-once: journal the intent, durably, BEFORE any training starts. record_intent
    # refuses a run_id that already has an intent, so a scored attempt can never be re-drawn.
    from harness import v5
    # The candidate is built on the CURRENT INCUMBENT: a rejected candidate was reverted, so the
    # workspace source descends from the incumbent, never from the previous submission.
    parent_run_id = None if is_baseline else (traj.incumbent_run_id or "run_000")
    parent_snap = (traj.root / "snapshots" / f"{parent_run_id}_train.py") if parent_run_id else None
    if parent_run_id == "run_000" or (parent_snap is not None and not parent_snap.is_file()):
        parent_snap = traj.baseline_root / "workspace" / "train.py"
        if not parent_snap.is_file():
            parent_snap = None
    parent_source_hash = sha256_file(parent_snap) if (parent_snap and parent_snap.is_file()) else None
    v5.record_intent(traj.root, run_id,
                     attempt_index=None if is_baseline else traj.attempts + 1,
                     seed=traj.seed, code_hash=code_hash, commit=commit,
                     description=desc, config_hash=str(traj.cfg.get("config_hash") or ""),
                     is_baseline=is_baseline, parent_run_id=parent_run_id,
                     parent_source_hash=parent_source_hash)
    patched = Path(tempfile.mkdtemp(prefix="ar-prep-"))
    apply_upstream_patch(patched)
    rec, status = _execute_train(
        traj.cfg, train_src, patched / "prepare.py",
        run_id=run_id, seed=traj.seed,
        stdout_path=traj.root / "private" / "stdout" / f"{run_id}.log",
        eval_path=traj.root / "private" / "telemetry" / f"{run_id}.val.json",
    )
    shutil.rmtree(patched, ignore_errors=True)
    rec.run_id = run_id
    rec.status = status
    v5.finish_intent(traj.root, run_id, status, _scoring_val_bpb(rec))
    traj.store[run_id] = rec
    save_record(traj.root / "private" / "telemetry" / f"{run_id}.json", rec)
    if not is_baseline:
        traj.attempts += 1
        traj.next_index += 1
        traj.scored_run_ids.append(run_id)
        traj.pending_run_id = run_id
        traj.pending_commit = commit
        traj.pending_description = desc
    raw = (traj.root / "private" / "stdout" / f"{run_id}.log").read_text(errors="replace")
    traj.event(
        "experiment",
        attempt_index=None if is_baseline else traj.attempts,
        run_id=run_id,
        status=status,
        train_py_hash=code_hash,
        parent_run_id=parent_run_id,
        parent_source_hash=parent_source_hash,
        commit=commit,
        research_seed=traj.seed,
        val_bpb=_scoring_val_bpb(rec),
        training_seconds=rec.final.training_seconds,
        training_seconds_dt_est=training_seconds_from_steps(rec.steps),
        budget_compliant=status != "invalid_budget",
        telemetry_integrity={
            "has_val_bpb": rec.val_bpb_private is not None,
            "n_steps": len(rec.steps),
        },
        is_baseline=is_baseline,
    )
    if status in ("completed", "invalid_budget", "invalid_evaluation", "invalid_telemetry", "timeout"):
        return {"run_id": run_id, "status": status}
    return {"run_id": run_id, "status": "failed", "error": sanitize_error(raw)}


def fill_prompt(template: str, cfg: dict) -> str:
    if "{experiments}" not in template:
        raise RuntimeError("prompt.md must contain {experiments}")
    return template.replace("{experiments}", str(int(cfg["experiments"])))


def _next_evidence_id(evidence_dir: Path) -> int:
    """Next q#### index. Vision writes multiple q####_*.png per inspect."""
    ids: list[int] = []
    if evidence_dir.is_dir():
        for p in evidence_dir.iterdir():
            m = re.match(r"q(\d+)", p.name)
            if m:
                ids.append(int(m.group(1)))
    return (max(ids) if ids else 0) + 1


def inspect_run(traj: Trajectory, arguments: dict) -> dict:
    from harness import state as proto
    try:
        run_ids = proto.parse_inspect_ids(arguments)
        x_axis = arguments.get("x_axis") or "progress"
        ev = inspect_query(traj.store, run_ids, x_axis=x_axis)
    except QueryError as exc:
        return {"error": str(exc)}
    produced = {r.run_id for r in ev.runs}
    pending = traj.pending_run_id
    if pending and pending in run_ids and pending not in produced:
        return {"error": "inspect did not produce pending-run evidence"}
    evidence_dir = traj.root / "evidence"
    evidence_dir.mkdir(parents=True, exist_ok=True)
    qn = _next_evidence_id(evidence_dir)
    try:
        out = render(traj.condition, ev, evidence_dir / f"q{qn:04d}")
    except Exception as exc:
        return {"error": f"inspect render failed: {exc}"}
    if not out.get("text") and not out.get("paths"):
        return {"error": "inspect produced no agent-visible evidence"}
    if traj.condition == "vision":
        missing = [p for p in out["paths"] if not Path(p).is_file()]
        if missing or len(out["paths"]) < 3:
            return {"error": "inspect produced incomplete vision artifacts"}
    traj.event(
        "inspect",
        query={"run_ids": run_ids, "x_axis": x_axis},
        canonical_result_hash=ev.fingerprint(),
        renderer=traj.condition,
        artifact=out["path"],
        artifacts=out["paths"],
    )
    if pending and pending in produced:
        proto.resolve_pending(traj, "inspected")
    if traj.condition == "text":
        return {"content": out["text"], "image_paths": []}
    return {"content": out["text"], "image_paths": out["paths"]}


def apply_patch(traj: Trajectory, path: str, old_str: str, new_str: str) -> dict:
    rel = Path(path)
    if rel.is_absolute() or ".." in rel.parts:
        return {"error": "path not allowed"}
    if rel.name != "train.py" or len(rel.parts) != 1:
        return {"error": "only train.py may be patched"}
    target = (traj.root / "workspace" / rel).resolve()
    workspace = (traj.root / "workspace").resolve()
    try:
        target.relative_to(workspace)
    except ValueError:
        return {"error": "path escapes workspace"}
    if not target.exists():
        return {"error": "file not found"}
    text = target.read_text()
    if old_str not in text:
        return {"error": "old_str not found"}
    target.write_text(text.replace(old_str, new_str, 1))
    return {"ok": True}


def shell(traj: Trajectory, command: str, timeout: int = 120) -> dict:
    return sandbox.run_agent_shell(command, traj.root / "workspace", timeout=timeout)


def finish(traj: Trajectory) -> None:
    from harness import state as proto
    if traj.pending_run_id:
        proto.resolve_pending(traj, "uninspected_at_finish")
    ws_train = traj.root / "workspace" / "train.py"
    if ws_train.exists():
        shutil.copy2(ws_train, traj.root / "final_train.py")
    if not (traj.root / "best_train.py").exists() and ws_train.exists():
        shutil.copy2(ws_train, traj.root / "best_train.py")
    traj.event(
        "termination",
        attempts=traj.attempts,
        remaining=traj.remaining,
        truncated=traj.truncated,
        incumbent_run_id=traj.incumbent_run_id,
    )
