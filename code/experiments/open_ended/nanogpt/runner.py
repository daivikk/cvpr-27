"""Trajectory lifecycle, scored execution, result classification, attempt budget.

Ported from ../autoresearch/harness/runner.py (branch autoresearch, edcaf0d).
Kept: shared flock'd baseline with hash-checked reuse, ephemeral exec dir,
status ladder, pending-inspect gate, description-required, snapshot + commit +
execute + save + event, sanitized crash text, success payload without metrics.
Changed: two editable files; two-container scored run; every scored quantity
(loss, token count, timing, validation checkpoints) is taken from the task
service's private output, never from anything candidate code wrote.
"""

from __future__ import annotations

import fcntl
import hashlib
import json
import os
import re
import shutil
import tempfile
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path

from harness import sandbox
from harness.evidence import (
    EVIDENCE_SCHEMA_VERSION,
    N_BINS,
    VISION_RENDERER_VERSION,
    BinRecord,
    QueryError,
    RunRecord,
    inspect_query,
    make_bin_record,
    quantize_final,
    render,
)

HERE = Path(__file__).resolve().parent.parent
TASK_DIR = HERE / "task"
IMMUTABLE_DIR = TASK_DIR / "immutable"
EDITABLE = ("train.py", "model.py")
# Visible in the workspace (read-only) and copied fresh into every scored run.
HERE_ROOT = Path(__file__).resolve().parent.parent
IMMUTABLE_FILES = ("task_config.py", "stream.py", "harness_rt.py", "wire.py")
N_PROBE_POINTS = 16

_METRIC_LINE = re.compile(
    r"\b(probe_loss|research_val_loss|heldout_val_loss|val_loss|service_seconds|runtime_seconds)\b", re.I)
_BIN_JSON = re.compile(r'^\s*\{\s*"bin"\s*:')


# ---------------------------------------------------------------------------
# hashing and identity
# ---------------------------------------------------------------------------

def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    return sha256_bytes(Path(path).read_bytes())


def tree_hash(paths: list[Path], root: Path) -> str:
    h = hashlib.sha256()
    for p in sorted(paths, key=lambda q: str(q.relative_to(root))):
        h.update(str(p.relative_to(root)).encode() + b"\0" + p.read_bytes() + b"\0")
    return h.hexdigest()


def baseline_dir(cfg: dict) -> Path:
    raw = cfg.get("baseline_dir") or "task/baseline"
    p = Path(raw)
    return p if p.is_absolute() else HERE / p


def task_source_hash(cfg: dict) -> str:
    """Everything that defines the task: immutable runtime, service, baseline.

    Hashed by role label, not by filesystem path, so the identity does not
    depend on where the repo or a baseline directory happens to live.
    """
    labelled = [(f"immutable/{n}", IMMUTABLE_DIR / n) for n in IMMUTABLE_FILES]
    labelled += [("service/service.py", TASK_DIR / "service" / "service.py")]
    labelled += [(f"baseline/{n}", baseline_dir(cfg) / n) for n in EDITABLE]
    h = hashlib.sha256()
    for label, path in labelled:
        h.update(label.encode() + b"\0" + path.read_bytes() + b"\0")
    return h.hexdigest()


def dataset_hash(cfg: dict) -> str | None:
    meta = Path(cfg["data_dir"]) / "meta.json"
    return sha256_file(meta) if meta.exists() else None


class DatasetNotFrozen(RuntimeError):
    pass


def check_dataset_frozen(cfg: dict) -> dict:
    """The split is defined BEFORE calibration and never changes: the salt, the
    shard hashes and the document-assignment hash in config.yaml must all match
    the prepared dataset and its split manifest. Cheap (metadata only)."""
    data = Path(cfg["data_dir"])
    meta_path = data / "meta.json"
    if not meta_path.exists():
        raise DatasetNotFrozen(f"no dataset at {data}")
    meta = json.loads(meta_path.read_text())
    salt = cfg.get("split_salt")
    problems = []
    if not salt:
        problems.append("split_salt unset")
    elif sha256_bytes(str(salt).encode()) != meta.get("split_salt_sha256"):
        problems.append("split_salt does not match the salt the dataset was built with")
    if cfg.get("dataset_meta_sha256") != sha256_file(meta_path):
        problems.append("dataset_meta_sha256 does not match meta.json")
    if (cfg.get("dataset_sha256") or {}) != meta.get("sha256"):
        problems.append("dataset_sha256 does not match meta.json shard hashes")
    manifest_path = cfg.get("split_manifest")
    if not manifest_path:
        problems.append("split_manifest unset")
    else:
        mp = Path(manifest_path)
        if not mp.is_absolute():
            mp = HERE_ROOT / mp
        if not mp.exists():
            problems.append(f"split manifest missing: {mp}")
        else:
            man = json.loads(mp.read_text())
            if man.get("document_assignment_sha256") != cfg.get("document_assignment_sha256"):
                problems.append("document_assignment_sha256 does not match the split manifest")
            if man.get("dataset_meta_sha256") != cfg.get("dataset_meta_sha256"):
                problems.append("split manifest was built for a different dataset")
            if not man.get("verified"):
                problems.append("split manifest did not verify against the shards")
    if problems:
        raise DatasetNotFrozen("; ".join(problems))
    return meta


class HeldoutSealed(RuntimeError):
    pass


def _log_heldout_access(cfg: dict, record: dict) -> None:
    """Append-only record of every held-out evaluation, kept next to the
    dataset (not in any run dir) so the seal is auditable across sessions."""
    log = Path(cfg.get("heldout_access_log") or (Path(cfg["data_dir"]).parent / "heldout_access.jsonl"))
    log.parent.mkdir(parents=True, exist_ok=True)
    with log.open("a") as f:
        f.write(json.dumps({"ts": datetime.now(timezone.utc).isoformat(), **record}) + "\n")


# LLM-gateway and loop-policy fields do not affect scored training; changing
# them must not invalidate a completed shared baseline.
_BASELINE_HASH_SKIP = {
    "condition", "portkey_base_url", "api_base_url", "api_key_file", "model", "max_output_tokens", "reasoning_effort",
    "protocol_version", "context_policy_version", "working_set_size",
    "working_set_policy", "results_ledger", "experiments", "max_agent_turns",
    "keep_epsilon", "api_retries",
}
_BASELINE_META_KEYS = (
    "config_hash", "task_source_hash", "dataset_hash", "token_budget", "research_seed",
    "evidence_schema_version", "vision_renderer_version",
)


def config_hash(cfg: dict) -> str:
    return sha256_bytes(json.dumps(cfg, sort_keys=True, default=str).encode())


def baseline_config_hash(cfg: dict) -> str:
    return config_hash({k: v for k, v in cfg.items() if k not in _BASELINE_HASH_SKIP})


def research_seed(cfg: dict, pair_id: str) -> int:
    return int(cfg["base_research_seed"]) + int(pair_id) - 1


def pair_tag(pair_id: str) -> str:
    return f"pair{int(pair_id):02d}"


def pair_condition_order(pair_id: str, cfg: dict | None = None) -> tuple[str, str]:
    """The precommitted order in cfg["condition_order"] if the pair is listed there;
    otherwise odd pairs Text then Vision, even pairs Vision then Text."""
    listed = ((cfg or {}).get("condition_order") or {}).get(int(pair_id))
    if listed is not None:
        order = tuple(str(c) for c in listed)
        if sorted(order) != ["text", "vision"]:
            raise ValueError(f"bad condition_order for pair {pair_id}: {listed}")
        return order
    return ("text", "vision") if int(pair_id) % 2 == 1 else ("vision", "text")


def git_sha(repo: Path) -> str | None:
    import subprocess
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=repo, text=True,
                                       stderr=subprocess.DEVNULL).strip()
    except Exception:
        return None


def source_provenance(repo: Path) -> dict:
    """Source state at this moment: commit, exact tags on it, and whether the
    nanogpt tree has uncommitted changes. Call it at launch and keep the result;
    never re-query when a manifest is written."""
    import subprocess

    def out(*args):
        try:
            return subprocess.check_output(["git", *args], cwd=repo, text=True, stderr=subprocess.DEVNULL).strip()
        except Exception:
            return None
    status = out("status", "--porcelain", "--", "nanogpt")
    return {
        "git_sha": out("rev-parse", "HEAD"),
        "tags": sorted((out("tag", "--points-at", "HEAD") or "").split()),
        "nanogpt_tree_dirty": None if status is None else bool(status),
        "captured_at": datetime.now(timezone.utc).isoformat(),
    }


def sanitize_error(text: str) -> str:
    """Crash text reaches the agent. Strip anything that carries a score or a
    bin row, keep the traceback."""
    out = []
    for raw in (text or "").splitlines():
        s = raw.strip()
        if _METRIC_LINE.search(s) or _BIN_JSON.match(s):
            continue
        out.append(raw.rstrip())
    cleaned = "\n".join(out).strip()
    return (cleaned or "Experiment failed.")[-8000:]


# ---------------------------------------------------------------------------
# trajectory
# ---------------------------------------------------------------------------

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
    evidence_seq: int = 0
    best_loss: float | None = None
    truncated: bool = False
    evidence_schema_version: int = EVIDENCE_SCHEMA_VERSION
    task_source_hash: str = ""
    dataset_hash: str | None = None
    scored_run_ids: list[str] = field(default_factory=list)
    incumbent_run_id: str | None = None
    incumbent_commit: str | None = None
    incumbent_visible_loss: str | None = None
    pending_run_id: str | None = None
    pending_commit: str | None = None
    pending_description: str | None = None
    last_input_tokens: int | None = None
    input_tokens_total: int = 0
    output_tokens_total: int = 0
    stopping_reason: str | None = None
    transcript_lines: int = 0
    served_models: list[str] = field(default_factory=list)
    served_routes: list[str] = field(default_factory=list)
    # Provenance captured ONCE when the arm is launched and carried through
    # checkpoints; each resume appends the source state it resumed from.
    launch_provenance: dict | None = None
    resume_provenance: list[dict] = field(default_factory=list)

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


STATE_FIELDS = (
    "seq", "attempts", "next_index", "evidence_seq", "best_loss", "truncated",
    "scored_run_ids", "incumbent_run_id", "incumbent_commit", "incumbent_visible_loss",
    "pending_run_id", "pending_commit", "pending_description", "last_input_tokens",
    "input_tokens_total", "output_tokens_total",
    "stopping_reason", "transcript_lines", "served_models", "served_routes",
    "launch_provenance", "resume_provenance",
)


def _init_git(ws: Path) -> None:
    from harness import state as proto
    proto.git(ws, "init")
    proto.git(ws, "config", "gc.auto", "0")
    info = ws / ".git" / "info"
    info.mkdir(parents=True, exist_ok=True)
    (info / "exclude").write_text("results.tsv\nscratch/\n__pycache__/\n")
    proto.git(ws, "add", "--", *EDITABLE)
    proto.git(ws, "commit", "-m", "baseline")


def setup_workspace(ws: Path, cfg: dict) -> None:
    if ws.exists():
        shutil.rmtree(ws)
    ws.mkdir(parents=True)
    for name in EDITABLE:
        shutil.copy2(baseline_dir(cfg) / name, ws / name)
    for name in IMMUTABLE_FILES:
        shutil.copy2(IMMUTABLE_DIR / name, ws / name)
    (ws / "scratch").mkdir()
    (ws / "scratch" / ".keep").write_text("")
    _init_git(ws)


# ---------------------------------------------------------------------------
# records
# ---------------------------------------------------------------------------

def save_record(path: Path, rec: RunRecord) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "run_id": rec.run_id,
        "status": rec.status,
        "research_val_loss_private": rec.research_val_loss_private,
        "bins": [asdict(b) for b in rec.bins],
        "final": asdict(rec.final),
    }
    path.write_text(json.dumps(payload, indent=2) + "\n")


def load_record(path: Path, run_id: str | None = None) -> RunRecord:
    data = json.loads(Path(path).read_text())
    bins = tuple(BinRecord(**b) for b in (data.get("bins") or []))
    return RunRecord(
        run_id=run_id or data["run_id"],
        status=str(data.get("status") or "unknown"),
        bins=bins,
        final=quantize_final(dict(data.get("final") or {}), data.get("research_val_loss_private")),
        research_val_loss_private=data.get("research_val_loss_private"),
    )


def scoring_research_val_loss(rec: RunRecord) -> float | None:
    """The ONLY quantity the keep/discard rule may use."""
    if rec.research_val_loss_private is not None:
        return float(rec.research_val_loss_private)
    return rec.final.research_val_loss


def _read_json(path: Path) -> dict | None:
    try:
        return json.loads(Path(path).read_text())
    except Exception:
        return None


def _load_bins(steps_path: Path, service: dict | None) -> tuple[BinRecord, ...]:
    """Candidate-side bin rows, with probe_loss replaced by the service's record.

    Rows come from harness_rt inside the training container, which runs in the
    same process as candidate code. Validation losses are therefore never
    taken from them: the service measured those and is the only authority.
    """
    if not steps_path.is_file():
        return ()
    rows = []
    for line in steps_path.read_text(errors="replace").splitlines():
        try:
            obj = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(obj, dict) and "bin" in obj:
            rows.append(obj)
    by_bin = {int(r["bin"]): r for r in rows}
    if sorted(by_bin) != list(range(N_BINS)):
        return ()
    probes = {int(e["point"]): e["probe_loss"] for e in ((service or {}).get("probes") or [])}
    every = N_BINS // N_PROBE_POINTS
    out = []
    for i in range(N_BINS):
        r = dict(by_bin[i])
        point = (i + 1) // every if (i + 1) % every == 0 else None
        r["probe_loss"] = probes.get(point) if point is not None else None
        out.append(make_bin_record(r))
    return tuple(out)


# ---------------------------------------------------------------------------
# scored execution
# ---------------------------------------------------------------------------

def served_token_budget(cfg: dict) -> int:
    """Tokens the service actually serves for this config (a whole multiple of
    seq_multiple sequences). Must agree with task_config.sequences_in_budget."""
    block = int(cfg.get("block_size", 512))
    mult = int(cfg.get("seq_multiple", 256))
    return (int(cfg["token_budget"]) // block) // mult * mult * block


def run_env(cfg: dict, seed: int, split: str = "research") -> dict[str, str]:
    return {
        "NANOGPT_SEED": str(int(seed)),
        "NANOGPT_TOKEN_BUDGET": str(int(cfg["token_budget"])),
        "NANOGPT_EVAL_SPLIT": split,
        "NANOGPT_N_PROBE": str(int(cfg["n_probe"])),
        "NANOGPT_N_RESEARCH": str(int(cfg["n_research"])),
        "NANOGPT_N_HELDOUT": str(int(cfg["n_heldout"])),
        "NANOGPT_LOGIT_DTYPE": str(cfg.get("logit_dtype", "float32")),
        "NANOGPT_SEQ_MULTIPLE": str(int(cfg.get("seq_multiple", 256))),
    }


def contract_env(cfg: dict) -> dict[str, str]:
    """Experimental contract, given to the TASK SERVICE only; the runtime
    receives it from the service at HELLO. Absent keys disable a rule."""
    return {
        "NANOGPT_SEQS_PER_REQUEST": str(int(cfg.get("seqs_per_request") or 0)),
        "NANOGPT_MAX_PARAMS": str(int(cfg.get("max_params") or 0)),
        "NANOGPT_MAX_GPUS": str(int(cfg.get("max_gpus") or 0)),
        "NANOGPT_ONE_PASS": "1" if cfg.get("one_pass") else "0",
    }


@dataclass
class ExecResult:
    record: RunRecord
    status: str
    error_text: str
    service: dict | None
    wall_seconds: float
    host: dict = field(default_factory=dict)


def service_score(service: dict | None) -> float | None:
    """The authoritative final loss for whichever split the service scored."""
    if not service:
        return None
    return service.get(service.get("score_key") or "research_val_loss")


def host_snapshot() -> dict:
    """Node and GPU identity at run start, for timing forensics. Never agent-facing."""
    import socket
    import subprocess
    info = {"hostname": socket.gethostname(), "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES")}
    query = "name,uuid,temperature.gpu,utilization.gpu,memory.used,clocks_throttle_reasons.active"
    try:
        cmd = ["nvidia-smi", f"--query-gpu={query}", "--format=csv,noheader,nounits"]
        if info["cuda_visible_devices"]:
            cmd += ["-i", info["cuda_visible_devices"].split(",")[0]]
        row = subprocess.check_output(cmd, text=True, timeout=20, stderr=subprocess.DEVNULL).splitlines()[0]
        vals = [v.strip() for v in row.split(",")]
        info.update(dict(zip(["gpu_name", "gpu_uuid", "gpu_temp_c", "gpu_util_pct", "gpu_mem_used_mb",
                              "gpu_throttle_reasons"], vals)))
    except Exception:
        pass
    return info


def classify(train_rc: int, hung: bool, service: dict | None, bins: tuple, token_budget: int) -> str:
    """Validity is deterministic. No runtime quantity is consulted --
    a slow node, slow scoring or a slow but legitimate model cannot change status."""
    rejections = " ".join((service or {}).get("rejections") or [])
    svc = service or {}
    # Evaluation that changed model state is never scorable, whatever else happened.
    if svc.get("eval_state_mutations"):
        return "invalid_evaluation"
    if svc.get("contract_violations"):
        return "invalid_contract"
    if hung:
        return "hang"   # no protocol progress for a pathological period; infrastructure/hang, not a budget
    if "before the token budget" in rejections:
        return "invalid_budget"
    if train_rc != 0:
        return "failed"
    if service_score(service) is None:
        return "invalid_evaluation"
    if int(service.get("tokens_served", -1)) != int(token_budget) or not service.get("exhausted"):
        return "invalid_budget"   # the fresh-TOKEN budget, never time
    if len(bins) != N_BINS:
        return "invalid_telemetry"
    return "completed"


def execute_run(cfg: dict, src_dir: Path, run_id: str, seed: int, logs_dir: Path,
                telemetry_dir: Path, *, split: str = "research",
                no_progress_seconds: float | None = None,
                unseal_heldout: bool = False) -> ExecResult:
    if split not in ("research", "heldout"):
        raise ValueError(f"bad split {split!r}")
    if split == "heldout":
        if not unseal_heldout:
            raise HeldoutSealed("val_heldout is sealed; only evaluate.py --unseal-heldout may score it")
        _log_heldout_access(cfg, {"run_id": run_id, "seed": int(seed), "sources": str(src_dir),
                                  "sources_hash": tree_hash([Path(src_dir) / n for n in EDITABLE], Path(src_dir)),
                                  "host": os.uname().nodename, "profile": cfg.get("profile")})
    tmp_root = cfg.get("exec_tmp") or tempfile.gettempdir()
    exec_dir = Path(tempfile.mkdtemp(prefix=f"ng-{run_id}-", dir=tmp_root))
    out_dir = Path(tempfile.mkdtemp(prefix=f"ng-{run_id}-out-", dir=tmp_root))
    try:
        for name in EDITABLE:
            shutil.copy2(Path(src_dir) / name, exec_dir / name)
        # Immutable modules come from the pristine repo every time, never from
        # the workspace, so an in-sandbox write to them cannot reach a run.
        for name in IMMUTABLE_FILES:
            shutil.copy2(IMMUTABLE_DIR / name, exec_dir / name)
        if no_progress_seconds is None:
            no_progress_seconds = float(cfg.get("no_progress_timeout_seconds", 3600))
        logs_dir.mkdir(parents=True, exist_ok=True)
        telemetry_dir.mkdir(parents=True, exist_ok=True)
        host = host_snapshot()
        res = sandbox.run_scored(
            exec_dir, out_dir, Path(cfg["data_dir"]), run_env(cfg, seed, split), no_progress_seconds,
            train_log=logs_dir / f"{run_id}.log",
            service_log=logs_dir / f"{run_id}.service.log",
            gpu=cfg.get("gpu"),
            service_env=contract_env(cfg),
        )
        for src, dest in (
            (out_dir / "service.json", telemetry_dir / f"{run_id}.service.json"),
            (exec_dir / "steps.jsonl", telemetry_dir / f"{run_id}.steps.jsonl"),
            (exec_dir / "final.json", telemetry_dir / f"{run_id}.final.json"),
            (out_dir / "per_context.npz", telemetry_dir / f"{run_id}.per_context.npz"),
            # per-request stream identifiers, for the one-pass audit
            (out_dir / "stream_audit.jsonl", telemetry_dir / f"{run_id}.stream_audit.jsonl"),
        ):
            if src.exists():
                shutil.copy2(src, dest)
        service = _read_json(out_dir / "service.json")
        agent_side = _read_json(exec_dir / "final.json") or {}
        bins = _load_bins(exec_dir / "steps.jsonl", service)
        status = classify(res.train_rc, res.hung, service, bins, served_token_budget(cfg))

        score = service_score(service)
        # A held-out retrain's score is not a research score; it lives only in
        # the service record that evaluate.py reads.
        loss = score if split == "research" else None
        tokens = (service or {}).get("tokens_served")
        train_s = (service or {}).get("training_seconds")
        raw_final = {
            "research_val_loss": loss,
            "training_seconds": train_s,
            "eval_seconds": (service or {}).get("eval_seconds"),
            "total_seconds": res.wall_seconds,
            "tokens_M": None if tokens is None else tokens / 1e6,
            "tok_per_sec_mean": (tokens / train_s) if (tokens and train_s) else None,
            "num_steps": agent_side.get("num_steps"),
            "num_params_M": agent_side.get("num_params_M"),
            "n_layer": agent_side.get("n_layer"),
            "n_embd": agent_side.get("n_embd"),
            "batch_tokens": agent_side.get("batch_tokens"),
            "peak_vram_mb": agent_side.get("peak_vram_mb"),
        }
        rec = RunRecord(
            run_id=run_id,
            status=status,
            bins=bins,
            final=quantize_final(raw_final, loss),
            research_val_loss_private=loss,
        )
        error_text = res.train_log.read_text(errors="replace") if res.train_log.exists() else ""
        if service and service.get("rejections"):
            error_text += "\n" + "\n".join(service["rejections"])
        host["wall_seconds"] = res.wall_seconds
        (telemetry_dir / f"{run_id}.host.json").write_text(json.dumps(host, indent=2) + "\n")
        return ExecResult(rec, status, error_text, service, res.wall_seconds, host)
    finally:
        shutil.rmtree(exec_dir, ignore_errors=True)
        shutil.rmtree(out_dir, ignore_errors=True)


# ---------------------------------------------------------------------------
# shared baseline
# ---------------------------------------------------------------------------

def baseline_meta(cfg: dict, pair_id: str) -> dict:
    return {
        "pair_id": pair_id,
        "config_hash": baseline_config_hash(cfg),
        "task_source_hash": task_source_hash(cfg),
        "dataset_hash": dataset_hash(cfg),
        "token_budget": int(cfg["token_budget"]),
        "research_seed": research_seed(cfg, pair_id),
        "evidence_schema_version": EVIDENCE_SCHEMA_VERSION,
        "vision_renderer_version": VISION_RENDERER_VERSION,
    }


def ensure_baseline(cfg: dict, pair_id: str, runs_dir: Path) -> Path:
    runs_dir.mkdir(parents=True, exist_ok=True)
    with (runs_dir / f"{pair_tag(pair_id)}_baseline.lock").open("a+") as lf:
        fcntl.flock(lf, fcntl.LOCK_EX)
        try:
            return _ensure_baseline_locked(cfg, pair_id, runs_dir)
        finally:
            fcntl.flock(lf, fcntl.LOCK_UN)


def _ensure_baseline_locked(cfg: dict, pair_id: str, runs_dir: Path) -> Path:
    base = runs_dir / f"{pair_tag(pair_id)}_baseline"
    tel = base / "private" / "telemetry" / "run_000.json"
    meta = baseline_meta(cfg, pair_id)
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
    res = execute_run(cfg, baseline_dir(cfg), "run_000", research_seed(cfg, pair_id),
                      base / "private" / "stdout", base / "private" / "telemetry")
    save_record(tel, res.record)
    (base / "manifest.json").write_text(json.dumps({
        **meta,
        "status": res.status,
        # runtime telemetry only (there is no wall-clock validity rule)
        "baseline_runtime_seconds": (res.service or {}).get("runtime_seconds"),
        "baseline_wall_seconds": res.wall_seconds,
        "baseline_resources": (res.service or {}).get("resources"),
    }, indent=2) + "\n")
    if res.status != "completed":
        raise RuntimeError(
            f"shared baseline failed: {res.status}\n{sanitize_error(res.error_text)[-3000:]}"
        )
    return base


# ---------------------------------------------------------------------------
# trajectory construction
# ---------------------------------------------------------------------------

def trajectory_root(runs_dir: Path, pair_id: str, condition: str) -> Path:
    return runs_dir / f"{pair_tag(pair_id)}_{condition}"


def _trajectory_exists(root: Path) -> bool:
    return any((root / p).exists() for p in ("events.jsonl", "manifest.json", "final",
                                              "workspace/train.py"))


def make_trajectory(cfg: dict, pair_id: str, condition: str, runs_dir: Path) -> Trajectory:
    from harness import state as proto

    root = trajectory_root(runs_dir, pair_id, condition)
    if _trajectory_exists(root):
        raise RuntimeError(f"trajectory already exists: {root} (use --resume, or delete it)")
    baseline = ensure_baseline(cfg, pair_id, runs_dir)
    base_manifest = json.loads((baseline / "manifest.json").read_text())
    for d in ("snapshots", "evidence", "workspace", "private/stdout", "private/telemetry"):
        (root / d).mkdir(parents=True, exist_ok=True)
    ws = root / "workspace"
    setup_workspace(ws, cfg)

    traj = Trajectory(
        cfg=cfg, pair_id=pair_id, condition=condition, root=root, baseline_root=baseline,
        seed=research_seed(cfg, pair_id),
        evidence_schema_version=int(base_manifest["evidence_schema_version"]),
        task_source_hash=str(base_manifest["task_source_hash"]),
        dataset_hash=base_manifest.get("dataset_hash"),
    )
    base_rec = load_record(baseline / "private" / "telemetry" / "run_000.json", "run_000")
    if scoring_research_val_loss(base_rec) is None or len(base_rec.bins) != N_BINS:
        raise RuntimeError("shared baseline is missing its score or its evidence")
    traj.store["run_000"] = base_rec
    loss = float(scoring_research_val_loss(base_rec))
    traj.best_loss = loss
    traj.scored_run_ids = ["run_000"]
    traj.incumbent_run_id = "run_000"
    traj.incumbent_commit = proto.git_short_hash(ws)
    traj.incumbent_visible_loss = proto.visible_loss(loss)
    proto.copy_sources(ws, root / "best")
    proto.write_snapshot(ws, proto.snapshot_dir(traj, "run_000"))
    proto.init_results_tsv(traj, traj.incumbent_commit, loss, base_rec.final.peak_vram_mb, "baseline")
    return traj


def load_store(traj: Trajectory) -> None:
    """Rebuild the private run store from disk (used by resume)."""
    traj.store = {"run_000": load_record(
        traj.baseline_root / "private" / "telemetry" / "run_000.json", "run_000")}
    for rid in traj.scored_run_ids:
        if rid == "run_000":
            continue
        traj.store[rid] = load_record(traj.root / "private" / "telemetry" / f"{rid}.json", rid)


# ---------------------------------------------------------------------------
# tools
# ---------------------------------------------------------------------------

def run_experiment(traj: Trajectory, *, description: str | None = None) -> dict:
    from harness import state as proto

    if traj.pending_run_id:
        return {"error": f"inspect pending {traj.pending_run_id} before run_experiment"}
    if traj.remaining <= 0:
        return {"status": "rejected", "error": "experiment budget exhausted"}
    if traj.stopping_reason:
        return {"status": "rejected", "error": f"no further experiments: {traj.stopping_reason}"}
    desc = proto.sanitize_description(description)
    if not desc:
        return {"error": "run_experiment requires a short description"}

    run_id = f"run_{traj.next_index:03d}"
    ws = traj.root / "workspace"
    snap = proto.snapshot_dir(traj, run_id)
    if snap.exists():
        shutil.rmtree(snap)
    proto.write_snapshot(ws, snap)
    code_hash = tree_hash([snap / n for n in EDITABLE], snap)
    commit = proto.commit_sources(ws, run_id)

    res = execute_run(
        traj.cfg, snap, run_id, traj.seed,
        traj.root / "private" / "stdout", traj.root / "private" / "telemetry",
    )
    rec, status = res.record, res.status
    traj.store[run_id] = rec
    save_record(traj.root / "private" / "telemetry" / f"{run_id}.json", rec)
    traj.attempts += 1
    traj.next_index += 1
    traj.scored_run_ids.append(run_id)
    traj.pending_run_id = run_id
    traj.pending_commit = commit
    traj.pending_description = desc
    svc = res.service or {}
    traj.event(
        "experiment",
        attempt_index=traj.attempts,
        run_id=run_id,
        status=status,
        sources_hash=code_hash,
        commit=commit,
        research_seed=traj.seed,
        research_val_loss=scoring_research_val_loss(rec),
        research_val_loss_se=svc.get("research_val_loss_se"),
        training_seconds=svc.get("training_seconds"),
        eval_seconds=svc.get("eval_seconds"),
        runtime_seconds=svc.get("runtime_seconds"),       # telemetry only
        tokens_served=svc.get("tokens_served"),
        contract_violations=svc.get("contract_violations") or [],
        resources=svc.get("resources") or {},
        one_pass=svc.get("one_pass") or {},
        peak_vram_mb=rec.final.peak_vram_mb,
        wall_seconds=res.wall_seconds,
        eval_state_mutations=svc.get("eval_state_mutations") or [],
        nonfinite_state=svc.get("nonfinite_state") or [],
        score_reason=svc.get("reason"),
        stream_audit={k: svc.get(k) for k in ("sequences_served", "fresh_tokens_served", "next_requests",
                                              "requests_after_eof", "nonpositive_requests", "eof_at_request")},
        host=res.host,
        telemetry_integrity={"has_research_val_loss": rec.research_val_loss_private is not None,
                             "n_bins": len(rec.bins)},
        description=desc,
    )
    if status == "failed":
        return {"run_id": run_id, "status": "failed", "error": sanitize_error(res.error_text)}
    if status == "invalid_evaluation" and svc.get("eval_state_mutations"):
        return {"run_id": run_id, "status": status,
                "error": "model parameters or buffers changed during an evaluation pass; "
                         "evaluation must not modify model state"}
    if status == "invalid_budget" and "before the token budget" in res.error_text:
        return {"run_id": run_id, "status": status,
                "error": "run ended before consuming the full token budget"}
    if status == "invalid_contract":
        v = (svc.get("contract_violations") or [{}])[0]
        return {"run_id": run_id, "status": status,
                "error": f"experimental contract violated [{v.get('rule')}]: {v.get('detail')}"}
    if status == "hang":
        return {"run_id": run_id, "status": status,
                "error": "no training or evaluation progress for a long period; the run was stopped"}
    return {"run_id": run_id, "status": status}


def fill_prompt(template: str, cfg: dict) -> str:
    if "{experiments}" not in template:
        raise RuntimeError("prompt.md must contain {experiments}")
    return template.replace("{experiments}", str(int(cfg["experiments"])))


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
    qn = traj.evidence_seq + 1
    try:
        out = render(traj.condition, ev, evidence_dir / f"q{qn:04d}")
    except Exception as exc:  # noqa: BLE001
        return {"error": f"inspect render failed: {exc}"}
    if not out.get("text") and not out.get("paths"):
        return {"error": "inspect produced no agent-visible evidence"}
    if traj.condition == "vision":
        missing = [p for p in out["paths"] if not Path(p).is_file()]
        if missing or len(out["paths"]) < 3:
            return {"error": "inspect produced incomplete vision artifacts"}
    traj.evidence_seq = qn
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
    if rel.is_absolute() or ".." in rel.parts or not rel.parts:
        return {"error": "path not allowed"}
    top_level_editable = len(rel.parts) == 1 and rel.name in EDITABLE
    in_scratch = rel.parts[0] == "scratch" and len(rel.parts) > 1
    if not (top_level_editable or in_scratch):
        return {"error": "only train.py, model.py and files under scratch/ may be patched"}
    workspace = (traj.root / "workspace").resolve()
    target = (workspace / rel).resolve()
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
    return sandbox.run_agent_shell(command, traj.root / "workspace", timeout=min(int(timeout), 600))


def finish(traj: Trajectory) -> None:
    from harness import state as proto

    if traj.pending_run_id:
        proto.resolve_pending(traj, "uninspected_at_finish")
    ws = traj.root / "workspace"
    if all((ws / n).exists() for n in EDITABLE):
        proto.copy_sources(ws, traj.root / "final")
        if not (traj.root / "best").exists():
            proto.copy_sources(ws, traj.root / "best")
    traj.event(
        "termination",
        attempts=traj.attempts,
        remaining=traj.remaining,
        truncated=traj.truncated,
        incumbent_run_id=traj.incumbent_run_id,
    )
