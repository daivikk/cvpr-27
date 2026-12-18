"""Research state: the incumbent, the results ledger, and the working set of five inspected runs."""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

from harness.evidence import FinalMetrics, QueryError, RunRecord, inspect_query, render

TSV_HEADER = "commit\tval_bpb\tmemory_gb\tstatus\tdescription"
CRASH_STATUSES = frozenset({
    "failed",
    "timeout",
    "invalid_budget",
    "invalid_evaluation",
    "invalid_telemetry",
})
MAX_INSPECT_RUN_IDS = 5
DESC_MAX = 200


def visible_bpb(value: float) -> str:
    return f"{float(value):.6f}"


def visible_bpb_float(value: float) -> float:
    return float(visible_bpb(value))


def sanitize_description(raw: str | None) -> str | None:
    if raw is None:
        return None
    text = str(raw).replace("\t", " ").replace("\n", " ").replace("\r", " ").strip()
    if not text:
        return None
    return text[:DESC_MAX]


def git_dir_for(ws: Path) -> Path:
    """The git metadata lives outside the agent's workspace. Inside it, `git reflog` would show every
    rejected experiment and undo the five-run working set."""
    return Path(ws).parent / "private" / "git"


def git(ws: Path, *args: str, check: bool = True) -> subprocess.CompletedProcess:
    ws = Path(ws)
    return subprocess.run(
        ["git", f"--git-dir={git_dir_for(ws)}", f"--work-tree={ws}",
         "-c", "user.email=autoresearch@local", "-c", "user.name=autoresearch", *args],
        cwd=ws, check=check, capture_output=True, text=True,
    )


def git_short_hash(ws: Path) -> str:
    return git(ws, "rev-parse", "--short=7", "HEAD").stdout.strip()


def commit_train_py(ws: Path, message: str) -> str:
    git(ws, "add", "--", "train.py")
    git(ws, "commit", "--allow-empty", "-m", message)
    return git_short_hash(ws)


def reset_to_commit(ws: Path, commit: str) -> None:
    git(ws, "reset", "--hard", commit)


def working_set_run_ids(traj, size: int | None = None) -> list[str]:
    k = int(size if size is not None else traj.cfg.get("working_set_size", 5))
    resident: list[str] = []
    inc = getattr(traj, "incumbent_run_id", None)
    if inc:
        resident.append(inc)
    for rid in reversed(list(traj.scored_run_ids)):
        if rid not in resident:
            resident.append(rid)
        if len(resident) >= k:
            break
    return resident


def private_tsv_path(traj) -> Path:
    return traj.root / "private" / "results.tsv"


def workspace_tsv_path(traj) -> Path:
    return traj.root / "workspace" / "results.tsv"


def sync_tsv_mirror(traj) -> None:
    src = private_tsv_path(traj)
    dest = workspace_tsv_path(traj)
    dest.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dest)


def init_results_tsv(traj, commit: str, val: float, peak_vram_mb: float | None, description: str = "baseline") -> None:
    private_tsv_path(traj).parent.mkdir(parents=True, exist_ok=True)
    row = tsv_row(commit, visible_bpb(val), _memory_gb(peak_vram_mb), "keep", description)
    private_tsv_path(traj).write_text(TSV_HEADER + "\n" + row + "\n")
    sync_tsv_mirror(traj)


def _memory_gb(peak_vram_mb: float | None) -> str:
    if peak_vram_mb is None:
        return "0.0"
    return f"{float(peak_vram_mb) / 1024.0:.1f}"


def tsv_row(commit: str, val: str, memory: str, status: str, description: str) -> str:
    return f"{commit}\t{val}\t{memory}\t{status}\t{description}"


def append_tsv_row(traj, commit: str, val: str, memory: str, status: str, description: str) -> None:
    line = tsv_row(commit, val, memory, status, description) + "\n"
    with private_tsv_path(traj).open("a") as f:
        f.write(line)
    sync_tsv_mirror(traj)


def snapshot_path(traj, run_id: str) -> Path:
    return traj.root / "snapshots" / f"{run_id}_train.py"


def resolve_pending(traj, reason: str) -> None:
    """Finalize keep/discard/crash. reason inspected | uninspected_at_finish."""
    pending = traj.pending_run_id
    if not pending:
        return
    rec = traj.store[pending]
    commit = traj.pending_commit or ""
    description = traj.pending_description or ""
    ws = traj.root / "workspace"
    keep = False
    ledger_status = "crash"
    val_s = "0.000000"
    mem = "0.0"
    if reason == "uninspected_at_finish":
        keep = False
        ledger_status = "crash" if rec.status in CRASH_STATUSES or rec.status != "completed" else "discard"
    elif rec.status in CRASH_STATUSES or rec.status != "completed":
        keep = False
        ledger_status = "crash"
    else:
        from harness.runner import _scoring_val_bpb
        bpb = _scoring_val_bpb(rec)
        if bpb is None:
            keep = False
            ledger_status = "crash"
        else:
            val_s = visible_bpb(bpb)
            mem = _memory_gb(rec.final.peak_vram_mb)
            if visible_bpb_float(bpb) < float(traj.incumbent_visible_bpb):
                keep = True
                ledger_status = "keep"
            else:
                keep = False
                ledger_status = "discard"
    # A run that trained past the time cap still has an official val_bpb, and longer training buys
    # a lower one, so only a completed run can ever become the incumbent.
    if keep and (rec.status != "completed" or rec.status in CRASH_STATUSES):
        raise RuntimeError(f"contract violation: refused to keep {pending} with status {rec.status}")
    if keep:
        traj.incumbent_run_id = pending
        traj.incumbent_commit = commit
        from harness.runner import _scoring_val_bpb
        bpb = _scoring_val_bpb(rec)
        traj.incumbent_visible_bpb = visible_bpb(bpb)
        traj.best_bpb = float(bpb)
        shutil.copy2(snapshot_path(traj, pending), traj.root / "best_train.py")
        reset_to_commit(ws, commit)
    else:
        reset_to_commit(ws, traj.incumbent_commit)
    append_tsv_row(traj, commit, val_s, mem, ledger_status, description)
    traj.event(
        "resolution",
        run_id=pending,
        status=ledger_status,
        resolution_reason=reason,
        incumbent_run_id=traj.incumbent_run_id,
        commit=commit,
        visible_val_bpb=val_s if ledger_status != "crash" else None,
    )
    traj.pending_run_id = None
    traj.pending_commit = None
    traj.pending_description = None


def parse_inspect_ids(arguments: dict) -> list[str]:
    raw = list(arguments.get("run_ids") or [])
    unique = list(dict.fromkeys(raw))
    n = len(unique)
    if not (1 <= n <= MAX_INSPECT_RUN_IDS):
        if n < 1:
            raise QueryError("run_ids must be non-empty")
        raise QueryError(f"at most {MAX_INSPECT_RUN_IDS} run_ids")
    if len(raw) != n:
        raise QueryError("duplicate run_ids")
    return unique


def render_inspect_bundle(traj, run_ids: list[str], x_axis: str) -> dict:
    """Replay the stored payload for this evidence, never re-render it, so Text and Vision are
    equally deterministic across compaction and resume."""
    from harness import journal
    return journal.evidence_bundle(traj, run_ids, x_axis)
