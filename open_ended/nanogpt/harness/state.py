"""Research state: the incumbent, the results ledger, and the working set of five inspected runs.

As in ../autoresearch, except that train.py and model.py move together, and the incumbent changes
only when the score improves by more than keep_epsilon (three times the same-seed SD).
"""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

from harness.evidence import QueryError, inspect_query, render

EDITABLE = ("train.py", "model.py")
TSV_HEADER = "commit\tresearch_val_loss\tmemory_gb\tstatus\tdescription"
CRASH_STATUSES = frozenset({
    "failed",
    "timeout",
    "hang",               # no service activity for no_progress_timeout_seconds
    "invalid_budget",     # the fresh-token budget, never time
    "invalid_contract",   # batching, capacity, GPUs or one-pass training
    "invalid_evaluation",
    "invalid_telemetry",
})
MAX_INSPECT_RUN_IDS = 5
DESC_MAX = 200


def visible_loss(value: float) -> str:
    return f"{float(value):.6f}"


def visible_loss_float(value: float) -> float:
    return float(visible_loss(value))


def keep_epsilon(cfg: dict) -> float:
    eps = cfg.get("keep_epsilon")
    return 0.0 if eps is None else float(eps)


def improves(candidate: float, incumbent_visible: str, epsilon: float) -> bool:
    """Decided on the values the agent can see. Ties never keep.

    With epsilon > 0 the candidate must beat the incumbent by more than the
    measured run-to-run noise. The comparison is rounded to display precision
    so that a sub-display difference can never flip a decision.
    """
    margin = round(visible_loss_float(incumbent_visible) - visible_loss_float(candidate), 6)
    return margin > round(float(epsilon), 6)


def sanitize_description(raw: str | None) -> str | None:
    if raw is None:
        return None
    text = str(raw).replace("\t", " ").replace("\n", " ").replace("\r", " ").strip()
    if not text:
        return None
    return text[:DESC_MAX]


def git(ws: Path, *args: str, check: bool = True) -> subprocess.CompletedProcess:
    return subprocess.run(
        ["git", "-c", "user.email=nanogpt@local", "-c", "user.name=nanogpt", *args],
        cwd=ws, check=check, capture_output=True, text=True,
    )


def git_short_hash(ws: Path) -> str:
    return git(ws, "rev-parse", "--short=7", "HEAD").stdout.strip()


def commit_sources(ws: Path, message: str) -> str:
    git(ws, "add", "--", *EDITABLE)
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
    dest = workspace_tsv_path(traj)
    dest.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(private_tsv_path(traj), dest)


def _memory_gb(peak_vram_mb: float | None) -> str:
    return "0.0" if peak_vram_mb is None else f"{float(peak_vram_mb) / 1024.0:.1f}"


def tsv_row(commit: str, val: str, memory: str, status: str, description: str) -> str:
    return f"{commit}\t{val}\t{memory}\t{status}\t{description}"


def init_results_tsv(traj, commit: str, val: float, peak_vram_mb: float | None,
                     description: str = "baseline") -> None:
    private_tsv_path(traj).parent.mkdir(parents=True, exist_ok=True)
    row = tsv_row(commit, visible_loss(val), _memory_gb(peak_vram_mb), "keep", description)
    private_tsv_path(traj).write_text(TSV_HEADER + "\n" + row + "\n")
    sync_tsv_mirror(traj)


def append_tsv_row(traj, commit: str, val: str, memory: str, status: str, description: str) -> None:
    with private_tsv_path(traj).open("a") as f:
        f.write(tsv_row(commit, val, memory, status, description) + "\n")
    sync_tsv_mirror(traj)


def snapshot_dir(traj, run_id: str) -> Path:
    return traj.root / "snapshots" / run_id


def write_snapshot(src_dir: Path, dest: Path) -> None:
    dest.mkdir(parents=True, exist_ok=True)
    for name in EDITABLE:
        shutil.copy2(src_dir / name, dest / name)


def copy_sources(src_dir: Path, dest: Path) -> None:
    """best/ and final/ are always a complete, matched pair of files."""
    if dest.exists():
        shutil.rmtree(dest)
    write_snapshot(src_dir, dest)


def resolve_pending(traj, reason: str) -> None:
    """Finalize keep/discard/crash. reason: inspected | uninspected_at_finish."""
    from harness.runner import scoring_research_val_loss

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
    # research_val_loss only -- never a probe_loss.
    loss = scoring_research_val_loss(rec)

    if rec.status in CRASH_STATUSES or rec.status != "completed" or loss is None:
        ledger_status = "crash"
    elif reason == "uninspected_at_finish":
        ledger_status = "discard"
    else:
        val_s = visible_loss(loss)
        mem = _memory_gb(rec.final.peak_vram_mb)
        if improves(loss, traj.incumbent_visible_loss, keep_epsilon(traj.cfg)):
            keep = True
            ledger_status = "keep"
        else:
            ledger_status = "discard"

    if keep:
        traj.incumbent_run_id = pending
        traj.incumbent_commit = commit
        traj.incumbent_visible_loss = visible_loss(loss)
        traj.best_loss = float(loss)
        copy_sources(snapshot_dir(traj, pending), traj.root / "best")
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
        visible_research_val_loss=val_s if ledger_status != "crash" else None,
        keep_epsilon=keep_epsilon(traj.cfg),
    )
    traj.pending_run_id = None
    traj.pending_commit = None
    traj.pending_description = None


def parse_inspect_ids(arguments: dict) -> list[str]:
    raw = list(arguments.get("run_ids") or [])
    unique = list(dict.fromkeys(raw))
    n = len(unique)
    if n < 1:
        raise QueryError("run_ids must be non-empty")
    if n > MAX_INSPECT_RUN_IDS:
        raise QueryError(f"at most {MAX_INSPECT_RUN_IDS} run_ids")
    if len(raw) != n:
        raise QueryError("duplicate run_ids")
    return unique


def render_inspect_bundle(traj, run_ids: list[str], x_axis: str) -> dict:
    """Re-render resident runs for context rehydration (private/rehydrate)."""
    ev = inspect_query(traj.store, run_ids, x_axis=x_axis)
    rehydrate_dir = traj.root / "private" / "rehydrate"
    rehydrate_dir.mkdir(parents=True, exist_ok=True)
    return render(traj.condition, ev, rehydrate_dir / f"ctx_{traj.seq:06d}")
