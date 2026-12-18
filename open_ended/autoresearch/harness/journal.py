"""Exactly-once scored attempts, evidence replay and resume.

1. An attempt is journalled with its seed, source hash and config hash before training starts and
   is never drawn twice. On resume an open attempt is recovered (a valid result exists), waited for
   (still running), or marks the pair infrastructure_interrupted, which voids the pair.
   Agent-caused failures (syntax error, OOM) are ordinary scored attempts.
2. Every rendered evidence payload is stored by content on first render and replayed byte for byte
   afterwards, so compaction and resume never depend on matplotlib or fonts being stable.
3. Launch-time config and harness source hashes are pinned; any drift at resume is an error.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import socket
import time
from datetime import datetime, timezone
from pathlib import Path

# Files whose bytes define the scientific behaviour of an arm. Any change between launch and resume
# is a terminal error, because it could alter what the agent sees mid-trajectory.
PINNED_SOURCES = ("harness/agent.py", "harness/evidence.py", "harness/runner.py",
                  "harness/state.py", "harness/sandbox.py", "harness/journal.py", "prompt.md")

INTENT_LAUNCHED = "launched"
INTENT_FINISHED = "finished"

OPEN_RECOVERED = "recovered"
OPEN_ALIVE = "alive"
OPEN_INTERRUPTED = "infrastructure_interrupted"


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _atomic_write(path: Path, data: str) -> None:
    """Durable write: temp file, fsync, rename, fsync the directory."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w") as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)
    dfd = os.open(path.parent, os.O_RDONLY)
    try:
        os.fsync(dfd)
    finally:
        os.close(dfd)


def _atomic_write_bytes(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("wb") as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


# =================================================================================================
# 1. exactly-once attempt journal
# =================================================================================================
def attempts_dir(root: Path) -> Path:
    return Path(root) / "private" / "attempts"


def intent_path(root: Path, run_id: str) -> Path:
    return attempts_dir(root) / f"{run_id}.json"


def record_intent(root: Path, run_id: str, *, attempt_index: int | None, seed: int,
                  code_hash: str, commit: str, description: str | None, config_hash: str,
                  is_baseline: bool, parent_run_id: str | None = None,
                  parent_source_hash: str | None = None) -> dict:
    """Journal the intent to execute BEFORE any training starts.

    Refuses to re-journal a run_id that already has an intent: that is precisely the double-draw
    the journal exists to prevent.
    """
    p = intent_path(root, run_id)
    if p.is_file():
        prev = json.loads(p.read_text())
        raise RuntimeError(
            f"exactly-once violation: {run_id} already has an intent "
            f"(state={prev.get('state')}, started {prev.get('started_at')}). "
            "A scored attempt may never be re-drawn.")
    rec = {"run_id": run_id, "attempt_index": attempt_index, "seed": seed,
           "code_hash": code_hash, "commit": commit, "description": description,
           # the state this candidate was actually built on -- the incumbent at submission time,
           # NOT the previously submitted candidate. A rejected candidate is rolled back, so
           # diffing against the previous submission would invent transitions that never happened.
           "parent_run_id": parent_run_id, "parent_source_hash": parent_source_hash,
           "config_hash": config_hash, "is_baseline": is_baseline,
           "state": INTENT_LAUNCHED, "started_at": _now(),
           "pid": os.getpid(), "host": socket.gethostname()}
    _atomic_write(p, json.dumps(rec, indent=1) + "\n")
    return rec


def finish_intent(root: Path, run_id: str, status: str, val_bpb: float | None) -> None:
    p = intent_path(root, run_id)
    rec = json.loads(p.read_text())
    rec.update({"state": INTENT_FINISHED, "status": status, "val_bpb": val_bpb,
                "finished_at": _now()})
    _atomic_write(p, json.dumps(rec, indent=1) + "\n")


def open_intents(root: Path) -> list[dict]:
    d = attempts_dir(root)
    if not d.is_dir():
        return []
    out = []
    for f in sorted(d.glob("run_*.json")):
        rec = json.loads(f.read_text())
        if rec.get("state") != INTENT_FINISHED:
            out.append(rec)
    return out


def _process_alive(pid: int, host: str) -> bool:
    if host != socket.gethostname():
        return False          # cannot observe a process on another node; treat as not alive
    try:
        os.kill(int(pid), 0)
        return True
    except (OSError, ValueError):
        return False


def classify_open_intent(root: Path, rec: dict, *, wait_seconds: int = 0) -> str:
    """Resolve an open intent to exactly one of three outcomes.

    Order matters: a completed original result always wins over a liveness guess, and liveness
    always wins over declaring an infrastructure failure.
    """
    run_id = rec["run_id"]
    root = Path(root)
    val = root / "private" / "telemetry" / f"{run_id}.val.json"
    art = root / "private" / "telemetry" / f"{run_id}.json"

    def recovered() -> bool:
        if not (val.is_file() and art.is_file()):
            return False
        try:
            return json.loads(val.read_text()).get("val_bpb") is not None
        except Exception:
            return False

    if recovered():
        return OPEN_RECOVERED
    if _process_alive(rec.get("pid", -1), rec.get("host", "")):
        deadline = time.time() + max(0, wait_seconds)
        while time.time() < deadline:
            if recovered():
                return OPEN_RECOVERED
            if not _process_alive(rec["pid"], rec["host"]):
                break
            time.sleep(5)
        return OPEN_RECOVERED if recovered() else (
            OPEN_ALIVE if _process_alive(rec.get("pid", -1), rec.get("host", "")) else OPEN_INTERRUPTED)
    return OPEN_INTERRUPTED


# =================================================================================================
# 2. evidence payload store -- render once, replay bytes forever
# =================================================================================================
def renderer_identity(traj) -> str:
    """Identity of the thing that turns canonical evidence into bytes.

    The canonical evidence fingerprint is deliberately condition-INDEPENDENT: Text and Vision must
    agree on it, and that agreement is the fairness proof of the whole experiment. The stored
    PAYLOAD, however, is renderer-specific, so the store key carries the renderer identity as well
    as the condition. Without this the key would depend on the source pin to stop a payload being
    replayed under a different renderer; with it, that can never happen even if the pin were
    bypassed, and the store is self-describing to an auditor.
    """
    return (f"schema{int(traj.evidence_schema_version)}"
            f"_renderer{int(traj.cfg.get('vision_renderer_version', 0))}")


def evidence_store_dir(root: Path, condition: str, renderer: str) -> Path:
    return Path(root) / "private" / "evidence_store" / condition / renderer


def load_payload(root: Path, condition: str, renderer: str, fingerprint: str) -> dict | None:
    d = evidence_store_dir(root, condition, renderer) / fingerprint
    man = d / "payload.json"
    if not man.is_file():
        return None
    rec = json.loads(man.read_text())
    if rec["kind"] == "text":
        blob = (d / "payload.txt").read_bytes()
        if sha256_bytes(blob) != rec["text_sha256"]:
            raise RuntimeError(f"evidence payload corrupted for {fingerprint}")
        return {"kind": "text", "text": blob.decode(), "paths": rec["paths"], "replayed": True,
                "fingerprint": fingerprint}
    pngs = []
    for name, want in zip(rec["png_names"], rec["png_sha256"]):
        b = (d / name).read_bytes()
        if sha256_bytes(b) != want:
            raise RuntimeError(f"evidence payload corrupted for {fingerprint}/{name}")
        pngs.append(str(d / name))
    return {"kind": "image", "text": rec["text"], "paths": pngs, "replayed": True,
            "fingerprint": fingerprint}


def store_payload(root: Path, condition: str, renderer: str, fingerprint: str, bundle: dict) -> dict:
    """Persist the rendered payload byte-for-byte. First render wins for the life of the arm."""
    d = evidence_store_dir(root, condition, renderer) / fingerprint
    d.mkdir(parents=True, exist_ok=True)
    if bundle["kind"] == "text":
        blob = bundle["text"].encode()
        _atomic_write_bytes(d / "payload.txt", blob)
        rec = {"kind": "text", "fingerprint": fingerprint, "text_sha256": sha256_bytes(blob),
               "condition": condition, "renderer": renderer,
               "paths": bundle.get("paths", []), "stored_at": _now()}
    else:
        names, hashes = [], []
        for i, p in enumerate(bundle["paths"]):
            b = Path(p).read_bytes()
            name = f"page_{i:02d}.png"
            _atomic_write_bytes(d / name, b)
            names.append(name)
            hashes.append(sha256_bytes(b))
        rec = {"kind": "image", "fingerprint": fingerprint, "text": bundle["text"],
               "condition": condition, "renderer": renderer,
               "png_names": names, "png_sha256": hashes, "stored_at": _now()}
    _atomic_write(d / "payload.json", json.dumps(rec, indent=1) + "\n")
    return rec


def evidence_bundle(traj, run_ids: list[str], x_axis: str) -> dict:
    """THE single entry point for producing an evidence payload.

    Renders only if this exact canonical evidence has never been rendered for this arm before;
    otherwise replays the stored bytes. Guarantees that Text and Vision are equally deterministic
    and that a resumed arm sees byte-identical evidence to an uninterrupted one.
    """
    from harness.evidence import inspect_query, render
    ev = inspect_query(traj.store, run_ids, x_axis=x_axis)
    fp = ev.fingerprint()
    rend = renderer_identity(traj)
    cached = load_payload(traj.root, traj.condition, rend, fp)
    if cached is not None:
        return cached
    stem = Path(traj.root) / "private" / "rehydrate" / f"ctx_{traj.seq:06d}"
    stem.parent.mkdir(parents=True, exist_ok=True)
    bundle = render(traj.condition, ev, stem)
    store_payload(traj.root, traj.condition, rend, fp, bundle)
    out = load_payload(traj.root, traj.condition, rend, fp)
    out["replayed"] = False
    return out


# =================================================================================================
# 3. config / source pinning -- hard-fail on drift, never rebuild a baseline
# =================================================================================================
def repo_root() -> Path:
    return Path(__file__).resolve().parents[1]


def source_hashes() -> dict:
    root = repo_root()
    out = {}
    for rel in PINNED_SOURCES:
        p = root / rel
        out[rel] = sha256_bytes(p.read_bytes()) if p.is_file() else None
    return out


def pin_path(root: Path) -> Path:
    return Path(root) / "private" / "pin.json"


def write_pin(root: Path, cfg: dict, config_hash: str) -> dict:
    rec = {"config_hash": config_hash, "cfg": cfg, "sources": source_hashes(),
           "pinned_at": _now(),
           "host": socket.gethostname()}
    _atomic_write(pin_path(root), json.dumps(rec, indent=1, default=str, sort_keys=True) + "\n")
    return rec


def verify_pin(root: Path, config_hash: str) -> dict:
    """Terminal error on any drift. Returns the pinned record, which the caller MUST use in place
    of anything re-read from disk at resume time."""
    p = pin_path(root)
    if not p.is_file():
        raise RuntimeError(f"no launch pin at {p}; refusing to resume an unpinned arm")
    pin = json.loads(p.read_text())
    if pin["config_hash"] != config_hash:
        raise RuntimeError(
            f"config drift: launch config_hash {pin['config_hash']} != current {config_hash}. "
            "Refusing to resume. Never rebuild a baseline to make a hash agree.")
    now = source_hashes()
    drift = {k: (pin["sources"].get(k), now.get(k)) for k in PINNED_SOURCES
             if pin["sources"].get(k) != now.get(k)}
    if drift:
        raise RuntimeError(f"harness source drift since launch: {sorted(drift)}. Refusing to resume.")
    return pin


# =================================================================================================
# 4. pair invalidation
# =================================================================================================
def invalidate_pair(runs_root: Path, pair_id: str, reason: str, detail: dict) -> Path:
    """Record that a matched pair is void and must be rerun under a new pair id."""
    p = Path(runs_root) / f"pair{pair_id}_INVALIDATED.json"
    _atomic_write(p, json.dumps(
        {"pair": pair_id, "reason": reason, "detail": detail, "at": _now(),
         "note": "Infrastructure failure, not a scientific outcome. Both arms of the pair are void."}, indent=1, default=str) + "\n")
    return p


# =================================================================================================
# 5. conversation checkpoint -- byte-identical by construction
# =================================================================================================
# Image parts are replaced by a reference to a content-addressed blob, so a checkpoint is small and
# a restore reproduces the EXACT bytes the model was sent. Nothing is ever re-rendered on restore.
BLOB_REF = "__blob__"


def blob_dir(root: Path) -> Path:
    return Path(root) / "private" / "ckpt_blobs"


def _put_blob(root: Path, data: str) -> str:
    h = sha256_bytes(data.encode())
    p = blob_dir(root) / f"{h}.b64"
    if not p.is_file():
        _atomic_write_bytes(p, data.encode())
    return h


def _get_blob(root: Path, h: str) -> str:
    p = blob_dir(root) / f"{h}.b64"
    data = p.read_bytes()
    if sha256_bytes(data) != h:
        raise RuntimeError(f"checkpoint blob corrupted: {h}")
    return data.decode()


def _externalize(root: Path, obj):
    """Replace large image payloads with blob references, recursively."""
    if isinstance(obj, dict):
        if obj.get("type") == "input_image" and isinstance(obj.get("image_url"), str):
            return {"type": "input_image", BLOB_REF: _put_blob(root, obj["image_url"])}
        return {k: _externalize(root, v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_externalize(root, v) for v in obj]
    return obj


def _internalize(root: Path, obj):
    if isinstance(obj, dict):
        if obj.get("type") == "input_image" and BLOB_REF in obj:
            return {"type": "input_image", "image_url": _get_blob(root, obj[BLOB_REF])}
        return {k: _internalize(root, v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_internalize(root, v) for v in obj]
    return obj


def checkpoint_path(root: Path) -> Path:
    return Path(root) / "private" / "checkpoint.json"


def save_checkpoint(traj, items: list, *, turn: int, shown_end: int) -> None:
    """Durable, atomic snapshot of everything needed to continue identically."""
    state = {
        "attempts": traj.attempts, "next_index": traj.next_index, "seq": traj.seq,
        "scored_run_ids": list(traj.scored_run_ids),
        "incumbent_run_id": traj.incumbent_run_id,
        "incumbent_commit": traj.incumbent_commit,
        "incumbent_visible_bpb": traj.incumbent_visible_bpb,
        "pending_run_id": traj.pending_run_id,
        "pending_commit": traj.pending_commit,
        "pending_description": traj.pending_description,
        "turn": turn, "shown_end": shown_end,
    }
    if traj.next_index != traj.attempts + 1:
        raise RuntimeError(
            f"counter desync before checkpoint: next_index={traj.next_index} attempts={traj.attempts}")
    payload = {"saved_at": _now(),
               "state": state, "items": _externalize(traj.root, items)}
    _atomic_write(checkpoint_path(traj.root), json.dumps(payload) + "\n")


def load_checkpoint(root: Path) -> dict | None:
    p = checkpoint_path(root)
    if not p.is_file():
        return None
    ck = json.loads(p.read_text())
    ck["items"] = _internalize(Path(root), ck["items"])
    return ck


def resolve_resume(root: Path, runs_root: Path, pair_id: str, *, wait_seconds: int = 0) -> dict:
    """The resume decision. Returns {'action': ...} and never re-draws a scored attempt."""
    root = Path(root)
    opens = open_intents(root)
    if not opens:
        ck = load_checkpoint(root)
        return {"action": "resume" if ck else "no_checkpoint", "open_intents": []}
    if len(opens) > 1:
        raise RuntimeError(f"{root.name}: {len(opens)} open intents; the loop can only have one")
    rec = opens[0]
    verdict = classify_open_intent(root, rec, wait_seconds=wait_seconds)
    if verdict == OPEN_RECOVERED:
        return {"action": "resume", "recovered_run_id": rec["run_id"], "open_intents": [rec]}
    if verdict == OPEN_ALIVE:
        return {"action": "wait", "run_id": rec["run_id"], "open_intents": [rec]}
    path = invalidate_pair(runs_root, pair_id, "infrastructure_interrupted",
                           {"arm": root.name, "run_id": rec["run_id"],
                            "attempt_index": rec.get("attempt_index"),
                            "started_at": rec.get("started_at"),
                            "explanation": ("A scored attempt began and was destroyed by an external "
                                            "failure before a valid result existed. Re-drawing it "
                                            "would be a second sample of a wall-clock-scored "
                                            "quantity, so the attempt is unrecoverable and the "
                                            "matched pair is void.")})
    return {"action": "invalidate_pair", "run_id": rec["run_id"], "record": str(path),
            "open_intents": [rec]}
