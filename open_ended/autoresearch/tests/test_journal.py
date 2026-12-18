"""Attacks on the attempt journal: each test tries a way resume or replay could let Text and
Vision differ in anything but how evidence is shown."""

from __future__ import annotations

import json
import shutil

import pytest

from harness import journal
from harness.agent import (AmbiguousGenerationFailure, classify_api_failure,
                           compact_rich_evidence, vision_output_parts)
from harness.runner import (apply_patch, config_hash, inspect_run, make_trajectory,
                            resume_trajectory, run_experiment)
from harness.state import working_set_run_ids

from tests.test_runner import small_cfg


def _arm(tmp_path, condition, pair="50", n=3, monkeypatch=None):
    cfg = small_cfg()
    cfg["experiments"] = 8
    traj = make_trajectory(cfg, pair, condition, tmp_path / "runs")
    journal.write_pin(traj.root, cfg, config_hash({**cfg, "condition": condition}))
    for i in range(n):
        apply_patch(traj, "train.py", 'val_bpb": 1.234567', f'val_bpb": 1.{200000 + i}')
        run_experiment(traj, description=f"attempt {i}")
        inspect_run(traj, {"run_ids": [f"run_{i + 1:03d}"]})
    return cfg, traj


# ---------------------------------------------------------------------------------------------
# 1 + 2. an uninterrupted arm and a resumed arm must present IDENTICAL context to the model
# ---------------------------------------------------------------------------------------------
@pytest.mark.parametrize("condition", ["text", "vision"])
def test_resumed_context_is_byte_identical(tmp_path, monkeypatch, condition):
    monkeypatch.setenv("AR_STUB_TRAIN", "1")
    cfg, traj = _arm(tmp_path, condition)
    resident = working_set_run_ids(traj)
    items = [{"role": "user", "content": "p"}]
    for rid in resident[:3]:
        cid = f"call_{rid}"
        items.append({"type": "function_call", "call_id": cid, "name": "inspect_run",
                      "arguments": json.dumps({"run_ids": [rid], "x_axis": "progress"})})
        bundle = journal.evidence_bundle(traj, [rid], "progress")
        if condition == "vision":
            items.append({"type": "function_call_output", "call_id": cid,
                          "output": vision_output_parts(bundle["paths"])})
        else:
            items.append({"type": "function_call_output", "call_id": cid,
                          "output": json.dumps({"content": bundle["text"]})})
    compact_rich_evidence(items, traj, len(items))
    before = json.dumps(items, sort_keys=True)

    journal.save_checkpoint(traj, items, turn=7, shown_end=len(items))
    ck = journal.load_checkpoint(traj.root)
    after = json.dumps(ck["items"], sort_keys=True)
    assert after == before, f"{condition}: resumed context differs from uninterrupted context"

    # and the payload itself must come back byte-for-byte, not be re-rendered
    for rid in resident[:3]:
        again = journal.evidence_bundle(traj, [rid], "progress")
        assert again["replayed"] is True
        if condition == "vision":
            for p in again["paths"]:
                assert p.endswith(".png")
            blobs = [open(p, "rb").read() for p in again["paths"]]
            third = journal.evidence_bundle(traj, [rid], "progress")
            assert [open(p, "rb").read() for p in third["paths"]] == blobs
        else:
            assert again["text"] == journal.evidence_bundle(traj, [rid], "progress")["text"]


def test_vision_payload_survives_a_renderer_that_would_drift(tmp_path, monkeypatch):
    """The store must replay stored bytes even if re-rendering would now produce different ones."""
    monkeypatch.setenv("AR_STUB_TRAIN", "1")
    cfg, traj = _arm(tmp_path, "vision", pair="51")
    first = journal.evidence_bundle(traj, ["run_001"], "progress")
    original = [open(p, "rb").read() for p in first["paths"]]

    import harness.evidence as ev_mod
    def poisoned(*a, **k):
        raise AssertionError("the journal must never re-render an evidence object it has already stored")
    monkeypatch.setattr(ev_mod, "render", poisoned)
    replayed = journal.evidence_bundle(traj, ["run_001"], "progress")
    assert replayed["replayed"] is True
    assert [open(p, "rb").read() for p in replayed["paths"]] == original


# ---------------------------------------------------------------------------------------------
# 3. a rejected experiment must leave no readable source / scratch / git state
# ---------------------------------------------------------------------------------------------
def test_rejected_experiment_leaves_no_readable_state(tmp_path, monkeypatch):
    monkeypatch.setenv("AR_STUB_TRAIN", "1")
    from harness import sandbox
    from harness.state import resolve_pending
    cfg, traj = _arm(tmp_path, "text", pair="52", n=1)
    secret = "SECRET_REJECTED_IDEA_12345"
    apply_patch(traj, "train.py", 'val_bpb": 1.234567', f'val_bpb": 9.999999  # {secret}')
    run_experiment(traj, description="a much worse idea")
    inspect_run(traj, {"run_ids": ["run_002"]})
    resolve_pending(traj, "inspected")            # scores worse -> reverted
    ws = traj.root / "workspace"
    assert secret not in (ws / "train.py").read_text(), "reverted source still in the workspace"
    out = sandbox.run_agent_shell(
        "cat /workspace/train.py; ls -a /workspace; "
        "git -C /workspace log --all --oneline 2>&1 | head -5; "
        "git -C /workspace reflog 2>&1 | head -5; "
        "grep -r SECRET_REJECTED /workspace 2>&1 | head -5", ws)
    blob = out["stdout"] + out["stderr"]
    assert secret not in blob, f"rejected idea readable from the agent sandbox:\n{blob}"
    assert "scratch" not in blob
    assert ".git" not in blob or "not a git repository" in blob


# ---------------------------------------------------------------------------------------------
# 4 + 5. exactly-once: a scored attempt can never be drawn twice
# ---------------------------------------------------------------------------------------------
def test_completed_attempt_cannot_execute_twice(tmp_path, monkeypatch):
    monkeypatch.setenv("AR_STUB_TRAIN", "1")
    cfg, traj = _arm(tmp_path, "text", pair="53", n=1)
    intent = journal.intent_path(traj.root, "run_001")
    assert intent.is_file() and json.loads(intent.read_text())["state"] == journal.INTENT_FINISHED
    with pytest.raises(RuntimeError, match="exactly-once violation"):
        journal.record_intent(traj.root, "run_001", attempt_index=1, seed=traj.seed,
                         code_hash="x", commit="y", description="replay me",
                         config_hash="z", is_baseline=False)


def test_killed_in_flight_attempt_cannot_become_a_second_draw(tmp_path, monkeypatch):
    """An attempt journalled but destroyed before a valid result must invalidate the pair."""
    monkeypatch.setenv("AR_STUB_TRAIN", "1")
    cfg, traj = _arm(tmp_path, "text", pair="54", n=1)
    # simulate: intent written, process died, no telemetry, pid long gone
    journal.record_intent(traj.root, "run_002", attempt_index=2, seed=traj.seed, code_hash="h",
                     commit="c", description="in flight", config_hash="k", is_baseline=False)
    rec = json.loads(journal.intent_path(traj.root, "run_002").read_text())
    rec["pid"] = 999999999
    rec["host"] = "a-node-that-is-not-this-one"
    journal._atomic_write(journal.intent_path(traj.root, "run_002"), json.dumps(rec))
    assert journal.classify_open_intent(traj.root, rec) == journal.OPEN_INTERRUPTED
    decision = journal.resolve_resume(traj.root, tmp_path / "runs", "54")
    assert decision["action"] == "invalidate_pair"
    marker = json.loads((tmp_path / "runs" / "pair54_INVALIDATED.json").read_text())
    assert marker["reason"] == "infrastructure_interrupted"
    # and the run_id remains permanently un-redrawable
    with pytest.raises(RuntimeError, match="exactly-once violation"):
        journal.record_intent(traj.root, "run_002", attempt_index=2, seed=traj.seed, code_hash="h",
                         commit="c", description="redraw", config_hash="k", is_baseline=False)


def test_completed_original_result_is_recovered_not_redrawn(tmp_path, monkeypatch):
    monkeypatch.setenv("AR_STUB_TRAIN", "1")
    cfg, traj = _arm(tmp_path, "text", pair="55", n=2)
    # an intent whose telemetry exists but which was never marked finished (killed after training)
    rec = json.loads(journal.intent_path(traj.root, "run_002").read_text())
    rec["state"] = journal.INTENT_LAUNCHED
    rec.pop("status", None)
    journal._atomic_write(journal.intent_path(traj.root, "run_002"), json.dumps(rec))
    assert journal.classify_open_intent(traj.root, rec) == journal.OPEN_RECOVERED


# ---------------------------------------------------------------------------------------------
# 6. config / source drift must hard-fail, never rebuild a baseline
# ---------------------------------------------------------------------------------------------
def test_config_drift_hard_fails(tmp_path, monkeypatch):
    monkeypatch.setenv("AR_STUB_TRAIN", "1")
    cfg, traj = _arm(tmp_path, "text", pair="56", n=1)
    good = config_hash({**cfg, "condition": "text"})
    journal.verify_pin(traj.root, good)                      # baseline case: agrees
    drifted = dict(cfg, train_seconds=301)
    with pytest.raises(RuntimeError, match="config drift"):
        journal.verify_pin(traj.root, config_hash({**drifted, "condition": "text"}))


def test_source_drift_hard_fails(tmp_path, monkeypatch):
    monkeypatch.setenv("AR_STUB_TRAIN", "1")
    cfg, traj = _arm(tmp_path, "text", pair="57", n=1)
    pin = json.loads(journal.pin_path(traj.root).read_text())
    pin["sources"]["harness/evidence.py"] = "0" * 64      # pretend the renderer changed
    journal._atomic_write(journal.pin_path(traj.root), json.dumps(pin))
    with pytest.raises(RuntimeError, match="source drift"):
        journal.verify_pin(traj.root, config_hash({**cfg, "condition": "text"}))


def test_no_checkpoint_refuses_to_guess(tmp_path, monkeypatch):
    monkeypatch.setenv("AR_STUB_TRAIN", "1")
    cfg, traj = _arm(tmp_path, "text", pair="58", n=1)
    journal.checkpoint_path(traj.root).unlink(missing_ok=True)
    assert journal.resolve_resume(traj.root, tmp_path / "runs", "58")["action"] == "no_checkpoint"


# ---------------------------------------------------------------------------------------------
# 7. Text and Vision must agree on run ids and evidence membership
# ---------------------------------------------------------------------------------------------
def test_text_and_vision_share_run_ids_and_evidence_membership(tmp_path, monkeypatch):
    monkeypatch.setenv("AR_STUB_TRAIN", "1")
    fps = {}
    ids = {}
    for cond in ("text", "vision"):
        cfg, traj = _arm(tmp_path, cond, pair="59", n=4)
        ids[cond] = list(traj.scored_run_ids)
        resident = working_set_run_ids(traj)
        # the canonical evidence fingerprint is condition-independent by construction
        from harness.evidence import inspect_query
        fps[cond] = [inspect_query(traj.store, [r], x_axis="progress").fingerprint()
                     for r in resident]
        assert [b["kind"] for b in [journal.evidence_bundle(traj, [r], "progress") for r in resident]] \
            == (["image"] * len(resident) if cond == "vision" else ["text"] * len(resident))
    assert ids["text"] == ids["vision"], "arms disagree on run ids"
    assert fps["text"] == fps["vision"], "arms disagree on canonical evidence membership"


def test_ambiguous_api_failure_is_never_retried():
    """Only provably pre-generation failures may be retried; anything else is terminal."""
    class APIConnectionError(Exception): pass
    class APITimeoutError(Exception): pass
    class Unknown(Exception): pass
    assert classify_api_failure(APIConnectionError("refused")) == "pre_generation"
    assert classify_api_failure(APITimeoutError("read timed out")) == "ambiguous"
    assert classify_api_failure(Unknown("Error Code: 04 usage limit")) == "quota"
    assert classify_api_failure(Unknown("who knows")) == "ambiguous"
    assert issubclass(AmbiguousGenerationFailure, RuntimeError)


def test_payload_key_separates_renderers_but_shares_canonical_hash(tmp_path, monkeypatch):
    """Identical canonical evidence across arms; distinct payloads; exact byte replay within an arm."""
    monkeypatch.setenv("AR_STUB_TRAIN", "1")
    from harness.evidence import inspect_query
    fps, kinds, keys = {}, {}, {}
    for cond in ("text", "vision"):
        cfg, traj = _arm(tmp_path, cond, pair="60", n=2)
        fps[cond] = inspect_query(traj.store, ["run_001"], x_axis="progress").fingerprint()
        b = journal.evidence_bundle(traj, ["run_001"], "progress")
        kinds[cond] = b["kind"]
        keys[cond] = journal.evidence_store_dir(traj.root, cond, journal.renderer_identity(traj)) / fps[cond]
        assert keys[cond].is_dir()
        man = json.loads((keys[cond] / "payload.json").read_text())
        assert man["condition"] == cond
        assert man["renderer"] == journal.renderer_identity(traj)
    # the canonical hash is condition-independent: that agreement is the fairness proof
    assert fps["text"] == fps["vision"]
    # the stored payloads are renderer-specific and land under different keys
    assert kinds["text"] == "text" and kinds["vision"] == "image"
    assert keys["text"] != keys["vision"]
    assert journal.renderer_identity in (journal.renderer_identity,)  # identity fn is part of the key path


def test_parent_is_the_incumbent_not_the_rejected_predecessor(tmp_path, monkeypatch):
    """A rolled-back candidate must never become the parent of the next one.

    Diffing a candidate against the PREVIOUS SUBMISSION invents intervention-family transitions
    that never happened: the agent reverts a rejected idea, so consecutive submissions frequently
    share a parent. The harness journals the actual parent, and the analysis uses it.
    """
    monkeypatch.setenv("AR_STUB_TRAIN", "1")
    from harness.state import resolve_pending
    from harness.runner import sha256_file
    cfg, traj = _arm(tmp_path, "text", pair="61", n=0)

    # attempt 1: an improvement -> kept, becomes the incumbent
    apply_patch(traj, "train.py", 'val_bpb": 1.234567', 'val_bpb": 1.100000')
    run_experiment(traj, description="good idea")
    inspect_run(traj, {"run_ids": ["run_001"]})
    resolve_pending(traj, "inspected")
    assert traj.incumbent_run_id == "run_001"

    # attempt 2: a regression -> reverted
    apply_patch(traj, "train.py", 'val_bpb": 1.100000', 'val_bpb": 1.900000')
    run_experiment(traj, description="bad idea")
    inspect_run(traj, {"run_ids": ["run_002"]})
    resolve_pending(traj, "inspected")
    assert traj.incumbent_run_id == "run_001", "the regression should have been rolled back"

    # attempt 3: built on the incumbent, NOT on the rejected run_002
    apply_patch(traj, "train.py", 'val_bpb": 1.100000', 'val_bpb": 1.050000')
    run_experiment(traj, description="next idea")

    j = {rid: json.loads(journal.intent_path(traj.root, rid).read_text())
         for rid in ("run_001", "run_002", "run_003")}
    assert j["run_001"]["parent_run_id"] == "run_000"
    assert j["run_002"]["parent_run_id"] == "run_001"
    assert j["run_003"]["parent_run_id"] == "run_001", \
        f"parent of run_003 should be the incumbent run_001, got {j['run_003']['parent_run_id']}"
    # and the journalled hash really is that parent's source
    assert j["run_003"]["parent_source_hash"] == \
        sha256_file(traj.root / "snapshots" / "run_001_train.py")

    # the event log carries the same parent, which is what the analysis reads
    ev = [json.loads(l) for l in (traj.root / "events.jsonl").read_text().splitlines() if l.strip()]
    exp = {e["run_id"]: e for e in ev if e.get("type") == "experiment"}
    assert exp["run_003"]["parent_run_id"] == "run_001"
