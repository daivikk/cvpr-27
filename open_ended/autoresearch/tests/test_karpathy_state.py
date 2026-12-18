"""Incumbent, results ledger and the pending-inspection lock."""

from __future__ import annotations

import json
import subprocess

import pytest

from harness.state import git_dir_for


def _g(ws):
    """The repository lives outside the agent-visible workspace."""
    return ["git", f"--git-dir={git_dir_for(ws)}", f"--work-tree={ws}"]


from harness.agent import dispatch, run_loop
from harness.evidence import inspect_query
from harness.runner import apply_patch, finish, inspect_run, make_trajectory, run_experiment, sha256_file
from harness.state import TSV_HEADER, visible_bpb, visible_bpb_float, working_set_run_ids

from tests.test_runner import Call, Resp, Scripted, small_cfg


def _tsv(traj):
    return (traj.root / "workspace" / "results.tsv").read_text()


def test_baseline_is_incumbent(tmp_path, monkeypatch):
    monkeypatch.setenv("AR_STUB_TRAIN", "1")
    traj = make_trajectory(small_cfg(), "30", "text", tmp_path / "runs")
    assert traj.incumbent_run_id == "run_000"
    assert traj.pending_run_id is None
    assert sha256_file(traj.root / "best_train.py") == sha256_file(traj.root / "workspace" / "train.py")
    lines = _tsv(traj).splitlines()
    assert lines[0] == TSV_HEADER
    assert lines[1].split("\t")[3] == "keep"
    assert "baseline" in lines[1]


def test_strictly_better_advances_incumbent(tmp_path, monkeypatch):
    monkeypatch.setenv("AR_STUB_TRAIN", "1")
    traj = make_trajectory(small_cfg(), "31", "text", tmp_path / "runs")
    apply_patch(traj, "train.py", 'val_bpb": 1.234567', 'val_bpb": 0.990000')
    run_experiment(traj, description="cut val_bpb")
    assert traj.pending_run_id == "run_001"
    inspect_run(traj, {"run_ids": ["run_001"]})
    assert traj.pending_run_id is None
    assert traj.incumbent_run_id == "run_001"
    assert sha256_file(traj.root / "best_train.py") == sha256_file(traj.root / "snapshots" / "run_001_train.py")
    assert "keep" in _tsv(traj).splitlines()[-1]


def test_worse_and_equal_visible_discard(tmp_path, monkeypatch):
    monkeypatch.setenv("AR_STUB_TRAIN", "1")
    traj = make_trajectory(small_cfg(), "32", "text", tmp_path / "runs")
    baseline = sha256_file(traj.root / "best_train.py")
    apply_patch(traj, "train.py", 'val_bpb": 1.234567', 'val_bpb": 1.234567')
    run_experiment(traj, description="equal displayed")
    inspect_run(traj, {"run_ids": ["run_001"]})
    assert traj.incumbent_run_id == "run_000"
    assert sha256_file(traj.root / "best_train.py") == baseline
    assert _tsv(traj).splitlines()[-1].split("\t")[3] == "discard"


def test_hidden_precision_cannot_keep(tmp_path, monkeypatch):
    monkeypatch.setenv("AR_STUB_TRAIN", "1")
    assert visible_bpb(1.0800004) == visible_bpb(1.0799996) == "1.080000"
    assert visible_bpb_float(1.0800004) == visible_bpb_float(1.0799996)


def test_crash_and_invalid_restore(tmp_path, monkeypatch):
    monkeypatch.setenv("AR_STUB_TRAIN", "1")
    traj = make_trajectory(small_cfg(), "33", "text", tmp_path / "runs")
    baseline = sha256_file(traj.root / "best_train.py")
    (traj.root / "workspace" / "train.py").write_text("raise RuntimeError('boom')\n")
    out = run_experiment(traj, description="crash")
    assert out["status"] == "failed"
    inspect_run(traj, {"run_ids": ["run_001"]})
    assert traj.incumbent_run_id == "run_000"
    assert sha256_file(traj.root / "best_train.py") == baseline
    assert _tsv(traj).splitlines()[-1].split("\t")[3] == "crash"
    ev = inspect_query(traj.store, ["run_001"])
    assert ev.runs[0].final.val_bpb is None
    assert ev.runs[0].steps == ()


def test_next_experiment_starts_from_incumbent(tmp_path, monkeypatch):
    monkeypatch.setenv("AR_STUB_TRAIN", "1")
    traj = make_trajectory(small_cfg(), "34", "text", tmp_path / "runs")
    apply_patch(traj, "train.py", 'val_bpb": 1.234567', 'val_bpb": 1.900000')
    run_experiment(traj, description="worse")
    inspect_run(traj, {"run_ids": ["run_001"]})
    body = (traj.root / "workspace" / "train.py").read_text()
    assert "1.234567" in body
    assert "1.900000" not in body


def test_pending_lock_only_inspect(tmp_path, monkeypatch):
    monkeypatch.setenv("AR_STUB_TRAIN", "1")
    traj = make_trajectory(small_cfg(), "35", "text", tmp_path / "runs")
    apply_patch(traj, "train.py", 'val_bpb": 1.234567', 'val_bpb": 1.100000')
    run_experiment(traj, description="pending")
    assert "inspect pending" in dispatch(traj, "shell", {"command": "echo hi"})["error"]
    assert "inspect pending" in dispatch(traj, "apply_patch", {
        "path": "train.py", "old_str": "a", "new_str": "b",
    })["error"]
    assert "inspect pending" in dispatch(traj, "run_experiment", {"description": "no"})["error"]
    ok = dispatch(traj, "inspect_run", {"run_ids": ["run_001"]})
    assert "error" not in ok
    assert traj.pending_run_id is None


def test_uninspected_at_finish_cannot_become_best(tmp_path, monkeypatch):
    monkeypatch.setenv("AR_STUB_TRAIN", "1")
    traj = make_trajectory(small_cfg(), "36", "text", tmp_path / "runs")
    baseline = sha256_file(traj.root / "best_train.py")
    apply_patch(traj, "train.py", 'val_bpb": 1.234567', 'val_bpb": 0.500000')
    run_experiment(traj, description="never inspected")
    finish(traj)
    assert traj.incumbent_run_id == "run_000"
    assert sha256_file(traj.root / "best_train.py") == baseline
    events = [json.loads(l) for l in (traj.root / "events.jsonl").read_text().splitlines() if l]
    res = [e for e in events if e["type"] == "resolution"]
    assert res and res[-1]["resolution_reason"] == "uninspected_at_finish"


def test_failed_inspect_does_not_resolve(tmp_path, monkeypatch):
    monkeypatch.setenv("AR_STUB_TRAIN", "1")
    traj = make_trajectory(small_cfg(), "37", "text", tmp_path / "runs")
    apply_patch(traj, "train.py", 'val_bpb": 1.234567', 'val_bpb": 1.100000')
    run_experiment(traj, description="pending")
    before = _tsv(traj)
    inc = traj.incumbent_run_id
    code = (traj.root / "workspace" / "train.py").read_text()
    # Pending ID is in the query; unknown sibling fails the transaction before evidence.
    bad = dispatch(traj, "inspect_run", {"run_ids": ["run_001", "run_999"]})
    assert "error" in bad
    assert traj.pending_run_id == "run_001"
    assert traj.incumbent_run_id == inc
    assert _tsv(traj) == before
    assert (traj.root / "workspace" / "train.py").read_text() == code


def test_failed_render_does_not_resolve(tmp_path, monkeypatch):
    monkeypatch.setenv("AR_STUB_TRAIN", "1")
    traj = make_trajectory(small_cfg(), "43", "text", tmp_path / "runs")
    apply_patch(traj, "train.py", 'val_bpb": 1.234567', 'val_bpb": 1.100000')
    run_experiment(traj, description="pending")
    before = _tsv(traj)
    inc = traj.incumbent_run_id
    code = (traj.root / "workspace" / "train.py").read_text()

    def boom(*_a, **_k):
        raise RuntimeError("png write failed")

    monkeypatch.setattr("harness.runner.render", boom)
    out = dispatch(traj, "inspect_run", {"run_ids": ["run_001"]})
    assert "error" in out
    assert traj.pending_run_id == "run_001"
    assert traj.incumbent_run_id == inc
    assert _tsv(traj) == before
    assert (traj.root / "workspace" / "train.py").read_text() == code


@pytest.mark.parametrize("condition", ["text", "vision"])
def test_six_run_ids_rejected(tmp_path, monkeypatch, condition):
    monkeypatch.setenv("AR_STUB_TRAIN", "1")
    pair = "38" if condition == "text" else "44"
    traj = make_trajectory(small_cfg(), pair, condition, tmp_path / "runs")
    apply_patch(traj, "train.py", 'val_bpb": 1.234567', 'val_bpb": 1.100000')
    run_experiment(traj, description="pending")
    ws_before = working_set_run_ids(traj)
    events_before = (traj.root / "events.jsonl").read_text()
    ids = ["run_000", "run_001", "run_002", "run_003", "run_004", "run_005"]
    out = dispatch(traj, "inspect_run", {"run_ids": ids})
    assert "at most 5" in out["error"]
    assert traj.pending_run_id == "run_001"
    assert working_set_run_ids(traj) == ws_before
    assert (traj.root / "events.jsonl").read_text() == events_before


def test_tsv_and_snapshot_recoverable(tmp_path, monkeypatch):
    monkeypatch.setenv("AR_STUB_TRAIN", "1")
    traj = make_trajectory(small_cfg(), "39", "text", tmp_path / "runs")
    apply_patch(traj, "train.py", 'val_bpb": 1.234567', 'val_bpb": 1.900000')
    run_experiment(traj, description="worse candidate")
    inspect_run(traj, {"run_ids": ["run_001"]})
    row = _tsv(traj).splitlines()[-1].split("\t")
    assert row[3] == "discard"
    snap = traj.root / "snapshots" / "run_001_train.py"
    assert snap.is_file()
    assert "1.900000" in snap.read_text()
    ws = traj.root / "workspace"
    tracked = subprocess.check_output(_g(ws) + ["ls-files", "results.tsv"], text=True).strip()
    assert tracked == ""
    private = (traj.root / "private" / "results.tsv").read_text()
    assert private == (ws / "results.tsv").read_text()
    blob = subprocess.check_output(_g(ws) + ["show", f"{row[0]}:train.py"], text=True)
    assert "1.900000" in blob
    subprocess.run(_g(ws) + ["reset", "--hard"], check=True, capture_output=True)
    assert (ws / "results.tsv").is_file()
    assert private == (ws / "results.tsv").read_text()
    blob2 = subprocess.check_output(_g(ws) + ["show", f"{row[0]}:train.py"], text=True)
    assert blob2 == blob


def test_resolution_not_in_tool_result(tmp_path, monkeypatch):
    monkeypatch.setenv("AR_STUB_TRAIN", "1")
    cfg = small_cfg()
    traj = make_trajectory(cfg, "40", "text", tmp_path / "runs")
    apply_patch(traj, "train.py", 'val_bpb": 1.234567', 'val_bpb": 1.100000')
    client = Scripted([
        Resp([Call("run_experiment", {"description": "better"}, "e1")]),
        Resp([Call("inspect_run", {"run_ids": ["run_001"]}, "i1")]),
        Resp(text="stop"),
    ])
    run_loop(traj, "p", client)
    last = client.inputs[-1]
    for it in last:
        blob = json.dumps(it)
        assert "resolution" not in blob or it.get("type") != "function_call_output"
    events = [json.loads(l) for l in (traj.root / "events.jsonl").read_text().splitlines() if l]
    assert any(e["type"] == "resolution" for e in events)


def test_results_tsv_readonly_in_sandbox(tmp_path, monkeypatch):
    monkeypatch.setenv("AR_STUB_TRAIN", "1")
    from harness import sandbox
    traj = make_trajectory(small_cfg(), "42", "text", tmp_path / "runs")
    before = _tsv(traj)
    ws = traj.root / "workspace"
    out = sandbox.run_agent_shell(
        "rm -f results.tsv; echo hacked > results.tsv; echo also >> results.tsv",
        ws,
    )
    after = (ws / "results.tsv").read_text()
    assert after == before
    assert "hacked" not in after
    assert (traj.root / "private" / "results.tsv").read_text() == before
    assert out["exit_code"] != 0


def test_working_set_sticky_incumbent(tmp_path, monkeypatch):
    monkeypatch.setenv("AR_STUB_TRAIN", "1")
    cfg = small_cfg()
    cfg["experiments"] = 6
    traj = make_trajectory(cfg, "41", "text", tmp_path / "runs")
    apply_patch(traj, "train.py", 'val_bpb": 1.234567', 'val_bpb": 0.990000')
    run_experiment(traj, description="best")
    inspect_run(traj, {"run_ids": ["run_001"]})
    assert traj.incumbent_run_id == "run_001"
    for i in range(4):
        apply_patch(traj, "train.py", 'val_bpb": 0.990000', 'val_bpb": 1.111111')
        run_experiment(traj, description=f"worse {i}")
        inspect_run(traj, {"run_ids": [f"run_{i+2:03d}"]})
    ids = working_set_run_ids(traj)
    assert ids[0] == "run_001"
    assert len(ids) == 5
    assert "run_000" not in ids
