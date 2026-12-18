"""K=5 rich-evidence working set: cover-once compaction."""

from __future__ import annotations

import json

from harness.agent import INSPECT_EXPIRED_STUB, compact_rich_evidence, run_loop
from harness.evidence import VISION_STATUS
from harness.runner import make_trajectory
from harness.state import working_set_run_ids

from tests.test_runner import Call, Resp, Scripted, small_cfg, apply_patch


def _pair(cid: str, name: str, output, arguments=None):
    args = arguments if arguments is not None else json.dumps({"run_ids": ["run_000"]})
    if not isinstance(args, str):
        args = json.dumps(args)
    call = {"type": "function_call", "name": name, "call_id": cid, "arguments": args}
    out = {"type": "function_call_output", "call_id": cid, "output": output}
    return call, out


def test_cover_once_same_incumbent_inspected_many_times(tmp_path, monkeypatch):
    monkeypatch.setenv("AR_STUB_TRAIN", "1")
    cfg = small_cfg()
    traj = make_trajectory(cfg, "21", "text", tmp_path / "runs")
    items = [{"role": "user", "content": "p"}]
    for i in range(20):
        c, o = _pair(f"ins{i}", "inspect_run", json.dumps({"content": f"FULL-{i} TRAIN HISTORY run_000"}))
        items.extend([c, o])
    stats = compact_rich_evidence(items, traj, len(items))
    full = [
        it for it in items
        if it.get("type") == "function_call_output" and it.get("output") != INSPECT_EXPIRED_STUB
        and str(it.get("call_id", "")).startswith("ins")
    ]
    stub = [
        it for it in items
        if it.get("type") == "function_call_output" and it.get("output") == INSPECT_EXPIRED_STUB
    ]
    assert len(full) == 1
    assert len(stub) == 19
    assert stats["rich_run_ids"] == ["run_000"]


def test_loop_cover_once_text(tmp_path, monkeypatch):
    monkeypatch.setenv("AR_STUB_TRAIN", "1")
    cfg = small_cfg()
    cfg["max_agent_turns"] = 40
    traj = make_trajectory(cfg, "22", "text", tmp_path / "runs")
    steps = [Resp([Call("inspect_run", {"run_ids": ["run_000"]}, f"ins{i}")]) for i in range(6)]
    steps.append(Resp(text="stop"))
    client = Scripted(steps)
    run_loop(traj, "prompt", client)
    last = client.inputs[-1]
    inspect_outs = [
        it for it in last
        if isinstance(it, dict) and it.get("type") == "function_call_output"
        and str(it.get("call_id", "")).startswith("ins")
    ]
    full = [it for it in inspect_outs if it.get("output") != INSPECT_EXPIRED_STUB]
    stub = [it for it in inspect_outs if it.get("output") == INSPECT_EXPIRED_STUB]
    assert len(full) == 1
    assert len(stub) == 5
    events = [json.loads(line) for line in (traj.root / "events.jsonl").read_text().splitlines() if line]
    assert any(e["type"] == "context_state" for e in events)


def test_loop_cover_once_vision(tmp_path, monkeypatch):
    monkeypatch.setenv("AR_STUB_TRAIN", "1")
    cfg = small_cfg()
    cfg["max_agent_turns"] = 40
    traj = make_trajectory(cfg, "23", "vision", tmp_path / "runs")
    steps = [Resp([Call("inspect_run", {"run_ids": ["run_000"]}, f"ins{i}")]) for i in range(5)]
    steps.append(Resp(text="stop"))
    client = Scripted(steps)
    run_loop(traj, "prompt", client)
    last = client.inputs[-1]
    inspect_outs = [
        it for it in last
        if isinstance(it, dict) and it.get("type") == "function_call_output"
        and str(it.get("call_id", "")).startswith("ins")
    ]
    full = [it for it in inspect_outs if it.get("output") != INSPECT_EXPIRED_STUB]
    stub = [it for it in inspect_outs if it.get("output") == INSPECT_EXPIRED_STUB]
    assert len(full) == 1
    assert len(stub) == 4
    assert isinstance(full[0]["output"], list)
    assert any(p.get("text") == VISION_STATUS for p in full[0]["output"] if isinstance(p, dict))


def test_prune_does_not_drop_run_experiment_in_loop(tmp_path, monkeypatch):
    monkeypatch.setenv("AR_STUB_TRAIN", "1")
    cfg = small_cfg()
    cfg["experiments"] = 2
    cfg["max_agent_turns"] = 40
    traj = make_trajectory(cfg, "24", "text", tmp_path / "runs")
    apply_patch(traj, "train.py", 'val_bpb": 1.234567', 'val_bpb": 1.100000')
    client = Scripted([
        Resp([Call("run_experiment", {"description": "better"}, "e1")]),
        Resp([Call("inspect_run", {"run_ids": ["run_001"]}, "i1")]),
        Resp([Call("inspect_run", {"run_ids": ["run_000"]}, "i2")]),
        Resp(text="stop"),
    ])
    run_loop(traj, "prompt", client)
    last = client.inputs[-1]
    exp = next(
        it for it in last
        if isinstance(it, dict) and it.get("type") == "function_call_output" and it.get("call_id") == "e1"
    )
    assert json.loads(exp["output"])["run_id"] == "run_001"


def test_config_is_the_paper_setting():
    import yaml
    from harness.runner import HERE
    cfg = yaml.safe_load((HERE / "config.yaml").read_text())
    assert cfg["experiments"] == 25
    assert cfg["train_seconds"] == 300
    assert cfg["working_set_size"] == 5
    assert cfg["model"] == "gpt-5.6-sol"
    assert cfg["vision_renderer_version"] == 2


def test_working_set_text_vision_same_ids(tmp_path, monkeypatch):
    monkeypatch.setenv("AR_STUB_TRAIN", "1")
    cfg = small_cfg()
    t = make_trajectory(cfg, "25", "text", tmp_path / "runs")
    v = make_trajectory(cfg, "25", "vision", tmp_path / "runs")
    assert working_set_run_ids(t) == working_set_run_ids(v) == ["run_000"]
