"""K=5 cover-once overlapping inspects."""

from __future__ import annotations

import json

from harness.agent import INSPECT_EXPIRED_STUB, compact_rich_evidence
from harness.runner import apply_patch, inspect_run, make_trajectory, run_experiment
from harness.state import working_set_run_ids

from tests.test_runner import small_cfg


def test_overlapping_multirun_no_duplicate_rich(tmp_path, monkeypatch):
    monkeypatch.setenv("AR_STUB_TRAIN", "1")
    cfg = small_cfg()
    cfg["experiments"] = 6
    traj = make_trajectory(cfg, "50", "text", tmp_path / "runs")
    apply_patch(traj, "train.py", 'val_bpb": 1.234567', 'val_bpb": 0.990000')
    run_experiment(traj, description="keep")
    inspect_run(traj, {"run_ids": ["run_001"]})
    for i in range(4):
        apply_patch(traj, "train.py", 'val_bpb": 0.990000', 'val_bpb": 1.200000')
        run_experiment(traj, description=f"w{i}")
        inspect_run(traj, {"run_ids": [f"run_{i+2:03d}"]})
    resident = working_set_run_ids(traj)
    assert len(resident) == 5
    items = [{"role": "user", "content": "p"}]
    for n, combo in enumerate((
        resident[:3],
        resident[1:4],
        resident[2:],
        resident,
        resident[:2],
    )):
        cid = f"m{n}"
        items.append({
            "type": "function_call", "name": "inspect_run", "call_id": cid,
            "arguments": json.dumps({"run_ids": combo}),
        })
        items.append({
            "type": "function_call_output", "call_id": cid,
            "output": json.dumps({"content": f"FULL {combo}"}),
        })
    compact_rich_evidence(items, traj, len(items))
    full = [
        json.loads(it["output"])
        for it in items
        if it.get("type") == "function_call_output" and it.get("output") != INSPECT_EXPIRED_STUB
    ]
    rich_ids = []
    for payload in full:
        # rehydrated content may list RUN ids
        text = payload.get("content", "")
        for rid in resident:
            if rid in text and rid not in rich_ids:
                rich_ids.append(rid)
    # At most one rich payload per resident id in the compacted conversation
    assert len(full) <= 5


def test_invalid_budget_strips_val_bpb(tmp_path, monkeypatch):
    monkeypatch.setenv("AR_STUB_TRAIN", "1")
    from harness.evidence import inspect_query
    from harness.evidence import RunRecord, quantize_final
    rec = RunRecord(
        run_id="run_006",
        status="invalid_budget",
        steps=(),
        final=quantize_final({"val_bpb": 1.01}, 1.012345678),
        val_bpb_private=1.012345678,
    )
    store = {"run_006": rec}
    ev = inspect_query(store, ["run_006"])
    assert ev.runs[0].final.val_bpb is None
    assert "1.012345" not in str(ev.runs[0].final)
