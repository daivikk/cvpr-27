"""The held-out evaluation, run end to end with evaluate.py on a stub-trained arm."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

from harness.runner import apply_patch, inspect_run, make_trajectory, run_experiment, sha256_file
from harness.state import resolve_pending

from tests.test_runner import small_cfg

HERE = Path(__file__).resolve().parent.parent


def _arm_with_selection(tmp_path, monkeypatch, pair="70"):
    """A finished arm with a real selected best_train.py and a manifest."""
    monkeypatch.setenv("AR_STUB_TRAIN", "1")
    cfg = small_cfg()
    cfg["experiments"] = 4
    traj = make_trajectory(cfg, pair, "text", tmp_path / "runs")
    apply_patch(traj, "train.py", 'val_bpb": 1.234567', 'val_bpb": 1.100000')
    run_experiment(traj, description="an improvement")
    inspect_run(traj, {"run_ids": ["run_001"]})
    resolve_pending(traj, "inspected")
    import run as run_mod
    run_mod.write_manifest(traj, cfg)
    return cfg, traj


def _evaluate(run_dir, *extra, expect_fail=False):
    cmd = [sys.executable, str(HERE / "evaluate.py"), "--run", str(run_dir), *extra]
    env = {**__import__("os").environ, "AR_STUB_TRAIN": "1"}
    p = subprocess.run(cmd, capture_output=True, text=True, cwd=HERE, env=env)
    if not expect_fail:
        assert p.returncode == 0, f"evaluate.py failed:\n{p.stdout}\n{p.stderr}"
    return p


def test_heldout_runs_end_to_end_and_defaults_to_the_frozen_seeds(tmp_path, monkeypatch):
    cfg, traj = _arm_with_selection(tmp_path, monkeypatch)
    p = _evaluate(traj.root)                       # NO --seeds: must use the frozen sealed set
    out = json.loads((traj.root / "heldout" / "best.json").read_text())
    import yaml
    frozen = [int(x) for x in yaml.safe_load((HERE / "config.yaml").read_text())["heldout_seeds"]]
    assert out["seeds"] == frozen, f"held-out did not use the frozen seed set: {out['seeds']}"
    assert [r["seed"] for r in out["results"]] == frozen
    assert all(r["status"] == "completed" for r in out["results"]), out["results"]
    assert all(r["val_bpb"] is not None for r in out["results"])
    # audit trail: the artifact hash is recorded and matches the file actually evaluated
    assert out["sources_hash"] == sha256_file(traj.root / "best_train.py")
    assert all(r["code_hash"] == out["sources_hash"] for r in out["results"])
    assert "verified against manifest" in p.stdout


def test_heldout_refuses_an_artifact_that_does_not_match_the_manifest(tmp_path, monkeypatch):
    """The gate that stops a silently-edited or wrong program being scored."""
    cfg, traj = _arm_with_selection(tmp_path, monkeypatch, pair="71")
    tampered = (traj.root / "best_train.py").read_text() + "\n# edited after selection\n"
    (traj.root / "best_train.py").write_text(tampered)
    p = _evaluate(traj.root, expect_fail=True)
    assert p.returncode != 0
    assert "refusing to evaluate" in (p.stdout + p.stderr)


def test_heldout_refuses_without_a_manifest(tmp_path, monkeypatch):
    cfg, traj = _arm_with_selection(tmp_path, monkeypatch, pair="72")
    (traj.root / "manifest.json").unlink()
    p = _evaluate(traj.root, expect_fail=True)
    assert p.returncode != 0 and "refusing to evaluate" in (p.stdout + p.stderr)


def test_heldout_seeds_cannot_overlap_the_research_range(tmp_path, monkeypatch):
    cfg, traj = _arm_with_selection(tmp_path, monkeypatch, pair="73")
    p = _evaluate(traj.root, "--seeds", "42", "43", expect_fail=True)
    assert p.returncode != 0
    assert "overlap the research seed range" in (p.stdout + p.stderr)


def test_heldout_uses_the_same_fixed_contract_for_every_program(tmp_path, monkeypatch):
    cfg, traj = _arm_with_selection(tmp_path, monkeypatch, pair="74")
    _evaluate(traj.root)
    out = json.loads((traj.root / "heldout" / "best.json").read_text())
    import yaml
    cfgf = yaml.safe_load((HERE / "config.yaml").read_text())
    assert out["train_seconds"] == cfgf["train_seconds"], "held-out must use the frozen budget"
    # raw per-seed artifacts preserved for the audit trail
    for s in out["seeds"]:
        assert (traj.root / "heldout" / f"seed_{s}.val.json").is_file()
        assert (traj.root / "heldout" / f"seed_{s}.log").is_file()
