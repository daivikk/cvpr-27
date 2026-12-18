"""Evaluation-integrity guard with non-finite state. Parameters are compared by bit pattern, not
torch.equal (NaN != NaN), so an untouched diverged model is not reported as mutated."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "task" / "immutable"))
sys.path.insert(0, str(ROOT / "tests"))

import harness_rt as rt  # noqa: E402
from harness.runner import classify, service_score  # noqa: E402
from test_binning import run_scenario  # noqa: E402
from test_service import BLOCK, build_dataset  # noqa: E402

N_BINS = 128


class Tiny(torch.nn.Module):
    def __init__(self, dtype=torch.float32):
        super().__init__()
        self.w = torch.nn.Parameter(torch.arange(8, dtype=dtype))
        self.register_buffer("b", torch.ones(3, dtype=dtype))


# --- the comparison itself --------------------------------------------------------------

@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float64])
def test_finite_unchanged_state_is_not_a_mutation(dtype):
    m = Tiny(dtype)
    snap = rt._state_snapshot(m)
    assert rt._state_changes(m, snap) == []
    assert rt._nonfinite_tensors(snap) == []


def test_unchanged_state_containing_nan_and_inf_is_not_a_mutation():
    m = Tiny()
    with torch.no_grad():
        m.w[:] = float("nan")
        m.b[0] = float("-inf")
    snap = rt._state_snapshot(m)
    assert not torch.equal(m.w, snap["param:w"]), "torch.equal would call this a change"
    assert rt._state_changes(m, snap) == []
    assert rt._nonfinite_tensors(snap) == ["buffer:b", "param:w"]


def test_real_finite_parameter_mutation_is_detected():
    m = Tiny()
    snap = rt._state_snapshot(m)
    with torch.no_grad():
        m.w[3] += 1e-6
    assert rt._state_changes(m, snap) == ["param:w"]


def test_real_buffer_mutation_is_detected():
    m = Tiny()
    snap = rt._state_snapshot(m)
    m.b.add_(1.0)
    assert rt._state_changes(m, snap) == ["buffer:b"]


def test_finite_to_nonfinite_during_evaluation_is_detected():
    m = Tiny()
    snap = rt._state_snapshot(m)
    with torch.no_grad():
        m.w[0] = float("nan")
    assert rt._state_changes(m, snap) == ["param:w"]
    assert rt._nonfinite_tensors(rt._state_tensors(m)) == ["param:w"]


def test_bit_comparison_is_strictly_stronger_than_value_equality():
    m = Tiny()
    with torch.no_grad():
        m.w[0] = 0.0
    snap = rt._state_snapshot(m)
    with torch.no_grad():
        m.w[0] = -0.0   # value-equal, different bits
    assert torch.equal(m.w, snap["param:w"])
    assert rt._state_changes(m, snap) == ["param:w"]
    with torch.no_grad():
        m.w[0] = float("nan")
    snap = rt._state_snapshot(m)
    with torch.no_grad():
        m.w[0] = float("inf")   # one non-finite value replaced by another
    assert rt._state_changes(m, snap) == ["param:w"]


# --- end to end through the real runtime and task service ----------------------------------

@pytest.fixture
def data_dir(tmp_path):
    return build_dataset(tmp_path)


def _run(tmp_path, data_dir, name, env, expect_ok=True):
    return run_scenario(tmp_path / name, data_dir, token_budget=64 * BLOCK, extra_env=env,
                        expect_ok=expect_ok, return_all=True)


def test_diverged_model_is_recorded_as_nonfinite_not_as_mutation(tmp_path, data_dir):
    """Parameters go NaN during training, before the first probe. Evaluation does
    not touch them: no mutation, truthful non-finite record, never scored."""
    out = _run(tmp_path, data_dir, "diverged", {"FAKE_NAN_AFTER_STEP": "0"})
    svc = out["service"]
    assert out["trainer"].returncode == 0, out["trainer"].stderr[-2000:]
    assert svc["eval_state_mutations"] == []
    assert "model state changed" not in out["trainer"].stderr
    assert svc["nonfinite_state"] and svc["nonfinite_state"][0]["phase"] == "probe"
    assert "param:w" in svc["nonfinite_state"][0]["tensors"]
    assert {p["point"] for p in svc["probes"]} == set(range(1, 17)) and all(p["probe_loss"] is None for p in svc["probes"])
    assert service_score(svc) is None and svc["reason"] == "nonfinite_logits"
    assert classify(0, False, svc, tuple(range(N_BINS)), 64 * BLOCK) == "invalid_evaluation"


def test_legitimate_nonfinite_buffer_does_not_block_scoring(tmp_path, data_dir):
    """An -inf mask buffer that evaluation never modifies is not a mutation, and
    finite logits are scored normally."""
    out = _run(tmp_path, data_dir, "infbuf", {"FAKE_INF_BUFFER": "1"})
    svc = out["service"]
    assert svc["eval_state_mutations"] == []
    assert svc["nonfinite_state"] and svc["nonfinite_state"][0]["tensors"] == ["buffer:mask"]
    assert service_score(svc) is not None
    assert classify(0, False, svc, tuple(range(N_BINS)), 64 * BLOCK) == "completed"


def test_finite_to_nonfinite_mutation_during_evaluation_is_caught(tmp_path, data_dir):
    out = _run(tmp_path, data_dir, "nanmut", {"FAKE_MUTATE": "nan"}, expect_ok=False)
    svc = out["service"]
    assert out["trainer"].returncode != 0
    assert "model state changed during probe evaluation" in out["trainer"].stderr
    rec = svc["eval_state_mutations"][0]
    assert "param:w" in rec["changed"] and rec["became_nonfinite"] == ["param:w"]
    assert svc["nonfinite_state"] == [], "the state was finite before the pass"
    assert classify(out["trainer"].returncode, False, svc, tuple(range(N_BINS)), 64 * BLOCK) == "invalid_evaluation"


def test_nonfinite_logits_are_invalid_evaluation_not_mutation(tmp_path, data_dir):
    out = _run(tmp_path, data_dir, "nanlogits", {"FAKE_NAN_LOGITS": "1"})
    svc = out["service"]
    assert out["trainer"].returncode == 0, out["trainer"].stderr[-2000:]
    assert svc["eval_state_mutations"] == [] and svc["nonfinite_state"] == []
    assert svc["reason"] == "nonfinite_logits" and service_score(svc) is None
    assert classify(0, False, svc, tuple(range(N_BINS)), 64 * BLOCK) == "invalid_evaluation"


@pytest.mark.parametrize("mode,tensor", [("param", "param:w"), ("buffer", "buffer:seen")])
def test_real_finite_mutations_still_caught_end_to_end(tmp_path, data_dir, mode, tensor):
    out = _run(tmp_path, data_dir, f"mut_{mode}", {"FAKE_MUTATE": mode}, expect_ok=False)
    svc = out["service"]
    assert out["trainer"].returncode != 0
    assert tensor in svc["eval_state_mutations"][0]["changed"]
    assert svc["eval_state_mutations"][0]["became_nonfinite"] == []
