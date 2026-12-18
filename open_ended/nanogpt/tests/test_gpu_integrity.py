"""Live GPU check of the evaluation-integrity guard, through the real two-container
scored run: a torch.compile'd model on CUDA with bf16 autocast (parameter names
carry the _orig_mod prefix).

  diverged     parameters become NaN during training -> nonfinite_state recorded,
               no mutation, invalid_evaluation
  nan_in_eval  a finite parameter is set to NaN inside an evaluation pass ->
               mutation caught, became_nonfinite named, invalid_evaluation
  control      unmodified model -> completed

Skipped without a GPU, Apptainer or NANOGPT_TEST_DATA.
"""

from __future__ import annotations

import json
import os
import shutil
import sys
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from harness import runner, sandbox  # noqa: E402
from harness.evidence import N_BINS  # noqa: E402

SMOKE_DATA = Path(os.environ.get("NANOGPT_TEST_DATA", "/nonexistent"))
BASE = ROOT / "tests" / "fixtures" / "tiny_baseline"
BUDGET = 16384

def _gpu_allocated() -> bool:
    # /dev/nvidia0 exists on GPU nodes even without an allocated GPU (CPU jobs), so
    # require a device the scheduler actually granted.
    import os
    return sandbox.gpu_available() and bool(os.environ.get("CUDA_VISIBLE_DEVICES", "").strip())


pytestmark = [
    pytest.mark.skipif(not Path(sandbox.APPTAINER).exists(), reason="apptainer not installed"),
    pytest.mark.skipif(not _gpu_allocated(), reason="no allocated GPU"),
    pytest.mark.skipif(not (SMOKE_DATA / "meta.json").exists(), reason="set NANOGPT_TEST_DATA to a tiny prepared dataset"),
]

DIVERGE = """    optimizer.step()
    if step == 1:
        with torch.no_grad():
            for _p in model.parameters():
                _p.fill_(float("nan"))
"""
EVAL_NAN = """clock = harness_rt.TrainingClock(model)
_raw = getattr(model, "_orig_mod", model)
def _poison(module, args):
    if not module.training:
        with torch.no_grad():
            next(module.parameters()).view(-1)[0] = float("nan")
_raw.register_forward_pre_hook(_poison)
"""


@pytest.fixture(scope="module", autouse=True)
def pinned():
    sandbox.configure(yaml.safe_load((ROOT / "config.yaml").read_text()))


def _scored(tmp_path, name, transform):
    exec_dir, out_dir = tmp_path / name / "exec", tmp_path / name / "out"
    exec_dir.mkdir(parents=True)
    body = (BASE / "train.py").read_text().replace("compile_model = False", "compile_model = True")
    body = transform(body)
    (exec_dir / "train.py").write_text(body)
    shutil.copy2(BASE / "model.py", exec_dir / "model.py")
    for n in runner.IMMUTABLE_FILES:
        shutil.copy2(runner.IMMUTABLE_DIR / n, exec_dir / n)
    env = runner.run_env({"token_budget": BUDGET, "n_probe": 4, "n_research": 8, "n_heldout": 8,
                          "seq_multiple": 1}, 7)
    res = sandbox.run_scored(exec_dir, out_dir, SMOKE_DATA, env, no_progress_seconds=1200,
                             train_log=tmp_path / name / "train.log", service_log=tmp_path / name / "svc.log",
                             gpu=True)
    svc = json.loads((out_dir / "service.json").read_text())
    status = runner.classify(res.train_rc, res.hung, svc, tuple(range(N_BINS)), BUDGET)
    return res, svc, status, (tmp_path / name / "train.log").read_text()


def test_gpu_diverged_compiled_model_is_nonfinite_not_mutation(tmp_path):
    res, svc, status, log = _scored(tmp_path, "diverged", lambda b: b.replace("    optimizer.step()\n", DIVERGE, 1))
    assert "optimizer.step()\n    if step == 1" in (tmp_path / "diverged" / "exec" / "train.py").read_text()
    assert svc["eval_state_mutations"] == [], svc["eval_state_mutations"]
    assert "model state changed" not in log
    assert svc["nonfinite_state"], "divergence must be recorded truthfully"
    assert any(t.startswith("param:_orig_mod.") for t in svc["nonfinite_state"][0]["tensors"])
    assert svc["research_val_loss"] is None and svc["reason"] == "nonfinite_logits"
    assert status == "invalid_evaluation"


def test_gpu_finite_to_nan_during_evaluation_is_caught(tmp_path):
    res, svc, status, log = _scored(tmp_path, "nan_in_eval",
                                    lambda b: b.replace("clock = harness_rt.TrainingClock(model)\n", EVAL_NAN, 1))
    assert res.train_rc != 0
    assert "model state changed during probe evaluation" in log
    rec = svc["eval_state_mutations"][0]
    assert rec["became_nonfinite"] and rec["became_nonfinite"][0] in rec["changed"]
    assert svc["nonfinite_state"] == []
    assert status == "invalid_evaluation"


def test_gpu_unmodified_compiled_model_completes(tmp_path):
    res, svc, status, log = _scored(tmp_path, "control", lambda b: b)
    assert res.train_rc == 0, log[-3000:]
    assert svc["eval_state_mutations"] == [] and svc["nonfinite_state"] == []
    assert svc["research_val_loss"] is not None and status == "completed"
