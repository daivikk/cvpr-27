"""Live GPU check of the run contract on one GPU, through the real
two-container scored run with the real baseline (torch.compile, fused AdamW, bf16)
and the paper contract values from config.yaml (batch 32, <= 50M parameters, one GPU,
one pass).

  baseline     completes; exact one-pass accounting; one visible GPU; parameters logged
  slowed       the identical baseline slowed inside its training loop completes with the
               same status (no runtime threshold exists)
  replay       a second forward/backward on the same fresh batch -> invalid_contract

Skipped without an allocated GPU, Apptainer or NANOGPT_TEST_DATA.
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

SMOKE_DATA = Path(os.environ.get("NANOGPT_TEST_DATA", "/nonexistent"))
BASE = ROOT / "task" / "baseline"
CFG = yaml.safe_load((ROOT / "config.yaml").read_text())
SEQS = 32 * 32                      # 32 fresh batches of 32 sequences
BUDGET = SEQS * 512

pytestmark = [
    pytest.mark.skipif(not Path(sandbox.APPTAINER).exists(), reason="apptainer not installed"),
    pytest.mark.skipif(not (sandbox.gpu_available() and os.environ.get("CUDA_VISIBLE_DEVICES", "").strip()),
                       reason="no allocated GPU"),
    pytest.mark.skipif(not (SMOKE_DATA / "meta.json").exists(), reason="set NANOGPT_TEST_DATA to a tiny prepared dataset"),
]


@pytest.fixture(scope="module", autouse=True)
def pinned():
    sandbox.configure(CFG)


def _scored(tmp_path, name, transform):
    exec_dir, out_dir = tmp_path / name / "exec", tmp_path / name / "out"
    exec_dir.mkdir(parents=True)
    body = transform((BASE / "train.py").read_text())
    (exec_dir / "train.py").write_text(body)
    shutil.copy2(BASE / "model.py", exec_dir / "model.py")
    for n in runner.IMMUTABLE_FILES:
        shutil.copy2(runner.IMMUTABLE_DIR / n, exec_dir / n)
    cfg = {"token_budget": BUDGET, "n_probe": 4, "n_research": 8, "n_heldout": 8, "seq_multiple": 32}
    env = runner.run_env(cfg, 45)
    res = sandbox.run_scored(exec_dir, out_dir, SMOKE_DATA, env, no_progress_seconds=CFG["no_progress_timeout_seconds"],
                             train_log=tmp_path / name / "train.log", service_log=tmp_path / name / "svc.log",
                             gpu=True, service_env=runner.contract_env(CFG))
    svc = json.loads((out_dir / "service.json").read_text())
    bins = runner._load_bins(exec_dir / "steps.jsonl", svc)
    status = runner.classify(res.train_rc, res.hung, svc, bins, BUDGET)
    final = json.loads((exec_dir / "final.json").read_text()) if (exec_dir / "final.json").exists() else {}
    log = (tmp_path / name / "train.log").read_text()
    summary = {"name": name, "status": status, "score": svc.get("research_val_loss"),
               "runtime_seconds": svc.get("runtime_seconds"), "training_seconds": svc.get("training_seconds"),
               "eval_seconds": svc.get("eval_seconds"), "contract_violations": svc.get("contract_violations"),
               "resources": svc.get("resources"), "one_pass": svc.get("one_pass"),
               "peak_vram_mb": final.get("peak_vram_mb"), "tok_per_sec_mean": final.get("tok_per_sec_mean")}
    print("GPU_CONTRACT " + json.dumps(summary), flush=True)
    return svc, status, final, log


def test_gpu_baseline_and_slowed_identical_baseline_complete_with_exact_accounting(tmp_path):
    svc, status, final, log = _scored(tmp_path, "baseline", lambda b: b)
    assert status == "completed", log[-3000:]
    assert svc["contract"] == {"seqs_per_request": 32, "max_params": 50_000_000, "max_gpus": 1, "one_pass": True}
    assert svc["contract_violations"] == []
    op = svc["one_pass"]
    assert op["batches"] == op["steps"] == 32 and op["backward_per_batch"] == {"1": 32}
    assert op["optimizer_steps_per_batch"] == {"1": 32}   # fused AdamW: one torch.optim step per fresh batch
    res = svc["resources"]
    assert res["visible_gpus"] == 1 and res["device"].startswith("cuda")
    assert round(res["params"] / 1e6, 3) == 30.161
    assert final["peak_vram_mb"] > 0

    slow_svc, slow_status, _, slow_log = _scored(
        tmp_path, "slowed",
        lambda b: b.replace("import math\n", "import math\nimport time\n", 1)
                   .replace("    clock.after_step(loss=loss, lr=lr)\n",
                            "    time.sleep(1.0)\n    clock.after_step(loss=loss, lr=lr)\n", 1))
    assert slow_status == status == "completed", slow_log[-3000:]
    assert slow_svc["runtime_seconds"] >= svc["runtime_seconds"] + 25
    assert slow_svc["one_pass"]["backward_per_batch"] == {"1": 32} and slow_svc["contract_violations"] == []


def test_gpu_real_replay_loop_is_a_contract_violation(tmp_path):
    replay = ("        (micro_loss / grad_accum_steps).backward()\n"
              "        with ctx:\n            _, again = model(x, y)\n"
              "        (again / grad_accum_steps).backward()\n")
    svc, status, _, log = _scored(
        tmp_path, "replay", lambda b: b.replace("        (micro_loss / grad_accum_steps).backward()\n", replay, 1))
    assert status == "invalid_contract", log[-3000:]
    assert [v["rule"] for v in svc["contract_violations"]] == ["one_pass"]
    assert "2 backward passes" in svc["contract_violations"][0]["detail"]
    assert svc["tokens_served"] == 32 * 512   # stopped before the second fresh batch was served
