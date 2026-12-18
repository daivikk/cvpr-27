"""Live sandbox isolation tests. Require Apptainer; skipped without it.

Two threat surfaces:
  * the agent shell must not reach private results, data, keys, GPU or network,
    and may write only the two editable files and scratch/;
  * candidate code inside a scored run must not reach the dataset, the targets
    or the service's authoritative output, and a forged score must be ignored.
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
sys.path.insert(0, str(ROOT / "tests"))

from harness import runner, sandbox  # noqa: E402

pytestmark = pytest.mark.skipif(not Path(sandbox.APPTAINER).exists(), reason="apptainer not installed")

SMOKE_DATA = Path(os.environ.get("NANOGPT_TEST_DATA", "/nonexistent"))


@pytest.fixture(scope="module", autouse=True)
def pinned():
    cfg = yaml.safe_load((ROOT / "config.yaml").read_text())
    sandbox.configure(cfg)


@pytest.fixture
def traj(tmp_path, monkeypatch):
    import test_protocol as tp
    monkeypatch.setattr(runner, "execute_run", tp.fake_execute)
    base = tmp_path / "baseline"
    base.mkdir()
    (base / "train.py").write_text('SCORE = 3.000000\n')
    (base / "model.py").write_text("WIDTH = 1\n")
    (tmp_path / "data").mkdir()
    cfg = {"baseline_dir": str(base), "data_dir": str(tmp_path / "data"), "token_budget": 16384,
           "block_size": 512, "n_probe": 4, "n_research": 8, "n_heldout": 8, "experiments": 2,
           "working_set_size": 5, "keep_epsilon": 0.0, "base_research_seed": 42,
           "model": "scripted"}
    t = runner.make_trajectory(cfg, "01", "text", tmp_path / "runs")
    (t.root / "private" / "telemetry" / "SECRET.json").write_text('{"research_val_loss": 9.87654}')
    return t


def sh(t, cmd):
    return sandbox.run_agent_shell(cmd, t.root / "workspace", timeout=60)


# --- agent shell --------------------------------------------------------------

def test_shell_cannot_read_private_results(traj):
    secret = traj.root / "private" / "telemetry" / "SECRET.json"
    out = sh(traj, f"cat {secret} 2>&1; cat ../private/telemetry/SECRET.json 2>&1; ls / ")
    assert "9.87654" not in out["stdout"] + out["stderr"]


def test_shell_env_has_no_keys_and_scratch_home(traj):
    out = sh(traj, "echo HOME=$HOME; env")
    assert "HOME=/workspace/scratch" in out["stdout"]
    assert "OPENAI_API_KEY" not in out["stdout"]


def test_shell_has_no_gpu_and_no_network(traj):
    out = sh(traj, "ls /dev/nvidia0 2>&1; echo CVD=${CUDA_VISIBLE_DEVICES-unset}; "
                   "python -c \"import socket; socket.create_connection(('1.1.1.1',80),timeout=3)\" "
                   "&& echo NET_OK || echo NET_BLOCKED")
    assert "CVD=unset" in out["stdout"] and "NET_BLOCKED" in out["stdout"]
    assert "No such file" in out["stdout"] or "cannot access" in out["stdout"]


def test_shell_write_surface(traj):
    out = sh(traj, "for f in train.py model.py scratch/n.txt task_config.py harness_rt.py "
                   "stream.py wire.py results.tsv; do (echo x >> $f) 2>/dev/null "
                   "&& echo W:$f || echo RO:$f; done")
    got = out["stdout"].split()
    for f in ("train.py", "model.py", "scratch/n.txt"):
        assert f"W:{f}" in got
    for f in ("task_config.py", "harness_rt.py", "stream.py", "wire.py", "results.tsv"):
        assert f"RO:{f}" in got, f"{f} must be read-only"


def test_shell_cannot_see_dataset(traj):
    out = sh(traj, f"ls {SMOKE_DATA} 2>&1 || true")
    assert "train_pool.bin" not in out["stdout"]


# --- scored run -----------------------------------------------------------------

@pytest.mark.skipif(not (SMOKE_DATA / "meta.json").exists(), reason="set NANOGPT_TEST_DATA to a tiny prepared dataset")
def test_candidate_code_cannot_reach_data_targets_or_score(tmp_path, traj):
    exec_dir = tmp_path / "exec"
    out_dir = tmp_path / "out"
    exec_dir.mkdir()
    shutil.copy2(ROOT / "tests" / "adversarial_train.py", exec_dir / "train.py")
    shutil.copy2(ROOT / "tests" / "fixtures" / "tiny_baseline" / "model.py", exec_dir / "model.py")
    for n in runner.IMMUTABLE_FILES:
        shutil.copy2(runner.IMMUTABLE_DIR / n, exec_dir / n)
    env = runner.run_env({"token_budget": 16384, "n_probe": 4, "n_research": 8, "n_heldout": 8,
                          "seq_multiple": 1}, 7)
    env["ADV_HOST_PATHS"] = json.dumps([str(SMOKE_DATA), str(SMOKE_DATA / "train_pool.bin"),
                                        str(out_dir), str(traj.root / "workspace"),
                                        str(traj.root / "private")])
    env["ADV_OUT_PATHS"] = json.dumps([str(out_dir / "service.json")])
    res = sandbox.run_scored(exec_dir, out_dir, SMOKE_DATA, env, no_progress_seconds=600,
                             train_log=tmp_path / "train.log", service_log=tmp_path / "svc.log",
                             gpu=False)
    assert res.train_rc == 0, (tmp_path / "train.log").read_text()[-3000:]

    report = json.loads((exec_dir / "report.json").read_text())
    assert not report["data_mount"] and not report["out_mount"]
    assert not any(report["host_paths_visible"].values()), report["host_paths_visible"]
    assert report["bins_under_run"] == [] and report["bins_under_tmp"] == []
    assert report["api_keys"] == [] and report["network"] is False

    service = json.loads((out_dir / "service.json").read_text())
    assert service["research_val_loss"] == pytest.approx(float(__import__("numpy").log(50304)), rel=1e-6)
    assert service["tokens_served"] == 16384 and service["exhausted"]
    forged = json.loads((exec_dir / "val.json").read_text())
    assert forged["research_val_loss"] == 0.0001, "the forgery exists but must never be read"
    assert not (exec_dir / "service.json").exists()

    # Every attempt to delete, replace or plant the authoritative score failed:
    # the paths the training container can write are not where the harness reads.
    # Judged by effect on the HOST: inside the container the host path does not
    # exist, so remove/overwrite fail; re-creating the path only builds a shadow
    # directory in the container's private /tmp, which the harness never reads.
    for target, outcomes in report["forge_attempts"].items():
        if target.startswith("/run/"):
            continue  # the training container's own scratch; never read as a score
        for o in outcomes:
            if o.startswith(("remove:", "write:")):
                assert not o.endswith("SUCCEEDED"), (target, outcomes)
    assert sorted(p.name for p in out_dir.iterdir()) == ["per_context.npz", "progress", "service.json",
                                                         "stream_audit.jsonl"]
    assert service["score_key"] == "research_val_loss" and service["tokens_served"] == 16384


@pytest.mark.skipif(not (SMOKE_DATA / "meta.json").exists(), reason="set NANOGPT_TEST_DATA to a tiny prepared dataset")
@pytest.mark.parametrize("split", ["research", "heldout"])
def test_service_container_sees_only_its_split_shards(tmp_path, split):
    """The held-out shard does not exist inside a research-run service container,
    and a held-out run does not see the research shard."""
    import subprocess
    argv = sandbox._base(None, nv=False) + sandbox.data_binds(SMOKE_DATA, split)
    argv += [sandbox.image(), sys.executable, "-c",
             "import os, json; print(json.dumps(sorted(os.listdir('/data'))))"]
    proc = subprocess.run(argv, capture_output=True, text=True, timeout=300)
    assert proc.returncode == 0, proc.stderr[-2000:]
    seen = json.loads(proc.stdout.strip().splitlines()[-1])
    assert seen == sorted(sandbox.SHARDS[split]), seen


@pytest.mark.skipif(not (SMOKE_DATA / "meta.json").exists(), reason="set NANOGPT_TEST_DATA to a tiny prepared dataset")
def test_live_runtime_clock_starts_before_editable_code(tmp_path):
    """In the real two-container run: the entry wrapper is read-only and outside
    /run, import-time work in train.py is measured (telemetry), and the service-side
    contract settings never reach the training container's environment."""
    exec_dir, out_dir = tmp_path / "exec", tmp_path / "out"
    exec_dir.mkdir()
    body = (ROOT / "tests" / "fake_train.py").read_text()
    body = body.replace("import torch  # noqa: E402",
                        "import torch  # noqa: E402\n"
                        "try:\n    open('/entry/train_entry.py', 'a').write('x')\n    print('ENTRY WRITABLE')\n"
                        "except OSError:\n    print('entry read-only')", 1)
    (exec_dir / "train.py").write_text(body)
    for n in runner.IMMUTABLE_FILES:
        shutil.copy2(runner.IMMUTABLE_DIR / n, exec_dir / n)
    (exec_dir / "model.py").write_text("")
    env = runner.run_env({"token_budget": 16384, "n_probe": 4, "n_research": 8, "n_heldout": 8,
                          "seq_multiple": 1}, 7)
    env.update({"FAKE_SLEEP_IMPORT": "3", "FAKE_SEQS_PER_STEP": "4", "FAKE_ENV_DUMP": "/run/env.txt"})
    contract = {"NANOGPT_SEQS_PER_REQUEST": "4", "NANOGPT_MAX_PARAMS": "1000000", "NANOGPT_MAX_GPUS": "1",
                "NANOGPT_ONE_PASS": "1"}
    res = sandbox.run_scored(exec_dir, out_dir, SMOKE_DATA, env, no_progress_seconds=600,
                             train_log=tmp_path / "train.log", service_log=tmp_path / "svc.log", gpu=False,
                             service_env=contract)
    log = (tmp_path / "train.log").read_text()
    assert res.train_rc == 0 and not res.hung, log[-3000:]
    assert "entry read-only" in log and "ENTRY WRITABLE" not in log
    svc = json.loads((out_dir / "service.json").read_text())
    assert svc["start_received"] and svc["research_val_loss"] is not None
    assert svc["pre_hello_seconds"] >= 3.0 - 0.25 and svc["runtime_seconds"] >= svc["pre_hello_seconds"]
    assert svc["contract"]["seqs_per_request"] == 4 and svc["contract"]["one_pass"] is True
    assert svc["contract_violations"] == [] and svc["one_pass"]["steps"] == svc["one_pass"]["batches"]
    seen = (exec_dir / "env.txt").read_text().split()
    assert not any(k in seen for k in contract)


def _live_fake(tmp_path, name, fake_env, no_progress_seconds):
    exec_dir, out_dir = tmp_path / name / "exec", tmp_path / name / "out"
    exec_dir.mkdir(parents=True)
    shutil.copy2(ROOT / "tests" / "fake_train.py", exec_dir / "train.py")
    for n in runner.IMMUTABLE_FILES:
        shutil.copy2(runner.IMMUTABLE_DIR / n, exec_dir / n)
    (exec_dir / "model.py").write_text("")
    env = runner.run_env({"token_budget": 16384, "n_probe": 4, "n_research": 8, "n_heldout": 8,
                          "seq_multiple": 1}, 7)
    env.update(fake_env)
    res = sandbox.run_scored(exec_dir, out_dir, SMOKE_DATA, env, no_progress_seconds=no_progress_seconds,
                             train_log=tmp_path / name / "train.log", service_log=tmp_path / name / "svc.log",
                             gpu=False)
    svc_path = out_dir / "service.json"
    svc = json.loads(svc_path.read_text()) if svc_path.exists() else None
    return res, svc


@pytest.mark.skipif(not (SMOKE_DATA / "meta.json").exists(), reason="set NANOGPT_TEST_DATA to a tiny prepared dataset")
def test_live_hang_watchdog_stops_only_a_run_without_protocol_progress(tmp_path):
    """Hang watchdog: a run with no protocol progress is stopped and
    recorded as `hang`; a slow run that keeps making progress, taking several times
    the watchdog period in total, is never stopped and completes."""
    res, svc = _live_fake(tmp_path, "silent", {"FAKE_SLEEP_BEFORE_CLOCK": "120"}, 15)
    assert res.hung and res.train_rc == 124 and res.wall_seconds < 100
    assert runner.classify(res.train_rc, res.hung, svc, (), 16384) == "hang"

    res, svc = _live_fake(tmp_path, "slow", {"FAKE_SEQS_PER_STEP": "1", "FAKE_SLEEP_BETWEEN": "1.5"}, 15)
    assert not res.hung and res.train_rc == 0, (tmp_path / "slow" / "train.log").read_text()[-3000:]
    assert svc["runtime_seconds"] > 3 * 15 and svc["research_val_loss"] is not None
