"""Real Apptainer isolation and budget/status semantics."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import yaml

from harness import sandbox
from harness.runner import HERE, sanitize_error

pytestmark = pytest.mark.skipif(
    not Path(sandbox.APPTAINER).exists(),
    reason="apptainer not installed; isolation tests require the pinned sandbox backend",
)


def small_cfg():
    cfg = yaml.safe_load((HERE / "config.yaml").read_text())
    cfg["train_seconds"] = 30
    cfg["experiments"] = 2
    cfg["cache_dir"] = None
    return cfg


def _ws(tmp_path: Path) -> Path:
    ws = tmp_path / "workspace"
    ws.mkdir()
    (ws / "train.py").write_text("x = 1\n")
    (ws / "prepare.py").write_text("immutable = True\n")
    return ws


def test_agent_shell_cannot_read_private_or_home(tmp_path, monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test-secret-key")
    ws = _ws(tmp_path)
    secret = tmp_path / "runs" / "private" / "telemetry.json"
    secret.parent.mkdir(parents=True)
    secret.write_text("val_bpb 9.9\n")
    out = sandbox.run_agent_shell(f"cat {secret}", ws)
    blob = out["stdout"] + out["stderr"]
    assert "9.9" not in blob
    home = sandbox.run_agent_shell(
        "echo HOME=$HOME; python3 -c 'import os; print(repr(os.environ.get(\"OPENAI_API_KEY\"))); "
        "print(os.path.exists(\"/root/.ssh\")); print(os.path.exists(os.path.expanduser(\"~/.ssh\")))'",
        ws,
    )
    assert "HOME=/tmp" in home["stdout"]   # ephemeral home, no persistent scratch
    assert "sk-test-secret-key" not in home["stdout"]
    assert "None" in home["stdout"]


def test_only_train_py_is_writable_and_persistent(tmp_path):
    ws = _ws(tmp_path)
    sandbox.run_agent_shell("echo hacked > prepare.py", ws)
    assert (ws / "prepare.py").read_text().startswith("immutable")
    ok = sandbox.run_agent_shell("echo y > train.py && cat train.py", ws)
    assert ok["exit_code"] == 0
    assert "y" in (ws / "train.py").read_text()
    # scratch/ and .git are gone from the agent's view: the two side channels that could carry
    # information past an incumbent revert and defeat the K=5 working set.
    out = sandbox.run_agent_shell(
        "ls -a /workspace; echo ---; "
        "mkdir -p /workspace/scratch 2>&1; echo z > /workspace/scratch/note.md 2>&1; echo ---; "
        "git -C /workspace log --oneline 2>&1 | head -1", ws)
    blob = out["stdout"] + out["stderr"]
    assert "scratch" not in blob.split("---")[0], f"scratch/ visible in workspace: {blob}"
    assert not (ws / "scratch").exists(), "a write escaped to a persistent scratch dir"
    assert "not a git repository" in blob, f".git still reachable: {blob}"
    # a write to an ephemeral home must not survive into the next shell call
    sandbox.run_agent_shell("echo carried > $HOME/note.md", ws)
    again = sandbox.run_agent_shell("cat $HOME/note.md 2>&1", ws)
    assert "carried" not in (again["stdout"] + again["stderr"])


def test_no_gpu_in_agent_shell(tmp_path):
    ws = _ws(tmp_path)
    out = sandbox.run_agent_shell(
        "python3 -c 'import os; print(os.environ.get(\"CUDA_VISIBLE_DEVICES\")); "
        "print(os.path.exists(\"/dev/nvidia0\"))'",
        ws,
    )
    assert out["exit_code"] == 0
    assert "None" in out["stdout"]
    assert "False" in out["stdout"]


def test_network_blocked(tmp_path):
    ws = _ws(tmp_path)
    out = sandbox.run_agent_shell(
        "python3 -c 'import socket; s=socket.socket(); s.settimeout(1); s.connect((\"1.1.1.1\", 80))'",
        ws,
    )
    assert out["exit_code"] != 0


def test_scored_training_cannot_see_workspace(tmp_path):
    marker = tmp_path / "workspace" / "SECRET.txt"
    marker.parent.mkdir()
    marker.write_text("secret-workspace")
    exec_dir = tmp_path / "run"
    exec_dir.mkdir()
    (exec_dir / "train.py").write_text(
        "import pathlib\n"
        "print('see', pathlib.Path('/workspace/SECRET.txt').exists())\n"
        "open('/run/val_bpb.json','w').write('{\"val_bpb\": 1.0}')\n"
        "print('training_seconds: 1.0')\n"
    )
    (exec_dir / "prepare.py").write_text("#\n")
    proc = sandbox.run_scored_training(exec_dir, {"AUTORESEARCH_VAL_BPB_PATH": "/run/val_bpb.json"}, timeout=30)
    blob = (proc.stdout or "") + (proc.stderr or "")
    assert "see False" in blob


@pytest.mark.skipif(not any(Path("/dev").glob("nvidia*")), reason="no NVIDIA devices on this host")
def test_scored_training_sees_gpu(tmp_path):
    exec_dir = tmp_path / "run"
    exec_dir.mkdir()
    (exec_dir / "train.py").write_text(
        "import os\n"
        "print('nvidia0', os.path.exists('/dev/nvidia0'))\n"
        "open('/run/val_bpb.json','w').write('{\"val_bpb\": 1.0}')\n"
    )
    (exec_dir / "prepare.py").write_text("#\n")
    proc = sandbox.run_scored_training(exec_dir, {"AUTORESEARCH_VAL_BPB_PATH": "/run/val_bpb.json"}, timeout=30)
    assert "nvidia0 True" in (proc.stdout or "")


def test_success_payload_no_metrics(tmp_path, monkeypatch):
    monkeypatch.setenv("AR_STUB_TRAIN", "1")
    from harness.runner import make_trajectory, run_experiment
    traj = make_trajectory(small_cfg(), "01", "text", tmp_path / "runs")
    result = run_experiment(traj, description="test")
    blob = json.dumps(result)
    assert result["status"] == "completed"
    assert "val_bpb" not in blob
    assert "1.234567" not in blob


def test_crash_sanitizer_and_counts(tmp_path, monkeypatch):
    monkeypatch.setenv("AR_STUB_TRAIN", "1")
    from harness.runner import make_trajectory, run_experiment
    traj = make_trajectory(small_cfg(), "02", "text", tmp_path / "runs")
    (traj.root / "workspace" / "train.py").write_text(
        "print('step 00000 (0.0%) | loss: 4.892100 | lrm: 1.00 | dt: 10ms | tok/sec: 100 | mfu: 1.0% | epoch: 1 | remaining: 1s')\n"
        "print('val_bpb:          1.234567')\n"
        "raise RuntimeError('boom after metrics')\n"
    )
    before = traj.attempts
    out = run_experiment(traj, description="test")
    assert out["status"] == "failed"
    assert traj.attempts == before + 1
    err = out["error"]
    assert "boom after metrics" in err
    assert "val_bpb" not in err
    assert "4.892100" not in err


def test_training_timeout_keeps_log_and_counts(tmp_path, monkeypatch):
    monkeypatch.setenv("AR_STUB_TRAIN", "1")
    import subprocess
    from harness import runner

    log = (
        "step 00000 (0.0%) | loss: 4.892100 | lrm: 1.00 | dt: 10ms | "
        "tok/sec: 100 | mfu: 1.0% | epoch: 1 | remaining: 1s\n"
    )

    traj = runner.make_trajectory(small_cfg(), "15", "text", tmp_path / "runs")

    def boom(*a, **k):
        raise subprocess.TimeoutExpired(cmd=["train"], timeout=1, output=log)

    monkeypatch.setattr(runner.sandbox, "run_scored_training", boom)
    before = traj.attempts
    out = runner.run_experiment(traj, description="test")
    assert out == {"run_id": "run_001", "status": "timeout"}
    assert "error" not in out
    assert traj.attempts == before + 1
    saved = (traj.root / "private" / "stdout" / "run_001.log").read_text()
    assert "step 00000" in saved
    rec = traj.store["run_001"]
    assert rec.status == "timeout"
    assert rec.steps
    empty = subprocess.TimeoutExpired(cmd=["train"], timeout=1)
    assert runner._timeout_text(empty) == "TIMEOUT\n"


def test_invalid_evaluation_counts(tmp_path, monkeypatch):
    monkeypatch.setenv("AR_STUB_TRAIN", "1")
    from harness.runner import make_trajectory, run_experiment
    traj = make_trajectory(small_cfg(), "03", "text", tmp_path / "runs")
    (traj.root / "workspace" / "train.py").write_text("print('training_seconds: 1.0')\n")
    before = traj.attempts
    out = run_experiment(traj, description="test")
    assert out["status"] == "invalid_evaluation"
    assert traj.attempts == before + 1
    assert "val_bpb" not in json.dumps(out)


def test_invalid_budget_counts(tmp_path, monkeypatch):
    monkeypatch.setenv("AR_STUB_TRAIN", "1")
    from harness.runner import make_trajectory, run_experiment
    traj = make_trajectory(small_cfg(), "04", "text", tmp_path / "runs")
    (traj.root / "workspace" / "train.py").write_text(
        "import json,os\n"
        "print('training_seconds: 999.0')\n"
        "p=os.environ['AUTORESEARCH_VAL_BPB_PATH']\n"
        "open(p,'w').write(json.dumps({'val_bpb': 1.0}))\n"
    )
    before = traj.attempts
    out = run_experiment(traj, description="test")
    assert out["status"] == "invalid_budget"
    assert traj.attempts == before + 1


def test_missing_trajectory_is_invalid_telemetry(tmp_path, monkeypatch):
    monkeypatch.setenv("AR_STUB_TRAIN", "1")
    from harness.runner import make_trajectory, run_experiment
    traj = make_trajectory(small_cfg(), "05", "text", tmp_path / "runs")
    (traj.root / "workspace" / "train.py").write_text(
        "import json,os\n"
        "print('loss went down, no vanilla step log')\n"
        "open(os.environ['AUTORESEARCH_VAL_BPB_PATH'],'w').write(json.dumps({'val_bpb': 1.111111}))\n"
        "print('training_seconds: 1.0')\n"
    )
    before = traj.attempts
    out = run_experiment(traj, description="test")
    assert out["status"] == "invalid_telemetry"
    assert traj.attempts == before + 1
    assert "val_bpb" not in json.dumps(out)
    rec = traj.store[out["run_id"]]
    assert rec.val_bpb_private == pytest.approx(1.111111)
    assert rec.steps == ()


def test_jsonl_steps_without_stdout_complete(tmp_path, monkeypatch):
    monkeypatch.setenv("AR_STUB_TRAIN", "1")
    from harness.runner import make_trajectory, run_experiment
    traj = make_trajectory(small_cfg(), "15", "text", tmp_path / "runs")
    (traj.root / "workspace" / "train.py").write_text(
        "import json,os\n"
        "p=os.environ['AUTORESEARCH_STEP_LOG_PATH']\n"
        "row={'step':0,'progress_pct':0.0,'train_loss_ema':4.5,'lrm':1.0,"
        "'dt_ms':10,'tok_per_sec':1000,'epoch':1,'remaining_seconds':30}\n"
        "open(p,'w').write(json.dumps(row)+'\\n')\n"
        "open(os.environ['AUTORESEARCH_VAL_BPB_PATH'],'w').write(json.dumps({'val_bpb': 1.0}))\n"
        "print('training_seconds: 1.0')\n"
    )
    out = run_experiment(traj, description="test")
    assert out["status"] == "completed"
    rec = traj.store[out["run_id"]]
    assert len(rec.steps) == 1
    assert rec.steps[0].train_loss_ema == 4.5


def test_missing_training_seconds_is_invalid_budget(tmp_path, monkeypatch):
    monkeypatch.setenv("AR_STUB_TRAIN", "1")
    from harness.runner import make_trajectory, run_experiment
    traj = make_trajectory(small_cfg(), "06", "text", tmp_path / "runs")
    (traj.root / "workspace" / "train.py").write_text(
        "import json,os\n"
        "open(os.environ['AUTORESEARCH_VAL_BPB_PATH'],'w').write(json.dumps({'val_bpb': 1.0}))\n"
    )
    before = traj.attempts
    out = run_experiment(traj, description="test")
    assert out["status"] == "invalid_budget"
    assert traj.attempts == before + 1


def test_dt_estimate_flags_inconsistent_summary(tmp_path, monkeypatch):
    monkeypatch.setenv("AR_STUB_TRAIN", "1")
    from harness.runner import make_trajectory, run_experiment
    traj = make_trajectory(small_cfg(), "11", "text", tmp_path / "runs")
    lines = [
        "import json,os",
        "open(os.environ['AUTORESEARCH_VAL_BPB_PATH'],'w').write(json.dumps({'val_bpb': 1.0}))",
    ]
    for i in range(16):
        lines.append(
            f"print('step {i:05d} (0.0%) | loss: 4.0 | lrm: 1.00 | dt: 1000ms | tok/sec: 1 | mfu: 1.0% | epoch: 1 | remaining: 1s')"
        )
    lines.append("print('training_seconds: 1.0')")
    (traj.root / "workspace" / "train.py").write_text("\n".join(lines) + "\n")
    out = run_experiment(traj, description="test")
    assert out["status"] == "invalid_budget"


def test_sanitize_helper():
    raw = (
        "step 00000 (0.0%) | loss: 4.8 | lrm: 1.00 | dt: 10ms | tok/sec: 1 | mfu: 1.0% | epoch: 1 | remaining: 1s\n"
        "val_bpb: 1.2\nTraceback\nRuntimeError: boom\n"
    )
    s = sanitize_error(raw)
    assert "val_bpb" not in s
    assert "boom" in s
