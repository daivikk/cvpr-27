"""Stub-trained Text and Vision arms: shared baseline, agent loop, continuation, artifacts."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import yaml

from harness.state import git_dir_for as _gd
from harness.agent import TOOLS, OpenAIClient, run_loop
from harness.evidence import EVIDENCE_SCHEMA_VERSION, VISION_RENDERER_VERSION, VISION_STATUS, inspect_query
from harness.runner import HERE, apply_patch, fill_prompt, finish, inspect_run, make_trajectory, parse_stdout, pair_condition_order, run_experiment, sha256_file, config_hash


def small_cfg():
    cfg = yaml.safe_load((HERE / "config.yaml").read_text())
    cfg["train_seconds"] = 30
    cfg["experiments"] = 2
    cfg["cache_dir"] = None
    cfg["max_agent_turns"] = 20
    cfg["vision_renderer_version"] = VISION_RENDERER_VERSION
    return cfg


def test_experiments_override_keeps_full_train_budget():
    from run import load_cfg
    cfg = load_cfg(experiments=10)
    assert cfg["experiments"] == 10
    assert cfg["train_seconds"] == 300
    assert cfg["startup_slack_seconds"] == 1500


def test_prompt_states_the_actual_attempt_budget():
    raw = (HERE / "prompt.md").read_text()
    assert "{experiments}" in raw
    assert "100 scored" not in raw
    filled = fill_prompt(raw, {"experiments": 3})
    assert "You have 3 scored experiment attempts" in filled
    assert "{experiments}" not in filled
    with pytest.raises(RuntimeError, match="must contain"):
        fill_prompt("no placeholder", {"experiments": 3})


def test_prompt_defines_inspect_fields():
    raw = (HERE / "prompt.md").read_text()
    assert "never a cropped window" in raw
    assert "learning-rate multiplier" in raw
    for name in (
        "step", "progress_pct", "train_loss_ema", "lrm", "dt_ms", "tok_per_sec",
        "epoch", "remaining_seconds", "status", "val_bpb", "training_seconds",
        "total_seconds", "peak_vram_mb", "total_tokens_M", "num_steps",
        "num_params_M", "depth",
    ):
        assert name in raw, name
    inspect_tool = next(t for t in TOOLS if t["name"] == "inspect_run")
    assert "learning-rate multiplier" in inspect_tool["description"]
    assert "never a step crop" in inspect_tool["description"]


class Call:
    def __init__(self, name, arguments, call_id="c1"):
        self.type = "function_call"
        self.name = name
        self.arguments = json.dumps(arguments)
        self.call_id = call_id

    def model_dump(self):
        return {"type": self.type, "name": self.name, "arguments": self.arguments, "call_id": self.call_id}


class Resp:
    def __init__(self, calls=None, text=""):
        self.output = list(calls or [])
        self.output_text = text
        self.usage = None
        self.id = "resp"


class Scripted:
    def __init__(self, script):
        self.script = list(script)
        self.i = 0
        self.tools = None
        self.inputs: list = []

    def respond(self, input_items, tools):
        self.tools = tools
        self.inputs.append(input_items)
        if self.i >= len(self.script):
            return Resp(text="stop")
        item = self.script[self.i]
        self.i += 1
        return item


def _script():
    return [
        Resp(text="thinking without tools"),
        Resp([Call("apply_patch", {
            "path": "train.py",
            "old_str": "val_bpb\": 1.234567",
            "new_str": "val_bpb\": 1.100000",
        }, "c0")]),
        Resp([Call("run_experiment", {"description": "lower val_bpb"}, "c1")]),
        Resp([Call("inspect_run", {"run_ids": ["run_000", "run_001"]}, "c2")]),
        Resp([Call("run_experiment", {"description": "second try"}, "c3")]),
    ]


def test_shared_baseline_prompt_tools_seed(tmp_path, monkeypatch):
    monkeypatch.setenv("AR_STUB_TRAIN", "1")
    import harness.runner as runner
    n = {"calls": 0}
    real = runner._execute_train

    def wrapped(*a, **k):
        n["calls"] += 1
        return real(*a, **k)

    monkeypatch.setattr(runner, "_execute_train", wrapped)
    cfg = small_cfg()
    text = make_trajectory(cfg, "01", "text", tmp_path / "runs")
    assert n["calls"] == 1
    vision = make_trajectory(cfg, "01", "vision", tmp_path / "runs")
    assert n["calls"] == 1
    assert text.baseline_root == vision.baseline_root
    assert text.seed == vision.seed == 42
    assert text.store["run_000"].final.val_bpb == vision.store["run_000"].final.val_bpb
    assert len(text.store["run_000"].steps) >= 2
    h1 = inspect_query(text.store, ["run_000"]).fingerprint()
    h2 = inspect_query(vision.store, ["run_000"]).fingerprint()
    assert h1 == h2
    prompt = (HERE / "prompt.md").read_text()
    assert prompt == (HERE / "prompt.md").read_text()
    names = [t["name"] for t in TOOLS]
    assert names == ["shell", "apply_patch", "run_experiment", "inspect_run"]
    inspect_tool = next(t for t in TOOLS if t["name"] == "inspect_run")
    props = inspect_tool["parameters"]["properties"]
    assert "metrics" not in props
    assert "step_start" not in props
    assert "step_end" not in props
    assert props["run_ids"]["minItems"] == 1
    assert props["run_ids"]["maxItems"] == 5
    assert props["x_axis"]["enum"] == ["progress", "step"]
    assert props["x_axis"]["default"] == "progress"
    assert inspect_tool["parameters"]["required"] == ["run_ids"]
    base_man = json.loads((text.baseline_root / "manifest.json").read_text())
    assert base_man["evidence_schema_version"] == EVIDENCE_SCHEMA_VERSION
    assert base_man["vision_renderer_version"] == VISION_RENDERER_VERSION
    assert config_hash(cfg) != config_hash({**cfg, "vision_renderer_version": 1})
    assert base_man["upstream_patch_sha256"]
    assert base_man["patched_prepare_sha256"]
    assert text.best_bpb == pytest.approx(1.234567)
    assert (text.root / "best_train.py").exists()
    with pytest.raises(RuntimeError, match="already exists"):
        make_trajectory(cfg, "01", "text", tmp_path / "runs")


def test_baseline_mismatch_is_hard_error(tmp_path, monkeypatch):
    monkeypatch.setenv("AR_STUB_TRAIN", "1")
    cfg = small_cfg()
    make_trajectory(cfg, "07", "text", tmp_path / "runs")
    cfg2 = dict(cfg)
    cfg2["train_seconds"] = 300
    with pytest.raises(RuntimeError, match="baseline mismatch"):
        make_trajectory(cfg2, "07", "vision", tmp_path / "runs")


@pytest.mark.parametrize("condition", ["text", "vision"])
def test_stub_loop_edit_run_inspect(tmp_path, monkeypatch, condition):
    monkeypatch.setenv("AR_STUB_TRAIN", "1")
    cfg = small_cfg()
    traj = make_trajectory(cfg, "08" if condition == "text" else "09", condition, tmp_path / "runs")
    client = Scripted(_script())
    run_loop(traj, (HERE / "prompt.md").read_text(), client)
    events = [json.loads(line) for line in (traj.root / "events.jsonl").read_text().splitlines() if line]
    seqs = [e["sequence"] for e in events]
    assert seqs == list(range(1, len(seqs) + 1))
    types = [e["type"] for e in events]
    assert "continuation" in types
    assert any(e.get("name") == "apply_patch" for e in events if e["type"] == "tool_call")
    assert any(e.get("name") == "run_experiment" for e in events if e["type"] == "tool_call")
    assert any(e.get("name") == "inspect_run" for e in events if e["type"] == "tool_call")
    assert traj.attempts == 2
    assert traj.remaining == 0
    rejected = run_experiment(traj, description="after-budget")
    assert rejected["status"] == "rejected"
    assert (traj.root / "best_train.py").exists()
    assert (traj.root / "final_train.py").exists()
    inspect_events = [e for e in events if e["type"] == "inspect"]
    assert inspect_events
    assert inspect_events[0]["renderer"] == condition
    if condition == "vision":
        png = Path(inspect_events[0]["artifact"])
        assert png.suffix == ".png" and png.exists()
        texts = []
        for inp in client.inputs:
            for item in inp:
                if isinstance(item, dict) and item.get("type") == "function_call_output":
                    out = item.get("output")
                    if isinstance(out, list):
                        texts.extend(p.get("text", "") for p in out if isinstance(p, dict))
        assert VISION_STATUS in texts
        assert all("1.234567" not in t and "1.1" not in t for t in texts)
    else:
        txt = Path(inspect_events[0]["artifact"])
        assert txt.suffix == ".txt"
        body = txt.read_text()
        assert "TRAINING HISTORY" in body
        assert body.index("FINAL SUMMARY") < body.index("TRAINING HISTORY")
        assert "progress_pct" in body
        assert "val_bpb" in body
        assert "remaining_seconds" in body


def test_manual_inspect_and_best_snapshot(tmp_path, monkeypatch):
    monkeypatch.setenv("AR_STUB_TRAIN", "1")
    traj = make_trajectory(small_cfg(), "10", "text", tmp_path / "runs")
    apply_patch(traj, "train.py", 'val_bpb": 1.234567', 'val_bpb": 0.990000')
    out = run_experiment(traj, description="better val_bpb")
    assert out["status"] == "completed"
    ev = inspect_run(traj, {"run_ids": ["run_001"]})
    assert "0.990000" in ev["content"]
    assert "FINAL SUMMARY" in ev["content"]
    assert ev["content"].index("FINAL SUMMARY") < ev["content"].index("TRAINING HISTORY")
    assert ev["content"].count("4.500000") + ev["content"].count("4.400000") == 2
    assert traj.best_bpb == pytest.approx(0.99)
    assert sha256_file(traj.root / "best_train.py") == sha256_file(traj.root / "snapshots" / "run_001_train.py")
    finish(traj)
    assert (traj.root / "final_train.py").exists()
    seqs = [json.loads(line)["sequence"] for line in (traj.root / "events.jsonl").read_text().splitlines() if line]
    assert seqs == list(range(1, len(seqs) + 1))


def test_dump_function_call_uses_api_field_names():
    """SDK model_dump() emits async_; OpenAI rejects that on the next turn."""
    from openai.types.responses import ResponseFunctionToolCall
    from harness.agent import _dump

    call = ResponseFunctionToolCall(
        arguments='{"run_ids":["run_000"]}',
        call_id="call_test1",
        name="inspect_run",
        type="function_call",
    )
    raw = call.model_dump()
    dumped = _dump(call)
    assert "async_" not in dumped
    assert dumped.get("async") is None or "async_" not in dumped
    assert dumped["type"] == "function_call"
    assert dumped["call_id"] == "call_test1"
    assert dumped["name"] == "inspect_run"
    # Dict path: already-wrong payloads from an older dump.
    assert "async_" not in _dump({"type": "function_call", "call_id": "c", "name": "shell", "async_": None})


def test_client_requires_openai_key(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    with pytest.raises(RuntimeError, match="OPENAI_API_KEY"):
        OpenAIClient({"model": "gpt-5.6-sol"})


def test_client_uses_base_url_from_env(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    monkeypatch.setenv("OPENAI_BASE_URL", "https://example.test/v1")
    client = OpenAIClient({"model": "gpt-5.6-sol"})
    assert client.client.api_key == "sk-test"
    assert str(client.client.base_url).rstrip("/") == "https://example.test/v1"


def test_worse_than_baseline_does_not_become_best(tmp_path, monkeypatch):
    monkeypatch.setenv("AR_STUB_TRAIN", "1")
    traj = make_trajectory(small_cfg(), "12", "text", tmp_path / "runs")
    baseline_hash = sha256_file(traj.root / "best_train.py")
    assert traj.best_bpb == pytest.approx(1.234567)
    apply_patch(traj, "train.py", 'val_bpb": 1.234567', 'val_bpb": 1.900000')
    out = run_experiment(traj, description="worse val_bpb")
    assert out["status"] == "completed"
    inspect_run(traj, {"run_ids": ["run_001"]})
    assert traj.best_bpb == pytest.approx(1.234567)
    assert sha256_file(traj.root / "best_train.py") == baseline_hash


def test_post_budget_turn_can_inspect(tmp_path, monkeypatch):
    monkeypatch.setenv("AR_STUB_TRAIN", "1")
    cfg = small_cfg()
    cfg["experiments"] = 1
    traj = make_trajectory(cfg, "13", "text", tmp_path / "runs")
    client = Scripted([
        Resp([Call("run_experiment", {"description": "one attempt"}, "c1")]),
        Resp([Call("inspect_run", {"run_ids": ["run_001"]}, "c2")]),
        Resp(text="done"),
    ])
    run_loop(traj, (HERE / "prompt.md").read_text(), client)
    events = [json.loads(line) for line in (traj.root / "events.jsonl").read_text().splitlines() if line]
    assert traj.attempts == 1
    assert any(e["type"] == "post_budget_turn" for e in events)
    assert any(e["type"] == "inspect" for e in events)
    assert run_experiment(traj, description="after")["status"] == "rejected"


def test_git_tracks_only_train_py(tmp_path, monkeypatch):
    monkeypatch.setenv("AR_STUB_TRAIN", "1")
    traj = make_trajectory(small_cfg(), "14", "text", tmp_path / "runs")
    import subprocess
    tracked = subprocess.check_output(
        ["git", f"--git-dir={_gd(traj.root / 'workspace')}",
         f"--work-tree={traj.root / 'workspace'}", "ls-files"], text=True,
    ).split()
    assert tracked == ["train.py"]
    untracked = subprocess.check_output(
        ["git", f"--git-dir={_gd(traj.root / 'workspace')}",
         f"--work-tree={traj.root / 'workspace'}", "ls-files", "results.tsv"], text=True,
    ).strip()
    assert untracked == ""


def test_pair_order_and_parse_warmup():
    assert pair_condition_order("01") == ("text", "vision")
    assert pair_condition_order("02") == ("vision", "text")
    raw = "\n".join(
        f"step {i:05d} (0.0%) | loss: 1.0 | lrm: 1.00 | dt: 1000ms | tok/sec: 1 | mfu: 1.0% | epoch: 1 | remaining: 1s"
        for i in range(13)
    )
    from harness.runner import training_seconds_from_steps
    steps, _ = parse_stdout(raw)
    assert len(steps) == 13
    assert steps[12].progress_pct == 0.0
    assert steps[12].remaining_seconds == 1
    assert training_seconds_from_steps(steps) == pytest.approx(2.0)
    one = (
        "step 00012 (0.5%) | loss: 3.779341 | lrm: 1.00 | dt: 1514ms | "
        "tok/sec: 346,288 | mfu: 1.0% | epoch: 1 | remaining: 298s"
    )
    parsed, _ = parse_stdout(one)
    assert parsed[0].progress_pct == 0.5
    assert parsed[0].remaining_seconds == 298
    assert parsed[0].tok_per_sec == 346288
