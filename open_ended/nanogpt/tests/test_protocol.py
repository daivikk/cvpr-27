"""Research-loop tests: the state machine with two editable files,
epsilon keep rule, patch allowlist, result classification, context policy,
and exact resume. Scored execution is replaced by a deterministic fake so
these run in seconds with no GPU and no containers.
"""

from __future__ import annotations

import copy
import json
import re
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))

from harness import agent, runner, state  # noqa: E402
from harness.evidence import N_BINS, RunRecord, quantize_final  # noqa: E402
from harness.scripted import ScriptedClient  # noqa: E402
from test_evidence import make_run  # noqa: E402

_SCORE = re.compile(r"^SCORE\s*=\s*([0-9.]+)", re.M)
_STATUS = re.compile(r'^STATUS\s*=\s*"(\w+)"', re.M)


class Boom(RuntimeError):
    pass


def fake_execute(cfg, src_dir, run_id, seed, logs_dir, telemetry_dir, **kw):
    """Loss and status are read from markers in the candidate's train.py, so
    apply_patch genuinely changes outcomes."""
    text = (Path(src_dir) / "train.py").read_text()
    loss = float(_SCORE.search(text).group(1)) if _SCORE.search(text) else 3.0
    status = _STATUS.search(text).group(1) if _STATUS.search(text) else "completed"
    if fake_execute.explode_on == run_id:
        fake_execute.explode_on = None
        raise Boom(f"simulated crash while running {run_id}")
    base = make_run(run_id, research_val_loss=loss)
    rec = RunRecord(run_id, status, base.bins if status == "completed" else (),
                    base.final if status == "completed" else quantize_final({}),
                    research_val_loss_private=loss if status == "completed" else None)
    service = {"score_key": "research_val_loss", "research_val_loss": loss, "tokens_served": 16384, "exhausted": True, "runtime_seconds": 1.0, "start_received": True,
               "training_seconds": 1.0, "eval_seconds": 0.1, "rejections": [], "contract_violations": []}
    err = "Traceback (most recent call last):\n  RuntimeError: boom\nresearch_val_loss 2.5\n" if status == "failed" else ""
    return runner.ExecResult(rec, status, err, service if status == "completed" else None, 1.0)


fake_execute.explode_on = None


@pytest.fixture
def cfg(tmp_path, monkeypatch):
    base = tmp_path / "baseline"
    base.mkdir()
    (base / "train.py").write_text('SCORE = 3.000000\nSTATUS = "completed"\n')
    (base / "model.py").write_text("# model\nWIDTH = 1\n")
    data = tmp_path / "data"
    data.mkdir()
    monkeypatch.setattr(runner, "execute_run", fake_execute)
    # Commit ids embed timestamps; pin them so two runs of the same actions are
    # byte-comparable, which is what the resume test needs.
    monkeypatch.setenv("GIT_AUTHOR_DATE", "2026-01-01T00:00:00+0000")
    monkeypatch.setenv("GIT_COMMITTER_DATE", "2026-01-01T00:00:00+0000")
    return {
        "baseline_dir": str(base), "data_dir": str(data), "token_budget": 16384,
        "block_size": 512, "n_probe": 4, "n_research": 8, "n_heldout": 8,
        "experiments": 4, "max_agent_turns": 40, "working_set_size": 5,
        "keep_epsilon": 0.0, "base_research_seed": 42, "model": "scripted",
    }


def new_traj(cfg, tmp_path, condition="text", pair="01"):
    return runner.make_trajectory(cfg, pair, condition, tmp_path / "runs")


def edit(traj, old, new, path="train.py"):
    assert runner.apply_patch(traj, path, old, new) == {"ok": True}


def score_to(traj, value):
    ws = traj.root / "workspace"
    cur = _SCORE.search((ws / "train.py").read_text()).group(0)
    edit(traj, cur, f"SCORE = {value:.6f}")


# --- baseline and incumbent -------------------------------------------------

def test_baseline_is_incumbent_with_both_files(cfg, tmp_path):
    t = new_traj(cfg, tmp_path)
    ws = t.root / "workspace"
    assert t.incumbent_run_id == "run_000" and t.pending_run_id is None
    for n in runner.EDITABLE:
        assert (t.root / "best" / n).read_text() == (ws / n).read_text()
    rows = state.private_tsv_path(t).read_text().splitlines()
    assert rows[0] == state.TSV_HEADER and rows[1].split("\t")[3] == "keep"


def test_immutable_modules_are_in_workspace(cfg, tmp_path):
    t = new_traj(cfg, tmp_path)
    for n in runner.IMMUTABLE_FILES:
        assert (t.root / "workspace" / n).is_file()


def test_pending_lock_only_inspect(cfg, tmp_path):
    t = new_traj(cfg, tmp_path)
    score_to(t, 2.9)
    assert agent.dispatch(t, "run_experiment", {"description": "lower"})["status"] == "completed"
    for name, args in [("shell", {"command": "ls"}),
                       ("apply_patch", {"path": "train.py", "old_str": "a", "new_str": "b"}),
                       ("run_experiment", {"description": "again"})]:
        assert "inspect pending" in agent.dispatch(t, name, args)["error"]
    assert "content" in agent.dispatch(t, "inspect_run", {"run_ids": ["run_001"]})
    assert t.pending_run_id is None


def test_better_candidate_keeps_both_files(cfg, tmp_path):
    t = new_traj(cfg, tmp_path)
    score_to(t, 2.9)
    edit(t, "WIDTH = 1", "WIDTH = 2", path="model.py")
    runner.run_experiment(t, description="wider and lower")
    runner.inspect_run(t, {"run_ids": ["run_001"]})
    assert t.incumbent_run_id == "run_001"
    for n in runner.EDITABLE:
        assert (t.root / "best" / n).read_text() == (t.root / "snapshots" / "run_001" / n).read_text()
    assert "WIDTH = 2" in (t.root / "workspace" / "model.py").read_text()


def test_worse_or_equal_reverts_both_files(cfg, tmp_path):
    t = new_traj(cfg, tmp_path)
    for value in (3.0, 3.1):
        score_to(t, value)
        edit(t, "WIDTH = 1", "WIDTH = 9", path="model.py")
        runner.run_experiment(t, description=f"score {value}")
        runner.inspect_run(t, {"run_ids": [t.scored_run_ids[-1]]})
        assert t.incumbent_run_id == "run_000"
        ws = t.root / "workspace"
        assert "WIDTH = 1" in (ws / "model.py").read_text(), "model.py must revert with train.py"
        assert "SCORE = 3.000000" in (ws / "train.py").read_text()
    statuses = [r.split("\t")[3] for r in state.private_tsv_path(t).read_text().splitlines()[1:]]
    assert statuses == ["keep", "discard", "discard"]


@pytest.mark.parametrize("candidate,epsilon,kept", [
    (2.999, 0.002, False),   # improvement 0.001 < epsilon
    (2.997, 0.002, True),    # improvement 0.003 > epsilon
    (2.998, 0.002, False),   # improvement == epsilon: ties never keep
    (2.9999999, 0.0, False), # sub-display difference cannot keep
])
def test_keep_epsilon(cfg, tmp_path, candidate, epsilon, kept):
    cfg = {**cfg, "keep_epsilon": epsilon}
    t = new_traj(cfg, tmp_path)
    score_to(t, candidate)
    runner.run_experiment(t, description="eps")
    runner.inspect_run(t, {"run_ids": ["run_001"]})
    assert (t.incumbent_run_id == "run_001") is kept


def test_crash_restores_incumbent_and_exposes_nothing(cfg, tmp_path):
    t = new_traj(cfg, tmp_path)
    edit(t, 'STATUS = "completed"', 'STATUS = "failed"')
    out = runner.run_experiment(t, description="break it")
    assert out["status"] == "failed" and "research_val_loss" not in out["error"] and "2.5" not in out["error"] and "boom" in out["error"]
    runner.inspect_run(t, {"run_ids": ["run_001"]})
    assert t.incumbent_run_id == "run_000"
    assert 'STATUS = "completed"' in (t.root / "workspace" / "train.py").read_text()
    ev = runner.inspect_query(t.store, ["run_001"])
    assert ev.runs[0].bins == () and ev.runs[0].final.research_val_loss is None
    assert state.private_tsv_path(t).read_text().splitlines()[-1].split("\t")[3] == "crash"


def test_success_payload_has_no_metrics(cfg, tmp_path):
    t = new_traj(cfg, tmp_path)
    score_to(t, 2.5)
    out = runner.run_experiment(t, description="x")
    assert set(out) == {"run_id", "status"}


def test_budget_exhaustion_rejects(cfg, tmp_path):
    t = new_traj(cfg, tmp_path)
    for i in range(cfg["experiments"]):
        runner.run_experiment(t, description=f"try {i}")
        runner.inspect_run(t, {"run_ids": [t.scored_run_ids[-1]]})
    assert runner.run_experiment(t, description="one more")["status"] == "rejected"


def test_uninspected_at_finish_cannot_become_best(cfg, tmp_path):
    t = new_traj(cfg, tmp_path)
    score_to(t, 1.0)
    runner.run_experiment(t, description="great but never looked at")
    runner.finish(t)
    assert t.incumbent_run_id == "run_000"
    assert "SCORE = 3.000000" in (t.root / "best" / "train.py").read_text()


def test_failed_render_does_not_resolve(cfg, tmp_path, monkeypatch):
    t = new_traj(cfg, tmp_path)
    score_to(t, 2.0)
    runner.run_experiment(t, description="x")
    monkeypatch.setattr(runner, "render", lambda *a, **k: (_ for _ in ()).throw(OSError("disk full")))
    assert "render failed" in runner.inspect_run(t, {"run_ids": ["run_001"]})["error"]
    assert t.pending_run_id == "run_001" and t.incumbent_run_id == "run_000"


def test_rejected_query_leaves_no_trace(cfg, tmp_path):
    t = new_traj(cfg, tmp_path)
    runner.run_experiment(t, description="x")
    before = (t.root / "events.jsonl").read_text()
    out = runner.inspect_run(t, {"run_ids": [f"run_{i:03d}" for i in range(6)]})
    assert "at most 5" in out["error"]
    assert (t.root / "events.jsonl").read_text() == before and t.pending_run_id == "run_001"


# --- patch allowlist --------------------------------------------------------

@pytest.mark.parametrize("path,ok", [
    ("train.py", True), ("model.py", True), ("scratch/notes.md", True),
    ("task_config.py", False), ("stream.py", False), ("harness_rt.py", False), ("wire.py", False),
    ("results.tsv", False), ("scratch", False), ("sub/train.py", False),
    ("../train.py", False), ("/etc/passwd", False), (".git/config", False),
])
def test_apply_patch_allowlist(cfg, tmp_path, path, ok):
    t = new_traj(cfg, tmp_path)
    ws = t.root / "workspace"
    target = ws / path if not Path(path).is_absolute() else Path(path)
    if ok and path.startswith("scratch/"):
        target.write_text("hello")
    out = runner.apply_patch(t, path, "SCORE" if path == "train.py" else ("WIDTH" if path == "model.py" else "hello"), "X")
    if ok:
        assert out == {"ok": True}
    else:
        assert "error" in out and out["error"] != "old_str not found"


# --- classification ---------------------------------------------------------

GOOD = {"score_key": "research_val_loss", "research_val_loss": 3.0, "tokens_served": 16384, "exhausted": True,
        "runtime_seconds": 10.0, "start_received": True, "rejections": [], "contract_violations": []}
BINS = tuple(range(N_BINS))


@pytest.mark.parametrize("rc,hung,service,bins,expected", [
    (0, False, GOOD, BINS, "completed"),
    (124, True, GOOD, BINS, "hang"),
    (1, False, {"research_val_loss": None, "rejections": ["ProtocolError: SCORE before the token budget was consumed"]}, (), "invalid_budget"),
    (1, False, None, (), "failed"),
    (0, False, None, BINS, "invalid_evaluation"),
    (0, False, {**GOOD, "research_val_loss": None, "reason": "nonfinite_logits"}, BINS, "invalid_evaluation"),
    (1, False, {**GOOD, "eval_state_mutations": [{"phase": "probe", "point": 3}]}, BINS, "invalid_evaluation"),
    (0, False, {**GOOD, "eval_state_mutations": [{"phase": "score"}]}, BINS, "invalid_evaluation"),
    (0, False, {**GOOD, "tokens_served": 8192, "exhausted": False}, BINS, "invalid_budget"),
    (1, False, {**GOOD, "contract_violations": [{"rule": "one_pass", "detail": "2 backward"}]}, BINS, "invalid_contract"),
    (0, False, {**GOOD, "runtime_seconds": 10 ** 6}, BINS, "completed"),   # runtime never decides validity
    (0, False, GOOD, BINS[:-1], "invalid_telemetry"),
])
def test_classify(rc, hung, service, bins, expected):
    assert runner.classify(rc, hung, service, bins, 16384) == expected


def test_sanitize_strips_scores_keeps_traceback():
    raw = ('Traceback (most recent call last):\n  File "train.py", line 9\n'
           '    loss.backward()\nRuntimeError: CUDA out of memory\n'
           'probe probe_loss 2.87\nfinal research_val_loss 2.91\n{"bin": 3, "train_loss_mean": 4.1}\n')
    out = runner.sanitize_error(raw)
    assert "CUDA out of memory" in out and "loss.backward()" in out
    assert "2.87" not in out and "2.91" not in out and '"bin"' not in out


# --- context policy ---------------------------------------------------------

def _inspect_script(n_runs: int) -> list:
    turns = []
    for i in range(1, n_runs + 1):
        turns.append([{"name": "apply_patch", "arguments": {
            "path": "train.py", "old_str": "SCORE = ", "new_str": "SCORE = "}},
            {"name": "run_experiment", "arguments": {"description": f"idea {i}"}},
            {"name": "inspect_run", "arguments": {"run_ids": [f"run_{i:03d}", "run_000"]}}])
    return turns


def _events(t) -> list[dict]:
    return [json.loads(l) for l in (t.root / "events.jsonl").read_text().splitlines()]


def _final_items(t, cfg, script) -> list:
    client = ScriptedClient(script)
    captured = {}
    real = client.respond
    def respond(items, tools):
        captured["items"] = copy.deepcopy(items)
        return real(items, tools)
    client.respond = respond
    agent.run_loop(t, runner.fill_prompt("go {experiments}", cfg), client)
    return captured["items"]


@pytest.mark.parametrize("condition", ["text", "vision"])
def test_repeated_inspects_of_one_run_are_stubbed(cfg, tmp_path, condition):
    """Cover-once: a run is carried richly at most once; older copies expire."""
    cfg = {**cfg, "experiments": 1}
    t = new_traj(cfg, tmp_path, condition)
    script = [[{"name": "inspect_run", "arguments": {"run_ids": ["run_000"]}}] for _ in range(5)]
    items = _final_items(t, cfg, script)
    outs = [it for it in items if isinstance(it, dict) and it.get("type") == "function_call_output"]
    stubs = [o for o in outs if o["output"] == agent.INSPECT_EXPIRED_STUB]
    rich = [o for o in outs if o["output"] != agent.INSPECT_EXPIRED_STUB]
    # By the last request all five outputs have been shown: one rich copy survives.
    assert len(stubs) == 4 and len(rich) == 1


@pytest.mark.parametrize("condition", ["text", "vision"])
def test_partially_covered_inspects_are_rehydrated(cfg, tmp_path, condition):
    """An older multi-run inspect that still carries an uncovered resident run
    is re-rendered down to that run, not thrown away."""
    cfg = {**cfg, "experiments": 3}
    t = new_traj(cfg, tmp_path, condition)
    _final_items(t, cfg, _inspect_script(3))
    ctx = [e for e in _events(t) if e["type"] == "context_state"]
    assert any(e["rehydrated_run_ids"] for e in ctx)
    assert all(len(e["rich_run_ids"]) == len(set(e["rich_run_ids"])) <= cfg["working_set_size"] for e in ctx)


def test_working_sets_match_across_conditions(cfg, tmp_path):
    ids = {}
    for cond in ("text", "vision"):
        t = new_traj(cfg, tmp_path / cond, cond)
        agent.run_loop(t, "go", ScriptedClient(_inspect_script(4)))
        ids[cond] = state.working_set_run_ids(t)
    assert ids["text"] == ids["vision"]


# --- exact resume -----------------------------------------------------------

def _resume_script() -> list:
    s = _inspect_script(3)
    s.insert(1, [{"name": "shell", "arguments": {"command": "true"}}])  # a non-experiment turn
    return s


def _snapshot(t, items) -> dict:
    runs_dir = str(t.root.parent)
    raw = (t.root / "events.jsonl").read_text().replace(runs_dir, "<RUNS>")
    events = [json.loads(l) for l in raw.splitlines()]
    for e in events:
        e.pop("timestamp", None)
    return {
        "items": json.dumps(items, sort_keys=True),
        "state": {f: getattr(t, f) for f in runner.STATE_FIELDS},
        "working_set": state.working_set_run_ids(t),
        "events": events,
        "tsv": state.private_tsv_path(t).read_text(),
        "workspace": {n: (t.root / "workspace" / n).read_text() for n in runner.EDITABLE},
        "best": {n: (t.root / "best" / n).read_text() for n in runner.EDITABLE},
        "store": sorted(t.store),
        "transcript": (t.root / "private" / "transcript.jsonl").read_text(),
    }


def _drive(t, client, resume_state=None):
    """run_loop with the final item list captured."""
    captured = {}
    real = client.respond

    def respond(items, tools):
        captured["items"] = items
        return real(items, tools)

    client.respond = respond
    agent.run_loop(t, "go", client, resume_state=resume_state)
    return captured["items"]


@pytest.fixture
def no_shell(monkeypatch):
    monkeypatch.setattr(runner, "shell", lambda traj, command, timeout=120: {"exit_code": 0, "stdout": "", "stderr": ""})


@pytest.mark.parametrize("condition", ["text", "vision"])
@pytest.mark.parametrize("where", ["between_turns", "mid_tool"])
def test_resume_reconstructs_exact_state(cfg, tmp_path, condition, where, no_shell):
    cfg = {**cfg, "experiments": 3}
    control = new_traj(cfg, tmp_path / "control", condition)
    control_items = _drive(control, ScriptedClient(_resume_script()))
    want = _snapshot(control, control_items)

    runs = tmp_path / "interrupted" / "runs"
    t = runner.make_trajectory(cfg, "01", condition, runs)
    client = ScriptedClient(_resume_script())
    if where == "between_turns":
        real = client.respond
        def respond(items, tools):
            if client.i == 3:
                raise Boom("quota exhausted")
            return real(items, tools)
        client.respond = respond
    else:
        fake_execute.explode_on = "run_002"
    with pytest.raises(Boom):
        agent.run_loop(t, "go", client)

    t2, st = agent.resume_trajectory(cfg, "01", condition, runs)
    resumed = ScriptedClient(_resume_script())
    resumed.skip_to(st["turn"] + 1)
    items = _drive(t2, resumed, resume_state=st)
    got = _snapshot(t2, items)

    for key in want:
        if key == "events":
            strip = lambda evs: [{k: v for k, v in e.items() if k not in ("wall_seconds",)} for e in evs]
            assert strip(got[key]) == strip(want[key]), "event log diverged"
        else:
            assert got[key] == want[key], f"{key} diverged after resume"
    assert (runs / "pair01_" f"{condition}" / "private" / "resumes.jsonl").exists()


def test_launch_provenance_is_captured_once_and_survives_resume(cfg, tmp_path, no_shell, monkeypatch):
    """The manifest records the source state at launch, carried through checkpoints,
    never HEAD at manifest-write time."""
    import run as run_mod
    cfg = {**cfg, "experiments": 3}
    runs = tmp_path / "runs"
    t = runner.make_trajectory(cfg, "01", "text", runs)
    t.launch_provenance = {"git_sha": "a" * 40, "tags": ["v1.0"], "tree_dirty": False}
    client = ScriptedClient(_resume_script())
    real = client.respond

    def respond(items, tools):
        if client.i == 3:
            raise Boom("quota exhausted")
        return real(items, tools)
    client.respond = respond
    with pytest.raises(Boom):
        agent.run_loop(t, "go", client)

    t2, st = agent.resume_trajectory(cfg, "01", "text", runs)
    assert t2.launch_provenance == t.launch_provenance
    t2.resume_provenance = list(t2.resume_provenance or []) + [{"git_sha": "b" * 40}]
    resumed = ScriptedClient(_resume_script())
    resumed.skip_to(st["turn"] + 1)
    _drive(t2, resumed, resume_state=st)

    for name in ("sandbox_version", "image_sha256"):
        monkeypatch.setattr(run_mod.sandbox, name, lambda: "x")
    monkeypatch.setattr(runner, "source_provenance", lambda repo: pytest.fail("manifest must not re-query git"))
    run_mod.write_manifest(t2, {**cfg, "n_heldout": 8, "seq_multiple": 1})
    man = json.loads((t2.root / "manifest.json").read_text())
    assert man["launch_provenance"]["git_sha"] == "a" * 40
    assert man["launch_provenance"]["tags"] == ["v1.0"]
    assert man["resume_provenance"] == [{"git_sha": "b" * 40}]


def test_source_provenance_reports_commit_and_dirty_state():
    prov = runner.source_provenance(ROOT)
    if prov["git_sha"] is None:
        pytest.skip("not inside a git checkout with commits")
    assert len(prov["git_sha"]) == 40
    assert isinstance(prov["tags"], list) and prov["tree_dirty"] in (True, False)


def test_api_token_cap_stops_the_arm(cfg, tmp_path):
    """Spend guard: once cumulative input tokens reach the cap, the arm ends
    cleanly and is marked truncated."""
    cfg = {**cfg, "experiments": 5, "api_input_token_cap": 2500}
    t = new_traj(cfg, tmp_path)
    client = ScriptedClient([[{"name": "inspect_run", "arguments": {"run_ids": ["run_000"]}}]] * 10)
    real = client.respond

    def respond(items, tools):
        r = real(items, tools)
        r.usage = {"input_tokens": 1000, "output_tokens": 10}
        return r

    client.respond = respond
    agent.run_loop(t, "go", client)
    ev = _events(t)
    assert sum(1 for e in ev if e["type"] == "api_usage") == 3
    assert any(e["type"] == "api_token_cap" for e in ev) and t.truncated
    assert ev[-1]["type"] == "termination"


def test_token_cap_grants_inspection_of_pending_run(cfg, tmp_path):
    """The cap must not throw away a finished experiment: a pending run gets
    one turn to be inspected, and no new experiment may start meanwhile."""
    cfg = {**cfg, "experiments": 5, "api_input_token_cap": 1500}
    t = new_traj(cfg, tmp_path)
    script = [
        [{"name": "apply_patch", "arguments": {"path": "train.py", "old_str": "SCORE = 3.000000", "new_str": "SCORE = 2.500000"}},
         {"name": "run_experiment", "arguments": {"description": "better"}}],          # turn 0: 1000 tok
        [{"name": "shell", "arguments": {"command": "true"}}],                           # turn 1: blocked by pending lock, 2000 tok -> cap
        [{"name": "inspect_run", "arguments": {"run_ids": ["run_001"]}},
         {"name": "run_experiment", "arguments": {"description": "sneak one in"}}],      # grace turn
        [{"name": "inspect_run", "arguments": {"run_ids": ["run_000"]}}],                # must never happen
    ]
    client = ScriptedClient(script)
    real = client.respond
    def respond(items, tools):
        r = real(items, tools)
        r.usage = {"input_tokens": 1000, "output_tokens": 5}
        return r
    client.respond = respond
    agent.run_loop(t, "go", client)
    ev = _events(t)
    cap = [e for e in ev if e["type"] == "api_token_cap"]
    assert len(cap) == 1 and cap[0]["inspection_grace"] and cap[0]["pending_run_id"] == "run_001"
    assert sum(e["type"] == "api_usage" for e in ev) == 3
    assert t.incumbent_run_id == "run_001", "the pending run was inspected and kept"
    rejected = [e for e in ev if e["type"] == "tool_result" and e.get("status") == "rejected"]
    assert rejected and t.attempts == 1 and t.truncated


@pytest.mark.parametrize("condition", ["text", "vision"])
def test_transcript_records_every_context_entry(cfg, tmp_path, condition):
    cfg = {**cfg, "experiments": 2}
    t = new_traj(cfg, tmp_path, condition)
    _final_items(t, cfg, _inspect_script(2))
    rows = [json.loads(l) for l in (t.root / "private" / "transcript.jsonl").read_text().splitlines()]
    kinds = [r["kind"] for r in rows]
    assert kinds[0] == "prompt" and "response" in kinds and "tool_output" in kinds
    assert t.transcript_lines == len(rows)
    outputs = [r for r in rows if r["kind"] == "tool_output" and r["name"] == "inspect_run"]
    assert outputs
    blob = json.dumps(outputs)
    if condition == "vision":
        assert "blob:" in blob and "data:image" not in blob, "images must be stored as blobs"
    else:
        assert "TRAINING HISTORY" in blob and "blob:" not in blob


# --- evidence reaches the model as native content --------------------

@pytest.mark.parametrize("condition", ["text", "vision"])
def test_inspect_output_is_native_content_not_json(cfg, tmp_path, condition, no_shell):
    cfg = {**cfg, "experiments": 1}
    t = new_traj(cfg, tmp_path, condition)
    items = _final_items(t, cfg, [[{"name": "inspect_run", "arguments": {"run_ids": ["run_000"]}}],
                                  [{"name": "shell", "arguments": {"command": "true"}}]])
    outs = [it for it in items if isinstance(it, dict) and it.get("type") == "function_call_output"]
    inspect_out = outs[0]["output"]
    assert isinstance(inspect_out, list), "evidence must be a content-part list, not a serialized string"
    if condition == "text":
        assert len(inspect_out) == 1 and inspect_out[0]["type"] == "input_text"
        body = inspect_out[0]["text"]
        assert body.startswith("RUN run_000\n") and "\n" in body and "\\n" not in body
        assert not body.lstrip().startswith("{") and '"content"' not in body
        assert "TRAINING HISTORY" in body
    else:
        assert inspect_out[0] == {"type": "input_text", "text": agent.VISION_STATUS}
        assert [p["type"] for p in inspect_out[1:]] == ["input_image"] * 3
    # Non-evidence tool results are the same JSON text in both conditions.
    assert isinstance(outs[1]["output"], str) and json.loads(outs[1]["output"])


def test_tool_schemas_do_not_depend_on_condition():
    """One TOOLS list serves both arms; nothing in it names a representation."""
    blob = json.dumps(agent.TOOLS, sort_keys=True).lower()
    for word in ("image", "plot", "figure", "table", "text condition", "vision"):
        assert word not in blob, word


# --- model reproducibility metadata ----------------------------------

def test_route_info_keeps_model_metadata_and_never_credentials():
    class R:
        model = "gpt-5.6-sol-2026-08-01"
        service_tier = "default"
        temperature = 1.0
        top_p = 1.0
        class reasoning:
            effort = "medium"
    headers = {"authorization": "Bearer SECRET2", "openai-organization": "org-SECRET3",
               "openai-processing-ms": "812", "x-request-id": "req_1", "set-cookie": "SECRET4"}
    info = agent.route_info(R(), headers)
    assert info["served_model"] == "gpt-5.6-sol-2026-08-01" and info["reasoning_effort"] == "medium"
    assert info["route_headers"]["openai-processing-ms"] == "812"
    assert "SECRET" not in json.dumps(info)


def test_served_models_are_tracked_per_arm(cfg, tmp_path):
    t = new_traj(cfg, tmp_path)
    client = ScriptedClient([[{"name": "inspect_run", "arguments": {"run_ids": ["run_000"]}}]] * 2)
    client.last_route = {"served_model": "model-A", "route_headers": {}}
    client.base_url = "https://example.test/v1"
    agent.run_loop(t, "go", client)
    assert t.served_models == ["model-A"] and t.served_routes == ["direct:example.test"]
    usage = [e for e in _events(t) if e["type"] == "api_usage"]
    assert all(e["route"]["served_model"] == "model-A" for e in usage)


# --- batch granularity / partial updates -----------------------------

def _hyper(path: Path, name: str) -> int:
    m = re.search(rf"^{name}\s*=\s*(\d+)", path.read_text(), re.M)
    return int(m.group(1))


def test_baseline_batch_divides_served_stream():
    """With the default seq_multiple, the baseline never produces a ragged final
    optimizer update, at any token budget the config could choose."""
    b = ROOT / "task" / "baseline" / "train.py"
    per_step = _hyper(b, "micro_batch_size") * _hyper(b, "grad_accum_steps")
    for budget in (5_000_000, 20_000_000, 50_000_000, 63_000_000, 160_000_000):
        served = runner.served_token_budget({"token_budget": budget, "block_size": 512, "seq_multiple": 256}) // 512
        assert served % per_step == 0, (budget, served, per_step)


def test_tiny_baseline_differs_only_in_hyperparameters():
    """The test fixture trains with the same loop as the real baseline."""
    a = (ROOT / "task" / "baseline" / "train.py").read_text().splitlines()
    b = (ROOT / "tests" / "fixtures" / "tiny_baseline" / "train.py").read_text().splitlines()
    import difflib
    changed = [l for l in difflib.unified_diff(a, b, lineterm="", n=0)
               if l.startswith(("+", "-")) and not l.startswith(("+++", "---"))]
    allowed = re.compile(r"^[+-]\s*(micro_batch_size|grad_accum_steps|n_layer|n_head|n_embd|dropout|bias|"
                         r"learning_rate|min_lr_frac|warmup_frac|weight_decay|beta1|grad_clip|compile_model)\b")
    assert all(allowed.match(l) for l in changed), [l for l in changed if not allowed.match(l)]
    assert (ROOT / "task" / "baseline" / "model.py").read_text() == (ROOT / "tests" / "fixtures" / "tiny_baseline" / "model.py").read_text()


def test_paper_pairs_keep_their_condition_order():
    import yaml
    cfg = yaml.safe_load((ROOT / "config.yaml").read_text())
    orders = {p: runner.pair_condition_order(str(p), cfg) for p in range(4, 10)}
    assert orders == {4: ("text", "vision"), 5: ("vision", "text"), 6: ("text", "vision"),
                      7: ("vision", "text"), 8: ("text", "vision"), 9: ("vision", "text")}
    assert [runner.research_seed(cfg, str(p)) for p in (4, 5, 6)] == [45, 46, 47]
    assert runner.pair_condition_order("11") == ("text", "vision")
