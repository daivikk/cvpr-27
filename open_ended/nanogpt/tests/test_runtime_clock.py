"""Runtime is measured on an immutable clock -- START from the read-only entry
wrapper, before any editable code, to the end of final scoring -- and is TELEMETRY
ONLY: no runtime quantity can change a run's validity.

Every scenario runs the real entry wrapper, the real task service and the real
TrainingClock (no containers); the live-container check is in test_isolation.py.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))

from harness import runner  # noqa: E402
from harness.evidence import N_BINS  # noqa: E402
from test_binning import run_scenario  # noqa: E402
from test_service import BLOCK, Client, build_dataset  # noqa: E402
import wire  # noqa: E402

BUDGET = 64 * BLOCK
TOL = 0.25


@pytest.fixture
def data_dir(tmp_path):
    return build_dataset(tmp_path)


def _run(tmp_path, data_dir, name, **kw):
    env = {k: str(v) for k, v in kw.pop("env", {}).items()}
    return run_scenario(tmp_path / name, data_dir, token_budget=BUDGET, seqs_per_step=4,
                        extra_env=env, return_all=True, **kw)


def _partition_ok(svc):
    parts = svc["pre_hello_seconds"] + svc["training_seconds"] + svc["eval_seconds"]
    assert parts == pytest.approx(svc["runtime_seconds"], abs=0.05), svc


@pytest.mark.parametrize("knob", ["FAKE_SLEEP_IMPORT", "FAKE_SLEEP_BEFORE_CLOCK", "FAKE_SLEEP_BEFORE_NEXT",
                                  "FAKE_SLEEP_FIRST_STEP"])
def test_candidate_controlled_work_is_measured(tmp_path, data_dir, knob):
    """Import-time work, work before TrainingClock/HELLO, work before the first NEXT
    and a lazy-compile first-step cost all land in the runtime partition."""
    svc = _run(tmp_path, data_dir, knob, env={knob: 2.0})["service"]
    assert svc["research_val_loss"] is not None and svc["start_received"]
    _partition_ok(svc)
    part = "pre_hello_seconds" if knob in ("FAKE_SLEEP_IMPORT", "FAKE_SLEEP_BEFORE_CLOCK") else "training_seconds"
    assert svc[part] >= 2.0 - TOL, (knob, part, svc[part])


def test_probes_and_final_scoring_are_measured(tmp_path, data_dir):
    svc = _run(tmp_path, data_dir, "eval", env={"FAKE_SLEEP_EVAL": 0.1})["service"]
    assert len(svc["probes"]) == 16 and svc["research_val_loss"] is not None
    assert svc["eval_seconds"] >= 17 * 0.1 - TOL
    _partition_ok(svc)


def test_service_preload_and_pre_ready_time_are_not_measured(tmp_path, data_dir):
    import time
    t0 = time.time()
    out = _run(tmp_path, data_dir, "late_service", trainer_delay=3.0)
    total = time.time() - t0
    svc = out["service"]
    assert out["trainer"].returncode == 0, out["trainer"].stderr[-2000:]
    assert svc["runtime_seconds"] <= total - 3.0 + TOL, (svc["runtime_seconds"], total)
    assert svc["data_load_seconds"] is not None and svc["ready_to_start_seconds"] >= 0
    _partition_ok(svc)


def test_editable_code_cannot_reissue_or_reset_start(tmp_path, data_dir):
    out = _run(tmp_path, data_dir, "forge", env={"FAKE_FORGE_START": 1, "FAKE_SLEEP_BEFORE_CLOCK": 2.0})
    svc = out["service"]
    assert "FORGED START ACCEPTED" not in out["trainer"].stdout
    assert "START already received" in out["trainer"].stdout
    assert any("START already received" in r for r in svc["rejections"])
    assert svc["research_val_loss"] is not None
    assert svc["pre_hello_seconds"] >= 2.0 - TOL, "the clock was not reset"
    _partition_ok(svc)


def test_only_one_start_and_nothing_before_start(tmp_path, data_dir):
    c = Client(tmp_path / "svc", data_dir, token_budget=8 * BLOCK)
    wire.write_json(c.fout, wire.OP_HELLO, {})
    with pytest.raises(wire.WireError, match="START first"):
        wire.read_json(c.fin)
    wire.write_json(c.fout, wire.OP_NEXT, {"n": 8})
    with pytest.raises(wire.WireError, match="START first"):
        wire.read_json(c.fin)
    c.start()
    with pytest.raises(wire.WireError, match="START already received"):
        c.start()
    c.hello(start=False)
    assert c.drain() == 8 * BLOCK
    c.close()
    assert c.service_json()["start_received"]


def test_no_wall_clock_validity_rule_exists():
    """Runtime is telemetry only: no guard in config, service, runner or classify."""
    import inspect
    import yaml
    cfg = yaml.safe_load((ROOT / "config.yaml").read_text())
    assert "wall_guard_seconds" not in cfg and "wall_guard_factor" not in cfg
    assert list(inspect.signature(runner.classify).parameters) == ["train_rc", "hung", "service", "bins", "token_budget"]
    svc_src = (ROOT / "task" / "service" / "service.py").read_text()
    assert "WALL_GUARD" not in svc_src and "guard_exceeded" not in svc_src
    assert not hasattr(runner, "resolve_wall_guard")
    env = {**runner.run_env(cfg, 1), **runner.contract_env(cfg)}
    assert not any("GUARD" in k for k in env)


GOOD = {"score_key": "research_val_loss", "research_val_loss": 3.0, "tokens_served": 16384, "exhausted": True,
        "rejections": [], "start_received": True, "runtime_seconds": 10.0, "contract_violations": []}


@pytest.mark.parametrize("runtime", [1.0, 513.0, 5_000.0, 10 ** 6])
def test_status_is_independent_of_runtime(runtime):
    svc = {**GOOD, "runtime_seconds": runtime, "runtime_seconds_at_exit": runtime,
           "training_seconds": runtime * 0.7, "eval_seconds": runtime * 0.3}
    assert runner.classify(0, False, svc, tuple(range(N_BINS)), 16384) == "completed"


@pytest.mark.parametrize("service,hung,want", [
    (GOOD, False, "completed"),
    ({**GOOD, "research_val_loss": None}, True, "hang"),
    ({**GOOD, "contract_violations": [{"rule": "capacity", "detail": "x"}]}, False, "invalid_contract"),
    ({**GOOD, "tokens_served": 8192, "exhausted": False}, False, "invalid_budget"),   # fresh tokens, not time
])
def test_classification_is_deterministic(service, hung, want):
    rc = 0 if service.get("research_val_loss") is not None and not hung else 1
    assert runner.classify(rc, hung, service, tuple(range(N_BINS)), 16384) == want
