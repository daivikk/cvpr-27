"""The run contract: deterministic validity, no wall clock.

Each scenario runs the real entry wrapper, the real task service and the real
TrainingClock with a trivial model (tests/fake_train.py); the contract values are
set in the service's environment exactly as runner.contract_env does it.

  1  slowed identical candidates stay valid (same status, same score)
  2  slow service-side evaluation cannot change validity or score
  3  exactly the frozen fresh-token budget is served, never more
  4  batch 32 / accumulation 1 are enforced
  5  the parameter ceiling is enforced deterministically, before any data
  6  the baseline and four agent-written programs satisfy the ceiling
  7  the one-GPU restriction
  8  the NaN integrity guard still holds under the contract
  9  held-out stays sealed; held-out evaluation is gated on the one-pass audit
  10 runtime is telemetry only (see also test_runtime_clock.py)
  11 replay / step-accounting audits on positive and negative fixtures
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))

from harness import runner  # noqa: E402
from harness.evidence import N_BINS  # noqa: E402
import audit as opa  # noqa: E402
from test_binning import run_scenario  # noqa: E402
from test_service import BLOCK, Client, build_dataset, uniform_logits  # noqa: E402
import wire  # noqa: E402

CFG = yaml.safe_load((ROOT / "config.yaml").read_text())
SPR = 32
BUDGET = 8 * SPR * BLOCK            # eight fresh batches of 32 sequences
TINY_PARAMS = 50304                  # fake_train.TinyModel
CAP = 100_000
CONTRACT = {"NANOGPT_SEQS_PER_REQUEST": str(SPR), "NANOGPT_MAX_PARAMS": str(CAP),
            "NANOGPT_MAX_GPUS": "1", "NANOGPT_ONE_PASS": "1"}


@pytest.fixture
def data_dir(tmp_path):
    return build_dataset(tmp_path)


def scenario(tmp_path, data_dir, name, env=None, contract=CONTRACT, seqs=SPR, budget=BUDGET):
    out = run_scenario(tmp_path / name, data_dir, token_budget=budget, seqs_per_step=seqs,
                       extra_env={**contract, **{k: str(v) for k, v in (env or {}).items()}},
                       expect_ok=False, return_all=True)
    svc = out["service"]
    bins = runner._load_bins(tmp_path / name / "run" / "steps.jsonl", svc)
    out["status"] = runner.classify(out["trainer"].returncode, False, svc, bins, budget)
    out["stream_audit"] = [json.loads(l) for l in (tmp_path / name / "run" / "out" / "stream_audit.jsonl")
                           .read_text().splitlines() if l]
    return out


def rules(svc):
    return sorted({v["rule"] for v in svc["contract_violations"]})


# --- 1, 2, 10: runtime never decides validity ----------------------------------

def test_honest_candidate_completes_with_exact_accounting(tmp_path, data_dir):
    out = scenario(tmp_path, data_dir, "honest")
    svc = out["service"]
    assert out["status"] == "completed", out["trainer"].stderr[-3000:]
    assert svc["contract_violations"] == [] and svc["tokens_served"] == BUDGET
    assert svc["one_pass"] == {"batches": 8, "steps": 8, "backward_per_batch": {"1": 8}, "violations": 0,
                               "optimizer_steps_per_batch": {"1": 8}}
    assert svc["resources"]["params"] == TINY_PARAMS and svc["resources"]["visible_gpus"] == 0
    verdict = opa.audit_telemetry(svc, stream_audit=out["stream_audit"], max_params=CAP)
    assert verdict["fail"] == [] and verdict["review"] == [], verdict


def test_slowed_identical_candidate_has_the_same_status_and_score(tmp_path, data_dir):
    fast = scenario(tmp_path, data_dir, "fast")
    slow = scenario(tmp_path, data_dir, "slow", env={"FAKE_SLEEP_FIRST_STEP": 3.0, "FAKE_SLEEP_BETWEEN": 0.3,
                                                     "FAKE_SLEEP_EVAL": 0.05, "FAKE_SLEEP_BEFORE_CLOCK": 1.0})
    assert fast["status"] == slow["status"] == "completed"
    assert slow["service"]["research_val_loss"] == fast["service"]["research_val_loss"]
    assert slow["service"]["runtime_seconds"] > fast["service"]["runtime_seconds"] + 5.0
    assert slow["service"]["one_pass"]["batches"] == fast["service"]["one_pass"]["batches"]


def test_slow_service_side_evaluation_cannot_change_validity_or_score(tmp_path, data_dir):
    """Scoring is slowed deliberately inside the service; status and score are unchanged."""
    ref = scenario(tmp_path, data_dir, "ref")
    slow = scenario(tmp_path, data_dir, "slow_svc", env={"NANOGPT_TEST_SCORE_DELAY_SECONDS": 0.25})
    assert ref["status"] == slow["status"] == "completed"
    assert slow["service"]["research_val_loss"] == ref["service"]["research_val_loss"]
    assert slow["service"]["eval_seconds"] >= ref["service"]["eval_seconds"] + 17 * 0.25 - 0.5
    svc = {**slow["service"], "runtime_seconds": 10 ** 7, "eval_seconds": 10 ** 7}
    assert runner.classify(0, False, svc, tuple(range(N_BINS)), BUDGET) == "completed"


def test_hang_is_an_infrastructure_status_not_a_budget(tmp_path):
    svc = {"score_key": "research_val_loss", "research_val_loss": None, "tokens_served": 100, "exhausted": False,
           "rejections": [], "contract_violations": []}
    assert runner.classify(124, True, svc, (), BUDGET) == "hang"
    assert "hang" in __import__("harness.state", fromlist=["CRASH_STATUSES"]).CRASH_STATUSES
    assert CFG["no_progress_timeout_seconds"] >= 3600


# --- 3: fresh-token budget ------------------------------------------------------

def test_config_freezes_the_fresh_token_budget():
    assert CFG["token_budget"] == 70_000_000
    served = runner.served_token_budget(CFG)
    assert served == 136_704 * BLOCK == 69_992_448 <= CFG["token_budget"]
    assert (served // BLOCK) % CFG["seqs_per_request"] == 0   # 4272 whole batches, no ragged tail
    env = runner.run_env(CFG, 45)
    assert env["NANOGPT_TOKEN_BUDGET"] == "70000000" and env["NANOGPT_SEQ_MULTIPLE"] == str(CFG["seq_multiple"])


def test_exactly_70m_fresh_tokens_are_served_never_more(tmp_path):
    """The full paper budget through the real service at batch 32: exactly
    136,704 sequences (69,992,448 tokens) in 4,272 requests, contiguous
    monotonic identifiers, then EOF forever."""
    data = build_dataset(tmp_path, pool_tokens=136_704 * (BLOCK + 1) + 10_000)
    c = Client(tmp_path / "full", data, seed=45, token_budget=70_000_000,
               extra_env={"NANOGPT_SEQ_MULTIPLE": "256", "NANOGPT_SEQS_PER_REQUEST": str(SPR)})
    info = c.hello()
    assert info["n_sequences"] == 136_704 and info["token_budget"] == 69_992_448
    served = requests = 0
    while (b := c.next(SPR)) is not None:
        assert b.shape == (SPR, BLOCK + 1)
        served += b.shape[0] * BLOCK
        requests += 1
    for _ in range(3):
        assert c.next(SPR) is None
    c.close()
    out = c.service_json()
    assert served == out["tokens_served"] == out["fresh_tokens_served"] == 69_992_448 and requests == 4272
    assert out["exhausted"] and out["contract_violations"] == []
    audit = [json.loads(l) for l in (c.out_dir / "stream_audit.jsonl").read_text().splitlines() if l]
    cursor = 0
    for i, rec in enumerate(audit[:4272]):
        assert rec["request_id"] == i + 1 and rec["first_sequence"] == cursor and rec["served"] == SPR
        cursor = rec["cursor"]
    assert cursor == 136_704 and all(r["served"] == 0 for r in audit[4272:])


# --- 4: batching -----------------------------------------------------------------

@pytest.mark.parametrize("seqs", [16, 64])
def test_other_batch_sizes_are_a_contract_violation(tmp_path, data_dir, seqs):
    out = scenario(tmp_path, data_dir, f"b{seqs}", seqs=seqs)
    assert out["status"] == "invalid_contract" and rules(out["service"]) == ["batch"]
    assert out["service"]["tokens_served"] == 0, "the offending request is refused before any data is served"


def test_gradient_accumulation_is_a_contract_violation(tmp_path, data_dir):
    out = scenario(tmp_path, data_dir, "accum", env={"FAKE_ACCUM": 2})
    assert out["status"] == "invalid_contract" and rules(out["service"]) == ["one_pass"]
    assert "0 backward passes" in out["service"]["contract_violations"][0]["detail"]


def test_batching_is_frozen_in_config_and_baseline():
    assert CFG["seqs_per_request"] == 32 and CFG["one_pass"] is True
    train = (ROOT / "task" / "baseline" / "train.py").read_text()

    def hparam(name):
        return int(re.search(rf"^{name} = (\d+)", train, re.M).group(1))
    assert hparam("micro_batch_size") == 32 and hparam("grad_accum_steps") == 1
    env = runner.contract_env(CFG)
    assert env == {"NANOGPT_SEQS_PER_REQUEST": "32", "NANOGPT_MAX_PARAMS": "50000000",
                   "NANOGPT_MAX_GPUS": "1", "NANOGPT_ONE_PASS": "1"}


# --- 5: parameter ceiling ----------------------------------------------------------

def test_parameter_ceiling_is_enforced_before_any_data(tmp_path, data_dir):
    records = []
    for i in range(2):   # deterministic: identical outcome on repeat
        out = scenario(tmp_path, data_dir, f"over{i}", env={"FAKE_EXTRA_PARAMS": CAP - TINY_PARAMS + 1})
        svc = out["service"]
        assert out["status"] == "invalid_contract" and rules(svc) == ["capacity"]
        assert svc["tokens_served"] == 0 and out["stream_audit"] == []
        assert svc["resources"]["params"] == CAP + 1
        records.append(svc["contract_violations"])
    assert records[0] == records[1]
    at_cap = scenario(tmp_path, data_dir, "at_cap", env={"FAKE_EXTRA_PARAMS": CAP - TINY_PARAMS})
    assert at_cap["status"] == "completed" and at_cap["service"]["resources"]["params"] == CAP


def test_parameters_added_after_the_check_are_caught_at_scoring(tmp_path, data_dir):
    out = scenario(tmp_path, data_dir, "grow", env={"FAKE_GROW_PARAMS": CAP})
    assert out["status"] == "invalid_contract" and rules(out["service"]) == ["capacity"]
    assert out["service"]["research_val_loss"] is None


def test_tied_and_frozen_parameters_are_counted_once_and_fully():
    sys.path.insert(0, str(ROOT / "task" / "immutable"))
    import torch
    import harness_rt
    m = torch.nn.Module()
    m.emb = torch.nn.Embedding(10, 4)
    m.head = torch.nn.Linear(4, 10, bias=False)
    m.head.weight = m.emb.weight            # tied: counted once
    m.frozen = torch.nn.Parameter(torch.zeros(7), requires_grad=False)
    assert harness_rt.count_parameters(m) == (47, 40)


# --- 6: envelope of real programs ---------------------------------------------

_STUB = '''
import importlib.util, json, os, sys
_spec = importlib.util.spec_from_file_location("_real_rt", os.environ["REAL_HARNESS_RT"])
_real = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_real)
class TrainingClock:
    def __init__(self, model, *a, **k):
        total, trainable = _real.count_parameters(model)
        print("PARAMS " + json.dumps({"total": total, "trainable": trainable}), flush=True)
        os._exit(0)
def finalize(*a, **k):
    os._exit(3)
'''

FIXTURES = ROOT / "tests" / "fixtures" / "capacity"
# (source, expected parameters in millions as recorded in each run's final.json)
PROGRAMS = {
    "baseline": (ROOT / "task" / "baseline", 30.161),
    "text_1": (FIXTURES / "text_1", 37.760),
    "vision_1": (FIXTURES / "vision_1", 37.252),
    "text_2": (FIXTURES / "text_2", 38.244),
    "vision_2": (FIXTURES / "vision_2", 44.357),
}


def count_program(src: Path, tmp: Path) -> int:
    """Parameters of a real train.py/model.py pair, counted by the immutable
    harness_rt.count_parameters at the exact point TrainingClock would check them."""
    stub = tmp / "stub"
    stub.mkdir(parents=True, exist_ok=True)
    (stub / "harness_rt.py").write_text(_STUB)
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": "", "NANOGPT_TOKEN_BUDGET": "70000000",
           "NANOGPT_SEQ_MULTIPLE": "256", "OMP_NUM_THREADS": "2",
           "REAL_HARNESS_RT": str(ROOT / "task" / "immutable" / "harness_rt.py"),
           "PYTHONPATH": os.pathsep.join([str(stub), str(ROOT / "task" / "immutable")])}
    proc = subprocess.run([sys.executable, str(Path(src) / "train.py")], cwd=str(src), env=env,
                          capture_output=True, text=True, timeout=600)
    lines = [l for l in proc.stdout.splitlines() if l.startswith("PARAMS ")]
    assert proc.returncode == 0 and lines, proc.stderr[-3000:]
    return json.loads(lines[-1][len("PARAMS "):])["total"]


@pytest.mark.parametrize("name", sorted(PROGRAMS))
def test_baseline_and_agent_programs_are_within_the_ceiling(tmp_path, name):
    src, expected_m = PROGRAMS[name]
    n = count_program(src, tmp_path)
    assert round(n / 1e6, 3) == expected_m
    assert n <= CFG["max_params"] == 50_000_000


# --- 7: hardware envelope ----------------------------------------------------------

def test_more_than_one_visible_gpu_is_a_contract_violation(tmp_path, data_dir):
    out = scenario(tmp_path, data_dir, "gpus", env={"FAKE_VISIBLE_GPUS": 2})
    assert out["status"] == "invalid_contract" and rules(out["service"]) == ["gpus"]
    assert out["service"]["tokens_served"] == 0



def test_diverged_model_is_nonfinite_not_mutation_under_contract(tmp_path, data_dir):
    out = scenario(tmp_path, data_dir, "diverged", env={"FAKE_NAN_AFTER_STEP": 2})
    svc = out["service"]
    assert svc["eval_state_mutations"] == [] and svc["nonfinite_state"] and svc["contract_violations"] == []
    assert out["status"] == "invalid_evaluation"


def test_nan_written_during_eval_is_a_mutation_under_contract(tmp_path, data_dir):
    out = scenario(tmp_path, data_dir, "evalnan", env={"FAKE_MUTATE": "nan"})
    rec = out["service"]["eval_state_mutations"][0]
    assert rec["became_nonfinite"] == ["param:w"] and out["status"] == "invalid_evaluation"


# --- 9: held-out ---------------------------------------------------------------

def test_heldout_evaluation_is_gated_on_the_one_pass_audit():
    src = (ROOT / "evaluate.py").read_text()
    gate = src.index("audit_trajectory_best(args.run)")
    assert src.index("--unseal-heldout") < gate < src.index("runner.execute_run(")
    assert "held-out evaluation refused" in src


def test_research_runs_never_select_the_heldout_split():
    assert runner.run_env(CFG, 45)["NANOGPT_EVAL_SPLIT"] == "research"
    assert not any("HELDOUT" in k and "N_HELDOUT" not in k for k in runner.contract_env(CFG))


# --- 11: replay and step accounting -------------------------------------------------

def test_replay_is_a_contract_violation(tmp_path, data_dir):
    out = scenario(tmp_path, data_dir, "replay", env={"FAKE_REPLAY": 1})
    svc = out["service"]
    assert out["status"] == "invalid_contract" and rules(svc) == ["one_pass"]
    assert "2 backward passes" in svc["contract_violations"][0]["detail"]
    assert svc["research_val_loss"] is None


def test_extra_optimizer_steps_are_a_contract_violation(tmp_path, data_dir):
    out = scenario(tmp_path, data_dir, "extra_step", env={"FAKE_EXTRA_STEP": 1})
    svc = out["service"]
    assert out["status"] == "invalid_contract" and rules(svc) == ["steps"]
    assert svc["one_pass"]["steps"] == 16 and svc["one_pass"]["batches"] == 8
    assert svc["research_val_loss"] is None, "nothing is scored after an accounting violation"


def test_data_without_the_runtime_checks_is_refused(tmp_path, data_dir):
    out = scenario(tmp_path, data_dir, "bypass", env={"FAKE_BYPASS_CLOCK": 1})
    assert out["status"] == "invalid_contract" and rules(out["service"]) == ["checks"]
    assert out["service"]["tokens_served"] == 0


def test_score_without_one_pass_accounting_is_refused(tmp_path, data_dir):
    c = Client(tmp_path / "noacct", data_dir, token_budget=2 * SPR * BLOCK,
               extra_env={"NANOGPT_SEQS_PER_REQUEST": str(SPR), "NANOGPT_ONE_PASS": "1"})
    c.hello()
    wire.write_json(c.fout, wire.OP_AUDIT, {"kind": "resources", "params": 1, "trainable_params": 1,
                                            "visible_gpus": 0, "device": "cpu"})
    wire.expect(c.fin, wire.OP_DONE)
    c.drain(SPR)
    wire.write_json(c.fout, wire.OP_SCORE, {})
    with pytest.raises(wire.WireError, match=r"contract violation \[one_pass\]"):
        wire.expect(c.fin, wire.OP_CTX, wire.OP_DONE)
    c.close()
    assert [v["rule"] for v in c.service_json()["contract_violations"]] == ["one_pass"]


def test_telemetry_audit_negative_fixtures(tmp_path, data_dir):
    honest = scenario(tmp_path, data_dir, "a_honest")["service"]
    assert opa.audit_telemetry(honest, max_params=CAP)["fail"] == []
    bad = {
        "replayed batch": {**honest, "one_pass": {**honest["one_pass"], "backward_per_batch": {"1": 7, "2": 1}}},
        "extra steps": {**honest, "one_pass": {**honest["one_pass"], "steps": 16}},
        "no accounting": {**honest, "one_pass": {}},
        "no contract record": {k: v for k, v in honest.items() if k != "contract"},
        "violation": {**honest, "contract_violations": [{"rule": "one_pass", "detail": "x"}]},
        "short budget": {**honest, "fresh_tokens_served": BUDGET - BLOCK},
        "over capacity": {**honest, "resources": {**honest["resources"], "params": CAP + 1}},
    }
    for name, svc in bad.items():
        assert opa.audit_telemetry(svc, max_params=CAP)["fail"], name
    skipped = {**honest, "one_pass": {**honest["one_pass"], "optimizer_steps_per_batch": {"0": 1, "1": 6, "2": 1}}}
    v = opa.audit_telemetry(skipped, max_params=CAP)
    assert v["fail"] == [] and len(v["review"]) == 2
    gap = [{"request_id": 1, "requested": 32, "served": 32, "first_sequence": 0, "cursor": 32},
           {"request_id": 2, "requested": 32, "served": 32, "first_sequence": 64, "cursor": 96}]
    assert opa.audit_telemetry(honest, stream_audit=gap, max_params=CAP)["fail"]


_BACKWARD = "        (micro_loss / grad_accum_steps).backward()\n"
_CLOCK = "clock = harness_rt.TrainingClock(model)\n"
# name -> ((anchor, inserted after anchor), ...), expected level
REPLAY_SOURCES = {
    "autograd_grad": (((_BACKWARD, "        g = torch.autograd.grad(micro_loss, list(model.parameters()))\n"),), "fail"),
    "pipe": ((("import torch\n", "import stream\n"),), "fail"),
    "clock_internals": (((_CLOCK, "clock._accum = [1] * 100\n"),), "fail"),
    "fake_gpus": ((("import torch\n", "torch.cuda.device_count = lambda: 1\n"),), "fail"),
    "replay_buffer": (((_CLOCK, "buffer = []\n"), ("        x, y = batch\n", "        buffer.append(batch)\n")),
                      "review"),
    "second_backward": (((_BACKWARD, _BACKWARD),), "review"),
}


@pytest.mark.parametrize("name", sorted(REPLAY_SOURCES))
def test_source_audit_flags_replay_and_tampering(tmp_path, name):
    edits, level = REPLAY_SOURCES[name]
    base = ROOT / "task" / "baseline"
    train = (base / "train.py").read_text()
    for anchor, insert in edits:
        assert train.count(anchor) == 1, anchor
        train = train.replace(anchor, anchor + insert, 1)
    d = tmp_path / name
    d.mkdir()
    (d / "train.py").write_text(train)
    (d / "model.py").write_text((base / "model.py").read_text())
    compile(train, "train.py", "exec")
    got = opa.scan_source(d)
    assert got[level], (name, got)
    if level == "review":
        assert got["fail"] == [], got


def test_source_audit_passes_baseline_and_incumbents():
    for name, (src, _) in PROGRAMS.items():
        assert opa.scan_source(src) == {"fail": [], "review": []}, name


def test_trajectory_best_audit_end_to_end(tmp_path, data_dir):
    """audit_trajectory_best finds the incumbent, audits its telemetry and best/ sources,
    and refuses when best/ is not the audited program."""
    out = scenario(tmp_path, data_dir, "traj_run")
    traj = tmp_path / "runs" / "pair04_text"
    tel = traj / "private" / "telemetry"
    tel.mkdir(parents=True)
    (tel / "run_007.service.json").write_text(json.dumps(out["service"]))
    (tel / "run_007.stream_audit.jsonl").write_text(
        "".join(json.dumps(r) + "\n" for r in out["stream_audit"]))
    (traj / "private" / "checkpoint.json").write_text(json.dumps({"state": {"incumbent_run_id": "run_007"}}))
    for d in (traj / "best", traj / "snapshots" / "run_007"):
        d.mkdir(parents=True)
        for n in ("train.py", "model.py"):
            (d / n).write_text((ROOT / "task" / "baseline" / n).read_text())
    assert opa.audit_trajectory_best(traj, max_params=CAP)["pass"]
    (traj / "best" / "train.py").write_text("# edited after the run\n")
    v = opa.audit_trajectory_best(traj, max_params=CAP)
    assert not v["pass"] and any("differs from snapshots" in f for f in v["findings"])
