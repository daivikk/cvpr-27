"""Canonical evidence shape and bin-summary tests (design doc section 7.3).

The object must have exactly N_BINS rows and N_PROBE_POINTS validation slots
for every candidate, however many optimizer steps it ran -- a 3-step run and a
2000-step run produce the same shape. Within a bin, mean *and* max are carried
for train loss and gradient norm so a one-step instability is not averaged away.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
IMMUTABLE = ROOT / "task" / "immutable"
SERVICE = ROOT / "task" / "service" / "service.py"
sys.path.insert(0, str(IMMUTABLE))

from test_service import BLOCK, build_dataset  # noqa: E402

N_BINS = 128
N_PROBE_POINTS = 16
VALUE_COLS = [
    "train_loss_mean", "train_loss_max", "grad_norm_mean", "grad_norm_max",
    "dt_ms_mean", "tok_per_sec_mean",
]


class _Done(Exception):
    pass


def run_scenario(tmp: Path, data_dir: Path, *, token_budget: int,
                 seqs_per_step: int = 1, spike_step: int = -1,
                 spike_norm: float = 100.0, base_norm: float = 1.0,
                 extra_env: dict | None = None, expect_ok: bool = True,
                 return_all: bool = False, timeout: float = 180, trainer_delay: float = 0.0):
    run_dir = tmp / "run"
    (run_dir / "ipc").mkdir(parents=True, exist_ok=True)
    req, rep = run_dir / "ipc" / "req", run_dir / "ipc" / "rep"
    for p in (req, rep):
        if not p.exists():
            os.mkfifo(p, 0o600)

    env = dict(os.environ)
    env.update({
        "NANOGPT_RUN_DIR": str(run_dir),
        "NANOGPT_TOKEN_BUDGET": str(token_budget),
        "NANOGPT_N_PROBE": "4",
        "NANOGPT_N_RESEARCH": "4",
        "NANOGPT_SEED": "99",
        "NANOGPT_SEQ_MULTIPLE": "1",
        "PYTHONPATH": os.pathsep.join([str(IMMUTABLE), str(ROOT / "tests")]),
        "FAKE_SEQS_PER_STEP": str(seqs_per_step),
        "FAKE_SPIKE_STEP": str(spike_step),
        "FAKE_SPIKE_NORM": str(spike_norm),
        "FAKE_BASE_NORM": str(base_norm),
        "OMP_NUM_THREADS": "1",
        **(extra_env or {}),
    })

    # The service's stderr goes to a file, not a pipe: a dead service leaves the
    # trainer blocked on a FIFO with no reader, and a PIPE we never drain both
    # hides the reason and can deadlock on its own. Always report both sides.
    svc_log = run_dir / "service.log"
    with open(svc_log, "w") as log:
        pre = None
        if trainer_delay:
            # launch the trainer FIRST: it blocks on the pipe until the service is READY
            env["NANOGPT_TRAIN_SCRIPT"] = env.get("FAKE_TRAIN_SCRIPT") or str(ROOT / "tests" / "fake_train.py")
            pre = subprocess.Popen([sys.executable, "-I", str(IMMUTABLE / "train_entry.py")], env=env,
                                   stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
            import time as _t
            _t.sleep(trainer_delay)
        svc = subprocess.Popen(
            [sys.executable, str(SERVICE), "--data-dir", str(data_dir),
             "--out", str(run_dir / "out"), "--req", str(req), "--rep", str(rep)],
            env=env, stdout=log, stderr=subprocess.STDOUT, text=True)
        try:
            if pre is not None:
                out_, err_ = pre.communicate(timeout=timeout)
                trainer = subprocess.CompletedProcess(pre.args, pre.returncode, out_, err_)
                raise _Done
            env["NANOGPT_TRAIN_SCRIPT"] = env.get("FAKE_TRAIN_SCRIPT") or str(ROOT / "tests" / "fake_train.py")
            trainer = subprocess.run(
                [sys.executable, "-I", str(IMMUTABLE / "train_entry.py")],
                env=env, capture_output=True, text=True, timeout=timeout)
        except _Done:
            pass
        except subprocess.TimeoutExpired:
            svc.kill()
            raise AssertionError(
                "trainer blocked; service log:\n" + svc_log.read_text()[-4000:]
            ) from None
        finally:
            if svc.poll() is None:
                svc.terminate()
            try:
                svc.wait(timeout=30)
            except subprocess.TimeoutExpired:
                svc.kill()

    if expect_ok:
        assert trainer.returncode == 0, (
            f"trainer failed:\n{trainer.stderr[-4000:]}\n"
            f"--- service log ---\n{svc_log.read_text()[-4000:]}"
        )
    steps = run_dir / "steps.jsonl"
    rows = [json.loads(l) for l in steps.read_text().splitlines() if l] if steps.exists() else []
    if not return_all:
        return rows
    out = run_dir / "out"
    service = json.loads((out / "service.json").read_text()) if (out / "service.json").exists() else None
    audit = ([json.loads(l) for l in (out / "stream_audit.jsonl").read_text().splitlines() if l]
             if (out / "stream_audit.jsonl").exists() else [])
    return {"rows": rows, "service": service, "audit": audit, "trainer": trainer}


@pytest.fixture
def data_dir(tmp_path):
    return build_dataset(tmp_path)


def test_shape_is_invariant_across_step_counts(tmp_path, data_dir):
    """Three steps and several hundred steps must produce the same shape."""
    sparse = run_scenario(tmp_path / "sparse", data_dir,
                          token_budget=3 * 64 * BLOCK, seqs_per_step=64)
    dense = run_scenario(tmp_path / "dense", data_dir,
                         token_budget=300 * BLOCK, seqs_per_step=1)

    for name, rows in [("sparse", sparse), ("dense", dense)]:
        assert len(rows) == N_BINS, f"{name}: {len(rows)} bins, expected {N_BINS}"
        assert [r["bin"] for r in rows] == list(range(N_BINS))
        assert rows[-1]["progress_pct"] == pytest.approx(100.0)

    # The sparse run genuinely leaves most bins empty; that is the case rev 1
    # got wrong by shortening the object instead of emitting the gaps.
    assert sum(1 for r in sparse if r["n_steps"] == 0) > N_BINS // 2
    assert sum(r["n_steps"] for r in sparse) == 3
    for r in sparse:
        if r["n_steps"] == 0:
            for col in VALUE_COLS:
                assert r[col] is None, f"empty bin {r['bin']} has a value in {col}"

    assert all(r["n_steps"] > 0 for r in dense)
    assert sum(r["n_steps"] for r in dense) == 300


def test_validation_slots_are_fixed_and_placed(tmp_path, data_dir):
    rows = run_scenario(tmp_path / "val", data_dir, token_budget=300 * BLOCK)
    with_val = [r["bin"] for r in rows if r["probe_loss"] is not None]
    assert len(with_val) == N_PROBE_POINTS
    assert with_val == [(k + 1) * (N_BINS // N_PROBE_POINTS) - 1 for k in range(N_PROBE_POINTS)]


def test_grad_norm_spike_survives_binning(tmp_path, data_dir):
    """A single bad step inside a busy bin must still be visible. This is the
    whole reason bins carry a max as well as a mean."""
    rows = run_scenario(tmp_path / "spike", data_dir, token_budget=1280 * BLOCK,
                        seqs_per_step=1, spike_step=500, spike_norm=500.0, base_norm=1.0)
    busy = [r for r in rows if r["n_steps"]]
    assert busy, "expected populated bins"
    steps_per_bin = max(r["n_steps"] for r in busy)
    assert steps_per_bin >= 10, "test needs bins containing many steps"

    spiked = [r for r in busy if r["grad_norm_max"] > 100.0]
    assert len(spiked) == 1, f"expected exactly one spiked bin, got {len(spiked)}"
    r = spiked[0]
    assert r["grad_norm_max"] == pytest.approx(500.0, rel=1e-3)
    # ... and a mean-only schema would have buried it: with ~10 steps in the
    # bin the average barely moves, which is exactly why we carry the max.
    assert r["grad_norm_mean"] < r["grad_norm_max"] / 5
    assert all(abs(o["grad_norm_max"] - 1.0) < 1e-3 for o in busy if o is not r)


def test_tokens_and_progress_are_monotone(tmp_path, data_dir):
    rows = run_scenario(tmp_path / "mono", data_dir, token_budget=300 * BLOCK)
    toks = [r["tokens_M"] for r in rows]
    prog = [r["progress_pct"] for r in rows]
    assert toks == sorted(toks) and prog == sorted(prog)
    # progress_pct carries display precision, so 100/128 = 0.78125 -> 0.8.
    assert prog[0] == pytest.approx(round(100.0 / N_BINS, 1))
    assert len(set(prog)) == N_BINS, "rounding must not collapse distinct bins"


def test_update_ratio_is_per_step_not_per_bin(tmp_path, data_dir):
    """Every step moves parameters by the same amount. Bins holding one step and
    bins holding two must report the same update_ratio_mean -- before the fix,
    two-step bins read twice as large, a sawtooth that looked like instability."""
    rows = run_scenario(tmp_path / "upd", data_dir, token_budget=192 * BLOCK, seqs_per_step=1,
                        extra_env={"FAKE_FIXED_UPDATE": "1"})
    by_steps = {}
    for r in rows:
        if r["n_steps"] and r["update_ratio_mean"] is not None:
            by_steps.setdefault(r["n_steps"], []).append(r["update_ratio_mean"])
    assert set(by_steps) >= {1, 2}, f"need bins with 1 and 2 steps, got {sorted(by_steps)}"
    one = sum(by_steps[1]) / len(by_steps[1])
    two = sum(by_steps[2]) / len(by_steps[2])
    assert two == pytest.approx(one, rel=0.05), f"1-step bins {one:.3e} vs 2-step bins {two:.3e}"


def test_stream_audit_records_fresh_tokens_and_eof(tmp_path, data_dir):
    out = run_scenario(tmp_path / "aud", data_dir, token_budget=64 * BLOCK, seqs_per_step=3,
                       return_all=True)
    svc, audit = out["service"], out["audit"]
    assert svc["sequences_served"] == 64 and svc["fresh_tokens_served"] == 64 * BLOCK
    ids = [a["request_id"] for a in audit]
    assert ids == sorted(ids) and len(set(ids)) == len(ids), "request ids must be monotonic and unique"
    assert sum(a["served"] for a in audit) == 64
    firsts = [a["first_sequence"] for a in audit if a["served"]]
    assert firsts == sorted(firsts) and firsts[0] == 0, "sequences are served in order, never replayed"
    assert svc["eof_at_request"] == len(audit), "EOF is the last request"
    assert svc["requests_after_eof"] == 0 and svc["nonpositive_requests"] == 0


@pytest.mark.parametrize("mode", ["param", "buffer"])
def test_eval_state_mutation_is_caught_and_cannot_score(tmp_path, data_dir, mode):
    """forward() writes to a parameter or buffer during evaluation. The runtime
    must restore state, report it to the service, and the run must never
    receive a research score."""
    from harness.runner import classify, service_score
    out = run_scenario(tmp_path / f"mut_{mode}", data_dir, token_budget=64 * BLOCK,
                       extra_env={"FAKE_MUTATE": mode}, expect_ok=False, return_all=True)
    svc = out["service"]
    assert out["trainer"].returncode != 0
    assert "model state changed during probe evaluation" in out["trainer"].stderr
    assert svc["eval_state_mutations"] and svc["eval_state_mutations"][0]["phase"] == "probe"
    changed = svc["eval_state_mutations"][0]["changed"]
    assert any(("param:w" if mode == "param" else "buffer:seen") in c for c in changed)
    assert service_score(svc) is None, "a mutating model must never be scored"
    assert classify(out["trainer"].returncode, False, svc, tuple(range(128)), 64 * BLOCK) == "invalid_evaluation"


def test_real_training_loop_logs_true_loss_on_a_partial_final_update(tmp_path, data_dir):
    """Runs the real baseline training loop (tiny model) with a batch
    that does NOT divide the stream, so the final update receives fewer
    micro-batches. Its logged loss must be the mean over what was received."""
    import re
    import shutil
    src = ROOT / "tests" / "fixtures" / "tiny_baseline" / "train.py"
    body = src.read_text()
    body = re.sub(r"^micro_batch_size = \d+", "micro_batch_size = 3", body, flags=re.M)
    body = re.sub(r"^grad_accum_steps = \d+", "grad_accum_steps = 2", body, flags=re.M)
    body = re.sub(r"^learning_rate = [\d.e-]+", "learning_rate = 0.0", body, flags=re.M)  # frozen weights: loss ~constant
    work = tmp_path / "loop"
    work.mkdir()
    (work / "train.py").write_text(body)
    shutil.copy2(ROOT / "tests" / "fixtures" / "tiny_baseline" / "model.py", work / "model.py")
    # 16 sequences / (3x2 per update) -> 2 full updates + a final update with 1 micro-batch of 3 + 1
    rows = run_scenario(tmp_path / "partial", data_dir, token_budget=16 * BLOCK,
                        extra_env={"FAKE_TRAIN_SCRIPT": str(work / "train.py"),
                                   "PYTHONPATH": os.pathsep.join([str(IMMUTABLE), str(work)])},
                        return_all=True)
    populated = [r for r in rows["rows"] if r["n_steps"]]
    losses = [r["train_loss_mean"] for r in populated]
    assert len(losses) >= 3, losses
    assert losses[-1] == pytest.approx(losses[0], rel=0.15), f"final partial update logged {losses[-1]} vs {losses[0]}"
