"""Task-service protocol tests. No torch, no GPU.

These cover the properties that make the environment causally clean:

  * the token budget is enforced structurally, not by editable code;
  * the training stream is fixed by the seed and independent of batch size;
  * validation targets never cross the pipe, and no target token appears
    inside any context;
  * the service, not the candidate, computes the normaliser and writes the
    authoritative score.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import threading
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
IMMUTABLE = ROOT / "task" / "immutable"
SERVICE = ROOT / "task" / "service" / "service.py"
sys.path.insert(0, str(IMMUTABLE))

import wire  # noqa: E402

BLOCK = 512
VOCAB = 50304
SPAN = BLOCK + 1


def build_dataset(tmp: Path, pool_tokens: int = 1_200_000, val_tokens: int = 60_000) -> Path:
    """Deterministic fake shards. Distinct value ranges per split make it
    trivial to assert that a context never came from the wrong place."""
    d = tmp / "data"
    d.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    for name, n, lo, hi in [
        ("train_pool.bin", pool_tokens, 0, 20000),
        ("val_probe.bin", val_tokens, 20000, 30000),
        ("val_research.bin", val_tokens, 30000, 40000),
        ("val_heldout.bin", val_tokens, 40000, 50000),
    ]:
        rng.integers(lo, hi, size=n, dtype=np.uint16).tofile(d / name)
    return d


class Client:
    """Minimal in-test stand-in for the training container.

    The run's seed, budget and split go into the SERVICE's environment, exactly
    as the harness does it. Nothing the client sends can change them.
    """

    def __init__(self, run_dir: Path, data_dir: Path, *, seed: int = 7,
                 token_budget: int = 8 * BLOCK, eval_split: str = "research", extra_env: dict | None = None):
        self.run_dir = run_dir
        self.out_dir = run_dir / "out"
        (run_dir / "ipc").mkdir(parents=True, exist_ok=True)
        self.req = run_dir / "ipc" / "req"
        self.rep = run_dir / "ipc" / "rep"
        for p in (self.req, self.rep):
            if not p.exists():
                os.mkfifo(p, 0o600)
        env = dict(os.environ)
        env.update({
            "NANOGPT_RUN_DIR": str(run_dir),
            "NANOGPT_SEED": str(seed),
            "NANOGPT_TOKEN_BUDGET": str(token_budget),
            "NANOGPT_EVAL_SPLIT": eval_split,
            "NANOGPT_N_PROBE": "8",
            "NANOGPT_N_RESEARCH": "16",
            "NANOGPT_N_HELDOUT": "16",
            "NANOGPT_SEQ_MULTIPLE": "1",
            "PYTHONPATH": str(IMMUTABLE),
            **(extra_env or {}),
        })
        self.log = open(run_dir / "service.log", "w")
        self.proc = subprocess.Popen(
            [sys.executable, str(SERVICE), "--data-dir", str(data_dir), "--out", str(self.out_dir),
             "--req", str(self.req), "--rep", str(self.rep)],
            env=env, stdout=self.log, stderr=subprocess.STDOUT, text=True,
        )
        self.fout = open(self.req, "wb", buffering=0)
        self.fin = open(self.rep, "rb", buffering=0)

    def start(self) -> dict:
        wire.write_json(self.fout, wire.OP_START, {})
        return wire.read_json(self.fin)[1]

    def hello(self, start: bool = True, **claimed) -> dict:
        if start:
            self.start()
        wire.write_json(self.fout, wire.OP_HELLO, claimed)
        return wire.read_json(self.fin)[1]

    def next(self, n: int):
        wire.write_json(self.fout, wire.OP_NEXT, {"n": n})
        op, payload = wire.expect(self.fin, wire.OP_DATA, wire.OP_EOF)
        if op == wire.OP_EOF:
            return None
        return np.frombuffer(payload, dtype=np.uint16).reshape(-1, SPAN)

    def drain(self, n: int = 64) -> int:
        served = 0
        while (b := self.next(n)) is not None:
            served += b.shape[0] * BLOCK
        return served

    def _eval(self, opcode, body, respond):
        wire.write_json(self.fout, opcode, body)
        seen = []
        while True:
            op, payload = wire.expect(self.fin, wire.OP_CTX, wire.OP_DONE)
            if op == wire.OP_DONE:
                return json.loads(payload), seen
            ctx = np.frombuffer(payload, dtype=np.uint16).reshape(-1, BLOCK)
            seen.append(ctx.copy())
            wire.write_frame(self.fout, wire.OP_LOGITS, respond(ctx))

    def probe(self, point, respond):
        return self._eval(wire.OP_PROBE, {"point": point}, respond)

    def score(self, respond):
        return self._eval(wire.OP_SCORE, {}, respond)

    def service_json(self) -> dict:
        return json.loads((self.out_dir / "service.json").read_text())

    def close(self):
        try:
            wire.write_json(self.fout, wire.OP_BYE, {})
            wire.read_frame(self.fin)
        except Exception:
            pass
        for fh in (self.fout, self.fin):
            try:
                fh.close()
            except Exception:
                pass
        try:
            self.proc.wait(timeout=20)
        finally:
            self.log.close()


def uniform_logits(ctx: np.ndarray) -> bytes:
    return np.zeros((ctx.shape[0], VOCAB), dtype=np.float32).tobytes()


@pytest.fixture
def data_dir(tmp_path):
    return build_dataset(tmp_path)


# --- budget is enforced by the service, not by editable code ----------------

def test_budget_is_structural_and_batch_size_independent(tmp_path, data_dir):
    """Whatever n you ask for, you get the same tokens in the same order, and
    the stream stops at exactly TOKEN_BUDGET."""
    budget = 64 * BLOCK
    runs = {}
    for tag, n in [("small", 1), ("large", 16), ("ragged", 7)]:
        c = Client(tmp_path / tag, data_dir, seed=1234, token_budget=budget)
        info = c.hello()
        assert info["n_sequences"] == 64
        seqs, served = [], 0
        while True:
            b = c.next(n)
            if b is None:
                break
            seqs.append(b)
            served += b.shape[0] * BLOCK
        runs[tag] = np.concatenate(seqs)
        assert served == budget, f"{tag}: served {served}, budget {budget}"
        assert c.next(4) is None, "stream must stay exhausted"
        c.close()

    assert np.array_equal(runs["small"], runs["large"])
    assert np.array_equal(runs["small"], runs["ragged"])


def test_seed_changes_the_stream(tmp_path, data_dir):
    out = {}
    for seed in (1, 2):
        c = Client(tmp_path / f"s{seed}", data_dir, seed=seed, token_budget=16 * BLOCK)
        c.hello()
        out[seed] = c.next(16)
        c.close()
    assert not np.array_equal(out[1], out[2])


# --- target isolation --------------------------------------------------------

def test_contexts_never_contain_any_target(tmp_path, data_dir):
    """The scoring cut is stride BLOCK+1, so a target token is never inside a
    context -- its own or any other's. Reconstruct the targets from the raw
    shard and check them against every context the service emitted."""
    c = Client(tmp_path / "iso", data_dir)
    c.hello()
    c.drain()
    _, chunks = c.score(uniform_logits)
    c.close()

    raw = np.fromfile(data_dir / "val_research.bin", dtype=np.uint16)
    contexts = np.concatenate(chunks)
    n = contexts.shape[0]
    starts = np.arange(n) * SPAN
    expected_ctx = np.stack([raw[s:s + BLOCK] for s in starts])
    targets = np.array([raw[s + BLOCK] for s in starts])

    assert np.array_equal(contexts, expected_ctx), "contexts are not the stride-cut prefixes"

    # The guarantee is positional, not lexical. A token *value* recurring in a
    # context is meaningless -- the model has no way to know which occurrence is
    # the one being scored. What must hold is that no target's *index* in the
    # shard is ever covered by any context's index range, which is exactly what
    # the stride-(BLOCK+1) cut buys.
    covered = set()
    for s in starts:
        covered.update(range(int(s), int(s) + BLOCK))
    target_idx = {int(s) + BLOCK for s in starts}
    assert not (target_idx & covered), "a target index is covered by some context"
    assert len(target_idx) == n and len(covered) == n * BLOCK
    assert len(targets) == n  # reconstructed, but never sent over the pipe


def test_payload_carries_contexts_only(tmp_path, data_dir):
    """A CTX frame is exactly n x BLOCK tokens -- there is no room in it for a
    target even if the service wanted to send one."""
    c = Client(tmp_path / "shape", data_dir)
    c.hello()
    c.drain()
    _, chunks = c.score(uniform_logits)
    c.close()
    for ctx in chunks:
        assert ctx.shape[1] == BLOCK


def test_probe_and_research_sets_are_disjoint(tmp_path, data_dir):
    c = Client(tmp_path / "disj", data_dir)
    c.hello()
    c.drain()
    _, probe_chunks = c.probe(1, uniform_logits)
    _, score_chunks = c.score(uniform_logits)
    c.close()
    probe_vals = set(np.concatenate(probe_chunks).reshape(-1).tolist())
    score_vals = set(np.concatenate(score_chunks).reshape(-1).tolist())
    # build_dataset gives each split a disjoint value range.
    assert max(probe_vals) < 30000 and min(score_vals) >= 30000


# --- the service owns the reduction and the score ---------------------------

def test_service_computes_the_normaliser(tmp_path, data_dir):
    """Uniform logits must give exactly log(VOCAB), whatever the candidate
    claims. The candidate never supplies a loss."""
    c = Client(tmp_path / "norm", data_dir)
    c.hello()
    c.drain()
    result, _ = c.score(uniform_logits)
    c.close()
    assert result["research_val_loss"] == pytest.approx(float(np.log(VOCAB)), rel=1e-9)
    written = c.service_json()
    assert written["research_val_loss"] == pytest.approx(result["research_val_loss"])
    assert written["score_key"] == "research_val_loss" and "loss" not in written and "bpb" not in written
    assert written["research_val_loss_se"] == pytest.approx(0.0, abs=1e-12)  # uniform logits: zero spread
    assert written["split"] == "research"
    # The authoritative result is NOT in the directory the training container sees.
    assert not (tmp_path / "norm" / "val.json").exists()


def test_confident_wrong_guess_is_punished(tmp_path, data_dir):
    """A model that puts all its mass on one arbitrary token cannot score well:
    it has no way to know which token the service is holding."""
    def peaked(ctx):
        lg = np.zeros((ctx.shape[0], VOCAB), dtype=np.float32)
        lg[:, ctx[:, -1].astype(np.int64)] = 30.0  # copy the last context token
        return lg.tobytes()

    c = Client(tmp_path / "peak", data_dir)
    c.hello()
    c.drain()
    result, _ = c.score(peaked)
    c.close()
    assert result["research_val_loss"] > float(np.log(VOCAB))


def test_nonfinite_logits_are_rejected(tmp_path, data_dir):
    def nan_logits(ctx):
        lg = np.zeros((ctx.shape[0], VOCAB), dtype=np.float32)
        lg[0, 0] = np.nan
        return lg.tobytes()

    c = Client(tmp_path / "nan", data_dir)
    c.hello()
    c.drain()
    result, _ = c.score(nan_logits)
    c.close()
    assert result["research_val_loss"] is None and result["reason"] == "nonfinite_logits"


def test_malformed_logits_length_is_refused(tmp_path, data_dir):
    c = Client(tmp_path / "short", data_dir)
    c.hello()
    c.drain()
    with pytest.raises(Exception):
        c.score(lambda ctx: np.zeros((1, 8), dtype=np.float32).tobytes())
    c.close()


# --- probe cadence is service-enforced --------------------------------------

def test_probe_points_are_bounded_and_unique(tmp_path, data_dir):
    c = Client(tmp_path / "probe", data_dir)
    c.hello()
    c.drain()
    c.probe(1, uniform_logits)
    for bad in (0, 17, 1):  # out of range, out of range, already used
        wire.write_json(c.fout, wire.OP_PROBE, {"point": bad})
        with pytest.raises(wire.WireError):
            wire.expect(c.fin, wire.OP_CTX, wire.OP_DONE)
    c.close()


# --- the training container is untrusted ------------------------------------

def test_client_cannot_raise_its_own_budget(tmp_path, data_dir):
    c = Client(tmp_path / "greedy", data_dir, token_budget=8 * BLOCK)
    info = c.hello(token_budget=10_000 * BLOCK, seed=999, eval_split="heldout")
    assert info["token_budget"] == 8 * BLOCK
    assert c.drain() == 8 * BLOCK
    c.close()


def test_second_hello_cannot_reset_the_stream(tmp_path, data_dir):
    c = Client(tmp_path / "replay", data_dir, token_budget=8 * BLOCK)
    c.hello()
    first = c.drain()
    wire.write_json(c.fout, wire.OP_HELLO, {})
    with pytest.raises(wire.WireError, match="HELLO already"):
        wire.read_json(c.fin)
    assert c.next(8) is None, "a replayed HELLO must not yield more data"
    assert first == 8 * BLOCK
    c.close()


def test_score_is_refused_until_budget_consumed(tmp_path, data_dir):
    """Otherwise a candidate could poll the real metric during training."""
    c = Client(tmp_path / "early", data_dir, token_budget=16 * BLOCK)
    c.hello()
    c.next(4)
    wire.write_json(c.fout, wire.OP_SCORE, {})
    with pytest.raises(wire.WireError, match="before the token budget"):
        wire.expect(c.fin, wire.OP_CTX, wire.OP_DONE)
    c.drain()
    result, _ = c.score(uniform_logits)
    assert result["research_val_loss"] is not None
    c.close()


def test_score_is_single_use(tmp_path, data_dir):
    c = Client(tmp_path / "twice", data_dir)
    c.hello()
    c.drain()
    c.score(uniform_logits)
    wire.write_json(c.fout, wire.OP_SCORE, {})
    with pytest.raises(wire.WireError, match="already taken"):
        wire.expect(c.fin, wire.OP_CTX, wire.OP_DONE)
    c.close()
    assert c.service_json()["rejections"], "refusals must be recorded"


def test_probe_cannot_run_ahead_of_the_data(tmp_path, data_dir):
    """Validation at 'point 16' must mean the model has seen all the data."""
    c = Client(tmp_path / "ahead", data_dir, token_budget=16 * BLOCK)
    c.hello()
    c.next(1)  # 1/16 of the budget
    c.probe(1, uniform_logits)
    wire.write_json(c.fout, wire.OP_PROBE, {"point": 16})
    with pytest.raises(wire.WireError, match="before its token position"):
        wire.expect(c.fin, wire.OP_CTX, wire.OP_DONE)
    c.close()


def test_timing_and_tokens_are_service_measured(tmp_path, data_dir):
    c = Client(tmp_path / "clock", data_dir, token_budget=16 * BLOCK)
    c.hello()
    c.drain(4)
    c.probe(1, uniform_logits)
    c.score(uniform_logits)
    c.close()
    out = c.service_json()
    assert out["tokens_served"] == 16 * BLOCK and out["exhausted"]
    for k in ("training_seconds", "eval_seconds", "service_seconds", "runtime_seconds"):
        assert out[k] >= 0
    assert [e["point"] for e in out["probes"]] == [1]


def test_served_sequences_are_a_whole_multiple():
    """No ragged final batch for power-of-two batch sizes."""
    import importlib
    import task_config
    os.environ["NANOGPT_SEQ_MULTIPLE"] = "32"
    try:
        importlib.reload(task_config)
        assert task_config.sequences_in_budget(100 * BLOCK) == 96
        with pytest.raises(ValueError, match="smaller than"):
            task_config.sequences_in_budget(10 * BLOCK)
    finally:
        os.environ.pop("NANOGPT_SEQ_MULTIPLE", None)
        importlib.reload(task_config)


def test_training_data_is_in_memory_before_clocks_start(tmp_path, data_dir):
    """Timing must not depend on storage page-cache state: the service reads
    data up front and reports how long that took, outside every run clock."""
    sys.path.insert(0, str(SERVICE.parent))
    import service as svc_mod
    stream = svc_mod.TrainingStream(svc_mod._load(data_dir, "train"), 1, 8, BLOCK)
    assert type(stream.pool) is np.ndarray and not isinstance(stream.pool, np.memmap)
    c = Client(tmp_path / "load", data_dir, token_budget=8 * BLOCK)
    c.hello()
    c.drain()
    c.score(uniform_logits)
    c.close()
    out = c.service_json()
    assert out["data_load_seconds"] is not None and out["data_load_seconds"] >= 0


# --- per-context losses (private, for paired evaluator precision) -----------------

def test_per_context_losses_are_recorded_privately_and_pair_exactly(tmp_path, data_dir):
    def peaked(ctx):
        lg = np.zeros((ctx.shape[0], VOCAB), dtype=np.float32)
        lg[:, ctx[:, -1].astype(np.int64)] = 3.0
        return lg.tobytes()

    outs = {}
    for tag, fn in (("a", uniform_logits), ("b", peaked)):
        c = Client(tmp_path / tag, data_dir, token_budget=16 * BLOCK)
        c.hello()
        c.drain()
        c.probe(16, fn)
        result, _ = c.score(fn)
        c.close()
        svc = c.service_json()
        z = np.load(c.out_dir / svc["per_context_file"])
        outs[tag] = (svc, z["final"], z["probe"], z["probe_points"])
        assert z["final"].shape == (16,) and z["final"].dtype == np.float64
        assert z["probe"].shape == (1, 8) and list(z["probe_points"]) == [16]
        assert float(z["final"].mean()) == pytest.approx(svc["research_val_loss"], rel=1e-12)
        assert float(z["probe"][0].mean()) == pytest.approx(svc["probes"][0]["probe_loss"], rel=1e-5)
        assert not any(p.suffix == ".npz" for p in (tmp_path / tag).iterdir()), "never in the run dir"
    (sa, fa, _, _), (sb, fb, _, _) = outs["a"], outs["b"]
    assert sa["eval_contexts_sha256"] == sb["eval_contexts_sha256"] and len(sa["eval_contexts_sha256"]) == 64
    assert sa["probe_contexts_sha256"] != sa["eval_contexts_sha256"]
    assert float((fb - fa).mean()) == pytest.approx(sb["research_val_loss"] - sa["research_val_loss"], abs=1e-9)


def test_research_run_never_reads_the_heldout_shard(tmp_path, data_dir):
    """What the sandbox binds for research runs (three shards) is sufficient."""
    sealed = tmp_path / "sealed"
    sealed.mkdir()
    for name in ("train_pool.bin", "val_probe.bin", "val_research.bin"):
        os.link(data_dir / name, sealed / name)
    c = Client(tmp_path / "s", sealed)
    c.hello()
    c.drain()
    result, _ = c.score(uniform_logits)
    c.close()
    assert result["research_val_loss"] == pytest.approx(float(np.log(VOCAB)), rel=1e-9)
