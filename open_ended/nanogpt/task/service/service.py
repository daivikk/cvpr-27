"""Immutable task service. Runs in its own container.

Owns every dataset file and every target token. The training container binds
no dataset path at all, so this process is:

  * the only source of training data -> each candidate receives exactly
    TOKEN_BUDGET fresh training tokens, served in a fixed seed-determined order;
  * the only holder of validation targets -> agent-written model code is never
    handed the token it is being asked to predict;
  * the only authority on the score, probe losses, token counts and timing. It
    writes them to --out, a directory NOT mounted into the training container.

Experimental contract (protocol v3). There is NO wall-clock validity limit: runtime
is telemetry only. Validity is deterministic: exactly TOKEN_BUDGET fresh tokens,
exactly NANOGPT_SEQS_PER_REQUEST sequences per data request (batch 32,
accumulation 1; enforced here, outside candidate code), and the capacity, GPU and
one-pass rules that the immutable runtime checks in-process using the contract
values this service hands it at HELLO. Violations are recorded in
contract_violations. Editable code runs in the same process as that runtime, so a
deliberate in-process circumvention is a documented residual risk; the one-pass
telemetry and source audits exist to catch it.

Runtime clock. The service preloads every shard BEFORE it opens the pipes (READY).
The training container runs an immutable entry wrapper (immutable/train_entry.py,
bound read-only) that sends START before importing or executing any editable
code; runtime_seconds is START -> final scoring complete. Every request is refused
before START and START is accepted once. The service advances /out/progress on
protocol activity for the harness's no-progress (hang) watchdog.

Nothing from the training container is trusted: seed, budget and evaluation
split come from this container's environment. HELLO and SCORE are single-use;
SCORE is refused until the stream is exhausted; a probe is refused before its
token position. Every data request is written to an audit log.

Evaluation is next-token-only. We send BLOCK_SIZE-token contexts cut at stride
BLOCK_SIZE + 1 and receive last-position logits; targets never cross the pipe
and never lie inside any context. We require the complete logit vector and
compute the normaliser here.

Names:
  probe_loss          one of 16 cheap mid-run measurements on val_probe
  research_val_loss   the authoritative score on val_research (eval_split=research)
  heldout_val_loss    the paper endpoint on val_heldout      (eval_split=heldout)
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "immutable"))

import task_config as tc  # noqa: E402
import wire  # noqa: E402

PER_CONTEXT_FILE = "per_context.npz"

SPLIT_FILES = {
    "train": "train_pool.bin",
    "probe": "val_probe.bin",
    "research": "val_research.bin",
    "heldout": "val_heldout.bin",
}


def _load(data_dir: Path, split: str, n_tokens: int | None = None) -> np.ndarray:
    """Read a shard into memory with ONE sequential read.

    A memmap over network storage turned the permuted training stream into
    thousands of cold random reads: the first run on a node trained at ~8k tok/s
    instead of ~115k, because it was waiting on NFS, not the GPU. That
    contaminated throughput evidence and the wall guardrail. Loading up front,
    before any service clock starts, makes run timing independent of page-cache
    state. `n_tokens` limits the read to the prefix actually used (eval shards).
    """
    path = data_dir / SPLIT_FILES[split]
    if not path.exists():
        raise FileNotFoundError(f"missing dataset shard: {path.name}")
    return np.fromfile(path, dtype=np.uint16, count=-1 if n_tokens is None else int(n_tokens))


class TrainingStream:
    """A fixed, seed-determined, batch-size-independent sequence of examples."""

    def __init__(self, pool: np.ndarray, seed: int, n_sequences: int, block: int):
        self.pool = pool
        self.span = block + 1
        n_slots = len(pool) // self.span
        if n_slots < n_sequences:
            raise ValueError(
                f"train_pool holds {n_slots} sequences, need {n_sequences}; rebuild the pool"
            )
        rng = np.random.default_rng(seed)
        self.order = rng.permutation(n_slots)[:n_sequences].astype(np.int64)
        self.cursor = 0

    @property
    def exhausted(self) -> bool:
        return self.cursor >= len(self.order)

    def take(self, n: int) -> np.ndarray:
        n = max(0, min(int(n), len(self.order) - self.cursor))
        out = np.empty((n, self.span), dtype=np.uint16)
        for i, slot in enumerate(self.order[self.cursor : self.cursor + n]):
            start = int(slot) * self.span
            out[i] = self.pool[start : start + self.span]
        self.cursor += n
        return out


class EvalSet:
    """Contexts and their private targets, cut at stride BLOCK_SIZE + 1."""

    def __init__(self, data: np.ndarray, n_contexts: int, block: int):
        span = block + 1
        available = len(data) // span
        if available < n_contexts:
            raise ValueError(f"eval shard holds {available} contexts, need {n_contexts}")
        self.n = n_contexts
        starts = np.arange(n_contexts, dtype=np.int64) * span
        self.contexts = np.stack([data[s : s + block] for s in starts]).astype(np.uint16)
        self._targets = np.array([data[s + block] for s in starts], dtype=np.int64)

    def sha256(self) -> str:
        """Identity of the exact contexts and targets scored. Runs can be
        compared context-by-context only when this matches."""
        import hashlib
        h = hashlib.sha256(np.ascontiguousarray(self.contexts).tobytes())
        h.update(np.ascontiguousarray(self._targets).tobytes())
        return h.hexdigest()

    def targets(self, lo: int, hi: int) -> np.ndarray:
        return self._targets[lo:hi]


class ProtocolError(Exception):
    """A request that is well-formed but not allowed. Reported, never fatal."""


class Service:
    def __init__(self, data_dir: Path, req_path: str, rep_path: str, out_dir: Path, dtype: str):
        self.data_dir = data_dir
        self.req_path = req_path
        self.rep_path = rep_path
        self.out_dir = out_dir
        self.dtype = np.dtype(dtype)

        # Everything that defines the run comes from THIS container's env.
        self.seed = tc.SEED
        self.n_sequences = tc.sequences_in_budget()
        self.token_budget = self.n_sequences * tc.BLOCK_SIZE
        self.eval_split = tc.EVAL_SPLIT
        if self.eval_split not in ("research", "heldout"):
            raise ValueError(f"bad eval split {self.eval_split!r}")
        self.score_key = f"{self.eval_split}_val_loss"
        self.n_final = tc.N_HELDOUT if self.eval_split == "heldout" else tc.N_RESEARCH

        self.stream: TrainingStream | None = None
        self.eval_sets: dict[str, EvalSet] = {}

        self.t_ready: float | None = None
        self.t_start: float | None = None
        self.t_hello: float | None = None
        self.preload_error: Exception | None = None
        # Deterministic experimental contract (protocol v3). Set only in THIS
        # container's environment by the harness; candidate code cannot change it.
        # Runtime never decides validity: there is no wall-clock limit here.
        self.contract = {
            "seqs_per_request": int(os.environ.get("NANOGPT_SEQS_PER_REQUEST", 0)) or None,
            "max_params": int(os.environ.get("NANOGPT_MAX_PARAMS", 0)) or None,
            "max_gpus": int(os.environ.get("NANOGPT_MAX_GPUS", 0)) or None,
            "one_pass": os.environ.get("NANOGPT_ONE_PASS", "0") == "1",
        }
        self.contract_violations: list[dict] = []
        self.resources: dict = {}
        self.one_pass: dict = {}
        # Test seam only: slows service-side scoring to prove runtime cannot change
        # validity or score. The harness never sets it.
        self._score_delay = float(os.environ.get("NANOGPT_TEST_SCORE_DELAY_SECONDS", 0) or 0)
        self._last_progress_write = 0.0
        self.t_score_request: float | None = None
        self.probe_seconds = 0.0
        self.probes: dict[int, dict] = {}
        # Per-context cross-entropy, private: candidates are compared on the SAME
        # contexts, so the uncertainty of a difference is SE(l_A - l_B), not SE(l_A).
        self.probe_ce: dict[int, np.ndarray] = {}
        self.final_ce: np.ndarray | None = None
        self.eval_sha256: dict[str, str] = {}
        self.final: dict | None = None
        self.rejections: list[str] = []
        self.eval_state_mutations: list[dict] = []
        self.nonfinite_state: list[dict] = []
        self.data_load_seconds: float | None = None
        self.done = False

        # stream audit (never exposed to the agent)
        self.next_requests = 0
        self.requests_after_eof = 0
        self.nonpositive_requests = 0
        self.eof_at_request: int | None = None
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self._audit = open(self.out_dir / "stream_audit.jsonl", "w")

    # -- setup ---------------------------------------------------------------

    def preload(self) -> None:
        """Load every shard BEFORE the pipes open, so the runtime telemetry measured
        from START excludes data loading. A failure is kept and reported to the
        first request instead of hanging the pipe."""
        t_load = time.time()
        span = tc.BLOCK_SIZE + 1
        try:
            self.stream = TrainingStream(
                _load(self.data_dir, "train"), self.seed, self.n_sequences, tc.BLOCK_SIZE
            )
            self.eval_sets["probe"] = EvalSet(
                _load(self.data_dir, "probe", tc.N_PROBE * span), tc.N_PROBE, tc.BLOCK_SIZE
            )
            self.eval_sets[self.eval_split] = EvalSet(
                _load(self.data_dir, self.eval_split, self.n_final * span), self.n_final, tc.BLOCK_SIZE
            )
            self.eval_sha256 = {k: v.sha256() for k, v in self.eval_sets.items()}
        except Exception as exc:  # noqa: BLE001
            self.stream = None
            self.preload_error = exc
        self.t_ready = time.time()
        self.data_load_seconds = self.t_ready - t_load

    def start(self) -> dict:
        if self.t_start is not None:
            raise ProtocolError("START already received")
        self.t_start = time.time()
        if self.preload_error is not None:
            raise self.preload_error
        return {"runtime_clock": "started"}

    def progress(self, force: bool = False) -> None:
        """Heartbeat for the harness's no-progress watchdog: the mtime of
        /out/progress advances on protocol activity (throttled). Only an absence of
        ANY protocol progress for a pathological period ends a run; slowness never does."""
        now = time.time()
        if force or now - self._last_progress_write >= 5.0:
            self._last_progress_write = now
            (self.out_dir / "progress").write_text(f"{now:.3f}\n")

    def _violation(self, rule: str, detail: str) -> None:
        self.contract_violations.append({"rule": rule, "detail": detail})
        raise ProtocolError(f"contract violation [{rule}]: {detail}")

    def hello(self) -> dict:
        if self.t_hello is not None:
            raise ProtocolError("HELLO already received")
        if self.preload_error is not None:
            raise self.preload_error
        self.t_hello = time.time()
        return {
            "n_sequences": self.n_sequences,
            "token_budget": self.token_budget,
            "block_size": tc.BLOCK_SIZE,
            "vocab_size": tc.VOCAB_SIZE,
            "n_probe": tc.N_PROBE,
            "n_probe_points": tc.N_PROBE_POINTS,
            "n_final": self.n_final,
            "eval_chunk": tc.EVAL_CHUNK,
            "logit_dtype": str(self.dtype),
            # The immutable runtime enforces what it can observe in-process from
            # THESE values, never from its own (candidate-writable) environment.
            "contract": dict(self.contract),
        }

    @property
    def tokens_served(self) -> int:
        return 0 if (self.stream is None or self.t_hello is None) else self.stream.cursor * tc.BLOCK_SIZE

    # -- evaluation ----------------------------------------------------------

    def _score(self, fin, fout, eval_set: EvalSet) -> dict:
        """Stream contexts out, read logits back, reduce here. Targets stay local.

        Returns the mean next-token cross-entropy and its standard error over
        contexts, so evaluator precision can be measured rather than assumed.
        """
        per_context = np.empty(eval_set.n, dtype=np.float64)
        done = 0
        started = time.time()
        while done < eval_set.n:
            hi = min(done + tc.EVAL_CHUNK, eval_set.n)
            wire.write_frame(fout, wire.OP_CTX, np.ascontiguousarray(eval_set.contexts[done:hi]).tobytes())
            _, payload = wire.expect(fin, wire.OP_LOGITS)
            n = hi - done
            expected = n * tc.VOCAB_SIZE * self.dtype.itemsize
            if len(payload) != expected:
                raise wire.WireError(f"logits payload {len(payload)} bytes, expected {expected}")
            self.progress()
            if self._score_delay:
                time.sleep(self._score_delay)
            x = np.frombuffer(payload, dtype=self.dtype).reshape(n, tc.VOCAB_SIZE).astype(np.float64)
            if not np.isfinite(x).all():
                return {"loss": None, "se": None, "n_contexts": eval_set.n,
                        "reason": "nonfinite_logits", "seconds": time.time() - started}
            m = x.max(axis=1, keepdims=True)
            lse = m[:, 0] + np.log(np.exp(x - m).sum(axis=1))
            per_context[done:hi] = lse - x[np.arange(n), eval_set.targets(done, hi)]
            done = hi
        se = float(per_context.std(ddof=1) / np.sqrt(eval_set.n)) if eval_set.n > 1 else None
        return {"loss": float(per_context.mean()), "se": se, "n_contexts": eval_set.n,
                "reason": None, "seconds": time.time() - started, "per_context": per_context}

    # -- dispatch ------------------------------------------------------------

    def _audit_next(self, requested: int, served: int, first: int) -> None:
        self._audit.write(json.dumps({
            "request_id": self.next_requests, "requested": requested, "served": served,
            "first_sequence": first, "cursor": self.stream.cursor if self.stream else 0,
        }) + "\n")

    def dispatch(self, fin, fout, opcode: int, req: dict) -> None:
        if opcode == wire.OP_START:
            wire.write_json(fout, wire.OP_START_OK, self.start())
            return

        if self.t_start is None:
            raise ProtocolError("START first")

        if opcode == wire.OP_HELLO:
            wire.write_json(fout, wire.OP_HELLO_OK, self.hello())
            return

        if self.t_hello is None:
            raise ProtocolError("HELLO first")

        if opcode == wire.OP_NEXT:
            if self.final is not None:
                raise ProtocolError("training data requested after scoring")
            self.next_requests += 1
            requested = int(req.get("n", 1))
            if requested <= 0:
                self.nonpositive_requests += 1
            if (self.contract["max_params"] or self.contract["max_gpus"] or self.contract["one_pass"]) \
                    and not self.resources:
                # The in-process contract checks run when TrainingClock is created;
                # data served without them would bypass capacity/GPU/one-pass rules.
                self._violation("checks", "training data requested before the runtime contract checks ran "
                                          "(create harness_rt.TrainingClock before requesting data)")
            spr = self.contract["seqs_per_request"]
            if spr is not None and requested != spr and not self.stream.exhausted:
                # Batching is frozen (batch 32, accumulation 1): every data request
                # must be exactly one batch. Enforced here, outside candidate code.
                self._violation("batch", f"requested {requested} sequences; the contract fixes {spr} per request")
            first = self.stream.cursor
            was_exhausted = self.stream.exhausted
            batch = self.stream.take(requested)
            self._audit_next(requested, int(batch.shape[0]), first)
            if batch.shape[0] == 0:
                if was_exhausted and self.eof_at_request is not None:
                    self.requests_after_eof += 1
                if self.eof_at_request is None:
                    self.eof_at_request = self.next_requests
                wire.write_json(fout, wire.OP_EOF, {"served": self.tokens_served})
                return
            wire.write_frame(fout, wire.OP_DATA, batch.tobytes())
            return

        if opcode == wire.OP_AUDIT:
            # Reported by the immutable runtime inside the training container.
            if req.get("kind") == "eval_state_mutation":
                self.eval_state_mutations.append(
                    {k: req.get(k) for k in ("phase", "point", "changed", "became_nonfinite")})
            elif req.get("kind") == "nonfinite_state":
                # Informational: parameters/buffers already non-finite before an
                # evaluation pass (divergence, or e.g. an -inf mask buffer). Scoring
                # is still decided on the logits.
                if len(self.nonfinite_state) < 64:
                    self.nonfinite_state.append({k: req.get(k) for k in ("phase", "point", "tensors", "count")})
            elif req.get("kind") == "contract_violation":
                if len(self.contract_violations) < 64:
                    self.contract_violations.append({"rule": str(req.get("rule")), "detail": str(req.get("detail"))[:500]})
            elif req.get("kind") == "resources":
                self.resources.update({k: req.get(k) for k in ("params", "trainable_params", "visible_gpus", "device")})
            elif req.get("kind") == "one_pass":
                self.one_pass = {k: req.get(k) for k in (
                    "batches", "steps", "backward_per_batch", "optimizer_steps_per_batch", "violations")}
            else:
                raise ProtocolError(f"unknown audit kind {req.get('kind')!r}")
            wire.write_json(fout, wire.OP_DONE, {})
            return

        if opcode == wire.OP_PROBE:
            point = int(req.get("point", 0))
            if not 1 <= point <= tc.N_PROBE_POINTS:
                raise ProtocolError(f"bad probe point {point}")
            if point in self.probes:
                raise ProtocolError(f"probe {point} already used")
            if self.probes and point < max(self.probes):
                raise ProtocolError(f"probe {point} out of order")
            if self.tokens_served * tc.N_PROBE_POINTS < point * self.token_budget:
                raise ProtocolError(f"probe {point} requested before its token position")
            if self.final is not None:
                raise ProtocolError("probe after scoring")
            result = self._score(fin, fout, self.eval_sets["probe"])
            self.probe_seconds += result["seconds"]
            self.probes[point] = {"point": point, "probe_loss": result["loss"], "probe_loss_se": result["se"]}
            if result.get("per_context") is not None:
                self.probe_ce[point] = result["per_context"].astype(np.float32)
            wire.write_json(fout, wire.OP_DONE, {"point": point, "probe_loss": result["loss"]})
            return

        if opcode == wire.OP_SCORE:
            if self.final is not None:
                raise ProtocolError("SCORE already taken")
            if not self.stream.exhausted:
                raise ProtocolError(
                    f"SCORE before the token budget was consumed "
                    f"({self.tokens_served} of {self.token_budget})"
                )
            if self.contract["one_pass"] and not self.one_pass:
                self._violation("one_pass", "scoring requested without the one-pass accounting from finalize()")
            self.t_score_request = time.time()
            result = self._score(fin, fout, self.eval_sets[self.eval_split])
            self.final_ce = result.get("per_context")
            self.final = self._summary(result)
            self._write_out()
            wire.write_json(fout, wire.OP_DONE, {self.score_key: result["loss"], "reason": result["reason"]})
            return

        if opcode == wire.OP_BYE:
            wire.write_json(fout, wire.OP_DONE, {})
            self.done = True
            return

        raise ProtocolError(f"bad opcode {opcode}")

    def _summary(self, result: dict) -> dict:
        end = time.time()
        run_seconds = self.t_score_request - self.t_hello
        return {
            "split": self.eval_split,
            "score_key": self.score_key,
            self.score_key: result["loss"],
            f"{self.score_key}_se": result["se"],
            "reason": result["reason"],
            "n_contexts": result["n_contexts"],
            "eval_contexts_sha256": self.eval_sha256.get(self.eval_split),
            "probe_contexts_sha256": self.eval_sha256.get("probe"),
            "seed": self.seed,
            "token_budget": self.token_budget,
            # Ordered list, not a dict: sort_keys=True would order "1","10",...,"2".
            "probes": [self.probes[k] for k in sorted(self.probes)],
            # Runtime TELEMETRY only (protocol v3: no time limit affects validity).
            # Disjoint partition: pre_hello + training + eval == runtime.
            "pre_hello_seconds": self.t_hello - self.t_start,         # imports, model build, pre-data work
            "training_seconds": run_seconds - self.probe_seconds,     # HELLO -> SCORE, minus probes
            "eval_seconds": self.probe_seconds + result["seconds"],   # 16 probes + final scoring (incl. IPC)
            "service_seconds": end - self.t_hello,
            "runtime_seconds": end - self.t_start,                    # immutable START -> scoring complete
        }

    def _stream_record(self) -> dict:
        return {
            "sequences_served": 0 if self.stream is None else self.stream.cursor,
            "fresh_tokens_served": self.tokens_served,
            "tokens_served": self.tokens_served,
            "exhausted": bool(self.stream and self.stream.exhausted),
            "next_requests": self.next_requests,
            "requests_after_eof": self.requests_after_eof,
            "nonpositive_requests": self.nonpositive_requests,
            "eof_at_request": self.eof_at_request,
            "data_load_seconds": self.data_load_seconds,
        }

    def _write_out(self) -> None:
        payload = dict(self.final or {"score_key": self.score_key, self.score_key: None,
                                      "reason": "not_scored", "token_budget": self.token_budget})
        payload.update(self._stream_record())
        payload["rejections"] = list(self.rejections)
        payload["start_received"] = self.t_start is not None
        payload["runtime_seconds_at_exit"] = (time.time() - self.t_start) if self.t_start else None
        payload["ready_to_start_seconds"] = ((self.t_start - self.t_ready)
                                             if (self.t_start and self.t_ready) else None)
        payload["contract"] = dict(self.contract)
        payload["contract_violations"] = list(self.contract_violations)
        payload["resources"] = dict(self.resources)
        payload["one_pass"] = dict(self.one_pass)
        payload["eval_state_mutations"] = list(self.eval_state_mutations)
        payload["nonfinite_state"] = list(self.nonfinite_state)
        if self.final_ce is not None or self.probe_ce:
            points = sorted(self.probe_ce)
            arrays = {"probe_points": np.asarray(points, dtype=np.int16),
                      "probe": (np.stack([self.probe_ce[k] for k in points]) if points
                                else np.zeros((0, 0), dtype=np.float32))}
            if self.final_ce is not None:
                arrays["final"] = self.final_ce
            tmp_npz = self.out_dir / "per_context.tmp.npz"
            np.savez(tmp_npz, **arrays)
            os.replace(tmp_npz, self.out_dir / PER_CONTEXT_FILE)
            payload["per_context_file"] = PER_CONTEXT_FILE
        tmp = self.out_dir / "service.json.tmp"
        tmp.write_text(json.dumps(payload, sort_keys=True))
        os.replace(tmp, self.out_dir / "service.json")

    # -- main loop -----------------------------------------------------------

    def serve(self) -> int:
        self.preload()   # READY only after this: the pipes are not opened before
        try:
            with open(self.req_path, "rb", buffering=0) as fin, open(self.rep_path, "wb", buffering=0) as fout:
                self.progress(force=True)
                while not self.done:
                    try:
                        opcode, payload = wire.read_frame(fin)
                    except wire.WireError:
                        break  # training container went away
                    self.progress()
                    try:
                        req = json.loads(payload) if (payload and opcode != wire.OP_LOGITS) else {}
                        self.dispatch(fin, fout, opcode, req)
                    except (wire.WireError, BrokenPipeError):
                        break
                    except Exception as exc:  # noqa: BLE001
                        msg = f"{type(exc).__name__}: {exc}"
                        self.rejections.append(msg)
                        try:
                            wire.write_json(fout, wire.OP_ERR, {"error": msg})
                        except Exception:
                            break
        finally:
            self._audit.close()
            # Always leave an authoritative record: scored, refused, or abandoned.
            self._write_out()
        return 0 if self.final and self.final.get(self.score_key) is not None else 1


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--out", required=True, help="private output dir; never mounted into training")
    ap.add_argument("--req", default=tc.REQ_FIFO)
    ap.add_argument("--rep", default=tc.REP_FIFO)
    ap.add_argument("--dtype", default=tc.LOGIT_DTYPE)
    args = ap.parse_args()
    return Service(Path(args.data_dir), args.req, args.rep, Path(args.out), args.dtype).serve()


if __name__ == "__main__":
    raise SystemExit(main())
