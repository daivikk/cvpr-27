"""Training-side client for the task service. IMMUTABLE.

This is the only source of training data inside the training container: no
dataset file is bound into its mount namespace. The service decides what the
next sequence is and when the token budget is exhausted, so neither the batch
size nor anything else in editable code can change which examples are seen or
how many.
"""

from __future__ import annotations

import json
import os

import numpy as np
import torch

import task_config as tc
import wire


class TaskStream:
    """One connection to the task service, for the lifetime of a run."""

    def __init__(self):
        # The immutable entry wrapper opened the pipes and sent START before any
        # editable code ran; reuse its descriptors. Without the wrapper there is
        # no START and the service refuses every request.
        fds = os.environ.get("NANOGPT_IPC_FDS")
        if fds:
            wfd, rfd = (int(x) for x in fds.split(":"))
            self._fout = os.fdopen(wfd, "wb", buffering=0, closefd=False)
            self._fin = os.fdopen(rfd, "rb", buffering=0, closefd=False)
        else:
            self._fout = open(tc.REQ_FIFO, "wb", buffering=0)
            self._fin = open(tc.REP_FIFO, "rb", buffering=0)
        # The seed, budget and evaluation split are set by the harness in the
        # service's own environment. Nothing sent from here is trusted, so we
        # send nothing but the greeting.
        wire.write_json(self._fout, wire.OP_HELLO, {})
        _, self.info = wire.read_json(self._fin)
        self.block = int(self.info["block_size"])
        self.token_budget = int(self.info["token_budget"])
        self.n_sequences = int(self.info["n_sequences"])
        self.tokens_served = 0
        self.sequences_served = 0
        self.exhausted = False

    # -- training data -------------------------------------------------------

    def next_batch(self, n: int, device=None):
        """Return (x, y) int64 tensors of shape [n, BLOCK_SIZE], or None at EOF.

        Call it as many times per optimizer step as gradient accumulation
        needs: the stream is a flat ordered sequence, so accumulation changes
        the grouping into updates, not the data.
        """
        if self.exhausted:
            return None
        wire.write_json(self._fout, wire.OP_NEXT, {"n": int(n)})
        opcode, payload = wire.expect(self._fin, wire.OP_DATA, wire.OP_EOF)
        if opcode == wire.OP_EOF:
            self.exhausted = True
            return None
        span = self.block + 1
        buf = np.frombuffer(payload, dtype=np.uint16)
        seqs = torch.from_numpy(buf.reshape(-1, span).astype(np.int64))
        self.sequences_served += seqs.shape[0]
        self.tokens_served += seqs.shape[0] * self.block
        x = seqs[:, :-1].contiguous()
        y = seqs[:, 1:].contiguous()
        if device is not None:
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
        return x, y

    @property
    def progress(self) -> float:
        """Fraction of the token budget consumed, in [0, 1]."""
        return self.tokens_served / max(self.token_budget, 1)

    # -- evaluation handshakes (driven by harness_rt, never by editable code) --

    def _eval(self, opcode: int, body: dict, forward) -> dict:
        wire.write_json(self._fout, opcode, body)
        while True:
            op, payload = wire.expect(self._fin, wire.OP_CTX, wire.OP_DONE)
            if op == wire.OP_DONE:
                return json.loads(payload) if payload else {}
            ctx = np.frombuffer(payload, dtype=np.uint16).reshape(-1, self.block)
            logits = forward(torch.from_numpy(ctx.astype(np.int64)))
            wire.write_frame(self._fout, wire.OP_LOGITS, logits)

    def audit(self, kind: str, **fields) -> None:
        """Integrity report to the task service, recorded in its authoritative output."""
        wire.write_json(self._fout, wire.OP_AUDIT, {"kind": kind, **fields})
        wire.expect(self._fin, wire.OP_DONE)

    def probe(self, point: int, forward) -> dict:
        return self._eval(wire.OP_PROBE, {"point": int(point)}, forward)

    def score(self, forward) -> dict:
        return self._eval(wire.OP_SCORE, {}, forward)

    def close(self) -> None:
        try:
            wire.write_json(self._fout, wire.OP_BYE, {})
            wire.read_frame(self._fin)
        except Exception:
            pass
        finally:
            for fh in (self._fout, self._fin):
                try:
                    fh.close()
                except Exception:
                    pass


_SESSION: TaskStream | None = None


def session() -> TaskStream:
    """Process-wide singleton. One connection per scored run."""
    global _SESSION
    if _SESSION is None:
        _SESSION = TaskStream()
    return _SESSION
