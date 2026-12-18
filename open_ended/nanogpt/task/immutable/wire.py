"""Framed binary protocol between the training container and the task service.

IMMUTABLE. Imported by both sides. The training container has no dataset file
in its mount namespace, so this pipe is its only source of tokens; the service
is therefore the structural enforcement point for the token budget, and the
sole holder of every target token.

Frame layout (little-endian):

    magic     4 bytes   b"NGP1"
    opcode    uint16
    flags     uint16    reserved, always 0
    length    uint64    payload byte count
    payload   `length` bytes

Strict request/response alternation; one outstanding request at a time.
"""

from __future__ import annotations

import json
import struct

MAGIC = b"NGP1"
HEADER = struct.Struct("<4sHHQ")
HEADER_SIZE = HEADER.size  # 16

# Training container -> service
OP_HELLO = 1  # json {seed, token_budget, block_size, eval_split}
OP_NEXT = 2  # json {n}: request n training sequences
OP_PROBE = 3  # json {point}: begin a mid-training validation checkpoint
OP_SCORE = 4  # json {}: begin the final scored evaluation
OP_LOGITS = 5  # raw float logits for the chunk just received
OP_BYE = 6  # json {}: clean shutdown
OP_AUDIT = 7  # json {kind, ...}: runtime integrity report (e.g. model state changed during eval)
OP_START = 8  # json {}: sent ONCE by the immutable training entry wrapper before any editable code runs

# Service -> training container
OP_HELLO_OK = 129  # json {n_sequences, block_size, vocab_size, ...}
OP_DATA = 130  # raw uint16, n x (block_size + 1)
OP_EOF = 131  # json {served}: token budget exhausted
OP_CTX = 132  # raw uint16, n x block_size  (contexts only; never targets)
OP_DONE = 133  # json: probe -> {point, probe_loss}; score -> {<split>_val_loss}
OP_START_OK = 134  # json {}: the wall-guard clock is running
OP_ERR = 255  # json {error}

_NAMES = {v: k for k, v in list(globals().items()) if k.startswith("OP_")}


class WireError(RuntimeError):
    pass


def op_name(op: int) -> str:
    return _NAMES.get(op, f"OP_{op}")


def write_frame(fh, opcode: int, payload: bytes = b"") -> None:
    fh.write(HEADER.pack(MAGIC, opcode, 0, len(payload)))
    if payload:
        fh.write(payload)
    fh.flush()


def write_json(fh, opcode: int, obj) -> None:
    write_frame(fh, opcode, json.dumps(obj, separators=(",", ":")).encode())


def _read_exactly(fh, n: int) -> bytes:
    """Read exactly n bytes or raise. A short read on a FIFO means the peer died."""
    chunks = []
    remaining = n
    while remaining:
        b = fh.read(remaining)
        if not b:
            raise WireError(f"peer closed after {n - remaining} of {n} bytes")
        chunks.append(b)
        remaining -= len(b)
    return b"".join(chunks)


def read_frame(fh) -> tuple[int, bytes]:
    head = _read_exactly(fh, HEADER_SIZE)
    magic, opcode, flags, length = HEADER.unpack(head)
    if magic != MAGIC:
        raise WireError(f"bad magic {magic!r}")
    if flags:
        raise WireError(f"unexpected flags {flags}")
    return opcode, (_read_exactly(fh, length) if length else b"")


def read_json(fh) -> tuple[int, dict]:
    opcode, payload = read_frame(fh)
    obj = json.loads(payload) if payload else {}
    if opcode == OP_ERR:
        raise WireError(f"service error: {obj.get('error')}")
    return opcode, obj


def expect(fh, *opcodes: int) -> tuple[int, bytes]:
    opcode, payload = read_frame(fh)
    if opcode == OP_ERR:
        raise WireError(f"service error: {json.loads(payload or b'{}').get('error')}")
    if opcode not in opcodes:
        want = "/".join(op_name(o) for o in opcodes)
        raise WireError(f"expected {want}, got {op_name(opcode)}")
    return opcode, payload
