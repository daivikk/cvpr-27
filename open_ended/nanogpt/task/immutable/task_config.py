"""Frozen task constants. IMMUTABLE: not editable by the research agent.

Read by the agent's train.py, by the immutable runtime (harness_rt, stream),
and by the out-of-process task service. The harness sets the env overrides in
the scored container; editable code cannot reach them in any other way.
"""

from __future__ import annotations

import os

# --- Problem definition (never varies within an experiment) -----------------

# Sequence length. Immutable so that cross-entropy per token is directly
# comparable across every candidate: a model trained at a different context
# length would not be measuring the same quantity. Local / sliding-window
# attention is still explorable *within* BLOCK_SIZE.
BLOCK_SIZE = 512

# GPT-2 BPE, padded to a multiple of 64. Immutable: a fixed tokenizer is what
# makes nats/token comparable across candidates.
VOCAB_SIZE = 50304
REAL_VOCAB_SIZE = 50257  # tiktoken gpt2; ids in [REAL_VOCAB_SIZE, VOCAB_SIZE) never occur

# --- Budget -----------------------------------------------------------------

# Training tokens served to the candidate. Enforced structurally: the task
# service serves exactly this many and then returns EOF. Calibrated in pilot
# P0; the default here is the planning value, not a frozen paper value.
TOKEN_BUDGET = int(os.environ.get("NANOGPT_TOKEN_BUDGET", 50_000_000))

# Protocol v3 has no wall-clock budget: runtime is telemetry only. The remaining
# experimental contract (batch 32 / accumulation 1, parameter ceiling, one GPU,
# one backward pass and one update per fresh batch) is set in the TASK SERVICE's
# environment and handed to harness_rt at HELLO, never read from this process's
# environment, which candidate code could modify.

# --- Evaluation -------------------------------------------------------------
#
# Two validation sets with distinct roles and costs (design doc section 5.4):
#   val_probe    cheap, used for the N_PROBE_POINTS mid-training checkpoints
#   val_research the endpoint the agent optimises
#   val_heldout  the paper endpoint; never touched during research
#
# All three are scored by the same next-token-only protocol, in which the
# service holds the targets and the model never sees them (section 5.3).

# Sizes are env-overridable so the harness can pin them per run (they are part
# of the frozen config and are hashed into the manifest) and so tests can run
# a full protocol exchange without a GPU. N_BINS and N_PROBE_POINTS are NOT
# overridable: they fix the shape of the canonical evidence object.
N_PROBE = int(os.environ.get("NANOGPT_N_PROBE", 2048))  # contexts per checkpoint
N_PROBE_POINTS = 16  # validation checkpoints per run
N_RESEARCH = int(os.environ.get("NANOGPT_N_RESEARCH", 16384))  # final research score
N_HELDOUT = int(os.environ.get("NANOGPT_N_HELDOUT", 65536))  # held-out paper endpoint

# Contexts per IPC chunk. Bounds peak memory on both sides of the pipe.
EVAL_CHUNK = 256

# Logits are sent to the service as full, unreduced vectors in this dtype.
# float32 is deliberate and is a *security* property, not a precision
# preference: the service must compute logsumexp itself from a complete
# distribution, so a candidate cannot misreport a normaliser it did not
# compute. See design doc section 5.3.
LOGIT_DTYPE = os.environ.get("NANOGPT_LOGIT_DTYPE", "float32")

# --- Canonical evidence shape ----------------------------------------------

# Trajectory bins, indexed by token progress (not by step). Always exactly
# this many, for every candidate, however many optimizer steps it ran.
N_BINS = 128

# --- Paths inside the scored container --------------------------------------

RUN_DIR = os.environ.get("NANOGPT_RUN_DIR", "/run")
IPC_DIR = os.path.join(RUN_DIR, "ipc")
REQ_FIFO = os.path.join(IPC_DIR, "req")  # training container -> service
REP_FIFO = os.path.join(IPC_DIR, "rep")  # service -> training container
VAL_JSON = os.path.join(RUN_DIR, "val.json")  # authoritative score, service-written
STEP_LOG = os.path.join(RUN_DIR, "steps.jsonl")  # canonical bin log

# Which validation set the service should use for the final score of this run.
EVAL_SPLIT = os.environ.get("NANOGPT_EVAL_SPLIT", "research")  # research | heldout

# Seed for model init and for the service's training-sequence permutation.
SEED = int(os.environ.get("NANOGPT_SEED", 1337))


# The service serves a whole multiple of this many sequences, so every
# power-of-two batch size up to 256 sequences divides the stream exactly. A
# ragged final batch otherwise (a) forces a torch.compile recompile at the very
# end of the run and (b) yields a partial gradient-accumulation step whose
# logged loss is scaled wrongly -- both observed in the Luna smoke.
SEQ_MULTIPLE = int(os.environ.get("NANOGPT_SEQ_MULTIPLE", 256))


def sequences_in_budget(token_budget: int | None = None) -> int:
    """Number of (BLOCK_SIZE + 1) training sequences the service will serve."""
    budget = TOKEN_BUDGET if token_budget is None else int(token_budget)
    n = (budget // BLOCK_SIZE) // SEQ_MULTIPLE * SEQ_MULTIPLE
    if n <= 0:
        raise ValueError(f"token budget {budget} is smaller than {SEQ_MULTIPLE} sequences")
    return n
