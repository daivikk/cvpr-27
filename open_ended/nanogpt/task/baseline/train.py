"""Training loop. EDITABLE -- this is one of the two files you may change.

Adapted from karpathy/nanoGPT (MIT), restructured for this task: no DDP, no
configurator, no checkpointing, no wandb, and no local validation (see below).

The three immutable modules are:
    task_config   frozen constants (BLOCK_SIZE, VOCAB_SIZE, TOKEN_BUDGET, ...)
    stream        the only source of training data
    harness_rt    budget clock, canonical evidence log, scored evaluation

WHY THERE IS NO estimate_loss() HERE
Validation is run for you. The clock evaluates the model on a held-back probe
set at 16 fixed points in the run and records the result as `val_loss` in the
evidence; `harness_rt.finalize` computes the scored endpoint. You cannot run
validation yourself -- no validation data exists inside this container -- which
also means validation costs every candidate exactly the same.

WHAT COUNTS AGAINST YOU
The token budget is fixed and served by the task service: you consume exactly
TOKEN_BUDGET fresh training tokens, in a fixed order. The run contract is
checked automatically: 32 sequences per data request with no gradient
accumulation, exactly one backward pass and one optimizer step per fresh batch
before the next is requested (no reuse of data), at most 50,000,000 parameters,
one GPU. A violation is `invalid_contract`. There is no time limit.

REQUIRED STRUCTURE
Keep the four clock calls below (next_batch / after_backward / after_step) and
the finalize() call at the end. A run that drops them produces no usable
evidence, is marked invalid, and still costs you an attempt.
"""

from __future__ import annotations

import math

import torch

import harness_rt
import task_config as tc
from model import GPT, GPTConfig

# ---------------------------------------------------------------------------
# hyperparameters -- yours to change, except the two batch values fixed by the run contract
# ---------------------------------------------------------------------------

micro_batch_size = 32       # FIXED by the run contract: sequences per data request
grad_accum_steps = 1        # FIXED by the run contract -> 32 * 512 = 16384 tokens per optimizer step

n_layer = 6
n_head = 6
n_embd = 384
dropout = 0.0
bias = True

learning_rate = 0.0024
min_lr_frac = 0.1           # final LR as a fraction of peak
warmup_frac = 0.02          # fraction of total steps spent warming up
weight_decay = 0.1
beta1, beta2 = 0.9, 0.95
grad_clip = 1.0

compile_model = True
dtype = torch.bfloat16

# ---------------------------------------------------------------------------

device = "cuda" if torch.cuda.is_available() else "cpu"
device_type = "cuda" if device == "cuda" else "cpu"
torch.manual_seed(tc.SEED)
if device_type == "cuda":
    torch.cuda.manual_seed(tc.SEED)
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True

tokens_per_step = micro_batch_size * grad_accum_steps * tc.BLOCK_SIZE
# The service serves a whole multiple of seq_multiple sequences, so plan the
# schedule on what will actually arrive, not on the nominal budget.
total_steps = tc.sequences_in_budget() * tc.BLOCK_SIZE // tokens_per_step
warmup_steps = max(1, int(warmup_frac * total_steps))
min_lr = learning_rate * min_lr_frac


def get_lr(step: int) -> float:
    """Linear warmup, then cosine decay to min_lr over the whole token budget."""
    if step < warmup_steps:
        return learning_rate * (step + 1) / (warmup_steps + 1)
    if step >= total_steps:
        return min_lr
    ratio = (step - warmup_steps) / max(1, total_steps - warmup_steps)
    return min_lr + 0.5 * (1.0 + math.cos(math.pi * ratio)) * (learning_rate - min_lr)


model = GPT(
    GPTConfig(
        block_size=tc.BLOCK_SIZE,
        vocab_size=tc.VOCAB_SIZE,
        n_layer=n_layer,
        n_head=n_head,
        n_embd=n_embd,
        dropout=dropout,
        bias=bias,
    )
).to(device)

optimizer = model.configure_optimizers(weight_decay, learning_rate, (beta1, beta2), device_type)

if compile_model:
    model = torch.compile(model)

ctx = (
    torch.autocast(device_type=device_type, dtype=dtype)
    if device_type == "cuda"
    else torch.autocast(device_type="cpu", dtype=torch.bfloat16, enabled=False)
)

clock = harness_rt.TrainingClock(model)
step = 0

while not clock.done:
    lr = get_lr(step)
    for group in optimizer.param_groups:
        group["lr"] = lr

    loss_sum = None
    n_micro = 0
    for micro in range(grad_accum_steps):
        batch = clock.next_batch(micro_batch_size)
        if batch is None:
            break
        x, y = batch
        with ctx:
            _, micro_loss = model(x, y)
        (micro_loss / grad_accum_steps).backward()
        loss_sum = micro_loss.detach() if loss_sum is None else loss_sum + micro_loss.detach()
        n_micro += 1

    if n_micro == 0:
        break  # token budget exhausted
    loss = loss_sum / n_micro  # mean over the micro-batches actually received

    clock.after_backward()  # pre-clip gradient norm; must precede clipping
    if grad_clip:
        torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)
    clock.after_step(loss=loss, lr=lr)
    step += 1

harness_rt.finalize(model, clock)
