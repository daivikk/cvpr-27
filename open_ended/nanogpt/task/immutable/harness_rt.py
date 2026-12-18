"""Immutable run-time: budget clock, canonical evidence logger, scoring driver.

IMMUTABLE. The agent's train.py must drive `TrainingClock` and must end with
`finalize(model)`; a run that does neither is `invalid_telemetry` or
`invalid_evaluation` and consumes an attempt.

Canonical evidence is binned by *token progress*, never by step, and always has
exactly N_BINS rows and N_PROBE_POINTS validation slots -- for a 30-step run and
for a 30 000-step run alike. Empty bins are emitted with n_steps=0 and nulls.
Within a bin we carry both a mean and a max for train loss and gradient norm,
so a single-step instability inside a busy bin is not averaged away.

Neither renderer ever aggregates, smooths or subsamples: all of that happens
here, once, before the Text/Vision branch.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import torch

import stream as _stream
import task_config as tc

# Most recently constructed clock, so finalize(model) can be called without
# threading the clock through the agent's training loop.
_ACTIVE: list["TrainingClock"] = []

_PROBE_EVERY = tc.N_BINS // tc.N_PROBE_POINTS  # bins between validation checkpoints


class EvalStateMutation(RuntimeError):
    pass


class ContractViolation(RuntimeError):
    """Deterministic experimental-contract violation (protocol v3): capacity,
    GPUs, batching or one-pass training. Never raised for runtime."""


def count_parameters(model) -> tuple[int, int]:
    """(all parameter elements, trainable parameter elements), each unique
    Parameter counted once (tied weights once). The contract ceiling applies to
    ALL parameters, so freezing a tensor cannot move capacity outside the count."""
    total = trainable = 0
    for p in model.parameters():   # deduplicates shared Parameters
        total += p.numel()
        if p.requires_grad:
            trainable += p.numel()
    return total, trainable


def _state_tensors(model) -> dict[str, torch.Tensor]:
    named = {f"param:{n}": t for n, t in model.named_parameters()}
    named.update({f"buffer:{n}": t for n, t in model.named_buffers()})
    return named


def _state_snapshot(model) -> dict[str, torch.Tensor]:
    return {k: t.detach().clone() for k, t in _state_tensors(model).items()}


def _same_bits(a: torch.Tensor, b: torch.Tensor) -> bool:
    """Exact, NaN-safe equality: identical shape, dtype and bit pattern.

    torch.equal() is value equality, and NaN != NaN, so an untouched diverged
    model used to look "mutated" (protocol v1 bug, engineering pair eng02). Bit
    equality is strictly stronger than value equality for every finite value and
    also detects changes between different non-finite values or -0.0/+0.0."""
    if a.shape != b.shape or a.dtype != b.dtype:
        return False
    if a.numel() == 0:
        return True
    if a.is_floating_point() or a.is_complex():
        return torch.equal(a.detach().contiguous().view(torch.uint8), b.detach().contiguous().view(torch.uint8))
    return torch.equal(a.detach(), b.detach())


def _nonfinite_tensors(tensors: dict[str, torch.Tensor]) -> list[str]:
    return sorted(k for k, t in tensors.items()
                  if (t.is_floating_point() or t.is_complex()) and t.numel() and not bool(torch.isfinite(t).all()))


def _state_changes(model, snapshot: dict[str, torch.Tensor]) -> list[str]:
    now = _state_tensors(model)
    changed = sorted(set(now) ^ set(snapshot))  # added or removed tensors
    for k, before in snapshot.items():
        t = now.get(k)
        if t is None:
            continue
        if not _same_bits(t, before):
            changed.append(k)
    return changed


def _restore_state(model, snapshot: dict[str, torch.Tensor]) -> None:
    now = _state_tensors(model)
    with torch.no_grad():
        for k, before in snapshot.items():
            t = now.get(k)
            if t is not None and t.shape == before.shape:
                t.copy_(before)


def _grad_sq_norm(params) -> torch.Tensor:
    grads = [p.grad for p in params if p.grad is not None]
    if not grads:
        return torch.zeros((), device="cpu")
    return torch.stack([g.detach().float().pow(2).sum() for g in grads]).sum()


def _flat_params(params) -> torch.Tensor:
    return torch.cat([p.detach().float().reshape(-1) for p in params])


class TrainingClock:
    """Owns the token budget, the wall timer and the canonical bin log."""

    def __init__(self, model, ema_beta: float = 0.95):
        self.model = model
        self.params = [p for p in model.parameters() if p.requires_grad]
        self.stream = _stream.session()
        self.device = next(model.parameters()).device
        self.ema_beta = ema_beta

        self.t0 = time.perf_counter()
        self.bin_t0 = self.t0
        self.bin_tokens0 = 0
        self.bin_index = 0
        self.steps = 0
        self.eval_seconds = 0.0
        self._ema = None
        self._prev_flat = None
        self._pending_grad_sq = None

        self._rows: list[dict] = []
        self._probe_losses: dict[int, float] = {}
        self._reset_accum()

        self._log = open(tc.STEP_LOG, "w")
        _ACTIVE.clear()
        _ACTIVE.append(self)
        self._init_contract(model)

    # -- experimental contract (protocol v3) ---------------------------------

    def _violate(self, rule: str, detail: str) -> None:
        self.stream.audit("contract_violation", rule=rule, detail=detail)
        raise ContractViolation(f"contract violation [{rule}]: {detail}")

    def _init_contract(self, model) -> None:
        """Checked BEFORE any training data is requested. Values come from the task
        service (HELLO), not from this process's environment."""
        self.contract = dict(self.stream.info.get("contract") or {})
        total, trainable = count_parameters(model)
        gpus = torch.cuda.device_count() if torch.cuda.is_available() else 0
        self.stream.audit("resources", params=total, trainable_params=trainable,
                          visible_gpus=gpus, device=str(self.device))
        cap = self.contract.get("max_params")
        if cap and total > cap:
            self._violate("capacity", f"model has {total:,} parameters; the contract allows at most {cap:,}")
        max_gpus = self.contract.get("max_gpus")
        if max_gpus and gpus > max_gpus:
            self._violate("gpus", f"{gpus} GPUs are visible; the contract allows {max_gpus}")
        # One pass over the fresh stream: exactly one backward pass (one gradient
        # accumulation into every trained parameter that receives a gradient) and
        # one optimizer step per fresh batch. Counted by autograd hooks on the
        # parameters, so it holds for any loop or optimizer the candidate writes.
        self._one_pass = bool(self.contract.get("one_pass"))
        self._batches = 0
        self._accum = [0] * len(self.params)
        self._backward_hist: dict[int, int] = {}
        # torch.optim step calls per fresh batch (telemetry: fused optimizers do not
        # bump parameter version counters, so updates are counted at the optimizer).
        self._opt_steps = 0
        self._opt_hist: dict[int, int] = {}
        self._pending_check = False
        if self._one_pass:
            for i, p in enumerate(self.params):
                p.register_post_accumulate_grad_hook(lambda _p, i=i: self._bump(i))
            from torch.optim.optimizer import register_optimizer_step_post_hook
            register_optimizer_step_post_hook(lambda _opt, _args, _kwargs: self._count_optimizer_step())

    def _bump(self, i: int) -> None:
        self._accum[i] += 1

    def _count_optimizer_step(self) -> None:
        self._opt_steps += 1

    def _check_batch(self) -> None:
        """Account for the batch consumed since the previous data request."""
        backward = max(self._accum) if self._accum else 0
        self._accum = [0] * len(self.params)
        self._opt_hist[self._opt_steps] = self._opt_hist.get(self._opt_steps, 0) + 1
        self._opt_steps = 0
        self._backward_hist[backward] = self._backward_hist.get(backward, 0) + 1
        self._pending_check = False
        if backward != 1:
            self._violate("one_pass", f"fresh batch {self._batches} received {backward} backward passes; "
                                      "the contract requires exactly one per fresh batch (no replay, no inner loops)")

    def _one_pass_summary(self) -> dict:
        return {
            "batches": self._batches, "steps": self.steps,
            "backward_per_batch": {str(k): v for k, v in sorted(self._backward_hist.items())},
            "optimizer_steps_per_batch": {str(k): v for k, v in sorted(self._opt_hist.items())},
        }

    # -- accumulation --------------------------------------------------------

    def _reset_accum(self) -> None:
        z = lambda: torch.zeros((), device=self.device)  # noqa: E731
        self._loss_sum, self._loss_max = z(), z()
        self._gn_sum, self._gn_max = z(), z()
        self._bin_steps = 0
        self._last_lr = None

    @property
    def progress(self) -> float:
        return self.stream.progress

    @property
    def done(self) -> bool:
        return self.stream.exhausted

    def next_batch(self, n: int):
        """Pull n sequences. Returns (x, y) on the model's device, or None at EOF."""
        if self._one_pass and self._pending_check:
            self._check_batch()
        batch = self.stream.next_batch(n, device=self.device)
        if batch is not None:
            self._batches += 1
            self._pending_check = True
        return batch

    def after_backward(self) -> None:
        """Call once per optimizer step, after backward() and BEFORE clipping.

        Records the pre-clip global gradient norm. Stays on device: no sync.
        """
        self._pending_grad_sq = _grad_sq_norm(self.params)

    def after_step(self, loss, lr: float) -> None:
        """Call once per optimizer step, after optimizer.step().

        `loss` may be a tensor (preferred: no host sync) or a float.
        """
        lt = loss.detach().float() if torch.is_tensor(loss) else torch.tensor(
            float(loss), device=self.device
        )
        self._loss_sum = self._loss_sum + lt
        self._loss_max = torch.maximum(self._loss_max, lt)
        if self._pending_grad_sq is not None:
            gn = self._pending_grad_sq.sqrt().to(self.device)
            self._gn_sum = self._gn_sum + gn
            self._gn_max = torch.maximum(self._gn_max, gn)
            self._pending_grad_sq = None
        self._last_lr = float(lr)
        self._bin_steps += 1
        self.steps += 1

        # Close every bin the run has now passed. The first close carries the
        # accumulated stats; any further ones are genuinely empty bins, which we
        # still emit so the canonical object's shape never varies.
        target = min(int(self.progress * tc.N_BINS), tc.N_BINS - 1)
        while self.bin_index < target:
            self._close_bin()

    # -- binning -------------------------------------------------------------

    def _close_bin(self) -> None:
        idx = self.bin_index
        if self._bin_steps:
            if self.device.type == "cuda":
                torch.cuda.synchronize()
            wall = time.perf_counter() - self.bin_t0
            n = self._bin_steps
            loss_mean = float(self._loss_sum.item()) / n
            loss_max = float(self._loss_max.item())
            gn_mean = float(self._gn_sum.item()) / n
            gn_max = float(self._gn_max.item())
            self._ema = loss_mean if self._ema is None else (
                self.ema_beta * self._ema + (1 - self.ema_beta) * loss_mean
            )
            tokens = self.stream.tokens_served - self.bin_tokens0
            flat = _flat_params(self.params)
            if self._prev_flat is None:
                update_ratio = None
            else:
                denom = float(flat.norm().item())
                # Normalised per optimizer step: a raw per-bin displacement
                # doubles whenever two steps land in one bin, which reads as a
                # periodic instability that is really step/bin aliasing.
                update_ratio = (
                    float((flat - self._prev_flat).norm().item()) / denom / n if denom else None
                )
            self._prev_flat = flat
            row = {
                "bin": idx,
                "progress_pct": round(100.0 * (idx + 1) / tc.N_BINS, 1),
                "tokens_M": round(self.stream.tokens_served / 1e6, 2),
                "n_steps": n,
                "train_loss_mean": loss_mean,
                "train_loss_max": loss_max,
                "train_loss_ema": self._ema,
                "probe_loss": None,
                "lr": self._last_lr,
                "grad_norm_mean": gn_mean,
                "grad_norm_max": gn_max,
                "dt_ms_mean": 1000.0 * wall / n,
                "tok_per_sec_mean": tokens / wall if wall > 0 else 0.0,
                "update_ratio_mean": update_ratio,
                "elapsed_s": time.perf_counter() - self.t0,
            }
        else:
            # Empty bin. Shape is invariant: the object never gets shorter.
            row = {
                "bin": idx,
                "progress_pct": round(100.0 * (idx + 1) / tc.N_BINS, 1),
                "tokens_M": round(self.stream.tokens_served / 1e6, 2),
                "n_steps": 0,
                "train_loss_mean": None,
                "train_loss_max": None,
                "train_loss_ema": self._ema,
                "probe_loss": None,
                "lr": self._last_lr,
                "grad_norm_mean": None,
                "grad_norm_max": None,
                "dt_ms_mean": None,
                "tok_per_sec_mean": None,
                "update_ratio_mean": None,
                "elapsed_s": time.perf_counter() - self.t0,
            }

        if (idx + 1) % _PROBE_EVERY == 0:
            point = (idx + 1) // _PROBE_EVERY
            row["probe_loss"] = self._run_probe(point)

        self._rows.append(row)
        self._log.write(json.dumps(row) + "\n")
        self._log.flush()

        self.bin_index += 1
        self.bin_t0 = time.perf_counter()
        self.bin_tokens0 = self.stream.tokens_served
        self._reset_accum()

    # -- evaluation ----------------------------------------------------------

    def _forward_fn(self):
        """Next-token logits only. The service holds the targets; we never see them."""
        dtype = tc.LOGIT_DTYPE

        def fn(ctx_cpu: torch.Tensor) -> bytes:
            x = ctx_cpu.to(self.device, non_blocking=True)
            with torch.no_grad():
                out = self.model(x)
                logits = out[0] if isinstance(out, (tuple, list)) else out
                # Never assume anything about what candidate code hands back:
                # it may still be attached to a graph, be a non-contiguous view,
                # or be in any dtype. Detach and normalise before it leaves here.
                last = logits[:, -1, :].detach().float().contiguous().cpu()
            return last.numpy().astype(dtype).tobytes()

        return fn

    def _guarded_eval(self, phase: str, point: int | None, call):
        """Run one evaluation so that it cannot become an opportunity to adapt.

        model.py is arbitrary code: no_grad() does not stop it from writing to
        parameters, buffers or other persistent state inside forward(). We copy
        every parameter and buffer before the pass, compare afterwards, and on
        any change restore the pre-evaluation state, report it to the task
        service (which records it in the authoritative output, making the run
        invalid_evaluation), and stop the run.

        The comparison is bit-exact, so a state that already holds NaN/Inf and is
        left untouched is not a mutation. Non-finite state present BEFORE the pass
        (a diverged model, or e.g. an -inf mask buffer) is reported truthfully to
        the service as nonfinite_state and evaluation proceeds; whether the run is
        scorable is then decided by the service on the logits (non-finite logits
        make it invalid_evaluation). A tensor that turns non-finite DURING the pass
        is a mutation and is reported as such, with the tensors named.
        """
        snapshot = _state_snapshot(self.model)
        pre_nonfinite = _nonfinite_tensors(snapshot)
        if pre_nonfinite:
            self.stream.audit("nonfinite_state", phase=phase, point=point,
                              tensors=pre_nonfinite[:20], count=len(pre_nonfinite))
        was_training = self.model.training
        self.model.eval()
        t0 = time.perf_counter()
        try:
            result = call(self._forward_fn())
        finally:
            if was_training:
                self.model.train()
        self.eval_seconds += time.perf_counter() - t0
        changed = _state_changes(self.model, snapshot)
        if changed:
            now = _state_tensors(self.model)
            became_nonfinite = sorted(set(_nonfinite_tensors({k: now[k] for k in changed if k in now}))
                                      - set(pre_nonfinite))
            _restore_state(self.model, snapshot)
            self.stream.audit("eval_state_mutation", phase=phase, point=point, changed=changed[:20],
                              became_nonfinite=became_nonfinite[:20])
            raise EvalStateMutation(
                f"model state changed during {phase} evaluation "
                f"({len(changed)} tensors, e.g. {changed[:3]}); evaluation must not modify "
                "parameters or buffers. State was restored and the run is invalid."
            )
        return result

    def _run_probe(self, point: int) -> float | None:
        result = self._guarded_eval("probe", point, lambda fn: self.stream.probe(point, fn))
        loss = result.get("probe_loss")
        if loss is not None:
            self._probe_losses[point] = float(loss)
        return loss

    # -- termination ---------------------------------------------------------

    def flush(self) -> None:
        """Emit every remaining bin so the canonical object always has N_BINS rows."""
        while self.bin_index < tc.N_BINS:
            self._close_bin()
        self._log.close()


def finalize(model, clock: TrainingClock | None = None) -> dict:
    """Run the scored evaluation and close out the run.

    The authoritative score is computed and written by the task service; this
    only drives the handshake and records agent-side facts the harness
    cross-checks against the service's own timing.
    """
    clock = clock or _ACTIVE[0]

    # Close every remaining bin FIRST. flush() may still owe one or more
    # validation checkpoints, and those must be measured during the run, not
    # after the scored evaluation has already been taken.
    clock.flush()
    training_seconds = time.perf_counter() - clock.t0 - clock.eval_seconds

    cap = clock.contract.get("max_params")
    if cap:
        # Re-checked on the model that is about to be scored: parameters added after
        # TrainingClock was created (lazy modules, late growth) count too.
        for m in {id(clock.model): clock.model, id(model): model}.values():
            total, _ = count_parameters(m)
            if total > cap:
                clock._violate("capacity", f"model has {total:,} parameters at scoring; "
                                           f"the contract allows at most {cap:,}")

    if clock._one_pass:
        # Account for a final batch whose EOF request never came, then require one
        # optimizer step per fresh batch, before anything is scored.
        if clock._pending_check:
            clock._check_batch()
        summary = clock._one_pass_summary()
        clock.stream.audit("one_pass", **summary, violations=0)
        if clock.steps != clock._batches:
            clock._violate("steps", f"{clock.steps} optimizer steps for {clock._batches} fresh batches; "
                                    "the contract requires exactly one step per fresh batch")

    result = clock._guarded_eval("score", None, clock.stream.score)

    cfg = getattr(model, "config", None)
    n_params = sum(p.numel() for p in model.parameters())
    final = {
        "num_steps": clock.steps,
        "num_params_M": n_params / 1e6,
        "n_layer": getattr(cfg, "n_layer", None),
        "n_embd": getattr(cfg, "n_embd", None),
        "batch_tokens": (
            clock.stream.tokens_served // clock.steps if clock.steps else None
        ),
        "tokens_M": clock.stream.tokens_served / 1e6,
        "training_seconds": training_seconds,
        "eval_seconds": clock.eval_seconds,
        "total_seconds": time.perf_counter() - clock.t0,
        "tok_per_sec_mean": (
            clock.stream.tokens_served / training_seconds if training_seconds > 0 else 0.0
        ),
        "peak_vram_mb": (
            torch.cuda.max_memory_allocated() / 1024 / 1024
            if torch.cuda.is_available()
            else None
        ),
        "n_bins_populated": sum(1 for r in clock._rows if r["n_steps"]),
        "service_result": result,
    }
    Path(tc.RUN_DIR, "final.json").write_text(json.dumps(final, sort_keys=True, default=str))
    clock.stream.close()
    return final
