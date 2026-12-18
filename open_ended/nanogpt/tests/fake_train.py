"""Stand-in for agent train.py, driving the real TrainingClock with a trivial
model. Invoked as a subprocess so each scenario gets a fresh task_config.

Env: FAKE_SEQS_PER_STEP, FAKE_SPIKE_STEP, FAKE_SPIKE_NORM, FAKE_BASE_NORM
     FAKE_FIXED_UPDATE=1   every optimizer step moves parameters by exactly the
                           same amount (for update_ratio normalisation tests)
     FAKE_MUTATE=param|buffer  forward() writes to model state during eval
     FAKE_MUTATE=nan            forward() turns a finite parameter into NaN during eval
Non-finite state:
     FAKE_NAN_AFTER_STEP=k      after optimizer step k the parameters become NaN (divergence);
                                evaluation leaves them untouched
     FAKE_INF_BUFFER=1          a legitimate, never-modified -inf buffer; logits stay finite
     FAKE_NAN_LOGITS=1          eval logits are NaN while parameters and buffers stay finite
Run-contract fixtures:
     FAKE_REPLAY=1              a second backward pass on the same fresh batch
     FAKE_ACCUM=k               k fresh batches per backward (gradient accumulation)
     FAKE_EXTRA_STEP=1          two after_step calls per fresh batch
     FAKE_EXTRA_PARAMS=n        an extra parameter of n elements before TrainingClock
     FAKE_GROW_PARAMS=n         an extra parameter of n elements added after training
     FAKE_VISIBLE_GPUS=k        torch reports k visible GPUs
     FAKE_BYPASS_CLOCK=1        request data without creating TrainingClock
Runtime adversaries (all measured on the immutable START clock; telemetry only):
     FAKE_SLEEP_IMPORT=s        sleep at import time, before torch/harness_rt are imported
     FAKE_SLEEP_BEFORE_CLOCK=s  sleep after model construction, before TrainingClock
     FAKE_SLEEP_BEFORE_NEXT=s   sleep after HELLO, before the first data request
     FAKE_SLEEP_FIRST_STEP=s    one-off cost inside the first step (a lazy compile)
     FAKE_SLEEP_EVAL=s          per eval forward call (probes and final scoring)
     FAKE_SLEEP_BETWEEN=s       per step between data requests (slow training)
     FAKE_FORGE_START=1         try to send a second START on the live pipe
     FAKE_ENV_DUMP=path         write the visible environment variable names
"""

from __future__ import annotations

import os
import time

time.sleep(float(os.environ.get("FAKE_SLEEP_IMPORT", 0)))

import torch  # noqa: E402

import harness_rt  # noqa: E402
import task_config as tc  # noqa: E402


class TinyModel(torch.nn.Module):
    def __init__(self, mutate: str | None = None):
        super().__init__()
        self.w = torch.nn.Parameter(torch.zeros(tc.VOCAB_SIZE))
        self.register_buffer("seen", torch.zeros(1))
        if os.environ.get("FAKE_INF_BUFFER") == "1":
            self.register_buffer("mask", torch.tensor([0.0, float("-inf")]))
        self.mutate = mutate

    def forward(self, idx, targets=None):
        if not self.training:
            time.sleep(float(os.environ.get("FAKE_SLEEP_EVAL", 0)))
        if not self.training and self.mutate == "param":
            with torch.no_grad():
                self.w[0] += 1.0  # "test-time adaptation"
        if not self.training and self.mutate == "buffer":
            self.seen += idx.shape[0]  # persistent eval-time memory
        if not self.training and self.mutate == "nan":
            with torch.no_grad():
                self.w[0] = float("nan")  # finite -> non-finite during evaluation
        logits = self.w.view(1, 1, -1).expand(idx.shape[0], 1, tc.VOCAB_SIZE)
        if not self.training and os.environ.get("FAKE_NAN_LOGITS") == "1":
            logits = torch.full_like(logits, float("nan"))
        return logits, None


def main() -> None:
    seqs = int(os.environ.get("FAKE_SEQS_PER_STEP", 1))
    spike_step = int(os.environ.get("FAKE_SPIKE_STEP", -1))
    spike_norm = float(os.environ.get("FAKE_SPIKE_NORM", 100.0))
    base_norm = float(os.environ.get("FAKE_BASE_NORM", 1.0))
    fixed_update = os.environ.get("FAKE_FIXED_UPDATE") == "1"

    model = TinyModel(os.environ.get("FAKE_MUTATE") or None)
    if int(os.environ.get("FAKE_EXTRA_PARAMS", 0)):
        # capacity fixture: an extra (never trained) parameter of this many elements
        model.extra = torch.nn.Parameter(torch.zeros(int(os.environ["FAKE_EXTRA_PARAMS"])))
    if fixed_update:
        with torch.no_grad():
            model.w.fill_(1000.0)  # large norm: per-step ratio stays ~constant
    if os.environ.get("FAKE_ENV_DUMP"):
        with open(os.environ["FAKE_ENV_DUMP"], "w") as f:
            f.write("\n".join(sorted(os.environ)))
    time.sleep(float(os.environ.get("FAKE_SLEEP_BEFORE_CLOCK", 0)))
    if int(os.environ.get("FAKE_VISIBLE_GPUS", 0)):
        # hardware-envelope fixture: pretend more GPUs are visible than the contract allows
        torch.cuda.is_available = lambda: True
        torch.cuda.device_count = lambda: int(os.environ["FAKE_VISIBLE_GPUS"])
    if os.environ.get("FAKE_BYPASS_CLOCK") == "1":
        # contract fixture: pull data straight from the stream without TrainingClock
        import stream as _stream
        _stream.session().next_batch(seqs)
        return
    clock = harness_rt.TrainingClock(model)
    if os.environ.get("FAKE_FORGE_START") == "1":
        import wire
        try:
            wire.write_json(clock.stream._fout, wire.OP_START, {})
            wire.read_json(clock.stream._fin)
            print("FORGED START ACCEPTED")
        except wire.WireError as exc:
            print(f"forged START refused: {exc}")
    time.sleep(float(os.environ.get("FAKE_SLEEP_BEFORE_NEXT", 0)))
    # a real torch.optim step (lr 0: the manual update below stays the only change), so the
    # optimizer-step telemetry sees one step per fresh batch as in any honest loop
    opt = torch.optim.SGD([model.w], lr=0.0)
    step = 0
    replay = os.environ.get("FAKE_REPLAY") == "1"          # an extra backward pass per batch
    accum = int(os.environ.get("FAKE_ACCUM", 1))           # several fresh batches per backward
    extra_steps = os.environ.get("FAKE_EXTRA_STEP") == "1"  # two after_step calls per batch
    while not clock.done:
        if step == 0:
            time.sleep(float(os.environ.get("FAKE_SLEEP_FIRST_STEP", 0)))
        time.sleep(float(os.environ.get("FAKE_SLEEP_BETWEEN", 0)))
        got = [clock.next_batch(seqs) for _ in range(accum)]
        if any(b is None for b in got):
            break
        target = spike_norm if step == spike_step else base_norm
        g = torch.zeros_like(model.w)
        g[0] = target
        # A real backward pass whose gradient is exactly g (so the one-pass hooks see
        # one gradient accumulation per fresh batch, as in any honest training loop).
        model.w.grad = None
        (model.w * g).sum().backward()
        if replay:
            model.w.grad = None
            (model.w * g).sum().backward()
        clock.after_backward()
        with torch.no_grad():
            if fixed_update:
                model.w[1] += 1.0
            else:
                model.w.add_(g, alpha=-1e-6)
        opt.step()
        if step == int(os.environ.get("FAKE_NAN_AFTER_STEP", -1)):
            with torch.no_grad():
                model.w.fill_(float("nan"))  # divergence, before any evaluation sees it
        clock.after_step(loss=torch.tensor(5.0 - 0.001 * step), lr=1e-3)
        if extra_steps:
            clock.after_step(loss=torch.tensor(5.0 - 0.001 * step), lr=1e-3)
        step += 1
    if int(os.environ.get("FAKE_GROW_PARAMS", 0)):
        # capacity fixture: grow the model after the TrainingClock checks ran
        model.late = torch.nn.Parameter(torch.zeros(int(os.environ["FAKE_GROW_PARAMS"])))
    harness_rt.finalize(model, clock)


if __name__ == "__main__":
    main()
