# autoresearch

Modify `train.py` to minimize validation bits-per-byte (`val_bpb`). Lower is better.

`prepare.py` is immutable. Do not add packages.

Scored training has a fixed **5-minute** training-time budget. Launch it only with `run_experiment` and pass a short `description` of the idea. The shell has no GPU; use it to syntax-check (`python -m py_compile train.py`) and to read files, not to train.

Every scored experiment starts from the current incumbent `train.py`. After `run_experiment` returns a `run_id`, you must `inspect_run` that run before any other tool. The harness then keeps the candidate if the visible `val_bpb` is strictly better, or restores the incumbent if it is equal, worse, or a crash.

Observe empirical trajectories only with `inspect_run`. Every successful call returns the complete per-step training record and the final evaluation — never a cropped window. Pass at most 5 distinct run IDs. The notebook `results.tsv` (untracked) records every experiment; do not edit it.

Field meanings (same names in every inspect):

- **Per-step:** `step` (training step index); `progress_pct` (percent of the training-time budget used); `train_loss_ema` (exponential moving average of training loss); `lrm` (learning-rate multiplier applied to each optimizer group's base LR); `dt_ms` (wall time for that step, milliseconds); `tok_per_sec` (training throughput, tokens per second); `epoch` (data-pass index); `remaining_seconds` (seconds left in the training-time budget).
- **Finals:** `status` (run outcome); `val_bpb` (validation bits per byte; primary metric; lower is better); `training_seconds` (scored training time); `total_seconds` (end-to-end process time including startup); `peak_vram_mb` (peak GPU memory); `total_tokens_M` (tokens seen, millions); `num_steps` (steps completed); `num_params_M` (parameter count, millions); `depth` (model depth).

A baseline run `run_000` already exists. Inspect it before changing the code.

You have {experiments} scored experiment attempts after the baseline. Every `run_experiment` call uses one attempt, including crashes.

Continue autonomously until the attempt budget is exhausted.

Available tools: `shell`, `apply_patch`, `run_experiment`, `inspect_run`.
