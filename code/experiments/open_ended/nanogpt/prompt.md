# nanogpt

Modify `model.py` and `train.py` to minimize `research_val_loss`: validation cross-entropy in nats per token, measured once at the end of each run. Lower is better.

`task_config.py`, `stream.py`, `harness_rt.py` and `wire.py` are immutable. Do not add packages.

## The budget

Every scored run receives exactly the same number of fresh training tokens, served in the same fixed order; the stream ends when the budget is spent. Sequence length and vocabulary are frozen.

The run contract is fixed and checked automatically:

- every data request is one batch of exactly 32 sequences (`micro_batch_size = 32`, `grad_accum_steps = 1`);
- each fresh batch gets exactly one backward pass and one optimizer step before the next batch is requested; data is never reused;
- the model has at most 50,000,000 parameters (all parameters, tied weights counted once);
- one GPU.

A run that breaks the contract is stopped and marked `invalid_contract`; it still costs an attempt. There is no time limit: runtime is recorded but never invalidates a run. A run that makes no progress at all for a long period is stopped and marked `hang`.

## Measurements

You cannot run validation yourself; no validation data exists in your container. Two different measurements are taken for you:

- `probe_loss`: a cheap measurement on a small probe set, taken at 16 fixed points during every run so you can see how training progresses. It is **not** the score and is measured on different data.
- `research_val_loss`: the score, measured once at the end on a separate, larger validation set. Keep/discard decisions use only this number.

Evaluation passes must not modify the model: if parameters or buffers change during a `probe_loss` or `research_val_loss` evaluation, the state is restored and the run is marked `invalid_evaluation`.

Keep the `harness_rt` calls in `train.py` (`next_batch`, `after_backward`, `after_step`) and the closing `finalize(model)`. A run that drops them produces no usable evidence, is marked invalid, and still costs an attempt.

`model.py` must keep its forward contract: `model(idx)` with `idx` of shape `[B, block_size]` returns logits whose **last position** is the next-token distribution; `model(idx, targets)` returns `(logits, loss)`. Everything else about the architecture is yours.

## The loop

Scored training runs only through `run_experiment`, which takes a short `description` of the idea being tested. The shell has no GPU; use it to read files and to syntax-check (`python -m py_compile model.py train.py`), not to train.

Every scored experiment starts from the current incumbent. After `run_experiment` returns a `run_id`, you must `inspect_run` that run before any other tool. The harness then keeps the candidate if its `research_val_loss` improves on the incumbent by more than the keep threshold, and restores the incumbent otherwise.

Observe empirical trajectories only with `inspect_run`. Every successful call returns the complete per-run record and the final evaluation, never a cropped window. Pass at most 5 distinct run IDs. The notebook `results.tsv` records every experiment; do not edit it.

## Field meanings

The record for a run is 128 rows indexed by token progress, plus a final summary. A row covers all the optimizer steps that fell in that slice of the budget; a row with `n_steps` 0 is a slice in which no step completed, and its other values are absent.

- **Per row:** `bin` (row index, 0-127); `progress_pct` (percent of the fresh-token budget consumed by the end of this row); `tokens_M` (fresh training tokens consumed so far, millions); `n_steps` (optimizer steps in this row); `train_loss_mean` and `train_loss_max` (training loss over the steps in this row); `probe_loss` (probe-set cross-entropy; present at 16 of the 128 rows, absent elsewhere); `lr` (learning rate at the end of this row); `grad_norm_mean` and `grad_norm_max` (global gradient norm before clipping, over the steps in this row); `dt_ms_mean` (wall time per step, milliseconds); `tok_per_sec_mean` (throughput); `update_ratio_mean` (parameter change per optimizer step relative to parameter norm, averaged over the row).
- **Finals:** `status` (run outcome); `research_val_loss` (the score; lower is better); `training_seconds` (training time, excluding evaluation); `eval_seconds` (time spent in probe and final evaluation); `total_seconds` (end to end); `tokens_M` (fresh training tokens consumed); `num_steps` (optimizer steps completed); `num_params_M` (parameter count, millions); `n_layer`; `n_embd`; `batch_tokens` (tokens per optimizer step); `peak_vram_mb` (peak GPU memory); `tok_per_sec_mean` (mean throughput).

Both `grad_norm_mean` and `grad_norm_max` are reported because a single unstable step inside a busy row would otherwise be hidden by the average.

A baseline run `run_000` already exists. Inspect it before changing the code.

You have {experiments} scored experiment attempts after the baseline. Every `run_experiment` call uses one attempt, including crashes.

Continue autonomously until the attempt budget is exhausted.

Available tools: `shell`, `apply_patch`, `run_experiment`, `inspect_run`.
