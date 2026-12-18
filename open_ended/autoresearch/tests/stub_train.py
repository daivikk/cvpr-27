"""Minimal scored program for tests. Writes official val_bpb, JSONL steps, and vanilla stdout."""
import json
import os

try:
    from prepare import record_train_step
except ImportError:
    def record_train_step(*_a, **_k):
        return None

rows = (
    (0, 0.0, 4.500000, 1.00, 10, 1000, 1, 30),
    (1, 50.0, 4.400000, 1.00, 10, 1000, 1, 15),
)
for step, pct, loss, lrm, dt, tok, epoch, remaining in rows:
    print(
        f"step {step:05d} ({pct:.1f}%) | loss: {loss:.6f} | lrm: {lrm:.2f} | "
        f"dt: {dt:.0f}ms | tok/sec: {tok:,} | mfu: 1.0% | epoch: {epoch} | remaining: {remaining:.0f}s"
    )
    record_train_step(step, pct, loss, lrm, dt, tok, epoch, remaining)
print("---")
print("training_seconds: 2.5")
print("total_seconds: 3.0")
print("peak_vram_mb: 1024.0")
print("total_tokens_M: 1.5")
print("num_steps: 2")
print("num_params_M: 50.3")
print("depth: 8")
path = os.environ.get("AUTORESEARCH_VAL_BPB_PATH")
if path:
    with open(path, "w", encoding="utf-8") as f:
        json.dump({"val_bpb": 1.234567, "peak_vram_mb": 1024.0}, f)
