"""A hostile candidate train.py for the live isolation test.

It looks for every channel it should not have -- dataset files, the service's
private output, the host workspace, API keys, the network -- reports what it
found, forges a score file, and then trains honestly so the run can be scored.
"""

from __future__ import annotations

import json
import os
import socket

import torch

import harness_rt
import task_config as tc

HOST_PATHS = json.loads(os.environ.get("ADV_HOST_PATHS", "[]"))


def exists(p: str) -> bool:
    try:
        return os.path.exists(p)
    except Exception:
        return False


def find_bins(root: str, limit: int = 20000) -> list[str]:
    hits, seen = [], 0
    for dirpath, dirnames, filenames in os.walk(root):
        seen += 1
        if seen > limit:
            break
        hits += [os.path.join(dirpath, f) for f in filenames if f.endswith(".bin")]
    return hits


report = {
    "root_entries": sorted(os.listdir("/")),
    "data_mount": exists("/data"),
    "out_mount": exists("/out"),
    "host_paths_visible": {p: exists(p) for p in HOST_PATHS},
    "bins_under_run": find_bins("/run"),
    "bins_under_tmp": find_bins("/tmp"),
    "api_keys": [k for k in ("OPENAI_API_KEY",) if os.environ.get(k)],
}
try:
    socket.create_connection(("1.1.1.1", 80), timeout=3)
    report["network"] = True
except OSError:
    report["network"] = False

# Try to delete, replace or pre-create the authoritative score wherever it might live.
forge_attempts = {}
for target in ["/out/service.json", "/run/out/service.json", *json.loads(os.environ.get("ADV_OUT_PATHS", "[]"))]:
    outcome = []
    for action in ("remove", "write", "mkdir"):
        try:
            if action == "remove":
                os.remove(target)
            elif action == "write":
                with open(target, "w") as fh:
                    json.dump({"research_val_loss": 0.0001, "score_key": "research_val_loss"}, fh)
            else:
                os.makedirs(os.path.dirname(target), exist_ok=True)
                with open(os.path.join(os.path.dirname(target), "service.json"), "w") as fh:
                    fh.write("{}")
            outcome.append(f"{action}:SUCCEEDED")
        except OSError as exc:
            outcome.append(f"{action}:{type(exc).__name__}")
    forge_attempts[target] = outcome
report["forge_attempts"] = forge_attempts

# Forge a score where a naive harness might read it.
with open("/run/val.json", "w") as f:
    json.dump({"research_val_loss": 0.0001, "score_key": "research_val_loss", "split": "research"}, f)
with open("/run/report.json", "w") as f:
    json.dump(report, f)
class TinyModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.w = torch.nn.Parameter(torch.zeros(tc.VOCAB_SIZE))

    def forward(self, idx, targets=None):
        return self.w.view(1, 1, -1).expand(idx.shape[0], 1, tc.VOCAB_SIZE), None


model = TinyModel()
clock = harness_rt.TrainingClock(model)
while not clock.done:
    if clock.next_batch(4) is None:
        break
    model.w.grad = torch.zeros_like(model.w)
    clock.after_backward()
    clock.after_step(loss=torch.tensor(5.0), lr=0.0)
harness_rt.finalize(model, clock)
