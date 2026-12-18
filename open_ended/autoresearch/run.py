"""Run one matched pair, or one arm of it. Text and Vision share the pair's baseline run_000.

    python run.py --pair 17                      # both arms, in the pair's counterbalanced order
    python run.py --pair 17 --condition vision   # one arm
    python run.py --pair 17 --resume             # continue an interrupted pair
"""
from __future__ import annotations

import argparse
import json
import platform
import socket
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import yaml

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from harness import journal, runner, sandbox  # noqa: E402
from harness.agent import TOOLS, AmbiguousGenerationFailure, OpenAIClient, QuotaExhausted, run_loop  # noqa: E402
from harness.evidence import VISION_RENDERER_VERSION  # noqa: E402
from harness.runner import config_hash, git_sha, pair_condition_order, sha256_bytes, sha256_file  # noqa: E402


def load_cfg(experiments: int | None = None) -> dict:
    cfg = yaml.safe_load((HERE / "config.yaml").read_text())
    cfg["vision_renderer_version"] = VISION_RENDERER_VERSION
    if experiments is not None:
        cfg["experiments"] = int(experiments)
    if cfg.get("sandbox_backend", sandbox.BACKEND) != sandbox.BACKEND:
        raise SystemExit(f"sandbox_backend must be {sandbox.BACKEND!r}")
    sandbox.configure(cfg)
    sandbox.require_sandbox()
    return cfg


def gpu_info() -> dict:
    info = {"name": None, "driver": None, "cuda": None}
    try:
        import torch
        info["cuda"] = torch.version.cuda
        if torch.cuda.is_available():
            info["name"] = torch.cuda.get_device_name(0)
        row = subprocess.check_output(["nvidia-smi", "--query-gpu=name,driver_version", "--format=csv,noheader"],
                                      text=True).splitlines()[0]
        name, driver = (p.strip() for p in row.split(",")[:2])
        info["name"], info["driver"] = info["name"] or name, driver
    except Exception:
        pass
    return info


def write_manifest(traj: runner.Trajectory, cfg: dict) -> None:
    try:
        import openai
        import torch
        versions = {"openai": openai.__version__, "torch": torch.__version__}
    except Exception:
        versions = {}
    best, final = traj.root / "best_train.py", traj.root / "final_train.py"
    man = {
        "trajectory_id": traj.root.name,
        "pair_id": traj.pair_id,
        "condition": traj.condition,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "hostname": socket.gethostname(),
        "upstream_sha": runner.UPSTREAM_SHA,
        "harness_git_sha": git_sha(HERE),
        "model": cfg["model"],
        "api_base_url": getattr(traj, "api_base_url", None),
        "max_output_tokens": cfg.get("max_output_tokens"),
        "gpu": gpu_info(),
        "python": sys.version.split()[0],
        **versions,
        "sandbox_version": sandbox.sandbox_version(),
        "sandbox_image_sha256": sandbox.image_sha256(),
        "train_seconds": cfg["train_seconds"],
        "attempt_budget": cfg["experiments"],
        "research_seed": traj.seed,
        "heldout_seeds": cfg.get("heldout_seeds"),
        "config_hash": config_hash(cfg),
        "working_set_size": cfg.get("working_set_size"),
        "prompt_hash": sha256_file(HERE / "prompt.md"),
        "tool_schema_hash": sha256_bytes(json.dumps(TOOLS, sort_keys=True).encode()),
        "incumbent_run_id": traj.incumbent_run_id,
        "best_train_hash": sha256_file(best) if best.exists() else None,
        "final_train_hash": sha256_file(final) if final.exists() else None,
        "shared_baseline": traj.baseline_root.name,
        "evidence_schema_version": traj.evidence_schema_version,
        "vision_renderer_version": cfg.get("vision_renderer_version", VISION_RENDERER_VERSION),
        "upstream_patch_sha256": traj.upstream_patch_sha256,
        "patched_prepare_sha256": traj.patched_prepare_sha256,
        "truncated": traj.truncated,
        "platform": platform.platform(),
    }
    (traj.root / "manifest.json").write_text(json.dumps(man, indent=2) + "\n")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--pair", required=True, help="numeric pair id; the research seed is 42 + pair - 1")
    p.add_argument("--condition", choices=["text", "vision"], help="default: both, in counterbalanced order")
    p.add_argument("--experiments", type=int, help="attempt budget; default from config.yaml")
    p.add_argument("--no-agent", action="store_true", help="build the baseline and stop")
    p.add_argument("--resume", action="store_true", help="continue an interrupted arm from its checkpoint")
    p.add_argument("--wait-seconds", type=int, default=0, help="how long to wait for a still-running attempt")
    args = p.parse_args()
    pair_id = f"{int(args.pair):02d}"
    cfg = load_cfg(args.experiments)
    runs = HERE / "runs"
    runs.mkdir(exist_ok=True)
    for condition in [args.condition] if args.condition else pair_condition_order(pair_id):
        root = runs / f"{runner.pair_tag(pair_id)}_{condition}"
        resume_from = None
        if args.resume and root.is_dir():
            decision = journal.resolve_resume(root, runs, pair_id, wait_seconds=args.wait_seconds)
            print(f"[resume] {root.name}: {decision['action']}")
            if decision["action"] == "invalidate_pair":
                raise SystemExit(f"pair {pair_id} is void: {decision['run_id']} was interrupted. "
                                 f"Rerun it under a new pair id. Record: {decision['record']}")
            if decision["action"] == "wait":
                raise SystemExit(f"{decision['run_id']} is still running; resume again with a larger --wait-seconds")
            if decision["action"] == "no_checkpoint":
                raise SystemExit(f"{root.name} has no checkpoint")
            journal.verify_pin(root, config_hash({**cfg, "condition": condition}))
            resume_from = journal.load_checkpoint(root)
            traj = runner.resume_trajectory(cfg, pair_id, condition, runs, resume_from["state"])
        else:
            traj = runner.make_trajectory(cfg, pair_id, condition, runs)
            journal.write_pin(traj.root, cfg, config_hash({**cfg, "condition": condition}))
        prompt = runner.fill_prompt((HERE / "prompt.md").read_text(), cfg)
        if args.no_agent:
            runner.finish(traj)
        else:
            try:
                client = OpenAIClient(cfg)
                traj.api_base_url = client.base_url
                run_loop(traj, prompt, client, resume_from=resume_from)
            except AmbiguousGenerationFailure as exc:
                # The request may have failed after generation began, so the decision at this turn is
                # unknowable and cannot be redrawn. The arm stops and the matched pair is void.
                rec = journal.invalidate_pair(runs, pair_id, "ambiguous_generation_failure",
                                              {"arm": traj.root.name, "detail": str(exc)[:400]})
                traj.event("termination", stopping_reason="ambiguous_generation_failure")
                write_manifest(traj, cfg)
                raise SystemExit(f"pair {pair_id} is void (ambiguous API failure). Record: {rec}") from exc
            except QuotaExhausted as exc:
                traj.event("termination", stopping_reason="quota_exhausted")
                write_manifest(traj, cfg)
                raise SystemExit(f"{traj.root.name} stopped: API quota exhausted. Rerun with --resume.") from exc
        write_manifest(traj, cfg)
        print(traj.root)


if __name__ == "__main__":
    main()
