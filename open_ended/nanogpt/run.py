"""Run one matched pair, or one arm of it. Text and Vision share the pair's baseline run.

    python run.py --pair 4                      # both arms, in the pair's order
    python run.py --pair 4 --condition vision   # one arm
    python run.py --pair 4 --resume             # continue from the last checkpoint
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import socket
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import yaml

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from harness import runner, sandbox  # noqa: E402
from harness.agent import TOOLS, OpenAIClient, resume_trajectory, run_loop  # noqa: E402
from harness.evidence import EVIDENCE_SCHEMA_VERSION, VISION_RENDERER_VERSION  # noqa: E402
from harness.runner import config_hash, pair_condition_order, sha256_bytes, sha256_file  # noqa: E402


def load_cfg(experiments: int | None = None) -> dict:
    cfg = yaml.safe_load((HERE / "config.yaml").read_text())
    cfg["data_dir"] = cfg.get("data_dir") or os.environ.get("NANOGPT_DATA_DIR")
    if not cfg["data_dir"]:
        raise SystemExit("set data_dir in config.yaml or NANOGPT_DATA_DIR")
    if experiments is not None:
        cfg["experiments"] = int(experiments)
    cfg["evidence_schema_version"] = EVIDENCE_SCHEMA_VERSION
    cfg["vision_renderer_version"] = VISION_RENDERER_VERSION
    if cfg.get("sandbox_backend", sandbox.BACKEND) != sandbox.BACKEND:
        raise SystemExit(f"sandbox_backend must be {sandbox.BACKEND!r}")
    sandbox.configure(cfg)
    sandbox.require_sandbox()
    return cfg


def check_contract(cfg: dict) -> None:
    """Refuse to run unless the run contract is fully on and the dataset matches the frozen split."""
    missing = [k for k in ("keep_epsilon", "split_salt", "seqs_per_request", "max_params", "max_gpus")
               if cfg.get(k) in (None, "", 0)] + ([] if cfg.get("one_pass") else ["one_pass"])
    if missing:
        raise SystemExit(f"run refused: {missing} unset")
    if int(cfg.get("seq_multiple", 256)) % int(cfg["seqs_per_request"]):
        raise SystemExit("run refused: seq_multiple must be a whole number of seqs_per_request batches")
    try:
        runner.check_dataset_frozen(cfg)
    except runner.DatasetNotFrozen as e:
        raise SystemExit(f"run refused: the dataset does not match the frozen split: {e}")


def write_manifest(traj: runner.Trajectory, cfg: dict) -> None:
    try:
        import openai
        import torch
        versions = {"openai": openai.__version__, "torch": torch.__version__,
                    "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None}
    except Exception:
        versions = {}

    def src_hash(d: Path):
        return runner.tree_hash([d / n for n in runner.EDITABLE], d) if (d / "train.py").exists() else None

    man = {
        "trajectory_id": traj.root.name,
        "pair_id": traj.pair_id,
        "condition": traj.condition,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "hostname": socket.gethostname(),
        "launch_provenance": traj.launch_provenance,
        "resume_provenance": list(traj.resume_provenance or []),
        "model": cfg["model"],
        "served_models": list(traj.served_models),
        "served_routes": list(traj.served_routes),
        "max_output_tokens": cfg.get("max_output_tokens"),
        "python": sys.version.split()[0],
        **versions,
        "sandbox_version": sandbox.sandbox_version(),
        "sandbox_image_sha256": sandbox.image_sha256(),
        "token_budget": cfg["token_budget"],
        "fresh_tokens_per_run": runner.served_token_budget(cfg),
        "evaluator_sizes": {k: cfg.get(k) for k in ("n_probe", "n_probe_points", "n_research", "n_heldout")},
        "run_contract": {k: cfg.get(k) for k in ("seqs_per_request", "max_params", "max_gpus", "one_pass")},
        "no_progress_timeout_seconds": cfg.get("no_progress_timeout_seconds"),
        "stopping_reason": traj.stopping_reason,
        "attempt_budget": cfg["experiments"],
        "keep_epsilon": cfg.get("keep_epsilon"),
        "research_seed": traj.seed,
        "heldout_seeds": cfg.get("heldout_seeds"),
        "config_hash": config_hash(cfg),
        "task_source_hash": traj.task_source_hash,
        "dataset_hash": traj.dataset_hash,
        "working_set_size": cfg.get("working_set_size"),
        "prompt_hash": sha256_file(HERE / "prompt.md"),
        "tool_schema_hash": sha256_bytes(json.dumps(TOOLS, sort_keys=True).encode()),
        "incumbent_run_id": traj.incumbent_run_id,
        "attempts": traj.attempts,
        "api_input_tokens": traj.input_tokens_total,
        "api_output_tokens": traj.output_tokens_total,
        "best_sources_hash": src_hash(traj.root / "best"),
        "final_sources_hash": src_hash(traj.root / "final"),
        "shared_baseline": traj.baseline_root.name,
        "evidence_schema_version": traj.evidence_schema_version,
        "vision_renderer_version": VISION_RENDERER_VERSION,
        "truncated": traj.truncated,
        "platform": platform.platform(),
    }
    (traj.root / "manifest.json").write_text(json.dumps(man, indent=2) + "\n")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--pair", required=True, help="numeric pair id; the research seed is 42 + pair - 1")
    p.add_argument("--condition", choices=["text", "vision"], help="default: both, in the pair's order")
    p.add_argument("--experiments", type=int, help="attempt budget; default from config.yaml")
    p.add_argument("--model", help="agent model; default from config.yaml")
    p.add_argument("--resume", action="store_true", help="continue existing arms from their checkpoints")
    p.add_argument("--baseline-only", action="store_true", help="train the shared baseline and stop")
    p.add_argument("--scripted-agent", type=Path, help="replay tool calls from a JSON file instead of the API")
    p.add_argument("--token-cap", type=int, help="stop an arm after this many API input tokens")
    args = p.parse_args()
    launch = runner.source_provenance(HERE)  # taken before anything runs; manifests never re-query git

    pair_id = f"{int(args.pair):02d}"
    cfg = load_cfg(args.experiments)
    if args.model:
        cfg["model"] = args.model
    if args.token_cap:
        cfg["api_input_token_cap"] = args.token_cap
    check_contract(cfg)
    runs = HERE / "runs"
    runs.mkdir(exist_ok=True)
    if args.baseline_only:
        print(runner.ensure_baseline(cfg, pair_id, runs))
        return

    sandbox.selftest()
    if not args.scripted_agent:
        OpenAIClient(cfg).preflight()
    prompt = runner.fill_prompt((HERE / "prompt.md").read_text(), cfg)
    for condition in [args.condition] if args.condition else pair_condition_order(pair_id, cfg):
        root = runner.trajectory_root(runs, pair_id, condition)
        if args.scripted_agent:
            from harness.scripted import ScriptedClient
            client = ScriptedClient.from_file(args.scripted_agent)
        else:
            client = OpenAIClient(cfg)
        if args.resume and (root / "manifest.json").exists():
            print(f"{root} already finished")
            continue
        if args.resume and root.exists() and not (root / "private" / "checkpoint.json").exists():
            # Interrupted before the model ever answered: nothing to keep but the directory.
            root.rename(root.with_name(f"{root.name}.abandoned-{int(time.time())}"))
        if args.resume and (root / "private" / "checkpoint.json").exists():
            traj, state = resume_trajectory(cfg, pair_id, condition, runs)
            traj.resume_provenance = list(traj.resume_provenance or []) + [launch]
            if args.scripted_agent:
                client.skip_to(state["turn"] + 1)
            run_loop(traj, None, client, resume_state=state)
        else:
            traj = runner.make_trajectory(cfg, pair_id, condition, runs)
            traj.launch_provenance = launch
            run_loop(traj, prompt, client)
        write_manifest(traj, cfg)
        print(traj.root)


if __name__ == "__main__":
    main()
