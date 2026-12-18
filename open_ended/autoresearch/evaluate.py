#!/usr/bin/env python3
"""Held-out evaluation of frozen train.py. Never shown to the research agent."""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import tempfile
from pathlib import Path

import yaml

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from harness import sandbox
from harness.runner import _execute_train, apply_upstream_patch, sha256_file


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--run", type=Path, help="Trajectory dir containing {artifact}_train.py")
    p.add_argument("--train", type=Path, help="Explicit train.py (skips --run lookup)")
    p.add_argument("--artifact", choices=["best", "final"], default="best")
    p.add_argument("--out-dir", type=Path, help="Output dir (default: <run>/heldout)")
    p.add_argument("--seeds", nargs="+", type=int, default=None,
                   help="default: heldout_seeds from config.yaml (the frozen sealed set)")
    args = p.parse_args()
    if args.train:
        train = args.train.resolve()
    elif args.run:
        train = args.run.resolve() / f"{args.artifact}_train.py"
    else:
        raise SystemExit("need --train or --run")
    if not train.is_file():
        raise SystemExit(f"missing {train}")
    if args.out_dir:
        out_dir = args.out_dir.resolve()
    elif args.run:
        out_dir = args.run.resolve() / "heldout"
    else:
        raise SystemExit("need --out-dir when using --train")
    cfg = yaml.safe_load((HERE / "config.yaml").read_text())
    sandbox.configure(cfg)
    seeds = args.seeds or [int(x) for x in cfg["heldout_seeds"]]
    research = {int(cfg["base_research_seed"]) + i for i in range(1000)}
    if research & set(seeds):
        raise SystemExit(f"held-out seeds overlap the research seed range: {sorted(research & set(seeds))}")
    patched = Path(tempfile.mkdtemp(prefix="ar-eval-"))
    apply_upstream_patch(patched)
    code_hash = sha256_file(train)
    # The selected program must be exactly what the trajectory recorded. Without this the held-out
    # block could silently score an edited or wrong artifact.
    if args.run:
        man_p = args.run.resolve() / "manifest.json"
        if not man_p.is_file():
            raise SystemExit(f"refusing to evaluate: no manifest at {man_p}")
        man = json.loads(man_p.read_text())
        key = f"{args.artifact}_train_hash"
        recorded = man.get(key)
        if recorded is None:
            raise SystemExit(f"refusing to evaluate: manifest has no {key!r}")
        if recorded != code_hash:
            raise SystemExit(
                f"refusing to evaluate: {train.name} hash {code_hash} != manifest {key} {recorded}")
        print(f"[heldout] {args.run.name} {args.artifact}_train.py verified against manifest: {code_hash[:16]}...")
    results = []
    out_dir.mkdir(parents=True, exist_ok=True)
    for seed in seeds:
        rec, status = _execute_train(
            cfg, train, patched / "prepare.py",
            run_id=f"seed_{seed}", seed=seed,
            stdout_path=out_dir / f"seed_{seed}.log",
            eval_path=out_dir / f"seed_{seed}.val.json",
        )
        results.append({
            "seed": seed,
            "status": status,
            "val_bpb": rec.val_bpb_private,
            "training_seconds": rec.final.training_seconds,
            "code_hash": code_hash,
        })
    shutil.rmtree(patched, ignore_errors=True)
    dest = out_dir / ("results.json" if args.train or args.out_dir else f"{args.artifact}.json")
    payload = {"sources": str(train), "sources_hash": code_hash, "seeds": seeds,
               "run": str(args.run) if args.run else None, "artifact": args.artifact,
               "train_seconds": cfg["train_seconds"], "model_free": True, "results": results}
    dest.write_text(json.dumps(payload, indent=2) + "\n")
    print(dest)


if __name__ == "__main__":
    main()
