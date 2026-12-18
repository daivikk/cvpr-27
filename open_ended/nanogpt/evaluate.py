"""Held-out evaluation, never shown to the agent: retrain a selected program from scratch on each
held-out seed and score it on val_heldout. This is the only entry point that reads val_heldout; it
requires --unseal-heldout and logs every access.

    python evaluate.py --run runs/pair04_text --artifact best --unseal-heldout
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from harness import runner, sandbox  # noqa: E402
from run import check_contract, load_cfg  # noqa: E402


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--run", type=Path, help="trajectory dir containing best/ and final/")
    p.add_argument("--artifact", choices=["best", "final"], default="best")
    p.add_argument("--sources", type=Path, help="explicit dir with train.py + model.py")
    p.add_argument("--out-dir", type=Path)
    p.add_argument("--seeds", nargs="+", type=int, default=None,
                   help="default: heldout_seeds from config.yaml")
    p.add_argument("--unseal-heldout", action="store_true",
                   help="required: this scores the sealed held-out shard and is logged")
    args = p.parse_args()
    if not args.unseal_heldout:
        raise SystemExit("val_heldout is sealed; pass --unseal-heldout for the final selected-program evaluation")

    cfg = load_cfg()
    check_contract(cfg)
    seeds = args.seeds or [int(s) for s in cfg["heldout_seeds"]]
    research = {int(cfg["base_research_seed"]) + i for i in range(1000)}
    if research & set(seeds):
        raise SystemExit(f"held-out seeds overlap the research seed range: {sorted(research & set(seeds))}")

    if args.sources:
        src = args.sources.resolve()
        out_dir = (args.out_dir or src / "heldout").resolve()
        name = "results"
    elif args.run:
        src = (args.run / args.artifact).resolve()
        out_dir = (args.out_dir or args.run / "heldout").resolve()
        name = args.artifact
    else:
        raise SystemExit("need --run or --sources")
    for n in runner.EDITABLE:
        if not (src / n).is_file():
            raise SystemExit(f"missing {src / n}")

    if args.run:
        # A selected program reaches held-out data only after its one-pass audit passes.
        from audit import audit_trajectory_best
        verdict = audit_trajectory_best(args.run)
        if not verdict["pass"]:
            raise SystemExit(f"held-out evaluation refused: one-pass audit failed for {args.run}: {verdict['findings']}")

    code_hash = runner.tree_hash([src / n for n in runner.EDITABLE], src)
    out_dir.mkdir(parents=True, exist_ok=True)
    results = []
    for seed in seeds:
        res = runner.execute_run(
            cfg, src, f"{name}_seed_{seed}", seed, out_dir / "logs", out_dir / "telemetry",
            split="heldout", unseal_heldout=True,
        )
        svc = res.service or {}
        results.append({
            "seed": seed,
            "status": res.status,
            "heldout_val_loss": svc.get("heldout_val_loss"),
            "heldout_val_loss_se": svc.get("heldout_val_loss_se"),  # evaluator precision
            "training_seconds": svc.get("training_seconds"),
            "host": res.host.get("hostname"),
            "gpu_uuid": res.host.get("gpu_uuid"),
            "runtime_seconds": svc.get("runtime_seconds"),   # telemetry only
            "contract_violations": svc.get("contract_violations"),
            "one_pass": svc.get("one_pass"),
            "wall_seconds": res.wall_seconds,
            "sources_hash": code_hash,
            "eval_contexts_sha256": svc.get("eval_contexts_sha256"),
            # per-context CE, for paired Text-vs-Vision differences within a seed
            "per_context_file": str(out_dir / "telemetry" / f"{name}_seed_{seed}.per_context.npz"),
        })
        print(json.dumps(results[-1]), flush=True)
    dest = out_dir / f"{name}.json"
    dest.write_text(json.dumps({"sources": str(src), "sources_hash": code_hash, "split": "heldout",
                                "n_heldout": cfg["n_heldout"], "results": results}, indent=2) + "\n")
    print(dest)


if __name__ == "__main__":
    main()
