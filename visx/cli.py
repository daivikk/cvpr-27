"""visx search | replay | reproduce"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from visx.space import SPACES, SearchSpace


def main() -> None:
    p = argparse.ArgumentParser(prog="visx")
    sub = p.add_subparsers(dest="command", required=True)

    s = sub.add_parser("search", help="matched Text and Vision searches from one first experiment")
    s.add_argument("--space", required=True, help=f"{', '.join(SPACES)}, or your own in $VISX_DATA")
    s.add_argument("--model", required=True, help="e.g. gpt-5.6-sol, claude-opus-5, grok-4.6")
    s.add_argument("--replicate", type=int, default=0, help="fixes the menu order in ConvNeXt")
    s.add_argument("--presentation", nargs="+", choices=("text", "vision"), default=["text", "vision"])
    s.add_argument("--budget", nargs="+", choices=("shown", "hidden"), default=["shown"])
    s.add_argument("--steps", type=int, default=15)
    s.add_argument("--out", type=Path, default=Path("runs"))

    r = sub.add_parser("replay", help="ask again from one of the paper's frozen states")
    r.add_argument("--state", required=True, help="e.g. traffic_grok-4.6_r0_mid")
    r.add_argument("--presentation", nargs="+", choices=("text", "vision"), default=["text", "vision"])
    r.add_argument("--samples", type=int, default=4)
    r.add_argument("--model", help="default: the model that produced the state")
    r.add_argument("--out", type=Path, default=Path("runs"))

    sub.add_parser("reproduce", help="recompute the paper's main results from the released traces")
    args = p.parse_args()

    if args.command == "search":
        from visx.search import save, search

        records = search(SearchSpace(args.space), args.model, args.replicate, args.presentation, args.budget, args.steps)
        save(records, args.out)
        for rec in records:
            print(rec["presentation"], rec["budget"], rec["status"], [st["config_id"] for st in rec["steps"]])
    elif args.command == "replay":
        from visx.replay import load_state, replay

        state = load_state(args.state)
        space = SearchSpace(state["space"])
        records = [x for pres in args.presentation for x in replay(space, state, pres, args.samples, args.model)]
        args.out.mkdir(parents=True, exist_ok=True)
        (args.out / f"replay_{args.state}.json").write_text(json.dumps(records, indent=1) + "\n")
        for rec in records:
            print(rec["presentation"], rec["sample"], rec["status"], rec.get("config_id"))
    else:
        from visx.reproduce import main as reproduce

        reproduce()


if __name__ == "__main__":
    main()
