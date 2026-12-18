"""Recompute the paper's main results from the released traces and compare them with paper_values.json.

    python -m visx.reproduce
"""
from __future__ import annotations

import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np

from visx import oracle
from visx.metrics import a_post, best_so_far, clustered, delta_div, delta_div_p, disagreement, paired, self_disagreement
from visx.rationale import features
from visx.space import SPACES, SearchSpace, traces

MODELS = ("gpt-5.6-sol", "claude-opus-5", "grok-4.6")
DOMAIN = {"convnext": "image classification", "drone": "reinforcement learning", "freeway": "reinforcement learning",
          "tower": "reinforcement learning", "pedestrian": "forecasting", "electricity": "forecasting", "traffic": "forecasting"}
FAILURES = ("INCUMBENT_MISID", "COMPARISON_MISREAD", "HISTORY_MISSTATED", "ACTION_RATIONALE_MISMATCH",
            "CONFOUNDED_ATTRIBUTION", "UNSUPPORTED_GENERALIZATION", "DUPLICATE_PROPOSAL")
CITED = ("EXP_INDEX_REF", "CURVE_SHAPE", "EXACT_NUM", "ONE_FACTOR")  # the four features of Figure 3b
MONTE_CARLO = ("ci_lo", "ci_hi", "_p")  # bootstrap and permutation values agree up to resampling noise


def searches() -> dict:
    out, ranks = {}, {s: oracle.load(s) for s in SPACES}
    runs = traces("searches")
    for r in runs:
        n = len(ranks[r["space"]])
        rk = [ranks[r["space"]][s["config_id"]]["rank"] for s in r["steps"]]
        r["a_post"] = a_post(rk, n)
        r["top5"] = min(rk) <= math.ceil(0.05 * n)
        r["best_pct"] = max(s["percentile"] for s in r["steps"])
        r["best_after_start"] = min(r["steps"][1:], key=lambda s: ranks[r["space"]][s["config_id"]]["rank"])["config_id"]
        r["pct_curve"] = best_so_far([s["percentile"] for s in r["steps"]], max)
    by = defaultdict(list)
    for r in runs:
        by[r["model"], r["space"], r["presentation"]].append(r)

    for m in MODELS:
        for s in SPACES:
            better = max if SearchSpace(s).maximize else min
            for p in ("text", "vision"):
                out[f"table2.{m}.{s}.{p}"] = np.mean([better(x["objective"] for x in r["steps"]) for r in by[m, s, p]])
            pairs = _pairs(runs, m, s)
            t = np.mean([r["a_post"] for r in by[m, s, "text"]])
            v = np.mean([r["a_post"] for r in by[m, s, "vision"]])
            ci = clustered({k: [vv["a_post"] - tt["a_post"] for tt, vv in p] for k, p in pairs.items()})
            out.update({f"table4.{m}.{s}.text": t, f"table4.{m}.{s}.vision": v, f"table4.{m}.{s}.delta": v - t,
                        f"table4.{m}.{s}.ci_lo": ci["ci"][0], f"table4.{m}.{s}.ci_hi": ci["ci"][1]})
        for col, f in (("a_post", lambda r: r["a_post"]), ("top5", lambda r: 100 * r["top5"]), ("best_pct", lambda r: r["best_pct"])):
            t, v = (np.mean([f(r) for r in runs if r["model"] == m and r["presentation"] == p]) for p in ("text", "vision"))
            out.update({f"table3.{m}.text.{col}": t, f"table3.{m}.vision.{col}": v, f"table3.{m}.delta.{col}": v - t})

    shown = [p for m in MODELS for s in SPACES for k, ps in _pairs(runs, m, s).items() for p in ps
             if p[0]["budget"] == "shown"]
    out["search.same_best"] = 100 * np.mean([t["best_after_start"] == v["best_after_start"] for t, v in shown])
    out["search.both_top5"] = 100 * np.mean([t["top5"] and v["top5"] for t, v in shown])
    gap = np.mean([np.abs(np.array(t["pct_curve"]) - np.array(v["pct_curve"])) for t, v in shown], axis=0)
    out["figure4.gap_step2"], out["figure4.gap_step15"] = gap[2], gap[15]
    return out


def _pairs(runs, model, space) -> dict[int, list[tuple[dict, dict]]]:
    """Text and Vision runs from the same starting state: replicate -> [(text, vision) per budget]."""
    cell = defaultdict(dict)
    for r in runs:
        if r["model"] == model and r["space"] == space:
            cell[r["replicate"], r["budget"]][r["presentation"]] = r
    out = defaultdict(list)
    for (rep, _), arms in sorted(cell.items()):
        out[rep].append((arms["text"], arms["vision"]))
    return out


def replay() -> dict:
    answers, pct, block = defaultdict(lambda: {"text": [], "vision": []}), defaultdict(dict), {}
    for r in sorted(traces("replay_responses"), key=lambda r: r["sample"]):
        sid = r["state_id"]
        answers[sid][r["presentation"]].append(r["config_id"] if r["status"] == "valid" else None)
        if r["status"] == "valid":
            pct[sid].setdefault(r["presentation"], []).append(r["percentile"])
        block[sid] = sid.rsplit("_", 1)[0]
    states = [(a["text"], a["vision"]) for a in answers.values()]
    quality = {}
    for sid, p in pct.items():
        if "text" in p and "vision" in p:
            quality.setdefault(block[sid], []).append((np.mean(p["text"]), np.mean(p["vision"])))
    q = clustered({b: [v - t for t, v in xs] for b, xs in quality.items()})
    return {"replay.disagree_text_vision": 100 * np.mean([disagreement(t, v) for t, v in states]),
            "replay.disagree_same": 100 * np.mean([(self_disagreement(t) + self_disagreement(v)) / 2 for t, v in states]),
            "replay.delta_div": np.mean([delta_div(t, v) for t, v in states]),
            "replay.delta_div_p": delta_div_p(states),
            "replay.pct_text": np.mean([t for xs in quality.values() for t, _ in xs]),
            "replay.pct_vision": np.mean([v for xs in quality.values() for _, v in xs]),
            "replay.pct_p": q["p"]}


def rationales() -> dict:
    by = defaultdict(list)
    for r in traces("replay_responses"):
        if r["status"] == "valid":
            by[r["presentation"], r["state_id"]].append(features(r["rationale"]))
    return {f"figure3b.{f}.{p}": 100 * np.mean([np.mean([x[f] for x in xs]) for (q, _), xs in by.items() if q == p])
            for f in CITED for p in ("text", "vision")}


def failures() -> dict:
    counts, totals = defaultdict(int), defaultdict(int)
    for r in traces("searches"):
        for s in r["steps"]:
            if not s["assessable"]:
                continue
            key = DOMAIN[r["space"]], r["presentation"]
            totals[key] += 1
            votes = defaultdict(int)
            for a in s["failures"]:
                for c in a["categories"]:
                    votes[c] += 1
            for c, n in votes.items():
                counts[key + (c,)] += n >= 2
    return {f"figure6.{d}.{c}.{p}": 100 * counts[d, p, c] / n for (d, p), n in totals.items() for c in FAILURES}


def open_ended() -> dict:
    out = {}
    pairs = traces("open_ended_pairs")
    for env in ("nanogpt", "autoresearch"):
        rows = [r for r in pairs if r["env"] == env]
        t, v = np.array([r["text_heldout"] for r in rows]), np.array([r["vision_heldout"] for r in rows])
        out[f"open_ended.{env}.text"], out[f"open_ended.{env}.vision"] = t.mean(), v.mean()
        out[f"open_ended.{env}.pairs_text_ahead"] = int((t < v).sum())  # lower loss / BPB is better
    d = paired([r["vision_heldout"] - r["text_heldout"] for r in pairs if r["env"] == "nanogpt"])
    out.update({"open_ended.nanogpt.delta": d["mean"], "open_ended.nanogpt.delta_ci_lo": d["ci"][0],
                "open_ended.nanogpt.delta_ci_hi": d["ci"][1], "open_ended.nanogpt.delta_p": d["p"]})
    ar = [r for r in pairs if r["env"] == "autoresearch"]
    out["open_ended.autoresearch.search_auc_text"] = np.mean([r["text_search_auc"] for r in ar])
    out["open_ended.autoresearch.search_auc_vision"] = np.mean([r["vision_search_auc"] for r in ar])
    states = [(s["text"], s["vision"]) for s in traces("open_ended_replay")]
    ci = clustered({i: [delta_div(t, v)] for i, (t, v) in enumerate(states)})
    out.update({"open_ended.nanogpt.delta_div": ci["mean"], "open_ended.nanogpt.delta_div_ci_lo": ci["ci"][0],
                "open_ended.nanogpt.delta_div_ci_hi": ci["ci"][1], "open_ended.nanogpt.delta_div_p": delta_div_p(states)})
    return out


def compare(got: dict, want: dict) -> int:
    bad = 0
    for key, printed in want.items():
        if key not in got:
            print(f"MISSING  {key}")
            bad += 1
            continue
        decimals = len(printed.split(".")[1]) if "." in printed else 0
        value, target = float(got[key]), float(printed)
        tol = 0.015 if key.endswith(MONTE_CARLO) else 0.5 * 10 ** -decimals + 1e-9
        ok = abs(value - target) <= tol
        bad += not ok
        print(f"{'ok' if ok else 'DIFFERS':8s} {key:55s} paper {printed:>8s}   released data {value:.{decimals}f}")
    return bad


def main() -> None:
    got = {**searches(), **replay(), **rationales(), **failures(), **open_ended()}
    want = json.loads((Path(__file__).parent / "paper_values.json").read_text())
    bad = compare(got, want)
    print(f"\n{len(want) - bad} of {len(want)} paper values reproduced")
    raise SystemExit(1 if bad else 0)


if __name__ == "__main__":
    main()
