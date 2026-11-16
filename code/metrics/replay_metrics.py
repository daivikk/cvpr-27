"""Analysis of the model-matched HPO matched-state replay. Reads only the finished replay records.

Primary estimand (per frozen state s, exact canonical config id as the action identity):
    Delta_div(s) = d_B(s) - 0.5 * (d_WT(s) + d_WV(s))
d_B over all 4x4 Text/Vision pairs, d_WT / d_WV over the C(4,2) same-renderer pairs. Estimator
and one-sided within-state label-permutation test are the NanoGPT replay's (analyze.py, hash in
protocol.json); permutations are drawn uniformly over within-state Text/Vision splits. A
continuation with no valid action after the protocol's reject limit is coded NO_VALID_ACTION,
as NanoGPT codes NO_ACTION. CIs: cluster bootstrap over ORIGINAL pair blocks (3 states each).

Quality and rationale contrasts use the paper's own paired machinery (stats_core.boot: cluster
bootstrap B=2000 + sign-flip permutation p, clusters = model|pair_block).
"""
from __future__ import annotations

import collections
import csv
import itertools
import json
import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import spec as S  # noqa: E402

sys.path.insert(0, str(S.EVALS_REPO / "analysis_campaign" / "final"))
from stats_core import boot  # noqa: E402

NO_ACTION = "NO_VALID_ACTION"
LABEL = {"sol": "GPT-5.6 Sol", "opus": "Claude Opus 5", "grok": "Grok 4.6"}
FEAT_LABEL = {"EXACT_NUM": "exact number", "CURVE_SHAPE": "curve shape",
              "EXP_INDEX_REF": "experiment-index ref.", "ONE_FACTOR": "one-factor",
              "APPROX_NUM": "approx. number", "DELTA_PAIR": "paired delta",
              "VISUAL_MARKER": "visual marker", "MULTI_PANEL": "multi-panel",
              "EXPLOIT": "exploit", "EXPLORE": "explore"}


# --------------------------------------------------------------------------- estimator (NanoGPT)
def d_within(codes):
    pairs = list(itertools.combinations(range(len(codes)), 2))
    return float("nan") if not pairs else sum(codes[i] != codes[j] for i, j in pairs) / len(pairs)


def d_between(a, b):
    return float("nan") if not a or not b else sum(x != y for x in a for y in b) / (len(a) * len(b))


def delta_div(t, v):
    return d_between(t, v) - 0.5 * (d_within(t) + d_within(v))


# --------------------------------------------------------------------------- loading
def load_states(run: str = "full") -> list[dict]:
    man = {json.loads(l)["state_id"]: json.loads(l)
           for l in (S.ROOT / "state_manifest.jsonl").read_text().splitlines()}
    recs = [json.loads(p.read_text()) for p in sorted((S.ROOT / run / "calls").glob("*.json"))]
    by = collections.defaultdict(lambda: {"text": [], "vision": []})
    for r in recs:
        by[r["state_id"]][r["renderer"]].append(r)
    states = []
    for sid, m in man.items():
        arms = by.get(sid, {"text": [], "vision": []})
        st = {"state_id": sid, "model": m["model_key"], "world": m["search_space"],
              "stage": m["stage"], "source_arm": m["source_arm"],
              "block": f"{m['model_key']}|{m['original_pair_block_id']}", "recs": arms}
        for rend in S.RENDERERS:
            term = sorted([r for r in arms[rend] if r["status"] in ("valid", "invalid_action")],
                          key=lambda r: r["continuation_index"])
            st[rend] = [r["resolved_config_id"] if r["status"] == "valid" else NO_ACTION
                        for r in term]
            st[rend + "_valid"] = [r for r in term if r["status"] == "valid"]
        states.append(st)
    return states


# --------------------------------------------------------------------------- inference
def _split_table(t, v):
    """Delta_div for every within-state relabelling with the same renderer sizes."""
    pool, k = t + v, len(t)
    vals = []
    for idx in itertools.combinations(range(len(pool)), k):
        s = set(idx)
        vals.append(delta_div([pool[i] for i in idx],
                              [pool[i] for i in range(len(pool)) if i not in s]))
    return np.array(vals)


def div_test(states, n_perm=S.N_PERMUTATIONS, n_boot=S.N_BOOTSTRAP, seed=S.PERM_SEED):
    sts = [s for s in states if len(s["text"]) >= 2 and len(s["vision"]) >= 2]
    if not sts:
        return None
    obs_s = np.array([delta_div(s["text"], s["vision"]) for s in sts])
    dB = np.array([d_between(s["text"], s["vision"]) for s in sts])
    dWT = np.array([d_within(s["text"]) for s in sts])
    dWV = np.array([d_within(s["vision"]) for s in sts])
    obs = float(obs_s.mean())
    rng = np.random.default_rng(seed)
    tables = [_split_table(s["text"], s["vision"]) for s in sts]
    null = np.zeros(n_perm)
    for tab in tables:
        null += tab[rng.integers(0, len(tab), n_perm)]
    null /= len(sts)
    p = float(((null >= obs - 1e-12).sum() + 1) / (n_perm + 1))
    # cluster bootstrap over original pair blocks
    blocks = sorted({s["block"] for s in sts})
    bi = {b: i for i, b in enumerate(blocks)}
    sums, cnts = np.zeros(len(blocks)), np.zeros(len(blocks))
    for s, x in zip(sts, obs_s):
        sums[bi[s["block"]]] += x
        cnts[bi[s["block"]]] += 1
    brng = np.random.default_rng(seed + 1)
    draw = brng.integers(0, len(blocks), (n_boot, len(blocks)))
    bs = sums[draw].sum(1) / cnts[draw].sum(1)
    lo, hi = np.percentile(bs, [2.5, 97.5])
    return {"n_states": len(sts), "n_blocks": len(blocks), "delta_div": obs,
            "ci95": [float(lo), float(hi)], "p_perm_one_sided": p,
            "mean_d_between": float(dB.mean()), "mean_d_within_text": float(dWT.mean()),
            "mean_d_within_vision": float(dWV.mean()),
            "frac_states_positive": float((obs_s > 1e-12).mean()),
            "frac_states_identical_all8": float(np.mean(
                [len(set(s["text"] + s["vision"])) == 1 for s in sts]))}


def sham(states, seed=S.PERM_SEED + 7):
    """Software-only null: split each renderer's own 4 samples 2+2 at random and apply the same
    estimator. Exchangeable by construction, so it must centre on zero. (Averaged over ALL three
    2+2 splits it is identically zero; a single random split gives the noisy check.)"""
    rng = np.random.default_rng(seed)
    vals = []
    blocks = []
    for s in states:
        per = []
        for rend in S.RENDERERS:
            c = s[rend]
            if len(c) < 4:
                continue
            idx = rng.permutation(len(c))
            a, b = [c[i] for i in idx[:2]], [c[i] for i in idx[2:4]]
            per.append(delta_div(a, b))
        if per:
            vals.append(sum(per) / len(per))
            blocks.append(s["block"])
    cl = collections.defaultdict(list)
    for b, x in zip(blocks, vals):
        cl[b].append(x)
    r = boot(cl) if cl else None
    if r is None:
        return {"n_states": 0, "note": "no state with 4 samples per renderer"}
    return {"n_states": len(vals), "mean": r["est"], "ci95": r["ci"], "p_signflip": r["p"]}


def paired_contrast(states, fn):
    """Per-state Vision - Text of fn(records); clustered by original block (stats_core.boot)."""
    cl = collections.defaultdict(list)
    lv = {"text": [], "vision": []}
    for s in states:
        t, v = fn(s["text_valid"]), fn(s["vision_valid"])
        if t is None or v is None:
            continue
        lv["text"].append(t)
        lv["vision"].append(v)
        cl[s["block"]].append(v - t)
    if not cl:
        return None
    r = boot(cl)
    return {"text": float(np.mean(lv["text"])), "vision": float(np.mean(lv["vision"])),
            "vision_minus_text": r["est"], "ci95": r["ci"], "p_signflip": r["p"],
            "n_states": sum(len(v) for v in cl.values()), "n_blocks": len(cl)}


def mean_of(key, cast=float):
    def f(recs):
        return float(np.mean([cast(r[key]) for r in recs])) if recs else None
    return f


def feature_rate(feat):
    def f(recs):
        return float(np.mean([bool(r["rationale_features"][feat]) for r in recs])) if recs else None
    return f


def within_association(states, feat, y, by_renderer=True, n_perm=2000, seed=S.PERM_SEED + 11):
    """State-conditioned association: outcome difference (feature present - absent) among
    continuations of the SAME frozen state (and, by default, the same renderer). Fixed-effects
    within estimator: centre x and y within each cell, slope = sum(xy)/sum(xx), which for a binary
    feature is the precision-weighted within-cell mean difference. CI: cluster bootstrap over
    original blocks; p: within-cell permutation of the feature labels."""
    cells = []
    for s in states:
        groups = ([s["text_valid"], s["vision_valid"]] if by_renderer
                  else [s["text_valid"] + s["vision_valid"]])
        for g in groups:
            if len(g) < 2:
                continue
            x = np.array([float(r["rationale_features"][feat]) for r in g])
            yy = np.array([float(r[y]) for r in g])
            if x.std() == 0:
                continue
            cells.append((s["block"], x - x.mean(), yy - yy.mean()))
    if not cells:
        return None
    sxy = sum(float((xc * yc).sum()) for _, xc, yc in cells)
    sxx = sum(float((xc * xc).sum()) for _, xc, _ in cells)
    est = sxy / sxx
    blocks = sorted({b for b, _, _ in cells})
    bi = {b: i for i, b in enumerate(blocks)}
    bxy, bxx = np.zeros(len(blocks)), np.zeros(len(blocks))
    for b, xc, yc in cells:
        bxy[bi[b]] += float((xc * yc).sum())
        bxx[bi[b]] += float((xc * xc).sum())
    rng = np.random.default_rng(seed)
    d = rng.integers(0, len(blocks), (S.N_BOOTSTRAP, len(blocks)))
    bs = bxy[d].sum(1) / bxx[d].sum(1)
    lo, hi = np.percentile(bs, [2.5, 97.5])
    ge = 0
    for _ in range(n_perm):
        num = 0.0
        for _, xc, yc in cells:
            num += float((rng.permutation(xc) * yc).sum())
        if abs(num / sxx) >= abs(est) - 1e-12:
            ge += 1
    return {"estimate": est, "ci95": [float(lo), float(hi)],
            "p_perm_two_sided": (ge + 1) / (n_perm + 1), "n_cells": len(cells),
            "n_blocks": len(blocks), "conditioning": "state x renderer" if by_renderer else "state"}


# --------------------------------------------------------------------------- main
def fmt_ci(ci, d=3):
    return f"[{ci[0]:+.{d}f}, {ci[1]:+.{d}f}]"


def write_csv(path, rows):
    if not rows:
        return
    keys = list(rows[0])
    with path.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        for r in rows:
            w.writerow({k: (json.dumps(v) if isinstance(v, (list, dict)) else v)
                        for k, v in r.items()})


def main(run: str = "full") -> int:
    out = S.ROOT / "analysis"
    out.mkdir(exist_ok=True)
    states = load_states(run)
    recs = [r for s in states for rend in S.RENDERERS for r in s["recs"][rend]]
    res: dict = {"run": run}

    # ---- accounting
    st_counts = collections.Counter(r["status"] for r in recs)
    res["accounting"] = {
        "states": len(states), "continuations": len(recs), "status": dict(st_counts),
        "states_complete_4x4": sum(len(s["text"]) == 4 and len(s["vision"]) == 4
                                   for s in states)}
    acc_rows = []
    for m in S.MODELS:
        for rend in S.RENDERERS:
            rr = [r for r in recs if r["model_key"] == m and r["renderer"] == rend]
            if not rr:
                continue
            acc_rows.append({
                "model": m, "api_model": S.MODELS[m], "renderer": rend, "calls": len(rr),
                "valid": sum(r["status"] == "valid" for r in rr),
                "invalid_action": sum(r["status"] == "invalid_action" for r in rr),
                "api_error": sum(r["status"] == "api_error" for r in rr),
                "continuations_with_retry": sum(r["n_rejected_attempts"] > 0 for r in rr),
                "rejected_attempts": sum(r["n_rejected_attempts"] for r in rr),
                "api_requests": sum(len(r["attempts"]) for r in rr),
                "input_tokens": sum(r["input_tokens"] for r in rr),
                "cached_input_tokens": sum(r["cached_input_tokens"] for r in rr),
                "output_tokens": sum(r["output_tokens"] for r in rr),
                "reasoning_tokens": sum(r["reasoning_tokens"] for r in rr),
                "provider_cost_usd_ticks": sum(r["provider_cost_in_usd_ticks"] or 0 for r in rr),
                "served_models": sorted({x for r in rr for x in r["served_models"]}),
                "mean_latency_s": round(float(np.mean([r["latency_s"] for r in rr])), 1)})
    write_csv(out / "accounting.csv", acc_rows)
    res["accounting_rows"] = acc_rows

    # ---- primary: action divergence
    div_rows = []
    groups = [("pooled", "all", states)]
    groups += [("model", m, [s for s in states if s["model"] == m]) for m in S.MODELS]
    groups += [("stage", g, [s for s in states if s["stage"] == g]) for g in S.STAGES]
    groups += [("model_x_stage", f"{m}|{g}", [s for s in states if s["model"] == m
                                               and s["stage"] == g])
               for m in S.MODELS for g in S.STAGES]
    groups += [("search_space", w, [s for s in states if s["world"] == w]) for w in S.WORLDS]
    groups += [("source_arm", a, [s for s in states if s["source_arm"] == a])
               for a in ("shared", "text", "vision")]
    for kind, name, sub in groups:
        supp = kind in ("model_x_stage", "search_space", "source_arm")
        r = div_test(sub, n_perm=2000 if supp else S.N_PERMUTATIONS,
                     n_boot=2000 if supp else S.N_BOOTSTRAP)
        if r:
            div_rows.append({"grouping": kind, "group": name, **r,
                             "role": "supplementary" if supp else "primary"})
    write_csv(out / "action_divergence_summary.csv", div_rows)
    res["action_divergence"] = div_rows
    # sensitivity: only states where every continuation is a valid action
    clean = [s for s in states if len(s["text_valid"]) == 4 and len(s["vision_valid"]) == 4]
    res["action_divergence_valid_only"] = div_test(clean)
    res["sham_null"] = {"pooled": sham(states),
                        **{m: sham([s for s in states if s["model"] == m]) for m in S.MODELS}}

    # ---- action quality
    q_rows = []
    for name, sub in [("all", states)] + [(m, [s for s in states if s["model"] == m])
                                          for m in S.MODELS] + \
            [(g, [s for s in states if s["stage"] == g]) for g in S.STAGES]:
        for metric, fn in (("selected_percentile", mean_of("selected_percentile")),
                           ("p_improve", mean_of("improves_current_best", lambda x: float(bool(x)))),
                           ("percentile_gain_vs_current_best",
                            mean_of("percentile_gain_vs_current_best"))):
            r = paired_contrast(sub, fn)
            if r:
                q_rows.append({"group": name, "metric": metric, **r})
    write_csv(out / "action_quality_summary.csv", q_rows)
    res["action_quality"] = q_rows

    # ---- rationale prevalence
    p_rows = []
    for feat in S.MAIN_FEATURES + S.SUPP_FEATURES:
        for name, sub in [("all", states)] + [(m, [s for s in states if s["model"] == m])
                                              for m in S.MODELS]:
            r = paired_contrast(sub, feature_rate(feat))
            if r:
                p_rows.append({"feature": feat, "role": "main" if feat in S.MAIN_FEATURES
                               else "supplementary", "group": name, **r})
    write_csv(out / "rationale_prevalence_replay.csv", p_rows)
    res["rationale_prevalence"] = p_rows

    # ---- rationale -> next-action quality (state-conditioned associations)
    a_rows = []
    for feat in S.MAIN_FEATURES + S.SUPP_FEATURES:
        for y in ("selected_percentile", "improves_current_best"):
            for name, sub in [("all", states)] + [(m, [s for s in states if s["model"] == m])
                                                  for m in S.MODELS]:
                for by_r in (True, False):
                    r = within_association(sub, feat, y, by_renderer=by_r,
                                           n_perm=2000 if (name == "all" and by_r
                                                           and feat in S.MAIN_FEATURES) else 500)
                    if r:
                        a_rows.append({"feature": feat, "outcome": y, "group": name,
                                       "role": "main" if feat in S.MAIN_FEATURES
                                       else "supplementary", **r})
    write_csv(out / "rationale_quality_replay.csv", a_rows)
    res["rationale_quality"] = a_rows

    (out / "analysis.json").write_text(json.dumps(res, indent=1, default=float) + "\n")
    figure(res, out)
    print(json.dumps({"accounting": res["accounting"],
                      "primary": [r for r in div_rows if r["role"] == "primary"],
                      "sham": res["sham_null"]["pooled"]}, indent=1, default=float))
    return 0


def figure(res, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.2))
    # A
    rows = [r for r in res["action_divergence"] if r["grouping"] in ("pooled", "model")]
    names = ["Pooled" if r["group"] == "all" else LABEL[r["group"]] for r in rows]
    y = [r["delta_div"] for r in rows]
    err = [[r["delta_div"] - r["ci95"][0] for r in rows], [r["ci95"][1] - r["delta_div"] for r in rows]]
    ax[0].bar(names, y, color=["#444"] + ["#7a9cc6"] * (len(rows) - 1))
    ax[0].errorbar(names, y, yerr=err, fmt="none", ecolor="k", capsize=4)
    ax[0].axhline(0, color="k", lw=0.8)
    ax[0].set_ylabel(r"$\Delta_{div}$ (between - within renderer)")
    ax[0].set_title("A. Representation-induced action divergence")
    # B
    feats = list(S.MAIN_FEATURES)
    w = 0.25
    for i, m in enumerate(S.MODELS):
        rr = {r["feature"]: r for r in res["rationale_prevalence"] if r["group"] == m}
        xs = [j + (i - 1) * w for j in range(len(feats))]
        vals = [rr[f]["vision_minus_text"] if f in rr else np.nan for f in feats]
        lo = [rr[f]["vision_minus_text"] - rr[f]["ci95"][0] if f in rr else 0 for f in feats]
        hi = [rr[f]["ci95"][1] - rr[f]["vision_minus_text"] if f in rr else 0 for f in feats]
        ax[1].bar(xs, vals, width=w, label=LABEL[m])
        ax[1].errorbar(xs, vals, yerr=[lo, hi], fmt="none", ecolor="k", capsize=2)
    ax[1].set_xticks(range(len(feats)))
    ax[1].set_xticklabels([FEAT_LABEL[f] for f in feats], rotation=15)
    ax[1].axhline(0, color="k", lw=0.8)
    ax[1].set_ylabel("Vision - Text prevalence")
    ax[1].set_title("B. Rationale feature shift")
    ax[1].legend(frameon=False)
    # C
    prev = {(r["feature"], r["group"]): r for r in res["rationale_prevalence"]}
    assoc = {(r["feature"], r["group"]): r for r in res["rationale_quality"]
             if r["outcome"] == "selected_percentile" and r["conditioning"] == "state x renderer"}
    for f in S.MAIN_FEATURES + S.SUPP_FEATURES:
        if (f, "all") not in prev or (f, "all") not in assoc:
            continue
        px, py = prev[(f, "all")], assoc[(f, "all")]
        main = f in S.MAIN_FEATURES
        ax[2].errorbar(px["vision_minus_text"], py["estimate"],
                       xerr=[[px["vision_minus_text"] - px["ci95"][0]],
                             [px["ci95"][1] - px["vision_minus_text"]]],
                       yerr=[[py["estimate"] - py["ci95"][0]], [py["ci95"][1] - py["estimate"]]],
                       fmt="o" if main else ".", color="#b03a2e" if main else "#999", capsize=2)
        ax[2].annotate(FEAT_LABEL[f], (px["vision_minus_text"], py["estimate"]), fontsize=8,
                       xytext=(4, 4), textcoords="offset points")
    ax[2].axhline(0, color="k", lw=0.8)
    ax[2].axvline(0, color="k", lw=0.8)
    ax[2].set_xlabel("Vision - Text prevalence")
    ax[2].set_ylabel("Within-state assoc. with next-config pct (pts)")
    ax[2].set_title("C. Feature shift vs. association with quality")
    fig.tight_layout()
    fig.savefig(out / "section3_candidate_figure.pdf")
    fig.savefig(out / "section3_candidate_figure.png", dpi=150)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1] if len(sys.argv) > 1 else "full"))
