"""Pure scoring functions for Sequential HPO V1 (no I/O, no models)."""

from __future__ import annotations

import math
from typing import Mapping, Sequence


def percentile_from_rank(rank: int, n: int) -> float:
    """rank 1 -> 100, worst -> 0 when n > 1."""
    if n <= 0:
        raise ValueError("n must be positive")
    return 100.0 * (n - rank) / max(n - 1, 1)


def time_to_top_q(
    best_ranks: Sequence[int], n: int, q: float
) -> int | None:
    """First 1-based accepted index whose best-so-far rank reaches ceil(q*N)."""
    if not 0 < q <= 1:
        raise ValueError("q must be in (0, 1]")
    threshold = math.ceil(q * n)
    for i, rank in enumerate(best_ranks, start=1):
        if rank <= threshold:
            return i
    return None


# ======================================================================================
# Sequential HPO V1: post-treatment rank-target attainment.
#
# Turn 1 is PRE-TREATMENT (prior-only behaviour) and is excluded from the primary score.
# The descriptive curve still covers turns 1..K.
# ======================================================================================

RANK_TARGETS: tuple[float, ...] = (0.25, 0.10, 0.05, 0.01)
FIRST_SCORED_TURN = 2


def rank_of(score: float, all_scores: Sequence[float], *, maximize: bool) -> int:
    """Competition rank: 1 + number of candidates strictly better. Ties share a rank."""
    s = float(score)
    if maximize:
        return 1 + sum(1 for other in all_scores if float(other) > s)
    return 1 + sum(1 for other in all_scores if float(other) < s)


def best_so_far_directional(scores: Sequence[float], *, maximize: bool) -> list[float]:
    out: list[float] = []
    best = float("-inf") if maximize else float("inf")
    for s in scores:
        best = max(best, float(s)) if maximize else min(best, float(s))
        out.append(best)
    return out


def target_ceiling(n: int, q: float) -> int:
    if n <= 0:
        raise ValueError("n must be positive")
    if not 0 < q <= 1:
        raise ValueError("q must be in (0, 1]")
    return math.ceil(q * n)


def attainment_curve(
    best_ranks: Sequence[int], n: int, targets: Sequence[float] = RANK_TARGETS
) -> list[dict]:
    """Descriptive per-turn attainment, turns 1..K inclusive."""
    ceilings = {q: target_ceiling(n, q) for q in targets}
    return [
        {
            "turn": t,
            "best_rank": int(rank),
            **{f"top_{q:g}": bool(rank <= ceilings[q]) for q in targets},
        }
        for t, rank in enumerate(best_ranks, start=1)
    ]


def a_post(
    best_ranks: Sequence[int],
    n: int,
    targets: Sequence[float] = RANK_TARGETS,
    *,
    first_scored_turn: int = FIRST_SCORED_TURN,
) -> float | None:
    """Primary score: mean over t >= first_scored_turn and q of 1[best_rank_t <= ceil(q*N)].

    Returns None when the episode produced no post-treatment turns.
    """
    scored = list(best_ranks)[first_scored_turn - 1:]
    if not scored:
        return None
    ceilings = [target_ceiling(n, q) for q in targets]
    hits = sum(1 for rank in scored for c in ceilings if rank <= c)
    return hits / (len(scored) * len(ceilings))


def summarize_episode(
    selected_ids: Sequence[str],
    objective_scores: Mapping[str, float],
    *,
    maximize: bool,
    targets: Sequence[float] = RANK_TARGETS,
) -> dict:
    """Private per-episode metrics for one branch. Never shown to the agent."""
    all_ids = sorted(objective_scores)
    all_scores = [float(objective_scores[i]) for i in all_ids]
    n = len(all_scores)
    if n == 0:
        raise ValueError("empty objective bank")

    oracle_score = max(all_scores) if maximize else min(all_scores)
    oracle_config_id = sorted(i for i in all_ids if objective_scores[i] == oracle_score)[0]

    selected_scores = [float(objective_scores[cid]) for cid in selected_ids]
    if not selected_scores:
        raise ValueError("episode selected no candidates")

    curve = best_so_far_directional(selected_scores, maximize=maximize)
    best_ranks = [rank_of(b, all_scores, maximize=maximize) for b in curve]

    best_score = curve[-1]
    best_rank = best_ranks[-1]
    running = float("-inf") if maximize else float("inf")
    best_config_id = selected_ids[0]
    for cid, s in zip(selected_ids, selected_scores):
        if (s > running) if maximize else (s < running):
            running = s
            best_config_id = cid

    times = {
        f"time_to_top_{q:g}": time_to_top_q(best_ranks, n, q) for q in targets
    }
    t_oracle = next(
        (i for i, b in enumerate(curve, start=1) if float(b) == float(oracle_score)), None
    )

    return {
        "n_candidates": n,
        "K": len(selected_ids),
        "selected_candidate_ids": list(selected_ids),
        "turn1_rank": best_ranks[0],
        "turn1_percentile": percentile_from_rank(best_ranks[0], n),
        "a_post": a_post(best_ranks, n, targets),
        "attainment_curve": attainment_curve(best_ranks, n, targets),
        "incumbent_rank_curve": best_ranks,
        "best_so_far_scores": curve,
        "best_config_id": best_config_id,
        "best_score": best_score,
        "final_best_rank": best_rank,
        "final_percentile": percentile_from_rank(best_rank, n),
        "raw_regret": abs(float(oracle_score) - float(best_score)),
        "oracle_score": oracle_score,
        "oracle_config_id": oracle_config_id,
        "time_to_oracle": t_oracle,
        "rank_target_ceilings": {f"top_{q:g}": target_ceiling(n, q) for q in targets},
        **times,
    }


# ======================================================================================
# Secondary native-resolution mechanism study (pre-registered before any native outcome).
#
#   Delta_controlled = A_post(controlled_vision) - A_post(controlled_text)
#   Delta_native     = A_post(native_vision)     - A_post(native_text)
#   Delta_interaction = Delta_native - Delta_controlled      (two-sided, no assumed sign)
#
# Only worlds where native resolution actually differs from controlled enter the aggregate.
# ======================================================================================

NATIVE_MECHANISM_WORLDS: dict[str, tuple[str, ...]] = {
    "rl": ("rl_drone", "rl_freeway", "rl_tower"),
    "forecasting": ("fcst_electricity", "fcst_traffic"),
}


def modality_delta(a_post_vision: float, a_post_text: float) -> float:
    """Vision minus Text, the primary contrast, within one evidence regime."""
    return float(a_post_vision) - float(a_post_text)


def regime_interaction(branch_a_post: Mapping[str, float]) -> dict[str, float]:
    """One matched (model, world, replicate) four-branch replicate.

    `branch_a_post` maps branch name -> A_post for the four rich branches.
    """
    required = ("controlled_text", "controlled_vision", "native_text", "native_vision")
    missing = [b for b in required if b not in branch_a_post]
    if missing:
        raise ValueError(f"missing branches for interaction: {missing}")
    d_controlled = modality_delta(
        branch_a_post["controlled_vision"], branch_a_post["controlled_text"]
    )
    d_native = modality_delta(
        branch_a_post["native_vision"], branch_a_post["native_text"]
    )
    return {
        "delta_controlled": d_controlled,
        "delta_native": d_native,
        "delta_interaction": d_native - d_controlled,
    }


def native_macro_interaction(
    world_interactions: Mapping[str, float],
    domains: Mapping[str, Sequence[str]] = NATIVE_MECHANISM_WORLDS,
) -> dict[str, float | None]:
    """Equal domain weighting: 0.5 * RL + 0.5 * forecasting, over mechanism worlds only.

    ConvNeXt and Pedestrian are excluded because native and controlled are identical there.
    """
    out: dict[str, float | None] = {}
    means: list[float] = []
    for domain, world_ids in domains.items():
        present = [world_interactions[w] for w in world_ids if w in world_interactions]
        if len(present) != len(world_ids):
            out[f"{domain}_native_interaction"] = None
            continue
        value = math.fsum(present) / len(present)
        out[f"{domain}_native_interaction"] = value
        means.append(value)
    out["native_macro_interaction"] = (
        math.fsum(means) / len(means) if len(means) == len(domains) else None
    )
    return out


def random_search_episode(
    objective_scores: Mapping[str, float],
    k: int,
    *,
    maximize: bool,
    seed: int,
) -> dict:
    """The one required baseline: random search without replacement.

    Scored by exactly the same function as a model episode, so the numbers are comparable.
    The oracle is an upper bound, not an optimizer, and no BO suite is implemented.
    """
    import random

    ids = sorted(objective_scores)
    if k > len(ids):
        raise ValueError(f"k={k} exceeds {len(ids)} candidates")
    picks = random.Random(seed).sample(ids, k)
    return summarize_episode(picks, objective_scores, maximize=maximize)


def build_ranking(objective_scores: Mapping[str, float], *, maximize: bool) -> list[dict]:
    """Complete private ranking of a world. Lives only in data/oracles/."""
    ids = sorted(objective_scores)
    scores = [float(objective_scores[i]) for i in ids]
    n = len(ids)
    ordered = sorted(ids, key=lambda c: (-objective_scores[c] if maximize else objective_scores[c], c))
    out = []
    for cid in ordered:
        score = float(objective_scores[cid])
        rank = rank_of(score, scores, maximize=maximize)
        out.append(
            {
                "candidate_id": cid,
                "score": score,
                "rank": rank,
                "percentile": percentile_from_rank(rank, n),
            }
        )
    return out


# ======================================================================================
# Post-treatment trajectory metrics, prefix scoring and search behaviour.
#
# x0 is PRE-TREATMENT. Every post-treatment metric here is computed over the K decisions
# that follow it, while x0 remains separately identifiable and is never silently folded in.
# ======================================================================================

THRESHOLDS: tuple[float, ...] = (0.25, 0.10, 0.05, 0.01)


def percentile_of_rank(rank: int, n: int) -> float:
    """100 = best, 0 = worst. From rank, so it is direction-free."""
    return 100.0 * (n - int(rank)) / max(n - 1, 1)


def trajectory_metrics(
    selected_ids: Sequence[str],
    objective_scores: Mapping[str, float],
    *,
    maximize: bool,
    thresholds: Sequence[float] = THRESHOLDS,
) -> dict:
    """Per-turn trajectory for one episode. Index 0 is x0 (pre-treatment)."""
    all_scores = [float(v) for v in objective_scores.values()]
    n = len(all_scores)
    if n == 0:
        raise ValueError("empty objective bank")
    ceilings = {q: target_ceiling(n, q) for q in thresholds}

    scores = [float(objective_scores[c]) for c in selected_ids]
    best = best_so_far_directional(scores, maximize=maximize)
    ranks = [rank_of(b, all_scores, maximize=maximize) for b in best]

    turns = []
    for i, cid in enumerate(selected_ids):
        turns.append({
            "index": i,
            "pre_treatment": i == 0,
            "post_treatment_turn": None if i == 0 else i,
            "candidate_id": cid,
            "objective": scores[i],
            "best_so_far": best[i],
            "best_rank": ranks[i],
            "best_percentile": percentile_of_rank(ranks[i], n),
            **{f"top_{q:g}": bool(ranks[i] <= ceilings[q]) for q in thresholds},
        })

    # First POST-TREATMENT turn reaching each threshold (1-based over the K decisions).
    first_hit: dict[str, int | None] = {}
    for q in thresholds:
        hit = next((t["post_treatment_turn"] for t in turns[1:] if t["best_rank"] <= ceilings[q]),
                   None)
        first_hit[f"first_turn_top_{q:g}"] = hit

    post = turns[1:]
    pct = [t["best_percentile"] for t in post]
    return {
        "n_candidates": n,
        "turns": turns,
        "x0_candidate_id": selected_ids[0],
        "x0_rank": ranks[0],
        "x0_percentile": percentile_of_rank(ranks[0], n),
        "final_best_rank": ranks[-1],
        "final_best_percentile": percentile_of_rank(ranks[-1], n),
        # Mean best-so-far percentile over the post-treatment turns. Reported alongside A_post,
        # never instead of it: it is prior-dominated in exactly the way search_auc was.
        "search_auc_percentile": (sum(pct) / len(pct)) if pct else None,
        "a_post": a_post(ranks, n, thresholds),
        "rank_target_ceilings": {f"top_{q:g}": ceilings[q] for q in thresholds},
        **first_hit,
    }


def prefix_metrics(
    selected_ids: Sequence[str],
    objective_scores: Mapping[str, float],
    prefix_ks: Sequence[int],
    *,
    maximize: bool,
    thresholds: Sequence[float] = THRESHOLDS,
) -> dict[str, dict]:
    """Score prefixes of ONE hidden-budget trajectory offline. No extra model calls.

    A prefix of length K keeps x0 plus the first K post-treatment decisions, so it is exactly
    the episode a K-budget agent would have produced had it been stopped there -- under the
    hidden-budget protocol, where the agent never knew a horizon existed.
    """
    out: dict[str, dict] = {}
    for k in prefix_ks:
        if k + 1 > len(selected_ids):
            continue
        out[str(k)] = trajectory_metrics(
            selected_ids[: k + 1], objective_scores, maximize=maximize, thresholds=thresholds
        )
    return out


def search_behaviour(
    selected_ids: Sequence[str],
    configs: Mapping[str, Mapping[str, str]],
    objective_scores: Mapping[str, float] | None = None,
    *,
    maximize: bool = True,
) -> dict:
    """Objective trajectory statistics. No LLM annotation and no subjective labels."""
    seq = [dict(configs[c]) for c in selected_ids]
    fields = list(seq[0]) if seq else []

    steps = []
    incumbent = selected_ids[0]
    incumbent_score = None if objective_scores is None else float(objective_scores[incumbent])
    for i in range(1, len(seq)):
        changed = [f for f in fields if seq[i][f] != seq[i - 1][f]]
        from_inc = [f for f in fields if seq[i][f] != dict(configs[incumbent])[f]]
        steps.append({
            "post_treatment_turn": i,
            "changed_fields": changed,
            "n_changed": len(changed),
            "hamming_from_previous": len(changed),
            "normalized_hamming_from_previous": len(changed) / len(fields) if fields else 0.0,
            "hamming_from_incumbent": len(from_inc),
            "single_knob_move": len(changed) == 1,
        })
        if objective_scores is not None:
            s = float(objective_scores[selected_ids[i]])
            better = (s > incumbent_score) if maximize else (s < incumbent_score)
            if better:
                incumbent, incumbent_score = selected_ids[i], s

    hd = [s["hamming_from_previous"] for s in steps]
    return {
        "config_sequence": selected_ids,
        "steps": steps,
        "unique_configs_visited": len(set(selected_ids)),
        "revisit_count": len(selected_ids) - len(set(selected_ids)),
        "mean_hamming_from_previous": (sum(hd) / len(hd)) if hd else None,
        "single_knob_move_fraction": (
            sum(1 for s in steps if s["single_knob_move"]) / len(steps) if steps else None
        ),
        "field_change_counts": {
            f: sum(1 for s in steps if f in s["changed_fields"]) for f in fields
        },
    }
