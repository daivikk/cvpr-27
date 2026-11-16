"""The one sequential-episode runner.

    prompt -> ONE model call -> experiment 1 -> CanonicalEvidence #1
                                                  /      |      \\
                                               TEXT   VISION  [ENDPOINT]

Experiment 1 is generated exactly once and every branch replays it literally, so experiment 1 is
prior-only behaviour and experiments 2..K are evidence-conditioned search. There is no
domain-specific loop: the world enters through a DomainAdapter.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import platform
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import yaml

from evals import agent as agent_mod
from evals.adapters import AdapterError, build_adapter, load_worlds
from evals.adapters.base import Candidate
from evals.evidence import (
    CanonicalEvidenceV1,
    apply_density,
    assert_regime_policy,
    canonical_bytes,
    history_block,
    render,
    render_manifest,
)

REPO = Path(__file__).resolve().parent.parent
# Protocol default. The live value is read from sequential_hpo_v1.yaml -> actions.max_retries,
# so the runtime limit can never silently drift from the protocol it claims to implement.
MAX_REJECTS_PER_TURN = 3


def max_retries(protocol: Mapping[str, Any] | None = None) -> int:
    if not protocol:
        return MAX_REJECTS_PER_TURN
    return int((protocol.get("actions") or {}).get("max_retries", MAX_REJECTS_PER_TURN))
PROMPT_VERSION = "sequential_hpo_v1.rationale_v2"
# v2 splits the episode at the fork: the pre-treatment prompt states NO horizon, so x0 is chosen
# from prior knowledge alone and cannot be contaminated by K. The horizon (or, in hidden mode, a
# horizon-free continuation instruction) is revealed only after x0's evidence has been rendered.
PRETREATMENT_PROMPT_VERSION = "sequential_hpo_v2.pretreatment"
BUDGET_MODES = ("known", "hidden")


def load_prompt(name: str) -> str:
    return (REPO / "prompts" / name).read_text()


def budget_reveal(mode: str, k_post: int) -> str:
    """The message delivered AFTER x0's evidence, which begins the post-treatment phase.

    Both modes receive a message here, so the only difference between them is whether the
    horizon is stated. `hidden` must not disclose K, that a fixed budget exists, or when the
    episode ends.
    """
    if mode not in BUDGET_MODES:
        raise EpisodeError(f"unknown budget mode: {mode!r}")
    if mode == "known":
        return load_prompt("budget_reveal_v2.txt").replace("{{K}}", str(int(k_post)))
    return load_prompt("continue_reveal_v2.txt")
SCORING_VERSION = "post_treatment_rank_target_attainment.v1"
# Version of what the agent sees; stamped into every run manifest.
EVIDENCE_CONTRACT_VERSION = "final_evidence_contract.v2"
PRIMARY_CONDITIONS = ("text", "vision")
# text_vision receives exactly the union of the Text and Vision renderings of one canonical
# evidence object -- no additional underlying data.
RICH_CONDITIONS = ("text", "vision", "text_vision")  # the paper uses only text and vision


class EpisodeError(RuntimeError):
    """The episode cannot proceed. Never silently repaired."""


class AgentActionFailure(EpisodeError):
    """The model could not produce a legal unseen action within the retry limit."""


# --------------------------------------------------------------------------------------
# Branch identity and deterministic counterbalancing
# --------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Branch:
    """One post-fork trajectory.

    A branch carries every setting that may vary DOWNSTREAM of the shared pre-treatment
    experiment: the representation, and also the post-treatment budget, the history window and
    the evidence density. That is what lets one x0 anchor an entire prior-start block, so
    representation x budget, x history and x density are repeated-measures comparisons rather
    than comparisons across different starting experiments.

    `None` on a downstream field means "inherit the replicate default".
    """

    regime: str                                # controlled | native
    condition: str                             # text | vision | endpoint
    k_post: int | None = None                  # post-treatment decisions for THIS branch
    history_window: Any = None  # not used in the paper (always the full history)
    evidence_density: str | None = None
    budget_mode: str | None = None             # known | hidden, for THIS branch

    @property
    def base_name(self) -> str:
        return "endpoint" if self.condition == "endpoint" else f"{self.regime}_{self.condition}"

    @property
    def name(self) -> str:
        parts = [self.base_name]
        if self.k_post is not None:
            parts.append(f"K{self.k_post}")
        if self.history_window is not None:
            parts.append(f"h{self.history_window}")
        if self.evidence_density is not None:
            parts.append(f"d{self.evidence_density}")
        # Only `hidden` is qualified. An unqualified branch is known BY DEFINITION, which is
        # what keeps every pre-existing branch name -- and every frozen result directory --
        # byte-identical. Must stay in lockstep with run_matrix.branch_spec_for().
        if self.budget_mode is not None and self.budget_mode != "known":
            parts.append(f"b{self.budget_mode}")
        return "__".join(parts)

    def resolved(self, *, k_post: int, history_window: Any, evidence_density: str,
                 budget_mode: str = "known"):
        """Fill inherited fields from the replicate defaults.

        `budget_mode` is appended LAST so the existing [0]/[1]/[2] readers keep working.
        """
        return (
            self.k_post if self.k_post is not None else k_post,
            self.history_window if self.history_window is not None else history_window,
            self.evidence_density if self.evidence_density is not None else evidence_density,
            self.budget_mode if self.budget_mode is not None else budget_mode,
        )


# Jointly alternates regime order and Text/Vision order within regime, by replicate_id mod 4.
FOUR_BRANCH_SCHEDULE: tuple[tuple[str, ...], ...] = (
    ("controlled_text", "controlled_vision", "native_text", "native_vision"),
    ("controlled_vision", "controlled_text", "native_vision", "native_text"),
    ("native_text", "native_vision", "controlled_text", "controlled_vision"),
    ("native_vision", "native_text", "controlled_vision", "controlled_text"),
)


def replicate_index(replicate: str) -> int:
    """A stable non-negative integer for a replicate id.

    Integer-like ids use their own value; other ids fall back to a stable digest
    (never Python's process-randomized hash()).
    """
    text = str(replicate).strip()
    try:
        return abs(int(text))
    except ValueError:
        return int(hashlib.sha256(text.encode("utf-8")).hexdigest()[:8], 16)


def _pair_key(b: "Branch") -> tuple:
    """Everything that defines a matched comparison EXCEPT the condition."""
    return (getattr(b, "k_post", None), getattr(b, "history_window", None),
            getattr(b, "evidence_density", None), getattr(b, "regime", None),
            getattr(b, "budget_mode", None))


def _balanced_order(rich: list["Branch"], tail: list["Branch"], idx: int,
                    block_key: str) -> list["Branch"]:
    """Order a large block so no condition is systematically early or late.

    Matched Text/Vision branches are placed as a UNIT and their internal order alternates, so the
    mean position of Text and of Vision are equal by construction within every block. Endpoint
    controls are interleaved at evenly spaced positions rather than appended, so the control is
    not systematically last either. The unit order itself is shuffled on the full block identity,
    which gives one independent draw per block instead of one per replicate.
    """
    import random

    rng = random.Random(f"branch_order|{block_key}|{idx}")
    pairs: dict[tuple, list] = {}
    for b in rich:
        pairs.setdefault(_pair_key(b), []).append(b)

    units: list[list] = []
    for key in sorted(pairs, key=lambda k: tuple(str(x) for x in k)):
        members = sorted(pairs[key], key=lambda b: b.name)
        if len(members) != 2:
            rng.shuffle(members)
        units.append(members)
    rng.shuffle(units)

    # Which modality leads alternates along the FINAL unit order, not the pre-shuffle one --
    # keying off the pre-shuffle index leaves a residual whenever the pair count is odd, which
    # measured as a consistent -0.012 normalised Vision-minus-Text offset in all seven worlds.
    # The starting parity is flipped by the replicate index, so a block with an odd number of
    # pairs contributes +1 slot at even replicates and -1 at odd ones: with the design's four
    # replicates the offset cancels EXACTLY, per world and overall.
    for j, members in enumerate(units):
        if len(members) == 2 and (j + idx) % 2:
            units[j] = members[::-1]

    if not tail:
        return [b for unit in units for b in unit]

    # Controls are spread evenly through the block instead of appended -- but they are inserted
    # at UNIT BOUNDARIES, never inside a matched pair. Cutting into a pair shifts only its second
    # member, which showed up as a uniform -0.0125 normalised Vision-minus-Text offset in every
    # world: an artefact of where the controls landed, not of the pair order.
    # Distribute EVERY control across the unit gaps. Computing the cut positions in units of
    # "branches" rather than "units" put half the controls past the last unit, so they piled up
    # at the end and the control still averaged later than the rich branches.
    from collections import Counter

    # Spread the controls evenly across the unit gaps, then ROTATE the whole pattern by the
    # replicate. Without the rotation a block with one pair and one control rounds its single
    # gap to 0 at every replicate, so the control is systematically FIRST -- the same defect as
    # it being systematically last, in the other direction.
    n_gaps = len(units) + 1
    gaps = Counter(
        (int(round((i + 1) * len(units) / (len(tail) + 1))) + idx) % n_gaps
        for i in range(len(tail))
    )
    merged: list[list] = []
    ti = 0
    for j in range(len(units) + 1):
        for _ in range(gaps.get(j, 0)):
            if ti < len(tail):
                merged.append([tail[ti]]); ti += 1
        if j < len(units):
            merged.append(units[j])
    merged.extend([b] for b in tail[ti:])
    return [b for unit in merged for b in unit]


def branch_order(branches: Sequence[Branch], replicate: str,
                 block_key: str = "") -> list[Branch]:
    """Deterministic counterbalancing of branch EXECUTION order.

    Text and Vision are independent calls made after the shared prefix, so provider or model
    drift over wall-clock time must not always favour the same modality. Order never changes
    scientific content: every branch forks from the identical pre-treatment state.

    Every block goes through `_balanced_order`. A matched Text/Vision pair occupies consecutive
    positions, so its contribution to (mean Vision - mean Text) is +1 or -1 slot depending only
    on which member leads, never on where the pair sits. Balance therefore reduces to "exactly
    half the pairs lead with Text", which the scheme enforces by construction.
    """
    idx = replicate_index(replicate)
    rich = [b for b in branches if b.condition != "endpoint"]
    tail = [b for b in branches if b.condition == "endpoint"]
    return _balanced_order(rich, tail, idx, block_key)


def _place_tail(ordered: list[Branch], tail: list[Branch], idx: int) -> list[Branch]:
    """Put the Endpoint control at a replicate-dependent position, never always last.

    Small branch sets have too few slots to shuffle meaningfully, so the control rotates
    deterministically through the legal insertion points as the replicate index advances.

    "Legal" excludes the inside of a matched Text/Vision pair. Rotating through EVERY slot put
    the control between the pair at one replicate in three -- order `[vision, endpoint, text]` --
    which separates the two members by two slots instead of one and makes that block contribute
    a normalised Vision-minus-Text of -1.0 instead of -0.5. Summed over the 28 fixed-start blocks
    that was the entire residual -7.0 slot imbalance on the primary contrast. The pair is
    therefore treated as ONE unit and the control is placed around it, never through it.
    """
    if not tail:
        return list(ordered)
    units: list[list[Branch]] = []
    i = 0
    while i < len(ordered):
        if (i + 1 < len(ordered) and ordered[i].condition in ("text", "vision")
                and ordered[i + 1].condition in ("text", "vision")
                and ordered[i].condition != ordered[i + 1].condition
                and _pair_key(ordered[i]) == _pair_key(ordered[i + 1])):
            units.append([ordered[i], ordered[i + 1]]); i += 2
        else:
            units.append([ordered[i]]); i += 1
    pos = idx % (len(units) + 1)
    merged = units[:pos] + [list(tail)] + units[pos:]
    return [b for unit in merged for b in unit]


# --------------------------------------------------------------------------------------
# Small helpers
# --------------------------------------------------------------------------------------


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def sha256_file(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, sort_keys=True) + "\n")


class EventLog:
    def __init__(self, path: Path) -> None:
        self.path = path
        path.parent.mkdir(parents=True, exist_ok=True)
        self._fh = path.open("a")

    def emit(self, kind: str, **fields: Any) -> None:
        row = {"event": kind, "t": time.time(), **fields}
        self._fh.write(json.dumps(row, sort_keys=True, default=str) + "\n")
        self._fh.flush()

    def close(self) -> None:
        self._fh.close()


def resolve_prompt(template: str, *, world: str, objective: str, budget: int, search_space: str) -> str:
    text = template.replace("{{WORLD}}", world)
    text = text.replace("{{OBJECTIVE}}", objective)
    text = text.replace("{{BUDGET}}", str(int(budget)))
    text = text.replace("{{SEARCH_SPACE}}", search_space.rstrip())
    if not text.endswith("\n"):
        text += "\n"
    return text


def objective_sentence(cfg: Mapping[str, Any]) -> str:
    """What to optimise, and WHERE the agent can find it in its own representation.

    Per world, because the objective sits in a different place in each domain. Direction is
    stated here exactly once -- never in the evidence itself -- and nothing here references rank,
    percentile, the candidate pool, or how the evaluator uses the number.
    """
    obj = cfg["objective"]
    direction = "Maximize" if obj["direction"] == "maximize" else "Minimize"
    key = obj["key"]
    where = {
        # ConvNeXt: the objective IS the last point of the accuracy trajectory (the bank enforces
        # that identity), so it is located, not restated.
        "final_val_acc":
            "final validation accuracy, i.e. the validation accuracy at the last training epoch",
        # Forecasting: the objective IS the mean of the absolute-error trajectory over the
        # forecast horizon, averaged over the origins. Verified exact against the frozen bank.
        "mean_mase":
            "mean MASE, i.e. the mean of the scaled absolute error across the forecast horizon, "
            "averaged over the forecast origins",
        # RL: the objective is measured by a separate held-out evaluation of the trained policy,
        # so each completed experiment reports it directly.
        "performance":
            "held-out evaluation performance, reported for each completed experiment",
    }.get(key)
    if where is None:
        raise EpisodeError(f"no objective description for key {key!r}; add one before running")
    return f"{direction} the {where} ({obj['n_label']} per experiment)."


# --------------------------------------------------------------------------------------
# One turn
# --------------------------------------------------------------------------------------


def _describe(action: Mapping[str, Any], field_order: Sequence[str] = ()) -> str:
    """One-line restatement of the agent's OWN submitted selection.

    Built from the action the model sent, with the rationale metadata stripped -- never from the
    resolved candidate -- so it can only ever repeat something the agent itself wrote. In
    particular it never exposes the internal candidate id, which the agent is not shown.

    `field_order` is the tool schema's own field order, which is also the order the prompt lists
    the search space in and the order the evidence summary prints the configuration in. Ordering
    these lines differently from one another (this used to sort alphabetically) forces the reader
    to re-map six fields before it can tell whether a configuration is already in the log.
    """
    selection, _ = agent_mod.split_action(dict(action))
    if set(selection) == {"configuration"}:
        return str(selection["configuration"]).strip()
    ordered = [k for k in field_order if k in selection]
    ordered += [k for k in selection if k not in set(ordered)]
    return "  ".join(f"{k}={selection[k]}" for k in ordered)


ACTION_INTERFACES = ("factorized", "remaining_enum")


def action_interface_for(protocol: Mapping[str, Any] | None, world_id: str) -> str:
    """Which tool shape a world uses. Declared per world in the protocol; factorized by default."""
    if not protocol:
        return "factorized"
    by_world = (protocol.get("actions") or {}).get("interface_by_world") or {}
    iface = by_world.get(world_id, "factorized")
    if iface not in ACTION_INTERFACES:
        raise EpisodeError(f"{world_id}: unknown action interface {iface!r}")
    return iface


def tools_for_turn(
    adapter, instance_id: str, observed, *, interface: str, require_rationale: bool = True,
    order_seed: int | str = 0,
) -> list[dict[str, Any]]:
    """The tool list for ONE turn.

    Under `remaining_enum` the schema is rebuilt every turn from this branch's own observed
    set, so a configuration that has already been run is no longer expressible. Under
    `factorized` it is the static per-field schema.

    `order_seed` fixes the menu order. It is the REPLICATE seed, so every branch of one fork
    sees the identical menu in the identical order, while different replicates see different
    orders -- see RemainingEnumMixin for why order is a control rather than a formatting detail.
    """
    if interface == "remaining_enum":
        if not hasattr(adapter, "remaining_action_schema"):
            raise EpisodeError(f"{instance_id}: adapter has no remaining_action_schema")
        schema = adapter.remaining_action_schema(instance_id, observed, order_seed=order_seed)
    else:
        schema = adapter.action_schema(instance_id)
    return [agent_mod.with_rationale_fields(schema) if require_rationale else schema]


HISTORY_WINDOWS: tuple[Any, ...] = (1, 4, "all")


def normalize_history_window(h: Any) -> Any:
    if h in ("all", None):
        return "all"
    h = int(h)
    if h < 1:
        raise EpisodeError(f"history window must be >= 1 or 'all', got {h!r}")
    return h


def lean_summary(ev: CanonicalEvidenceV1, experiment_number: int) -> str:
    """What an experiment OUTSIDE the history window leaves behind: an explicit elision.

    It is deliberately NOT a config-plus-scalar surrogate. A surrogate would silently convert an
    out-of-window rich experiment into an Endpoint-style one, which both changes the treatment
    (the rich arms would carry a hidden scalar channel) and makes the history factor partly an
    evidence-content factor. The agent still knows exactly which configurations it has run: the
    `history_block` lists every one of them, in every condition, unconditionally.

    Inside the window nothing is elided -- the experiment keeps its full condition-specific
    evidence, including the RL held-out sentence.
    """
    return (
        f"Experiment {experiment_number}\n\n"
        "(Evidence for this experiment is outside the current history window and is not shown. "
        "Its configuration remains listed in the experiment log above.)\n"
    )


def apply_history_window(
    items: list[dict[str, Any]], slots: list[dict[str, Any]], window: Any
) -> list[dict[str, Any]]:
    """Build the OUTGOING payload for one request under a history window.

    Not used in the paper: every run shows the full history (window = "all").

    The accumulated transcript `items` is never mutated -- appends from the model must keep
    landing on the real transcript -- so this returns a rewritten copy in which experiments
    outside the window carry only config + scalar summary and their plots are dropped.
    """
    window = normalize_history_window(window)
    if window == "all" or not slots:
        return items
    keep_from = max(0, len(slots) - int(window))
    stale = slots[:keep_from]
    lean_calls = {s["call_id"]: s["lean_text"] for s in stale}
    drop_images = {id(s["image_item"]) for s in stale if s["image_item"] is not None}
    lean_choices = {id(s["choice_item"]): s["lean_text"]
                    for s in stale if s.get("choice_item") is not None}
    out: list[dict[str, Any]] = []
    for item in items:
        if id(item) in drop_images:
            continue
        if id(item) in lean_choices:
            item = {**item, "content": [{"type": "output_text",
                                         "text": lean_choices[id(item)]}]}
        elif item.get("type") == "function_call_output" and item.get("call_id") in lean_calls:
            item = {**item, "output": lean_calls[item["call_id"]]}
        out.append(item)
    return out


def _schema_field_order(tool_schema: Mapping[str, Any]) -> list[str]:
    """The tool schema's own field order: what the prompt and the evidence summary both use."""
    params = tool_schema.get("parameters") or {}
    props = params.get("properties") or {}
    rationale = set(agent_mod.RATIONALE_FIELDS)
    return [k for k in props if k not in rationale]


@dataclass
class TurnResult:
    call_id: str
    action: dict[str, Any]
    candidate: Candidate
    rejects: int
    rationale: dict[str, Any]


def request_action(
    *,
    client,
    input_items: list[dict[str, Any]],
    tools: list[dict[str, Any]],
    adapter,
    instance_id: str,
    observed: set[str],
    events: EventLog,
    turn: int,
    history: Sequence[str] = (),
    selected: Sequence[str] = (),
    n_candidates: int | None = None,
    field_order: Sequence[str] = (),
    retry_limit: int = MAX_REJECTS_PER_TURN,
    require_rationale: bool = True,
    strip_reasoning: bool = False,
    payload_transform=None,
    payload_audit=None,
) -> TurnResult:
    """Ask for one legal unseen action. Rejections never consume budget."""
    rejects = 0
    while True:
        # Where the transcript stood before this attempt, so a rejected attempt can be rolled
        # back out of it. See the rejection branch below for why that matters.
        mark = len(input_items)
        payload = payload_transform(input_items) if payload_transform else input_items
        if payload_audit is not None:
            payload_audit(turn, rejects, payload)
        # Provider-neutral: only a client that DEFINES note_observed uses this (the Anthropic
        # RL remaining-candidate enum). OpenAI and xAI clients have no such method -> untouched.
        note = getattr(client, "note_observed", None)
        if callable(note):
            note(frozenset(observed))
        response = client.create(input_items=payload, tools=tools)
        try:
            call_id, action, assistant_text = agent_mod.extract_tool_call(response)
        except ValueError as exc:
            # The model replied without calling the tool. That is a malformed action, not an
            # episode-ending error: re-ask, consuming a retry but never the experiment budget.
            rejects += 1
            events.emit("action_rejected", turn=turn, submitted=None,
                        reason=f"no_tool_call: {exc}", rejects=rejects)
            if rejects >= retry_limit:
                raise AgentActionFailure(
                    f"turn {turn}: {rejects} rejected actions (last: no tool call)"
                ) from exc
            for item in response.get("output") or []:
                if not strip_reasoning:
                    input_items.append(agent_mod.as_input_item(item))
            input_items.append({
                "type": "message", "role": "user",
                "content": [{"type": "input_text", "text":
                             "You did not call the run_experiment tool. Every response must be a "
                             "run_experiment tool call selecting one configuration."}],
            })
            continue
        # DIAGNOSTIC ONLY: in strip mode no part of the model's raw output is replayed -- not the
        # encrypted reasoning and not the function_call it is paired with, because the Responses
        # API refuses the latter without the former. The caller records the turn as plain
        # messages instead. Default False = frozen behaviour, which replays everything.
        if not strip_reasoning:
            for item in response.get("output") or []:
                input_items.append(agent_mod.as_input_item(item))
        events.emit(
            "model_turn",
            turn=turn,
            usage=agent_mod.usage_from_response(response),
            assistant_text=assistant_text,
            rejects_so_far=rejects,
        )

        reason = None
        candidate = None
        prior = None
        rationale: dict[str, Any] = {}
        selection, metadata = agent_mod.split_action(action)
        try:
            # Reported rationale is action metadata, validated in shared code so that candidate
            # resolution stays exactly as it was for every world.
            # DIAGNOSTIC ONLY: require_rationale=False drops the metadata requirement entirely.
            rationale = (
                agent_mod.validate_rationale(metadata, turn=turn) if require_rationale else {}
            )
        except agent_mod.RationaleError as exc:
            reason = f"rationale: {exc}"
        else:
            try:
                candidate = adapter.resolve_action(instance_id, selection)
            except AdapterError as exc:
                reason = f"illegal: {exc}"
            else:
                if candidate.candidate_id in observed:
                    reason = "duplicate"
                    prior = (
                        list(selected).index(candidate.candidate_id) + 1
                        if candidate.candidate_id in set(selected) else None
                    )

        if reason is None:
            assert candidate is not None
            return TurnResult(
                call_id=call_id, action=dict(action), candidate=candidate,
                rejects=rejects, rationale=rationale,
            )

        rejects += 1
        events.emit("action_rejected", turn=turn, submitted=dict(action), reason=reason, rejects=rejects)
        if rejects >= retry_limit:
            raise AgentActionFailure(
                f"turn {turn}: {rejects} rejected actions (last: {reason})"
            )
        if reason == "duplicate":
            where = f" (experiment {prior})" if prior else ""
            remaining = f"{n_candidates - len(history)} of the {n_candidates} " if n_candidates else ""
            message = (
                f"You have already run this experiment{where}: {_describe(action)}. It was NOT "
                "run again and it did NOT count against your budget.\n\n"
                "Please choose a DIFFERENT experiment from the search space listed in your "
                f"instructions. {remaining}configurations in that space are still unrun. Your next "
                "tool call must differ from every experiment in the log below by at least one "
                "field.\n\n" + history_block(history).rstrip()
            )
        elif reason.startswith("rationale: "):
            message = f"Invalid action metadata: {reason[len('rationale: '):]}"
        else:
            message = (
                "This configuration is not in the allowed search space. "
                "Choose a legal configuration."
            )
        # Roll the rejected attempt -- its reasoning item AND its function_call -- back out of
        # the transcript, and deliver the rejection as a plain user message instead.
        #
        # Responses-API output carries a `reasoning` item with `encrypted_content`; replaying it
        # after a rejected action hands the model back the reasoning that chose that action, so
        # it tends to choose it again.
        #
        # Only REJECTED attempts are rolled back. An accepted action keeps its reasoning and
        # function_call, so the episode's own continuity is untouched, and this is identical in
        # every condition.
        del input_items[mark:]
        input_items.append({
            "type": "message",
            "role": "user",
            "content": [{"type": "input_text", "text": message}],
        })


# --------------------------------------------------------------------------------------
# Shared prefix + fork
# --------------------------------------------------------------------------------------


def run_replicate(
    *,
    world_id: str,
    worlds: Mapping[str, Any],
    adapter,
    client,
    conditions: Sequence[str] | None = None,
    branches: Sequence[Branch] | None = None,
    out_dir: Path,
    protocol: Mapping[str, Any],
    render_spec: Mapping[str, Any],
    prompt_template: str,
    start_candidate: str | None = None,
    stored_x0: str | Path | None = None,
    resume: bool = False,
    evidence_density: str = "native",
    history_window: Any = "all",
    replicate: str,
    model: str,
    turns: int | None = None,
) -> dict[str, Any]:
    out_dir = Path(out_dir)
    # BRANCH-LEVEL RESUME. A block interrupted after its x0 was drawn keeps that x0 and every
    # branch that reached a terminal result; only branches cut off mid-flight run again. Without
    # this a restart re-bought every finished branch AND drew a new x0 for the block.
    _own_prefix = out_dir / "shared_prefix"
    resuming = bool(resume and (_own_prefix / "prefix_state.json").is_file()
                    and (_own_prefix / "action.json").is_file())
    if out_dir.exists() and not resuming:
        raise EpisodeError(f"refusing to overwrite existing eval dir: {out_dir}")

    if branches is None:
        if conditions is None:
            raise EpisodeError("pass either branches or conditions")
        branches = [Branch("controlled", c) for c in conditions]
    # Budget visibility is DELIBERATELY absent: it is no longer a block field (one x0 anchors
    # both modes), so seeding on it would split one block's ordering into two.
    block_key = "|".join(str(x) for x in (world_id, start_candidate, model))
    branches = branch_order(list(branches), replicate, block_key)

    cfg = worlds["worlds"][world_id]
    spec = adapter.instances()[0]
    # K is the POST-TREATMENT budget. x0 sits outside it.
    k_post = int(turns if turns is not None else protocol["budget"]["total_experiments"])
    budget_mode = str((protocol.get("budget") or {}).get("visibility", "known"))
    instance_id = world_id

    search_space = adapter.search_space_prompt(instance_id)
    # The pre-treatment prompt states no horizon at all: {{BUDGET}} is absent from the v2
    # template, so x0 cannot be conditioned on K.
    prompt = resolve_prompt(
        prompt_template,
        world=cfg["task"],
        objective=objective_sentence(cfg),
        budget=k_post,
        search_space=search_space,
    )
    # Structural guard: a template with no {{BUDGET}} placeholder cannot have the horizon
    # substituted into it. Deliberately not a numeric scan of the rendered prompt -- "3-4
    # sentence rationale" would false-positive on K=3.
    if "{{BUDGET}}" in prompt_template:
        raise EpisodeError(
            "pre-treatment prompt must not carry {{BUDGET}}: x0 is chosen before K is revealed. "
            "Use prompts/sequential_hpo_v2_pretreatment.txt"
        )
    interface = action_interface_for(protocol, world_id)
    order_seed = replicate_index(replicate)
    tools = tools_for_turn(
        adapter, instance_id, set(), interface=interface, order_seed=order_seed
    )
    tool_schema = tools[0]
    # Display order for the already-run log always comes from the factorized schema, which is
    # the order the prompt lists the search space in -- regardless of the tool interface.
    field_order = _schema_field_order(
        agent_mod.with_rationale_fields(adapter.action_schema(instance_id))
    )

    prefix_dir = out_dir / "shared_prefix"
    if resuming:
        # The block's OWN prefix, replayed in place. Byte-identical to the live path by the same
        # argument as a stored x0 (certified against Sol's recorded turn-2 digest), and guarded
        # the same way: the prompt this call would send must be the prompt that drew the x0.
        _st = json.loads((prefix_dir / "prefix_state.json").read_text())
        _ac = json.loads((prefix_dir / "action.json").read_text())
        if _st.get("prompt_sha256") != sha256_text(prompt):
            raise EpisodeError(
                f"cannot resume {out_dir}: its x0 was drawn under a different pre-treatment "
                f"prompt ({_st.get('prompt_sha256')} != {sha256_text(prompt)})")
        input_items = copy.deepcopy(_st["input_items"])
        first = TurnResult(
            call_id=_st["call_id"], action=_ac["action"],
            candidate=adapter.candidate(instance_id, _ac["candidate_id"]),
            rejects=0, rationale=_ac.get("rationale") or {},
        )
    if not resuming:
        out_dir.mkdir(parents=True)
        prefix_dir = out_dir / "shared_prefix"
        prefix_dir.mkdir()
        (prefix_dir / "resolved_prompt.txt").write_text(prompt)

        # ---- shared prefix: ONE model call produces experiment 1 --------------------------
        prefix_events = EventLog(prefix_dir / "events.jsonl")
        prefix_events.emit(
            "episode_start", world_id=world_id, replicate=replicate, model=model, K=k_post, k_post=k_post, budget_mode=budget_mode,
            branch_execution_order=[b.name for b in branches], n_candidates=spec.n_candidates,
        )
        input_items: list[dict[str, Any]] = [
            {"type": "message", "role": "user", "content": [{"type": "input_text", "text": prompt}]}
        ]
        try:
            if stored_x0 is not None:
                # STORED x0: replay a pre-treatment state produced by an EARLIER run, so new
                # branches are anchored on the same experiment as an already-published episode.
                #
                # This exists for exactly one purpose: extending a frozen run with a budget mode it
                # did not include, while keeping known-vs-hidden matched on x0. Approximating the
                # prefix is NOT an option -- a reconstructed textual stand-in is a different
                # context, so the contrast would no longer be matched on anything. Either the
                # literal bytes replay, or the arm must be re-run fresh; there is no middle setting.
                #
                # The replayed state carries the provider's own assistant items, INCLUDING the
                # encrypted reasoning blob. Replaying those bytes is the whole point: dropping them
                # would make budget mode covary with whether the model could see its own
                # pre-treatment reasoning.
                if start_candidate is not None:
                    raise EpisodeError(
                        "stored_x0 and start_candidate are mutually exclusive: a fixed start is "
                        "already identical by construction and needs no replay")
                src = Path(stored_x0)
                st = json.loads((src / "prefix_state.json").read_text())
                ac = json.loads((src / "action.json").read_text())
                # The replay is only valid if THIS call would have asked the identical question.
                # Guard on the prompt digest the source recorded, not on a re-derived one.
                if st.get("prompt_sha256") != sha256_text(prompt):
                    raise EpisodeError(
                        f"stored x0 at {src} was drawn under a different pre-treatment prompt "
                        f"({st.get('prompt_sha256')} != {sha256_text(prompt)}); it cannot anchor "
                        f"this episode")
                first_item = (st.get("input_items") or [None])[0]
                if (not isinstance(first_item, Mapping)
                        or first_item.get("role") != "user"
                        or first_item.get("content", [{}])[0].get("text") != prompt):
                    raise EpisodeError(f"stored x0 at {src}: replayed prompt item does not match")
                cand = adapter.candidate(instance_id, ac["candidate_id"])
                input_items[:] = copy.deepcopy(st["input_items"])
                first = TurnResult(
                    call_id=st["call_id"], action=ac["action"],
                    candidate=cand, rejects=0, rationale=ac.get("rationale") or {},
                )
                prefix_events.emit(
                    "experiment_selected", turn=1, candidate_id=cand.candidate_id,
                    pre_treatment=True, config=[list(pp) for pp in cand.config],
                    start_mode="stored", stored_x0_source=str(src),
                    stored_x0_prefix_sha256=sha256_file(src / "prefix_state.json"))
            elif start_candidate is not None:
                # FIXED START: x0 is supplied by the start-pool rule, so no model call is made and
                # no rationale is fabricated for a choice the agent did not make.
                cand = adapter.candidate(instance_id, start_candidate)
                first = TurnResult(
                    call_id="x0_fixed",
                    action={k: v for k, v in cand.config},
                    candidate=cand, rejects=0, rationale={},
                )
                prefix_events.emit("experiment_selected", turn=1,
                                   candidate_id=cand.candidate_id, pre_treatment=True,
                                   config=[list(pp) for pp in cand.config], start_mode="fixed")
            else:
                first = request_action(
                    client=client, input_items=input_items, tools=tools, adapter=adapter,
                    instance_id=instance_id, observed=set(), events=prefix_events, turn=1,
                    retry_limit=max_retries(protocol),
                )
        except AgentActionFailure as exc:
            prefix_events.emit("episode_end", status="agent_action_failure", detail=str(exc))
            prefix_events.close()
            raise

        prefix_events.emit(
            "experiment_selected", turn=1, candidate_id=first.candidate.candidate_id,
            config=[list(p) for p in first.candidate.config], pre_treatment=True,
            **first.rationale,
        )
        _write_json(prefix_dir / "action.json", {
            "call_id": first.call_id,
            "action": first.action,
            "candidate_id": first.candidate.candidate_id,
            "config": [list(p) for p in first.candidate.config],
            # Generated once, before the fork: every branch inherits these bytes literally.
            "rationale": first.rationale,
        })
        # The literal pre-treatment state every branch forks from.
        _write_json(prefix_dir / "prefix_state.json", {
            "input_items": input_items,
            "call_id": first.call_id,
            "prompt_sha256": sha256_text(prompt),
        })
        prefix_events.emit("episode_end", status="completed", turns=1)
        prefix_events.close()

    # The private oracle is loaded here, by the scorer, and only after evidence has been
    # rendered. No adapter ever sees it.
    oracle = _load_oracle(cfg, spec)

    # ---- fork -------------------------------------------------------------------------
    # Every branch deep-copies the identical pre-treatment state, so experiment 1 is shared
    # across BOTH experimental factors (regime and representation).
    results: dict[str, Any] = {}
    reused: list[str] = []
    set_aside: list[str] = []
    for branch in branches:
        if resuming and (out_dir / branch.name).exists():
            done = out_dir / branch.name / "result.json"
            if done.is_file():
                # ANY terminal status is kept -- including agent_action_failure. Re-running only
                # the failures would resample them until they succeed, which biases the outcome;
                # a failed branch instead fails block verification loudly, as it always has.
                results[branch.name] = json.loads(done.read_text())
                reused.append(branch.name)
                continue
            # Cut off mid-flight (job killed, transport exhausted): no terminal result exists,
            # so nothing scientific was decided. Moved aside, never deleted, then re-run.
            aside = out_dir / "_interrupted" / (
                f"{branch.name}.{time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())}")
            aside.parent.mkdir(exist_ok=True)
            (out_dir / branch.name).rename(aside)
            set_aside.append(branch.name)
        # Per-branch K / history / density. Everything before this point -- the prompt, the
        # pre-treatment call, x0, its result and its canonical evidence -- is shared, so budget,
        # history and density all vary strictly DOWNSTREAM of one anchor.
        b_k, b_hist, b_dens, b_budget = branch.resolved(
            k_post=k_post, history_window=history_window,
            evidence_density=evidence_density, budget_mode=budget_mode,
        )
        results[branch.name] = _run_branch(
            condition=branch.condition,
            regime=branch.regime,
            branch_dir=out_dir / branch.name,
            prefix_items=copy.deepcopy(input_items),
            first=first,
            adapter=adapter,
            instance_id=instance_id,
            client=client,
            tools=tools,
            prompt=prompt,
            K=b_k,
            render_spec=render_spec,
            oracle=oracle,
            n_candidates=spec.n_candidates,
            field_order=field_order,
            retry_limit=max_retries(protocol),
            action_interface=interface,
            order_seed=order_seed,
            budget_mode=b_budget,
            evidence_density=b_dens,
            history_window=b_hist,
            synthetic_first=start_candidate is not None,
        )

    manifest = {
        "protocol": protocol["protocol"],
        "protocol_sha256": sha256_file(REPO / "protocols" / "sequential_hpo_v1.yaml"),
        "worlds_sha256": sha256_file(REPO / "protocols" / "worlds_v1.yaml"),
        "render_spec_sha256": sha256_file(REPO / "protocols" / "render_v1.yaml"),
        "render_spec_status": render_spec.get("status"),
        "vision_renderer_version": render_spec.get("vision_renderer_version"),
        "text_renderer_version": render_spec.get("text_renderer_version"),
        "axis_policy": (render_spec.get("axis_policy") or {}).get(world_id, "fixed"),
        "run_class": (protocol.get("confirmatory_matrix") or {}).get("run_class", "development"),
        "prompt_version": PROMPT_VERSION,
        "prompt_sha256": sha256_text(prompt_template),
        "scoring_version": SCORING_VERSION,
        "provider_transport": getattr(client, "transport", "scripted"),
        "provider_base_url": getattr(client, "base_url", None),
        "resolved_prompt_sha256": sha256_text(prompt),
        "tool_schema_sha256": sha256_text(
            canonical_bytes(tool_schema).decode("ascii")
        ),
        "action_schema_version": agent_mod.ACTION_SCHEMA_VERSION,
        "action_interface": interface,
        "enum_order_seed": order_seed,
        "enum_version": getattr(adapter, "ENUM_VERSION", None),
        "world_id": world_id,
        "domain": cfg["domain"],
        "replicate": replicate,
        "replicate_index": replicate_index(replicate),
        "model": model,
        # These are the CALL-LEVEL DEFAULTS, and in a block they are not what any branch ran:
        # `run_block` passes turns=15 / native / all and every branch then overrides them from
        # its own name. Reporting the defaults at the top level meant a block whose branches ran
        # K=3 at {low,native} x {1,all} described itself as K=15 native all, and any downstream
        # script reading the top level would mislabel every branch in it. They are kept, renamed
        # to say what they are, and the AUTHORITATIVE per-branch values are `branch_plan` --
        # which is now also summarised here so the mislabelling cannot recur by omission.
        "call_level_defaults": {"k_post": k_post,
                                "evidence_density": evidence_density,
                                "history_window": normalize_history_window(history_window)},
        "branch_k_post": sorted({b.resolved(k_post=k_post, history_window=history_window,
                                            evidence_density=evidence_density)[0]
                                 for b in branches}),
        "branch_history_windows": sorted(
            {str(b.resolved(k_post=k_post, history_window=history_window,
                            evidence_density=evidence_density)[1]) for b in branches}),
        "branch_evidence_densities": sorted(
            {str(b.resolved(k_post=k_post, history_window=history_window,
                            evidence_density=evidence_density)[2]) for b in branches}),
        # A block may now legitimately mix budget modes, so the top-level `budget_mode` below
        # is the call-level DEFAULT, not a description of every branch. This is authoritative.
        "branch_budget_modes": sorted(
            {str(b.resolved(k_post=k_post, history_window=history_window,
                            evidence_density=evidence_density,
                            budget_mode=budget_mode)[3]) for b in branches}),
        "K": k_post,
        "k_post": k_post,
        "total_experiments_per_episode": k_post + 1,
        "budget_mode": budget_mode,          # call-level default; see branch_budget_modes

        "x0_counts_toward_K": False,
        "start_mode": "fixed" if start_candidate else "prior",
        "start_candidate": start_candidate,
        "evidence_density": evidence_density,
        "history_window": normalize_history_window(history_window),
        "prompt_version_pretreatment": PRETREATMENT_PROMPT_VERSION,
        "conditions": sorted({b.condition for b in branches}),
        "evidence_regimes": sorted({b.regime for b in branches if b.condition != "endpoint"}),
        "evidence_policy_version": "sequential_hpo_v1.evidence_regimes.v1",
        "evidence_contract_version": EVIDENCE_CONTRACT_VERSION,
        "branch_execution_order": [b.name for b in branches],
        "branch_plan": [
            {"name": b.name, "condition": b.condition, "regime": b.regime,
             "k_post": b.resolved(k_post=k_post, history_window=history_window,
                                  evidence_density=evidence_density)[0],
             "history_window": b.resolved(k_post=k_post, history_window=history_window,
                                          evidence_density=evidence_density)[1],
             "evidence_density": b.resolved(k_post=k_post, history_window=history_window,
                                            evidence_density=evidence_density)[2],
             "budget_mode": b.resolved(k_post=k_post, history_window=history_window,
                                       evidence_density=evidence_density,
                                       budget_mode=budget_mode)[3]}
            for b in branches
        ],
        "shared_x0_scope": "block",
        # Branch-level resume provenance: which branches this invocation re-used from an earlier
        # one, and which interrupted branches it set aside and re-ran.
        "resumed": resuming,
        "resumed_branches_reused": reused,
        "resumed_branches_rerun": set_aside,
        # A replayed x0 is not a drawn one. Recorded so no downstream analysis can treat a
        # stored-prefix episode as an independent draw.
        "x0_source": ("stored" if stored_x0 is not None
                      else "fixed" if start_candidate else "model"),
        "stored_x0_source": str(stored_x0) if stored_x0 is not None else None,
        "stored_x0_prefix_sha256": (
            sha256_file(Path(stored_x0) / "prefix_state.json") if stored_x0 is not None
            else None),
        # Every shape now goes through the same balanced scheme, so the rule is one string.
        # It previously reported `four_branch_schedule[...]` for shapes that never touched that
        # schedule -- a false provenance record in the manifest of every such block.
        "branch_order_rule": "balanced_pairs_seeded_on_block_identity",
        "native_differs_from_controlled": _native_differs(adapter),
        "shared_prefix_sha256": sha256_file(prefix_dir / "prefix_state.json"),
        "n_candidates": spec.n_candidates,
        "objective": {"key": spec.objective_key, "direction": spec.direction},
        "bank_fingerprint": spec.bank_fingerprint,
        "oracle_sha256": sha256_file(REPO / cfg["oracle"]),
        "generation": {
            "tool_choice": "required",
            "temperature": "provider default",
            "max_output_tokens": "provider default",
            "max_api_attempts": agent_mod.MAX_API_ATTEMPTS,
            "request_timeout_s": agent_mod.REQUEST_TIMEOUT_S,
            "retryable_status": sorted(agent_mod.RETRYABLE_STATUS),
        },
        "shared_first_action": {
            "candidate_id": first.candidate.candidate_id,
            "config": [list(p) for p in first.candidate.config],
        },
        "runtime": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "repo_git_sha": _git_sha(),
            "packages": _package_versions(),
        },
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    _write_json(out_dir / "manifest.json", manifest)
    return {"manifest": manifest, "branches": results}


def _native_differs(adapter) -> bool | None:
    fn = getattr(adapter, "native_differs_from_controlled", None)
    return None if fn is None else bool(fn())


def _run_branch(
    *,
    condition: str,
    regime: str,
    branch_dir: Path,
    prefix_items: list[dict[str, Any]],
    first: TurnResult,
    adapter,
    instance_id: str,
    client,
    tools: list[dict[str, Any]],
    prompt: str,
    K: int,
    render_spec: Mapping[str, Any],
    oracle: Mapping[str, Any] | None = None,
    n_candidates: int | None = None,
    field_order: Sequence[str] = (),
    retry_limit: int = MAX_REJECTS_PER_TURN,
    require_rationale: bool = True,
    strip_reasoning: bool = False,
    action_interface: str = "factorized",
    order_seed: int | str = 0,
    budget_mode: str = "known",
    evidence_density: str = "native",
    history_window: Any = "all",
    synthetic_first: bool = False,
) -> dict[str, Any]:
    # K counts POST-TREATMENT decisions. x0 is turn 1 and is pre-treatment, so an episode holds
    # K + 1 experiments in total.
    k_post = K
    total_turns = k_post + 1
    branch_dir.mkdir(parents=True)
    (branch_dir / "resolved_prompt.txt").write_text(prompt)
    evidence_dir = branch_dir / "evidence"
    events = EventLog(branch_dir / "events.jsonl")
    events.emit("episode_start", condition=condition, evidence_regime=regime,
                k_post=k_post, total_turns=total_turns, budget_mode=budget_mode)

    payload_log = branch_dir / "outgoing_payload.jsonl"

    def _payload_audit(turn: int, attempt: int, payload) -> None:
        """Size and digest of the payload as actually sent, after the history window."""
        blob = json.dumps(payload, sort_keys=True, default=str)
        with payload_log.open("a") as fh:
            fh.write(json.dumps({
                "turn": turn, "attempt": attempt, "n_items": len(payload),
                "chars": len(blob),
                "sha256": hashlib.sha256(blob.encode("utf-8")).hexdigest(),
            }) + "\n")

    items = prefix_items
    selected: list[str] = []
    observed: set[str] = set()
    # Restated to the agent every turn, identically in every condition. See history_block().
    history_rows: list[str] = []
    # One slot per delivered experiment, used to rewrite out-of-window turns at request time.
    evidence_slots: list[dict[str, Any]] = []
    window = normalize_history_window(history_window)
    rationales: list[dict[str, Any]] = []
    status = "completed"

    turn = 1
    call_id = first.call_id
    candidate = first.candidate
    action = first.action
    rationale = first.rationale
    try:
        while True:
            # Deliver evidence for the accepted action of this turn.
            ev = adapter.load_evidence(instance_id, candidate, regime)
            assert_regime_policy(ev)
            # Density is applied to the CANONICAL object, before any renderer sees it, so every
            # condition in this branch is guaranteed the identical reduced points.
            ev, density_record = apply_density(ev, evidence_density)
            stem = evidence_dir / f"exp_{turn:02d}" / condition
            _write_json(stem.parent / "canonical.json", ev.payload())

            # Record the selection BEFORE rendering. The log shown alongside experiment t's
            # evidence is the log the agent consults when choosing experiment t+1, so it must
            # already include experiment t.
            selected.append(candidate.candidate_id)
            observed.add(candidate.candidate_id)
            history_rows.append(_describe(action, field_order))

            reply = render(
                condition, ev, stem, render_spec,
                experiment_number=turn, history=list(history_rows),
            )
            _write_json(
                stem.parent / "render_manifest.json",
                render_manifest(ev, condition, render_spec, reply.get("png_sha256")),
            )
            # Persist the LITERAL text the model receives for this turn, in every condition.
            # `reply["paths"]` lists only the artifacts the renderer wrote, and for `vision`
            # that is the PNG alone -- so the accompanying text (experiment number,
            # configuration, own-action log, and for RL the held-out sentence) was previously
            # unrecoverable from the archive. A payload audit that cannot see what Vision was
            # actually told is not an audit, so it is written explicitly here.
            (stem.parent / "payload_text.txt").write_text(reply["text"])
            rationales.append({"turn": turn, "candidate_id": candidate.candidate_id, **rationale})
            events.emit(
                "experiment_selected", turn=turn, candidate_id=candidate.candidate_id,
                config=[list(p) for p in candidate.config], pre_treatment=(turn == 1),
                **rationale,
            )
            events.emit(
                "evidence_delivered", turn=turn, condition=condition, evidence_regime=regime,
                canonical_sha256=ev.sha256(), artifacts=reply["paths"], **density_record,
            )
            before = len(items)
            if synthetic_first and turn == 1:
                agent_mod.append_choice_and_evidence(
                    items,
                    choice_text=(
                        "An initial experiment has already been run for you; you did not choose "
                        f"it. Experiment 1: {_describe(action, field_order)}"
                    ),
                    text=reply["text"], image_path=reply["image_path"],
                )
            elif strip_reasoning:
                agent_mod.append_choice_and_evidence(
                    items,
                    choice_text=f"Experiment {turn}: {_describe(action, field_order)}",
                    text=reply["text"], image_path=reply["image_path"],
                )
            else:
                agent_mod.append_tool_result(
                    items, call_id=call_id, text=reply["text"], image_path=reply["image_path"]
                )
            added = items[before:]
            image_item = next(
                (it for it in added if it.get("type") == "message"
                 and any(c.get("type") == "input_image" for c in it.get("content") or [])),
                None,
            )
            # Track the assistant "choice" item BY IDENTITY. Writing a private key onto the
            # item leaks it into the request payload, and the API rejects unknown parameters
            # ("Unknown parameter: input[N]._evidence_call_id").
            choice_item = next(
                (it for it in added
                 if it.get("type") == "message" and it.get("role") == "assistant"),
                None,
            )
            evidence_slots.append({
                "call_id": call_id,
                "lean_text": lean_summary(ev, turn),
                "image_item": image_item,
                "choice_item": choice_item,
            })

            if turn == 1:
                # Post-treatment phase begins here: x0's evidence has been rendered, so the
                # horizon can no longer influence which x0 was chosen.
                reveal = budget_reveal(budget_mode, k_post)
                items.append({"type": "message", "role": "user",
                              "content": [{"type": "input_text", "text": reveal}]})
                events.emit("budget_revealed", turn=turn, budget_mode=budget_mode,
                            k_post=(k_post if budget_mode == "known" else None))

            if turn >= total_turns:
                break
            turn += 1
            if action_interface == "remaining_enum":
                # The tool now offers exactly the configurations this branch has not run.
                tools = tools_for_turn(
                    adapter, instance_id, observed,
                    interface=action_interface, require_rationale=require_rationale,
                    order_seed=order_seed,
                )
            # Record what was ACTUALLY SENT, not what was rendered.
            #
            # `evidence/exp_NN/payload_text.txt` is the per-experiment RENDER: it is written
            # before the history window is applied and it is not the outgoing payload. Auditing
            # the history factor from it is impossible -- and reading it as if it were the
            # payload is how a reader would conclude the window binds when it does not. The
            # window is applied inside `request_action`, so the size and digest of the real
            # outgoing payload are captured there and appended here.
            # Text is not stored: at H=all the payload restates the whole transcript every turn,
            # which would be several hundred MB across the production matrix for no extra
            # auditing power that a length and a digest do not already give.
            # THE HISTORY WINDOW IS APPLIED HERE, and only here. `apply_history_window` returns a
            # rewritten COPY of the outgoing payload; `items` (the accumulated transcript) is
            # never mutated, so the model's own appends keep landing on the real transcript.
            accepted = request_action(
                client=client, input_items=items, tools=tools, adapter=adapter,
                instance_id=instance_id, observed=observed, events=events, turn=turn,
                history=list(history_rows), selected=list(selected),
                n_candidates=n_candidates, field_order=field_order,
                retry_limit=retry_limit, require_rationale=require_rationale,
                strip_reasoning=strip_reasoning,
                payload_transform=(
                    None if window == "all"
                    else lambda payload: apply_history_window(payload, evidence_slots, window)
                ),
                payload_audit=_payload_audit,
            )
            call_id, candidate, rationale, action = (
                accepted.call_id, accepted.candidate, accepted.rationale, accepted.action
            )
    except AgentActionFailure as exc:
        status = "agent_action_failure"
        events.emit("episode_end", status=status, detail=str(exc), turns=len(selected))
    else:
        events.emit("episode_end", status=status, turns=len(selected))
    finally:
        events.close()

    rejects = _count_rejects(branch_dir / "events.jsonl")
    branch_result = {
        "status": status,
        "condition": condition,
        "evidence_regime": regime,
        "evidence_density": evidence_density,
        "history_window": window,
        "K": k_post,
        "k_post": k_post,
        "total_turns": total_turns,
        "budget_mode": budget_mode,
        "turns_completed": len(selected),
        "post_treatment_turns_completed": max(0, len(selected) - 1),
        "selected_candidate_ids": selected,
        # Self-reported justifications. Logged for behavioural analysis only: they never reach
        # the evidence, the scorer or the oracle.
        "reported_rationales": rationales,
        "duplicate_action_count": rejects["duplicate"],
        "invalid_action_count": rejects["illegal"],
        "rationale_rejected_count": rejects["rationale"],
        # How often the "you already ran this, choose another" prompt had to fire.
        "turns_with_duplicate": rejects["turns_with_duplicate"],
        "turns_with_any_reject": rejects["turns_with_any_reject"],
        "max_rejects_in_one_turn": rejects["max_rejects_in_one_turn"],
        "rejects_by_turn": rejects["rejects_by_turn"],
        "max_rejects_per_turn_limit": retry_limit,
        "action_interface": action_interface,
        "api_token_totals": _token_totals(branch_dir / "events.jsonl"),
    }
    if oracle is not None and selected:
        branch_result["scoring"] = score_selection(oracle, selected)
    _write_json(branch_dir / "result.json", branch_result)
    return branch_result


def _load_oracle(cfg: Mapping[str, Any], spec) -> dict[str, Any]:
    path = REPO / cfg["oracle"]
    if not path.is_file():
        raise EpisodeError(
            f"missing private oracle {path}; run "
            f"`python -m scripts.make_oracle --world {spec.world_id}`"
        )
    oracle = json.loads(path.read_text())
    if oracle["bank_fingerprint"] != spec.bank_fingerprint:
        raise EpisodeError(
            f"oracle bank fingerprint {oracle['bank_fingerprint']} != bank "
            f"{spec.bank_fingerprint}; regenerate the oracle"
        )
    if oracle["direction"] != spec.direction:
        raise EpisodeError("oracle direction != adapter direction")
    return oracle


def score_selection(oracle: Mapping[str, Any], selected: Sequence[str]) -> dict[str, Any]:
    """Private per-episode metrics. Written to result.json, never shown to the agent."""
    from evals.scoring import summarize_episode

    scores = {row["candidate_id"]: float(row["score"]) for row in oracle["ranking"]}
    return summarize_episode(
        selected, scores, maximize=(oracle["direction"] == "maximize")
    )


def _count_rejects(events_path: Path) -> dict[str, int]:
    """Reject accounting. A rejected action never runs and never spends budget, so how often the
    agent had to be re-prompted is itself a reported behavioural measure, not an error log."""
    out = {"duplicate": 0, "illegal": 0, "rationale": 0}
    per_turn: dict[int, int] = {}
    dup_turns: set[int] = set()
    for line in events_path.read_text().splitlines():
        row = json.loads(line)
        if row.get("event") != "action_rejected":
            continue
        reason = str(row.get("reason") or "")
        turn = int(row.get("turn") or 0)
        per_turn[turn] = per_turn.get(turn, 0) + 1
        if reason == "duplicate":
            out["duplicate"] += 1
            dup_turns.add(turn)
        elif reason.startswith("rationale: "):
            out["rationale"] += 1
        else:
            out["illegal"] += 1
    out["turns_with_any_reject"] = len(per_turn)
    out["turns_with_duplicate"] = len(dup_turns)
    out["max_rejects_in_one_turn"] = max(per_turn.values(), default=0)
    out["rejects_by_turn"] = {str(k): v for k, v in sorted(per_turn.items())}
    return out


def _token_totals(events_path: Path) -> dict[str, int]:
    """Sum every usage key the provider reported.

    Deliberately key-agnostic: hardcoding the three obvious fields silently dropped
    `cached_input_tokens`, which is the one that determines real cost for this workload.
    """
    totals: dict[str, int] = {"input_tokens": 0, "output_tokens": 0, "total_tokens": 0,
                              "cached_input_tokens": 0}
    for line in events_path.read_text().splitlines():
        usage = (json.loads(line).get("usage") or {})
        for k, v in usage.items():
            totals[k] = totals.get(k, 0) + int(v or 0)
    return totals


def _package_versions() -> dict[str, str]:
    from importlib.metadata import PackageNotFoundError, version

    out: dict[str, str] = {}
    for name in ("openai", "matplotlib", "numpy", "PyYAML"):
        try:
            out[name] = version(name)
        except PackageNotFoundError:
            out[name] = "absent"
    return out


def _git_sha() -> str | None:
    try:
        return subprocess.check_output(
            ["git", "-C", str(REPO), "rev-parse", "HEAD"], text=True
        ).strip()
    except Exception:
        return None


# --------------------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------------------


def parse_branches(text: str) -> list[Branch]:
    """Parse branch specs into Branch objects.

    Accepts the plain form (`controlled_text`, `endpoint`) and the qualified form used by a
    prior-start block, where downstream settings ride on the name:
    `controlled_text__K5__h1__dlow`.
    """
    out: list[Branch] = []
    for raw in (t.strip() for t in text.split(",")):
        if not raw:
            continue
        k = hist = dens = bmode = None
        if "__" in raw:
            raw, *quals = raw.split("__")
            for q in quals:
                if q.startswith("K"):
                    k = int(q[1:])
                elif q.startswith("h"):
                    hist = "all" if q[1:] == "all" else int(q[1:])
                elif q.startswith("d"):
                    dens = q[1:]
                elif q.startswith("b"):
                    bmode = q[1:]
                    if bmode not in ("known", "hidden"):
                        raise EpisodeError(f"unknown budget mode qualifier: {q}")
                else:
                    raise EpisodeError(f"unknown branch qualifier: {q}")
        if raw == "endpoint":
            out.append(Branch("controlled", "endpoint", k, hist, dens, bmode))
            continue
        # Match the CONDITION suffix explicitly: rpartition("_") would split
        # "controlled_text_vision" into regime="controlled_text".
        for cond in ("text_vision", "text", "vision"):
            if raw.endswith("_" + cond):
                regime = raw[: -len(cond) - 1]
                if regime not in ("controlled", "native"):
                    raise EpisodeError(f"unknown branch: {raw}")
                out.append(Branch(regime, cond, k, hist, dens, bmode))
                break
        else:
            raise EpisodeError(f"unknown branch: {raw}")
    if not out:
        raise EpisodeError("no branches requested")
    return out


def load_protocol(protocol_dir: Path) -> dict[str, Any]:
    with (Path(protocol_dir) / "sequential_hpo_v1.yaml").open() as fh:
        return yaml.safe_load(fh)


def load_render_spec(protocol_dir: Path) -> dict[str, Any]:
    with (Path(protocol_dir) / "render_v1.yaml").open() as fh:
        return yaml.safe_load(fh)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Run one paired sequential-HPO replicate.")
    ap.add_argument("--world", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--replicate", required=True)
    ap.add_argument(
        "--branches",
        default="controlled_text,controlled_vision",
        help="comma-separated branch names: controlled_text, controlled_vision, "
        "native_text, native_vision, endpoint",
    )
    ap.add_argument("--turns", type=int, default=None,
                    help="POST-TREATMENT budget K; x0 is outside it")
    ap.add_argument("--suite", default=None, help="suite name, recorded in the manifest")
    ap.add_argument("--budget-mode", choices=BUDGET_MODES, default=None,
                    help="known reveals K after x0; hidden never states a horizon")
    ap.add_argument("--start-mode", default="prior",
                    choices=("prior", "bad", "median", "strong", "local_optimum", "oracle"))
    ap.add_argument("--evidence-density", choices=("low", "medium", "native"), default="native")
    ap.add_argument("--history-window", default="all", help="1, 4 or all")
    ap.add_argument("--out", default=None)
    ap.add_argument("--protocols", default=str(REPO / "protocols"))
    args = ap.parse_args(argv)

    protocol_dir = Path(args.protocols)
    protocol = load_protocol(protocol_dir)
    render_spec = load_render_spec(protocol_dir)
    worlds = load_worlds(protocol_dir)
    adapter = build_adapter(args.world, worlds, REPO)

    branches = parse_branches(args.branches)
    if args.budget_mode:
        protocol = {**protocol,
                    "budget": {**protocol["budget"], "visibility": args.budget_mode}}
    start_candidate = None
    if args.start_mode != "prior":
        from evals.start_pools import build_pools, select_start

        start_candidate = select_start(
            build_pools(args.world, worlds, adapter), args.start_mode, args.replicate
        )
        print(f"start_mode={args.start_mode} -> {start_candidate}")
    prompt_template = (REPO / "prompts" / "sequential_hpo_v2_pretreatment.txt").read_text()
    run_class = (protocol.get("confirmatory_matrix") or {}).get("run_class", "development")
    prefix = {"development": "dev", "confirmatory": "conf"}.get(run_class, run_class)
    renderer = render_spec.get("vision_renderer_version", "v0")
    tag = "__".join(filter(None, [
        args.suite,
        f"K{args.turns}" if args.turns is not None else None,
        None if args.budget_mode in (None, "known") else args.budget_mode,
        None if args.start_mode == "prior" else args.start_mode,
        None if args.evidence_density == "native" else f"d{args.evidence_density}",
        None if str(args.history_window) == "all" else f"h{args.history_window}",
    ]))
    eval_id = "__".join(filter(None, [
        f"{prefix}_{renderer}", args.world, args.model.replace("/", "_"), tag,
        f"r{args.replicate}",
    ]))
    out_dir = Path(args.out) if args.out else REPO / "results" / eval_id

    client = agent_mod.OpenAIResponsesClient(args.model)
    out = run_replicate(
        world_id=args.world, worlds=worlds, adapter=adapter, client=client,
        branches=branches, out_dir=out_dir, protocol=protocol,
        render_spec=render_spec, prompt_template=prompt_template,
        replicate=args.replicate, model=args.model, turns=args.turns,
        start_candidate=start_candidate, evidence_density=args.evidence_density,
        history_window=args.history_window,
    )
    ok = all(b["status"] == "completed" for b in out["branches"].values())
    print(json.dumps({k: v["status"] for k, v in out["branches"].items()}, indent=2))
    print(f"results: {out_dir}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
