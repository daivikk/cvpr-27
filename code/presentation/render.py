"""Canonical evidence and the three renderers.

The scientific control of this benchmark lives here:

    bank artifact -> CanonicalEvidenceV1 -> sha256 -> {text | vision | endpoint}

`CanonicalEvidenceV1` is built without knowing the renderer condition and is hashed before any
renderer runs. `render()` is the ONLY function in the harness that branches on condition.

Values are quantized to 4 significant digits at build time, so the bytes that are hashed are
exactly the values both modalities display. Nothing is smoothed, interpolated, carried forward
or bin-filled, and no value is transformed per condition.
"""

from __future__ import annotations

import hashlib
import threading
import json
import math
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Literal, Mapping, Sequence

MAX_PANELS = 3
SIG_DIGITS = 4
MISSING_TEXT = "--"

# The paper uses only "text" and "vision". "endpoint" (objective number only) and "text_vision"
# (both) are supported here but not used in the paper.
Condition = Literal["text", "vision", "endpoint", "text_vision"]
CONDITIONS: tuple[str, ...] = ("text", "vision", "endpoint", "text_vision")
SeriesKind = Literal["grid", "event"]
EvidenceRegime = Literal["controlled", "native"]

# The point cap is an EVIDENCE POLICY, not a property of the scientific datatype: the schema
# itself must represent any finite native trajectory. `controlled` is the primary regime and is
# bounded; `native` is the secondary mechanism regime and is not reduced at all.
REGIME_MAX_POINTS: dict[str, int | None] = {"controlled": 64, "native": None}
MAX_POINTS_PER_SERIES = REGIME_MAX_POINTS["controlled"]  # kept for existing callers/tests

# Substrings that must never appear anywhere in a serialized canonical evidence object.
# These are design/quality labels and private scoring fields from the source banks.
FORBIDDEN_SUBSTRINGS = (
    "oracle",
    "percentile",
    "oa_row",
    "design_source",
    "anchor",
    "internal_mapping",
    "best_so_far",
    "regret",
    "_rank",
    "rank_",
)
FORBIDDEN_VALUES = frozenset({"HIGH", "LOW", "CENTER"})


class EvidenceError(ValueError):
    """A canonical evidence invariant was violated. Always fatal: never skip a candidate."""


class AxisLimitError(EvidenceError):
    """Evidence falls outside the frozen axis. Renderers fail loudly instead of clipping."""


# --------------------------------------------------------------------------------------
# Quantization
# --------------------------------------------------------------------------------------


def q(value: float | None) -> float | None:
    """Round to SIG_DIGITS significant digits. The one rounding policy in the harness."""
    if value is None:
        return None
    v = float(value)
    if not math.isfinite(v):
        raise EvidenceError(f"non-finite value reached canonical evidence: {value!r}")
    if v == 0.0:
        return 0.0
    r = round(v, -int(math.floor(math.log10(abs(v)))) + (SIG_DIGITS - 1))
    return 0.0 if r == 0.0 else r


def fmt(value: float | None) -> str:
    """Display a quantized value. Used identically by Text and Vision."""
    if value is None:
        return MISSING_TEXT
    return f"{float(value):.{SIG_DIGITS}g}"


def fmt_mean_sd(mean: float | None, sd: float | None) -> str:
    if mean is None:
        return MISSING_TEXT
    if sd is None:
        return fmt(mean)
    return f"{fmt(mean)} ± {fmt(sd)}"


# --------------------------------------------------------------------------------------
# Canonical evidence
# --------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Series:
    """One measured line.

    grid  -- a value (possibly None) at every position of a dense progress grid.
    event -- entries ONLY where an observation genuinely occurred.

    An event series never carries None: an unobserved position is simply absent from x.
    """

    name: str
    kind: SeriesKind
    x: tuple[float, ...]
    mean: tuple[float | None, ...]
    sd: tuple[float | None, ...] | None = None
    n: tuple[int, ...] | None = None

    def __post_init__(self) -> None:
        if self.kind not in ("grid", "event"):
            raise EvidenceError(f"{self.name}: bad series kind {self.kind!r}")
        if not self.x:
            raise EvidenceError(f"{self.name}: empty series")
        for attr in ("mean", "sd", "n"):
            got = getattr(self, attr)
            if got is not None and len(got) != len(self.x):
                raise EvidenceError(f"{self.name}: {attr} length != x length")
        if list(self.x) != sorted(self.x):
            raise EvidenceError(f"{self.name}: x positions must be ascending")
        if self.kind == "event" and any(m is None for m in self.mean):
            raise EvidenceError(f"{self.name}: event series must not carry missing values")
        if all(m is None for m in self.mean):
            raise EvidenceError(f"{self.name}: every value is missing")

    @property
    def observed(self) -> int:
        return sum(1 for m in self.mean if m is not None)


@dataclass(frozen=True)
class Panel:
    key: str
    title: str
    x_label: str
    y_label: str
    series: tuple[Series, ...]
    note: str | None = None

    def __post_init__(self) -> None:
        if not self.series:
            raise EvidenceError(f"{self.key}: panel has no series")
        names = [s.name for s in self.series]
        if len(set(names)) != len(names):
            raise EvidenceError(f"{self.key}: duplicate series names")
        # The Text table lays series out as columns against one x column, and Vision draws them
        # on one pair of axes, so co-plotted series must sit on identical x positions.
        first = self.series[0]
        for s in self.series[1:]:
            if s.x != first.x:
                raise EvidenceError(f"{self.key}: series {s.name} has different x positions")
            if s.kind != first.kind:
                raise EvidenceError(f"{self.key}: series {s.name} mixes grid and event kinds")


@dataclass(frozen=True)
class CanonicalEvidenceV1:
    """Condition-independent evidence for exactly one queried experiment."""

    world_id: str
    candidate_id: str
    config: tuple[tuple[str, str], ...]
    summary: tuple[tuple[str, str], ...]
    panels: tuple[Panel, ...]
    source_ids: tuple[str, ...]
    provenance: tuple[tuple[str, str], ...]
    evidence_regime: str = "controlled"
    # Is the primary objective recoverable from `panels` alone?
    #   True  -- ConvNeXt (it IS the last point) and forecasting (it IS the mean of abs_error).
    #            Text and Vision must NOT restate it; doing so would hand both arms the answer
    #            outside their own representation.
    #   False -- RL. `performance` comes from an independent evaluation of the final checkpoint
    #            and has no functional relationship to the training trajectory, so withholding it
    #            would make the two rich arms optimise a quantity they never observe. It is
    #            therefore stated neutrally and IDENTICALLY to Text and Vision as shared factual
    #            context about the completed experiment -- it is not the treatment.
    objective_in_trajectory: bool = True

    def __post_init__(self) -> None:
        if self.evidence_regime not in REGIME_MAX_POINTS:
            raise EvidenceError(f"unknown evidence regime: {self.evidence_regime}")
        if len(self.summary) != 1:
            raise EvidenceError(
                "canonical evidence carries EXACTLY ONE primary objective row; got "
                f"{len(self.summary)}: {[k for k, _ in self.summary]}. Auxiliary scalars are "
                "evaluator/debug data and must not enter the agent-visible evidence."
            )
        if len(self.panels) > MAX_PANELS:
            raise EvidenceError(f"{len(self.panels)} panels exceeds cap {MAX_PANELS}")
        keys = [p.key for p in self.panels]
        if len(set(keys)) != len(keys):
            raise EvidenceError("duplicate panel keys")
        _assert_no_forbidden_content(self.payload())

    def payload(self) -> dict[str, Any]:
        return {
            "schema": "sequential_hpo.canonical_evidence.v1",
            "world_id": self.world_id,
            "candidate_id": self.candidate_id,
            "evidence_regime": self.evidence_regime,
            "config": [list(p) for p in self.config],
            "summary": [list(p) for p in self.summary],
            "panels": [asdict(p) for p in self.panels],
            "source_ids": list(self.source_ids),
            "provenance": [list(p) for p in self.provenance],
            "objective_in_trajectory": bool(self.objective_in_trajectory),
        }

    def sha256(self) -> str:
        return hashlib.sha256(canonical_bytes(self.payload())).hexdigest()

    def summary_text(self) -> str:
        """The exact shared summary block. Byte-identical across all conditions."""
        width = max(len(k) for k, _ in self.summary)
        lines = [f"{k.ljust(width)}  {v}" for k, v in self.summary]
        return "\n".join(lines) + "\n"


def assert_regime_policy(ev: CanonicalEvidenceV1) -> None:
    """Enforce the evidence-size policy of this object's regime. Fail closed, never truncate."""
    cap = REGIME_MAX_POINTS[ev.evidence_regime]
    if cap is None:
        return
    for panel in ev.panels:
        for s in panel.series:
            if len(s.x) > cap:
                raise EvidenceError(
                    f"{ev.world_id}/{ev.candidate_id}/{panel.key}/{s.name}: {len(s.x)} points "
                    f"exceeds the {ev.evidence_regime} cap of {cap}"
                )


def canonical_bytes(obj: Any) -> bytes:
    return json.dumps(
        obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False
    ).encode("utf-8")


def _assert_no_forbidden_content(payload: Mapping[str, Any]) -> None:
    blob = canonical_bytes(payload).decode("ascii")
    low = blob.lower()
    for bad in FORBIDDEN_SUBSTRINGS:
        if bad in low:
            raise EvidenceError(f"forbidden token {bad!r} in canonical evidence")
    for bad in FORBIDDEN_VALUES:
        if re.search(rf'"{bad}"', blob):
            raise EvidenceError(f"forbidden design label {bad!r} in canonical evidence")


# --------------------------------------------------------------------------------------
# Renderers. render() is the only condition branch in the harness.
# --------------------------------------------------------------------------------------


AXIS_POLICIES = ("fixed", "autoscale")


def axis_policy_for(world_id: str, spec: Mapping[str, Any]) -> str:
    """Which axis policy governs a world. Declared per world in render_v1.yaml."""
    policy = (spec.get("axis_policy") or {}).get(world_id, "fixed")
    if policy not in AXIS_POLICIES:
        raise EvidenceError(f"{world_id}: unknown axis policy {policy!r}")
    return policy


def _round_out(value: float, *, down: bool) -> float:
    """Round to SIG_DIGITS significant digits, always AWAY from the data.

    Rounding an autoscaled limit to display precision must never move it inward, or the range
    stated in the presentation metadata would clip the data it claims to describe.
    """
    if value == 0.0 or not math.isfinite(value):
        return 0.0 if value == 0.0 else value
    step = 10.0 ** (int(math.floor(math.log10(abs(value)))) - (SIG_DIGITS - 1))
    scaled = value / step
    return (math.floor(scaled) if down else math.ceil(scaled)) * step


def autoscale_limits(panel: Panel, spec: Mapping[str, Any]) -> tuple[float, float]:
    """Per-candidate y limits: the mean +/- SD envelope, padded on both sides.

    No ladder, no floor, no forced symmetry about zero, and no clipping. The padding exists only
    so that curves never sit against the frame; it is not a presentation-driven rescaling.
    """
    cfg = spec.get("autoscale") or {}
    pad_frac = float(cfg.get("pad_fraction", 0.10))
    degenerate = float(cfg.get("degenerate_pad_fraction", pad_frac))

    lo, hi = math.inf, -math.inf
    for s in panel.series:
        s_lo, s_hi = _series_bounds(s)
        lo, hi = min(lo, s_lo), max(hi, s_hi)
    if not (math.isfinite(lo) and math.isfinite(hi)):
        raise EvidenceError(f"{panel.key}: cannot autoscale an empty envelope")

    span = hi - lo
    pad = pad_frac * span if span > 0 else max(abs(hi) * degenerate, 1e-9)
    return _round_out(lo - pad, down=True), _round_out(hi + pad, down=False)


INSET_TITLE = "y-zoom (after init)"
INSET_EDGE_COLOR = "#CC3311"


def _nve_inset_cfg(spec: Mapping[str, Any]) -> dict[str, Any] | None:
    """The declared knobs for the after-init y-zoom inset, or None when the feature is off."""
    cfg = (spec.get("autoscale") or {}).get("nve_inset")
    if not cfg:
        return None
    return {
        "panel_keys": tuple(cfg["panel_keys"]),
        "x_cut": float(cfg["x_cut"]),
        "spike_ratio": float(cfg["spike_ratio"]),
        "min_bulk_points": int(cfg["min_bulk_points"]),
    }


def _mask_before(s: Series, x_cut: float) -> Series | None:
    """The same grid with every position before `x_cut` masked to None.

    Rows are never dropped, so a gap in the source stays a gap and `_contiguous` still refuses to
    bridge it. Event series cannot carry missing values, so they are never masked.
    """
    if s.kind != "grid":
        return None
    means = tuple(None if m is None or s.x[i] < x_cut else m for i, m in enumerate(s.mean))
    if all(m is None for m in means):
        return None
    return Series(name=s.name, kind=s.kind, x=s.x, mean=means, sd=s.sd, n=s.n)


def nve_zoom(
    ev: CanonicalEvidenceV1, panel: Panel, spec: Mapping[str, Any]
) -> dict[str, Any] | None:
    """Limits for an after-init y-zoom inset on this panel, or None when it does not need one.

    Normalized value error opens with a large initialization transient and then settles near
    zero. Under `autoscale` that transient alone sets the y range, so the stretch the agent
    actually reasons over renders as a flat line -- the very flattening autoscale exists to
    remove, one level down. Where the transient dominates, the post-init stretch is drawn a
    second time on its own y scale as an inset, and that scale is disclosed to every condition
    through `presentation_block`.

    The cut is an ABSOLUTE training progress (`x_cut`), never a fraction of the observed x: on a
    run that stops at progress 0.4 a relative cut would leave the spike inside the "bulk".

    The main panel always keeps the full autoscale range: the inset is additional, never a
    replacement, so no series is ever clipped or hidden. Only the panel keys declared in
    render_v1.yaml are eligible, and only under `autoscale` -- a zoom would contradict a frozen
    range. In practice that restricts the feature to the RL worlds, the only ones carrying a
    normalized-value-error panel.
    """
    cfg = _nve_inset_cfg(spec)
    if cfg is None or panel.key not in cfg["panel_keys"]:
        return None
    if axis_policy_for(ev.world_id, spec) != "autoscale":
        return None
    x_cut, min_bulk = cfg["x_cut"], cfg["min_bulk_points"]

    base = panel.series[0]
    present = [i for i, m in enumerate(base.mean) if m is not None]
    # Enough points to have both an init stretch and a bulk worth zooming, and the series must
    # actually reach past the cut.
    if len(present) < min_bulk + 2 or base.x[present[-1]] <= x_cut:
        return None

    bulk_series = []
    for s in panel.series:
        masked = _mask_before(s, x_cut)
        if masked is None:
            return None
        bulk_series.append(masked)
    kept = [i for i, m in enumerate(bulk_series[0].mean) if m is not None]
    if len(kept) < min_bulk:
        return None

    bulk_panel = Panel(key=panel.key, title=panel.title, x_label=panel.x_label,
                       y_label=panel.y_label, series=tuple(bulk_series))
    full_lo, full_hi = autoscale_limits(panel, spec)
    bulk_lo, bulk_hi = autoscale_limits(bulk_panel, spec)
    full_span, bulk_span = full_hi - full_lo, bulk_hi - bulk_lo
    if full_span <= 0 or bulk_span <= 0 or full_span / bulk_span < cfg["spike_ratio"]:
        return None
    return {
        "panel_key": panel.key,
        "x_cut": x_cut,
        # Stop the zoom at the last observed bulk point, so a run that died at 0.4 does not show
        # an empty 0.4-1.0 stretch inside its own zoom.
        "xlim": (0.0, float(bulk_panel.series[0].x[kept[-1]])),
        "ylim": (bulk_lo, bulk_hi),
        "full_ylim": (full_lo, full_hi),
        "spike_ratio": full_span / bulk_span,
        "bulk_panel": bulk_panel,
    }


def panel_y_limits(
    ev: CanonicalEvidenceV1, panel: Panel, spec: Mapping[str, Any]
) -> tuple[float, float]:
    """The y limits actually drawn for this panel, under this world's axis policy."""
    if axis_policy_for(ev.world_id, spec) == "autoscale":
        return autoscale_limits(panel, spec)
    world = (spec.get("axes") or {}).get(ev.world_id)
    if world is None:
        raise EvidenceError(f"no frozen axes for world {ev.world_id}")
    ylim = (world.get("y") or {}).get(panel.key)
    if ylim is None:
        raise EvidenceError(f"{ev.world_id}/{panel.key}: y axis not frozen")
    return float(ylim[0]), float(ylim[1])


def presentation_block(ev: CanonicalEvidenceV1, spec: Mapping[str, Any]) -> str:
    """The presentation scales, as common task metadata for EVERY condition.

    The plot's axis range is scale information that Vision reads off the frame. Stating the SAME
    range to Text, Vision and Endpoint makes it common rather than Vision-only, so the modalities
    differ in the representation of rich evidence and not in access to scale.

    Under `fixed` the range is a frozen world-level literal and is described as such. Under
    `autoscale` it is this candidate's own realised range -- derived from data Text already holds
    in full, so disclosing it leaks nothing about candidates that were never queried.

    Built only from the committed literals in render_v1.yaml plus this candidate's own evidence.
    The `bank [min, max]` comments in that file record the full-bank scan and are NEVER exposed:
    YAML comments are not part of the parsed document, so they cannot reach this string.
    """
    world = (spec.get("axes") or {}).get(ev.world_id)
    if world is None:
        raise EvidenceError(f"no frozen axes for world {ev.world_id}")
    policy = axis_policy_for(ev.world_id, spec)
    scales = (spec.get("y_scale") or {}).get(ev.world_id) or {}
    xlim = world.get("x")

    if policy == "autoscale":
        pad = float((spec.get("autoscale") or {}).get("pad_fraction", 0.10))
        head = (
            "Presentation scale metadata (y is scaled to this experiment's own range, "
            f"padded {pad:.0%} on both sides; x is fixed for every experiment in this world):"
        )
    else:
        head = "Presentation scale metadata (fixed for every experiment in this world):"

    lines = [head]
    for panel in ev.panels:
        ylo, yhi = panel_y_limits(ev, panel, spec)
        scale = scales.get(panel.key)
        y_desc = f"[{fmt(ylo)}, {fmt(yhi)}]"
        y_desc += (
            f", {scale['scale']}, linthresh={fmt(scale['linthresh'])}" if scale else ", linear"
        )
        lines.append(f"- {panel.title}:")
        if xlim is not None:
            lines.append(f"    x = {panel.x_label} [{fmt(xlim[0])}, {fmt(xlim[1])}]")
        lines.append(f"    y = {y_desc}")
        # An inset redraws part of the series on a second y scale, which Vision would otherwise
        # read off the inset frame alone. State it here, with the same limits, so the zoom is
        # common task metadata. Nothing is said when no inset is drawn.
        zoom = nve_zoom(ev, panel, spec)
        if zoom is not None:
            zlo, zhi = zoom["ylim"]
            lines.append(
                f"    y inset (zoom on {panel.x_label} >= {fmt(zoom['x_cut'])})"
                f" = [{fmt(zlo)}, {fmt(zhi)}]"
            )
    return "\n".join(lines) + "\n"


def presentation_sha256(ev: CanonicalEvidenceV1, spec: Mapping[str, Any]) -> str:
    return hashlib.sha256(presentation_block(ev, spec).encode("utf-8")).hexdigest()


def history_block(history: Sequence[str]) -> str:
    """The episode's own already-run configurations, restated as common task metadata.

    Every line here is a restatement of something this branch was already shown, so it adds no
    information about candidates that were never queried. It exists because tracking one's own
    experiment log is bookkeeping, not science: the benchmark measures WHICH experiment to run
    next, and an agent that loses track of what it already ran fails for a reason that has
    nothing to do with how its evidence was represented.

    Delivered byte-identically to Text, Vision and Endpoint, and unconditionally rather than only
    after a duplicate is rejected, so no condition can receive more bookkeeping help than another
    by erring more often.
    """
    lines = ["Experiments already run in this episode (do not repeat):"]
    lines += [f"  {i}. {row}" for i, row in enumerate(history, start=1)]
    return "\n".join(lines) + "\n"


def config_block(ev: CanonicalEvidenceV1) -> str:
    """The experimental configuration. Non-outcome metadata, identical in every condition."""
    return "Configuration  " + "  ".join(f"{k}={v}" for k, v in ev.config) + "\n"


def held_out_sentence(ev: CanonicalEvidenceV1) -> str:
    """The neutral statement of a separately-measured result. RL only.

    Deliberately flat. It reports an observed fact about the completed experiment and says
    nothing about ranking, quality, direction, or how the evaluator uses the number. The SAME
    string goes to Text, Vision and Endpoint, so it cannot be a source of representation
    asymmetry -- it is shared context, not the treatment.
    """
    _, value = ev.summary[0]
    return f"This trained policy achieved a held-out evaluation performance of {value}.\n"


def _common_header(
    ev: CanonicalEvidenceV1,
    spec: Mapping[str, Any] | None = None,
    experiment_number: int | None = None,
    history: Sequence[str] | None = None,
) -> str:
    """Experiment number, configuration, and the agent's own prior-action log. Nothing else.

    What is deliberately NOT here any more:
      * the primary objective -- for ConvNeXt and forecasting it lives in the trajectory, so
        restating it would give Text and Vision the answer outside their own representation;
        for RL it is added separately as `held_out_sentence`.
      * the presentation/axis block -- under autoscale it disclosed this candidate's realised
        per-panel min and max, i.e. trajectory-derived numbers, to every condition including
        Endpoint. That made Endpoint something other than a scalar-only control in 6 of 7 worlds.
      * auxiliary task scalars -- evaluation-side diagnostics, never part of the frozen evidence.

    `spec` is accepted and ignored so existing call sites keep working; it is no longer read.
    """
    parts: list[str] = []
    if experiment_number is not None:
        parts.append(f"Experiment {int(experiment_number)}\n\n")
    parts.append(config_block(ev))
    if history:
        parts.append("\n" + history_block(history))
    return "".join(parts)


def render_endpoint(
    ev: CanonicalEvidenceV1,
    spec: Mapping[str, Any] | None = None,
    experiment_number: int | None = None,
    history: Sequence[str] | None = None,
) -> str:
    """Configuration plus exactly one scalar. No trajectory evidence of any kind."""
    head = _common_header(ev, spec, experiment_number, history).rstrip()
    # A BLANK LINE before the result. Without it the single line that carries this experiment's
    # entire evidence sat flush against the last "experiments already run" entry and read as one
    # more historical item -- in the arm where that line is the whole treatment. Text and Vision
    # already separate their evidence from the header this way; Endpoint now matches them.
    if ev.objective_in_trajectory:
        label, value = ev.summary[0]
        return f"{head}\n\n{label}  {value}\n"
    return f"{head}\n\n{held_out_sentence(ev)}"


def render_text(
    ev: CanonicalEvidenceV1,
    spec: Mapping[str, Any] | None = None,
    experiment_number: int | None = None,
    history: Sequence[str] | None = None,
) -> str:
    head = _common_header(ev, spec, experiment_number, history).rstrip()
    out = [head]
    if not ev.objective_in_trajectory:
        # RL only: the separately-measured held-out result, byte-identical to Vision's.
        out.append("")
        out.append(held_out_sentence(ev).rstrip())
    out.append("")
    for panel in ev.panels:
        out.append(panel.title.upper())
        if panel.note:
            out.append(panel.note)
        out.extend(_panel_table(panel))
        out.append("")
    return "\n".join(out).rstrip() + "\n"


def _panel_table(panel: Panel) -> list[str]:
    header = [panel.x_label]
    for s in panel.series:
        header.append(s.name)
        if s.sd is not None:
            header.append(f"{s.name}_sd")
        if s.n is not None:
            header.append(f"{s.name}_n")

    rows: list[list[str]] = []
    for i in range(len(panel.series[0].x)):
        row = [fmt(panel.series[0].x[i])]
        for s in panel.series:
            row.append(fmt(s.mean[i]))
            if s.sd is not None:
                row.append(fmt(s.sd[i]))
            if s.n is not None:
                row.append(str(s.n[i]))
        rows.append(row)

    widths = [
        max(len(header[c]), *(len(r[c]) for r in rows)) for c in range(len(header))
    ]
    fmt_row = lambda r: "  ".join(c.ljust(widths[i]) for i, c in enumerate(r)).rstrip()
    return [fmt_row(header), *(fmt_row(r) for r in rows)]


def _series_bounds(s: Series) -> tuple[float, float]:
    lo = math.inf
    hi = -math.inf
    for i, m in enumerate(s.mean):
        if m is None:
            continue
        d = 0.0 if s.sd is None or s.sd[i] is None else float(s.sd[i])
        lo = min(lo, float(m) - d)
        hi = max(hi, float(m) + d)
    return lo, hi


def assert_fits_axes(ev: CanonicalEvidenceV1, spec: Mapping[str, Any]) -> None:
    """Fail loudly rather than clip. Used per render and in preflight, under BOTH axis policies.

    `fixed`      the frozen world-level range must contain every mean +/- SD point.
    `autoscale`  the range this candidate computed must contain every mean +/- SD point. That is
                 true by construction, so the check is really a guard on `autoscale_limits` and
                 on the outward rounding of its limits -- exactly the places a silent clip could
                 be introduced later.

    x limits are frozen under both policies and are checked identically.
    """
    axes = spec.get("axes") or {}
    world = axes.get(ev.world_id)
    if world is None:
        raise AxisLimitError(f"no frozen axes for world {ev.world_id}")
    policy = axis_policy_for(ev.world_id, spec)
    xlim = world.get("x")
    for panel in ev.panels:
        try:
            ylo, yhi = panel_y_limits(ev, panel, spec)
        except EvidenceError as exc:
            raise AxisLimitError(str(exc)) from exc
        for s in panel.series:
            if xlim is not None and (s.x[0] < float(xlim[0]) or s.x[-1] > float(xlim[1])):
                raise AxisLimitError(
                    f"{ev.world_id}/{panel.key}/{s.name}: x [{s.x[0]}, {s.x[-1]}] "
                    f"outside frozen {list(xlim)} (candidate {ev.candidate_id})"
                )
            lo, hi = _series_bounds(s)
            if lo < ylo or hi > yhi:
                detail = (
                    "Widen the frozen range in protocols/render_v1.yaml and bump "
                    "vision_renderer_version; never clip."
                    if policy == "fixed"
                    else "autoscale_limits() produced a range that does not contain its own "
                    "data; this is a renderer bug, not a spec value to widen."
                )
                raise AxisLimitError(
                    f"{ev.world_id}/{panel.key}/{s.name}: y [{lo:.6g}, {hi:.6g}] outside "
                    f"{policy} [{ylo:g}, {yhi:g}] (candidate {ev.candidate_id}). {detail}"
                )


def _rc_context(fig_spec: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "font.family": fig_spec["font_family"],
        "font.size": fig_spec["font_size"],
        "axes.titlesize": fig_spec["title_size"],
        "axes.labelsize": fig_spec["label_size"],
        "xtick.labelsize": fig_spec["tick_size"],
        "ytick.labelsize": fig_spec["tick_size"],
        "figure.facecolor": fig_spec["facecolor"],
        "axes.facecolor": fig_spec["facecolor"],
        "savefig.facecolor": fig_spec["facecolor"],
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.axisbelow": True,
    }


def _panel_axes(fig, panels: Sequence[Panel], layout: Mapping[str, Any] | None):
    """Create one axis per panel, in panel order, under the world's layout.

    `stacked` (default) is one panel per row. `emphasis` gives the primary panel the whole top
    row and lays the remaining panels side by side beneath it.
    """
    if not layout or layout.get("kind", "stacked") == "stacked":
        return [fig.add_subplot(len(panels), 1, i + 1) for i in range(len(panels))]

    if layout["kind"] != "emphasis":
        raise EvidenceError(f"unknown layout kind {layout['kind']!r}")
    primary = layout["primary_panel"]
    rest = [p for p in panels if p.key != primary]
    if len(panels) - len(rest) != 1:
        raise EvidenceError(f"emphasis layout: primary panel {primary!r} not found exactly once")
    gs = fig.add_gridspec(2, max(len(rest), 1), height_ratios=layout["height_ratios"])
    axes_by_key = {primary: fig.add_subplot(gs[0, :])}
    for col, panel in enumerate(rest):
        axes_by_key[panel.key] = fig.add_subplot(gs[1, col])
    return [axes_by_key[p.key] for p in panels]


# ---------------------------------------------------------------------------------------
# Rendering is GLOBAL STATE. Serialise it.
#
# `build_vision_figure` uses `plt.rc_context` and `plt.figure` -- pyplot module globals -- and
# `savefig(bbox_inches="tight")` measures text extents through the same shared font/text-metrics
# cache. The launcher runs API-bound worker THREADS, all of which render. Measured on one
# candidate: 8 serial renders gave 1 hash; 16 threaded renders gave 2 hashes and every one of
# them differed from the serial baseline, with different pixel dimensions (1164 vs 1189 px).
# That is a layout race, so the model is shown a differently laid-out plot depending on timing,
# and `render_manifest` recorded no PNG hash, so it was undetectable afterwards.
#
# The fix is NOT concurrency=1 for the experiment: 12,096 API calls will not finish in the
# walltime. Only the rendering is serialised, which is a few hundred milliseconds inside an
# episode dominated by API latency.
_RENDER_LOCK = threading.RLock()
_PREWARMED = False


def _prewarm_matplotlib() -> None:
    """Populate the font/text-metrics caches once, before any worker thread renders.

    The divergence is concentrated in the first rounds after a cold start, which is exactly the
    launcher's condition: N threads starting simultaneously. Warming under the lock removes the
    cold-cache race rather than relying on it not happening.
    """
    global _PREWARMED
    with _RENDER_LOCK:
        if _PREWARMED:
            return
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import io

        fig = plt.figure(figsize=(2, 2), dpi=72)
        ax = fig.add_subplot(111)
        ax.plot([0, 1], [0, 1])
        ax.set_title("prewarm 0.123")
        ax.set_xlabel("x")
        ax.set_ylabel("y")
        fig.savefig(io.BytesIO(), format="png", bbox_inches="tight", pad_inches=0.08)
        plt.close(fig)
        _PREWARMED = True


def render_vision_png(
    ev: CanonicalEvidenceV1,
    spec: Mapping[str, Any],
    experiment_number: int | None,
    path: "Path",
) -> str:
    """Build, save and close one Vision figure atomically. Returns the PNG's SHA-256.

    Every write of a Vision PNG in the harness goes through this function, so there is one place
    where the lock is held and one place where the digest is taken.
    """
    import matplotlib.pyplot as plt

    _prewarm_matplotlib()
    with _RENDER_LOCK:
        fig = build_vision_figure(ev, spec, experiment_number)
        try:
            fig.savefig(path, dpi=spec["figure"]["dpi"], bbox_inches="tight", pad_inches=0.08)
        finally:
            plt.close(fig)
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def build_vision_figure(
    ev: CanonicalEvidenceV1,
    spec: Mapping[str, Any],
    experiment_number: int | None = None,
):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    assert_fits_axes(ev, spec)
    world = spec["axes"][ev.world_id]
    fig_spec = spec["figure"]
    layout = (spec.get("layouts") or {}).get(ev.world_id)
    zero_line = set(spec.get("zero_line_panels") or ())
    scales = (spec.get("y_scale") or {}).get(ev.world_id) or {}
    tick_steps = (layout or {}).get("y_tick_step") or {}

    width = fig_spec["width_in"] + float((layout or {}).get("extra_width_in", 0.0))
    height = fig_spec["height_in"] + float((layout or {}).get("extra_height_in", 0.0))

    with plt.rc_context(_rc_context(fig_spec)):
        fig = plt.figure(figsize=(width, height), dpi=fig_spec["dpi"], layout="constrained")
        for ax, panel in zip(_panel_axes(fig, ev.panels, layout), ev.panels):
            _draw_panel(
                ax, panel, fig_spec,
                xlim=world["x"],
                ylim=panel_y_limits(ev, panel, spec),
                x_ticks=world.get("x_ticks"),
                y_scale=scales.get(panel.key),
                y_tick_step=tick_steps.get(panel.key),
                zero_line=panel.key in zero_line,
            )
            zoom = nve_zoom(ev, panel, spec)
            if zoom is not None:
                _add_zoom_inset(ax, fig_spec, zoom)
        if experiment_number is not None:
            fig.suptitle(
                f"Experiment {int(experiment_number)}", fontsize=fig_spec["title_size"] + 1
            )
    # Beyond that header the figure carries no title: the configuration and the exact shared
    # summary arrive as text in the same turn, identically for Text and Vision, so a title would
    # only duplicate them -- and a long one forces the aspect wide enough to squash every panel.
    return fig


def _inset_bbox(ax, bulk_hi: float) -> tuple[float, float, float, float]:
    """An upper-right box in axes coordinates that sits ABOVE the flattened line.

    The flattened stretch is what the inset exists to show, so the inset must never cover it. Its
    top edge in axes coordinates is `bulk_hi` mapped onto the main panel's own full range; the box
    is pushed clear of that with a gap, and pinned into the empty sky at the top right. No
    rectangle is drawn back on the source stretch: at this zoom that marker sat on the flat line
    and hid the thing it was pointing at.
    """
    full_lo, full_hi = ax.get_ylim()
    span = full_hi - full_lo
    line_top = 0.0 if span <= 0 else (bulk_hi - full_lo) / span
    height = 0.48
    y0 = 0.97 - height
    if y0 < line_top + 0.08:
        y0 = min(line_top + 0.08, 0.50)
        height = 0.97 - y0
    return (0.54, y0, 0.44, height)


def _add_zoom_inset(ax, fig_spec: Mapping[str, Any], zoom: Mapping[str, Any]) -> None:
    """Redraw the post-init stretch on its own y scale, inside the main panel."""
    axins = ax.inset_axes(_inset_bbox(ax, zoom["ylim"][1]), zorder=6)
    _draw_panel(
        axins, zoom["bulk_panel"], fig_spec,
        xlim=zoom["xlim"],
        ylim=zoom["ylim"],
        # The zoomed range sits close to zero and need not contain it, so mark the zero reference
        # explicitly even though the full-range panel does not need one.
        zero_line=True,
    )
    axins.set_title(INSET_TITLE, loc="left", pad=2, fontsize=fig_spec["tick_size"])
    # The axis names are already on the panel this inset lives in; repeating them at inset size
    # costs more room than it explains.
    axins.set_xlabel("")
    axins.set_ylabel("")
    axins.tick_params(labelsize=fig_spec["tick_size"] - 1)
    for spine in axins.spines.values():
        spine.set_visible(True)
        spine.set_color(INSET_EDGE_COLOR)
        spine.set_linewidth(0.8)


def _draw_panel(
    ax,
    panel: Panel,
    fig_spec: Mapping[str, Any],
    *,
    xlim: Sequence[float],
    ylim: tuple[float, float],
    x_ticks: Sequence[float] | None = None,
    y_scale: Mapping[str, Any] | None = None,
    y_tick_step: float | None = None,
    zero_line: bool = False,
) -> None:
    palette = ["#0077BB", "#EE7733", "#009988", "#CC3311", "#33BBEE"]
    for idx, s in enumerate(panel.series):
        color = palette[idx % len(palette)]
        xs = [x for x, m in zip(s.x, s.mean) if m is not None]
        ys = [float(m) for m in s.mean if m is not None]
        if s.kind == "event":
            errs = None
            if s.sd is not None:
                errs = [0.0 if v is None else float(v) for v in s.sd]
            ax.errorbar(
                xs, ys, yerr=errs, fmt=fig_spec["event_marker"], color=color,
                markersize=fig_spec["event_marker_size"] ** 0.5,
                capsize=fig_spec["event_capsize"], linestyle="none",
                label=s.name if len(panel.series) > 1 else None, zorder=3,
            )
        else:
            for seg_x, seg_y, seg_sd in _contiguous(s):
                ax.plot(seg_x, seg_y, color=color, lw=fig_spec["line_width"], zorder=3)
                if seg_sd is not None:
                    ax.fill_between(
                        seg_x,
                        [y - d for y, d in zip(seg_y, seg_sd)],
                        [y + d for y, d in zip(seg_y, seg_sd)],
                        color=color, alpha=fig_spec["band_alpha"], lw=0, zorder=2,
                    )
            if len(panel.series) > 1:
                ax.plot([], [], color=color, lw=fig_spec["line_width"], label=s.name)

    if zero_line:
        # Under autoscale zero is generally NOT the midpoint, so mark it explicitly: on a signed
        # quantity the reader needs to see which side of zero the curve is on.
        ax.axhline(0.0, color="#888888", lw=0.9, zorder=1)

    ax.set_xlim(float(xlim[0]), float(xlim[1]))
    if y_scale:
        # A frozen non-linear scale: fixed for every candidate, never autoscaled.
        ax.set_yscale(y_scale["scale"], linthresh=float(y_scale["linthresh"]))
    ax.set_ylim(float(ylim[0]), float(ylim[1]))
    if x_ticks:
        from matplotlib.ticker import FixedLocator

        ax.xaxis.set_major_locator(FixedLocator(list(x_ticks)))
    if y_tick_step:
        from matplotlib.ticker import MultipleLocator

        ax.yaxis.set_major_locator(MultipleLocator(float(y_tick_step)))
    ax.set_xlabel(panel.x_label)
    ax.set_ylabel(panel.y_label)
    title = panel.title if not panel.note else f"{panel.title}    {panel.note}"
    ax.set_title(title, loc="left", pad=5)
    ax.grid(True, axis="y", color="#d9d9d9", lw=0.6)
    if len(panel.series) > 1:
        ax.legend(frameon=False, fontsize=fig_spec["tick_size"], loc="best")


def _contiguous(s: Series):
    """Split a grid series into runs of present values; gaps are never bridged."""
    seg_x: list[float] = []
    seg_y: list[float] = []
    seg_sd: list[float] = []
    have_sd = s.sd is not None
    for i, m in enumerate(s.mean):
        if m is None:
            if seg_x:
                yield seg_x, seg_y, (seg_sd if have_sd else None)
                seg_x, seg_y, seg_sd = [], [], []
            continue
        seg_x.append(float(s.x[i]))
        seg_y.append(float(m))
        if have_sd:
            d = s.sd[i]
            seg_sd.append(0.0 if d is None else float(d))
    if seg_x:
        yield seg_x, seg_y, (seg_sd if have_sd else None)


def render(
    condition: Condition,
    ev: CanonicalEvidenceV1,
    out_stem: Path,
    spec: Mapping[str, Any] | None = None,
    experiment_number: int | None = None,
    history: Sequence[str] | None = None,
) -> dict[str, Any]:
    """The only place in the harness where the condition changes behaviour."""
    out_stem = Path(out_stem)
    out_stem.parent.mkdir(parents=True, exist_ok=True)

    if condition in ("endpoint", "text"):
        render_fn = render_endpoint if condition == "endpoint" else render_text
        text = render_fn(ev, spec, experiment_number, history)
        path = out_stem.with_suffix(".txt")
        path.write_text(text)
        return {"kind": "text", "text": text, "image_path": None, "paths": [str(path)]}

    if condition == "text_vision":
        # EXACTLY the union of the Text and Vision renderings of ONE canonical evidence object:
        # the Text payload verbatim, plus the very same PNG Vision receives. No third rendering
        # path and no value that neither single-modality condition would have seen.
        if spec is None:
            raise EvidenceError("text_vision rendering requires the render spec")
        import matplotlib.pyplot as plt

        text = render_text(ev, spec, experiment_number, history)
        txt_path = out_stem.with_suffix(".txt")
        txt_path.write_text(text)
        png_path = out_stem.with_suffix(".png")
        png_sha = render_vision_png(ev, spec, experiment_number, png_path)
        return {
            "kind": "text_image",
            "text": text,
            "image_path": str(png_path),
            "png_sha256": png_sha,
            "paths": [str(txt_path), str(png_path)],
        }

    if condition == "vision":
        if spec is None:
            raise EvidenceError("vision rendering requires the render spec")
        import matplotlib.pyplot as plt

        path = out_stem.with_suffix(".png")
        png_sha = render_vision_png(ev, spec, experiment_number, path)
        # Vision's TEXT part carries only the experiment number, the configuration, the agent's
        # own prior-action log, and -- for RL only -- the neutral held-out sentence that Text and
        # Endpoint receive verbatim. It carries NO objective value for ConvNeXt or forecasting
        # (those live in the image), NO numeric trajectory, and NO axis/scale metadata. Vision
        # must read the experiment's outcome off the figure.
        head = _common_header(ev, spec, experiment_number, history).rstrip()
        text = head if ev.objective_in_trajectory else f"{head}\n\n{held_out_sentence(ev).rstrip()}"
        return {
            "kind": "image",
            "text": text + "\n",
            "image_path": str(path),
            "png_sha256": png_sha,
            "paths": [str(path)],
        }

    raise EvidenceError(f"unknown condition: {condition}")


def render_manifest(ev: CanonicalEvidenceV1, condition: Condition, spec: Mapping[str, Any] | None,
                    png_sha256: str | None = None) -> dict:
    axis_limits = None
    policy = None
    zooms: dict[str, Any] = {}
    if spec is not None:
        policy = axis_policy_for(ev.world_id, spec)
        axis_limits = {p.key: list(panel_y_limits(ev, p, spec)) for p in ev.panels}
        for p in ev.panels:
            z = nve_zoom(ev, p, spec)
            if z is not None:
                zooms[p.key] = {"x_cut": z["x_cut"], "xlim": list(z["xlim"]),
                                "ylim": list(z["ylim"]), "spike_ratio": z["spike_ratio"]}
    return {
        "condition": condition,
        "canonical_sha256": ev.sha256(),
        # The digest of the image the model was actually shown. Without it a rendering
        # divergence is invisible in the archive after the fact.
        "png_sha256": png_sha256,
        "evidence_regime": ev.evidence_regime,
        "presentation_sha256": None if spec is None else presentation_sha256(ev, spec),
        "world_id": ev.world_id,
        "candidate_id": ev.candidate_id,
        "panels": [p.key for p in ev.panels],
        "points_per_series": [
            [s.name, len(s.x), s.kind, s.observed] for p in ev.panels for s in p.series
        ],
        "axis_policy": policy,
        "y_limits_drawn": axis_limits,
        "y_zoom_insets": zooms or None,
        "text_renderer_version": (spec or {}).get("text_renderer_version"),
        "vision_renderer_version": (spec or {}).get("vision_renderer_version"),
        "render_spec_status": (spec or {}).get("status"),
    }


# ======================================================================================
# Evidence density. Applied to the CANONICAL evidence object BEFORE any renderer runs, so
# Text and Vision are guaranteed to receive the identical reduced points -- Vision can never
# see more of the trajectory than Text. The selected indices are recorded and travel with the
# evidence, and the reduced object is re-hashed, so density is part of evidence identity.
# ======================================================================================

DENSITY_LEVELS: tuple[str, ...] = ("low", "medium", "native")
DENSITY_LOW = 8


def density_target(level: str, native_points: int) -> int:
    """How many canonical points a density level keeps for a world of this native resolution.

    low     8 points everywhere: enough to show gross shape, far too few to read a curve.
    medium  28 where the world is dense enough to support it (>= 56 native points), else half
            the native resolution, floored at 12. Pedestrian's 24-point horizon therefore gets
            12 rather than a `medium` that would be indistinguishable from `native`.
    native  every available point.
    """
    if level not in DENSITY_LEVELS:
        raise EvidenceError(f"unknown evidence density: {level!r}")
    if level == "native":
        return native_points
    if level == "low":
        return min(DENSITY_LOW, native_points)
    return min(28, native_points) if native_points >= 56 else min(
        native_points, max(12, native_points // 2)
    )


def subsample_indices(n: int, keep: int) -> list[int]:
    """Deterministic, endpoint-preserving, evenly spaced indices. No interpolation."""
    if keep >= n:
        return list(range(n))
    if keep <= 1:
        return [n - 1]
    step = (n - 1) / (keep - 1)
    return sorted({int(round(i * step)) for i in range(keep)})


def apply_density(ev: CanonicalEvidenceV1, level: str) -> tuple[CanonicalEvidenceV1, dict]:
    """Return (reduced evidence, record). `native` returns the object unchanged."""
    if level not in DENSITY_LEVELS:
        raise EvidenceError(f"unknown evidence density: {level!r}")
    native_points = max((len(s.x) for p in ev.panels for s in p.series), default=0)
    if level == "native" or native_points == 0:
        return ev, {"evidence_density": level, "native_points": native_points,
                    "kept_points": native_points, "indices_by_panel": {}, "reduced": False}

    keep = density_target(level, native_points)
    indices: dict[str, list[int]] = {}
    panels = []
    for panel in ev.panels:
        idx = subsample_indices(len(panel.series[0].x), keep)
        indices[panel.key] = idx
        series = tuple(
            Series(
                name=s.name, kind=s.kind,
                x=tuple(s.x[i] for i in idx),
                mean=tuple(s.mean[i] for i in idx),
                sd=None if s.sd is None else tuple(s.sd[i] for i in idx),
                n=None if s.n is None else tuple(s.n[i] for i in idx),
            )
            for s in panel.series
        )
        panels.append(Panel(key=panel.key, title=panel.title, x_label=panel.x_label,
                            y_label=panel.y_label, series=series, note=panel.note))
    reduced = CanonicalEvidenceV1(
        world_id=ev.world_id, candidate_id=ev.candidate_id, config=ev.config,
        summary=ev.summary, panels=tuple(panels), source_ids=ev.source_ids,
        provenance=ev.provenance + (("evidence_density", level),),
        evidence_regime=ev.evidence_regime,
        # MUST be forwarded. Thinning changes how much of the trajectory is shown; it can never
        # change WHERE the objective lives. Letting this fall back to the default deleted the RL
        # held-out sentence from Text and Vision at low/medium density while Endpoint kept it --
        # inverting the sign of the contrast on the entire RL density sweep.
        objective_in_trajectory=ev.objective_in_trajectory,
    )
    return reduced, {"evidence_density": level, "native_points": native_points,
                     "kept_points": keep, "indices_by_panel": indices, "reduced": True}


def series_from_grid(
    name: str,
    x: Sequence[float],
    mean: Sequence[float | None],
    sd: Sequence[float | None] | None = None,
    n: Sequence[int] | None = None,
) -> Series:
    """Build a quantized grid series."""
    return Series(
        name=name,
        kind="grid",
        x=tuple(q(v) for v in x),
        mean=tuple(q(v) for v in mean),
        sd=None if sd is None else tuple(q(v) for v in sd),
        n=None if n is None else tuple(int(v) for v in n),
    )


def series_from_events(
    name: str,
    x: Sequence[float],
    mean: Sequence[float],
    sd: Sequence[float | None] | None = None,
    n: Sequence[int] | None = None,
) -> Series:
    """Build a quantized event series: only genuinely observed positions."""
    return Series(
        name=name,
        kind="event",
        x=tuple(q(v) for v in x),
        mean=tuple(q(v) for v in mean),
        sd=None if sd is None else tuple(q(v) for v in sd),
        n=None if n is None else tuple(int(v) for v in n),
    )
