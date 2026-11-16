"""One canonical run record, two renderers. Sole scientific condition branch.

Ported from ../autoresearch/harness/evidence.py (branch autoresearch, edcaf0d),
with a new schema and three corrections to defects in the original:

  1. savefig now pins PNG metadata, so figures are byte-reproducible. The
     original embedded a matplotlib version string.
  2. rcParams are applied through rc_context instead of being mutated globally.
  3. Vision's end-of-series labels print at the same precision Text does. The
     original labelled loss at .4f while Text printed .6f.

Invariants the experiment rests on:
  * every derived quantity (binning, EMA, mean/max summaries) is computed
    upstream in harness_rt and lives in the canonical object; neither renderer
    smooths, subsamples, interpolates or aggregates anything;
  * the canonical object is SHA-256 hashed BEFORE rendering, so a matched query
    provably carries identical information in Text and Vision;
  * every final scalar is shown in both conditions, through the same
    format_final_value, at the same precision. Only the per-bin trajectory
    differs in representation. That is the causal contrast: outcome feedback
    held fixed, dynamics re-rendered.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")  # before pyplot; load-bearing for headless determinism
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

EVIDENCE_SCHEMA_VERSION = 2
# Visual treatment of the canonical record. Bump freely; does not change the
# schema, the Text renderer, or any canonical fingerprint.
VISION_RENDERER_VERSION = 6

MAX_RUN_IDS = 5
N_BINS = 128
VISION_STATUS = "Evidence rendered successfully."
VISION_PAGES = ("summary", "dynamics", "systems")
DASH = "—"

# Both axes are canonical channels. There is no "step" axis: bins are indexed by
# token progress, so step count is a property of a run, not a shared abscissa.
X_AXES = ("progress", "tokens")

# ---------------------------------------------------------------------------
# Agent-facing schema. EVERY field listed here must have a defined
# representation in BOTH renderers (enforced by tests/test_evidence.py).
# Private telemetry (steps.jsonl) may carry more -- e.g. train_loss_ema,
# elapsed_s -- but those never enter the canonical object or its hash.
# ---------------------------------------------------------------------------

# Where a row sits. Text: columns. Vision: the x position (primary axis) and a
# secondary axis for the other coordinate.
COORDINATE_FIELDS = ("bin", "progress_pct", "tokens_M")

# What was measured in that row.
VALUE_FIELDS = (
    "n_steps",
    "train_loss_mean", "train_loss_max",
    "probe_loss",  # the 16 cheap mid-run measurements on val_probe; NOT the score
    "lr",
    "grad_norm_mean", "grad_norm_max",
    "dt_ms_mean", "tok_per_sec_mean",
    "update_ratio_mean",
)
AGENT_BIN_FIELDS = COORDINATE_FIELDS + VALUE_FIELDS

FINAL_FIELDS = (
    "research_val_loss",  # the authoritative score on val_research; the only keep/discard input
    "training_seconds", "eval_seconds", "total_seconds",
    "tokens_M", "num_steps", "num_params_M", "n_layer", "n_embd",
    "batch_tokens", "peak_vram_mb", "tok_per_sec_mean",
)

# Compact comparison dots on the summary page; research_val_loss has its own panel.
COMPARE_SCALARS = tuple(f for f in FINAL_FIELDS if f != "research_val_loss")

# The Vision representation of every value channel: (page, encoding). The
# renderer tags each artist with gid=<field>, and the parity test checks that
# the tagged artist carries exactly the canonical values.
VISION_ENCODING = {
    "n_steps": ("systems", "markers"),
    "train_loss_mean": ("dynamics", "line"),
    "train_loss_max": ("dynamics", "band"),
    "probe_loss": ("dynamics", "markers"),
    "lr": ("dynamics", "line"),
    "grad_norm_mean": ("dynamics", "line"),
    "grad_norm_max": ("dynamics", "band"),
    "dt_ms_mean": ("systems", "line"),
    "tok_per_sec_mean": ("systems", "line"),
    "update_ratio_mean": ("systems", "line"),
}

DPI = 160
COLORS = ("#0072B2", "#E69F00", "#009E73", "#CC79A7", "#56B4E9", "#D55E00", "#000000", "#F0E442")
MUTED = "#5B5B5B"

_RC = {
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.grid": True,
    "grid.alpha": 0.18,
    "grid.linewidth": 0.6,
    "grid.linestyle": "-",
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "legend.frameon": False,
    "axes.titlelocation": "left",
    "axes.axisbelow": True,
}

# Pinned so PNG bytes do not carry a toolchain version or a timestamp.
_PNG_METADATA = {"Software": None}


class QueryError(ValueError):
    pass


# --------------------------------------------------------------------------
# quantization -- all of it happens here, before either renderer
# --------------------------------------------------------------------------

def _q(value, spec: str):
    """Round-trip through a format spec. None stays None."""
    return None if value is None else float(format(float(value), spec))


def _qi(value):
    return None if value is None else int(float(format(float(value), ".0f")))


_BIN_SPECS = {
    "progress_pct": ".1f", "tokens_M": ".2f",
    "train_loss_mean": ".6f", "train_loss_max": ".6f",
    "probe_loss": ".6f", "lr": ".3e",
    "grad_norm_mean": ".4f", "grad_norm_max": ".4f",
    "dt_ms_mean": ".1f", "update_ratio_mean": ".6f",
}
_BIN_INTS = ("bin", "n_steps", "tok_per_sec_mean")

_FINAL_SPECS = {
    "research_val_loss": ".6f",
    "training_seconds": ".1f", "eval_seconds": ".1f", "total_seconds": ".1f",
    "tokens_M": ".1f", "num_params_M": ".1f", "peak_vram_mb": ".1f",
}
_FINAL_INTS = ("num_steps", "n_layer", "n_embd", "batch_tokens", "tok_per_sec_mean")


@dataclass(frozen=True)
class BinRecord:
    bin: int
    progress_pct: float
    tokens_M: float
    n_steps: int
    train_loss_mean: float | None
    train_loss_max: float | None
    probe_loss: float | None
    lr: float | None
    grad_norm_mean: float | None
    grad_norm_max: float | None
    dt_ms_mean: float | None
    tok_per_sec_mean: int | None
    update_ratio_mean: float | None


def make_bin_record(raw: dict) -> BinRecord:
    """Quantize one row to display precision. Fields outside the agent-facing
    schema (train_loss_ema, elapsed_s, ...) are dropped here, by construction."""
    out = {name: _q(raw.get(name), spec) for name, spec in _BIN_SPECS.items()}
    out["bin"] = int(raw["bin"])
    out["n_steps"] = int(raw.get("n_steps") or 0)
    out["tok_per_sec_mean"] = _qi(raw.get("tok_per_sec_mean"))
    return BinRecord(**out)


@dataclass(frozen=True)
class FinalMetrics:
    research_val_loss: float | None = None
    training_seconds: float | None = None
    eval_seconds: float | None = None
    total_seconds: float | None = None
    tokens_M: float | None = None
    num_steps: int | None = None
    num_params_M: float | None = None
    n_layer: int | None = None
    n_embd: int | None = None
    batch_tokens: int | None = None
    peak_vram_mb: float | None = None
    tok_per_sec_mean: int | None = None


def quantize_final(raw: dict, research_val_loss_private: float | None = None) -> FinalMetrics:
    src = dict(raw)
    if research_val_loss_private is not None:
        src["research_val_loss"] = research_val_loss_private
    out = {n: _q(src.get(n), s) for n, s in _FINAL_SPECS.items()}
    for n in _FINAL_INTS:
        out[n] = _qi(src.get(n))
    return FinalMetrics(**out)


@dataclass
class RunRecord:
    """Private harness-side store. research_val_loss_private keeps evaluator precision."""

    run_id: str
    status: str = "unknown"
    bins: tuple[BinRecord, ...] = ()
    final: FinalMetrics = field(default_factory=FinalMetrics)
    research_val_loss_private: float | None = None


@dataclass(frozen=True)
class RunEvidence:
    """The agent-facing view. Structurally cannot carry the private score."""

    run_id: str
    status: str
    bins: tuple[BinRecord, ...]
    final: FinalMetrics


@dataclass(frozen=True)
class CanonicalEvidence:
    runs: tuple[RunEvidence, ...]
    x_axis: str

    def fingerprint(self) -> str:
        """Hash of exactly the agent-facing representation: BinRecord and
        FinalMetrics hold only agent-facing fields, so nothing private or
        unrendered can influence it."""
        payload: dict[str, Any] = {
            "runs": [asdict(r) for r in self.runs],
            "x_axis": self.x_axis,
        }
        blob = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
        return hashlib.sha256(blob).hexdigest()


def displayed_research_val_loss(rec: RunRecord) -> float | None:
    if rec.research_val_loss_private is not None:
        return _q(rec.research_val_loss_private, ".6f")
    return rec.final.research_val_loss


def _agent_facing_evidence(rec: RunRecord) -> RunEvidence:
    """Invalid / failed runs expose status only: no trajectory, no usable score."""
    if rec.status != "completed":
        return RunEvidence(rec.run_id, rec.status, (), FinalMetrics())
    return RunEvidence(rec.run_id, rec.status, tuple(rec.bins), rec.final)


def inspect_query(store: dict[str, RunRecord], run_ids: list[str],
                  x_axis: str = "progress") -> CanonicalEvidence:
    if x_axis not in X_AXES:
        raise QueryError(f"x_axis must be one of {list(X_AXES)}")
    if not run_ids:
        raise QueryError("run_ids must be non-empty")
    if len(set(run_ids)) != len(run_ids):
        raise QueryError("duplicate run_ids")
    if len(run_ids) > MAX_RUN_IDS:
        raise QueryError(f"at most {MAX_RUN_IDS} run_ids")
    missing = [r for r in run_ids if r not in store]
    if missing:
        raise QueryError(f"unknown run_id: {missing[0]}")
    return CanonicalEvidence(
        tuple(_agent_facing_evidence(store[r]) for r in run_ids), x_axis
    )


def format_final_value(name: str, value) -> str:
    """The single source of truth for how a final scalar reads. Used by BOTH
    renderers, so a number can never be more precise in one condition."""
    if value is None:
        return DASH
    if name == "research_val_loss":
        return f"{value:.6f}"
    if name in _FINAL_SPECS:
        return f"{value:.1f}"
    return str(int(value))


def summary_pairs(run: RunEvidence) -> list[tuple[str, str]]:
    rows = [("status", run.status)]
    for name in FINAL_FIELDS:
        rows.append((name, format_final_value(name, getattr(run.final, name))))
    return rows


# --------------------------------------------------------------------------
# Text renderer
# --------------------------------------------------------------------------

_HIST_COLS = (
    ("bin", 4, "d"), ("progress_pct", 13, ".1f"), ("tokens_M", 9, ".2f"),
    ("n_steps", 8, "d"), ("train_loss_mean", 16, ".6f"), ("train_loss_max", 15, ".6f"),
    ("probe_loss", 15, ".6f"), ("lr", 11, ".3e"),
    ("grad_norm_mean", 15, ".4f"), ("grad_norm_max", 14, ".4f"),
    ("dt_ms_mean", 11, ".1f"), ("tok_per_sec_mean", 17, "d"),
    ("update_ratio_mean", 18, ".6f"),
)
assert tuple(c[0] for c in _HIST_COLS) == AGENT_BIN_FIELDS, "Text columns must equal the agent-facing schema"

_HIST_HDR = " ".join(f"{name:<{width}}" for name, width, _ in _HIST_COLS).rstrip()


def _cell(value, spec: str) -> str:
    if value is None:
        return DASH
    return f"{int(value)}" if spec == "d" else format(float(value), spec)


def _history_row(b: BinRecord) -> str:
    return " ".join(
        f"{_cell(getattr(b, name), spec):<{width}}" for name, width, spec in _HIST_COLS
    ).rstrip()


def _final_block(run: RunEvidence) -> list[str]:
    rows = summary_pairs(run)
    width = max(len(k) for k, _ in rows)
    return [f"{k:<{width}} {v}" for k, v in rows]


def _history_block(run: RunEvidence) -> list[str]:
    lines = ["TRAINING HISTORY"]
    if not run.bins:
        lines.append("(no bin records)")
        return lines
    lines.append(_HIST_HDR)
    lines.extend(_history_row(b) for b in run.bins)
    return lines


def _history_table(runs: tuple[RunEvidence, ...]) -> list[str]:
    header = ("run", "status") + FINAL_FIELDS
    rows = [list(header)]
    for r in runs:
        rows.append(
            [r.run_id, r.status]
            + [format_final_value(n, getattr(r.final, n)) for n in FINAL_FIELDS]
        )
    widths = [max(len(row[i]) for row in rows) for i in range(len(header))]
    return ["  ".join(c.ljust(widths[i]) for i, c in enumerate(row)).rstrip() for row in rows]


def render_text(ev: CanonicalEvidence) -> str:
    lines: list[str] = []
    if len(ev.runs) > 1:
        lines.append("EXPERIMENT HISTORY")
        lines.extend(_history_table(ev.runs))
        lines.append("")
        for run in ev.runs:
            lines += [f"RUN {run.run_id}", "", "FINAL SUMMARY", *_final_block(run), ""]
        for run in ev.runs:
            lines += [f"RUN {run.run_id}", "", *_history_block(run), ""]
    else:
        run = ev.runs[0]
        lines += [f"RUN {run.run_id}", "", "FINAL SUMMARY", *_final_block(run), ""]
        lines += [*_history_block(run), ""]
    return "\n".join(lines).rstrip() + "\n"


# --------------------------------------------------------------------------
# Vision renderer
# --------------------------------------------------------------------------

def _xs(run: RunEvidence, x_axis: str) -> np.ndarray:
    key = "tokens_M" if x_axis == "tokens" else "progress_pct"
    return np.array([getattr(b, key) for b in run.bins], dtype=float)


def _xlabel(x_axis: str) -> str:
    return "tokens (M)" if x_axis == "tokens" else "training progress (%)"


def _series(run: RunEvidence, name: str) -> np.ndarray:
    """Missing bins become NaN, so the line breaks at the gap instead of
    spanning it. No interpolation anywhere."""
    return np.array(
        [np.nan if getattr(b, name) is None else float(getattr(b, name)) for b in run.bins],
        dtype=float,
    )


def _run_color(index: int) -> str:
    return COLORS[index % len(COLORS)]


def _use_log(runs: tuple[RunEvidence, ...], field_name: str) -> bool:
    """Pure function of the canonical data; identical decision for every caller."""
    vals = [v for r in runs for v in _series(r, field_name) if np.isfinite(v) and v > 0]
    if len(vals) < 2:
        return False
    return max(vals) / max(min(vals), 1e-12) >= 10.0


def _secondary_axis(ax, runs, x_axis) -> None:
    """Show the other coordinate, so progress_pct AND tokens_M are both readable
    in Vision exactly as both are columns in Text. tokens_M is linear in progress
    within a run (fixed token budget), so one mapping serves every run."""
    total = max((r.bins[-1].tokens_M for r in runs if r.bins), default=None)
    if not total:
        return
    if x_axis == "progress":
        sec = ax.secondary_xaxis("top", functions=(lambda p: p * total / 100.0,
                                                   lambda t: t * 100.0 / total))
        sec.set_xlabel("tokens (M)", fontsize=8)
        # Explicit ticks that always include the run's end, so the axis reads to
        # the full budget instead of stopping at the last round number.
        from matplotlib.ticker import FixedFormatter, FixedLocator, MaxNLocator
        nice = [t for t in MaxNLocator(nbins=5).tick_values(0.0, total) if 0.0 <= t < total * 0.9]
        ticks = nice + [total]
        sec.xaxis.set_major_locator(FixedLocator(ticks))
        sec.xaxis.set_major_formatter(FixedFormatter([f"{t:g}" for t in nice] + [f"{total:.2f}"]))
    else:
        sec = ax.secondary_xaxis("top", functions=(lambda t: t * 100.0 / total,
                                                   lambda p: p * total / 100.0))
        sec.set_xlabel("training progress (%)", fontsize=8)
    sec.set_gid("tokens_M" if x_axis == "progress" else "progress_pct")
    sec.tick_params(labelsize=7)


def _plot_field(ax, runs, x_axis, name, *, envelope=None, markers=None,
                compact=False, log_ok=None) -> None:
    """Vertices exist only at bins that carry a measurement. A line joins
    consecutive measured bins; nothing is ever drawn AT an empty bin, so no
    value is invented. Every artist that encodes a canonical field carries
    gid=<field>, which is how the parity test finds it."""
    use_log = _use_log(runs, name) if log_ok is None else log_ok
    for j, run in enumerate(runs):
        if not run.bins:
            continue
        x, y = _xs(run, x_axis), _series(run, name)
        m = np.isfinite(y)
        if not m.any():
            continue
        color = _run_color(j)
        if markers == "diamond":
            (art,) = ax.plot(x[m], y[m], marker="D", linestyle="none", ms=4.2, color=color,
                             markerfacecolor="white", markeredgewidth=1.3, label="_nolegend_")
        elif markers == "dot":
            # Unconnected: joining floor/ceil step counts would draw a sawtooth
            # that is purely an artefact of fixed token-progress bins.
            (art,) = ax.plot(x[m], y[m], marker="o", linestyle="none", ms=2.6, color=color,
                             label="_nolegend_")
        else:
            (art,) = ax.plot(x[m], y[m], lw=1.15 if compact else 1.7, color=color, label=run.run_id)
            if m.sum() < len(y):
                ax.plot(x[m], y[m], marker="o", linestyle="none", ms=2.4, color=color,
                        label="_nolegend_")
        art.set_gid(name)
        if envelope is not None:
            hi = _series(run, envelope)
            band = m & np.isfinite(hi)
            if band.any():
                poly = ax.fill_between(x[band], y[band], hi[band], color=color, alpha=0.16, linewidth=0)
                poly.set_gid(envelope)
    if use_log:
        from matplotlib.ticker import LogFormatterSciNotation, NullFormatter
        ax.set_yscale("log")
        ax.yaxis.set_major_formatter(LogFormatterSciNotation())
        ax.yaxis.set_minor_formatter(NullFormatter())  # minor labels collide
    label = name if envelope is None else f"{name} / {envelope}"
    ax.set_ylabel(f"{label} (log)" if use_log else label, fontsize=8 if compact else 9)
    ax.tick_params(labelsize=7 if compact else 8)
    if x_axis == "progress":
        ax.set_xlim(0, 100)


def _scalar_dots(ax, runs, name, *, title_size=8, big=False) -> None:
    n = len(runs)
    ys = list(range(n - 1, -1, -1))
    for j, run in enumerate(runs):
        v = getattr(run.final, name)
        text = format_final_value(name, v)
        if v is None:
            ax.plot([0.0], [ys[j]], marker="x", ms=7, color=MUTED)
            ax.annotate(text, (0.0, ys[j]), textcoords="offset points",
                        xytext=(6, 0), va="center", fontsize=7, color=MUTED)
        else:
            ax.scatter([float(v)], [ys[j]], s=44 if big else 30, color=_run_color(j), zorder=3)
            ax.annotate(text, (float(v), ys[j]), textcoords="offset points",
                        xytext=(6, 0), va="center",
                        fontsize=9 if big else 7, fontweight="bold" if big else "normal",
                        color=_run_color(j), clip_on=False)
    ax.set_title(name, fontsize=11 if big else title_size)
    from matplotlib.ticker import MaxNLocator
    ax.xaxis.set_major_locator(MaxNLocator(nbins=2 if not big else 8, min_n_ticks=2))
    ax.tick_params(axis="x", labelsize=7 if not big else 9)
    ax.set_yticks(ys)
    ax.set_yticklabels(
        [f"{r.run_id}  {r.status}" for r in runs] if (big and n > 1) else [""] * n,
        fontsize=8,
    )
    ax.set_ylim(-0.55, n - 0.45)
    ax.grid(axis="y", visible=False)
    vals = [float(getattr(r.final, name)) for r in runs if getattr(r.final, name) is not None]
    if vals:
        lo, hi = min(vals), max(vals)
        pad = max((hi - lo) * 0.22, abs(hi) * 0.06, 1e-6)
        ax.set_xlim(lo - pad, hi + pad * (1.7 if big else 3.2))  # room for value labels


def _page_title(fig, text: str) -> None:
    fig.suptitle(text, x=0.02, y=0.985, ha="left", va="top", fontsize=11, fontweight="bold")


def _title_for(ev: CanonicalEvidence) -> str:
    return "  |  ".join(f"{r.run_id} {r.status}" for r in ev.runs)


_SUMMARY_COLS = 6


def _summary_figure(ev):
    runs, n = ev.runs, len(ev.runs)
    # Every COMPARE_SCALAR gets a panel. The row count is computed, never
    # hardcoded: a truncated grid would silently show a final value in Text and
    # not in Vision, which is exactly the asymmetry the parity contract forbids.
    rows = -(-len(COMPARE_SCALARS) // _SUMMARY_COLS)
    fig = plt.figure(
        figsize=(11.0, 3.1 + 1.35 * rows + 0.28 * max(0, n - 1)), dpi=DPI
    )
    gs = fig.add_gridspec(
        1 + rows, _SUMMARY_COLS,
        height_ratios=[1.9] + [1.0] * rows,
        left=0.18 if n > 1 else 0.07, right=0.95,
        top=0.88, bottom=0.07, hspace=0.8, wspace=0.9,
    )
    _scalar_dots(fig.add_subplot(gs[0, :]), runs, "research_val_loss", big=True)
    for i, name in enumerate(COMPARE_SCALARS):
        _scalar_dots(fig.add_subplot(gs[1 + i // _SUMMARY_COLS, i % _SUMMARY_COLS]),
                     runs, name)
    _page_title(fig, _title_for(ev))
    return fig


def _dynamics_figure(ev):
    runs = ev.runs
    fig = plt.figure(figsize=(11.0, 6.6), dpi=DPI)
    gs = fig.add_gridspec(3, 1, height_ratios=[2.4, 1.0, 1.3],
                          left=0.09, right=0.80, top=0.86, bottom=0.09, hspace=0.32)
    ax_loss = fig.add_subplot(gs[0])
    _plot_field(ax_loss, runs, ev.x_axis, "train_loss_mean", envelope="train_loss_max")
    _plot_field(ax_loss, runs, ev.x_axis, "probe_loss", markers="diamond", log_ok=False)
    ax_loss.set_ylabel("train_loss_mean / train_loss_max\nprobe_loss", fontsize=9)
    _secondary_axis(ax_loss, runs, ev.x_axis)
    # The legend states the encoding as well as the runs.
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    handles = [Line2D([], [], color=_run_color(j), lw=1.7, label=r.run_id) for j, r in enumerate(runs)]
    handles += [
        Line2D([], [], color=MUTED, lw=1.7, label="train_loss_mean"),
        Patch(facecolor=MUTED, alpha=0.25, label="train_loss_max (band)"),
        Line2D([], [], color=MUTED, marker="D", linestyle="none", markerfacecolor="white",
               markeredgewidth=1.3, ms=4.2, label="probe_loss"),
    ]
    # Outside the axes: a legend placed "best" still lands on data for flat runs.
    ax_loss.legend(handles=handles, fontsize=7.5, loc="upper left", bbox_to_anchor=(1.01, 1.0),
                   borderaxespad=0.0)
    _plot_field(fig.add_subplot(gs[1], sharex=ax_loss), runs, ev.x_axis, "lr", compact=True)
    ax_gn = fig.add_subplot(gs[2], sharex=ax_loss)
    _plot_field(ax_gn, runs, ev.x_axis, "grad_norm_mean", envelope="grad_norm_max", compact=True)
    ax_gn.set_xlabel(_xlabel(ev.x_axis))
    _page_title(fig, _title_for(ev))
    return fig


def _systems_figure(ev):
    runs = ev.runs
    fig = plt.figure(figsize=(11.0, 6.0), dpi=DPI)
    gs = fig.add_gridspec(2, 2, left=0.09, right=0.96, top=0.85, bottom=0.10,
                          hspace=0.45, wspace=0.26)
    for i, name in enumerate(("tok_per_sec_mean", "dt_ms_mean", "n_steps", "update_ratio_mean")):
        ax = fig.add_subplot(gs[i // 2, i % 2])
        _plot_field(ax, runs, ev.x_axis, name, compact=True,
                    markers="dot" if name == "n_steps" else None)
        if i < 2:
            _secondary_axis(ax, runs, ev.x_axis)
        else:
            ax.set_xlabel(_xlabel(ev.x_axis), fontsize=9)
    _page_title(fig, _title_for(ev))
    return fig


_PAGE_BUILDERS = {
    "summary": _summary_figure,
    "dynamics": _dynamics_figure,
    "systems": _systems_figure,
}


def build_figures(ev: CanonicalEvidence) -> list[tuple[str, Any]]:
    """Fixed three-page set, always in VISION_PAGES order."""
    with plt.rc_context(_RC):
        return [(name, _PAGE_BUILDERS[name](ev)) for name in VISION_PAGES]


def build_figure(ev: CanonicalEvidence, page: str = "dynamics"):
    if page not in VISION_PAGES:
        raise ValueError(f"unknown page: {page}")
    with plt.rc_context(_RC):
        return _PAGE_BUILDERS[page](ev)


def render_vision(ev: CanonicalEvidence, path: Path) -> list[Path]:
    stem = Path(path)
    if stem.suffix.lower() == ".png":
        stem = stem.with_suffix("")
    stem.parent.mkdir(parents=True, exist_ok=True)
    paths: list[Path] = []
    for name, fig in build_figures(ev):
        out = Path(f"{stem}_{name}.png")
        fig.savefig(out, dpi=DPI, metadata=_PNG_METADATA)
        plt.close(fig)
        paths.append(out)
    return paths


def render(condition: str, ev: CanonicalEvidence, artifact: Path) -> dict:
    """The only place in the harness where the condition changes behaviour."""
    if condition == "text":
        text = render_text(ev)
        artifact = Path(artifact).with_suffix(".txt")
        artifact.parent.mkdir(parents=True, exist_ok=True)
        artifact.write_text(text)
        return {"kind": "text", "text": text, "path": str(artifact), "paths": [str(artifact)]}
    if condition == "vision":
        paths = render_vision(ev, artifact)
        return {
            "kind": "image",
            "text": VISION_STATUS,
            "path": str(paths[0]),
            "paths": [str(p) for p in paths],
        }
    raise ValueError(f"unknown condition: {condition}")
