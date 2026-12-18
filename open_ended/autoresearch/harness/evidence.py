"""Text vs Vision: one canonical run record, two renderers. Sole scientific condition branch."""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec

EVIDENCE_SCHEMA_VERSION = 6
# Visual treatment of the v6 canonical record. Does not change schema or Text.
VISION_RENDERER_VERSION = 2
MAX_RUN_IDS = 5
VISION_STATUS = "Evidence rendered successfully."
# Fixed page order for every Vision inspect. Always emit all three.
VISION_PAGES = ("summary", "dynamics", "systems")
DASH = "—"
X_AXES = ("progress", "step")
# Trajectory fields plotted one-per-panel. Not equally weighted in the figure.
PANEL_FIELDS = (
    "train_loss_ema",
    "lrm",
    "tok_per_sec",
    "dt_ms",
    "epoch",
    "remaining_seconds",
)
FINAL_FIELDS = (
    "val_bpb",
    "training_seconds",
    "total_seconds",
    "peak_vram_mb",
    "total_tokens_M",
    "num_steps",
    "num_params_M",
    "depth",
)
# Compact comparison dots (val_bpb has its own panel).
COMPARE_SCALARS = (
    "training_seconds",
    "total_seconds",
    "peak_vram_mb",
    "total_tokens_M",
    "num_steps",
    "num_params_M",
    "depth",
)
DPI = 160
COLORS = ("#0072B2", "#E69F00", "#009E73", "#CC79A7", "#56B4E9", "#D55E00", "#000000", "#F0E442")
MUTED = "#5B5B5B"


class QueryError(ValueError):
    pass


def _fmt_float(value: float, spec: str) -> float:
    return float(format(float(value), spec))


def _fmt_int(value: float) -> int:
    return int(float(format(float(value), ".0f")))


def make_step_record(
    step: int,
    progress_pct: float,
    train_loss_ema: float,
    lrm: float,
    dt_ms: float,
    tok_per_sec: float,
    epoch: float,
    remaining_seconds: float,
) -> StepRecord:
    """Quantize one step to the precision of Karpathy's printed training line."""
    return StepRecord(
        step=int(step),
        progress_pct=_fmt_float(progress_pct, ".1f"),
        train_loss_ema=_fmt_float(train_loss_ema, ".6f"),
        lrm=_fmt_float(lrm, ".2f"),
        dt_ms=float(_fmt_int(dt_ms)),
        tok_per_sec=float(int(round(float(tok_per_sec)))),
        epoch=float(epoch),
        remaining_seconds=float(_fmt_int(remaining_seconds)),
    )


@dataclass(frozen=True)
class StepRecord:
    step: int
    progress_pct: float
    train_loss_ema: float
    lrm: float
    dt_ms: float
    tok_per_sec: float
    epoch: float
    remaining_seconds: float


@dataclass(frozen=True)
class FinalMetrics:
    val_bpb: float | None = None
    training_seconds: float | None = None
    total_seconds: float | None = None
    peak_vram_mb: float | None = None
    total_tokens_M: float | None = None
    num_steps: float | None = None
    num_params_M: float | None = None
    depth: float | None = None


@dataclass
class RunRecord:
    """Private scored-run store. val_bpb_private may keep evaluator full precision."""

    run_id: str
    status: str = "unknown"
    steps: tuple[StepRecord, ...] = ()
    final: FinalMetrics = field(default_factory=FinalMetrics)
    val_bpb_private: float | None = None


@dataclass(frozen=True)
class RunEvidence:
    run_id: str
    status: str
    steps: tuple[StepRecord, ...]
    final: FinalMetrics


@dataclass(frozen=True)
class CanonicalEvidence:
    runs: tuple[RunEvidence, ...]
    x_axis: str

    def fingerprint(self) -> str:
        payload: dict[str, Any] = {
            "runs": [asdict(r) for r in self.runs],
            "x_axis": self.x_axis,
        }
        blob = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
        return hashlib.sha256(blob).hexdigest()


def quantize_final(raw: dict[str, float], val_bpb_private: float | None = None) -> FinalMetrics:
    def q(name: str, spec: str | None = None, integer: bool = False) -> float | None:
        if name not in raw or raw[name] is None:
            return None
        if integer:
            return float(_fmt_int(raw[name]))
        assert spec is not None
        return _fmt_float(raw[name], spec)

    val = val_bpb_private if val_bpb_private is not None else raw.get("val_bpb")
    return FinalMetrics(
        val_bpb=_fmt_float(val, ".6f") if val is not None else None,
        training_seconds=q("training_seconds", ".1f"),
        total_seconds=q("total_seconds", ".1f"),
        peak_vram_mb=q("peak_vram_mb", ".1f"),
        total_tokens_M=q("total_tokens_M", ".1f"),
        num_steps=q("num_steps", integer=True),
        num_params_M=q("num_params_M", ".1f"),
        depth=q("depth", integer=True),
    )


def displayed_val_bpb(rec: RunRecord) -> float | None:
    if rec.val_bpb_private is not None:
        return _fmt_float(rec.val_bpb_private, ".6f")
    return rec.final.val_bpb


def _agent_facing_evidence(rec: RunRecord) -> RunEvidence:
    """Invalid/failed runs expose status only — no usable val_bpb or trajectory."""
    if rec.status == "completed":
        final = quantize_final(asdict(rec.final), rec.val_bpb_private)
        return RunEvidence(run_id=rec.run_id, status=rec.status, steps=tuple(rec.steps), final=final)
    return RunEvidence(run_id=rec.run_id, status=rec.status, steps=(), final=FinalMetrics())


def inspect_query(
    store: dict[str, RunRecord],
    run_ids: list[str],
    x_axis: str = "progress",
) -> CanonicalEvidence:
    if x_axis not in X_AXES:
        raise QueryError(f"x_axis must be 'progress' or 'step', got {x_axis!r}")
    if not run_ids:
        raise QueryError("run_ids must be non-empty")
    if len(run_ids) != len(set(run_ids)):
        raise QueryError("duplicate run_ids")
    if len(run_ids) > MAX_RUN_IDS:
        raise QueryError(f"at most {MAX_RUN_IDS} run_ids")
    runs: list[RunEvidence] = []
    for run_id in run_ids:
        if run_id not in store:
            raise QueryError(f"unknown run_id: {run_id}")
        runs.append(_agent_facing_evidence(store[run_id]))
    return CanonicalEvidence(runs=tuple(runs), x_axis=x_axis)


def format_final_value(name: str, value: float | None) -> str:
    if value is None:
        return DASH
    if name == "val_bpb":
        return f"{value:.6f}"
    if name in ("training_seconds", "total_seconds", "peak_vram_mb", "total_tokens_M", "num_params_M"):
        return f"{value:.1f}"
    if name in ("num_steps", "depth"):
        return str(int(value))
    return f"{value}"


def summary_pairs(run: RunEvidence) -> list[tuple[str, str]]:
    pairs = [("status", run.status)]
    for name in FINAL_FIELDS:
        pairs.append((name, format_final_value(name, getattr(run.final, name))))
    return pairs


def _fmt_epoch(value: float) -> str:
    if value == int(value):
        return str(int(value))
    return f"{value:g}"


def _history_row(s: StepRecord) -> str:
    return (
        f"{s.step:<6d} {s.progress_pct:<13.1f} {s.train_loss_ema:<16.6f} {s.lrm:<6.2f} "
        f"{int(s.dt_ms):<8d} {int(s.tok_per_sec):<12d} {_fmt_epoch(s.epoch):<8} "
        f"{int(s.remaining_seconds)}"
    )


def _final_block(run: RunEvidence) -> list[str]:
    rows = summary_pairs(run)
    width = max(len(k) for k, _ in rows)
    return [f"{k:<{width}} {v}" for k, v in rows]


def _history_table(runs: tuple[RunEvidence, ...]) -> list[str]:
    headers = (
        "run", "status", "val_bpb", "training_seconds", "total_seconds",
        "peak_vram_mb", "total_tokens_M", "num_steps", "num_params_M", "depth",
    )
    rows: list[list[str]] = [list(headers)]
    for run in runs:
        f = run.final
        rows.append([
            run.run_id,
            run.status,
            format_final_value("val_bpb", f.val_bpb),
            format_final_value("training_seconds", f.training_seconds),
            format_final_value("total_seconds", f.total_seconds),
            format_final_value("peak_vram_mb", f.peak_vram_mb),
            format_final_value("total_tokens_M", f.total_tokens_M),
            format_final_value("num_steps", f.num_steps),
            format_final_value("num_params_M", f.num_params_M),
            format_final_value("depth", f.depth),
        ])
    widths = [max(len(r[i]) for r in rows) for i in range(len(headers))]
    lines = []
    for r in rows:
        lines.append("  ".join(cell.ljust(widths[i]) for i, cell in enumerate(r)))
    return lines


_HIST_HDR = (
    "step   progress_pct  train_loss_ema   lrm    "
    "dt_ms    tok_per_sec   epoch    remaining_seconds"
)


def _history_block(run: RunEvidence) -> list[str]:
    lines = ["TRAINING HISTORY"]
    if run.steps:
        lines.append(_HIST_HDR)
        lines.extend(_history_row(s) for s in run.steps)
    else:
        lines.append("(no step records)")
    return lines


def render_text(ev: CanonicalEvidence) -> str:
    lines: list[str] = []
    if len(ev.runs) > 1:
        lines.append("EXPERIMENT HISTORY")
        lines.extend(_history_table(ev.runs))
        lines.append("")
        for run in ev.runs:
            lines.append(f"RUN {run.run_id}")
            lines.append("")
            lines.append("FINAL SUMMARY")
            lines.extend(_final_block(run))
            lines.append("")
        for run in ev.runs:
            lines.append(f"RUN {run.run_id}")
            lines.append("")
            lines.extend(_history_block(run))
            lines.append("")
        return "\n".join(lines).rstrip() + "\n"
    run = ev.runs[0]
    lines.append(f"RUN {run.run_id}")
    lines.append("")
    lines.append("FINAL SUMMARY")
    lines.extend(_final_block(run))
    lines.append("")
    lines.extend(_history_block(run))
    lines.append("")
    return "\n".join(lines).rstrip() + "\n"


def _xs(run: RunEvidence, x_axis: str) -> list[float]:
    if x_axis == "step":
        return [float(s.step) for s in run.steps]
    return [float(s.progress_pct) for s in run.steps]


def _xlabel(x_axis: str) -> str:
    return "step" if x_axis == "step" else "training progress (%)"


def _style() -> None:
    plt.rcParams.update({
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
    })


def _run_color(index: int) -> str:
    return COLORS[index % len(COLORS)]


def _use_log(runs: tuple[RunEvidence, ...], field: str) -> bool:
    vals = [float(getattr(s, field)) for run in runs for s in run.steps if getattr(s, field) > 0]
    if len(vals) < 2:
        return False
    return (max(vals) / max(min(vals), 1e-9)) >= 10


def _warmup_count(run: RunEvidence) -> int:
    """Prefix of compile/warmup steps: dt_ms stays well above the later median."""
    dts = [float(s.dt_ms) for s in run.steps]
    if len(dts) < 3:
        return 0
    tail = dts[max(1, len(dts) // 5):]
    med = sorted(tail)[len(tail) // 2]
    if med <= 0:
        return 0
    n = 0
    for dt in dts:
        if dt >= 3.0 * med:
            n += 1
        else:
            break
    return n


def _warmup_xmax(runs: tuple[RunEvidence, ...], x_axis: str) -> float | None:
    xmax = None
    for run in runs:
        w = _warmup_count(run)
        if w <= 0:
            continue
        xs = _xs(run, x_axis)
        if not xs:
            continue
        span = 100.0 if x_axis == "progress" else max(xs[-1], 1.0)
        if w < len(xs) and xs[w] > xs[w - 1]:
            cand = xs[w]
        else:
            cand = max(span * 0.025, 1.0 if x_axis == "progress" else span * 0.025)
        xmax = cand if xmax is None else max(xmax, cand)
    return xmax


def _shade_warmup(ax, xmax: float | None, *, label: bool = False) -> None:
    if xmax is None or xmax <= 0:
        return
    left = ax.get_xlim()[0]
    ax.axvspan(left, xmax, color="#B0B0B0", alpha=0.14, zorder=0, lw=0)
    if label:
        ax.text(
            min(xmax * 0.5, xmax),
            0.97,
            "warmup",
            transform=ax.get_xaxis_transform(),
            ha="center",
            va="top",
            fontsize=7,
            color=MUTED,
            clip_on=False,
        )


def _steady_ylim(ax, runs: tuple[RunEvidence, ...], field: str) -> None:
    ys: list[float] = []
    for run in runs:
        w = _warmup_count(run)
        ys.extend(float(getattr(s, field)) for s in run.steps[w:])
    if not ys:
        return
    lo, hi = min(ys), max(ys)
    if hi <= lo:
        pad = abs(hi) * 0.06 + 1.0
        ax.set_ylim(lo - pad, hi + pad)
        return
    pad = (hi - lo) * 0.14
    ax.set_ylim(lo - pad, hi + pad)


def _fmt_series_value(field: str, value: float) -> str:
    if field == "train_loss_ema":
        return f"{value:.4f}"
    if field == "lrm":
        return f"{value:.2f}"
    if field in ("dt_ms", "tok_per_sec", "remaining_seconds"):
        return str(int(round(value)))
    if field == "epoch":
        return _fmt_epoch(value)
    return f"{value:g}"


def _local_xlim(field: str, vals: list[float]) -> tuple[float, float]:
    """Tight window around displayed values. Extra room on the right for labels."""
    lo, hi = min(vals), max(vals)
    if field == "val_bpb":
        pad = max(0.012, (hi - lo) * 0.22 if hi != lo else 0.012)
        return lo - pad, hi + pad * 1.65
    if field == "depth":
        pad = max(1.2, (hi - lo) * 0.35 if hi != lo else 1.2)
        return lo - pad, hi + pad * 1.55
    if hi == lo:
        mag = abs(lo)
        pad = max(mag * 0.06, 1.0 if mag >= 10 else max(mag * 0.08, 0.4))
        return lo - pad, hi + pad * 1.55
    pad = (hi - lo) * 0.22
    return lo - pad, hi + pad * 1.7


def _plot_field(
    ax,
    runs: tuple[RunEvidence, ...],
    field: str,
    x_axis: str,
    *,
    compact: bool = False,
    annotate_end: bool = False,
    log_ok: bool | None = None,
    shade_warmup: bool = False,
    warmup_label: bool = False,
    steady_ylim: bool = False,
) -> None:
    if log_ok is None:
        log_ok = field == "dt_ms" and _use_log(runs, field)
    lw = 1.15 if compact else 1.7
    for j, run in enumerate(runs):
        color = _run_color(j)
        xs = _xs(run, x_axis)
        ys = [float(getattr(s, field)) for s in run.steps]
        if not xs:
            continue
        ax.plot(xs, ys, color=color, linewidth=lw, solid_capstyle="round", zorder=2)
        ax.scatter(xs[-1], ys[-1], color=color, s=14 if compact else 22, zorder=3, linewidths=0)
        if annotate_end:
            ax.annotate(
                _fmt_series_value(field, ys[-1]),
                xy=(xs[-1], ys[-1]),
                xytext=(7, 0),
                textcoords="offset points",
                color=color,
                fontsize=7 if compact else 8,
                fontweight="bold",
                va="center",
                clip_on=False,
                annotation_clip=False,
            )
    ylabel = f"{field} (log)" if log_ok else field
    ax.set_ylabel(ylabel, fontsize=8 if compact else 9)
    if log_ok:
        ax.set_yscale("log")
    if x_axis == "progress":
        ax.set_xlim(0.0, 100.0)
    if shade_warmup:
        _shade_warmup(ax, _warmup_xmax(runs, x_axis), label=warmup_label)
    if steady_ylim:
        _steady_ylim(ax, runs, field)
    ax.tick_params(axis="both", labelsize=7 if compact else 8)
    if compact:
        ax.tick_params(axis="x", labelbottom=False)
        ax.tick_params(axis="y", labelsize=7)


def _plot_dt_inset(ax, runs: tuple[RunEvidence, ...], x_axis: str) -> None:
    for j, run in enumerate(runs):
        w = _warmup_count(run)
        xs = _xs(run, x_axis)[w:]
        ys = [float(s.dt_ms) for s in run.steps[w:]]
        if not xs:
            continue
        color = _run_color(j)
        ax.plot(xs, ys, color=color, linewidth=1.35, solid_capstyle="round")
        ax.scatter(xs[-1], ys[-1], color=color, s=14, zorder=3, linewidths=0)
    ax.set_ylabel("dt_ms (post-warmup)", fontsize=8)
    ax.tick_params(axis="both", labelsize=7)
    if x_axis == "progress":
        ax.set_xlim(0.0, 100.0)
    _steady_ylim(ax, runs, "dt_ms")


def _bpb_dots(ax, runs: tuple[RunEvidence, ...]) -> None:
    n = len(runs)
    ys = list(range(n - 1, -1, -1))
    for y, run, j in zip(ys, runs, range(n)):
        color = _run_color(j)
        val = run.final.val_bpb
        if val is None:
            ax.plot([0], [y], marker="x", color=color, markersize=8)
            ax.annotate(
                DASH,
                xy=(0, y),
                xytext=(8, 0),
                textcoords="offset points",
                color=color,
                va="center",
                fontsize=9,
                fontweight="bold",
                clip_on=False,
                annotation_clip=False,
            )
        else:
            ax.scatter([val], [y], s=78, color=color, zorder=3, linewidths=0)
            ax.annotate(
                format_final_value("val_bpb", val),
                xy=(val, y),
                xytext=(8, 0),
                textcoords="offset points",
                color=color,
                va="center",
                fontsize=9 if n <= 4 else 8,
                fontweight="bold",
                clip_on=False,
                annotation_clip=False,
            )
    ax.set_yticks(ys)
    if n == 1:
        ax.set_yticklabels([])
        ax.tick_params(axis="y", length=0)
    else:
        ax.set_yticklabels([f"{r.run_id}  {r.status}" for r in runs], fontsize=9)
    ax.set_xlabel("")
    ax.set_ylabel("")
    ax.set_title("val_bpb", fontsize=11, pad=3)
    ax.grid(True, axis="x")
    ax.grid(False, axis="y")
    xs = [r.final.val_bpb for r in runs if r.final.val_bpb is not None]
    if xs:
        ax.set_xlim(*_local_xlim("val_bpb", xs))
    ax.set_ylim(-0.45, n - 0.35)
    ax.tick_params(axis="x", labelsize=8)


def _scalar_dots(ax, runs: tuple[RunEvidence, ...], field: str) -> None:
    n = len(runs)
    ys = list(range(n - 1, -1, -1))
    vals: list[float] = []
    ms = 36 if n <= 4 else 28
    fs = 7 if n <= 4 else 6.5
    for y, run, j in zip(ys, runs, range(n)):
        color = _run_color(j)
        raw = getattr(run.final, field)
        label = format_final_value(field, raw)
        if raw is None:
            ax.plot([0], [y], marker="x", color=color, markersize=6)
            ax.annotate(
                DASH,
                xy=(0, y),
                xytext=(5, 0),
                textcoords="offset points",
                fontsize=fs,
                color=color,
                va="center",
                fontweight="bold",
                clip_on=False,
                annotation_clip=False,
            )
        else:
            vals.append(float(raw))
            ax.scatter([raw], [y], s=ms, color=color, zorder=3, linewidths=0)
            ax.annotate(
                label,
                xy=(raw, y),
                xytext=(5, 0),
                textcoords="offset points",
                fontsize=fs,
                color=color,
                va="center",
                fontweight="bold",
                clip_on=False,
                annotation_clip=False,
            )
    ax.set_yticks(ys)
    ax.set_yticklabels([])
    ax.tick_params(axis="y", length=0)
    ax.set_title(field, fontsize=8, pad=2)
    ax.set_xlabel("")
    ax.tick_params(axis="x", labelsize=7)
    ax.grid(True, axis="x")
    ax.grid(False, axis="y")
    ax.set_ylim(-0.55, n - 0.45)
    if vals:
        ax.set_xlim(*_local_xlim(field, vals))


def _legend_handles(n: int):
    return [plt.Line2D([0], [0], color=_run_color(j), linewidth=1.7) for j in range(n)]


def _share_x(axes, x_axis: str) -> None:
    xlabel = _xlabel(x_axis)
    for ax in axes[:-1]:
        ax.tick_params(axis="x", labelbottom=False)
        ax.set_xlabel("")
    axes[-1].set_xlabel(xlabel)
    axes[-1].tick_params(axis="x", labelbottom=True)


def _page_title(fig, text: str) -> None:
    fig.suptitle(text, x=0.02, y=0.985, ha="left", va="top", fontsize=11, fontweight="bold")


def _summary_figure(ev: CanonicalEvidence):
    n = len(ev.runs)
    if n == 1:
        height, height_ratios, left = 4.15, [1.7, 1.0], 0.07
    elif n == 2:
        height, height_ratios, left = 4.45, [1.9, 0.95], 0.18
    else:
        height = min(6.5, 4.7 + 0.26 * (n - 2))
        height_ratios, left = [2.35, 0.92], 0.18
    fig = plt.figure(figsize=(11.0, height), dpi=DPI)
    gs = GridSpec(
        2, 7, figure=fig,
        height_ratios=height_ratios,
        hspace=0.36, wspace=0.36,
        left=left, right=0.97, top=0.90, bottom=0.13,
    )
    if n == 1:
        run = ev.runs[0]
        _page_title(fig, f"summary  ·  {run.run_id}  ·  {run.status}")
    else:
        _page_title(fig, f"summary  ·  {n} runs")
    bpb = fig.add_subplot(gs[0, :])
    _bpb_dots(bpb, ev.runs)
    for i, field in enumerate(COMPARE_SCALARS):
        ax = fig.add_subplot(gs[1, i])
        _scalar_dots(ax, ev.runs, field)
    return fig


def _dynamics_figure(ev: CanonicalEvidence):
    n = len(ev.runs)
    fig = plt.figure(figsize=(11.0, 6.2), dpi=DPI)
    gs = GridSpec(
        2, 1, figure=fig,
        height_ratios=[2.55, 1.12],
        hspace=0.16,
        left=0.10, right=0.82, top=0.91, bottom=0.09,
    )
    if n == 1:
        _page_title(fig, f"dynamics  ·  {ev.runs[0].run_id}  ·  {ev.runs[0].status}")
    else:
        _page_title(fig, f"dynamics  ·  {n} runs")
    loss = fig.add_subplot(gs[0, 0])
    lrm = fig.add_subplot(gs[1, 0], sharex=loss)
    _plot_field(loss, ev.runs, "train_loss_ema", ev.x_axis, annotate_end=(n == 1))
    _plot_field(lrm, ev.runs, "lrm", ev.x_axis, annotate_end=(n == 1))
    if n > 1:
        loss.legend(
            _legend_handles(n),
            [r.run_id for r in ev.runs],
            loc="upper right",
            fontsize=8,
            ncol=min(n, 4),
        )
    _share_x([loss, lrm], ev.x_axis)
    return fig


def _systems_figure(ev: CanonicalEvidence):
    n = len(ev.runs)
    has_warmup = any(_warmup_count(r) > 0 for r in ev.runs)
    fig = plt.figure(figsize=(11.0, 6.15 if has_warmup else 5.55), dpi=DPI)
    if n == 1:
        _page_title(fig, f"systems  ·  {ev.runs[0].run_id}  ·  {ev.runs[0].status}")
    else:
        _page_title(fig, f"systems  ·  {n} runs")
    if has_warmup:
        gs = GridSpec(
            3, 2, figure=fig,
            height_ratios=[2.05, 1.05, 0.55],
            hspace=0.34, wspace=0.28,
            left=0.10, right=0.88, top=0.90, bottom=0.08,
        )
        tok = fig.add_subplot(gs[0:2, 0])
        dt = fig.add_subplot(gs[0, 1])
        inset = fig.add_subplot(gs[1, 1])
        epoch = fig.add_subplot(gs[2, 0], sharex=tok)
        remain = fig.add_subplot(gs[2, 1], sharex=dt)
    else:
        gs = GridSpec(
            2, 2, figure=fig,
            height_ratios=[2.35, 0.58],
            hspace=0.32, wspace=0.28,
            left=0.10, right=0.88, top=0.90, bottom=0.08,
        )
        tok = fig.add_subplot(gs[0, 0])
        dt = fig.add_subplot(gs[0, 1])
        epoch = fig.add_subplot(gs[1, 0], sharex=tok)
        remain = fig.add_subplot(gs[1, 1], sharex=dt)
        inset = None
    dt_log = _use_log(ev.runs, "dt_ms")
    _plot_field(
        tok, ev.runs, "tok_per_sec", ev.x_axis,
        shade_warmup=True, warmup_label=True, steady_ylim=True,
    )
    _plot_field(
        dt, ev.runs, "dt_ms", ev.x_axis,
        log_ok=dt_log, shade_warmup=True,
    )
    if inset is not None:
        _plot_dt_inset(inset, ev.runs, ev.x_axis)
    _plot_field(epoch, ev.runs, "epoch", ev.x_axis, compact=True)
    _plot_field(remain, ev.runs, "remaining_seconds", ev.x_axis, compact=True)
    if n > 1:
        tok.legend(
            _legend_handles(n),
            [r.run_id for r in ev.runs],
            loc="lower right",
            fontsize=7,
            ncol=min(n, 4),
        )
    _share_x([tok, epoch], ev.x_axis)
    _share_x([dt, remain], ev.x_axis)
    return fig


def build_figures(ev: CanonicalEvidence) -> list[tuple[str, object]]:
    """Fixed three-page Vision set. Scalars labeled on the plots, not in a side dump."""
    _style()
    return [
        ("summary", _summary_figure(ev)),
        ("dynamics", _dynamics_figure(ev)),
        ("systems", _systems_figure(ev)),
    ]


def build_figure(ev: CanonicalEvidence, page: str = "dynamics"):
    """Build one Vision page. Prefer build_figures for the full set."""
    if page not in VISION_PAGES:
        raise ValueError(f"page must be one of {VISION_PAGES}, got {page!r}")
    _style()
    if page == "summary":
        return _summary_figure(ev)
    if page == "dynamics":
        return _dynamics_figure(ev)
    return _systems_figure(ev)


def render_vision(ev: CanonicalEvidence, path: Path) -> list[Path]:
    """Write summary/dynamics/systems PNGs. `path` is a stem (suffix ignored)."""
    stem = Path(path)
    if stem.suffix.lower() == ".png":
        stem = stem.with_suffix("")
    stem.parent.mkdir(parents=True, exist_ok=True)
    paths: list[Path] = []
    for name, fig in build_figures(ev):
        out = Path(f"{stem}_{name}.png")
        fig.savefig(out, dpi=DPI)
        plt.close(fig)
        paths.append(out)
    return paths


def render(condition: str, ev: CanonicalEvidence, artifact: Path) -> dict:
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
