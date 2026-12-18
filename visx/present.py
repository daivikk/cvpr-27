"""Show a result as a table (Text) or as plots (Vision). Both draw on the same evidence."""
from __future__ import annotations

import io
import math
import threading
from functools import cache
from pathlib import Path

import yaml

from visx.space import Result

PALETTE = ["#0077BB", "#EE7733", "#009988", "#CC3311", "#33BBEE"]
INSET_COLOR = "#CC3311"
_LOCK = threading.Lock()  # pyplot is global state; concurrent renders change the layout


@cache
def spec() -> dict:
    return yaml.safe_load((Path(__file__).parent / "render.yaml").read_text())


def fmt(value: float | None) -> str:
    return "--" if value is None else f"{float(value):.4g}"


def header(result: Result, number: int | None, history: list[str] | None) -> str:
    """Experiment number, configuration and the run so far. Identical under Text and Vision."""
    ev = result.evidence
    parts = [f"Experiment {number}\n\n" if number is not None else ""]
    parts.append("Configuration  " + "  ".join(f"{k}={v}" for k, v in ev["config"]) + "\n")
    if history:
        parts.append("\n" + run_log(history))
    text = "".join(parts).rstrip()
    if not ev["objective_in_trajectory"]:  # RL: the held-out score is not on any curve
        text += f"\n\nThis trained policy achieved a held-out evaluation performance of {ev['summary'][0][1]}."
    return text


def run_log(history: list[str]) -> str:
    rows = [f"  {i}. {row}" for i, row in enumerate(history, start=1)]
    return "Experiments already run in this episode (do not repeat):\n" + "\n".join(rows) + "\n"


def text(result: Result, number: int | None = None, history: list[str] | None = None) -> str:
    out = [header(result, number, history), ""]
    for panel in result.evidence["panels"]:
        out.append(panel["title"].upper())
        if panel["note"]:
            out.append(panel["note"])
        out += _table(panel) + [""]
    return "\n".join(out).rstrip() + "\n"


def vision(result: Result, number: int | None = None, history: list[str] | None = None) -> tuple[str, bytes]:
    """The message text and the PNG. The text carries no measurement except RL's held-out score."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    with _LOCK:
        fig = _figure(result, number)
        buf = io.BytesIO()
        try:
            fig.savefig(buf, format="png", dpi=spec()["figure"]["dpi"], bbox_inches="tight", pad_inches=0.08)
        finally:
            plt.close(fig)
    return header(result, number, history) + "\n", buf.getvalue()


def _table(panel: dict) -> list[str]:
    cols = [panel["x_label"]]
    for s in panel["series"]:
        cols += [s["name"]] + [f"{s['name']}_{k}" for k in ("sd", "n") if s[k] is not None]
    rows = []
    for i, x in enumerate(panel["series"][0]["x"]):
        row = [fmt(x)]
        for s in panel["series"]:
            row.append(fmt(s["mean"][i]))
            if s["sd"] is not None:
                row.append(fmt(s["sd"][i]))
            if s["n"] is not None:
                row.append(str(s["n"][i]))
        rows.append(row)
    widths = [max(len(r[c]) for r in [cols, *rows]) for c in range(len(cols))]
    return ["  ".join(c.ljust(widths[i]) for i, c in enumerate(r)).rstrip() for r in [cols, *rows]]


def _bounds(series: list[dict]) -> tuple[float, float]:
    lo, hi = math.inf, -math.inf
    for s in series:
        for i, m in enumerate(s["mean"]):
            if m is not None:
                d = 0.0 if s["sd"] is None or s["sd"][i] is None else s["sd"][i]
                lo, hi = min(lo, m - d), max(hi, m + d)
    return lo, hi


def _round_out(value: float, down: bool) -> float:
    """Round to 4 significant digits, away from the data."""
    if value == 0.0:
        return 0.0
    step = 10.0 ** (math.floor(math.log10(abs(value))) - 3)
    return (math.floor if down else math.ceil)(value / step) * step


def _autoscale(series: list[dict]) -> tuple[float, float]:
    lo, hi = _bounds(series)
    frac = spec()["autoscale"]["pad_fraction"]
    pad = frac * (hi - lo) if hi > lo else max(abs(hi) * frac, 1e-9)
    return _round_out(lo - pad, down=True), _round_out(hi + pad, down=False)


def _xlim(space: str, panel: dict) -> tuple[float, float]:
    if space in spec()["axes"]:
        return spec()["axes"][space]["x"]
    xs = [x for s in panel["series"] for x in s["x"]]
    return min(xs), max(xs)


def _ylim(space: str, panel: dict) -> tuple[float, float]:
    if spec()["axis_policy"].get(space, "auto") == "auto":
        return _autoscale(panel["series"])
    lo, hi = spec()["axes"][space]["y"][panel["key"]]
    got_lo, got_hi = _bounds(panel["series"])
    if got_lo < lo or got_hi > hi:
        raise ValueError(f"{space}/{panel['key']}: data [{got_lo}, {got_hi}] outside fixed axis [{lo}, {hi}]")
    return lo, hi


def _zoom(space: str, panel: dict) -> dict | None:
    """Limits for an inset that zooms past the initial spike of a curve, or None."""
    cfg = spec()["autoscale"]["inset"]
    if panel["key"] not in cfg["panels"] or spec()["axis_policy"].get(space, "auto") != "auto":
        return None
    first = panel["series"][0]
    present = [i for i, m in enumerate(first["mean"]) if m is not None]
    if first["kind"] != "grid" or len(present) < cfg["min_points"] + 2 or first["x"][present[-1]] <= cfg["x_cut"]:
        return None
    bulk = []
    for s in panel["series"]:
        mean = [None if m is None or x < cfg["x_cut"] else m for x, m in zip(s["x"], s["mean"])]
        if s["kind"] != "grid" or all(m is None for m in mean):
            return None
        bulk.append({**s, "mean": mean})
    kept = [i for i, m in enumerate(bulk[0]["mean"]) if m is not None]
    if len(kept) < cfg["min_points"]:
        return None
    full, part = _autoscale(panel["series"]), _autoscale(bulk)
    if full[1] - full[0] <= 0 or part[1] - part[0] <= 0 or (full[1] - full[0]) / (part[1] - part[0]) < cfg["spike_ratio"]:
        return None
    return {"panel": {**panel, "series": bulk}, "xlim": (0.0, float(bulk[0]["x"][kept[-1]])), "ylim": part}


def _figure(result: Result, number: int | None):
    import matplotlib.pyplot as plt

    space, ev, f = result.space, result.evidence, spec()["figure"]
    layout = spec()["layouts"].get(space, {})
    rc = {"font.family": f["font_family"], "font.size": f["font_size"], "axes.titlesize": f["title_size"],
          "axes.labelsize": f["label_size"], "xtick.labelsize": f["tick_size"], "ytick.labelsize": f["tick_size"],
          "figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white",
          "axes.spines.top": False, "axes.spines.right": False, "axes.axisbelow": True}
    size = (f["width_in"] + layout.get("extra_width_in", 0.0), f["height_in"] + layout.get("extra_height_in", 0.0))
    with plt.rc_context(rc):
        fig = plt.figure(figsize=size, dpi=f["dpi"], layout="constrained")
        for ax, panel in zip(_axes(fig, ev["panels"], layout), ev["panels"]):
            _draw(ax, panel, xlim=_xlim(space, panel), ylim=_ylim(space, panel),
                  x_ticks=spec()["axes"].get(space, {}).get("x_ticks"),
                  y_tick_step=layout.get("y_tick_step", {}).get(panel["key"]),
                  zero_line=panel["key"] in spec()["zero_line_panels"])
            if zoom := _zoom(space, panel):
                _inset(ax, zoom)
        if number is not None:
            fig.suptitle(f"Experiment {number}", fontsize=f["title_size"] + 1)
    return fig


def _axes(fig, panels: list[dict], layout: dict):
    """One panel per row, or the primary panel on top with the others side by side below it."""
    if "primary_panel" not in layout:
        return [fig.add_subplot(len(panels), 1, i + 1) for i in range(len(panels))]
    rest = [p for p in panels if p["key"] != layout["primary_panel"]]
    gs = fig.add_gridspec(2, max(len(rest), 1), height_ratios=layout["height_ratios"])
    by_key = {layout["primary_panel"]: fig.add_subplot(gs[0, :])}
    for col, p in enumerate(rest):
        by_key[p["key"]] = fig.add_subplot(gs[1, col])
    return [by_key[p["key"]] for p in panels]


def _inset(ax, zoom: dict) -> None:
    f = spec()["figure"]
    lo, hi = ax.get_ylim()
    line_top = 0.0 if hi <= lo else (zoom["ylim"][1] - lo) / (hi - lo)
    y0, height = 0.97 - 0.48, 0.48
    if y0 < line_top + 0.08:  # keep the inset above the flattened curve it explains
        y0 = min(line_top + 0.08, 0.50)
        height = 0.97 - y0
    axins = ax.inset_axes((0.54, y0, 0.44, height), zorder=6)
    _draw(axins, zoom["panel"], xlim=zoom["xlim"], ylim=zoom["ylim"], zero_line=True)
    axins.set_title("y-zoom (after init)", loc="left", pad=2, fontsize=f["tick_size"])
    axins.set_xlabel("")
    axins.set_ylabel("")
    axins.tick_params(labelsize=f["tick_size"] - 1)
    for spine in axins.spines.values():
        spine.set_visible(True)
        spine.set_color(INSET_COLOR)
        spine.set_linewidth(0.8)


def _draw(ax, panel: dict, *, xlim, ylim, x_ticks=None, y_tick_step=None, zero_line=False) -> None:
    from matplotlib.ticker import FixedLocator, MultipleLocator

    f, series = spec()["figure"], panel["series"]
    for color, s in zip(PALETTE * 2, series):
        label = s["name"] if len(series) > 1 else None
        if s["kind"] == "event":
            xs = [x for x, m in zip(s["x"], s["mean"]) if m is not None]
            ys = [m for m in s["mean"] if m is not None]
            errs = None if s["sd"] is None else [0.0 if d is None else d for d in s["sd"]]
            ax.errorbar(xs, ys, yerr=errs, fmt="o", color=color, markersize=f["event_marker_size"] ** 0.5,
                        capsize=f["event_capsize"], linestyle="none", label=label, zorder=3)
            continue
        for xs, ys, sds in _segments(s):  # gaps stay gaps
            ax.plot(xs, ys, color=color, lw=f["line_width"], zorder=3)
            if sds is not None:
                ax.fill_between(xs, [y - d for y, d in zip(ys, sds)], [y + d for y, d in zip(ys, sds)],
                                color=color, alpha=f["band_alpha"], lw=0, zorder=2)
        if label:
            ax.plot([], [], color=color, lw=f["line_width"], label=label)
    if zero_line:
        ax.axhline(0.0, color="#888888", lw=0.9, zorder=1)
    ax.set_xlim(float(xlim[0]), float(xlim[1]))
    ax.set_ylim(float(ylim[0]), float(ylim[1]))
    if x_ticks:
        ax.xaxis.set_major_locator(FixedLocator(list(x_ticks)))
    if y_tick_step:
        ax.yaxis.set_major_locator(MultipleLocator(float(y_tick_step)))
    ax.set_xlabel(panel["x_label"])
    ax.set_ylabel(panel["y_label"])
    ax.set_title(panel["title"] if not panel["note"] else f"{panel['title']}    {panel['note']}", loc="left", pad=5)
    ax.grid(True, axis="y", color="#d9d9d9", lw=0.6)
    if len(series) > 1:
        ax.legend(frameon=False, fontsize=f["tick_size"], loc="best")


def _segments(s: dict):
    xs, ys, sds = [], [], []
    for i, m in enumerate(s["mean"]):
        if m is None:
            if xs:
                yield xs, ys, (sds if s["sd"] is not None else None)
                xs, ys, sds = [], [], []
            continue
        xs.append(float(s["x"][i]))
        ys.append(float(m))
        if s["sd"] is not None:
            sds.append(0.0 if s["sd"][i] is None else float(s["sd"][i]))
    if xs:
        yield xs, ys, (sds if s["sd"] is not None else None)
