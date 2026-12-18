"""Canonical-evidence and renderer-parity tests.

These encode the parity contract (design doc section 9). If any of them fails,
the Text and Vision conditions are no longer receiving the same information and
the causal comparison is void.
"""

from __future__ import annotations

import hashlib
import sys
from dataclasses import fields
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from harness import evidence as ev  # noqa: E402

N_BINS = ev.N_BINS


def make_run(run_id="run_001", *, populated_every=1, research_val_loss=2.5,
             spike_bin=None, status="completed", start=5.0, end=3.0) -> ev.RunRecord:
    """A synthetic run with the real shape: N_BINS rows, 16 val points, and
    optional gaps so the missing-bin path is exercised."""
    bins = []
    ema = None
    for i in range(N_BINS):
        has_steps = (i % populated_every) == 0
        loss = start - (start - end) * (i / N_BINS) if has_steps else None
        if loss is not None:
            ema = loss if ema is None else 0.9 * ema + 0.1 * loss
        gn = 1.0 if has_steps else None
        gmax = (40.0 if i == spike_bin else 1.4) if has_steps else None
        raw = {
            "bin": i,
            "progress_pct": 100.0 * (i + 1) / N_BINS,
            "tokens_M": 50.0 * (i + 1) / N_BINS,
            "n_steps": 12 if has_steps else 0,
            "train_loss_mean": loss,
            "train_loss_max": None if loss is None else loss + 0.3,
            "train_loss_ema": ema,  # private-only field; must be dropped
            "probe_loss": (research_val_loss + 0.04 - 0.5 * (i / N_BINS)) if (i + 1) % 8 == 0 else None,
            "lr": 6e-4 * (1 - i / N_BINS) if has_steps else None,
            "grad_norm_mean": gn,
            "grad_norm_max": gmax,
            "dt_ms_mean": 120.0 if has_steps else None,
            "tok_per_sec_mean": 140000 if has_steps else None,
            "update_ratio_mean": 0.0012 if has_steps else None,
            "elapsed_s": 3.0 * (i + 1),  # private-only field; must be dropped
        }
        bins.append(ev.make_bin_record(raw))
    final = ev.quantize_final({
        "research_val_loss": research_val_loss,
        "training_seconds": 361.4, "eval_seconds": 38.2, "total_seconds": 455.9,
        "tokens_M": 50.0, "num_steps": 1526, "num_params_M": 30.1,
        "n_layer": 6, "n_embd": 384, "batch_tokens": 32768,
        "peak_vram_mb": 9123.5, "tok_per_sec_mean": 138300,
    }, research_val_loss_private=research_val_loss)
    return ev.RunRecord(run_id, status, tuple(bins), final, research_val_loss_private=research_val_loss)


@pytest.fixture
def store():
    return {
        "run_000": make_run("run_000", research_val_loss=3.10),
        "run_001": make_run("run_001", research_val_loss=2.87, spike_bin=40),
        "run_002": make_run("run_002", research_val_loss=2.95, populated_every=7),
        "run_bad": make_run("run_bad", status="invalid_budget", research_val_loss=0.01),
    }


# --- canonical object -------------------------------------------------------

def test_fingerprint_is_stable_and_render_does_not_mutate(store, tmp_path):
    a = ev.inspect_query(store, ["run_000", "run_001"])
    b = ev.inspect_query(store, ["run_000", "run_001"])
    assert a.fingerprint() == b.fingerprint()

    before = a.fingerprint()
    ev.render("text", a, tmp_path / "q0001")
    ev.render("vision", a, tmp_path / "q0001")
    assert a.fingerprint() == before, "rendering mutated the canonical object"


def test_matched_query_is_identical_across_conditions(store, tmp_path):
    """The fairness proof: both conditions consume the same object."""
    text_ev = ev.inspect_query(store, ["run_001"])
    vis_ev = ev.inspect_query(store, ["run_001"])
    assert text_ev.fingerprint() == vis_ev.fingerprint()
    t = ev.render("text", text_ev, tmp_path / "t")
    v = ev.render("vision", vis_ev, tmp_path / "v")
    assert t["kind"] == "text" and v["kind"] == "image"
    assert len(v["paths"]) == len(ev.VISION_PAGES)


def test_run_order_and_axis_change_the_fingerprint(store):
    f1 = ev.inspect_query(store, ["run_000", "run_001"]).fingerprint()
    f2 = ev.inspect_query(store, ["run_001", "run_000"]).fingerprint()
    f3 = ev.inspect_query(store, ["run_000", "run_001"], x_axis="tokens").fingerprint()
    assert len({f1, f2, f3}) == 3


def test_query_validation(store):
    with pytest.raises(ev.QueryError, match="unknown run_id"):
        ev.inspect_query(store, ["nope"])
    with pytest.raises(ev.QueryError, match="at most 5"):
        ev.inspect_query(store, [f"r{i}" for i in range(6)])
    with pytest.raises(ev.QueryError, match="duplicate"):
        ev.inspect_query(store, ["run_000", "run_000"])
    with pytest.raises(ev.QueryError, match="non-empty"):
        ev.inspect_query(store, [])
    with pytest.raises(ev.QueryError, match="x_axis"):
        ev.inspect_query(store, ["run_000"], x_axis="step")


def test_invalid_run_exposes_status_only(store, tmp_path):
    q = ev.inspect_query(store, ["run_bad"])
    run = q.runs[0]
    assert run.bins == () and run.final.research_val_loss is None
    text = ev.render("text", q, tmp_path / "bad")["text"]
    assert "0.01" not in text and "invalid_budget" in text


# --- shape invariance -------------------------------------------------------

def test_text_carries_every_bin_including_gaps(store, tmp_path):
    q = ev.inspect_query(store, ["run_002"])  # populated every 7th bin
    text = ev.render("text", q, tmp_path / "gap")["text"]
    body = text.split("TRAINING HISTORY")[1].strip().splitlines()
    rows = body[1:]  # drop the header
    assert len(rows) == N_BINS, f"{len(rows)} rows, expected {N_BINS}"
    assert sum(1 for r in rows if ev.DASH in r) > N_BINS // 2


# --- renderer parity --------------------------------------------------------

def _all_text(fig) -> list[str]:
    return [t.get_text() for t in fig.findobj(plt.Text) if t.get_text().strip()]


def test_every_final_scalar_appears_in_both_conditions(store, tmp_path):
    """P1: outcome feedback is held fixed. Every final value Text prints must
    also be drawn in Vision, as the same string."""
    q = ev.inspect_query(store, ["run_001"])
    text = ev.render("text", q, tmp_path / "t")["text"]
    drawn = " | ".join(
        s for _, fig in ev.build_figures(q) for s in _all_text(fig)
    )
    for name, value in ev.summary_pairs(q.runs[0]):
        assert value in text, f"{name}={value} missing from Text"
        assert value in drawn, f"{name}={value} missing from Vision"


def _measured(run, field):
    xs = np.array([b.progress_pct for b in run.bins], dtype=float)
    ys = np.array([np.nan if getattr(b, field) is None else getattr(b, field) for b in run.bins], dtype=float)
    m = np.isfinite(ys)
    return xs[m], ys[m]


@pytest.mark.parametrize("populated_every", [1, 7, 16])
def test_vision_plots_exactly_the_measured_bins(store, populated_every):
    """P3/P4: every vertex is a canonical (bin, value) pair; no smoothing,
    no resampling, and no vertex at a bin that has no measurement."""
    store = {**store, "sparse": make_run("sparse", populated_every=populated_every)}
    q = ev.inspect_query(store, ["sparse"], x_axis="progress")
    fig = ev.build_figure(q, "dynamics")
    want_x, want_y = _measured(q.runs[0], "train_loss_mean")
    series = [ln.get_xydata() for ln in fig.axes[0].get_lines()
              if ln.get_linestyle() not in ("None", "none", "")]
    assert any(xy.shape[0] == len(want_x) and np.array_equal(xy[:, 0], want_x)
               and np.array_equal(xy[:, 1], want_y) for xy in series), \
        "train_loss_mean line must be exactly the measured bins"
    plt.close(fig)


def test_sparse_runs_still_draw_lines(store):
    """A run with far fewer steps than bins must remain readable as a line."""
    store = {**store, "sparse": make_run("sparse", populated_every=8)}
    q = ev.inspect_query(store, ["sparse"])
    fig = ev.build_figure(q, "dynamics")
    lines = [ln for ln in fig.axes[0].get_lines()
             if ln.get_linestyle() not in ("None", "none", "") and len(ln.get_xydata()) > 1]
    assert lines, "sparse run rendered with no line segments"
    plt.close(fig)


def test_probe_loss_has_distinct_marker_and_legend(store):
    q = ev.inspect_query(store, ["run_000", "run_001"])
    fig = ev.build_figure(q, "dynamics")
    ax = fig.axes[0]
    diamonds = [ln for ln in ax.get_lines() if ln.get_marker() == "D"]
    assert len(diamonds) == 2 and all(len(d.get_xydata()) == 16 for d in diamonds)
    labels = [t.get_text() for t in ax.get_legend().get_texts()]
    assert {"run_000", "run_001", "train_loss_mean", "probe_loss"} <= set(labels)
    assert "val_loss" not in labels
    plt.close(fig)


def test_grad_norm_spike_is_drawn(store):
    """The envelope must carry grad_norm_max, not just the mean."""
    q = ev.inspect_query(store, ["run_001"])  # spike at bin 40
    fig = ev.build_figure(q, "dynamics")
    collections = [c for ax in fig.axes for c in ax.collections]
    assert collections, "expected a fill_between envelope"
    tops = [float(np.nanmax(c.get_paths()[0].vertices[:, 1])) for c in collections]
    assert max(tops) >= 40.0, f"grad_norm_max spike not represented: {max(tops)}"
    plt.close(fig)


def test_deterministic_png_bytes(store, tmp_path):
    """P8: figures must be byte-reproducible, so no toolchain version or
    timestamp can ride along in the image."""
    q = ev.inspect_query(store, ["run_000", "run_001"])
    a = ev.render_vision(q, tmp_path / "a")
    b = ev.render_vision(q, tmp_path / "b")
    for pa, pb in zip(a, b):
        da = hashlib.sha256(Path(pa).read_bytes()).hexdigest()
        db = hashlib.sha256(Path(pb).read_bytes()).hexdigest()
        assert da == db, f"{Path(pa).name} is not byte-reproducible"


def test_vision_tool_text_has_no_numbers(store, tmp_path):
    """P9: the tool result carries no figures' worth of text."""
    q = ev.inspect_query(store, ["run_001"])
    out = ev.render("vision", q, tmp_path / "v")
    assert out["text"] == ev.VISION_STATUS
    assert "2.87" not in out["text"] and "2." not in out["text"]


def test_no_ranking_language_in_either_condition(store, tmp_path):
    """P5: neither renderer may editorialise about which run is better."""
    q = ev.inspect_query(store, ["run_000", "run_001", "run_002"])
    text = ev.render("text", q, tmp_path / "t")["text"].lower()
    drawn = " ".join(
        s for _, fig in ev.build_figures(q) for s in _all_text(fig)
    ).lower()
    for word in ("better", "best", "worse", "worst", "winner", "improved", "rank"):
        assert word not in text, f"Text uses ranking language: {word}"
        assert word not in drawn, f"Vision uses ranking language: {word}"


def test_style_does_not_leak_into_global_rcparams(store):
    """The original harness mutated rcParams globally and never reset them."""
    before = dict(plt.rcParams)
    q = ev.inspect_query(store, ["run_000"])
    for _, fig in ev.build_figures(q):
        plt.close(fig)
    changed = [k for k in ev._RC if plt.rcParams[k] != before[k]]
    assert not changed, f"rcParams leaked: {changed}"


def test_multi_run_colors_are_consistent_across_pages(store):
    q = ev.inspect_query(store, ["run_000", "run_001"])
    seen = []
    for _, fig in ev.build_figures(q):
        colors = {ln.get_color() for ax in fig.axes for ln in ax.get_lines()}
        seen.append({c for c in colors if c in ev.COLORS})
        plt.close(fig)
    assert ev.COLORS[0] in seen[1] and ev.COLORS[1] in seen[1]


# --- strict agent-facing parity -------------------------------------

def test_agent_facing_schema_is_exactly_the_canonical_fields():
    assert tuple(f.name for f in fields(ev.BinRecord)) == ev.AGENT_BIN_FIELDS
    assert "train_loss_ema" not in ev.AGENT_BIN_FIELDS and "elapsed_s" not in ev.AGENT_BIN_FIELDS
    assert set(ev.VISION_ENCODING) == set(ev.VALUE_FIELDS)
    assert not any("bpb" in f for f in ev.FINAL_FIELDS + ev.AGENT_BIN_FIELDS)
    assert "val_loss" not in ev.FINAL_FIELDS + ev.AGENT_BIN_FIELDS


def test_private_fields_cannot_change_the_canonical_hash():
    base = {"bin": 3, "progress_pct": 3.1, "tokens_M": 0.2, "n_steps": 2, "train_loss_mean": 4.0,
            "train_loss_max": 4.2, "probe_loss": None, "lr": 1e-3, "grad_norm_mean": 1.0,
            "grad_norm_max": 1.1, "dt_ms_mean": 90.0, "tok_per_sec_mean": 120000, "update_ratio_mean": 1e-3}
    a = ev.make_bin_record({**base, "train_loss_ema": 1.0, "elapsed_s": 5.0})
    b = ev.make_bin_record({**base, "train_loss_ema": 9.0, "elapsed_s": 999.0})
    assert a == b


@pytest.mark.parametrize("x_axis", ["progress", "tokens"])
def test_every_agent_facing_channel_is_represented_in_both_renderers(store, tmp_path, x_axis):
    """The invariant: every agent-facing field has a defined representation in
    Text AND in Vision, carrying exactly the canonical values."""
    run_ids = ["run_000", "run_002"]  # run_002 is sparse: exercises empty bins
    q = ev.inspect_query(store, run_ids, x_axis=x_axis)
    text = ev.render("text", q, tmp_path / "t")["text"]
    header = next(l for l in text.splitlines() if l.startswith("bin "))
    assert header.split() == list(ev.AGENT_BIN_FIELDS), "Text columns != agent-facing schema"

    figs = dict(ev.build_figures(q))
    xkey = "tokens_M" if x_axis == "tokens" else "progress_pct"
    for field in ev.VALUE_FIELDS:
        page, encoding = ev.VISION_ENCODING[field]
        fig = figs[page]
        for run in q.runs:
            xs = np.array([getattr(b, xkey) for b in run.bins], dtype=float)
            ys = np.array([np.nan if getattr(b, field) is None else getattr(b, field) for b in run.bins], dtype=float)
            m = np.isfinite(ys)
            if not m.any():
                continue
            if encoding in ("line", "markers"):
                arts = [a for ax in fig.axes for a in ax.get_lines() if a.get_gid() == field]
                assert any(a.get_xydata().shape[0] == m.sum()
                           and np.array_equal(a.get_xydata()[:, 0], xs[m])
                           and np.array_equal(a.get_xydata()[:, 1], ys[m]) for a in arts), \
                    f"{field}: no {encoding} artist carries run {run.run_id}'s canonical values"
                if encoding == "markers":
                    assert all(a.get_linestyle() in ("None", "none", "") for a in arts), f"{field} must be unconnected"
            else:  # band: upper edge vertices are exactly (x, value)
                polys = [c for ax in fig.axes for c in ax.collections if c.get_gid() == field]
                verts = [c.get_paths()[0].vertices for c in polys]
                want = {(float(x), float(y)) for x, y in zip(xs[m], ys[m])}
                assert any(want <= {(float(a), float(b)) for a, b in v} for v in verts), \
                    f"{field}: band does not carry run {run.run_id}'s canonical values"

    # Coordinates: primary x is one coordinate, the secondary axis is the other,
    # and every populated bin sits at its canonical progress position.
    other = "progress_pct" if x_axis == "tokens" else "tokens_M"
    for page in ("dynamics", "systems"):
        sec = [c for ax in figs[page].axes for c in ax.child_axes if c.get_gid() == other]
        assert sec, f"{page}: no secondary axis for {other}"
    lines = [a for ax in figs["dynamics"].axes for a in ax.get_lines() if a.get_gid() == "train_loss_mean"]
    plotted_x = {float(x) for a in lines for x in a.get_xydata()[:, 0]}
    for run in q.runs:
        for b in run.bins:
            if b.n_steps:
                assert float(getattr(b, xkey)) in plotted_x, f"bin {b.bin} not at its coordinate"
    for _, fig in figs.items():
        plt.close(fig)


def test_no_end_of_series_value_labels_on_dynamics(store):
    """A bold last-train-loss label reads like a score. Only the summary page
    shows research_val_loss; dynamics carries no free-standing numbers."""
    q = ev.inspect_query(store, ["run_000", "run_001"])
    fig = ev.build_figure(q, "dynamics")
    texts = [t.get_text() for ax in fig.axes for t in ax.texts]
    assert texts == [], texts
    plt.close(fig)


def test_tokens_axis_is_labelled_to_the_end_of_the_run(store):
    q = ev.inspect_query(store, ["run_000"])
    fig = ev.build_figure(q, "dynamics")
    sec = [c for ax in fig.axes for c in ax.child_axes if c.get_gid() == "tokens_M"]
    assert sec
    ticks = list(sec[0].get_xticks())
    labels = [t.get_text() for t in sec[0].get_xticklabels()]
    total = store["run_000"].bins[-1].tokens_M
    assert ticks[-1] == pytest.approx(total) and labels[-1] == f"{total:.2f}"
    assert all(t < total * 0.9 for t in ticks[:-1]), "no round tick crowds the endpoint"
    plt.close(fig)
