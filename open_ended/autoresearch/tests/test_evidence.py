"""Canonical evidence, hashing, Text/Vision renderers."""

from __future__ import annotations

import copy
from pathlib import Path

import pytest

from harness.evidence import (
    COLORS,
    DASH,
    FINAL_FIELDS,
    MAX_RUN_IDS,
    PANEL_FIELDS,
    QueryError,
    RunRecord,
    VISION_PAGES,
    VISION_STATUS,
    build_figure,
    build_figures,
    inspect_query,
    make_step_record,
    quantize_final,
    render,
    render_text,
    render_vision,
    summary_pairs,
)


def _drawn_text(fig) -> str:
    bits = [t.get_text() for t in fig.texts]
    for ax in fig.axes:
        bits.extend(t.get_text() for t in ax.texts)
        bits.append(ax.get_xlabel())
        bits.append(ax.get_ylabel())
        for loc in ("center", "left", "right"):
            bits.append(ax.get_title(loc=loc) or "")
        for tick in ax.get_yticklabels() + ax.get_xticklabels():
            bits.append(tick.get_text())
        leg = ax.get_legend()
        if leg is not None:
            bits.extend(t.get_text() for t in leg.get_texts())
    return "\n".join(bits)


def _ax_named(fig, name: str):
    for ax in fig.axes:
        if ax.get_ylabel() == name or ax.get_ylabel().startswith(name + " "):
            return ax
        titles = [(ax.get_title(loc=loc) or "") for loc in ("center", "left", "right")]
        if ax.get_xlabel() == name or any(t == name or t.startswith(name) for t in titles):
            return ax
    raise AssertionError(f"no axes for {name!r}: {[a.get_ylabel() for a in fig.axes]}")


def _close_all(figs) -> None:
    import matplotlib.pyplot as plt
    for fig in figs:
        plt.close(fig)


def rec(run_id: str, bpb: float, n: int = 8, status: str = "completed") -> RunRecord:
    steps = []
    for i in range(n):
        steps.append(make_step_record(
            step=i,
            progress_pct=100.0 * i / max(n - 1, 1),
            train_loss_ema=5.0 - 0.05 * i,
            lrm=1.0 if i < n / 2 else max(0.0, 1.0 - i / n),
            dt_ms=12.0,
            tok_per_sec=2000.0,
            epoch=1.0,
            remaining_seconds=max(0, 30 - i),
        ))
    raw = {
        "val_bpb": bpb,
        "training_seconds": n * 0.4,
        "total_seconds": n * 0.4 + 2,
        "peak_vram_mb": 4096.0,
        "total_tokens_M": 10.0,
        "num_steps": float(n),
        "num_params_M": 50.3,
        "depth": 8.0,
    }
    return RunRecord(
        run_id=run_id,
        status=status,
        steps=tuple(steps),
        final=quantize_final(raw, bpb),
        val_bpb_private=bpb,
    )


def test_single_and_multi_run():
    store = {"run_000": rec("run_000", 1.1), "run_001": rec("run_001", 0.9)}
    ev = inspect_query(store, ["run_000"])
    assert len(ev.runs) == 1
    assert len(ev.runs[0].steps) == 8
    assert ev.runs[0].final.val_bpb == pytest.approx(1.1)
    assert ev.x_axis == "progress"
    ev2 = inspect_query(store, ["run_000", "run_001"])
    assert [r.run_id for r in ev2.runs] == ["run_000", "run_001"]
    text = render_text(ev2)
    assert "EXPERIMENT HISTORY" in text
    assert "run_000" in text and "run_001" in text


def test_progress_and_step_axis():
    store = {"run_000": rec("run_000", 1.1)}
    ev2 = inspect_query(store, ["run_000"], x_axis="step")
    fig = build_figure(ev2, "dynamics")
    try:
        loss = _ax_named(fig, "train_loss_ema")
        assert any(ax.get_xlabel() == "step" for ax in fig.axes)
        assert all(len(ax.tables) == 0 for ax in fig.axes)
        assert loss.get_ylabel() == "train_loss_ema"
    finally:
        import matplotlib.pyplot as plt
        plt.close(fig)
    fig = build_figure(inspect_query(store, ["run_000"]), "dynamics")
    try:
        loss = _ax_named(fig, "train_loss_ema")
        assert loss.get_xlim()[0] == pytest.approx(0.0)
        assert loss.get_xlim()[1] == pytest.approx(100.0)
    finally:
        import matplotlib.pyplot as plt
        plt.close(fig)


def test_errors():
    store = {"run_000": rec("run_000", 1.1)}
    with pytest.raises(QueryError, match="unknown run_id"):
        inspect_query(store, ["run_999"])
    with pytest.raises(QueryError):
        inspect_query(store, ["run_000"], x_axis="elapsed_seconds")
    with pytest.raises(QueryError, match="duplicate run_ids"):
        inspect_query(store, ["run_000", "run_000"])
    too_many = [rec(f"run_{i:03d}", 1.0) for i in range(MAX_RUN_IDS + 1)]
    big = {r.run_id: r for r in too_many}
    with pytest.raises(QueryError, match="at most 5"):
        inspect_query(big, [r.run_id for r in too_many])


def test_quantize_matches_karpathy_print():
    s = make_step_record(
        step=12,
        progress_pct=0.54,
        train_loss_ema=3.77934149,
        lrm=1.004,
        dt_ms=1514.4,
        tok_per_sec=346288.2,
        epoch=1,
        remaining_seconds=298.4,
    )
    assert s.progress_pct == 0.5
    assert s.train_loss_ema == 3.779341
    assert s.lrm == 1.00
    assert s.dt_ms == 1514
    assert s.tok_per_sec == 346288
    assert s.remaining_seconds == 298
    f = quantize_final(
        {
            "val_bpb": 1.18742149,
            "training_seconds": 301.14,
            "total_seconds": 326.41,
            "peak_vram_mb": 23361.24,
            "total_tokens_M": 12.36,
            "num_steps": 194.2,
            "num_params_M": 50.34,
            "depth": 8.2,
        },
        val_bpb_private=1.18742149,
    )
    assert f.val_bpb == 1.187421
    assert f.training_seconds == 301.1
    assert f.total_seconds == 326.4
    assert f.peak_vram_mb == 23361.2
    assert f.total_tokens_M == 12.4
    assert f.num_steps == 194
    assert f.num_params_M == 50.3
    assert f.depth == 8


def test_hash_determinism_and_renderer_does_not_mutate(tmp_path):
    store = {"run_017": rec("run_017", 1.23456789, n=73)}
    kwargs = dict(run_ids=["run_017"])
    a = inspect_query(store, **kwargs)
    b = inspect_query(store, **kwargs)
    assert a.fingerprint() == b.fingerprint()
    assert len(a.runs[0].steps) == 73
    before = copy.deepcopy(a)
    render_text(a)
    paths = render_vision(a, tmp_path / "p")
    assert len(paths) == len(VISION_PAGES)
    assert a.fingerprint() == before.fingerprint()


def test_text_full_trajectory_no_ranking():
    store = {"run_000": rec("run_000", 1.176384, n=12)}
    ev = inspect_query(store, ["run_000"])
    text = render_text(ev)
    assert text.index("FINAL SUMMARY") < text.index("TRAINING HISTORY")
    assert "progress_pct" in text
    assert "remaining_seconds" in text
    assert "1.176384" in text
    assert "mfu" not in text.lower()
    assert text.count("\n") > 12
    assert "better" not in text.lower()
    assert "best" not in text.lower()
    assert "worse" not in text.lower()


def test_failed_run_em_dash():
    r = rec("run_002", 1.1)
    r.status = "failed"
    r.final = quantize_final({})
    r.val_bpb_private = None
    store = {"run_000": rec("run_000", 1.19), "run_002": r}
    text = render_text(inspect_query(store, ["run_000", "run_002"]))
    assert DASH in text
    assert "failed" in text
    assert text.index("EXPERIMENT HISTORY") < text.index("FINAL SUMMARY")
    assert text.index("FINAL SUMMARY") < text.index("TRAINING HISTORY")


def test_vision_three_pages_annotated(tmp_path):
    store = {"run_000": rec("run_000", 1.176384, n=20)}
    ev = inspect_query(store, ["run_000"])
    pages = build_figures(ev)
    try:
        assert [name for name, _ in pages] == list(VISION_PAGES)
        by_name = dict(pages)
        summary, dynamics, systems = by_name["summary"], by_name["dynamics"], by_name["systems"]
        assert all(len(ax.tables) == 0 for fig in (summary, dynamics, systems) for ax in fig.axes)

        drawn_summary = _drawn_text(summary)
        assert "1.176384" in drawn_summary
        assert "val_bpb" in drawn_summary
        assert "run_000" in drawn_summary
        for name in FINAL_FIELDS:
            assert name in drawn_summary

        loss = _ax_named(dynamics, "train_loss_ema")
        lrm = _ax_named(dynamics, "lrm")
        assert len(loss.lines) == 1
        assert loss.get_position().height > lrm.get_position().height
        # End-of-series value lives on the loss axes, not a side KPI dump.
        assert any("3." in t.get_text() or "4." in t.get_text() or "5." in t.get_text() for t in loss.texts)

        tok = _ax_named(systems, "tok_per_sec")
        dt = _ax_named(systems, "dt_ms")
        epoch = _ax_named(systems, "epoch")
        remain = _ax_named(systems, "remaining_seconds")
        assert len(tok.lines) == 1
        assert epoch.get_position().height <= tok.get_position().height + 1e-6
        assert remain.get_position().height <= dt.get_position().height + 1e-6
        assert "mfu" not in (_drawn_text(summary) + _drawn_text(dynamics) + _drawn_text(systems)).lower()
    finally:
        _close_all([fig for _, fig in pages])

    paths = render_vision(ev, tmp_path / "q0001")
    assert [p.name for p in paths] == [f"q0001_{name}.png" for name in VISION_PAGES]
    assert all(p.stat().st_size > 4000 for p in paths)


def test_multi_run_comparison_pages(tmp_path):
    store = {"run_005": rec("run_005", 1.1), "run_012": rec("run_012", 1.2)}
    ev = inspect_query(store, ["run_005", "run_012"])
    pages = build_figures(ev)
    try:
        by_name = dict(pages)
        drawn = _drawn_text(by_name["summary"])
        assert "1.100000" in drawn
        assert "1.200000" in drawn
        assert "run_005" in drawn
        loss = _ax_named(by_name["dynamics"], "train_loss_ema")
        assert len(loss.lines) == 2
        tok = _ax_named(by_name["systems"], "tok_per_sec")
        assert len(tok.lines) == 2
        for name in PANEL_FIELDS:
            found = False
            for fig in (by_name["dynamics"], by_name["systems"]):
                found = found or any(
                    ax.get_ylabel() == name or ax.get_ylabel().startswith(name)
                    for ax in fig.axes
                )
            assert found, name
        for name in FINAL_FIELDS:
            assert name in drawn
    finally:
        _close_all([fig for _, fig in pages])
    paths = render_vision(ev, tmp_path / "multi")
    assert len(paths) == 3
    assert all(p.stat().st_size > 4000 for p in paths)


def test_vision_tool_text_has_no_numbers(tmp_path):
    store = {"run_000": rec("run_000", 1.176384)}
    ev = inspect_query(store, ["run_000"])
    out = render("vision", ev, tmp_path / "q")
    assert out["text"] == VISION_STATUS
    assert "1.176384" not in out["text"]
    assert "1." not in out["text"]
    assert len(out["paths"]) == 3


def test_dt_ms_log_scale_when_compile_spike_dominates():
    r = rec("run_000", 1.17, n=12)
    steps = list(r.steps)
    first = steps[0]
    steps[0] = make_step_record(
        first.step, first.progress_pct, first.train_loss_ema, first.lrm,
        52114.0, first.tok_per_sec, first.epoch, first.remaining_seconds,
    )
    r.steps = tuple(steps)
    fig = build_figure(inspect_query({"run_000": r}, ["run_000"]), "systems")
    try:
        dt = _ax_named(fig, "dt_ms")
        assert dt.get_yscale() == "log"
        assert "log" in dt.get_ylabel().lower()
        assert "(log)" in dt.get_ylabel()
        assert any("post-warmup" in (ax.get_ylabel() or "").lower() for ax in fig.axes)
        inset = next(ax for ax in fig.axes if "post-warmup" in (ax.get_ylabel() or "").lower())
        assert inset.get_yscale() == "linear"
        tok = _ax_named(fig, "tok_per_sec")
        epoch = _ax_named(fig, "epoch")
        remain = _ax_named(fig, "remaining_seconds")
        assert tok.get_position().height > epoch.get_position().height
        assert dt.get_position().height > remain.get_position().height
    finally:
        import matplotlib.pyplot as plt
        plt.close(fig)


def test_text_and_vision_share_final_fields():
    store = {"run_012": rec("run_012", 1.176384, n=20)}
    ev = inspect_query(store, ["run_012"])
    text = render_text(ev)
    pages = build_figures(ev)
    try:
        drawn = "\n".join(_drawn_text(fig) for _, fig in pages)
        assert "TRAINING HISTORY" in text
        assert text.count("\n") > 20
        for key, value in summary_pairs(ev.runs[0]):
            assert key in text
            assert value in text
            assert value in drawn
        for name in FINAL_FIELDS:
            assert name in drawn
        assert all(len(ax.tables) == 0 for _, fig in pages for ax in fig.axes)
    finally:
        _close_all([fig for _, fig in pages])


def test_vision_summary_is_graphical_not_tabular():
    store = {"run_000": rec("run_000", 1.176384, n=10)}
    fig = build_figure(inspect_query(store, ["run_000"]), "summary")
    try:
        assert all(len(ax.tables) == 0 for ax in fig.axes)
        from matplotlib.patches import FancyBboxPatch
        for ax in fig.axes:
            assert all(not isinstance(p, FancyBboxPatch) for p in ax.patches)
        bpb = _ax_named(fig, "val_bpb")
        assert len(bpb.collections) >= 1
        assert all(t.get_text() == "" for t in bpb.get_yticklabels())
        drawn = _drawn_text(fig)
        assert "1.176384" in drawn
        assert "run_000" in drawn
        assert "completed" in drawn
        assert "VAL_BPB" not in drawn
    finally:
        import matplotlib.pyplot as plt
        plt.close(fig)


def test_vision_multi_run_colors_consistent():
    from matplotlib.colors import to_hex

    store = {
        "run_005": rec("run_005", 1.10),
        "run_012": rec("run_012", 1.20),
    }
    ev = inspect_query(store, ["run_005", "run_012"])
    pages = build_figures(ev)
    try:
        by_name = dict(pages)
        bpb = _ax_named(by_name["summary"], "val_bpb")
        loss = _ax_named(by_name["dynamics"], "train_loss_ema")
        tok = _ax_named(by_name["systems"], "tok_per_sec")
        summary_colors = [to_hex(c.get_facecolors()[0]) for c in bpb.collections]
        dyn_colors = [to_hex(line.get_color()) for line in loss.lines]
        sys_colors = [to_hex(line.get_color()) for line in tok.lines]
        expected = [to_hex(COLORS[0]), to_hex(COLORS[1])]
        assert dyn_colors == expected
        assert sys_colors == expected
        assert summary_colors == expected
        drawn = _drawn_text(by_name["summary"])
        assert "1.100000" in drawn and "1.200000" in drawn
        assert "better" not in drawn.lower()
        assert "best" not in drawn.lower()
        assert "winner" not in drawn.lower()
    finally:
        _close_all([fig for _, fig in pages])


def test_vision_labels_stay_inside_figure():
    store = {"run_000": rec("run_000", 1.176384, n=16)}
    pages = build_figures(inspect_query(store, ["run_000"]))
    try:
        for name, fig in pages:
            fig.canvas.draw()
            renderer = fig.canvas.get_renderer()
            fb = fig.bbox
            pad = 6.0
            for t in fig.texts:
                if not (t.get_text() or "").strip():
                    continue
                b = t.get_window_extent(renderer)
                assert b.x0 >= fb.x0 - pad, f"{name} fig text {t.get_text()!r} clipped left"
                assert b.x1 <= fb.x1 + pad, f"{name} fig text {t.get_text()!r} clipped right"
            for ax in fig.axes:
                for t in ax.get_yticklabels():
                    if not (t.get_text() or "").strip() or not t.get_visible():
                        continue
                    b = t.get_window_extent(renderer)
                    assert b.x0 >= fb.x0 - pad, f"{name} ytick {t.get_text()!r} clipped"
    finally:
        _close_all([fig for _, fig in pages])
