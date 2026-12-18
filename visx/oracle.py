"""Rank and percentile of every configuration. For scoring only; never shown to an agent."""
from __future__ import annotations

from pathlib import Path

import pyarrow.parquet as pq

from visx.space import download


def load(space: str, root: Path | None = None) -> dict[str, dict]:
    """config_id -> {"rank": 1 is best, "percentile": 100 is best}."""
    root = root or download("oracle/*")
    rows = pq.read_table(root / "oracle" / f"{space}.parquet").to_pylist()
    return {r["config_id"]: {"rank": r["rank"], "percentile": r["percentile"]} for r in rows}
