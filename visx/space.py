"""A search space: every configuration and its precomputed result."""
from __future__ import annotations

import hashlib
import json
import os
from dataclasses import dataclass
from pathlib import Path

import pyarrow.parquet as pq

REPO_ID = "zlab-princeton/VisX"
TRACES_ID = "zlab-princeton/VisX-traces"
SPACES = ("convnext", "pedestrian", "electricity", "traffic", "drone", "freeway", "tower")


def download(*patterns: str, repo: str = REPO_ID, env: str = "VISX_DATA") -> Path:
    """Local copy of a dataset: the folder in $env if set, otherwise the Hugging Face cache."""
    if local := os.environ.get(env):
        return Path(local)
    from huggingface_hub import snapshot_download

    return Path(snapshot_download(repo, repo_type="dataset", allow_patterns=list(patterns)))


def traces(config: str) -> list[dict]:
    """One table of the paper's agent runs, by config name."""
    root = download(f"{config}/*", repo=TRACES_ID, env="VISX_TRACES")
    return pq.read_table(root / config).to_pylist()


@dataclass(frozen=True)
class Result:
    space: str
    config_id: str
    params: dict[str, str]
    objective: float
    evidence: dict


class SearchSpace:
    def __init__(self, name: str, root: Path | None = None):
        root = root or download("data/*", "spaces/*")
        if not (root / "spaces" / f"{name}.json").exists():
            raise ValueError(f"no search space {name!r} in {root}; the paper's are {', '.join(SPACES)}")
        self.name = name
        self.meta = json.loads((root / "spaces" / f"{name}.json").read_text())
        self._rows = {r["config_id"]: r for r in pq.read_table(root / "data" / f"{name}.parquet").to_pylist()}

    def __len__(self) -> int:
        return len(self._rows)

    @property
    def config_ids(self) -> list[str]:
        return list(self._rows)

    @property
    def maximize(self) -> bool:
        return self.meta["direction"] == "maximize"

    def params(self, config_id: str) -> dict[str, str]:
        row = self._row(config_id)
        return {k: row[k] for k in self.meta["params"] if row[k] is not None}

    def run(self, config_id: str) -> Result:
        """Return the stored result of one configuration, as if it had just been trained."""
        row = self._row(config_id)
        if hashlib.sha256(row["evidence"].encode()).hexdigest() != row["evidence_sha256"]:
            raise ValueError(f"{self.name}/{config_id}: evidence does not match its sha256")
        return Result(self.name, config_id, self.params(config_id), row["objective"], json.loads(row["evidence"]))

    def _row(self, config_id: str) -> dict:
        try:
            return self._rows[config_id]
        except KeyError:
            raise KeyError(f"{self.name}: no configuration {config_id!r}") from None
