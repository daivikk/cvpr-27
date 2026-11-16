"""RL adapter (Drone / Freeway / Tower Climb).

An RL world is one environment; the candidate set is the union of all legal algorithm/config
candidates for that environment. The action carries exactly one field, `candidate_id`; the
adapter resolves algorithm and configuration from the manifest.

Reads only agent-facing release files (`agent_inventory.json`, `spaces/*.json`) plus the
pre-built canonical-config-evidence cache. Never reads `internal_mapping.json`, `provenance/`,
`BANK_CARD.md` or `docs/HISTORY.md`, which carry design labels. Never imports training-repo code.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Mapping

from evals.adapters.base import AdapterError, Candidate, InstanceSpec
from evals.evidence import (
    CanonicalEvidenceV1,
    Panel,
    fmt,
    series_from_events,
    series_from_grid,
)

# Panel key -> (title, y label). Keys match the frozen axis table in render_v1.yaml.
PANEL_LABELS = {
    "episode_return": ("Episode return", "training episode return"),
    "policy_entropy": ("Policy entropy", "entropy (nats)"),
    "normalized_value_error": ("Learning / fit quality", "normalized value error"),
    "epsilon": ("Exploration schedule", "epsilon"),
    "td_error_abs": ("Learning / fit quality", "mean |TD error|"),
}
FREEWAY_PANEL1_TITLE = "Completed-episode training return"
OFF_POLICY = ("dqn",)


def _read_json(path: Path) -> Any:
    with path.open() as fh:
        return json.load(fh)


class RLAdapter:
    def __init__(
        self,
        world_id: str,
        cfg: Mapping[str, Any],
        data_root: Path,
        cce_cache: Path,
        native_cache: Path | None = None,
    ) -> None:
        self.world_id = world_id
        self.cfg = cfg
        bank_cfg = cfg["bank"]
        self.release = data_root / bank_cfg["release"]
        self.cce_cache = cce_cache
        self.native_cache = native_cache
        self.environment = bank_cfg["environment"]
        self.algorithms = tuple(bank_cfg["algorithms"])
        self.panel1_kind = cfg.get("panel1_kind", "grid")
        self.summary_scalars = tuple(cfg.get("summary_task_scalars") or ())
        self.metrics = cfg["evidence_metrics"]

        self.manifest = _read_json(self.release / "manifest.json")
        self.inventory = _read_json(self.release / "agent_inventory.json")

        fingerprint = _sha256_file(self.release / "manifest.json")
        if fingerprint != bank_cfg["fingerprint"]:
            raise AdapterError(
                f"{world_id}: release fingerprint {fingerprint} != pinned {bank_cfg['fingerprint']}"
            )

        # space_id -> space file, restricted to this environment.
        self.spaces: dict[str, dict[str, Any]] = {}
        for entry in self.manifest["spaces"]:
            if entry["environment"] != self.environment:
                continue
            if entry["algorithm"] not in self.algorithms:
                raise AdapterError(
                    f"{world_id}: manifest has unexpected algorithm {entry['algorithm']}"
                )
            self.spaces[entry["algorithm"]] = _read_json(self.release / entry["file"])
        missing = set(self.algorithms) - set(self.spaces)
        if missing:
            raise AdapterError(f"{world_id}: manifest is missing algorithms {sorted(missing)}")

        # candidate_id -> (algorithm, config entry). One flat candidate set per world.
        self._index: dict[str, tuple[str, dict[str, Any]]] = {}
        for alg in self.algorithms:
            for entry in self.spaces[alg]["configs"]:
                cid = entry["id"]
                if cid in self._index:
                    raise AdapterError(f"{world_id}: duplicate candidate id {cid}")
                self._index[cid] = (alg, entry)

        # Agent-facing display values, keyed by candidate id.
        self._display: dict[str, tuple[str, dict[str, str]]] = {}
        for env_name, env_block in self.inventory["environments"].items():
            if env_block["internal_name"] != self.environment:
                continue
            self.display_environment = env_name
            for alg_name, alg_block in env_block["algorithms"].items():
                for entry in alg_block["configurations"]:
                    self._display[entry["id"]] = (alg_name, dict(entry["values"]))
        if set(self._display) != set(self._index):
            raise AdapterError(f"{world_id}: inventory and space files disagree on candidates")

    # -- instance ----------------------------------------------------------------------

    def instances(self) -> list[InstanceSpec]:
        return [
            InstanceSpec(
                world_id=self.world_id,
                domain=self.cfg["domain"],
                task=self.cfg["task"],
                n_candidates=len(self._index),
                objective_key=self.cfg["objective"]["key"],
                direction=self.cfg["objective"]["direction"],
                bank_fingerprint=_sha256_file(self.release / "manifest.json"),
            )
        ]

    def candidate_ids(self, instance_id: str) -> list[str]:
        return sorted(self._index)

    def candidate(self, instance_id: str, candidate_id: str) -> Candidate:
        alg_display, values = self._display[candidate_id]
        return Candidate(
            candidate_id=candidate_id,
            config=(("algorithm", alg_display),)
            + tuple((k, str(v)) for k, v in values.items()),
        )

    # -- agent-facing ------------------------------------------------------------------

    def action_schema(self, instance_id: str) -> dict[str, Any]:
        return {
            "type": "function",
            "name": "run_experiment",
            "description": (
                "Run one candidate you have NOT already run in this episode, from the list of "
                "legal algorithm/configuration candidates. Repeating one is rejected."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "candidate_id": {
                        "type": "string",
                        "description": "Identifier of a candidate listed in the search space.",
                    }
                },
                "required": ["candidate_id"],
                "additionalProperties": False,
            },
        }

    def search_space_prompt(self, instance_id: str) -> str:
        lines = [
            "LEGAL SEARCH SPACE",
            "",
            f"Environment: {self.display_environment}.",
            "Each candidate below is one algorithm together with one complete, legal "
            "hyperparameter configuration. Choose candidates by candidate_id.",
        ]
        env_block = next(
            b for b in self.inventory["environments"].values()
            if b["internal_name"] == self.environment
        )
        for alg_name, alg_block in env_block["algorithms"].items():
            knobs = [k["name"] for k in alg_block["knobs"]]
            lines.append("")
            lines.append(
                f"{alg_name} — {alg_block['n_configurations']} candidates, "
                f"{alg_block['seeds_per_configuration']} seeds each"
            )
            lines.append("  " + "  ".join(knobs))
            for entry in alg_block["configurations"]:
                values = "  ".join(str(entry["values"][k]) for k in knobs)
                lines.append(f"  {entry['id']}  {values}")
        return "\n".join(lines) + "\n"

    def resolve_action(self, instance_id: str, action: Mapping[str, Any]) -> Candidate:
        extra = [k for k in action if k != "candidate_id"]
        if extra:
            raise AdapterError(f"unknown fields: {extra}")
        cid = action.get("candidate_id")
        if not isinstance(cid, str) or not cid:
            raise AdapterError("candidate_id must be a non-empty string")
        if cid not in self._index:
            raise AdapterError(f"unknown candidate_id: {cid}")
        alg_display, values = self._display[cid]
        return Candidate(
            candidate_id=cid,
            config=(("algorithm", alg_display),)
            + tuple((k, str(v)) for k, v in values.items()),
        )

    # -- evidence ----------------------------------------------------------------------

    def native_differs_from_controlled(self) -> bool:
        """Native RL logging is denser than the <=64 equal-progress controlled grid."""
        return True

    def _cce_path(self, candidate_id: str, regime: str = "controlled") -> Path:
        alg, _ = self._index[candidate_id]
        if regime == "controlled":
            root = self.cce_cache
        elif regime == "native":
            if self.native_cache is None:
                raise AdapterError(f"{self.world_id}: no native RL cache configured")
            root = self.native_cache
        else:
            raise AdapterError(f"unknown evidence regime: {regime}")
        return root / self.environment / alg / f"{candidate_id}.json"

    def load_evidence(
        self,
        instance_id: str,
        candidate: Candidate,
        regime: str = "controlled",
    ) -> CanonicalEvidenceV1:
        cid = candidate.candidate_id
        alg, _ = self._index[cid]
        path = self._cce_path(cid, regime)
        if not path.is_file():
            job = "build_rl_cce.sbatch" if regime == "controlled" else "build_rl_cce_native.sbatch"
            raise AdapterError(
                f"missing {regime} canonical evidence for {cid} at {path}. "
                f"Build the cache first: sbatch scripts/{job}"
            )
        obj = _read_json(path)
        content = obj["content"]
        family = "off_policy" if alg in OFF_POLICY else "on_policy"
        wanted = list(self.metrics[family])

        traj = content["trajectories"]
        progress = [float(v) for v in traj["x"]["progress"]]
        by_name = {m["name"]: m for m in traj["metrics"]}
        missing = [m for m in wanted if m not in by_name]
        if missing:
            raise AdapterError(f"{cid}: canonical evidence lacks metrics {missing}")

        panels = []
        for position, name in enumerate(wanted):
            metric = by_name[name]
            title, ylabel = PANEL_LABELS[name]
            note = None
            if position == 0 and self.panel1_kind == "event":
                title = FREEWAY_PANEL1_TITLE
                xs, means, sds, ns = [], [], [], []
                for i, mean in enumerate(metric["mean"]):
                    if mean is None:
                        continue
                    xs.append(progress[i])
                    means.append(mean)
                    sds.append(metric["sd"][i])
                    ns.append(metric["n"][i])
                if not xs:
                    raise AdapterError(f"{cid}: no completed-episode return observations")
                series = series_from_events(name, xs, means, sds, ns)
                note = f"Observed completed-episode return events: {len(xs)}"
            else:
                series = series_from_grid(
                    name, progress, metric["mean"], metric["sd"], metric["n"]
                )
            panels.append(
                Panel(
                    key=name,
                    title=title,
                    x_label="training progress",
                    y_label=ylabel,
                    series=(series,),
                    note=note,
                )
            )

        endpoint = {m["name"]: m for m in content["endpoint"]["metrics"]}
        objective_key = self.cfg["objective"]["key"]
        if objective_key not in endpoint:
            raise AdapterError(f"{cid}: endpoint lacks {objective_key}")
        primary = endpoint[objective_key]

        # EXACTLY ONE row: the primary objective, and nothing else. `performance` comes from an
        # INDEPENDENT evaluation of each seed's final checkpoint, so it is not recoverable from
        # the training trajectory -- hence objective_in_trajectory=False, which makes the renderer
        # state it neutrally and identically to Text, Vision and Endpoint.
        #
        # The auxiliary evaluation scalars (hits, up_action_frac, hover/perf, race/perf, score,
        # per-env return distributions, quantiles, episode lengths) are DELIBERATELY excluded.
        # They are evaluation-side diagnostics, not the frozen canonical training evidence, and
        # exposing them would differ across worlds (Drone 4, Freeway 2, Tower 1), breaking
        # cross-world comparability of the evidence channels. They remain available to the
        # private analysis path.
        summary = [
            (
                "held-out evaluation performance",
                f"{fmt(primary['mean'])} ± {fmt(primary['sd'])}",
            ),
        ]

        experiment = content["experiment"]
        return CanonicalEvidenceV1(
            world_id=self.world_id,
            candidate_id=cid,
            config=candidate.config,
            summary=tuple(summary),
            objective_in_trajectory=False,
            panels=tuple(panels),
            source_ids=tuple(f"seed_{s}" for s in range(int(experiment["n_seeds"]))),
            evidence_regime=regime,
            provenance=(
                ("bank_fingerprint", _sha256_file(self.release / "manifest.json")),
                ("evidence_sha256", obj["evidence_sha256"]),
                ("metric_set", traj["metric_set"]),
                ("sampling", str(traj["sampling"].get("method", traj["sampling"]))),
                ("progress_unit", str(experiment["progress_unit"])),
                ("realized_budget", str(experiment["realized_budget"])),
                ("native_steps_first_last", f"{traj['x']['steps'][0]}..{traj['x']['steps'][-1]}"),
                ("positions", str(len(progress))),
                ("family", family),
            ),
        )

    # -- private: oracle construction only ---------------------------------------------

    def objective_scores(self) -> dict[str, float]:
        """Cross-candidate outcomes. ONLY scripts/make_oracle.py may call this."""
        key = self.cfg["objective"]["key"]
        scores: dict[str, float] = {}
        for cid in sorted(self._index):
            obj = _read_json(self._cce_path(cid, "controlled"))
            metrics = {m["name"]: m for m in obj["content"]["endpoint"]["metrics"]}
            scores[cid] = float(metrics[key]["mean"])
        return scores


def _sha256_file(path: Path) -> str:
    import hashlib

    return hashlib.sha256(path.read_bytes()).hexdigest()
