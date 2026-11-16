"""Forecasting adapter (Pedestrian / Electricity / Traffic).

Reads the forecasting bank's JSON files directly.

Two sources, with different privacy status:
  evidence/<ds>/<tag>/  -- participant-facing canonical evidence, provably scalar-free
  bank/<ds>/full_v1/    -- gold summaries. ONLY the queried candidate's mean_mase is read, and it
                           goes only into the exact shared summary. Cross-candidate outcomes are
                           never touched here.
"""

from __future__ import annotations

import json
import statistics
from pathlib import Path
from typing import Any, Mapping, Sequence

from evals.adapters.base import AdapterError, Candidate, InstanceSpec, RemainingEnumMixin
from evals.evidence import CanonicalEvidenceV1, Panel, fmt, series_from_grid


def _read_json(path: Path) -> Any:
    with path.open() as fh:
        return json.load(fh)


def _floats(values: Sequence[str]) -> list[float]:
    return [float(v) for v in values]


def _bin_means(values: Sequence[float], width: int) -> list[float]:
    """Mean-bin consecutive blocks of `width`. width == 1 is the identity."""
    if width <= 1:
        return list(values)
    if len(values) % width:
        raise AdapterError(f"cannot bin {len(values)} values by {width}")
    return [
        sum(values[i : i + width]) / width for i in range(0, len(values), width)
    ]


class ForecastingAdapter(RemainingEnumMixin):
    def __init__(self, world_id: str, cfg: Mapping[str, Any], data_root: Path) -> None:
        self.world_id = world_id
        self.cfg = cfg
        bank_cfg = cfg["bank"]
        self.bank_root = data_root / bank_cfg["root"]
        self.evidence_root = data_root / bank_cfg["evidence"]
        self.horizon_bin = int(bank_cfg["horizon_bin"])
        self.n_origins = int(bank_cfg["n_origins"])

        self.registry = _read_json(self.bank_root / "registry.json")
        self.verify = _read_json(self.bank_root / "verify.json")
        self.shared = _read_json(self.evidence_root / "shared.json")
        self.evidence_index = _read_json(self.evidence_root / "index.json")

        fingerprint = self.verify["bank_fingerprint"]
        if fingerprint != bank_cfg["fingerprint"]:
            raise AdapterError(
                f"{world_id}: bank fingerprint {fingerprint} != pinned {bank_cfg['fingerprint']}"
            )

        self.factor_order: tuple[str, ...] = tuple(self.registry["factor_order"])
        self.factors: dict[str, list[Any]] = self.registry["factors"]
        self.fixed: dict[str, Any] = self.registry.get("fixed_factors") or {}
        self.configs: dict[str, dict[str, Any]] = self.registry["configs"]

        # Deterministic action -> candidate map over the swept factors only.
        self._by_levels: dict[tuple[str, ...], str] = {}
        for cid in sorted(self.configs):
            key = self._levels_key(self.configs[cid])
            if key in self._by_levels:
                raise AdapterError(f"{world_id}: duplicate factor tuple for {cid}")
            self._by_levels[key] = cid
        if len(self._by_levels) != len(self.configs):
            raise AdapterError(f"{world_id}: candidate identities are not unique")

    def _levels_key(self, levels: Mapping[str, Any]) -> tuple[str, ...]:
        return tuple(str(levels[f]) for f in self.factor_order)

    # -- instance ----------------------------------------------------------------------

    def instances(self) -> list[InstanceSpec]:
        return [
            InstanceSpec(
                world_id=self.world_id,
                domain=self.cfg["domain"],
                task=self.cfg["task"],
                n_candidates=len(self.configs),
                objective_key=self.cfg["objective"]["key"],
                direction=self.cfg["objective"]["direction"],
                bank_fingerprint=self.verify["bank_fingerprint"],
            )
        ]

    # The menu interface is WIRED but not enabled: forecasting has produced 0 duplicate
    # actions in 104 branches (two rounds, including before the stale-blacklist fix), so it
    # stays on the factorized schema. Enabling it is a one-line change to
    # actions.interface_by_world in the protocol -- no code change needed.
    @property
    def enum_fields(self) -> tuple[str, ...]:
        return tuple(self.factor_order)

    def candidate_ids(self, instance_id: str) -> list[str]:
        return sorted(self.configs)

    def candidate(self, instance_id: str, candidate_id: str) -> Candidate:
        levels = self.configs[candidate_id]
        return Candidate(
            candidate_id=candidate_id,
            config=tuple((f, str(levels[f])) for f in self.factor_order),
        )

    # -- agent-facing ------------------------------------------------------------------

    def action_schema(self, instance_id: str) -> dict[str, Any]:
        properties: dict[str, Any] = {}
        for field in self.factor_order:
            values = self.factors[field]
            if all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in values):
                properties[field] = {"type": "number", "enum": [float(v) for v in values]}
            else:
                properties[field] = {"type": "string", "enum": [str(v) for v in values]}
        return {
            "type": "function",
            "name": "run_experiment",
            "description": (
                "Run one forecasting configuration you have NOT already run in this episode, "
                "from the allowed grid. Repeating an earlier configuration is rejected."
            ),
            "parameters": {
                "type": "object",
                "properties": properties,
                "required": list(self.factor_order),
                "additionalProperties": False,
            },
        }

    def search_space_prompt(self, instance_id: str) -> str:
        s = self.shared
        lines = [
            "LEGAL SEARCH SPACE",
            "",
            f"Global model, recursive one-step forecasting. Horizon {s['horizon']} "
            f"({s['frequency']}), seasonal period {s['season_m']}.",
            f"Each configuration is evaluated on {self.n_origins} forecast origins "
            f"over {s['n_series']} series.",
            "Each experiment sets every field below.",
        ]
        for field in self.factor_order:
            lines.append("")
            lines.append(f"{field}:")
            for v in self.factors[field]:
                lines.append(f"  {v}")
        if self.fixed:
            lines.append("")
            lines.append("Held fixed for every configuration:")
            for k, v in sorted(self.fixed.items()):
                lines.append(f"  {k} = {v}")
        return "\n".join(lines) + "\n"

    def resolve_action(self, instance_id: str, action: Mapping[str, Any]) -> Candidate:
        enum_hit = self.resolve_enum_action(instance_id, action)
        if enum_hit is not None:
            return enum_hit
        missing = [f for f in self.factor_order if f not in action]
        if missing:
            raise AdapterError(f"missing fields: {missing}")
        extra = [k for k in action if k not in self.factor_order]
        if extra:
            raise AdapterError(f"unknown fields: {extra}")
        for field in self.factor_order:
            legal = {str(v) for v in self.factors[field]}
            if _as_level(action[field]) not in legal:
                raise AdapterError(f"illegal value for {field}: {action[field]!r}")
        key = tuple(_as_level(action[f]) for f in self.factor_order)
        cid = self._by_levels.get(key)
        if cid is None:
            raise AdapterError(f"no configuration for {dict(action)}")
        return Candidate(
            candidate_id=cid,
            config=tuple((f, str(self.configs[cid][f])) for f in self.factor_order),
        )

    # -- evidence ----------------------------------------------------------------------

    def load_evidence(
        self,
        instance_id: str,
        candidate: Candidate,
        regime: str = "controlled",
    ) -> CanonicalEvidenceV1:
        cid = candidate.candidate_id
        record = _read_json(self.evidence_root / "canonical" / f"{cid}.json")
        if record["shared_fingerprint"] != self.shared["fingerprint"]:
            raise AdapterError(f"{cid}: shared fingerprint mismatch")
        expected = self.evidence_index["records"].get(cid)
        if expected is not None and record["fingerprint"] != expected:
            raise AdapterError(f"{cid}: evidence fingerprint mismatch")

        gold = _read_json(self.bank_root / cid / "summary.json")

        # BOTH regimes derive from the same frozen source arrays, so the ONLY difference between
        # them is the bin width. The participant `canonical/` error arrays are pre-quantized to
        # `error_decimals`, while the gold horizon arrays are full precision; reading one for
        # controlled and the other for native would make numeric precision a second, unintended
        # difference between regimes. The gold arrays are the higher-precision source and
        # bin_means(gold, horizon_bin) reproduces the participant arrays (verified over all 144
        # configs), so they serve both regimes. Nothing is recomputed; the bank is untouched.
        if regime == "native":
            width = 1
            x = [float(h) for h in self.shared["future_h"]]
        elif regime == "controlled":
            width = self.horizon_bin
            x = _floats(self.shared["bin_centers"])
        else:
            raise AdapterError(f"unknown evidence regime: {regime}")

        actual = _bin_means(_floats(self.shared["actual_future"]), width)
        predicted = _bin_means(_floats(record["predicted_future"]), width)
        by_origin = [
            _bin_means([float(v) for v in row], width) for row in gold["horizon_sae_by_origin"]
        ]
        signed = _bin_means([float(v) for v in gold["horizon_sse_pooled"]], width)

        bin_x = x
        if len(actual) != len(bin_x) or len(predicted) != len(bin_x) or len(signed) != len(bin_x):
            raise AdapterError(f"{cid}: series length != x length in regime {regime}")

        # Absolute error: aggregate the 5 per-origin rows to mean +/- SD across origins.
        # Identical definition in both regimes; only the number of horizon positions differs.
        if len(by_origin) != self.n_origins:
            raise AdapterError(f"{cid}: expected {self.n_origins} origins")
        if any(len(row) != len(bin_x) for row in by_origin):
            raise AdapterError(f"{cid}: per-origin row length != x length in regime {regime}")
        abs_mean = [statistics.fmean(col) for col in zip(*by_origin)]
        abs_sd = [statistics.stdev(col) for col in zip(*by_origin)]

        panels = (
            Panel(
                key="forecast",
                title="Observed future vs prediction",
                x_label="forecast step h",
                y_label=f"series {self.shared['representative_series_id']}",
                series=(
                    series_from_grid("observed", bin_x, actual),
                    series_from_grid("predicted", bin_x, predicted),
                ),
                note="h = 1 is the first forecast hour after the origin",
            ),
            Panel(
                key="abs_error",
                title="Absolute error vs horizon",
                x_label="forecast step h",
                y_label="scaled absolute error",
                series=(series_from_grid("abs_error", bin_x, abs_mean, abs_sd),),
                note=f"mean ± SD over {self.n_origins} forecast origins",
            ),
            Panel(
                key="signed_error",
                title="Signed error vs horizon",
                x_label="forecast step h",
                y_label="scaled signed error",
                series=(series_from_grid("signed_error", bin_x, signed),),
                note=f"pooled over {self.n_origins} forecast origins",
            ),
        )

        by_origin_mase = [float(v) for v in gold["mase_by_origin"]]
        mean_mase = float(gold["mean_mase"])
        sd_mase = statistics.stdev(by_origin_mase)

        # EXACTLY ONE row: the primary objective. `mean_mase` is the mean of the `abs_error`
        # panel (verified exact to 10 significant figures on the frozen bank; recoverable from the
        # shown, binned, quantized panel to ~1e-5, with zero adjacent-rank pairs inside that
        # noise). So Text and Vision recover it from their own representation and it is NOT
        # restated to them. The direction ("minimize") is stated once in the task prompt, not here.
        # EXACTLY ONE NUMBER. The across-origin SD of MASE was previously appended here, which
        # gave Endpoint a spread statistic the rich arms cannot recover: they see `abs_error` as
        # mean +/- SD *per horizon* (SD across origins at each horizon), and the SD of the five
        # per-origin MASEs is a different quantity. That made Endpoint hold information Text and
        # Vision did not, in the three forecasting worlds. `sd_mase` stays available to the
        # private analysis path; it is not agent-visible.
        summary = ((f"Mean MASE over {self.n_origins} forecast origins", fmt(mean_mase)),)

        return CanonicalEvidenceV1(
            world_id=self.world_id,
            candidate_id=cid,
            config=candidate.config,
            summary=summary,
            objective_in_trajectory=True,
            panels=panels,
            source_ids=tuple(f"origin_{i:02d}" for i in range(self.n_origins)),
            evidence_regime=regime,
            provenance=(
                ("bank_fingerprint", self.verify["bank_fingerprint"]),
                ("evidence_fingerprint", record["fingerprint"]),
                ("shared_fingerprint", self.shared["fingerprint"]),
                ("metric_set", "fcst_core_v1"),
                (
                    "sampling",
                    "native_horizon" if regime == "native"
                    else f"mean_binned_h{self.horizon_bin}",
                ),
                ("horizon_positions", str(len(bin_x))),
            ),
        )

    def native_differs_from_controlled(self) -> bool:
        """Pedestrian is already at native horizon resolution (horizon_bin == 1)."""
        return self.horizon_bin > 1

    # -- private: oracle construction only ---------------------------------------------

    def objective_scores(self) -> dict[str, float]:
        """Cross-candidate outcomes. ONLY scripts/make_oracle.py may call this."""
        return {
            cid: float(_read_json(self.bank_root / cid / "summary.json")["mean_mase"])
            for cid in sorted(self.configs)
        }


def _as_level(value: Any) -> str:
    """Canonicalize an action value to its registry level string (48.0 -> '48')."""
    if isinstance(value, bool):
        return str(value)
    if isinstance(value, float) and value.is_integer():
        return str(int(value))
    return str(value)
