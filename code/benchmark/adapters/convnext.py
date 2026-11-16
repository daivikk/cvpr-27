"""ConvNeXt-Atto / ImageNet-1K adapter.

Thin wrapper over the already-validated `scripts.bank.Bank`, which owns canonical hyperparameter
keys, exact-Cartesian completeness, summary-vs-metrics cross-validation and the bank fingerprint.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping

from evals.adapters.base import AdapterError, Candidate, InstanceSpec, RemainingEnumMixin
from evals.evidence import CanonicalEvidenceV1, Panel, fmt, series_from_grid
from scripts.bank import Bank, BankError

PANELS = (
    ("val_acc", "Validation accuracy", "validation accuracy (%)"),
    ("train_loss", "Training loss", "training loss"),
    ("val_loss", "Validation loss", "validation loss"),
)


class ConvNeXtAdapter(RemainingEnumMixin):
    # randaugment is the one swept value whose literal is long and carries no information
    # beyond its magnitude; every other field prints its own value verbatim.
    ENUM_ABBREV = {"rand-m5-mstd0.5-inc1": "m5", "rand-m9-mstd0.5-inc1": "m9"}
    ENUM_FIELD_ALIAS = {"weight_decay": "wd", "random_erasing_prob": "erase"}

    @property
    def enum_fields(self) -> tuple[str, ...]:
        return tuple(self.action_fields)

    def __init__(self, world_id: str, cfg: Mapping[str, Any], repo_root: Path) -> None:
        self.world_id = world_id
        self.cfg = cfg
        bank_cfg = cfg["bank"]
        self.action_fields = tuple(cfg["action_fields"])
        self.bank = Bank(
            root=repo_root / bank_cfg["root"],
            required_seeds=bank_cfg["required_seeds"],
            action_fields=self.action_fields,
            trajectory_fields=("train_loss", "val_loss", "val_acc"),
            objective=cfg["objective"]["key"],
            inventory_path=repo_root / bank_cfg["inventory"],
        )
        self.bank.validate()

    # -- instance ----------------------------------------------------------------------

    def instances(self) -> list[InstanceSpec]:
        return [
            InstanceSpec(
                world_id=self.world_id,
                domain=self.cfg["domain"],
                task=self.cfg["task"],
                n_candidates=len(self.bank.complete_config_ids()),
                objective_key=self.cfg["objective"]["key"],
                direction=self.cfg["objective"]["direction"],
                bank_fingerprint=self.bank.fingerprint(),
            )
        ]

    def candidate_ids(self, instance_id: str) -> list[str]:
        return self.bank.complete_config_ids()

    def candidate(self, instance_id: str, candidate_id: str) -> Candidate:
        result = self.bank.get_config(candidate_id)
        return Candidate(
            candidate_id=candidate_id,
            config=tuple((f, str(result.hparams[f])) for f in self.action_fields),
        )

    # -- agent-facing ------------------------------------------------------------------

    def action_schema(self, instance_id: str) -> dict[str, Any]:
        space = self.bank.search_space()
        properties: dict[str, Any] = {}
        for field in self.action_fields:
            values = space[field]
            if all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in values):
                properties[field] = {"type": "number", "enum": [float(v) for v in values]}
            else:
                properties[field] = {"type": "string", "enum": [str(v) for v in values]}
        return {
            "type": "function",
            "name": "run_experiment",
            "description": (
                "Run one configuration you have NOT already run in this episode, from the "
                "allowed hyperparameter sweep. Repeating an earlier configuration is rejected."
            ),
            "parameters": {
                "type": "object",
                "properties": properties,
                "required": list(self.action_fields),
                "additionalProperties": False,
            },
        }

    def search_space_prompt(self, instance_id: str) -> str:
        space = self.bank.search_space()
        lines = ["LEGAL SEARCH SPACE", "", "Each experiment sets every field below."]
        for field in self.action_fields:
            lines.append("")
            lines.append(f"{field}:")
            for v in space[field]:
                lines.append(f"  {v}")
        return "\n".join(lines) + "\n"

    def resolve_action(self, instance_id: str, action: Mapping[str, Any]) -> Candidate:
        # Remaining-configuration interface: a single enum string, resolved by exact lookup.
        enum_hit = self.resolve_enum_action(instance_id, action)
        if enum_hit is not None:
            return enum_hit
        missing = [f for f in self.action_fields if f not in action]
        if missing:
            raise AdapterError(f"missing fields: {missing}")
        extra = [k for k in action if k not in self.action_fields]
        if extra:
            raise AdapterError(f"unknown fields: {extra}")
        try:
            result = self.bank.lookup_hparams(action)
        except BankError as exc:
            raise AdapterError(str(exc)) from exc
        return Candidate(
            candidate_id=result.config_id,
            config=tuple((f, str(result.hparams[f])) for f in self.action_fields),
        )

    # -- evidence ----------------------------------------------------------------------

    def native_differs_from_controlled(self) -> bool:
        """All 60 epochs are already retained under the controlled policy."""
        return False

    def load_evidence(
        self,
        instance_id: str,
        candidate: Candidate,
        regime: str = "controlled",
    ) -> CanonicalEvidenceV1:
        if regime not in ("controlled", "native"):
            raise AdapterError(f"unknown evidence regime: {regime}")
        result = self.bank.get_config(candidate.candidate_id)
        n_seeds = len(result.seeds)
        epochs = [e.epoch for e in result.epochs]

        panels = []
        for key, title, ylabel in PANELS:
            mean = [getattr(e, f"{key}_mean") for e in result.epochs]
            sd = [getattr(e, f"{key}_std") for e in result.epochs]
            has_sd = any(v is not None for v in sd)
            panels.append(
                Panel(
                    key=key,
                    title=title,
                    x_label="epoch",
                    y_label=ylabel,
                    series=(
                        series_from_grid(key, epochs, mean, sd if has_sd else None),
                    ),
                )
            )

        endpoint_mean = result.endpoint.val_acc_mean
        endpoint_sd = result.endpoint.val_acc_std
        # EXACTLY ONE row: the primary objective. The configuration lives in `config`, and `n`
        # is provenance, not evidence. `final_val_acc` IS the last point of the val_acc panel --
        # scripts/bank.py enforces that identity at load time -- so Text and Vision recover it
        # from their own representation and it is NOT restated to them.
        summary = [
            (
                "Final validation accuracy",
                fmt(endpoint_mean) if endpoint_sd is None
                else f"{fmt(endpoint_mean)} ± {fmt(endpoint_sd)}",
            ),
        ]

        return CanonicalEvidenceV1(
            world_id=self.world_id,
            candidate_id=candidate.candidate_id,
            config=candidate.config,
            summary=tuple(summary),
            objective_in_trajectory=True,
            panels=tuple(panels),
            source_ids=tuple(f"{candidate.candidate_id}/seed_{s}" for s in result.seeds),
            evidence_regime=regime,
            provenance=(
                ("bank_fingerprint", self.bank.fingerprint()),
                ("metric_set", "convnext_core_v1"),
                # Identical in both regimes: every epoch is already retained.
                ("sampling", "all_epochs"),
                ("epochs", str(len(epochs))),
            ),
        )

    # -- private: oracle construction only ---------------------------------------------

    def objective_scores(self) -> dict[str, float]:
        """Cross-candidate outcomes. ONLY scripts/make_oracle.py may call this."""
        return self.bank.objective_scores()
