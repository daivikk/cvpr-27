"""The adapter contract: five small methods, no model calls, no loop, no condition."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping, Protocol

from evals.evidence import CanonicalEvidenceV1


@dataclass(frozen=True)
class InstanceSpec:
    """One experimental world."""

    world_id: str
    domain: str
    task: str
    n_candidates: int
    objective_key: str
    direction: str  # "maximize" | "minimize"
    bank_fingerprint: str

    def __post_init__(self) -> None:
        if self.direction not in ("maximize", "minimize"):
            raise ValueError(f"bad direction: {self.direction}")


@dataclass(frozen=True)
class Candidate:
    """A resolved legal experiment. `display` is agent-facing; nothing here is private."""

    candidate_id: str
    config: tuple[tuple[str, str], ...] = field(default=())

    def __post_init__(self) -> None:
        if not self.candidate_id:
            raise ValueError("empty candidate_id")


class AdapterError(ValueError):
    """Illegal action, or an artifact that does not satisfy a frozen invariant."""


class DomainAdapter(Protocol):
    """Adapters are deliberately boring.

    They never own: model calls, the episode loop, retries, budget, the renderer condition,
    private scoring, statistics, or result logging. Those belong to shared code.

    An adapter may read the endpoint outcome of the candidate it was asked to resolve, including
    from a frozen gold file. It must never read unqueried outcomes, cross-candidate rankings, or
    an oracle file.
    """

    def instances(self) -> list[InstanceSpec]: ...

    def candidate_ids(self, instance_id: str) -> list[str]: ...

    def candidate(self, instance_id: str, candidate_id: str) -> Candidate: ...

    def action_schema(self, instance_id: str) -> dict[str, Any]: ...

    def search_space_prompt(self, instance_id: str) -> str: ...

    def resolve_action(self, instance_id: str, action: Mapping[str, Any]) -> Candidate: ...

    def load_evidence(self, instance_id: str, candidate: Candidate) -> CanonicalEvidenceV1: ...


# ======================================================================================
# Remaining-candidate action interface, shared by every world.
#
# The tool is rebuilt each turn from the branch's own observed set as ONE enum of the
# configurations not yet run, so a duplicate is unsubmittable by construction rather than
# rejected after the fact.
#
# ORDERING IS A SCIENTIFIC CONTROL, not a formatting detail. Bank config-id order is
# strongly correlated with objective rank (measured: ConvNeXt Spearman -0.76, Pedestrian
# -0.50), so listing candidates in bank order would leak a quality signal through position
# alone. The menu is therefore shuffled with a deterministic per-(world, replicate) seed:
# reproducible, identical across every branch of a fork, and uncorrelated with rank.
# ======================================================================================

ENUM_VERSION = "remaining_enum.v2"
CONFIGURATION_FIELD = "configuration"


class RemainingEnumMixin:
    """Mixin giving an adapter the remaining-candidate menu. Requires `enum_fields`."""

    ENUM_VERSION = ENUM_VERSION
    CONFIGURATION_FIELD = CONFIGURATION_FIELD
    # Long literal -> short token, for values whose full text carries no extra information.
    ENUM_ABBREV: dict[str, str] = {}
    # Field name -> short name used in the legend only.
    ENUM_FIELD_ALIAS: dict[str, str] = {}

    @property
    def enum_fields(self) -> tuple[str, ...]:
        raise NotImplementedError("adapter must declare enum_fields")

    def config_legend(self) -> str:
        return " / ".join(self.ENUM_FIELD_ALIAS.get(f, f) for f in self.enum_fields)

    def describe_config(self, config, *, compact: bool = True) -> str:
        """Canonical one-line form, in enum field order.

        Byte-identical to the runner's already-run log, so a logged experiment can be matched
        to a menu entry by eye and by exact string.
        """
        d = dict(config)
        if not compact:
            return "  ".join(f"{f}={d[f]}" for f in self.enum_fields)
        return "/".join(self.ENUM_ABBREV.get(str(d[f]), str(d[f])) for f in self.enum_fields)

    def enum_order(self, instance_id: str, order_seed: int | str = 0) -> list[str]:
        """Deterministic, rank-neutral candidate order. Identical for every branch of a fork."""
        import random

        ids = list(self.candidate_ids(instance_id))
        random.Random(f"{self.ENUM_VERSION}|{instance_id}|{order_seed}").shuffle(ids)
        return ids

    def _description_index(self, instance_id: str) -> dict[str, str]:
        cache = getattr(self, "_desc_index_cache", None)
        if cache is None or cache[0] != instance_id:
            index = {
                self.describe_config(self.candidate(instance_id, cid).config): cid
                for cid in self.candidate_ids(instance_id)
            }
            cache = (instance_id, index)
            self._desc_index_cache = cache
        return cache[1]

    def remaining_action_schema(
        self, instance_id: str, observed, *, order_seed: int | str = 0
    ) -> dict[str, Any]:
        observed = set(observed or ())
        remaining = [
            self.describe_config(self.candidate(instance_id, cid).config)
            for cid in self.enum_order(instance_id, order_seed)
            if cid not in observed
        ]
        if not remaining:
            raise AdapterError("no unrun configurations remain")
        legend = self.config_legend()
        abbrev = "; ".join(f"{v} = {k}" for k, v in sorted(self.ENUM_ABBREV.items()))
        note = f" ({abbrev})" if abbrev else ""
        return {
            "type": "function",
            "name": "run_experiment",
            "description": (
                "Run one configuration from the list. Every entry is a complete configuration "
                "that has NOT yet been run in this episode; configurations already run are not "
                "listed, so each choice is necessarily a new experiment. Entries are "
                f"slash-separated in this field order: {legend}{note}. The experiments already "
                "run in this episode are listed in the same short form. The list is in no "
                "meaningful order."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    CONFIGURATION_FIELD: {
                        "type": "string",
                        "enum": remaining,
                        "description": (
                            "One unrun configuration, copied exactly from the list. "
                            f"Order: {legend}."
                        ),
                    }
                },
                "required": [CONFIGURATION_FIELD],
                "additionalProperties": False,
            },
        }

    def _candidate_by_description(self, instance_id: str, text: str) -> Candidate:
        cid = self._description_index(instance_id).get(str(text).strip())
        if cid is None:
            raise AdapterError(f"unknown configuration: {text!r}")
        return self.candidate(instance_id, cid)

    def resolve_enum_action(self, instance_id: str, action: Mapping[str, Any]):
        """Resolve a menu selection, or return None if this is not a menu action."""
        if set(action) == {CONFIGURATION_FIELD}:
            return self._candidate_by_description(instance_id, action[CONFIGURATION_FIELD])
        return None
