"""What the agent is asked, the run_experiment tool, and how its actions map to configurations."""
from __future__ import annotations

import base64
import json
import random
from functools import cached_property
from pathlib import Path

from visx.space import SearchSpace

PROMPTS = Path(__file__).parent / "prompts"
MAX_WORDS = 120
RATIONALE = {
    "rationale": {"type": "string", "description": (
        "Concise 3-4 sentence justification for this experiment, grounded in the evidence observed so far.")},
    "confidence": {"type": "integer", "minimum": 0, "maximum": 100,
                   "description": "Confidence in this choice, 0-100."},
}


class InvalidAction(ValueError):
    pass


def first_prompt(space: SearchSpace) -> str:
    text = (PROMPTS / "first_experiment.txt").read_text()
    for key, value in (("WORLD", space.meta["task"]), ("OBJECTIVE", space.meta["objective"]),
                       ("SEARCH_SPACE", space.meta["search_space"].rstrip())):
        text = text.replace("{{" + key + "}}", value)
    return text if text.endswith("\n") else text + "\n"


def budget_message(budget: str, steps: int) -> str:
    if budget == "shown":
        return (PROMPTS / "budget_shown.txt").read_text().replace("{{K}}", str(steps))
    return (PROMPTS / "budget_hidden.txt").read_text()


class Actions:
    """The legal actions of one search space."""

    def __init__(self, space: SearchSpace):
        self.space = space
        self.menu = space.meta.get("menu")
        props = space.meta["tool"]["parameters"]["properties"]
        self.fields = list(props)

    def tool(self, run: set[str], seed: int, list_ids: bool = False) -> dict:
        """The tool for this turn. A menu space lists only the configurations not yet run; with
        `list_ids`, an id space does too (used for Claude, as in the paper)."""
        tool = self._menu_tool(run, seed) if self.menu else _copy(self.space.meta["tool"])
        if list_ids and self.fields == ["candidate_id"]:
            tool["parameters"]["properties"]["candidate_id"]["enum"] = [c for c in self.space.config_ids if c not in run]
        tool["parameters"]["properties"].update(_copy(RATIONALE))
        tool["parameters"]["required"] += list(RATIONALE)
        return tool

    def resolve(self, selection: dict) -> str:
        if self.menu and set(selection) == {"configuration"}:
            cid = self._by_entry.get(str(selection["configuration"]).strip())
        elif self.fields == ["candidate_id"]:
            cid = selection.get("candidate_id") if selection.get("candidate_id") in self._ids else None
        elif set(selection) == set(self.fields):
            cid = self._by_values.get(tuple(_level(selection[f]) for f in self.fields))
        else:
            cid = None
        if cid is None:
            raise InvalidAction("This configuration is not in the allowed search space. Choose a legal configuration.")
        return cid

    def describe(self, selection: dict, as_sent: bool = False) -> str:
        """The agent's own choice as one line of the run log, in tool field order unless `as_sent`."""
        if set(selection) == {"configuration"}:
            return str(selection["configuration"]).strip()
        order = list(selection) if as_sent else (
            [f for f in self.fields if f in selection] + [f for f in selection if f not in self.fields])
        return "  ".join(f"{k}={selection[k]}" for k in order)

    def _menu_tool(self, run: set[str], seed: int) -> dict:
        ids = list(self.space.config_ids)
        random.Random(f"{self.menu['seed']}|{seed}").shuffle(ids)  # rank-neutral, fixed per replicate
        entries = [self._entry(c) for c in ids if c not in run]
        legend = " / ".join(self.menu["alias"].get(f, f) for f in self.menu["fields"])
        abbrev = "; ".join(f"{v} = {k}" for k, v in sorted(self.menu["abbrev"].items()))
        return {"type": "function", "name": "run_experiment", "description": (
            "Run one configuration from the list. Every entry is a complete configuration that has NOT yet been "
            "run in this episode; configurations already run are not listed, so each choice is necessarily a new "
            f"experiment. Entries are slash-separated in this field order: {legend}{f' ({abbrev})' if abbrev else ''}. "
            "The experiments already run in this episode are listed in the same short form. "
            "The list is in no meaningful order."),
            "parameters": {"type": "object", "properties": {"configuration": {
                "type": "string", "enum": entries,
                "description": f"One unrun configuration, copied exactly from the list. Order: {legend}."}},
                "required": ["configuration"], "additionalProperties": False}}

    def _entry(self, cid: str) -> str:
        params = self.space.params(cid)
        return "/".join(self.menu["abbrev"].get(params[f], params[f]) for f in self.menu["fields"])

    @cached_property
    def _ids(self) -> set[str]:
        return set(self.space.config_ids)

    @cached_property
    def _by_entry(self) -> dict[str, str]:
        return {self._entry(c): c for c in self.space.config_ids}

    @cached_property
    def _by_values(self) -> dict[tuple, str]:
        return {tuple(_level(self.space.params(c)[f]) for f in self.fields): c for c in self.space.config_ids}


def validate(metadata: dict) -> dict:
    rationale, confidence = metadata.get("rationale"), metadata.get("confidence")
    missing = [f for f in RATIONALE if f not in metadata]
    if missing:
        raise InvalidAction(f"Invalid action metadata: missing required fields: {missing}")
    if not isinstance(rationale, str) or not rationale.strip():
        raise InvalidAction("Invalid action metadata: rationale must be a non-empty string")
    if len(rationale.split()) > MAX_WORDS:
        raise InvalidAction(f"Invalid action metadata: rationale is {len(rationale.split())} words; "
                            f"keep it to 3-4 concise sentences (at most {MAX_WORDS} words)")
    if isinstance(confidence, bool) or not isinstance(confidence, int):
        raise InvalidAction("Invalid action metadata: confidence must be an integer from 0 to 100")
    if not 0 <= confidence <= 100:
        raise InvalidAction(f"Invalid action metadata: confidence {confidence} is outside 0-100")
    return {"rationale": rationale, "confidence": confidence}


def user_message(text: str) -> dict:
    return {"type": "message", "role": "user", "content": [{"type": "input_text", "text": text}]}


def result_items(call_id: str, text: str, png: bytes | None) -> list[dict]:
    """The tool result, plus the plot as a separate image message under Vision."""
    items = [{"type": "function_call_output", "call_id": call_id, "output": text}]
    if png is not None:
        url = "data:image/png;base64," + base64.standard_b64encode(png).decode("ascii")
        items.append({"type": "message", "role": "user", "content": [{"type": "input_image", "image_url": url}]})
    return items


def _level(value) -> str:
    """One spelling per value, so 48, 48.0 and "48" match."""
    try:
        return repr(float(value))
    except (TypeError, ValueError):
        return str(value)


def _copy(obj):
    return json.loads(json.dumps(obj))
