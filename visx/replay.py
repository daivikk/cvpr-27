"""Matched-state replay: from one frozen research state, ask for the next experiment several times
under Text and several times under Vision. Only the presentation of past results differs."""
from __future__ import annotations

import copy
import json

from visx import present
from visx.agent import Actions, result_items, user_message
from visx.providers import Anthropic, client_for
from visx.search import SearchFailed, decide
from visx.space import SearchSpace, traces


def load_state(state_id: str) -> dict:
    row = next((r for r in traces("replay_states") if r["state_id"] == state_id), None)
    if row is None:
        raise KeyError(f"no replay state {state_id!r}")
    return {**row, "prefix": json.loads(row["prefix"]), "turns": json.loads(row["turns"])}


def transcript(space: SearchSpace, state: dict, presentation: str) -> list[dict]:
    """The conversation up to the replayed decision, with every past result shown one way."""
    actions = Actions(space)
    items = copy.deepcopy(state["prefix"])
    history = []
    for turn in state["turns"]:
        if turn["step"] > 1:
            items += [user_message(m) for m in turn["rejection_messages"]]
            call = {"type": "function_call", "call_id": turn["call_id"], "name": "run_experiment",
                    "arguments": json.dumps(turn["action"])}
            said = [{"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": turn["assistant_text"]}]}
                    ] if turn["assistant_text"] else []
            items += [call] + said if state["model"].startswith("grok") else said + [call]  # provider's own order
        history.append(actions.describe({k: v for k, v in turn["action"].items() if k not in ("rationale", "confidence")}))
        result = space.run(turn["config_id"])
        if presentation == "vision":
            text, png = present.vision(result, turn["step"], history)
        else:
            text, png = present.text(result, turn["step"], history), None
        items += result_items(turn["call_id"], text, png)
        if turn["step"] == 1:
            items.append(user_message(state["budget_message"]))
    return items


def replay(space: SearchSpace, state: dict, presentation: str, samples: int = 4, model: str | None = None,
           client=None) -> list[dict]:
    model = model or state["model"]
    client = client or client_for(model)
    actions = Actions(space)
    run = [t["config_id"] for t in state["turns"]]
    history = [actions.describe({k: v for k, v in t["action"].items() if k not in ("rationale", "confidence")})
               for t in state["turns"]]
    tool = actions.tool(set(run), state["replicate"], list_ids=isinstance(client, Anthropic))
    out = []
    for sample in range(samples):
        record = {"state_id": state["state_id"], "model": model, "presentation": presentation, "sample": sample}
        try:
            _, cid, _, meta, usage, rejects = decide(client, transcript(space, state, presentation), tool, actions, history, run)
            record.update(config_id=cid, **meta, rejects=rejects, usage=usage, status="valid")
        except SearchFailed as exc:
            record.update(status=f"invalid: {exc}")
        out.append(record)
    return out
