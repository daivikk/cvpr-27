"""Complete searches. The agent picks a first experiment once; matched runs then start from it, one
per presentation and budget condition, and each picks `steps` more experiments."""
from __future__ import annotations

import copy
import json
from pathlib import Path

from visx import present
from visx.agent import RATIONALE, Actions, InvalidAction, budget_message, first_prompt, result_items, user_message, validate
from visx.providers import Anthropic, client_for
from visx.space import SearchSpace

MAX_REJECTS = 3  # per turn; rejected actions never use up the budget


class SearchFailed(RuntimeError):
    pass


def search(space: SearchSpace, model: str, replicate: int, presentations=("text", "vision"),
           budgets=("shown", "hidden"), steps: int = 15, client=None) -> list[dict]:
    """Return one record per (presentation, budget) run, all sharing the first experiment."""
    client = client or client_for(model)
    actions = Actions(space)
    list_ids = isinstance(client, Anthropic)
    items = [user_message(first_prompt(space))]
    first = decide(client, items, actions.tool(set(), replicate, list_ids), actions, [], [])
    runs = []
    for presentation in presentations:
        for budget in budgets:
            record = {"space": space.name, "model": model, "presentation": presentation, "budget": budget,
                      "replicate": replicate, "steps": [], "status": "completed"}
            try:
                _run(space, client, actions, copy.deepcopy(items), first, record, steps, list_ids)
            except SearchFailed as exc:
                record["status"] = f"failed: {exc}"
            runs.append(record)
    return runs


def _run(space, client, actions, items, decision, record, steps, list_ids):
    run, history = [], []
    for number in range(1, steps + 2):
        if number > 1:
            tool = actions.tool(set(run), record["replicate"], list_ids)
            decision = decide(client, items, tool, actions, history, run)
        call_id, cid, selection, meta, usage, rejects = decision
        result = space.run(cid)
        run.append(cid)
        history.append(actions.describe(selection))
        if record["presentation"] == "vision":
            text, png = present.vision(result, number, history)
        else:
            text, png = present.text(result, number, history), None
        items += result_items(call_id, text, png)
        if number == 1:
            items.append(user_message(budget_message(record["budget"], steps)))
        record["steps"].append({"step": number, "config_id": cid, "params": result.params,
                                "objective": result.objective, **meta, "rejects": rejects, "usage": usage})


def decide(client, items, tool, actions, history, run_order):
    """Ask until the agent picks a legal, new configuration. A rejected attempt is removed from the
    transcript and replaced by the reason, so the agent reasons again instead of repeating itself."""
    rejects, usage = 0, []
    while True:
        mark = len(items)
        response = client.create(items, tool)
        usage.append(response["usage"])
        items += [_replay(o) for o in response["output"]]
        call = next((o for o in response["output"] if o["type"] == "function_call" and o["name"] == "run_experiment"), None)
        try:
            if call is None:
                raise InvalidAction("You did not call the run_experiment tool. Every response must be a "
                                    "run_experiment tool call selecting one configuration.")
            args = json.loads(call["arguments"])
            selection = {k: v for k, v in args.items() if k not in RATIONALE}
            meta = validate({k: v for k, v in args.items() if k in RATIONALE})
            cid = actions.resolve(selection)
            if cid in run_order:
                raise InvalidAction(_duplicate_message(actions, selection, history, run_order.index(cid) + 1))
            return call["call_id"], cid, selection, meta, usage, rejects
        except InvalidAction as exc:
            rejects += 1
            if rejects >= MAX_REJECTS:
                raise SearchFailed(f"{rejects} rejected actions, last: {exc}") from exc
            if call is not None:
                del items[mark:]
            items.append(user_message(str(exc)))


def _duplicate_message(actions, selection, history, prior):
    n = len(actions.space)
    return (f"You have already run this experiment (experiment {prior}): {actions.describe(selection, as_sent=True)}. "
            "It was NOT run again and it did NOT count against your budget.\n\n"
            "Please choose a DIFFERENT experiment from the search space listed in your instructions. "
            f"{n - len(history)} of the {n} configurations in that space are still unrun. Your next tool call must "
            "differ from every experiment in the log below by at least one field.\n\n" + present.run_log(history).rstrip())


def _replay(item: dict) -> dict:
    """An output item as the next request's input: output-only `status` fields removed."""
    if isinstance(item, dict):
        return {k: _replay(v) for k, v in item.items() if k != "status"}
    if isinstance(item, list):
        return [_replay(v) for v in item]
    return item


def save(records: list[dict], out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    for r in records:
        (out / f"{r['space']}_{r['model']}_r{r['replicate']}_{r['presentation']}_{r['budget']}.json").write_text(
            json.dumps(r, indent=1) + "\n")
