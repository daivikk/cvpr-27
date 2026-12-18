import json
from pathlib import Path

import pytest

from visx import SearchSpace
from visx.agent import Actions, InvalidAction
from visx.search import search

FIXTURES = Path(__file__).parent / "fixtures"


@pytest.fixture
def traffic():
    return SearchSpace("traffic", root=FIXTURES)


class Scripted:
    """Answers with the given tool arguments, one per call."""

    def __init__(self, answers):
        self.answers, self.requests = list(answers), []

    def create(self, items, tool):
        self.requests.append((list(items), tool))
        args = self.answers.pop(0)
        out = [] if args is None else [{"type": "function_call", "id": "c", "call_id": f"c{len(self.requests)}",
                                        "name": "run_experiment", "arguments": json.dumps(args)}]
        return {"output": out, "usage": {"input_tokens": 1, "output_tokens": 1, "cached_tokens": 0}}


def pick(space, cid):
    return {**space.params(cid), "rationale": "Because.", "confidence": 50}


def test_every_config_resolves_from_its_own_fields(traffic):
    actions = Actions(traffic)
    for cid in traffic.config_ids:
        assert actions.resolve(traffic.params(cid)) == cid
    assert actions.resolve({**traffic.params(traffic.config_ids[0]), "context": 168.0}) is not None
    with pytest.raises(InvalidAction):
        actions.resolve({**traffic.params(traffic.config_ids[0]), "model": "xgboost"})


def test_text_and_vision_runs_share_the_first_experiment(traffic):
    ids = traffic.config_ids
    answers = [pick(traffic, ids[0])] + [pick(traffic, c) for c in ids[1:4]] * 2
    runs = search(traffic, "scripted", replicate=0, budgets=("shown",), steps=3, client=Scripted(answers))
    assert [r["presentation"] for r in runs] == ["text", "vision"]
    for r in runs:
        assert r["status"] == "completed"
        assert [s["config_id"] for s in r["steps"]] == ids[:4]


def test_duplicates_are_rejected_without_using_the_budget(traffic):
    ids = traffic.config_ids
    client = Scripted([pick(traffic, ids[0]), pick(traffic, ids[0]), None, pick(traffic, ids[1])])
    [run] = search(traffic, "scripted", replicate=0, presentations=("text",), budgets=("shown",), steps=1, client=client)
    assert [s["config_id"] for s in run["steps"]] == ids[:2]
    assert run["steps"][1]["rejects"] == 2
    retry_items, _ = client.requests[2]
    assert "You have already run this experiment (experiment 1)" in retry_items[-1]["content"][0]["text"]
    assert not any(i["type"] == "function_call" and i["call_id"] == "c2" for i in retry_items)


def test_three_rejects_end_the_run(traffic):
    ids = traffic.config_ids
    client = Scripted([pick(traffic, ids[0]), None, None, None])
    [run] = search(traffic, "scripted", replicate=0, presentations=("text",), budgets=("hidden",), steps=2, client=client)
    assert run["status"].startswith("failed") and len(run["steps"]) == 1
