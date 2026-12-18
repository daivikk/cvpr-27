import shutil
from pathlib import Path

import pytest

from visx import SearchSpace, oracle, present

FIXTURES = Path(__file__).parent / "fixtures"


@pytest.fixture
def traffic():
    return SearchSpace("traffic", root=FIXTURES)


def test_every_config_has_a_result(traffic):
    assert len(traffic) == 36
    for cid in traffic.config_ids:
        result = traffic.run(cid)
        assert result.params == traffic.params(cid)
        assert result.evidence["candidate_id"] == cid


def test_params_hide_unused_fields(traffic):
    params = traffic.params(traffic.config_ids[0])
    assert set(params) == {"model", "context", "transform", "rolling"}


def test_best_config_has_percentile_100(traffic):
    pct = {c: o["percentile"] for c, o in oracle.load("traffic", root=FIXTURES).items()}
    best = min(traffic.config_ids, key=lambda c: traffic.run(c).objective)
    assert not traffic.maximize
    assert pct[best] == 100.0


def test_a_new_space_needs_only_its_two_files(tmp_path):
    for folder, ext in (("data", "parquet"), ("spaces", "json")):
        (tmp_path / folder).mkdir()
        shutil.copy(FIXTURES / folder / f"traffic.{ext}", tmp_path / folder / f"mine.{ext}")
    space = SearchSpace("mine", root=tmp_path)
    result = space.run(space.config_ids[0])
    assert present.text(result, 1)
    assert present.vision(result, 1)[1].startswith(b"\x89PNG")


def test_unknown_names_fail_loudly(traffic):
    with pytest.raises(ValueError):
        SearchSpace("imagenet", root=FIXTURES)
    with pytest.raises(KeyError):
        traffic.run("cfg_missing")
