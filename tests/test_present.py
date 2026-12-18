"""Renders must match, byte for byte, what the paper's agents received (Traffic, experiment 3)."""
import hashlib
from pathlib import Path

from visx import SearchSpace, present

FIXTURES = Path(__file__).parent / "fixtures"
HISTORY = [
    "model=lightgbm  context=168  transform=diff24  rolling=on",
    "model=ridge  context=168  transform=diff24  rolling=on",
]


def test_text_matches_frozen_render():
    traffic = SearchSpace("traffic", root=FIXTURES)
    history = HISTORY + ["model=lightgbm  context=168  transform=diff24  rolling=off"]
    got = present.text(traffic.run("cfg_000028"), 3, history)
    assert got == (FIXTURES / "render" / "text.txt").read_text()


def test_vision_matches_frozen_render():
    traffic = SearchSpace("traffic", root=FIXTURES)
    history = HISTORY + ["model=ridge  context=168  transform=diff24  rolling=off"]
    caption, png = present.vision(traffic.run("cfg_000010"), 3, history)
    assert caption == (FIXTURES / "render" / "vision.txt").read_text()
    assert hashlib.sha256(png).hexdigest() == "faeceda48c6234439262505358d7f7a9ddc984467e9a2e9247702138e758b120"


def test_vision_text_carries_no_measurement():
    traffic = SearchSpace("traffic", root=FIXTURES)
    caption, _ = present.vision(traffic.run("cfg_000010"))
    assert caption == "Configuration  model=ridge  context=168  transform=diff24  rolling=off\n"
