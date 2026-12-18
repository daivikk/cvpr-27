"""A deterministic stand-in for the model API, for tests and dry runs.

Each turn of the script is a list of tool calls. The same script drives the
Text and Vision arms, so a scripted pair exercises every code path without
spending API quota and without any modality-dependent behaviour.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class _Call:
    name: str
    arguments: str
    call_id: str
    type: str = "function_call"

    def model_dump(self, **_):
        return {"type": self.type, "name": self.name, "arguments": self.arguments,
                "call_id": self.call_id}


@dataclass
class _Response:
    output: list
    id: str
    output_text: str = ""
    usage: dict = field(default_factory=lambda: {"input_tokens": 0, "output_tokens": 0})


class ScriptedClient:
    def __init__(self, turns: list[list[dict]]):
        self.turns = turns
        self.i = 0

    @classmethod
    def from_file(cls, path: Path) -> "ScriptedClient":
        return cls(json.loads(Path(path).read_text()))

    def skip_to(self, turn: int) -> None:
        self.i = turn

    def respond(self, items, tools):
        calls = self.turns[self.i] if self.i < len(self.turns) else []
        out = [
            _Call(c["name"], json.dumps(c.get("arguments", {})), f"call_{self.i:03d}_{k}")
            for k, c in enumerate(calls)
        ]
        resp = _Response(output=out, id=f"scripted_{self.i:03d}")
        self.i += 1
        return resp
