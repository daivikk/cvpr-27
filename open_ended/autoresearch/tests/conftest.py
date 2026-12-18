"""Configure the Apptainer image before any test runs."""

from __future__ import annotations

import yaml

from harness import sandbox
from harness.runner import HERE


def pytest_configure(config):
    cfg = yaml.safe_load((HERE / "config.yaml").read_text())
    sandbox.configure(cfg)
