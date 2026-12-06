"""Keep temporary captures created by tests on private, project-owned storage."""

import shutil
import tempfile
from pathlib import Path


def pytest_configure(config):
    if config.option.basetemp is None:
        parent = Path(__file__).resolve().parents[1] / "runtime" / "qa"
        parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        temp = tempfile.mkdtemp(dir=parent, prefix="test-")
        config.option.basetemp = temp
        config._rhino_temp = temp


def pytest_unconfigure(config):
    if path := getattr(config, "_rhino_temp", None):
        shutil.rmtree(path, ignore_errors=True)
