import os
import subprocess
import sys
import sysconfig
from pathlib import Path

import pytest

from ecg_analysis import sources

ROOT = Path(__file__).resolve().parent.parent
DATA = Path(__file__).resolve().parent / "data"
COMMAND = Path(sysconfig.get_path("scripts")) / ("ecg-analysis.exe" if os.name == "nt" else "ecg-analysis")


def start(*command, folder, **env):
    """Start a program in a folder, the way a user would, and wait for it."""
    return subprocess.run(
        [str(part) for part in command], cwd=folder, capture_output=True, encoding="utf-8", timeout=300,
        env={**os.environ, "PYTHONIOENCODING": "utf-8", **env},
    )


@pytest.fixture(scope="session")
def demo_run(tmp_path_factory):
    """One demo in an empty folder, started with the installed command."""
    folder = tmp_path_factory.mktemp("demo")
    return folder, start(COMMAND, "demo", folder=folder)


@pytest.fixture(scope="session")
def demo(demo_run):
    """The folder of the finished demo. Tests must not change it."""
    folder, result = demo_run
    assert result.returncode == 0, result.stderr
    return folder / "ecg-demo"


@pytest.fixture
def real():
    """Record 1 of PTB-XL with all its boundary files."""
    return sources.PtbXl(DATA / "ptb-xl", DATA / "ptb-xl-plus")


@pytest.fixture
def script(tmp_path):
    """Run a script of this repository in an empty folder."""
    def run(name, *arguments, **env):
        return start(sys.executable, ROOT / "scripts" / name, *arguments, folder=tmp_path, **env)

    return run


def pytest_sessionfinish(session):
    """A skipped test checks nothing, so it fails the run."""
    reporter = session.config.pluginmanager.get_plugin("terminalreporter")
    if reporter and reporter.stats.get("skipped"):
        session.exitstatus = pytest.ExitCode.TESTS_FAILED
