import csv
import os
import re
import shutil
import sqlite3
import subprocess
from contextlib import closing
from pathlib import Path

import numpy as np
import pytest
from conftest import DATA, ROOT, start

from ecg_analysis import store
from ecg_analysis.analysis import analyze

BEATS = """record_id,beat_index,lead,q_onset,q_offset,r_peak,s_offset,t_onset,t_offset
1,0,II,85,97,112,146,216,291
1,0,V1,85,,112,146,140,291
1,1,II,548,,575,605,679,762
1,2,aVR,1012,,1039,,1144,1255
"""


class TestExplore:
    """The usage that the README has always described."""

    @pytest.fixture
    def root(self, tmp_path):
        root = shutil.copytree(DATA / "ptb-xl", tmp_path / "ptbxl")
        (root / "beat_annotations.csv").write_text(BEATS)
        return root

    def test_counts_and_issues(self, root, script):
        result = script("explore_ptbxl.py", root, "--beats-csv", "beat_annotations.csv")
        assert result.returncode == 0, result.stderr
        assert result.stdout.splitlines() == [
            "Records: 1", "By split:", "  train: 1", "  validation: 0", "  test: 0",
            "Beat annotations: 4", "Validation issues: 2",
            "  record 1, lead V1, beat 0: T onset comes before QRS offset",
            "  record 1, lead aVR, beat 2: QRS onset or offset is missing",
            "beat_annotations.csv has boundaries for 1 of the 1 listed records.",
        ]

    def test_without_boundaries(self, root, script):
        result = script("explore_ptbxl.py", root)
        assert result.stdout.splitlines() == [
            "Records: 1", "By split:", "  train: 1", "  validation: 0", "  test: 0"]

    def test_a_missing_file(self, root, script):
        result = script("explore_ptbxl.py", root, "--beats-csv", "other.csv")
        assert result.returncode == 1 and "There is no file other.csv" in result.stderr
        assert "Traceback" not in result.stderr


class TestInitDb:
    def test_it_makes_the_tables_and_keeps_an_existing_database(self, script, tmp_path, real):
        for _ in range(2):
            result = script("init_db.py", "--db-path", "data/local.db")
            assert result.returncode == 0, result.stderr
            assert result.stdout.strip() == f"Initialized database at: {Path('data/local.db')}"
        db = tmp_path / "data" / "local.db"
        analyze(real, db, tmp_path)
        assert script("init_db.py", "--db-path", db).returncode == 0
        with closing(sqlite3.connect(db)) as conn:
            tables = {name for name, in conn.execute("SELECT name FROM sqlite_master WHERE type = 'table'")}
            assert tables == {"runs", "records", "beats"}
            assert conn.execute("SELECT COUNT(*) FROM beats").fetchone() == (132,)

    def test_the_default_place(self, script, tmp_path):
        assert script("init_db.py").returncode == 0
        assert (tmp_path / "data" / "ecg_analysis.db").is_file()

    @pytest.mark.parametrize("path", ("notes.db", "notes.db/ecg.db", "folder"))
    def test_a_place_where_no_database_can_be(self, script, tmp_path, path):
        (tmp_path / "notes.db").write_text("These are my notes. " * 100)
        (tmp_path / "folder").mkdir()
        result = script("init_db.py", "--db-path", path)
        assert result.returncode == 1 and result.stdout == ""
        assert result.stderr.startswith("Error: ") and result.stderr.count("\n") == 1


class TestCompareFeatures:
    """Feature tables made from our own numbers must agree with them, and a change must show."""

    @pytest.fixture
    def run(self, real, tmp_path, script):
        analyze(real, tmp_path / "data" / "ecg_analysis.db", tmp_path)
        with store.connect(tmp_path / "data" / "ecg_analysis.db") as conn:
            beats = store.get_beats(conn, 1)
        good = beats["problem"] == ""

        def median(lead, values):
            return np.median(values[good & (beats["lead"] == lead)])

        def tables(t_factor=1.0):
            unig, sl12 = {"ecg_id": 1}, {"ecg_id": "1.0"}
            for lead in np.unique(beats["lead"]):
                q = median(lead, np.where(beats["q_wave"] == "none", 0, beats["q_offset"] - beats["qrs_onset"]))
                areas = {name: median(lead, beats[f"area_{name}"]) for name in ("q", "qrs", "t")}
                unig[f"QRS_Area_{lead}"] = areas["qrs"] / 10
                unig[f"T_Area_{lead}"] = areas["t"] / 10 * t_factor
                sl12[f"QRS_Area_{lead}"] = areas["qrs"] / 19.52
                sl12[f"T_AreaFull_{lead}"] = areas["t"] / 19.52 * t_factor
                sl12[f"Q_Area_{lead}"] = -areas["q"] / 19.52
                qrs = median(lead, beats["qrs_offset"] - beats["qrs_onset"]) * 2
                qt = median(lead, beats["t_offset"] - beats["qrs_onset"]) * 2
                for row in (unig, sl12):
                    row[f"Q_Dur_{lead}"] = q * 2
                unig[f"QRS_Dur_{lead}"], unig[f"QT_Int_{lead}"] = qrs, qt
                sl12["QRS_Dur_Global"], sl12["QT_Int_Global"] = qrs, qt
            for name, row in (("unig_features.csv", unig), ("12sl_features.csv", sl12)):
                with open(tmp_path / name, "w", newline="", encoding="utf-8") as handle:
                    writer = csv.DictWriter(handle, list(row))
                    writer.writeheader()
                    writer.writerows([{name: 5 for name in row}, row])  # another record comes first
            result = script("compare_features.py", "--features", ".")
            assert result.returncode == 0, result.stderr
            return result.stdout

        return tables

    def test_equal_numbers_agree(self, run):
        out = run()
        assert "Run 1: 1 records, 12 pairs of record and lead" in out
        rows = [line.strip("| ").split(" | ") for line in out.splitlines()
                if "ms" in line and line.startswith("|")]
        assert len(rows) == 5 + 6
        for name, pairs, correlation, difference, distance in rows:
            assert int(pairs) == 12 or name.startswith("Q ")
            # All leads of one record have the same QRS and QT, so there is nothing to correlate.
            assert correlation == ("none" if name.startswith(("QRS duration", "QT")) else "1.000")
            assert (float(difference), float(distance)) == (0, 0)
        assert out.count("Q wave in 100% of 12 pairs") == 2
        assert "multiplied by 10. Our QRS areas above 10 mV·ms are 10.0 times" in out
        assert "multiplied by 19.52. Our QRS areas above 10 mV·ms are 19.5 times" in out
        assert re.search(r"QRS, 12 pairs: rank correlation (1\.000|0\.9\d+), same sign in 100%", out)
        assert out.endswith("- QRS area: correlation 1.000\n- T area: correlation 1.000\n")

    def test_a_difference_shows(self, run):
        rows = [line for line in run(t_factor=0.5).splitlines() if line.startswith("| T area")]
        assert len(rows) == 2
        for row in rows:
            assert float(row.split(" | ")[4].strip("| ")) > 1

    def test_a_run_that_the_tables_do_not_know(self, demo, script, run):
        run()
        result = script("compare_features.py", "--features", ".", "--db", demo / "ecg_analysis.db")
        assert result.returncode == 1
        assert result.stderr == "Error: unig_features.csv holds none of the measured records of this run.\n"


if os.name != "nt":  # On Windows, CI runs the real script instead of these stand-ins.
    STAND_IN = """#!/bin/bash
name="$(basename "$0")"
echo "$name in $PWD: $*" >> "$LOG"
case "$0 $name" in
  */programs/*" $WORKING") ;;  # the one that works on this machine
  */programs/*) echo "Python was not found" >&2; exit 49 ;;
esac
if [ "$1 $2" = "-m venv" ]; then
  mkdir -p "$3/$(dirname "$LAYOUT")"
  cp "$0" "$3/$LAYOUT"
fi
if [ -n "${FAIL:-}" ]; then case "$*" in *"$FAIL"*) exit 1 ;; esac; fi
exit 0
"""

    class TestInstall:
        """scripts/install.sh with stand-ins for Python, in a copy of the repository."""

        @pytest.fixture
        def install(self, tmp_path):
            repo, programs = tmp_path / "my repo", tmp_path / "programs"
            (repo / "scripts").mkdir(parents=True)
            shutil.copy(ROOT / "scripts" / "install.sh", repo / "scripts")
            programs.mkdir()
            for name in ("python3", "python", "py"):
                (programs / name).write_text(STAND_IN)
                (programs / name).chmod(0o755)

            def run(working="python3", layout="bin/python", folder=repo, **env):
                log = tmp_path / "log"
                log.write_text("")
                result = start(
                    "bash", repo / "scripts" / "install.sh", folder=folder, LOG=str(log), LAYOUT=layout,
                    WORKING=working,
                    PATH=f"{programs}{os.pathsep}{os.environ['PATH']}", **env)
                return repo, result, log.read_text().splitlines()

            return run

        def test_the_steps(self, install):
            repo, result, log = install()
            assert result.returncode == 0, result.stderr
            venv = repo / ".venv"
            assert log[1:] == [
                f"python3 in {repo}: -m venv {venv}",
                f"python in {repo}: -m pip install --upgrade pip",
                f"python in {repo}: -m pip install -e .[wfdb]",
                f"python in {repo}: {repo}/scripts/init_db.py --db-path {repo}/data/ecg_analysis.db",
            ]
            assert result.stdout.endswith(f'Activate the environment with: source "{venv}/bin/activate"\n')
            assert "--db" not in result.stdout  # the commands find the usual database by themselves
            assert all((repo / name).is_dir() for name in ("data/raw", "data/processed", "reports"))
            assert install()[1].returncode == 0  # a second time

        @pytest.mark.parametrize("working", ("python", "py"))
        def test_windows_with_a_python3_that_only_opens_the_store(self, install, working):
            repo, result, log = install(working, "Scripts/python.exe")
            assert result.returncode == 0, result.stderr
            assert f"{working} in {repo}: -m venv {repo}/.venv" in log
            assert f"python.exe in {repo}: -m pip install -e .[wfdb]" in log
            assert f'source "{repo}/.venv/Scripts/activate"' in result.stdout

        def test_without_python_it_says_so_and_does_nothing(self, install):
            repo, result, _ = install(working="")
            assert result.returncode == 1
            assert "Python 3.10 or later is needed" in result.stderr
            assert [path.name for path in repo.iterdir()] == ["scripts"]

        def test_venv_dir_and_db_path_count_from_the_current_folder(self, install, tmp_path):
            repo, result, log = install(folder=tmp_path, VENV_DIR="envs/ecg", DB_PATH="results/local.db")
            assert result.returncode == 0, result.stderr
            assert f"python in {tmp_path}: {repo}/scripts/init_db.py --db-path results/local.db" in log
            assert (tmp_path / "envs" / "ecg" / "bin" / "python").is_file()
            assert f'source "{tmp_path}/envs/ecg/bin/activate"' in result.stdout
            assert 'ecg-analysis analyze --db "results/local.db"\n' in result.stdout
            assert not (repo / ".venv").exists()

        def test_a_step_that_fails_stops_it(self, install):
            _, result, log = install(FAIL="install -e")
            assert result.returncode != 0
            assert "complete" not in result.stdout
            assert not any("init_db" in line for line in log)

    def test_git_ignores_what_the_commands_create(tmp_path):
        subprocess.run(["git", "init", "-q", tmp_path], check=True)
        shutil.copy(ROOT / ".gitignore", tmp_path)
        created = [".venv/bin/python", "data/ecg_analysis.db", "data/raw/ptb-xl/ptbxl_database.csv",
                   "data/processed/beats-run1.csv", "reports/run1/report.md", "ecg-demo/demo-files.json",
                   "local.db", "local.db-results/beats-run1.csv",
                   "src/ecg_analysis.egg-info/PKG-INFO", "src/ecg_analysis/__pycache__/cli.cpython-313.pyc",
                   ".pytest_cache/README.md", "build/lib/a.py", "dist/a.whl"]
        kept = ["tests/data/ptb-xl/ptbxl_database.csv", "src/ecg_analysis/data/a.py", "docs/definitions.md",
                "src/ecg_analysis/report.py", "scripts/install.sh"]
        result = subprocess.run(["git", "-C", tmp_path, "check-ignore", *created, *kept],
                                capture_output=True, text=True)
        assert result.stdout.split() == created
