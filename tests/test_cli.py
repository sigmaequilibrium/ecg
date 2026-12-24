import os
import re
import shutil
import sqlite3
import sys
from contextlib import closing
from pathlib import Path

import numpy as np
import pytest
from conftest import COMMAND, DATA, start

from ecg_analysis import __version__, cli


def query(db, sql):
    with closing(sqlite3.connect(db)) as conn:
        return conn.execute(sql).fetchall()


@pytest.fixture
def desk(tmp_path, monkeypatch):
    """An empty folder to work in."""
    monkeypatch.chdir(tmp_path)
    return tmp_path


def test_the_command_and_the_module_are_the_same_program(tmp_path):
    for command in ([COMMAND], [sys.executable, "-m", "ecg_analysis"]):
        result = start(*command, "--version", folder=tmp_path)
        assert (result.returncode, result.stdout.strip()) == (0, f"ecg-analysis {__version__}")


def test_the_demo_from_start_to_end(demo_run):
    folder, result = demo_run
    assert result.returncode == 0
    assert "Traceback" not in result.stderr and "Warning" not in result.stderr
    assert "Run 1. Records measured: 26, at " in result.stdout
    assert [path.name for path in folder.iterdir()] == ["ecg-demo"]  # nothing outside its folder
    assert sorted(path.name for path in (folder / "ecg-demo").iterdir()) == [
        "beats-run1.csv", "data", "demo-files.json", "ecg_analysis.db", "records-run1.csv", "report"]
    for line in result.stdout.splitlines():
        if line.startswith(("Database: ", "CSV: ", "Report: ")):
            assert (folder / line.split(": ", 1)[1]).is_file()
    db = folder / "ecg-demo" / "ecg_analysis.db"
    assert query(db, "SELECT COUNT(*) FROM records WHERE problem = ''") == [(26,)]
    assert f"counted once per lead: {query(db, 'SELECT COUNT(*) FROM beats')[0][0]:,}," in result.stdout


def test_real_data_with_the_default_folders(desk, capsys):
    """fetch puts its files where analyze looks, and analyze its results where report looks."""
    shutil.copytree(DATA, desk / "data" / "raw")
    assert cli.main(["analyze"]) == 0
    assert "Run 1. Records measured: 1, at " in capsys.readouterr().out
    assert sorted(path.name for path in (desk / "data" / "processed").iterdir()) == [
        "beats-run1.csv", "records-run1.csv"]
    assert cli.main(["report"]) == 0
    assert (desk / "reports" / "run1" / "report.md").is_file()
    assert query("data/ecg_analysis.db", "SELECT COUNT(*) FROM beats") == [(132,)]
    # One set of boundaries per lead gives other positions, and another run.
    assert cli.main(["analyze", "--boundaries", "lead", "--leads", "avr", "v1"]) == 0
    assert query("data/ecg_analysis.db", "SELECT DISTINCT run_id, lead FROM beats WHERE run_id = 2") == [
        (2, "V1"), (2, "aVR")]
    assert query("data/ecg_analysis.db", "SELECT run_id, qrs_onset FROM beats WHERE lead = 'V1' "
                 "AND beat_index = 0 ORDER BY run_id") != [(1, 85), (2, 85)]


def test_records_split_and_leads_can_be_chosen(demo, desk, capsys):
    raw = demo / "data"
    choice = ["analyze", "--ptb-xl", str(raw / "ptb-xl"), "--ptb-xl-plus", str(raw / "ptb-xl-plus"),
              "--db", "my.db", "--out", "tables"]
    assert cli.main([*choice, "--records", "90001-90003", "90016", "--leads", "II", "v5"]) == 0
    assert query("my.db", "SELECT record_id, leads FROM records") == [
        ("90001", "II,V5"), ("90002", "II,V5"), ("90003", "II,V5"), ("90016", "II,V5")]
    assert cli.main([*choice, "--split", "val", "--leads", "II"]) == 0
    assert query("my.db", "SELECT DISTINCT split FROM records WHERE run_id = 2") == [("validation",)]
    assert (desk / "tables" / "beats-run2.csv").is_file()
    capsys.readouterr()
    assert cli.main(["report", "--db", "my.db", "--run", "1", "--show", "90003", "--out", "first"]) == 0
    assert capsys.readouterr().out.strip() == f"Report: {(desk / 'first' / 'report.md').relative_to(desk)}"
    assert (desk / "first" / "figures" / "beat-90003.png").is_file()


def test_a_second_database_leaves_the_files_of_the_first_alone(desk, capsys):
    shutil.copytree(DATA, desk / "data" / "raw")
    assert cli.main(["analyze"]) == cli.main(["report"]) == 0
    first = {path: path.read_bytes() for path in desk.rglob("*") if path.is_file()}
    other = ["--db", str(Path("data", "local.db"))]
    assert cli.main(["analyze", "--leads", "II", *other]) == cli.main(["report", *other]) == 0
    assert all(path.read_bytes() == content for path, content in first.items())
    new = {path.relative_to(desk).as_posix() for path in desk.rglob("*") if path.is_file()} - {
        path.relative_to(desk).as_posix() for path in first}
    assert "data/local.db" in new
    assert {"data/local.db-results/beats-run1.csv", "data/local.db-results/run1/report.md"} < new
    assert all(name.startswith("data/local.db") for name in new)
    out = capsys.readouterr().out
    assert out.endswith(f"Report: {Path('data', 'local.db-results', 'run1', 'report.md')}\n")


def test_own_csv_files(desk, capsys):
    (desk / "own" / "signals").mkdir(parents=True)
    np.savetxt("own/signals/a.csv", np.zeros((500, 1)), delimiter=",")
    (desk / "own" / "metadata.csv").write_text("record_id,split,fs,leads\na,train,500,II\n")
    (desk / "own" / "delineations.csv").write_text(
        "record_id,beat_index,p_end,q_onset,s_offset,t_onset,t_offset\na,0,80,100,150,200,300\n")
    assert cli.main(["analyze", "--csv-folder", "own"]) == 0
    out = capsys.readouterr().out
    assert "Records measured: 1," in out and "does not name the patient" in out


def test_boundaries_from_a_table_for_ptb_xl_signals(demo, desk, capsys):
    """The table decides which records are measured. The others are not mistakes."""
    root = demo / "data" / "ptb-xl"
    header = "record_id,beat_index,lead,q_onset,s_offset,t_onset,t_offset\n"
    (desk / "beats.csv").write_text(header + "90002,0,II,150,200,300,400\n")
    assert cli.main(["analyze", "--ptb-xl", str(root), "--beats-csv", "beats.csv"]) == 0
    assert "beats.csv has boundaries for 1 of the 26 listed records." in capsys.readouterr().out
    assert query("data/ecg_analysis.db", "SELECT record_id, problem FROM records") == [("90002", "")]
    (beat,) = query("data/ecg_analysis.db", "SELECT lead, qrs_onset, baseline_source, problem FROM beats")
    assert beat == ("II", 150, "pre_qrs", "")
    # A record that is named on the command line must be in the table.
    assert cli.main(["analyze", "--ptb-xl", str(root), "--beats-csv", "beats.csv", "--records", "90001"]) == 1
    assert "There are no beat boundaries for the chosen leads" in capsys.readouterr().out
    (desk / "beats.csv").write_text(header + "7,0,II,150,200,300,400\n")
    assert cli.main(["analyze", "--ptb-xl", str(root), "--beats-csv", "beats.csv"]) == 1
    assert "None of the chosen records is in " in capsys.readouterr().err


ONE_RECORD = "analyze --ptb-xl {data}/ptb-xl --ptb-xl-plus {data}/ptb-xl-plus"


@pytest.mark.parametrize("arguments, message", (
    ("analyze", "There is no ptbxl_database.csv in .* ecg-analysis fetch"),
    ("analyze --csv-folder nowhere", "Cannot read .*metadata.csv"),
    ("analyze --ptb-xl {data}/ptb-xl", "There is no fiducial_points/ecgdeli folder"),
    (f"{ONE_RECORD} --records 7", "does not list a record 7"),
    (f"{ONE_RECORD} --leads V9", "has a lead V9"),
    ("analyze --ptb-xl {data}/ptb-xl --beats-csv no.csv", "There is no file no.csv"),
    (f"{ONE_RECORD} --split test", "None of the chosen records"),
    (f"{ONE_RECORD} --db .", "The database . cannot be used"),
    ("report", "There is no database at data.ecg_analysis.db. Run ecg-analysis analyze first."),
    ("report --db {data}/README.md", "README.md cannot be used: file is not a database"),
    ("demo --out {data}/README.md", "is a file"),
    ("explore .", "There is no ptbxl_database.csv"),
))
def test_mistakes_give_one_clear_line(desk, capsys, arguments, message):
    arguments = [part.format(data=DATA) for part in arguments.split()]
    assert cli.main(arguments) == 1
    captured = capsys.readouterr()
    assert captured.out == "" and captured.err.count("\n") == 1
    assert captured.err.startswith("Error: ")
    assert re.search(message, captured.err)
    assert list(desk.iterdir()) == []  # a mistake leaves no files behind


def test_a_file_that_cannot_be_written(demo, desk, capsys):
    (desk / "taken").write_text("mine")
    assert cli.main(["report", "--db", str(demo / "ecg_analysis.db"), "--out", "taken"]) == 1
    assert capsys.readouterr().err.startswith("Error: ")
    assert (desk / "taken").read_text() == "mine"


if os.name == "nt":  # Only Windows protects a file that another program has open.

    def test_a_result_that_is_open_in_another_program(desk, capsys):
        shutil.copytree(DATA, desk / "data" / "raw")
        assert cli.main(["analyze"]) == 0
        table = desk / "data" / "processed" / "beats-run1.csv"
        before = table.read_bytes()
        capsys.readouterr()
        with open(table, "rb"):
            assert cli.main(["analyze"]) == 1
        error = capsys.readouterr().err
        assert "beats-run1.csv). Is the file open in another program?" in error and error.count("\n") == 1
        assert table.read_bytes() == before
        assert cli.main(["analyze"]) == 0


def test_ctrl_c(desk, capsys, monkeypatch):
    def interrupted(*_):
        raise KeyboardInterrupt

    monkeypatch.setattr(cli, "write_report", interrupted)
    assert cli.main(["report"]) == 130
    assert capsys.readouterr().err == "Stopped.\n"


@pytest.mark.parametrize("arguments", (
    "", "analyse", "analyze --split dev", "report --run x",
    "analyze --csv-folder own --beats-csv beats.csv", "analyze --beats-csv beats.csv --boundaries lead",
))
def test_wrong_usage(arguments, capsys):
    with pytest.raises(SystemExit) as stop:
        cli.main(arguments.split())
    assert stop.value.code == 2
    assert "usage: ecg-analysis" in capsys.readouterr().err
