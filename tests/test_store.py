import csv
import math
import sqlite3
from contextlib import closing
from functools import partial
from pathlib import Path

import numpy as np
import pytest
from conftest import DATA

from ecg_analysis import EcgError, __version__, store
from ecg_analysis.analysis import analyze, choose_records
from ecg_analysis.sources import PtbXl
from ecg_analysis.waves import measure


def query(db, sql):
    with closing(sqlite3.connect(db)) as conn:
        return conn.execute(sql).fetchall()


@pytest.fixture
def db(tmp_path):
    return tmp_path / "results" / "ecg.db"


def test_what_goes_in_comes_out(real, db, tmp_path):
    summary = analyze(real, db, tmp_path)
    recording = real.read(real.records[0])
    measured = measure(recording.signal, 500, recording.lead, recording.points)
    with store.connect(db) as conn:
        run = store.get_run(conn)
        (record,) = store.get_records(conn, summary.run_id)
        beats = store.get_beats(conn, summary.run_id)
    assert run["package_version"] == __version__
    assert (run["signals"], run["boundaries"]) == (str(DATA / "ptb-xl"), str(DATA / "ptb-xl-plus"))
    assert run["settings"]["rules"]["wave_mv"] == 0.04 and run["settings"]["boundaries"] == "global"
    assert (record["patient_id"], record["fold"], record["split"]) == ("15709", 3, "train")
    assert (record["fs"], record["n_samples"], record["problem"]) == (500, 5000, "")
    # The database sorts by the name of the lead. Bring our rows into the same order.
    names = np.array(recording.leads)[recording.lead]
    order = np.lexsort((recording.beat_index, names))
    assert beats["lead"].tolist() == names[order].tolist()
    assert beats["beat_index"].tolist() == recording.beat_index[order].tolist()
    for name in store.MEASURED:
        np.testing.assert_array_equal(beats[name], measured[name][order], err_msg=name)
    assert np.isnan(beats["area_t"]).sum() == 12  # NaN came back as NaN


def test_a_second_run_replaces_the_first(real, db, tmp_path):
    first = analyze(real, db, tmp_path)
    before = query(db, "SELECT * FROM beats"), query(db, "SELECT * FROM records")
    again = analyze(real, db, tmp_path)
    assert again.run_id == first.run_id
    assert (query(db, "SELECT * FROM beats"), query(db, "SELECT * FROM records")) == before
    assert query(db, "SELECT COUNT(*) FROM runs") == [(1,)]


def test_other_settings_make_another_run(real, db, tmp_path):
    analyze(real, db, tmp_path)
    second = analyze(real, db, tmp_path, leads=["V5", "II"])
    assert second.run_id == 2
    assert query(db, "SELECT run_id, COUNT(*) FROM beats GROUP BY run_id") == [(1, 132), (2, 22)]
    assert analyze(real, db, tmp_path, leads=["II", "V5"]).run_id == 2  # the order does not matter
    # The run that was made last is the default, even if its number is lower.
    analyze(real, db, tmp_path)
    with store.connect(db) as conn:
        assert store.get_run(conn)["run_id"] == 1


def test_a_run_that_breaks_off_changes_nothing(real, db, tmp_path, monkeypatch):
    analyze(real, db, tmp_path)
    before = query(db, "SELECT * FROM runs"), query(db, "SELECT * FROM beats")

    def broken(*_):
        raise KeyboardInterrupt

    monkeypatch.setattr(store, "add_beats", broken)
    with pytest.raises(KeyboardInterrupt):
        analyze(real, db, tmp_path)
    assert (query(db, "SELECT * FROM runs"), query(db, "SELECT * FROM beats")) == before


def test_foreign_keys_are_on(real, db, tmp_path):
    run_id = analyze(real, db, tmp_path).run_id
    with store.connect(db) as conn:
        with pytest.raises(sqlite3.IntegrityError, match="FOREIGN KEY"):
            conn.execute("UPDATE beats SET record_id = 'nobody'")
        conn.rollback()
        with conn:
            conn.execute("DELETE FROM runs WHERE run_id = ?", (run_id,))
    assert query(db, "SELECT COUNT(*) FROM records") == query(db, "SELECT COUNT(*) FROM beats") == [(0,)]


def test_every_connection_is_closed(real, db, tmp_path, monkeypatch):
    opened = []
    connect = sqlite3.connect
    monkeypatch.setattr(sqlite3, "connect", lambda *args: opened.append(connect(*args)) or opened[-1])
    analyze(real, db, tmp_path)
    (tmp_path / "text.db").write_text("This is not a database. " * 50)
    with pytest.raises(EcgError), store.connect(tmp_path / "text.db"):
        pass
    assert len(opened) == 2
    for conn in opened:
        with pytest.raises(sqlite3.ProgrammingError, match="closed"):
            conn.execute("SELECT 1")


def test_the_csv_files_hold_the_same_rows(real, db, tmp_path):
    paths = analyze(real, db, tmp_path / "out").csv_paths
    assert [path.name for path in paths] == ["records-run1.csv", "beats-run1.csv"]
    assert sorted(path.name for path in (tmp_path / "out").iterdir()) == ["beats-run1.csv", "records-run1.csv"]
    with open(paths[1], newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 132
    assert {row["split"] for row in rows} == {"train"} and {row["patient_id"] for row in rows} == {"15709"}
    stored = query(db, "SELECT SUM(area_qrs), COUNT(ratio_tq_qrs) FROM beats")[0]
    assert sum(float(row["area_qrs"]) for row in rows) == pytest.approx(stored[0])
    assert sum(row["ratio_tq_qrs"] != "" for row in rows) == stored[1]


class TestDatabasesThatDoNotFit:
    def test_the_tables_of_version_0_1_0_are_kept_under_another_name(self, real, db, tmp_path):
        db.parent.mkdir()
        with closing(sqlite3.connect(db)) as conn, conn:
            conn.executescript("""
                CREATE TABLE runs (id INTEGER PRIMARY KEY, created_at TEXT, dataset_root TEXT, notes TEXT);
                CREATE TABLE wave_metrics (id INTEGER PRIMARY KEY, run_id INTEGER REFERENCES runs(id));
                INSERT INTO runs VALUES (1, '2026-01-01', '/data/ptbxl', 'mine');
                INSERT INTO wave_metrics VALUES (5, 1);
            """)
        assert analyze(real, db, tmp_path).run_id == 1
        assert query(db, "SELECT * FROM runs_0_1_0") == [(1, "2026-01-01", "/data/ptbxl", "mine")]
        assert query(db, "SELECT * FROM wave_metrics") == [(5, 1)]
        assert query(db, "PRAGMA foreign_key_check") == []

    def test_a_file_that_is_no_database_is_left_alone(self, real, tmp_path):
        path = tmp_path / "notes.db"
        path.write_text("These are my notes. " * 100)
        with pytest.raises(EcgError, match="notes.db cannot be used: file is not a database."):
            analyze(real, path, tmp_path)
        assert path.read_text() == "These are my notes. " * 100

    def test_the_database_of_another_program_is_left_alone(self, real, tmp_path):
        path = tmp_path / "other.db"
        with closing(sqlite3.connect(path)) as conn, conn:
            conn.execute("CREATE TABLE records (song TEXT)")
        with pytest.raises(EcgError, match="records already exists"):
            analyze(real, path, tmp_path)
        assert query(path, "SELECT name FROM sqlite_master") == [("records",)]

    def test_a_newer_database_is_refused(self, real, db, tmp_path):
        analyze(real, db, tmp_path)
        with closing(sqlite3.connect(db)) as conn, conn:
            conn.execute("PRAGMA user_version = 99")
        with pytest.raises(EcgError, match="another version"), store.connect(db):
            pass

    def test_reading_creates_nothing(self, tmp_path):
        with pytest.raises(EcgError, match="There is no database"), store.connect(tmp_path / "typo.db"):
            pass
        sqlite3.connect(tmp_path / "empty.db").close()
        (tmp_path / "empty.db").touch()
        with pytest.raises(EcgError, match="holds no results yet"), store.connect(tmp_path / "empty.db"):
            pass
        assert query(tmp_path / "empty.db", "SELECT COUNT(*) FROM sqlite_master") == [(0,)]
        assert not (tmp_path / "typo.db").exists()


class TestSqliteTroubleIsOneClearError:
    """The message names the file, and the results that are already there stay as they are."""

    def test_a_folder_in_the_place_of_the_database(self, real, tmp_path):
        with pytest.raises(EcgError, match="The database .* cannot be used: unable to open database file."):
            analyze(real, tmp_path, tmp_path / "out")

    def test_another_program_is_writing(self, real, db, tmp_path, monkeypatch):
        analyze(real, db, tmp_path)
        before = query(db, "SELECT * FROM runs"), query(db, "SELECT * FROM beats")
        monkeypatch.setattr(sqlite3, "connect", partial(sqlite3.connect, timeout=0))  # do not wait
        with closing(sqlite3.connect(db)) as other:
            other.execute("BEGIN IMMEDIATE")
            with pytest.raises(EcgError, match="ecg.db cannot be used: database is locked."):
                analyze(real, db, tmp_path)
        assert (query(db, "SELECT * FROM runs"), query(db, "SELECT * FROM beats")) == before

    def test_the_disk_is_full(self, real, db, tmp_path, monkeypatch):
        analyze(real, db, tmp_path, leads=["II"])
        before = query(db, "SELECT * FROM runs"), query(db, "SELECT * FROM beats")
        connect = sqlite3.connect

        def cannot_grow(path):
            conn = connect(path)
            conn.execute("PRAGMA max_page_count = 1")  # which means: no larger than it is now
            return conn

        with monkeypatch.context() as patch:
            patch.setattr(sqlite3, "connect", cannot_grow)
            with pytest.raises(EcgError, match="ecg.db cannot be used: database or disk is full."):
                analyze(real, db, tmp_path)
        assert (query(db, "SELECT * FROM runs"), query(db, "SELECT * FROM beats")) == before
        assert analyze(real, db, tmp_path).beats == 132


def test_every_database_has_folders_of_its_own(real, tmp_path, monkeypatch):
    """Each database counts its runs from 1, so equal places would replace each other's files."""
    monkeypatch.chdir(tmp_path)
    places = {}
    for db in ("data/ecg_analysis.db", "data/local.db", "data/local.sqlite", "other/ecg_analysis.db"):
        (records, beats) = analyze(real, db).csv_paths
        places[db] = beats.as_posix()
        assert records.parent == beats.parent
    assert places == {
        "data/ecg_analysis.db": "data/processed/beats-run1.csv",
        "data/local.db": "data/local.db-results/beats-run1.csv",
        "data/local.sqlite": "data/local.sqlite-results/beats-run1.csv",
        "other/ecg_analysis.db": "other/ecg_analysis.db-results/beats-run1.csv",
    }
    # The usual database keeps its places, however its path is written.
    for path in (tmp_path / "data" / "ecg_analysis.db", "other/../data/ecg_analysis.db"):
        assert store.default_folders(path) == (Path("data/processed"), Path("reports"))


class TestChoosingRecords:
    """The demo has the records 90001 to 90026."""

    @pytest.fixture
    def listed(self, demo):
        return PtbXl(demo / "data" / "ptb-xl").records

    def test_ids_and_ranges(self, listed):
        chosen, named = choose_records(listed, ["90003", "90001-90002", "90025-99999"])
        assert [info.record_id for info in chosen] == ["90003", "90001", "90002", "90025", "90026"]
        assert named == {"90003"}

    @pytest.mark.parametrize("wanted", (["5"], ["90001", "x"], ["1-20"], ["-3"]))
    def test_an_unknown_record_is_an_error(self, listed, wanted):
        with pytest.raises(EcgError, match="metadata"):
            choose_records(listed, wanted)

    def test_split_and_leads(self, demo, db, tmp_path):
        source = PtbXl(demo / "data" / "ptb-xl", demo / "data" / "ptb-xl-plus")
        assert analyze(source, db, tmp_path, split="test", leads=["V2"]).analysed == 6
        assert query(db, "SELECT DISTINCT split, leads FROM records") == [("test", "V2")]
        assert query(db, "SELECT DISTINCT lead FROM beats") == [("V2",)]
        with pytest.raises(EcgError, match="No chosen record has a lead V9"):
            analyze(source, db, tmp_path, leads=["V9"])


def test_nothing_disappears_without_a_trace(tmp_path, db):
    """A record without files is counted. A named one, or a broken one, gets a row with the reason."""
    for part in ("ptb-xl", "ptb-xl-plus"):
        for path in (DATA / part).rglob("*"):
            if path.is_file():
                target = tmp_path / path.relative_to(DATA)
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(path.read_bytes())
    table = tmp_path / "ptb-xl" / "ptbxl_database.csv"
    header, row = table.read_text(encoding="utf-8").splitlines()
    others = [row.replace("1,15709.0", f"{number},{number}.0", 1).replace("00001", f"{number:05d}")
              for number in (2, 3)]
    table.write_text("\n".join([header, row, *others]) + "\n", encoding="utf-8")
    signal = tmp_path / "ptb-xl" / "records500" / "00000"
    for end in ("hea", "dat"):  # record 3 has a signal but no boundaries
        text = (signal / f"00001_hr.{end}").read_bytes().replace(b"00001_hr", b"00003_hr")
        (signal / f"00003_hr.{end}").write_bytes(text)
    source = PtbXl(tmp_path / "ptb-xl", tmp_path / "ptb-xl-plus")

    summary = analyze(source, db, tmp_path)
    assert (summary.analysed, summary.absent) == (1, 1)
    assert summary.failed == [("3", "00003_points_global.atr is missing")]
    assert query(db, "SELECT record_id, problem FROM records") == [
        ("1", ""), ("3", "00003_points_global.atr is missing")]
    assert query(db, "SELECT records_absent FROM runs") == [(1,)]

    named = analyze(source, db, tmp_path, records=["1", "2"])
    assert named.failed == [("2", "00002_hr.hea is missing")] and named.absent == 0
    with pytest.raises(EcgError, match="None of the chosen records has its signal file"):
        analyze(source, db, tmp_path, records=["2-2"])


def test_paths_may_be_text(real, tmp_path):
    summary = analyze(real, str(tmp_path / "a.db"), str(tmp_path))
    assert Path(summary.csv_paths[0]).is_file() and not math.isnan(summary.seconds)
