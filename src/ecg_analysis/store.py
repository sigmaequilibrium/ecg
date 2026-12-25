"""Keep every run in a SQLite database: its settings, its records and its beats."""

from __future__ import annotations

import csv
import json
import os
import sqlite3
from contextlib import closing, contextmanager
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from . import EcgError, __version__
from .waves import AREAS

DEFAULT_DB = Path("data") / "ecg_analysis.db"
SCHEMA_VERSION = 1

POSITIONS = ("p_offset", "qrs_onset", "q_offset", "qrs_offset", "t_onset", "t_offset")
MEASURED = (
    *POSITIONS,
    "baseline_mv",
    "baseline_source",
    "q_wave",
    *AREAS,
    "ratio_undefined",
    "problem",
)
TEXT_COLUMNS = ("record_id", "patient_id", "split", "lead", "baseline_source", "q_wave", "problem")

SCHEMA = f"""
CREATE TABLE runs (
    run_id INTEGER PRIMARY KEY,
    created_at TEXT NOT NULL,
    package_version TEXT NOT NULL,
    source TEXT NOT NULL,
    signals TEXT NOT NULL,
    boundaries TEXT NOT NULL,
    settings TEXT NOT NULL,
    synthetic INTEGER NOT NULL,
    records_absent INTEGER NOT NULL,
    notes TEXT NOT NULL,
    UNIQUE (source, signals, boundaries, settings)
);
CREATE TABLE records (
    run_id INTEGER NOT NULL REFERENCES runs (run_id) ON DELETE CASCADE,
    record_id TEXT NOT NULL,
    patient_id TEXT NOT NULL,
    fold INTEGER,
    split TEXT NOT NULL CHECK (split IN ('train', 'validation', 'test')),
    fs REAL NOT NULL,
    n_samples INTEGER,
    leads TEXT NOT NULL,
    problem TEXT NOT NULL,
    PRIMARY KEY (run_id, record_id)
) WITHOUT ROWID;
CREATE TABLE beats (
    run_id INTEGER NOT NULL,
    record_id TEXT NOT NULL,
    lead TEXT NOT NULL,
    beat_index INTEGER NOT NULL,
    {" INTEGER, ".join(POSITIONS)} INTEGER,
    baseline_mv REAL,
    baseline_source TEXT NOT NULL,
    q_wave TEXT NOT NULL,
    {" REAL, ".join(AREAS)} REAL,
    ratio_undefined INTEGER NOT NULL,
    problem TEXT NOT NULL,
    PRIMARY KEY (run_id, record_id, lead, beat_index),
    FOREIGN KEY (run_id, record_id) REFERENCES records (run_id, record_id) ON DELETE CASCADE
) WITHOUT ROWID;
"""

RECORDS_QUERY = """
SELECT record_id, patient_id, fold, split, fs, n_samples, leads, problem
FROM records WHERE run_id = ? ORDER BY LENGTH(record_id), record_id
"""
BEATS_QUERY = f"""
SELECT beats.record_id, patient_id, split, lead, beat_index, {", ".join(f"beats.{name}" for name in MEASURED)}
FROM beats JOIN records USING (run_id, record_id)
WHERE beats.run_id = ?{{record}}
ORDER BY beats.record_id, lead, beat_index
"""


@contextmanager
def connect(path, create: bool = False):
    """Open a results database for a with block, and close it afterwards.

    An error of SQLite inside the block becomes an EcgError that names the file.
    """
    path = Path(path)
    if create:
        path.parent.mkdir(parents=True, exist_ok=True)
    elif not path.is_file():
        raise EcgError(f"There is no database at {path}. Run ecg-analysis analyze first.")
    try:
        with closing(sqlite3.connect(path)) as conn:
            conn.execute("PRAGMA foreign_keys = ON")
            version = conn.execute("PRAGMA user_version").fetchone()[0]
            if version == 0 and create:
                _create_tables(conn)
            elif version == 0:
                raise EcgError(f"{path} holds no results yet. Run ecg-analysis analyze first.")
            elif version != SCHEMA_VERSION:
                raise EcgError(f"{path} belongs to another version of ecg-analysis. Use a new file.")
            yield conn
    except sqlite3.Error as error:
        raise EcgError(f"The database {path} cannot be used: {error}.") from error


def default_folders(db) -> tuple[Path, Path]:
    """Where the CSV files and the reports of a database go, unless the user names a folder.

    Every database counts its runs from 1. So each one has folders of its own, or
    the files of one database would replace those of another.
    """
    db = Path(db)
    if DEFAULT_DB.is_file() and DEFAULT_DB.samefile(db):
        return Path("data") / "processed", Path("reports")
    own = db.with_name(f"{db.name}-results")
    return own, own


def _create_tables(conn) -> None:
    # Version 0.1.0 made a runs table with other columns. Keep it under a new name.
    columns = [row[1] for row in conn.execute("PRAGMA table_info (runs)")]
    rename = "ALTER TABLE runs RENAME TO runs_0_1_0;" if "dataset_root" in columns else ""
    conn.executescript(f"BEGIN; {rename} {SCHEMA} PRAGMA user_version = {SCHEMA_VERSION}; COMMIT;")


def start_run(conn, source, settings: dict, records_absent: int) -> int:
    """Add a run. An earlier run with the same data and settings is emptied and used again."""
    key = {
        "source": source.kind,
        "signals": str(source.root),
        "boundaries": str(source.boundaries),
        "settings": json.dumps(settings, sort_keys=True),
    }
    found = conn.execute(
        "SELECT run_id FROM runs WHERE source = :source AND signals = :signals "
        "AND boundaries = :boundaries AND settings = :settings",
        key,
    ).fetchone()
    if found:
        conn.execute("DELETE FROM runs WHERE run_id = ?", found)
    return _insert(
        conn,
        "runs",
        run_id=found[0] if found else None,
        created_at=datetime.now(timezone.utc).isoformat(),
        package_version=__version__,
        **key,
        synthetic=source.synthetic,
        records_absent=records_absent,
        notes=json.dumps(source.notes),
    )


def add_record(conn, run_id: int, info, leads=(), n_samples=None, problem: str = "") -> None:
    _insert(
        conn,
        "records",
        run_id=run_id,
        record_id=info.record_id,
        patient_id=info.patient_id,
        fold=info.fold,
        split=info.split,
        fs=info.fs,
        n_samples=n_samples,
        leads=",".join(leads),
        problem=problem,
    )


def _insert(conn, table: str, **row) -> int:
    marks = ", ".join(f":{name}" for name in row)
    return conn.execute(f"INSERT INTO {table} ({', '.join(row)}) VALUES ({marks})", row).lastrowid


def add_beats(conn, run_id: int, record_id: str, lead_names, beat_index, measured: dict) -> None:
    """Store one row per beat and lead. SQLite stores NaN as NULL."""
    names = ("run_id", "record_id", "lead", "beat_index", *MEASURED)
    columns = [lead_names, beat_index.tolist(), *(measured[name].tolist() for name in MEASURED)]
    conn.executemany(
        f"INSERT INTO beats ({', '.join(names)}) VALUES ({', '.join('?' * len(names))})",
        ((run_id, record_id, *row) for row in zip(*columns)),
    )


def get_run(conn, run_id: int | None = None) -> dict:
    """Return one run as a dict: the given one, or the one that was made last."""
    cursor = conn.execute(
        "SELECT * FROM runs WHERE ? IS NULL OR run_id = ? ORDER BY created_at DESC LIMIT 1",
        (run_id, run_id),
    )
    row = cursor.fetchone()
    if row is None:
        runs = [str(number) for number, in conn.execute("SELECT run_id FROM runs ORDER BY run_id")]
        if runs:
            raise EcgError(f"The database holds no run {run_id}. It holds: {', '.join(runs)}.")
        raise EcgError("The database holds no run yet. Run ecg-analysis analyze first.")
    run = dict(zip(_names(cursor), row))
    return {**run, "settings": json.loads(run["settings"]), "notes": json.loads(run["notes"])}


def get_records(conn, run_id: int) -> list[dict]:
    cursor = conn.execute(RECORDS_QUERY, (run_id,))
    names = _names(cursor)
    return [dict(zip(names, row)) for row in cursor]


def get_beats(conn, run_id: int, record_id: str | None = None) -> dict[str, np.ndarray]:
    """Return the beats of a run, or of one record, as one array per column."""
    if record_id is None:
        cursor = conn.execute(BEATS_QUERY.format(record=""), (run_id,))
    else:
        query = BEATS_QUERY.format(record=" AND beats.record_id = ?")
        cursor = conn.execute(query, (run_id, record_id))
    names = _names(cursor)
    parts = []
    while rows := cursor.fetchmany(50_000):
        parts.append([_array(name, cells) for name, cells in zip(names, zip(*rows))])
    if not parts:
        return {name: _array(name, ()) for name in names}
    return {name: np.concatenate(columns) for name, columns in zip(names, zip(*parts))}


def export_csv(conn, run_id: int, folder) -> list[Path]:
    """Write the records and the beats of a run to records-run<N>.csv and beats-run<N>.csv."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    paths = []
    for table, query in (("records", RECORDS_QUERY), ("beats", BEATS_QUERY.format(record=""))):
        path = folder / f"{table}-run{run_id}.csv"
        unfinished = folder / f"{path.name}.part"
        cursor = conn.execute(query, (run_id,))
        try:
            with open(unfinished, "w", newline="", encoding="utf-8") as handle:
                writer = csv.writer(handle)
                writer.writerow(_names(cursor))
                writer.writerows(cursor)
            os.replace(unfinished, path)
        finally:
            unfinished.unlink(missing_ok=True)
        paths.append(path)
    return paths


def _names(cursor) -> list[str]:
    return [column[0] for column in cursor.description]


def _array(name: str, cells) -> np.ndarray:
    kind = str if name in TEXT_COLUMNS else {"beat_index": int, "ratio_undefined": bool}.get(name, float)
    return np.array(cells, dtype=kind)
