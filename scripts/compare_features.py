#!/usr/bin/env python3
"""Compare a stored run with two other ECG programs, Uni-G and 12SL.

PTB-XL+ has their results as feature tables. Both programs find their own wave
boundaries and measure a median beat. This script compares their numbers with the
median of our beats in the same record and lead. It reads the two tables once,
about 92 MB each, and keeps only the rows it needs.
"""

import argparse
import csv
import http.client
import io
import sys
import urllib.request
from pathlib import Path

import numpy as np

from ecg_analysis import EcgError, stats, store
from ecg_analysis.cli import guarded
from ecg_analysis.fetch import PTB_XL_PLUS

# The tables call their areas mV*ms, but the numbers are too small for that. These
# factors bring them to mV·ms. They are an interpretation: docs/validation.md explains it.
PROGRAMS = {"Uni-G": ("unig_features.csv", 10.0), "12SL": ("12sl_features.csv", 19.52)}

# Name, our value, their column for Uni-G and for 12SL, and whether it is an area.
QUANTITIES = (
    ("QRS area, mV·ms", "area_qrs", "QRS_Area_{}", "QRS_Area_{}", True),
    ("T area, mV·ms", "area_t", "T_Area_{}", "T_AreaFull_{}", True),
    ("Q area, mV·ms", "area_q", None, "Q_Area_{}", True),
    ("QRS duration, ms", "qrs_ms", "QRS_Dur_{}", "QRS_Dur_Global", False),
    ("Q duration, ms", "q_ms", "Q_Dur_{}", "Q_Dur_{}", False),
    ("QT interval, ms", "qt_ms", "QT_Int_{}", "QT_Int_Global", False),
)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--db", type=Path, default=store.DEFAULT_DB)
    parser.add_argument("--run", type=int, help="default: the last run")
    parser.add_argument("--features", type=Path, help="folder that already holds the two tables")
    args = parser.parse_args()
    with store.connect(args.db) as conn:
        run = store.get_run(conn, args.run)
        fs = {row["record_id"]: row["fs"] for row in store.get_records(conn, run["run_id"])}
        beats = store.get_beats(conn, run["run_id"])
    ours = median_beats(beats, fs)
    tables = [read_features(name, set(ours["record_id"]), args.features) for name, _ in PROGRAMS.values()]
    print(f"Run {run['run_id']}: {len(set(ours['record_id']))} records, "
          f"{len(ours['lead'])} pairs of record and lead\n")
    for number, (program, (_, factor)) in enumerate(PROGRAMS.items()):
        print(f"{program}:\n\n{compare(ours, tables[number], number, factor)}\n")
    print("Uni-G and 12SL against each other:\n")
    for label, _, *templates, _ in QUANTITIES[:2]:
        one, other = (column(ours, table, template) for table, template in zip(tables, templates))
        print(f"- {label.split(',')[0]}: correlation {correlation(one, other)}")
    return 0


def median_beats(beats: dict, fs: dict) -> dict:
    """Reduce the measured beats to one median beat per record and lead."""
    good = beats["problem"] == ""
    beats = {name: column[good] for name, column in beats.items()}
    ms = np.array([1000 / fs[record] for record in beats["record_id"].tolist()])
    has_q = beats["q_wave"] != "none"
    values = {
        "area_qrs": beats["area_qrs"],
        "area_t": beats["area_t"],
        "area_q": beats["area_q"],
        "ratio": beats["ratio_tq_qrs"],
        "qrs_ms": (beats["qrs_offset"] - beats["qrs_onset"]) * ms,
        "qt_ms": (beats["t_offset"] - beats["qrs_onset"]) * ms,
        "q_ms": np.where(has_q, (beats["q_offset"] - beats["qrs_onset"]) * ms, 0.0),
    }
    keys = np.char.add(np.char.add(beats["record_id"], " "), beats["lead"])
    names, group = np.unique(keys, return_inverse=True)
    out = {name: stats.group_medians(group, column, len(names)) for name, column in values.items()}
    out["record_id"], out["lead"] = zip(*(name.split(" ", 1) for name in names.tolist()))
    return out


def read_features(file_name: str, records: set, folder) -> dict[str, dict]:
    """Read the rows of the given records from a local table or straight from PhysioNet."""
    if folder:
        table = (folder / file_name).read_bytes()
    else:
        try:
            with urllib.request.urlopen(f"{PTB_XL_PLUS}features/{file_name}", timeout=60) as reply:
                table = reply.read()
        except http.client.HTTPException as error:
            raise EcgError(f"The download of {file_name} broke off. Run the command again.") from error
    reader = csv.reader(io.TextIOWrapper(io.BytesIO(table), encoding="utf-8-sig", newline=""))
    header = next(reader)
    place = header.index("ecg_id")
    rows = {
        str(int(float(row[place]))): dict(zip(header, row))
        for row in reader
        if str(int(float(row[place]))) in records
    }
    if not rows:
        raise EcgError(f"{file_name} holds none of the measured records of this run.")
    return rows


def column(ours: dict, table: dict, template: str) -> np.ndarray:
    """One feature for each of our pairs of record and lead, NaN where the table has none."""
    cells = [table.get(record, {}).get(template.format(lead), "")
             for record, lead in zip(ours["record_id"], ours["lead"])]
    return np.array([float(cell) if cell else np.nan for cell in cells])


def compare(ours: dict, table: dict, program: int, factor: float) -> str:
    lines = ["| Quantity | Pairs | Correlation | Median difference | Median absolute difference |",
             "| --- | --- | --- | --- | --- |"]
    q_dur, their_qrs = column(ours, table, "Q_Dur_{}"), column(ours, table, "QRS_Area_{}")
    their_qrs[their_qrs == 0] = np.nan
    their_q, our_q = q_dur > 0, ours["q_ms"] > 0
    for label, name, *templates, is_area in QUANTITIES:
        if templates[program] is None:
            continue
        mine, other = ours[name], column(ours, table, templates[program]) * (factor if is_area else 1.0)
        both = ~np.isnan(mine) & ~np.isnan(other)
        if name in ("area_q", "q_ms"):
            both &= their_q & our_q
            other = -np.abs(other) if is_area else other
            label += ", where both see a Q wave"
        cells = ["none"] * 2
        if both.any():
            difference = mine[both] - other[both]
            cells = [f"{np.median(difference):.1f}", f"{np.median(np.abs(difference)):.1f}"]
        agreement = correlation(mine[both], other[both])
        lines.append("| " + " | ".join([label, str(both.sum()), agreement, *cells]) + " |")
    known = ~np.isnan(q_dur)
    agree = np.mean(their_q[known] == our_q[known])
    large = (np.abs(ours["area_qrs"]) > 10) & ~np.isnan(their_qrs)
    seen = np.median(ours["area_qrs"][large] / their_qrs[large]) if large.any() else np.nan
    text = "\n".join(lines) + (
        f"\n\nBoth agree on whether there is a Q wave in {agree:.0%} of {known.sum()} pairs."
        f"\n\nTheir areas are multiplied by {factor:g}. "
        f"Our QRS areas above 10 mV·ms are {seen:.1f} times their numbers."
    )
    if program == 1:
        q = np.abs(np.nan_to_num(column(ours, table, "Q_Area_{}")))
        ratio = (column(ours, table, "T_AreaFull_{}") - q) / their_qrs
        both = ~np.isnan(ratio) & ~np.isnan(ours["ratio"])
        same = np.mean(np.sign(ratio[both]) == np.sign(ours["ratio"][both]))
        text += (f"\n\nRatio (T + Q) / QRS, {both.sum()} pairs: rank correlation "
                 f"{correlation(_ranks(ratio[both]), _ranks(ours['ratio'][both]))}, "
                 f"same sign in {same:.0%}. This needs no factor.")
    return text


def correlation(one: np.ndarray, other: np.ndarray) -> str:
    both = ~np.isnan(one) & ~np.isnan(other)
    one, other = one[both], other[both]
    if len(one) < 3 or np.ptp(one) == 0 or np.ptp(other) == 0:
        return "none"
    return f"{np.corrcoef(one, other)[0, 1]:.3f}"


def _ranks(values):
    return np.argsort(np.argsort(values)).astype(float)


if __name__ == "__main__":
    sys.exit(guarded(main))
