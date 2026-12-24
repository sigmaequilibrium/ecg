"""Measure the chosen records of a source and store them as one run."""

from __future__ import annotations

import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

from . import EcgError, RecordError, store
from .waves import RULES, measure


@dataclass
class Summary:
    """What one run did."""

    run_id: int = 0
    analysed: int = 0
    beats: int = 0
    rejected: int = 0
    absent: int = 0
    failed: list[tuple[str, str]] = field(default_factory=list)
    seconds: float = 0.0
    csv_paths: list[Path] = field(default_factory=list)


def analyze(source, db, csv_folder=None, records=None, split=None, leads=None) -> Summary:
    """Measure every chosen record. The run is stored whole or not at all."""
    chosen, named = choose_records(source.records, records)
    chosen = [info for info in chosen if split in (None, info.split)]
    unknown = set(leads or ()) - {lead for info in chosen for lead in info.leads}
    if unknown:
        raise EcgError(f"No chosen record has a lead {', '.join(sorted(unknown))}.")
    chosen = [info for info in chosen if info.record_id in named or source.has_boundaries(info)]
    if not chosen:
        raise EcgError(f"None of the chosen records is in {source.boundaries}.")
    present = [info for info in chosen if info.record_id in named or source.has_signal(info)]
    if not present:
        raise EcgError(f"None of the chosen records has its signal file in {source.root}.")
    settings = {
        "records": list(records) if records else None,
        "split": split,
        "leads": sorted(set(leads)) if leads else None,
        "boundaries": source.boundary_set,
        "rules": RULES,
    }
    summary = Summary(absent=len(chosen) - len(present))
    start = time.perf_counter()
    with store.connect(db, create=True) as conn:
        with conn:  # one transaction
            summary.run_id = store.start_run(conn, source, settings, summary.absent)
            for number, info in enumerate(present, start=1):
                _analyze_record(conn, source, info, leads, summary)
                _show_progress(number, len(present), start)
        summary.seconds = time.perf_counter() - start
        folder = csv_folder or store.default_folders(db)[0]
        summary.csv_paths = store.export_csv(conn, summary.run_id, folder)
    return summary


def _analyze_record(conn, source, info, leads, summary) -> None:
    try:
        recording = source.read(info, leads)
        if not len(recording.lead):
            raise RecordError("The boundary files hold no beats")
    except RecordError as error:
        store.add_record(conn, summary.run_id, info, problem=str(error))
        summary.failed.append((info.record_id, str(error)))
        return
    measured = measure(recording.signal, info.fs, recording.lead, recording.points)
    lead_names = [recording.leads[column] for column in recording.lead]
    with_beats = [lead for lead in recording.leads if lead in set(lead_names)]
    store.add_record(conn, summary.run_id, info, with_beats, len(recording.signal))
    store.add_beats(
        conn, summary.run_id, info.record_id, lead_names, recording.beat_index, measured
    )
    summary.analysed += 1
    summary.beats += len(lead_names)
    summary.rejected += int((measured["problem"] != "").sum())


def choose_records(listed, wanted=None):
    """Return the chosen records and the set of ids that were named one by one.

    wanted holds record ids and ranges such as 1-100. A range takes the records
    that exist. An id that does not exist is an error.
    """
    if not wanted:
        return list(listed), set()
    by_id = {info.record_id: info for info in listed}
    chosen, named = {}, set()
    for item in wanted:
        first, _, last = item.partition("-")
        if item in by_id:
            chosen[item] = by_id[item]
            named.add(item)
        elif first.isdecimal() and last.isdecimal():
            inside = range(int(first), int(last) + 1)
            chosen.update(
                (key, info) for key, info in by_id.items() if key.isdecimal() and int(key) in inside
            )
        else:
            raise EcgError(f"The metadata does not list a record {item}.")
    if not chosen:
        raise EcgError(f"The metadata lists no record in {' '.join(wanted)}.")
    return list(chosen.values()), named


def _show_progress(number: int, total: int, start: float) -> None:
    if sys.stderr.isatty() and (number % 20 == 0 or number == total):
        rate = number / (time.perf_counter() - start)
        end = "\n" if number == total else ""
        print(f"\r{number} of {total} records, {rate:.0f} per second", end=end, file=sys.stderr)
