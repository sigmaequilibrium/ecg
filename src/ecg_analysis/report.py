"""Write a stored run as a Markdown report with figures and tables."""

from __future__ import annotations

import csv
import math
import re
from pathlib import Path

import numpy as np

from . import EcgError, RecordError, plots, stats, store
from .sources import SPLITS, reopen
from .waves import LEVEL_MV, MIN_NET_SHARE, POINTS, PRE_QRS_MS, PROBLEMS, PR_SEGMENT_MS, WAVE_MV, measure

SHOWN_FAILURES = 20
BOUNDARY_SETS = {"global": ", one set for all leads", "lead": ", one set for each lead", "csv": ""}


def write_report(db, folder=None, run_id=None, show=None) -> Path:
    """Write report.md with its figures and tables, and return its path.

    show names the records whose beats are drawn. Without it, the report draws
    the first measured record of each split.
    """
    with store.connect(db) as conn:
        run = store.get_run(conn, run_id)
        records = store.get_records(conn, run["run_id"])
        beats = store.get_beats(conn, run["run_id"])
    chosen = _records_to_draw(records, beats, show)
    patients = stats.by_patient(beats)
    rows = stats.summarize(beats, patients)

    folder = Path(folder or store.default_folders(db)[1] / f"run{run['run_id']}")
    figures = folder / "figures"
    for part in (figures, folder / "tables"):
        part.mkdir(parents=True, exist_ok=True)
    _write_csv(folder / "tables" / "statistics.csv", rows)
    note = "Signals made up by the demo, not real hearts." if run["synthetic"] else ""
    if len(patients["lead"]):
        plots.ratio_by_lead(rows, note).savefig(figures / "ratio-by-lead.png")
        plots.distributions(patients, note).savefig(figures / "distributions.png")
        plots.tq_against_qrs(patients, note).savefig(figures / "tq-against-qrs.png")
    pictures, missing = _draw_beats(figures, run, chosen, beats, note)

    parts = [
        *_opening(db, run, records, beats),
        *(_results(rows) if len(patients["lead"]) else ["No beat could be measured."]),
        *_left_out(records, beats),
        *_single_beats(pictures, missing),
        *_method(run),
    ]
    path = folder / "report.md"
    path.write_text("\n\n".join(parts) + "\n", encoding="utf-8")
    return path


def _opening(db, run: dict, records: list[dict], beats: dict) -> list[str]:
    settings = run["settings"]
    read = [record for record in records if not record["problem"]]
    rejected = int((beats["problem"] != "").sum())
    facts = [
        ("Run", f"{run['run_id']}, {run['created_at'][:16].replace('T', ' ')} UTC"),
        ("Database", f"`{Path(db).resolve()}`"),
        ("Program", f"ecg-analysis {run['package_version']}"),
        ("Signals", f"`{run['signals']}`"),
        ("Boundaries", f"`{run['boundaries']}`{BOUNDARY_SETS[settings['boundaries']]}"),
        ("Chosen records", ", ".join(settings["records"] or ["all"])),
        ("Chosen split", settings["split"] or "all"),
        ("Chosen leads", ", ".join(settings["leads"] or ["all"])),
        ("Records measured", f"{len(read):,}"),
        ("Records that could not be read", f"{len(records) - len(read):,}"),
        ("Listed records without a signal file", f"{run['records_absent']:,}"),
        ("Patients", f"{len({record['patient_id'] for record in read}):,}"),
        ("Beats", f"{len(beats['problem']):,}"),
        ("Beats measured", f"{len(beats['problem']) - rejected:,}"),
        ("Beats rejected", f"{rejected:,}"),
    ]
    return [
        "# Q, QRS and T wave areas",
        *(["**The demo made up these signals. The numbers say nothing about real hearts.**"]
          if run["synthetic"] else []),
        "This report compares T + Q with the QRS, by lead and by split. "
        "At a ratio of 1 the two areas are equal. "
        "It is a research result, not a diagnosis.",
        "A beat is counted once in every lead. One heartbeat in 12 leads makes 12 beats here.",
        _table(["", ""], facts),
        *run["notes"],
    ]


def _results(rows: list[dict]) -> list[str]:
    ratio, area = [], []
    for split in SPLITS:
        own = [row for row in rows if row["split"] == split]
        if not own:
            continue
        ratio += [f"### {split.capitalize()}: ratio", _table(
            ["Lead", "Patients", "Records", "Beats", "Median ratio", "Mean ratio", "Undefined", "Rejected"],
            [[row["lead"], row["ratio_patients"], row["ratio_records"], row["ratio_beats"],
              _with_interval(row, "ratio_median"), _with_interval(row, "ratio_mean"),
              row["ratio_undefined"], row["beats_rejected"]] for row in own],
        )]
        area += [f"### {split.capitalize()}: areas", _table(
            ["Lead", "Patients", "Records", "Beats", "Beats with a Q wave", "Q", "QRS", "T",
             "Median ratio of absolute areas"],
            [[row["lead"], row["patients"], row["records"], row["beats"], row["beats_with_q"],
              *(_number(row[f"{name}_median"], 1) for name in ("area_q", "area_qrs", "area_t")),
              _with_interval(row, "ratio_abs_median")] for row in own],
        )]
    return [
        "## Ratio by lead",
        "![Median ratio by lead and split, with 95% intervals](figures/ratio-by-lead.png)",
        "Every patient counts once. The median ratio is first the median of a patient's beats, "
        "then the median over the patients. The mean ratio takes the mean both times.",
        f"The brackets hold the 95% interval from {stats.RESAMPLES:,} resamples of the patients. "
        f"With fewer than {stats.MIN_PATIENTS} patients there is none.",
        "Patients, records and beats count what the ratio rests on. "
        "Undefined and rejected beats are not among them.",
        *ratio,
        "## Areas by lead",
        "![Areas and ratio of the patients by lead and split](figures/distributions.png)",
        "The areas are medians over the patients, in mV·ms. An area below the baseline is negative.",
        "The last column uses absolute areas. There, parts above and below the baseline do not cancel.",
        *area,
        "## T + Q against QRS",
        "![T + Q area against QRS area, one dot per patient](figures/tq-against-qrs.png)",
        "On the dashed line the ratio is 1.",
        "All numbers are in `tables/statistics.csv`.",
    ]


def _left_out(records: list[dict], beats: dict) -> list[str]:
    total = len(beats["problem"])
    codes, counts = np.unique(beats["problem"][beats["problem"] != ""], return_counts=True)
    reasons = dict(zip(codes.tolist(), counts.tolist()))
    source, undefined = beats["baseline_source"], int(beats["ratio_undefined"].sum())
    failed = [record for record in records if record["problem"]]
    parts = ["## What was left out"]
    if reasons:
        parts.append(_table(
            ["Why a beat was rejected", "Beats", "Share"],
            [[text, f"{reasons[code]:,}", f"{reasons[code] / total:.1%}"]
             for code, text in PROBLEMS.items() if code in reasons],
        ))
    else:
        parts.append("No beat was rejected.")
    parts += [
        f"The ratio is undefined for {undefined:,} measured beats. "
        "There the QRS parts above and below the baseline nearly cancel.",
        f"The baseline came from the PR segment in {int((source == 'pr_segment').sum()):,} beats. "
        f"In {int((source == 'pre_qrs').sum()):,} beats it came from the {PRE_QRS_MS:g} ms before the QRS.",
    ]
    if failed:
        parts.append(_table(
            ["Record that could not be read", "Reason"],
            [[record["record_id"], record["problem"]] for record in failed[:SHOWN_FAILURES]],
        ))
    if len(failed) > SHOWN_FAILURES:
        parts.append(f"The database lists the other {len(failed) - SHOWN_FAILURES:,} records.")
    return parts


def _single_beats(pictures: list[tuple[str, str]], missing: list[tuple[str, str]]) -> list[str]:
    parts = ["## Single beats"]
    if pictures:
        parts.append("Check here that the boundaries fit the signal. Each lead has its own scale.")
    parts += [f"![{title}](figures/{name})" for title, name in pictures]
    if missing:
        parts.append(_table(["Record without a picture", "Reason"], missing))
    return parts


def _method(run: dict) -> list[str]:
    if run["settings"]["boundaries"] == "csv":
        origin = ""
    elif run["synthetic"]:
        origin = " The demo made them together with the signals."
    else:
        origin = " They come from the program ECGdeli, not from a person."
    low, high = PR_SEGMENT_MS
    return [
        "## How the numbers are made",
        "\n".join([
            f"- Baseline: the median of the PR segment, if it lasts {low:g} to {high:g} ms. "
            f"Otherwise the median of the {PRE_QRS_MS:g} ms before the QRS. "
            f"A step of more than {LEVEL_MV:g} mV in that window rejects the beat.",
            "- Area: the signal minus the baseline, by the trapezoid rule, in mV·ms.",
            f"- Q wave: a dip of at least {WAVE_MV:g} mV before the signal rises {WAVE_MV:g} mV above "
            "the baseline. Without a dip there is no Q wave and its area is 0.",
            "- QRS: from QRS onset to QRS offset, with the Q wave. T wave: from T onset to T offset.",
            "- Ratio: (T + Q) / QRS with signed areas. It is undefined if the signed QRS area lies between "
            f"-{MIN_NET_SHARE:.0%} and {MIN_NET_SHARE:.0%} of the absolute QRS area.",
        ]),
        "## Limits",
        "\n".join([
            "- Use the numbers for research only, not for diagnosis.",
            f"- The areas are only as good as the boundaries.{origin}",
            "- The intervals show how much the choice of patients matters. "
            "They do not cover wrong boundaries.",
        ]),
    ]


def _records_to_draw(records: list[dict], beats: dict, show) -> list[dict]:
    measured = {record["record_id"]: record for record in records if not record["problem"]}
    if show:
        unknown = [name for name in show if name not in measured]
        if unknown:
            raise EcgError(f"The run did not measure a record {', '.join(unknown)}.")
        return [measured[name] for name in dict.fromkeys(show)]
    good = set(np.unique(beats["record_id"][beats["problem"] == ""]).tolist())
    first = {}
    for name, record in measured.items():
        if name in good:
            first.setdefault(record["split"], record)
    return [first[split] for split in SPLITS if split in first]


def _draw_beats(folder: Path, run: dict, chosen: list[dict], beats: dict, note: str):
    """Draw one beat of each chosen record. Return the pictures, and why any are missing."""
    pictures, missing, taken = [], [], set()
    try:
        source = reopen(run)
    except EcgError as error:
        return pictures, [(record["record_id"], str(error)) for record in chosen]
    listed = {info.record_id: info for info in source.records}
    for record in chosen:
        name, leads = record["record_id"], record["leads"].split(",")
        own = beats["record_id"] == name
        beat = _middle_beat({key: column[own] for key, column in beats.items()})
        try:
            if name not in listed:
                raise RecordError("The metadata no longer lists this record")
            signal = source.read_signal(listed[name], leads)
            if not _is_unchanged(signal, record, leads, beat):
                raise RecordError("The signal has changed since the analysis, so run ecg-analysis analyze again")
        except EcgError as error:
            missing.append((name, str(error)))
            continue
        title = f"Record {name}, beat {beat['beat_index'][0]}, {record['split']} split"
        file_name = _free_name(name, taken)
        plots.one_beat(signal, record["fs"], leads, beat, title, note).savefig(folder / file_name)
        pictures.append((title, file_name))
    return pictures, missing


def _is_unchanged(signal, record: dict, leads: list[str], beat: dict) -> bool:
    """Measure the beat again. The picture must show the signal that the numbers come from."""
    if len(signal) != record["n_samples"]:
        return False
    column = np.array([leads.index(lead) for lead in beat["lead"].tolist()])
    again = measure(signal, record["fs"], column, {name: beat[name] for name in POINTS})
    stored = np.array([beat[name] for name in ("baseline_mv", "area_qrs", "area_t")])
    now = np.array([again[name] for name in ("baseline_mv", "area_qrs", "area_t")])
    return np.allclose(now[~np.isnan(stored)], stored[~np.isnan(stored)])


def _free_name(record_id: str, taken: set[str]) -> str:
    """A file name that no other picture has. To Windows and macOS, a and A are the same."""
    stem = name = "beat-" + re.sub(r"[^A-Za-z0-9._-]+", "_", record_id)
    number = 1
    while name.lower() in taken:
        number += 1
        name = f"{stem}-{number}"
    taken.add(name.lower())
    return f"{name}.png"


def _middle_beat(beats: dict) -> dict:
    """Of the beats measured in the most leads, take the one nearest to the middle."""
    numbers = np.unique(beats["beat_index"])
    measured = [int(((beats["beat_index"] == n) & (beats["problem"] == "")).sum()) for n in numbers]
    best = numbers[np.array(measured) == max(measured)]
    chosen = best[np.argmin(np.abs(best - np.median(numbers)))]
    return {name: column[beats["beat_index"] == chosen] for name, column in beats.items()}


def _table(header, rows) -> str:
    def line(cells):
        texts = (f"{cell:,}" if isinstance(cell, int) else str(cell) for cell in cells)
        return "| " + " | ".join(text.replace("|", "\\|") for text in texts) + " |"

    return "\n".join(line(cells) for cells in (header, ["---"] * len(header), *rows))


def _number(value: float, digits: int = 2) -> str:
    return "none" if math.isnan(value) else f"{round(value, digits) + 0.0:.{digits}f}"


def _with_interval(row: dict, name: str) -> str:
    low, high = row[f"{name}_low"], row[f"{name}_high"]
    text = _number(row[name])
    return text if math.isnan(low) else f"{text} ({_number(low)} to {_number(high)})"


def _write_csv(path: Path, rows: list[dict]) -> None:
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]) if rows else ["split", "lead"])
        writer.writeheader()
        for row in rows:
            writer.writerow({
                name: "" if isinstance(value, float) and math.isnan(value) else value
                for name, value in row.items()
            })
