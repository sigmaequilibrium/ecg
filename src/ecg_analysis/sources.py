"""Read recordings and their beat boundaries.

PtbXl reads PTB-XL signals, with boundaries from PTB-XL+ or from a CSV file.
CsvFolder reads signals and boundaries from plain CSV files. Both give positions
as sample numbers counted from 0.
"""

from __future__ import annotations

import csv
import math
import warnings
from collections import defaultdict
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np

from . import EcgError, RecordError
from .waves import POINTS, PROBLEMS, find_problems

LEADS = ("I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6")
SPLITS = ("train", "validation", "test")
SPLIT_NAMES = {**{split: split for split in SPLITS}, "val": "validation"}
PTB_XL_FS = 500.0
PTB_XL_SAMPLES = 5000

# Boundary columns in a CSV file, and the name of the same point in this package.
CSV_POINTS = {
    "p_end": "p_offset",
    "q_onset": "qrs_onset",
    "q_offset": "q_offset",
    "s_offset": "qrs_offset",
    "t_onset": "t_onset",
    "t_offset": "t_offset",
}

# The same points in the PTB-XL+ files, and whether they come before the R peak.
ECGDELI_POINTS = (
    ("p_offset", "p-wave offset", True),
    ("qrs_onset", "QRS onset", True),
    ("qrs_offset", "QRS offset", False),
    ("t_onset", "t-wave onset", False),
    ("t_offset", "t-wave offset", False),
)


@dataclass(frozen=True)
class RecordInfo:
    """One record as the metadata lists it."""

    record_id: str
    patient_id: str
    split: str
    fold: int | None
    fs: float
    leads: tuple[str, ...]
    signal_path: Path


@dataclass(frozen=True)
class Recording:
    """The signal of one record, and one row of boundaries per beat and lead."""

    leads: tuple[str, ...]
    signal: np.ndarray  # one row per sample, one column per lead, in mV
    lead: np.ndarray  # the signal column of each row
    beat_index: np.ndarray
    points: dict[str, np.ndarray]


def lead_name(text: str) -> str:
    """Give a lead its usual spelling: PTB-XL writes AVR where PTB-XL+ writes aVR."""
    text = text.strip()
    return {lead.upper(): lead for lead in LEADS}.get(text.upper(), text)


def split_of_fold(fold: int) -> str:
    """PTB-XL recommends folds 1 to 8 for training, 9 for validation and 10 for testing."""
    if not 1 <= fold <= 10:
        raise EcgError(f"strat_fold is {fold}, but PTB-XL numbers its folds from 1 to 10.")
    return "train" if fold <= 8 else "validation" if fold == 9 else "test"


class PtbXl:
    """PTB-XL at 500 Hz, with boundaries from PTB-XL+ or from a CSV file.

    PTB-XL+ has one set of boundaries for all leads, and one set for each lead.
    per_lead chooses the second.
    """

    kind = "ptb-xl"

    def __init__(self, root, plus=None, beats_csv=None, per_lead=False):
        self.root = Path(root).resolve()
        self.boundaries = Path(beats_csv or plus).resolve() if beats_csv or plus else None
        self.boundary_set = "csv" if beats_csv else "lead" if per_lead else "global"
        table = self.root / "ptbxl_database.csv"
        if not table.is_file():
            raise EcgError(
                f"There is no ptbxl_database.csv in {self.root}. "
                "This command downloads a few records: ecg-analysis fetch"
            )
        columns = ("ecg_id", "patient_id", "strat_fold", "filename_hr")
        self.records = [self._info(row, where) for where, row in _read_table(table, columns)]
        self.synthetic = (self.root / "SYNTHETIC.txt").is_file()
        self.notes: list[str] = []
        self._beats = None
        if beats_csv:
            self._beats = read_beats_csv(self.boundaries)
            known = sum(self.has_boundaries(info) for info in self.records)
            self.notes.append(
                f"{self.boundaries.name} has boundaries for {known:,} "
                f"of the {len(self.records):,} listed records."
            )
            self.notes += _unknown_records(self._beats, self.records, self.boundaries)
        elif plus and not (self.boundaries / "fiducial_points" / "ecgdeli").is_dir():
            raise EcgError(
                f"There is no fiducial_points/ecgdeli folder in {self.boundaries}. "
                "Give the PTB-XL+ folder that holds it."
            )

    def _info(self, row: dict, where: str) -> RecordInfo:
        fold = _whole_number(row["strat_fold"], where)
        return RecordInfo(
            record_id=str(_whole_number(row["ecg_id"], where)),
            patient_id=str(_whole_number(row["patient_id"], where)),
            split=split_of_fold(fold),
            fold=fold,
            fs=PTB_XL_FS,
            leads=LEADS,
            signal_path=self.root / f"{row['filename_hr']}.dat",
        )

    def has_signal(self, info: RecordInfo) -> bool:
        return info.signal_path.is_file()

    def has_boundaries(self, info: RecordInfo) -> bool:
        """A CSV file of boundaries need not cover every record. PTB-XL+ should."""
        return self._beats is None or info.record_id in self._beats

    def read(self, info: RecordInfo, leads=None) -> Recording:
        wanted = _choose_leads(info, leads)
        signal = self.read_signal(info, wanted)
        return Recording(wanted, signal, *self.read_boundaries(info, wanted, len(signal)))

    def read_signal(self, info: RecordInfo, wanted) -> np.ndarray:
        values, fs, names, units = read_wfdb_signal(info.signal_path)
        if fs != info.fs:
            raise RecordError(f"The signal has {fs:g} Hz instead of {info.fs:g} Hz")
        column = {lead_name(name): i for i, name in enumerate(names)}
        missing = [lead for lead in wanted if lead not in column]
        if missing:
            raise RecordError(f"The signal has no lead {', '.join(missing)}")
        if any(units[column[lead]] != "mV" for lead in wanted):
            raise RecordError("The signal is not in mV")
        return values[:, [column[lead] for lead in wanted]]

    def read_boundaries(self, info: RecordInfo, wanted, n_samples: int):
        """Return the lead column, the beat index and the points of each row."""
        if self._beats is not None:
            return _spread_beats(self._beats.get(info.record_id, []), info.leads, wanted)
        number = int(info.record_id)
        folder = self.boundaries / "fiducial_points" / "ecgdeli" / f"{number // 1000 * 1000:05d}"
        per_lead = self.boundary_set == "lead"
        names = [f"lead_{lead}" for lead in wanted] if per_lead else ["global"]
        tables = [
            _read_ecgdeli(folder / f"{number:05d}_points_{name}.atr", info.fs, n_samples)
            for name in names
        ]
        if not per_lead:
            tables *= len(wanted)
        counts = [len(table["qrs_onset"]) for table in tables]
        return (
            np.repeat(np.arange(len(wanted)), counts),
            np.concatenate([np.arange(count) for count in counts]),
            {name: np.concatenate([table[name] for table in tables]) for name in POINTS},
        )

    def check_beats(self) -> tuple[int, list[str]]:
        """Count the rows of the boundaries CSV, and describe the beats that cannot be measured."""
        issues = []
        for info in self.records:
            if info.record_id not in self._beats:
                continue
            try:
                lead, beat_index, points = self.read_boundaries(info, LEADS, PTB_XL_SAMPLES)
            except RecordError as error:
                issues.append(f"record {info.record_id}: {error}")
                continue
            problems = find_problems(points, info.fs, PTB_XL_SAMPLES, lead).tolist()
            issues += [
                f"record {info.record_id}, lead {LEADS[column]}, beat {beat}: {PROBLEMS[problem]}"
                for column, beat, problem in zip(lead, beat_index, problems)
                if problem
            ]
        return sum(len(rows) for rows in self._beats.values()), issues


class CsvFolder:
    """A folder with metadata.csv, delineations.csv and signals/<record_id>.csv."""

    kind = "csv"
    boundary_set = "csv"
    synthetic = False

    def __init__(self, root):
        self.root = Path(root).resolve()
        self.boundaries = self.root / "delineations.csv"
        self.notes: list[str] = []
        path = self.root / "metadata.csv"
        columns = ("record_id", "split", "fs", "leads")
        records = [self._info(row, where) for where, row in _read_table(path, columns)]
        if len({info.record_id for info in records}) < len(records):
            raise EcgError(f"{path} lists the same record_id more than once.")
        self.records = [
            info if info.patient_id else replace(info, patient_id=f"record {info.record_id}")
            for info in records
        ]
        if self.records != records:
            self.notes.append(
                "metadata.csv does not name the patient of every record, so each record counts as "
                "one patient. If a patient has several records, the intervals are too narrow."
            )
        self._beats = read_beats_csv(self.boundaries)
        self.notes += _unknown_records(self._beats, self.records, self.boundaries)

    def _info(self, row, where) -> RecordInfo:
        split = SPLIT_NAMES.get(row["split"].strip().lower())
        if split is None:
            raise EcgError(f"{where}: split is {row['split']!r}. Use train, validation or test.")
        fs = _number(row["fs"], where)
        if not 0 < fs < math.inf:
            raise EcgError(f"{where}: fs is {row['fs']!r}. Give the samples per second.")
        leads = tuple(lead_name(lead) for lead in row["leads"].split(",") if lead.strip())
        if not leads or len(set(leads)) < len(leads):
            raise EcgError(f"{where}: leads is {row['leads']!r}. Name each signal column once.")
        record_id = row["record_id"].strip()
        return RecordInfo(
            record_id=record_id,
            patient_id=(row.get("patient_id") or "").strip(),
            split=split,
            fold=None,
            fs=fs,
            leads=leads,
            signal_path=self.root / "signals" / f"{record_id}.csv",
        )

    def has_signal(self, info: RecordInfo) -> bool:
        """The user wrote metadata.csv, so a file that is missing is a mistake to report."""
        return True

    has_boundaries = has_signal

    def read(self, info: RecordInfo, leads=None) -> Recording:
        wanted = _choose_leads(info, leads)
        beats = _spread_beats(self._beats.get(info.record_id, []), info.leads, wanted)
        return Recording(wanted, self.read_signal(info, wanted), *beats)

    def read_signal(self, info: RecordInfo, wanted) -> np.ndarray:
        signal = read_csv_signal(info.signal_path)
        if signal.shape[1] != len(info.leads):
            raise RecordError(
                f"Columns in the signal: {signal.shape[1]}. "
                f"Leads in metadata.csv: {len(info.leads)} ({', '.join(info.leads)})"
            )
        missing = [lead for lead in wanted if lead not in info.leads]
        if missing:
            raise RecordError(f"metadata.csv names no lead {', '.join(missing)}")
        return signal[:, [info.leads.index(lead) for lead in wanted]]


def reopen(run: dict):
    """Open the source of a stored run again, to read its signals."""
    return CsvFolder(run["signals"]) if run["source"] == CsvFolder.kind else PtbXl(run["signals"])


def read_wfdb_signal(path: Path):
    """Return the values, sampling rate, lead names and units of a WFDB record."""
    wfdb = import_wfdb()
    stem = str(path.with_suffix(""))
    _require_files(path.with_suffix(".hea"), path)
    try:
        if hasattr(wfdb, "read_record"):  # wfdb 6 and later
            record = wfdb.read_record(stem, layout="uniform")
            channels = record.metadata.signals
            return (
                record.signals.values,
                float(record.metadata.fs),
                [channel.name for channel in channels],
                [channel.units for channel in channels],
            )
        record = wfdb.rdrecord(stem)  # the newest wfdb for Python 3.10 has only this
        return record.p_signal, float(record.fs), record.sig_name, record.units
    except Exception as error:  # a damaged file can fail in many ways
        raise RecordError(f"{path.name} cannot be read: {error}") from error


def _read_ecgdeli(path: Path, fs: float, n_samples: int) -> dict[str, np.ndarray]:
    wfdb = import_wfdb()
    _require_files(path)
    try:
        if hasattr(wfdb, "read_annotations"):
            notes = wfdb.read_annotations(str(path))
        else:
            notes = wfdb.rdann(str(path.with_suffix("")), "atr")
    except Exception as error:
        raise RecordError(f"{path.name} cannot be read: {error}") from error
    if notes.fs is not None and notes.fs != fs:
        raise RecordError(f"{path.name} counts samples at {notes.fs:g} Hz instead of {fs:g} Hz")
    return ecgdeli_beats(notes.sample, notes.aux_note, n_samples)


def ecgdeli_beats(samples, texts, n_samples: int) -> dict[str, np.ndarray]:
    """Sort the annotations of one PTB-XL+ file into beats, one beat per R peak.

    PTB-XL+ counts samples from 1. The first three and the last three sample
    numbers stand for a P wave or a T wave that was cut off by the recording.
    """
    samples = np.asarray(samples, dtype=float) - 1
    texts = np.array([str(text).strip("\x00 ") for text in texts])
    r_peak = np.sort(samples[texts == "R peak"])
    points = {name: np.full(len(r_peak), np.nan) for name in POINTS}
    for name, text, before_r in ECGDELI_POINTS:
        found = np.sort(samples[texts == text])
        if len(found) == len(r_peak):
            points[name] = found
        elif before_r:  # some beats lack this point: use the next R peak
            beat = np.searchsorted(r_peak, found, side="left")
            points[name][beat[beat < len(r_peak)]] = found[beat < len(r_peak)]
        else:  # or the last R peak
            beat = np.searchsorted(r_peak, found, side="right") - 1
            points[name][beat[beat >= 0]] = found[beat >= 0]
    points["p_offset"][points["p_offset"] < 3] = np.nan
    cut_off = points["t_onset"] >= n_samples - 3
    points["t_onset"][cut_off] = points["t_offset"][cut_off] = np.nan
    return points


def read_csv_signal(path: Path) -> np.ndarray:
    """Read a signal without a header: one row per sample, one column per lead."""
    _require_files(path)
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")  # numpy warns about an empty file, and so do we
            signal = np.loadtxt(path, delimiter=",", ndmin=2, encoding="utf-8-sig")
    except ValueError as error:
        raise RecordError(f"{path.name} is not a plain table of numbers: {error}") from error
    if not signal.size:
        raise RecordError(f"{path.name} is empty")
    return signal


def read_beats_csv(path: Path) -> dict[str, list]:
    """Read a CSV file of beat boundaries once, and group its rows by record."""
    beats = defaultdict(list)
    for where, row in _read_table(path, ("record_id", "beat_index")):
        lead = lead_name(row.get("lead") or "")
        beat = _whole_number(row["beat_index"], where)
        values = [_position(row.get(column), where) for column in CSV_POINTS]
        beats[row["record_id"].strip()].append((lead, beat, values))
    return dict(beats)


def _spread_beats(rows, record_leads, wanted):
    """Turn CSV rows into arrays. A row that names no lead counts for every lead."""
    lead, beat_index, values = [], [], []
    for name, beat, points in rows:
        if name and name not in record_leads:
            raise RecordError(f"The boundaries name lead {name}, which the signal does not have")
        for column, wanted_lead in enumerate(wanted):
            if name in ("", wanted_lead):
                lead.append(column)
                beat_index.append(beat)
                values.append(points)
    if not lead:
        raise RecordError("There are no beat boundaries for the chosen leads")
    if len(set(zip(lead, beat_index))) < len(lead):
        raise RecordError("The boundaries give the same beat of a lead more than once")
    columns = np.array(values, dtype=float).reshape(-1, len(CSV_POINTS)).T
    points = dict(zip(CSV_POINTS.values(), columns))
    return np.array(lead, dtype=int), np.array(beat_index, dtype=int), points


def _choose_leads(info: RecordInfo, leads) -> tuple[str, ...]:
    wanted = tuple(lead for lead in info.leads if leads is None or lead in leads)
    if not wanted:
        raise RecordError("The record has none of the chosen leads")
    return wanted


def _unknown_records(beats, records, path) -> list[str]:
    unknown = set(beats) - {info.record_id for info in records}
    if not unknown:
        return []
    return [f"Records in {path.name} that the metadata does not list: {len(unknown)}."]


def import_wfdb():
    try:
        import wfdb
    except ImportError as error:
        raise EcgError(
            "PTB-XL files need the wfdb package. Install it with: python -m pip install wfdb"
        ) from error
    return wfdb


def _require_files(*paths: Path) -> None:
    for path in paths:
        if not path.is_file():
            raise RecordError(f"{path.name} is missing")


def _read_table(path: Path, columns):
    """Yield where each row is, for error messages, and its cells by column name."""
    try:
        with open(path, newline="", encoding="utf-8-sig") as handle:
            reader = csv.DictReader(handle)
            header = reader.fieldnames or []
            missing = [name for name in columns if name not in header]
            if missing:
                hint = " Separate the cells by commas, not by semicolons." if ";" in "".join(header) else ""
                raise EcgError(f"{path} has no column {', '.join(missing)}.{hint}")
            for row in reader:
                where = f"{path.name}, line {reader.line_num}"
                if None in row or None in row.values():
                    raise EcgError(
                        f"{where}: the row and the header have different numbers of cells. "
                        'Put a list of leads in quotes, like "I,II,V1".'
                    )
                yield where, row
    except OSError as error:
        raise EcgError(f"Cannot read {path}: {error.strerror}.") from error
    except UnicodeDecodeError as error:
        raise EcgError(f'{path} is not saved as UTF-8. In Excel, choose the file type "CSV UTF-8".') from error
    except csv.Error as error:
        raise EcgError(f"{path} cannot be read after line {reader.line_num}: {error}.") from error


def _number(text: str, where: str) -> float:
    try:
        return float(text)
    except ValueError:
        raise EcgError(f"{where}: {text!r} is not a number.") from None


def _whole_number(text: str, where: str) -> int:
    value = _number(text, where)
    if not value.is_integer():
        raise EcgError(f"{where}: {text!r} is not a whole number.")
    return int(value)


def _position(text: str | None, where: str) -> float:
    """A sample number, or NaN for a point that is not given."""
    if text is None or text.strip().lower() in ("", "nan"):
        return math.nan
    return float(_whole_number(text, where))
