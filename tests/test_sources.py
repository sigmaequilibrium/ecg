import csv
import math
import shutil
import sys

import numpy as np
import pytest
from conftest import DATA

from ecg_analysis import EcgError, RecordError
from ecg_analysis.sources import (
    LEADS, CsvFolder, PtbXl, ecgdeli_beats, lead_name, read_beats_csv, split_of_fold,
)
from ecg_analysis.waves import measure

BOUNDARIES = DATA / "ptb-xl-plus" / "fiducial_points" / "ecgdeli" / "00000"


@pytest.mark.parametrize("written, usual", (
    ("AVR", "aVR"), ("aVL", "aVL"), ("avf", "aVF"), ("II", "II"), (" v1 ", "V1"), ("MLII", "MLII"),
))
def test_lead_names(written, usual):
    assert lead_name(written) == usual


def test_splits_follow_the_recommended_folds():
    assert [split_of_fold(fold) for fold in range(1, 11)] == ["train"] * 8 + ["validation", "test"]
    with pytest.raises(EcgError, match="strat_fold is 11"):
        split_of_fold(11)


class TestRealRecord:
    def test_the_signal_is_in_mv_with_the_usual_lead_names(self, real):
        info = real.records[0]
        assert (info.record_id, info.patient_id, info.fold, info.split) == ("1", "15709", 3, "train")
        recording = real.read(info)
        assert recording.leads == LEADS
        # The file holds whole microvolts, twelve per sample.
        stored = np.fromfile(info.signal_path, "<i2").reshape(5000, 12) / 1000
        np.testing.assert_allclose(recording.signal, stored, atol=1e-12)

    def test_sample_numbers_in_ptb_xl_plus_start_at_1(self, real):
        """The last mark in the file is 5000, and the recording has 5000 samples."""
        import wfdb

        path = str(BOUNDARIES / "00001_points_global.atr")
        marks = (wfdb.read_annotations(path) if hasattr(wfdb, "read_annotations")
                 else wfdb.rdann(path[:-4], "atr"))
        assert marks.sample.max() == 5000
        first = {text: number for number, text in zip(marks.sample[:12], marks.aux_note)}
        points = real.read(real.records[0]).points
        assert points["qrs_onset"][0] == first["QRS onset"] - 1 == 85
        assert points["qrs_offset"][0] == first["QRS offset"] - 1 == 146
        assert points["t_offset"][0] == first["t-wave offset"] - 1 == 291

    def test_eleven_beats_in_every_lead_and_no_t_wave_in_the_last(self, real):
        recording = real.read(real.records[0])
        assert np.bincount(recording.lead).tolist() == [11] * 12
        assert recording.beat_index[:11].tolist() == list(range(11))
        last = recording.beat_index == 10
        assert np.isnan(recording.points["t_onset"][last]).all()
        assert not np.isnan(recording.points["t_onset"][~last]).any()

    def test_the_files_of_the_single_leads_are_found_under_their_other_names(self):
        source = PtbXl(DATA / "ptb-xl", DATA / "ptb-xl-plus", per_lead=True)
        recording = source.read(source.records[0], ["aVR", "V1"])
        assert recording.leads == ("aVR", "V1")
        stored = np.fromfile(source.records[0].signal_path, "<i2").reshape(5000, 12) / 1000
        np.testing.assert_allclose(recording.signal, stored[:, [3, 6]], atol=1e-12)
        # In lead V1 the first T wave starts before the QRS ends: samples 153 and 158 in the file.
        first = np.flatnonzero(recording.lead == 1)[0]
        assert recording.points["t_onset"][first] == 152
        assert recording.points["qrs_offset"][first] == 157
        problems = measure(recording.signal, 500, recording.lead, recording.points)["problem"]
        assert problems[first] == "t_before_qrs_offset"

    def test_a_missing_file_costs_one_record_and_names_the_file(self, tmp_path):
        shutil.copytree(DATA, tmp_path / "data")
        source = PtbXl(tmp_path / "data" / "ptb-xl", tmp_path / "data" / "ptb-xl-plus", per_lead=True)
        lead = next((tmp_path / "data").rglob("*_lead_V3.atr"))
        lead.unlink()
        with pytest.raises(RecordError, match="00001_points_lead_V3.atr is missing"):
            source.read(source.records[0])
        source.records[0].signal_path.write_bytes(b"too short")
        with pytest.raises(RecordError, match="00001_hr.dat cannot be read"):
            source.read(source.records[0], ["II"])


class TestEcgdeliBeats:
    ORDER = ("p-wave onset", "p-wave peak", "p-wave offset", "QRS onset", "Q peak", "R peak",
             "S peak", "QRS offset", "L point (for STEMI)", "t-wave onset", "t-wave peak", "t-wave offset")

    def marks(self, *beats):
        pairs = sorted((number, text) for beat in beats for text, number in zip(self.ORDER, beat))
        return [number for number, _ in pairs], [text for _, text in pairs]

    def test_each_beat_gets_its_own_points(self):
        numbers, texts = self.marks(range(101, 113), range(301, 313))
        points = ecgdeli_beats(numbers, texts, 1000)
        assert points["p_offset"].tolist() == [102, 302]
        assert points["qrs_onset"].tolist() == [103, 303]
        assert points["t_offset"].tolist() == [111, 311]
        assert np.isnan(points["q_offset"]).all()  # PTB-XL+ does not mark the end of the Q wave

    def test_cut_off_waves_count_as_missing(self):
        """1, 2, 3 and the last three numbers are placeholders, not positions."""
        numbers, texts = self.marks(
            [1, 2, 3, *range(50, 59)], [*range(700, 709), 998, 999, 1000])
        points = ecgdeli_beats(numbers, texts, 1000)
        assert np.isnan(points["p_offset"]).tolist() == [True, False]
        assert np.isnan(points["t_onset"]).tolist() == [False, True]
        assert np.isnan(points["t_offset"]).tolist() == [False, True]

    def test_a_missing_mark_does_not_shift_the_other_beats(self):
        numbers, texts = self.marks(range(101, 113), range(301, 313), range(501, 513))
        for text, beat in (("QRS onset", 1), ("t-wave offset", 0)):
            at = [i for i, name in enumerate(texts) if name == text][beat]
            del numbers[at], texts[at]
        points = ecgdeli_beats(numbers, texts, 1000)
        assert np.isnan(points["qrs_onset"]).tolist() == [False, True, False]
        assert np.isnan(points["t_offset"]).tolist() == [True, False, False]
        assert (points["qrs_onset"][2], points["t_offset"][2]) == (503, 511)

    def test_no_beats(self):
        assert all(len(column) == 0 for column in ecgdeli_beats([], [], 1000).values())


def write_csv_folder(folder, metadata, delineations, **signals):
    (folder / "signals").mkdir(parents=True)
    (folder / "metadata.csv").write_text(metadata, encoding="utf-8")
    (folder / "delineations.csv").write_text(delineations, encoding="utf-8")
    for name, signal in signals.items():
        np.savetxt(folder / "signals" / f"{name}.csv", signal, delimiter=",")
    return folder


# The layout that the last working version of this project documented.
METADATA = 'record_id,split,fs,leads\na,train,500,"I,II"\nb,val,250,II\n'
DELINEATIONS = (
    "record_id,beat_index,p_end,q_onset,q_offset,s_offset,t_onset,t_offset\n"
    "a,0,80,100,110,150,200,300\n"
    "b,0,40,50,,75,100,150\n"
)


class TestCsvFolder:
    @pytest.fixture
    def folder(self, tmp_path):
        return write_csv_folder(
            tmp_path / "own", METADATA, DELINEATIONS,
            a=np.column_stack([np.full(400, 1.0), np.full(400, 2.0)]), b=np.full((200, 1), 3.0))

    def test_the_old_layout_still_works(self, folder):
        source = CsvFolder(folder)
        assert [(info.record_id, info.split, info.fs, info.leads) for info in source.records] == [
            ("a", "train", 500, ("I", "II")), ("b", "validation", 250, ("II",))]
        a, b = (source.read(info) for info in source.records)
        assert a.signal.shape == (400, 2) and a.signal[0].tolist() == [1, 2]
        assert a.lead.tolist() == [0, 1] and a.beat_index.tolist() == [0, 0]  # one set for both leads
        assert {name: column[1] for name, column in a.points.items()} == {
            "p_offset": 80, "qrs_onset": 100, "q_offset": 110, "qrs_offset": 150,
            "t_onset": 200, "t_offset": 300}
        assert math.isnan(b.points["q_offset"][0])

    def test_one_lead_can_be_chosen(self, folder):
        recording = CsvFolder(folder).read(CsvFolder(folder).records[0], ["II"])
        assert recording.leads == ("II",) and recording.signal[0].tolist() == [2]

    def test_boundaries_can_differ_by_lead(self, folder):
        (folder / "delineations.csv").write_text(
            "record_id,beat_index,lead,q_onset,s_offset\na,0,I,100,150\na,0,ii,102,152\nb,0,II,50,75\n")
        recording = CsvFolder(folder).read(CsvFolder(folder).records[0])
        assert recording.points["qrs_onset"].tolist() == [100, 102]
        assert np.isnan(recording.points["t_onset"]).all()

    def test_without_patients_each_record_is_one_and_the_user_is_told(self, folder):
        source = CsvFolder(folder)
        assert len({info.patient_id for info in source.records}) == 2
        assert "does not name the patient" in source.notes[0]
        (folder / "metadata.csv").write_text(
            'record_id,patient_id,split,fs,leads\na,p1,train,500,"I,II"\nb,p1,train,250,II\n')
        source = CsvFolder(folder)
        assert {info.patient_id for info in source.records} == {"p1"} and source.notes == []

    @pytest.mark.parametrize("metadata, message", (
        ("record_id,split,fs\na,train,500\n", "has no column leads"),
        ("record_id,split,fs,leads\na,train,500,I,II\n", "line 2: the row and the header"),
        ("record_id,split,fs,leads\na,dev,500,I\n", "line 2: split is 'dev'"),
        ("record_id,split,fs,leads\na,train,fast,I\n", "line 2: 'fast' is not a number"),
        ("record_id,split,fs,leads\na,train,0,I\n", "fs is '0'"),
        ('record_id,split,fs,leads\na,train,500,"I,i"\n', "Name each signal column once"),
        ('record_id,split,fs,leads\na,train,500," , "\n', "Name each signal column once"),
        ("record_id,split,fs,leads\na,train,500,I\na,test,500,I\n", "same record_id more than once"),
        ("record_id;split;fs;leads\na;train;500;I\n", "by commas, not by semicolons"),
        ('record_id,split,fs,leads\na,train,500,"I\n' + "b,test,500,I\n" * 11000, "cannot be read after line 1: "),
    ))
    def test_mistakes_in_the_metadata_are_named(self, folder, metadata, message):
        (folder / "metadata.csv").write_text(metadata)
        with pytest.raises(EcgError, match=message):
            CsvFolder(folder)

    @pytest.mark.parametrize("encoding", ("windows-1252", "utf-16"))
    @pytest.mark.parametrize("name", ("metadata.csv", "delineations.csv"))
    def test_a_table_that_excel_saved_in_an_old_encoding(self, folder, name, encoding):
        table = folder / name
        text = table.read_text(encoding="utf-8").replace("\na,", "\nMüller,")
        table.write_text(text, encoding=encoding)
        with pytest.raises(EcgError, match=f'{name} is not saved as UTF-8. .* file type "CSV UTF-8"'):
            CsvFolder(folder)
        table.write_text(text, encoding="utf-8-sig")  # the remedy: Excel puts a mark in front
        CsvFolder(folder)

    @pytest.mark.parametrize("signal, message", (
        ("", "a.csv is empty"),
        ("1,2,3\n", r"Columns in the signal: 3. Leads in metadata.csv: 2 \(I, II\)"),
        ("I,II\n1,2\n", "a.csv is not a plain table of numbers"),
    ))
    def test_mistakes_in_a_signal_cost_one_record(self, folder, signal, message):
        (folder / "signals" / "a.csv").write_text(signal)
        with pytest.raises(RecordError, match=message):
            CsvFolder(folder).read(CsvFolder(folder).records[0])

    @pytest.mark.parametrize("rows, message", (
        ("b,0,I,50,75", "no beat boundaries"),
        ("a,0,V9,50,75", "name lead V9"),
        ("a,0,I,50,75\na,0,,50,75", "same beat of a lead more than once"),
    ))
    def test_mistakes_in_the_boundaries_cost_one_record(self, folder, rows, message):
        (folder / "delineations.csv").write_text(f"record_id,beat_index,lead,q_onset,s_offset\n{rows}\n")
        with pytest.raises(RecordError, match=message):
            CsvFolder(folder).read(CsvFolder(folder).records[0])

    def test_missing_files(self, folder, tmp_path):
        (folder / "signals" / "a.csv").unlink()
        with pytest.raises(RecordError, match="a.csv is missing"):
            CsvFolder(folder).read(CsvFolder(folder).records[0])
        with pytest.raises(EcgError, match="Cannot read .*metadata.csv"):
            CsvFolder(tmp_path)


class TestBeatsCsv:
    """The table that the README describes, with boundaries for PTB-XL signals."""

    def write(self, path, *rows):
        with open(path, "w", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow("record_id beat_index lead q_onset q_offset r_peak s_offset t_onset t_offset".split())
            writer.writerows(rows)
        return path

    def test_it_replaces_the_boundaries_of_ptb_xl_plus(self, tmp_path):
        path = self.write(tmp_path / "beats.csv",
                          (1, 0, "II", 85, 97, 112, 146, 216, 291), (1, 0, "AVR", 85, "", "", 146, "", ""))
        source = PtbXl(DATA / "ptb-xl", beats_csv=path)
        recording = source.read(source.records[0], ["II", "aVR"])
        assert recording.points["q_offset"][0] == 97
        assert np.isnan(recording.points["t_onset"]).tolist() == [False, True]
        # The table is read once. Every record comes from memory.
        path.unlink()
        assert len(source.read(source.records[0]).lead) == 2

    def test_mistakes_are_named_with_their_line(self, tmp_path):
        path = self.write(tmp_path / "beats.csv", (1, 0, "II", 85.5, "", "", 146, "", ""))
        with pytest.raises(EcgError, match="beats.csv, line 2: '85.5' is not a whole number"):
            read_beats_csv(path)

    def test_records_that_the_metadata_does_not_list_are_reported(self, tmp_path):
        path = self.write(tmp_path / "beats.csv", (1, 0, "II", 85, 97, 112, 146, 216, 291),
                          (7, 0, "II", 85, 97, 112, 146, 216, 291))
        notes = PtbXl(DATA / "ptb-xl", beats_csv=path).notes
        assert notes == ["beats.csv has boundaries for 1 of the 1 listed records.",
                         "Records in beats.csv that the metadata does not list: 1."]


def test_without_wfdb_the_message_says_what_to_install(monkeypatch, real, tmp_path):
    monkeypatch.setitem(sys.modules, "wfdb", None)
    with pytest.raises(EcgError, match="python -m pip install wfdb"):
        real.read(real.records[0])
    # Plain CSV files do not need it.
    folder = write_csv_folder(tmp_path / "own", METADATA, DELINEATIONS, a=np.zeros((400, 2)))
    assert CsvFolder(folder).read(CsvFolder(folder).records[0]).signal.shape == (400, 2)


def test_a_folder_without_ptb_xl_plus_is_an_error_at_once():
    with pytest.raises(EcgError, match="no fiducial_points/ecgdeli folder"):
        PtbXl(DATA / "ptb-xl", DATA / "ptb-xl")
