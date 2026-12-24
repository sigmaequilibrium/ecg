import csv
import hashlib
import json
import os
import shutil

import numpy as np
import pytest

from ecg_analysis import EcgError
from ecg_analysis import demo as demo_module
from ecg_analysis.cli import main
from ecg_analysis.demo import METADATA_COLUMNS, run_demo
from ecg_analysis.sources import PtbXl
from ecg_analysis.waves import measure


def snapshot(folder):
    return {path.relative_to(folder).as_posix(): (path.read_bytes(), path.stat().st_mtime_ns)
            for path in folder.rglob("*") if path.is_file()}


@pytest.fixture
def old_demo(demo, tmp_path):
    return shutil.copytree(demo, tmp_path / "ecg-demo")


def test_the_data_have_the_layout_of_ptb_xl(demo, real):
    with open(demo / "data" / "ptb-xl" / "ptbxl_database.csv", newline="", encoding="utf-8") as handle:
        header = next(csv.reader(handle))
    with open(real.root / "ptbxl_database.csv", newline="", encoding="utf-8") as handle:
        assert header == next(csv.reader(handle)) == list(METADATA_COLUMNS)
    names = {path.name.replace("90001", "00001") for path in demo.rglob("90001_*")}
    assert names == {path.name for part in (real.root, real.boundaries) for path in part.rglob("00001_*")}


def test_the_data_cannot_be_taken_for_real_records(demo):
    source = PtbXl(demo / "data" / "ptb-xl", demo / "data" / "ptb-xl-plus")
    assert source.synthetic
    assert min(int(info.record_id) for info in source.records) == 90001  # PTB-XL ends at 21837


def test_every_split_is_there_and_one_patient_has_three_records(demo):
    records = PtbXl(demo / "data" / "ptb-xl").records
    patients = [info.patient_id for info in records]
    assert (len(patients), len(set(patients)), max(map(patients.count, patients))) == (26, 24, 3)
    assert {split: len({info.patient_id for info in records if info.split == split})
            for split in ("train", "validation", "test")} == {"train": 12, "validation": 6, "test": 6}


@pytest.mark.parametrize("per_lead", (False, True))
def test_the_boundaries_fit_the_signals(demo, per_lead):
    """The highest point of the QRS and of the T wave lie well inside their boundaries."""
    source = PtbXl(demo / "data" / "ptb-xl", demo / "data" / "ptb-xl-plus", per_lead=per_lead)
    recording = source.read(source.records[0], ["II"])
    beats = measure(recording.signal, 500, recording.lead, recording.points)
    good = np.flatnonzero(beats["problem"] == "")
    assert len(good) >= 8
    for row in good:
        for start, stop in (("qrs_onset", "qrs_offset"), ("t_onset", "t_offset")):
            first, last = int(beats[start][row]), int(beats[stop][row])
            wave = recording.signal[first:last + 1, 0] - beats["baseline_mv"][row]
            assert 0.3 < np.abs(wave).argmax() / len(wave) < 0.7


def stop(*_):
    raise KeyboardInterrupt


def test_an_untouched_demo_is_replaced_and_gives_the_same_numbers(old_demo, monkeypatch):
    before = snapshot(old_demo)
    with monkeypatch.context() as patch:
        patch.setattr(demo_module, "analyze", stop)
        assert main(["demo", "--out", str(old_demo)]) == 130
    assert not (old_demo / "report" / "report.md").exists()
    # A demo that broke off half way is no obstacle either.
    assert main(["demo", "--out", str(old_demo)]) == 0
    after = snapshot(old_demo)
    assert set(before) == set(after)
    for name in ("report/tables/statistics.csv", "beats-run1.csv", "data/ptb-xl/records500/90000/90001_hr.dat"):
        assert before[name][0] == after[name][0]


def test_foreign_files_are_not_read(old_demo, monkeypatch):
    """A folder given by mistake can hold films. Reading them would take minutes."""
    for number in range(9):
        (old_demo / f"film {number}.mkv").write_bytes(b"0")
    read, digest = [], demo_module._digest
    monkeypatch.setattr(demo_module, "_digest", lambda path: read.append(path.name) or digest(path))
    with pytest.raises(EcgError, match=r"film \d.mkv.* and more\. Nothing was changed"):
        run_demo(old_demo)
    assert not any(name.startswith("film") for name in read)


class TestNothingOfTheUserIsTouched:
    def refused(self, folder):
        before = snapshot(folder)
        with pytest.raises(EcgError, match="Nothing was changed"):
            run_demo(folder)
        assert snapshot(folder) == before

    def test_a_folder_with_other_files(self, tmp_path):
        (tmp_path / "ptb-xl").mkdir()
        (tmp_path / "ptb-xl" / "ptbxl_database.csv").write_text("my real data")
        self.refused(tmp_path)

    def test_a_file_added_to_an_old_demo(self, old_demo):
        (old_demo / "report" / "my notes.txt").write_text("mine")
        self.refused(old_demo)

    def test_a_file_of_an_old_demo_that_was_changed(self, old_demo):
        with open(old_demo / "report" / "report.md", "a", encoding="utf-8") as handle:
            handle.write("My remarks.")
        self.refused(old_demo)

    @pytest.mark.parametrize("manifest", ("", "[1, 2]", "{}", "null", "not json"))
    def test_an_old_demo_with_a_broken_list_of_files(self, old_demo, manifest):
        (old_demo / "demo-files.json").write_text(manifest)
        self.refused(old_demo)

    def test_a_list_of_files_does_not_reach_outside(self, tmp_path, monkeypatch):
        folder = tmp_path / "ecg-demo"
        folder.mkdir()
        (tmp_path / "mine.txt").write_text("mine")
        digest = hashlib.sha256(b"mine").hexdigest()
        (folder / "demo-files.json").write_text(json.dumps({"../mine.txt": digest}))
        monkeypatch.setattr(demo_module, "make_data", stop)
        with pytest.raises(KeyboardInterrupt):
            run_demo(folder)
        assert (tmp_path / "mine.txt").read_text() == "mine"

    def test_a_file_in_the_place_of_the_folder(self, tmp_path):
        (tmp_path / "ecg-demo").write_text("mine")
        with pytest.raises(EcgError, match="is a file"):
            run_demo(tmp_path / "ecg-demo")
        assert (tmp_path / "ecg-demo").read_text() == "mine"

    if os.name != "nt":  # Windows needs special rights to make a link

        def test_a_link_to_other_data(self, old_demo, tmp_path):
            real = tmp_path / "real"
            shutil.copytree(old_demo / "data", real)
            shutil.rmtree(old_demo / "data")
            (old_demo / "data").symlink_to(real, target_is_directory=True)
            before = snapshot(real)
            with pytest.raises(EcgError, match="Nothing was changed"):
                run_demo(old_demo)
            assert snapshot(real) == before
