import csv
import math
import re
import shutil
import sqlite3
from contextlib import closing

import numpy as np
import pytest
from conftest import DATA

from ecg_analysis import EcgError
from ecg_analysis.analysis import analyze
from ecg_analysis.report import _free_name, _number, write_report
from ecg_analysis.sources import LEADS, CsvFolder, PtbXl
from ecg_analysis.waves import PROBLEMS


def facts(text):
    """The two-column table at the top of a report."""
    return dict(re.findall(r"^\| ([^|]+) \| ([^|]+) \|$", text.split("\n## ")[0], re.MULTILINE))


def number(text):
    return int(text.replace(",", ""))


def pictures(path):
    return re.findall(r"!\[[^\]]*\]\(([^)]+)\)", path.read_text(encoding="utf-8"))


class TestDemoReport:
    @pytest.fixture
    def path(self, demo):
        return demo / "report" / "report.md"

    @pytest.fixture
    def text(self, path):
        return path.read_text(encoding="utf-8")

    @pytest.fixture
    def rows(self, demo):
        with open(demo / "report" / "tables" / "statistics.csv", newline="", encoding="utf-8") as handle:
            return list(csv.DictReader(handle))

    def test_every_picture_exists(self, path):
        linked = pictures(path)
        assert len(linked) == 6
        for name in linked:
            assert (path.parent / name).read_bytes().startswith(b"\x89PNG")

    def test_it_says_that_the_data_are_made_up(self, text):
        assert "**The demo made up these signals." in text
        assert "boundaries. The demo made them together with the signals." in text and "ECGdeli" not in text

    def test_the_beats_add_up(self, demo, text):
        with closing(sqlite3.connect(demo / "ecg_analysis.db")) as conn:
            stored = dict(conn.execute("SELECT problem, COUNT(*) FROM beats GROUP BY problem"))
        top = facts(text)
        assert number(top["Beats"]) == sum(stored.values())
        assert number(top["Beats measured"]) == stored.pop("")
        assert number(top["Beats rejected"]) == sum(stored.values()) > 0
        listed = dict(re.findall(r"^\| ([^|]+) \| ([\d,]+) \| [\d.]+% \|$", text, re.MULTILINE))
        assert {name: number(count) for name, count in listed.items()} == {
            PROBLEMS[code]: count for code, count in stored.items()}

    def test_the_table_and_the_text_agree(self, text, rows):
        assert len(rows) == 36
        sections = dict(re.findall(r"### (\w+: ratio)\n\n((?:\|.*\n)+)", text))
        shown = [line.strip("| ").split(" | ") for split in ("Train", "Validation", "Test")
                 for line in sections[f"{split}: ratio"].splitlines()[2:]]
        assert [cells[0] for cells in shown] == list(LEADS) * 3
        for cells, row in zip(shown, rows):
            assert cells[1:4] == [row[f"ratio_{name}"] for name in ("patients", "records", "beats")]
            for cell, name in zip(cells[4:6], ("ratio_median", "ratio_mean")):
                value, low, high = (row[name + end] for end in ("", "_low", "_high"))
                assert bool(low) == bool(high) == (int(row["ratio_patients"]) >= 5)
                numbers = [float(text) for text in (value, low, high) if text]
                assert [float(text) for text in re.findall(r"-?\d+\.\d\d", cell)] == [
                    pytest.approx(expected, abs=0.0051) for expected in numbers]
            assert cells[6:] == [row["ratio_undefined"], row["beats_rejected"]]

    def test_nothing_is_left_unformatted(self, text):
        assert not re.search(r"\bnan\b|None|\{|np\.", text)


def test_one_patient_gives_numbers_without_an_interval(real, tmp_path):
    analyze(real, tmp_path / "ecg.db", tmp_path)
    path = write_report(tmp_path / "ecg.db", tmp_path / "report")
    text = path.read_text(encoding="utf-8")
    top = facts(text)
    assert (top["Records measured"], top["Patients"], top["Beats"], top["Beats rejected"]) == ("1", "1", "132", "12")
    assert re.search(r"^\| II \| 1 \| 1 \| 10 \| -?\d+\.\d\d \| -?\d+\.\d\d \| 0 \| 1 \|$", text, re.MULTILINE)
    assert ", one set for all leads" in top["Boundaries"]
    assert "boundaries. They come from the program ECGdeli, not from a person." in text
    assert top["Database"] == f"`{tmp_path / 'ecg.db'}`"
    assert "made up" not in text
    assert pictures(path)[-1] == "figures/beat-1.png"


def test_the_default_folder_carries_the_number_of_the_run(real, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    analyze(real, "data/ecg_analysis.db")
    analyze(real, "data/ecg_analysis.db", leads=["II", "V5"])
    assert write_report("data/ecg_analysis.db").as_posix() == "reports/run2/report.md"
    assert write_report("data/ecg_analysis.db", run_id=1).as_posix() == "reports/run1/report.md"
    assert "| Chosen leads | II, V5 |" in (tmp_path / "reports/run2/report.md").read_text(encoding="utf-8")
    with pytest.raises(EcgError, match="holds no run 7. It holds: 1, 2."):
        write_report("data/ecg_analysis.db", run_id=7)


def test_records_can_be_chosen_for_the_pictures(demo, tmp_path):
    path = write_report(demo / "ecg_analysis.db", tmp_path / "report", show=["90007", "90002", "90007"])
    assert pictures(path)[3:] == ["figures/beat-90007.png", "figures/beat-90002.png"]
    with pytest.raises(EcgError, match="did not measure a record 5"):
        write_report(demo / "ecg_analysis.db", tmp_path / "other", show=["5"])
    assert not (tmp_path / "other").exists()


def test_the_report_still_works_when_the_signals_are_gone(tmp_path):
    shutil.copytree(DATA, tmp_path / "data")
    source = PtbXl(tmp_path / "data" / "ptb-xl", tmp_path / "data" / "ptb-xl-plus")
    analyze(source, tmp_path / "ecg.db", tmp_path)
    shutil.rmtree(tmp_path / "data")
    path = write_report(tmp_path / "ecg.db", tmp_path / "report")
    text = path.read_text(encoding="utf-8")
    assert "| Record without a picture | Reason |\n| --- | --- |\n| 1 | There is no ptbxl_database.csv in " in text
    assert "| II | 1 | 1 | 10 |" in text and len(pictures(path)) == 3


# A beat of 100 ms and 1 mV, with a T wave of 200 ms and 0.3 mV. The second lead is upside down.
BEAT = np.interp(np.arange(600), [150, 175, 200, 250, 300, 350], [0, 1, 0, 0, 0.3, 0])
TWO_LEADS = np.column_stack([BEAT, -BEAT])
CHANGED = "The signal has changed since the analysis, so run ecg-analysis analyze again"


class TestOwnCsvFiles:
    def analyzed(self, tmp_path, delineations, metadata='a,p1,train,500,"I,II"\n', **signals):
        folder = tmp_path / "own"
        (folder / "signals").mkdir(parents=True)
        for name, signal in {"a": BEAT, "b": BEAT, **signals}.items():
            np.savetxt(folder / "signals" / f"{name}.csv", np.column_stack([signal, -signal]), delimiter=",")
        (folder / "metadata.csv").write_text("record_id,patient_id,split,fs,leads\n" + metadata, encoding="utf-8")
        (folder / "delineations.csv").write_text(
            "record_id,beat_index,p_end,q_onset,s_offset,t_onset,t_offset\n" + delineations, encoding="utf-8")
        analyze(CsvFolder(folder), tmp_path / "ecg.db", tmp_path)
        return self.report(tmp_path)

    def report(self, tmp_path, **choice):
        return write_report(tmp_path / "ecg.db", tmp_path / "report", **choice).read_text(encoding="utf-8")

    def test_a_single_beat_in_two_leads(self, tmp_path):
        text = self.analyzed(tmp_path, "a,0,100,150,200,250,350\n")
        # QRS: half of 100 ms times 1 mV. T: half of 200 ms times 0.3 mV.
        assert "| I | 1 | 1 | 1 | 0 | 0.0 | 50.0 | 30.0 | 0.60 |" in text
        # Upside down the QRS is all Q wave, so T + Q is -30 - 50 and the ratio 1.6.
        assert "| II | 1 | 1 | 1 | 1.60 | 1.60 | 0 | 0 |" in text
        assert "No beat was rejected." in text
        assert "ECGdeli" not in text  # these boundaries are the user's own

    def test_no_beat_can_be_measured(self, tmp_path):
        text = self.analyzed(tmp_path, "a,0,100,150,200,,\na,1,,,,,\n")
        assert "No beat could be measured." in text
        assert "| T onset or offset is missing | 2 | 50.0% |" in text
        assert "| QRS onset or offset is missing | 2 | 50.0% |" in text
        assert not re.search(r"\bnan\b", text)

    def test_a_split_without_any_t_wave(self, tmp_path):
        text = self.analyzed(tmp_path, "a,0,100,150,200,250,350\nb,0,100,150,200,,\n",
                             'a,p1,train,500,"I,II"\nb,p2,test,500,"I,II"\n')
        assert "### Test: ratio" in text
        assert "| I | 0 | 0 | 0 | none | none | 0 | 1 |" in text

    def test_records_that_cannot_be_read_are_listed_with_their_reason(self, tmp_path):
        beat = "0,100,150,200,250,350\n"
        text = self.analyzed(
            tmp_path, f"a,{beat}b,{beat}d,{beat}",
            'a,p1,train,500,"II,I"\n' + "".join(f'{name},p2,test,500,"I,II,V1"\n' for name in "bcd"))
        top = facts(text)
        assert (top["Records measured"], top["Records that could not be read"]) == ("1", "3")
        assert "| b | Columns in the signal: 2. Leads in metadata.csv: 3 (I, II, V1) |" in text
        assert "| c | There are no beat boundaries for the chosen leads |" in text
        assert "| d | d.csv is missing |" in text

    def test_two_ids_that_look_alike_get_a_picture_each(self, tmp_path):
        beat = "0,100,150,200,250,350\n"
        self.analyzed(tmp_path, f"Müller,{beat}Möller,{beat}",
                      'Müller,p1,train,500,"I,II"\nMöller,p2,train,500,"I,II"\n', Müller=BEAT, Möller=-2 * BEAT)
        self.report(tmp_path, show=["Müller", "Möller"])
        one, other = (tmp_path / "report" / name for name in pictures(tmp_path / "report" / "report.md")[3:])
        assert one.read_bytes() != other.read_bytes()

    def test_a_lead_name_may_hold_a_space(self, tmp_path):
        text = self.analyzed(tmp_path, "a,0,100,150,200,250,350\n", 'a,p1,train,500,"Lead I, Lead II"\n')
        assert "| Lead I | 1 | 1 | 1 | 0 | 0.0 | 50.0 | 30.0 | 0.60 |" in text
        assert "](figures/beat-a.png)" in text and "without a picture" not in text

    @pytest.mark.parametrize("signal, listed, reason", (
        (TWO_LEADS[:320], 'a,p1,train,500,"I,II"\n', CHANGED),
        (np.tile(TWO_LEADS, (2, 1)), 'a,p1,train,500,"I,II"\n', CHANGED),
        (TWO_LEADS * 1.1, 'a,p1,train,500,"I,II"\n', CHANGED),
        (TWO_LEADS, 'a,p1,train,500,"II,I"\n', CHANGED),
        (TWO_LEADS, 'a,p1,train,500,"I,V1"\n', "metadata.csv names no lead II"),
        (TWO_LEADS, "", "The metadata no longer lists this record"),
    ), ids=("shorter", "longer", "higher", "leads in another order", "other leads", "not listed"))
    def test_a_record_that_changed_after_the_analysis_has_no_picture(self, tmp_path, signal, listed, reason):
        """The report keeps its numbers and the pictures of the other records."""
        other = 'b,p2,test,500,"I,II"\n'
        before = self.analyzed(tmp_path, "a,0,100,150,200,250,350\nb,0,100,150,200,250,350\n",
                               'a,p1,train,500,"I,II"\n' + other)
        assert before.count("](figures/beat-") == 2 and "without a picture" not in before
        np.savetxt(tmp_path / "own" / "signals" / "a.csv", signal, delimiter=",")
        (tmp_path / "own" / "metadata.csv").write_text("record_id,patient_id,split,fs,leads\n" + listed + other)
        after = self.report(tmp_path)
        assert f"| Record without a picture | Reason |\n| --- | --- |\n| a | {reason} |\n" in after
        assert after.count("](figures/beat-") == 1 and "](figures/beat-b.png)" in after
        assert after.split("## Single beats")[0] == before.split("## Single beats")[0]


def test_file_names_of_pictures_differ_even_where_case_does_not_count():
    taken = set()
    assert [_free_name(name, taken) for name in ("Müller", "Möller", "A", "a", "a-2", "../b")] == [
        "beat-M_ller.png", "beat-M_ller-2.png", "beat-A.png", "beat-a-2.png", "beat-a-2-2.png", "beat-.._b.png"]


def test_numbers_look_right():
    assert [_number(value) for value in (1.005, -0.001, math.nan)] == ["1.00", "0.00", "none"]
