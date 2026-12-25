"""What the documents say must be true of the code."""
import csv
import re
import shlex

import numpy as np
import pytest
from conftest import ROOT

from ecg_analysis import cli, stats, waves
from ecg_analysis.sources import read_beats_csv

DOCUMENTS = sorted([ROOT / "README.md", ROOT / "tests" / "data" / "README.md", *(ROOT / "docs").glob("*.md")])
TEXT = {path.name if path.parent != ROOT / "tests" / "data" else "data": path.read_text(encoding="utf-8")
        for path in DOCUMENTS}


def blocks(name, language):
    """The code blocks of a document in one language."""
    return re.findall(rf"^```{language}\n(.*?)^```$", TEXT[name], flags=re.S | re.M)


COMMANDS = [line for name in TEXT for block in blocks(name, "bash") for line in block.splitlines()]
INLINE = [line for text in TEXT.values() for line in re.findall(r"`(ecg-analysis [^`\n]+)`", text)]


def section(title):
    """The part of the definitions under one heading."""
    return re.search(rf"^## {title}\n(.*?)(?=^## |\Z)", TEXT["definitions.md"], flags=re.S | re.M)[1]


def test_every_reason_for_a_rejection_is_explained():
    rows = re.findall(r"^\| `(\w+)` \| (.+) \|$", section("Rejected beats"), flags=re.M)
    assert dict(rows) == waves.PROBLEMS and len(rows) == len(waves.PROBLEMS)


def test_every_column_of_the_results_is_explained(demo):
    with open(demo / "beats-run1.csv", newline="", encoding="utf-8") as handle:
        columns = next(csv.reader(handle))
    cells = re.findall(r"^\| (`.+?) \|", section("Columns of the results"), flags=re.M)
    assert sorted(re.findall(r"`(\w+)`", " ".join(cells))) == sorted(columns)


@pytest.mark.parametrize("words", (
    "PR segment, from the end of the P wave to QRS onset. It is used if the segment lasts "
    f"{waves.PR_SEGMENT_MS[0]:g} to {waves.PR_SEGMENT_MS[1]:g} ms",
    f"the median of the last {waves.PRE_QRS_MS:g} ms before QRS onset",
    f"differ by more than {waves.LEVEL_MV:g} mV",
    f"first rises {waves.WAVE_MV:g} mV above the baseline",
    f"A dip of at least {waves.WAVE_MV:g} mV",
    f"between -{waves.MIN_NET_SHARE:.0%} and {waves.MIN_NET_SHARE:.0%} of the absolute QRS area",
    f"draws the patients {stats.RESAMPLES:,} times",
    f"With fewer than {stats.MIN_PATIENTS} patients there is no interval",
))
def test_the_definitions_give_the_numbers_of_the_code(words):
    assert words in TEXT["definitions.md"]


@pytest.mark.parametrize("line", sorted(
    {line for line in COMMANDS + INLINE if line.startswith("ecg-analysis ") and "--help" not in line}))
def test_the_program_understands_every_documented_command(line):
    assert callable(cli._parser().parse_args(shlex.split(line)[1:]).run)


def test_every_documented_file_exists():
    scripts = re.findall(r"(?:python|bash) (scripts/\S+)", "\n".join(COMMANDS))
    assert set(scripts) == {f"scripts/{path.name}" for path in (ROOT / "scripts").iterdir()}
    for path in DOCUMENTS:
        links = re.findall(r"\]\(([^)]+)\)", path.read_text(encoding="utf-8"))
        assert all((path.parent / link).is_file() for link in links if not link.startswith("https://"))


def test_the_readme_example_of_own_recordings_works(tmp_path, monkeypatch, capsys):
    metadata, delineations = blocks("README.md", "csv")[:2]
    folder = tmp_path / "my-data"
    (folder / "signals").mkdir(parents=True)
    (folder / "metadata.csv").write_text(metadata, encoding="utf-8")
    (folder / "delineations.csv").write_text(delineations, encoding="utf-8")
    np.savetxt(folder / "signals" / "a.csv", np.zeros((500, 2)), delimiter=",")
    monkeypatch.chdir(tmp_path)
    assert cli.main(["analyze", "--csv-folder", "my-data"]) == 0
    assert "Beats, counted once per lead: 2, of which rejected: 0" in capsys.readouterr().out


def test_the_readme_example_of_boundaries_can_be_read(tmp_path):
    table = tmp_path / "beat_annotations.csv"
    table.write_text(blocks("README.md", "csv")[2], encoding="utf-8")
    (row,) = read_beats_csv(table)["30"]
    assert row[:2] == ("II", 1) and sum(np.isnan(row[2])) == 2  # no end of the P wave or of the Q wave
