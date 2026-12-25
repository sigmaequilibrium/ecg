import io
import itertools
import math

import numpy as np
import pytest
from matplotlib.colors import to_hex

from ecg_analysis import plots
from ecg_analysis.sources import LEADS, SPLITS
from ecg_analysis.stats import by_patient, summarize
from ecg_analysis.waves import POINTS, measure

NOTE = "Signals made up by the demo, not real hearts."


def make_beats(cells, patients=6, seed=1):
    """Random beats for each (split, lead) in cells, three beats per patient."""
    rng = np.random.default_rng(seed)
    rows = [(split, lead, f"{split}{i}") for split, lead in cells for i in range(patients) for _ in range(3)]
    split, lead, patient = (np.array(column) for column in zip(*rows))
    q, qrs, t = (rng.normal(centre, 5, len(rows)) for centre in (-3, 20, 15))
    return {
        "split": split, "lead": lead, "patient_id": patient, "record_id": patient,
        "problem": np.full(len(rows), ""), "q_wave": np.full(len(rows), "derived"),
        "ratio_undefined": np.zeros(len(rows), bool), "area_q": q, "area_qrs": qrs, "area_t": t,
        "area_t_plus_q": t + q, "ratio_tq_qrs": (t + q) / qrs, "ratio_tq_qrs_abs": np.abs((t + q) / qrs),
    }


def reject(beats, rows):
    """Mark beats as rejected, the way a beat without a T wave is stored."""
    beats["problem"] = np.where(rows, "t_missing", beats["problem"])
    for name in ("area_t", "area_t_plus_q", "ratio_tq_qrs", "ratio_tq_qrs_abs"):
        beats[name] = np.where(rows, math.nan, beats[name])
    return beats


def lead_missing_from_a_split():
    return make_beats([(split, lead) for split, lead in itertools.product(SPLITS, LEADS)
                       if (split, lead) not in (("test", "V2"), ("validation", "I"))])


def split_without_any_t_wave():
    beats = make_beats(itertools.product(SPLITS, LEADS))
    return reject(beats, beats["split"] == "test")


def some_beats_without_a_t_wave():
    beats = make_beats(itertools.product(SPLITS, LEADS))
    return reject(beats, np.arange(len(beats["split"])) % 4 == 0)


def a_single_beat():
    beats = make_beats([("train", "II")], patients=1)
    return {name: column[:1] for name, column in beats.items()}


def a_ratio_that_is_never_defined():
    beats = make_beats(itertools.product(SPLITS, ("V3", "V4")))
    v3 = beats["lead"] == "V3"
    beats["ratio_tq_qrs"][v3], beats["ratio_undefined"][v3] = math.nan, True
    return beats


def own_lead_names():
    return make_beats([("train", "MLII"), ("test", "Synthesised lead X"), ("test", "V1")])


AWKWARD = (lead_missing_from_a_split, split_without_any_t_wave, some_beats_without_a_t_wave,
           a_single_beat, a_ratio_that_is_never_defined, own_lead_names)


def overlaps(one, other):
    """Whether two boxes share an area. Boxes that only touch do not count."""
    return (min(one.x1, other.x1) - max(one.x0, other.x0) > 0.5
            and min(one.y1, other.y1) - max(one.y0, other.y0) > 0.5)


def check_layout(figure, splits):
    """Draw the figure. The legend must name the splits and cover nothing."""
    figure.savefig(io.BytesIO())
    (legend,) = figure.legends
    texts = [text.get_text() for text in legend.get_texts()]
    assert [text for text in texts if text in SPLITS] == [split for split in SPLITS if split in splits]
    boxes = [legend.get_window_extent()]
    boxes += [text.get_window_extent() for text in (figure._suptitle, figure._supxlabel) if text]
    boxes += [ax.get_tightbbox() for ax in figure.axes if ax.get_visible()]
    for one, other in itertools.combinations(boxes, 2):
        assert not overlaps(one, other)
    page = figure.bbox
    assert all(box.x0 >= -1 and box.y0 >= -1 and box.x1 <= page.x1 + 1 and box.y1 <= page.y1 + 1 for box in boxes)
    return texts


def panels_of(figure):
    """The panels by lead. They stand like the leads on a paper ECG: down first, then across."""
    panels = {ax.get_title(loc="left"): ax for ax in figure.axes}
    by_column = sorted(panels, key=lambda lead: (panels[lead].get_subplotspec().colspan.start,
                                                 panels[lead].get_subplotspec().rowspan.start))
    assert by_column == list(LEADS)
    return panels


@pytest.mark.parametrize("case", AWKWARD)
def test_the_charts_survive_and_have_a_clear_legend(case):
    beats = case()
    patients = by_patient(beats)
    splits = set(patients["split"].tolist())
    check_layout(plots.ratio_by_lead(summarize(beats, patients), NOTE), splits)
    check_layout(plots.distributions(patients, NOTE), splits)
    assert "T + Q = QRS" in check_layout(plots.tq_against_qrs(patients, NOTE), splits)


def test_a_split_without_a_t_wave_is_not_in_the_legend():
    """The key names what the chart shows, and nothing else."""
    patients = by_patient(split_without_any_t_wave())
    assert set(patients["split"].tolist()) == {"train", "validation"}


def test_the_ratio_chart_shows_the_numbers_of_the_table():
    beats = lead_missing_from_a_split()
    rows = summarize(beats, by_patient(beats))
    ax = plots.ratio_by_lead(rows).axes[0]
    dots = {(round(line.get_xdata()[0], 2), to_hex(line.get_color())): line.get_ydata()[0]
            for line in ax.lines if line.get_marker() == "o"}
    assert len(dots) == len(rows) == 34
    leads = [label.get_text() for label in ax.get_xticklabels()]
    assert leads == list(LEADS)
    for row in rows:
        place = leads.index(row["lead"]) + plots.SPLIT_SHIFT[row["split"]]
        assert dots[round(place, 2), plots.SPLIT_COLORS[row["split"]]] == row["ratio_median"]
    ends = sorted(tuple(segment[:, 1]) for group in ax.collections for segment in group.get_segments())
    assert ends == sorted((row["ratio_median_low"], row["ratio_median_high"]) for row in rows)


def test_a_lead_keeps_its_place_when_a_split_lacks_it():
    beats = make_beats([("train", "I"), ("train", "V2"), ("test", "V2")])
    figure = plots.distributions(by_patient(beats))
    assert [label.get_text() for label in figure.axes[-1].get_xticklabels()] == ["I", "V2"]
    boxes = {(round(group.get_segments()[0][0, 0], 2), to_hex(group.get_color()[0]))
             for group in figure.axes[1].collections}
    train, test = plots.SPLIT_COLORS["train"], plots.SPLIT_COLORS["test"]
    assert boxes == {(-0.25, train), (0.75, train), (1.25, test)}


def test_the_dot_chart_shows_every_patient_in_its_panel():
    beats = lead_missing_from_a_split()
    patients = by_patient(beats)
    panels = panels_of(plots.tq_against_qrs(patients))
    for lead, ax in panels.items():
        own = patients["lead"] == lead
        dots = ax.collections[0].get_offsets()
        expected = np.column_stack([patients["area_qrs"][own], patients["area_t_plus_q"][own]])
        assert sorted(map(tuple, dots.tolist())) == sorted(map(tuple, expected.tolist()))


def test_nothing_to_draw():
    nothing = {name: column[:0] for name, column in by_patient(a_single_beat()).items()}
    for figure in (plots.ratio_by_lead([]), plots.distributions(nothing), plots.tq_against_qrs(nothing)):
        figure.savefig(io.BytesIO())


class TestOneBeat:
    """The picture of a beat must show what was really measured."""

    FS = 500

    def beat(self, leads=("II",), signal=None, **changed):
        marks = {"p_offset": 100, "qrs_onset": 150, "q_offset": math.nan,
                 "qrs_offset": 200, "t_onset": 250, "t_offset": 350, **changed}
        if signal is None:
            at = np.arange(500)
            signal = 0.1 + np.interp(at, [150, 160, 170, 180, 200, 250, 300, 350], [0, -0.2, 0, 1, 0, 0, 0.3, 0])
        signal = np.column_stack([signal] * len(leads))
        points = {name: np.full(len(leads), float(marks[name])) for name in POINTS}
        lead = np.arange(len(leads))
        beats = measure(signal, self.FS, lead, points)
        beats["lead"], beats["beat_index"] = np.array(leads), np.zeros(len(leads), int)
        return signal, beats

    def draw(self, *beat, leads=("II",), note=""):
        figure = plots.one_beat(beat[0], self.FS, leads, beat[1], "Record 1, beat 0, train split", note)
        texts = check_layout(figure, ())
        return figure, texts

    def shaded(self, ax):
        """The span in ms of every shaded area, by colour."""
        spans = {}
        for area in ax.collections:
            x = area.get_paths()[0].vertices[:, 0]
            spans[to_hex(area.get_facecolor()[0])] = (x.min(), x.max())
        return spans

    def test_boundaries_baseline_and_areas_are_where_they_were_measured(self):
        figure, texts = self.draw(*self.beat())
        ax = figure.axes[0]
        spans = self.shaded(ax)
        assert spans[plots.WAVE_COLORS["q"]] == (0, 40)
        assert spans[plots.WAVE_COLORS["qrs"]] == (40, 100)
        assert spans[plots.WAVE_COLORS["t"]] == (200, 400)
        upright = sorted(line.get_xdata()[0] for line in ax.lines if len(set(line.get_xdata())) == 1)
        assert upright == [-100, 0, 100, 200, 400]
        (bar,) = [line for line in ax.lines if line.get_linewidth() == 3]
        assert list(bar.get_xdata()) == [-100, 0]  # the whole PR segment
        assert bar.get_ydata()[0] == pytest.approx(0.1)
        assert {"T wave", "QRS complex", "Baseline", "Boundaries"} < set(texts)
        assert "ratio" in ax.texts[0].get_text()

    def test_the_fallback_baseline_is_drawn_where_it_was_measured(self):
        figure, _ = self.draw(*self.beat(p_offset=math.nan))
        (bar,) = [line for line in figure.axes[0].lines if line.get_linewidth() == 3]
        assert list(bar.get_xdata()) == [-20, 0]

    def test_a_beat_without_a_t_wave(self):
        figure, _ = self.draw(*self.beat(t_onset=math.nan, t_offset=math.nan))
        ax = figure.axes[0]
        assert plots.WAVE_COLORS["t"] not in self.shaded(ax)
        assert "T onset or offset is missing" in ax.texts[0].get_text()

    @pytest.mark.parametrize("changed", (
        {"qrs_onset": math.nan}, {"qrs_offset": 140}, {"qrs_onset": 5, "qrs_offset": 60},
        {"t_onset": 450, "t_offset": 600}, dict.fromkeys(("p_offset", "qrs_onset", "qrs_offset", "t_onset",
                                                          "t_offset"), math.nan),
        {"qrs_onset": 700, "qrs_offset": 750, "t_onset": 800, "t_offset": 900, "p_offset": 690},
    ))
    def test_rejected_beats_can_be_drawn(self, changed):
        figure, _ = self.draw(*self.beat(**changed))
        assert figure.axes[0].texts[0].get_text()

    def test_twelve_leads_and_a_note_fit_on_the_page(self):
        figure, _ = self.draw(*self.beat(LEADS), leads=LEADS, note=NOTE)
        panels_of(figure)
        assert figure.legends[0].get_title().get_text() == NOTE

    def test_a_lead_without_boundaries_stays_empty(self):
        signal, beats = self.beat(("I", "II"))
        beats = {name: column[:1] for name, column in beats.items()}
        figure, _ = self.draw(signal, beats, leads=("I", "II"))
        assert figure.axes[1].texts[0].get_text() == "no boundaries"
        assert not figure.axes[1].lines

    def test_missing_samples(self):
        signal, _ = self.beat()
        signal = signal[:, 0].copy()
        signal[170:175] = math.nan
        figure, _ = self.draw(*self.beat(signal=signal))
        assert "Samples are missing" in figure.axes[0].texts[0].get_text()
