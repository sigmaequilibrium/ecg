import math
from statistics import median

import numpy as np
import pytest

from ecg_analysis.waves import AREAS, POINTS, PROBLEMS, QRS_PROBLEMS, T_PROBLEMS, measure

RATES = (100, 250, 360, 500, 1000)
MARKS = {"p_offset": 200, "qrs_onset": 300, "qrs_offset": 400, "t_onset": 500, "t_offset": 700}


def draw(fs, *waves, length=1200, level=0.0):
    """A signal of half sines, each given as (start in ms, stop in ms, height in mV)."""
    time = np.arange(round(length * fs / 1000)) * 1000 / fs
    signal = np.full(len(time), float(level))
    for start, stop, height in waves:
        inside = (time >= start) & (time <= stop)
        signal[inside] += height * np.sin(np.pi * (time[inside] - start) / (stop - start))
    return signal


def points(fs=1000, **marks):
    """One beat, with its marks in ms."""
    marks = {**MARKS, **marks}
    return {name: np.array([marks.get(name, math.nan)]) * fs / 1000 for name in POINTS}


def one(signal, marks=None, fs=1000):
    """Measure one beat in one lead and return its values."""
    result = measure(np.asarray(signal)[:, None], fs, np.array([0]), marks or points(fs))
    return {name: column[0].item() for name, column in result.items()}


def half_sine(width, height):
    return 2 / math.pi * width * height


@pytest.mark.parametrize("fs", RATES)
def test_half_sine_areas_at_every_sampling_rate(fs):
    beat = one(draw(fs, (300, 400, 1.2), (500, 700, 0.3)), fs=fs)
    assert beat["area_qrs"] == pytest.approx(half_sine(100, 1.2), rel=0.01)
    assert beat["area_t"] == pytest.approx(half_sine(200, 0.3), rel=0.003)
    assert beat["area_qrs_abs"] == pytest.approx(beat["area_qrs"])
    assert beat["ratio_tq_qrs"] == pytest.approx(0.5, rel=0.01)


@pytest.mark.parametrize("fs", RATES)
def test_triangle_areas_are_exact_at_every_sampling_rate(fs):
    # Every rate has a sample at each corner, so the trapezoid rule makes no error.
    time = np.arange(round(1.2 * fs)) * 1000 / fs
    signal = np.interp(time, [300, 400, 500, 600, 800, 1000], [0, 1.0, 0, 0, -0.4, 0])
    beat = one(signal, points(fs, qrs_offset=500, t_onset=600, t_offset=1000), fs)
    assert beat["area_qrs"] == pytest.approx(100)
    assert beat["area_t"] == pytest.approx(-80)
    assert beat["area_t_abs"] == pytest.approx(80)
    assert beat["ratio_tq_qrs"] == pytest.approx(-0.8)
    assert beat["ratio_tq_qrs_abs"] == pytest.approx(0.8)


@pytest.mark.parametrize("level", (-2.5, 0.3, 7.0))
def test_a_baseline_shift_changes_no_area(level):
    waves = ((300, 330, -0.2), (330, 400, 1.0), (500, 700, 0.3))
    flat, shifted = one(draw(500, *waves), fs=500), one(draw(500, *waves, level=level), fs=500)
    assert shifted["baseline_mv"] == pytest.approx(level)
    for name in AREAS:
        assert shifted[name] == pytest.approx(flat[name], abs=1e-9)


def test_an_inverted_lead_turns_the_signs_but_not_the_ratio():
    signal = draw(1000, (300, 400, 1.0), (500, 700, 0.3))
    up, down = one(signal), one(-signal)
    assert up["q_wave"] == "none"
    assert down["area_t"] == pytest.approx(-up["area_t"])
    assert down["area_qrs"] == pytest.approx(-up["area_qrs"])
    assert down["area_t_abs"] == pytest.approx(up["area_t_abs"])
    assert down["area_qrs_abs"] == pytest.approx(up["area_qrs_abs"])
    # Upside down, the R wave is a QS wave: the Q wave takes up the whole QRS.
    assert down["area_q"] == pytest.approx(down["area_qrs"])


def test_the_ratio_is_t_plus_q_over_qrs():
    beat = one(draw(1000, (300, 330, -0.3), (330, 400, 1.0), (500, 700, 0.5)))
    q, r, t = half_sine(30, -0.3), half_sine(70, 1.0), half_sine(200, 0.5)
    assert beat["area_q"] == pytest.approx(q, rel=0.01)
    assert beat["area_qrs"] == pytest.approx(q + r, rel=0.01)
    assert beat["area_t_plus_q"] == pytest.approx(t + q, rel=0.01)
    assert beat["ratio_tq_qrs"] == pytest.approx((t + q) / (q + r), rel=0.01)
    assert beat["ratio_tq_qrs_abs"] == pytest.approx((t - q) / (r - q), rel=0.01)


class TestBaseline:
    signal = draw(1000, (300, 400, 1.0), (500, 700, 0.3))
    signal[200:275] = 0.10  # most of the PR segment
    signal[275:301] = 0.02  # the last 25 ms before the QRS

    def test_median_of_the_pr_segment(self):
        beat = one(self.signal)
        assert (beat["baseline_source"], beat["baseline_mv"]) == ("pr_segment", pytest.approx(0.10))

    @pytest.mark.parametrize("p_offset", (math.nan, 281, 300, 340, 90, -5))
    def test_the_fallback_is_used_and_named(self, p_offset):
        beat = one(self.signal, points(p_offset=p_offset))
        assert (beat["baseline_source"], beat["baseline_mv"]) == ("pre_qrs", pytest.approx(0.02))

    @pytest.mark.parametrize("p_offset", (280, 100))
    def test_the_shortest_and_the_longest_pr_segment_count(self, p_offset):
        assert one(self.signal, points(p_offset=p_offset))["baseline_source"] == "pr_segment"

    def test_a_spike_does_not_move_the_median(self):
        signal = draw(1000, (300, 400, 1.0), (500, 700, 0.3))
        signal[220:230] = 5
        assert (one(signal)["baseline_mv"], one(signal)["problem"]) == (0, "")

    @pytest.mark.parametrize("p_offset, length", ((200, 100), (math.nan, 20)))
    def test_a_late_qrs_onset_on_a_steep_slope_is_noticed(self, p_offset, length):
        """Such a baseline lies on the QRS itself and would make every area wrong."""
        ramp = np.interp(np.arange(1200), [300 - length, 300], [0, 1])
        for height, problem in ((0.19, ""), (0.21, "not_level")):  # the halves differ by half of it
            beat = one(height * ramp, points(p_offset=p_offset))
            assert beat["problem"] == problem
            assert {math.isnan(beat[name]) for name in ("area_q", "area_qrs", "area_t")} == {bool(problem)}
            assert (beat["baseline_source"] == "") == (beat["q_wave"] == "") == bool(problem)


class TestQWave:
    def test_ends_where_the_signal_returns_to_the_baseline(self):
        beat = one(draw(1000, (300, 340, -0.25), (340, 400, 1.0), (500, 700, 0.3)))
        assert (beat["q_wave"], beat["q_offset"]) == ("derived", pytest.approx(340, abs=1))
        assert beat["area_q"] == pytest.approx(half_sine(40, -0.25), rel=0.01)
        assert beat["area_q_abs"] == pytest.approx(-beat["area_q"])

    @pytest.mark.parametrize("waves", (
        ((300, 400, 1.0),),  # R only
        ((300, 350, 0.4), (350, 400, -1.0)),  # RS: the dip after the R wave is an S wave
        ((300, 330, -0.03), (330, 400, 1.0)),  # a dip below 0.04 mV is noise
    ))
    def test_no_q_wave_means_area_zero_and_a_flag(self, waves):
        beat = one(draw(1000, *waves, (500, 700, 0.3)))
        assert (beat["q_wave"], beat["area_q"], beat["area_q_abs"]) == ("none", 0, 0)
        assert math.isnan(beat["q_offset"])
        assert beat["area_t_plus_q"] == beat["area_t"]

    def test_a_qs_complex_is_all_q_wave(self):
        beat = one(draw(1000, (300, 400, -1.0), (500, 700, 0.3)))
        assert (beat["q_wave"], beat["q_offset"]) == ("derived", 400)
        assert beat["area_q"] == beat["area_qrs"] < 0

    def test_a_small_wiggle_does_not_end_it(self):
        signal = draw(1000, (300, 320, -0.3), (320, 324, 0.02), (324, 350, -0.3), (350, 400, 1.0))
        beat = one(signal, points(t_onset=math.nan))
        assert beat["q_offset"] == pytest.approx(350, abs=1)

    def test_a_given_end_is_kept(self):
        signal = draw(1000, (300, 340, -0.25), (340, 400, 1.0), (500, 700, 0.3))
        beat = one(signal, points(q_offset=320))
        assert (beat["q_wave"], beat["q_offset"]) == ("given", 320)
        assert beat["area_q"] == pytest.approx(half_sine(40, -0.25) / 2, rel=0.02)
        nothing = one(signal, points(q_offset=300))
        assert (nothing["q_wave"], nothing["area_q"]) == ("none", 0)


# One beat for every reason to reject it. Each has only this one flaw.
REJECTED = {
    "qrs_missing": {"qrs_onset": math.nan},
    "qrs_order": {"qrs_offset": 290},
    "qrs_outside": {"qrs_onset": 1150, "qrs_offset": 1210},
    "qrs_length": {"qrs_offset": 339},
    "no_baseline": {"p_offset": math.nan, "qrs_onset": 19, "qrs_offset": 119},
    "q_outside": {"q_offset": 401},
    "t_missing": {"t_offset": math.nan},
    "t_order": {"t_offset": 499},
    "t_before_qrs_offset": {"t_onset": 399},
    "t_outside": {"t_onset": 1000, "t_offset": 1200},
    "t_length": {"t_offset": 539},
}


class TestRejection:
    signal = draw(1000, (300, 330, -0.2), (330, 400, 1.0), (500, 700, 0.3))

    @pytest.mark.parametrize("problem", REJECTED)
    def test_the_reason_is_stored(self, problem):
        beat = one(self.signal, points(**REJECTED[problem]))
        assert beat["problem"] == problem
        kept = {name for name in AREAS if not math.isnan(beat[name])}
        # A bad T wave costs the T wave and the ratio. The QRS can still be measured.
        q_and_qrs = {"area_q", "area_q_abs", "area_qrs", "area_qrs_abs"}
        assert kept == (q_and_qrs if problem in T_PROBLEMS else set())
        assert beat["ratio_undefined"] is False

    def test_t_wave_that_runs_into_the_next_beat(self):
        marks = points()
        both = {name: np.append(column, column + 390) for name, column in marks.items()}
        problems = measure(draw(1000)[:, None], 1000, np.array([0, 0]), both)["problem"]
        assert problems.tolist() == ["t_next_beat", ""]
        # The same beats in two different leads do not disturb each other.
        problems = measure(np.zeros((1200, 2)), 1000, np.array([0, 1]), both)["problem"]
        assert problems.tolist() == ["", ""]

    @pytest.mark.parametrize("gap, lost", ((250, "all"), (350, "all"), (600, "t")))
    def test_missing_samples(self, gap, lost):
        signal = self.signal.copy()
        signal[gap] = math.nan
        beat = one(signal)
        assert beat["problem"] == "signal_gap"
        assert math.isnan(beat["area_t"]) and math.isnan(beat["ratio_tq_qrs"])
        assert math.isnan(beat["area_qrs"]) == (lost == "all")
        assert beat["baseline_source"] == ("" if lost == "all" else "pr_segment")

    def test_limits_themselves_are_allowed(self):
        assert one(self.signal, points(qrs_offset=340))["problem"] == ""
        assert one(self.signal, points(t_offset=540))["problem"] == ""

    def test_every_problem_has_a_test(self):
        assert set(REJECTED) | {"t_next_beat", "not_level", "signal_gap"} == set(PROBLEMS)


class TestRatioNearZero:
    def beat(self, net):
        """A QRS with 100 mV·ms above and below the baseline together, and this net area."""
        signal = np.interp(
            np.arange(1200), [300, 325, 350, 375, 400, 500, 600, 700],
            [0, (100 + net) / 50, 0, -(100 - net) / 50, 0, 0, 0.3, 0],
        )
        return one(signal)

    @pytest.mark.parametrize("net", (0, 9.9, -9.9))
    def test_undefined_when_the_parts_nearly_cancel(self, net):
        beat = self.beat(net)
        assert beat["area_qrs"] == pytest.approx(net, abs=1e-9)
        assert beat["ratio_undefined"] is True and math.isnan(beat["ratio_tq_qrs"])
        assert beat["problem"] == ""  # the beat itself is fine, and its areas count
        assert beat["ratio_tq_qrs_abs"] == pytest.approx(0.3)

    @pytest.mark.parametrize("net", (10.1, -10.1))
    def test_defined_beyond_that(self, net):
        beat = self.beat(net)
        assert beat["ratio_undefined"] is False
        assert beat["ratio_tq_qrs"] == pytest.approx(30 / net)

    def test_a_flat_line_has_no_ratio(self):
        beat = one(np.zeros(1200))
        assert (beat["area_qrs"], beat["ratio_undefined"]) == (0, True)
        assert math.isnan(beat["ratio_tq_qrs_abs"])


def slow_beat(signal, fs, p_offset, onset, offset, t_onset, t_offset):
    """The definitions once more, one sample at a time. None if the baseline is not level."""
    ms = 1000 / fs

    def area(values):
        return sum((a + b) / 2 * ms for a, b in zip(values, values[1:]))

    pr = (onset - p_offset) * ms if p_offset is not None and p_offset >= 0 else 0
    start = p_offset if 20 <= pr <= 200 else onset - round(20 / ms)
    baseline, middle = median(signal[start:onset + 1]), (start + onset) // 2
    if abs(median(signal[start:middle + 1]) - median(signal[middle:onset + 1])) > 0.1:
        return None
    qrs = [value - baseline for value in signal[onset:offset + 1]]
    t = [value - baseline for value in signal[t_onset:t_offset + 1]]
    q = []
    r_start = next((i for i, value in enumerate(qrs) if value >= 0.04), None)
    if min(qrs[:r_start] or [0]) <= -0.04:
        q = qrs if r_start is None else qrs[:max(i for i in range(r_start) if qrs[i] <= 0) + 1]
    return {
        "baseline_mv": baseline,
        "area_q": area(q), "area_q_abs": area([abs(value) for value in q]),
        "area_qrs": area(qrs), "area_qrs_abs": area([abs(value) for value in qrs]),
        "area_t": area(t), "area_t_abs": area([abs(value) for value in t]),
    }


@pytest.mark.parametrize("fs", (100, 250, 500))
def test_many_beats_at_once_match_a_plain_loop(fs):
    """Random signals, leads and lengths: nothing may leak from one row into another."""
    rng = np.random.default_rng(fs)
    signal = np.cumsum(rng.normal(0, 0.03, (20 * fs, 3)), axis=0)
    ms = 1000 / fs
    beats = []
    for lead in range(3):
        for onset in range(fs, 18 * fs, fs):
            offset = onset + round(rng.uniform(60, 200) / ms)
            t_onset = offset + round(rng.uniform(0, 200) / ms)
            t_offset = t_onset + round(rng.uniform(60, 480) / ms)
            p_offset = None if rng.random() < 0.2 else onset - round(rng.uniform(-20, 260) / ms)
            beats.append((lead, p_offset, onset, offset, t_onset, t_offset))
    order = rng.permutation(len(beats))
    beats = [beats[i] for i in order]
    lead, p_offset, onset, offset, t_onset, t_offset = zip(*beats)
    result = measure(signal, fs, np.array(lead), {
        "p_offset": np.array([math.nan if p is None else p for p in p_offset]),
        "qrs_onset": np.array(onset, float), "q_offset": np.full(len(beats), math.nan),
        "qrs_offset": np.array(offset, float), "t_onset": np.array(t_onset, float),
        "t_offset": np.array(t_offset, float),
    })
    assert {"", "not_level"} == set(result["problem"].tolist())
    assert {"none", "derived", ""} == set(result["q_wave"].tolist())
    for row, (column, *marks) in enumerate(beats):
        expected = slow_beat(signal[:, column].tolist(), fs, *marks)
        assert (result["problem"][row] == "not_level") == (expected is None)
        for name, value in (expected or {}).items():
            assert result[name][row] == pytest.approx(value, abs=1e-9), (name, row)


def test_no_beats_at_all():
    empty = {name: np.array([]) for name in POINTS}
    result = measure(np.zeros((100, 1)), 500, np.array([], int), empty)
    assert all(len(column) == 0 for column in result.values())


def test_qrs_and_t_problems_do_not_overlap():
    assert not set(QRS_PROBLEMS) & set(T_PROBLEMS)
