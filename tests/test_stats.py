import math

import numpy as np
import pytest

from ecg_analysis.stats import by_patient, interval, lead_order, summarize


def table(*rows):
    """Build beats from rows of (split, lead, patient, record, ratio) with simple areas.

    QRS is always 10. A ratio of None means a rejected beat, and NaN an undefined ratio.
    """
    split, lead, patient, record, ratio = zip(*rows)
    good = np.array([value is not None for value in ratio])
    ratio = np.array([math.nan if value is None else value for value in ratio], dtype=float)
    areas = np.where(good, 1.0, math.nan)
    return {
        "split": np.array(split), "lead": np.array(lead), "patient_id": np.array(patient),
        "record_id": np.array(record), "problem": np.where(good, "", "t_missing"),
        "q_wave": np.where(ratio > 1, "derived", "none"), "ratio_undefined": good & np.isnan(ratio),
        "area_q": areas * -1, "area_qrs": areas * 10, "area_t": areas * 5, "area_t_plus_q": areas * 4,
        "ratio_tq_qrs": ratio, "ratio_tq_qrs_abs": np.abs(ratio),
    }


def rows_of(beats):
    return {(row["split"], row["lead"]): row for row in summarize(beats, by_patient(beats))}


def test_every_patient_counts_once():
    """One patient has a hundred beats, and four have one. The median is a patient in the middle."""
    beats = table(*[("train", "II", "a", "1", 9.0)] * 99, ("train", "II", "a", "1", 109.0),
                  *[("train", "II", name, name, value) for name, value in zip("bcde", (1, 2, 3, 4))])
    row = rows_of(beats)["train", "II"]
    assert row["ratio_median"] == 3
    assert row["ratio_mean"] == pytest.approx((10 + 1 + 2 + 3 + 4) / 5)  # 10 is the mean of patient a


def test_two_records_of_one_patient_are_one_patient():
    beats = table(("train", "I", "a", "1", 1), ("train", "I", "a", "1", 2), ("train", "I", "a", "2", 9),
                  ("train", "I", "b", "3", 4))
    patients = by_patient(beats)
    assert patients["patient_id"].tolist() == ["a", "b"]
    assert patients["ratio_tq_qrs"].tolist() == [2, 4]
    assert patients["records"].tolist() == [2, 1] and patients["beats"].tolist() == [3, 1]


def test_the_counts_say_what_each_number_rests_on():
    beats = table(("train", "I", "a", "1", 0.5), ("train", "I", "a", "1", math.nan),
                  ("train", "I", "a", "2", math.nan), ("train", "I", "b", "3", 2.0),
                  ("train", "I", "c", "4", math.nan), ("train", "I", "d", "5", None),
                  ("train", "I", "d", "5", None))
    row = rows_of(beats)["train", "I"]
    assert (row["beats_listed"], row["beats_rejected"], row["ratio_undefined"]) == (7, 2, 3)
    assert (row["patients"], row["records"], row["beats"]) == (3, 4, 5)
    assert (row["ratio_patients"], row["ratio_records"], row["ratio_beats"]) == (2, 2, 2)
    assert row["beats_with_q"] == 1
    assert (row["area_q_median"], row["area_qrs_median"], row["area_t_median"]) == (-1, 10, 5)


def test_a_lead_that_a_split_lacks_gets_no_row():
    rows = rows_of(table(("train", "V2", "a", "1", 1), ("train", "I", "a", "1", 1), ("test", "I", "b", "2", 1)))
    assert list(rows) == [("train", "I"), ("train", "V2"), ("test", "I")]


def test_a_cell_with_only_rejected_beats_keeps_its_counts():
    row = rows_of(table(("test", "I", "a", "1", None), ("train", "I", "b", "2", 1)))["test", "I"]
    assert (row["beats_listed"], row["beats_rejected"], row["beats"], row["patients"]) == (1, 1, 0, 0)
    assert math.isnan(row["ratio_median"]) and math.isnan(row["area_t_median"])


class TestInterval:
    values = np.random.default_rng(3).normal(0.5, 1.0, 40)

    def beats(self, per_patient):
        """40 patients whose beats all look alike, as real beats of one patient nearly do."""
        return table(*[("train", "II", f"p{i}", f"r{i}", value)
                       for i, value in enumerate(self.values) for _ in range(per_patient)])

    def test_many_beats_of_one_patient_do_not_shrink_it(self):
        one, many = (rows_of(self.beats(count))["train", "II"] for count in (1, 200))
        assert many["ratio_beats"] == 200 * one["ratio_beats"]
        for name in ("ratio_median", "ratio_mean", "ratio_abs_median"):
            for end in ("_low", "_high"):
                assert many[name + end] == pytest.approx(one[name + end])
        # Beats as independent draws would give an interval about 14 times too narrow.
        naive = interval(np.repeat(self.values, 200), np.mean, resamples=200)
        assert naive[1] - naive[0] < 0.1 * (many["ratio_mean_high"] - many["ratio_mean_low"])

    def test_it_matches_theory_for_a_mean(self):
        low, high = interval(self.values, np.mean)
        half = 1.96 * self.values.std() / math.sqrt(len(self.values))
        assert low == pytest.approx(self.values.mean() - half, abs=0.03)
        assert high == pytest.approx(self.values.mean() + half, abs=0.03)

    def test_it_is_the_same_every_time_and_needs_five_patients(self):
        assert interval(self.values) == interval(self.values)
        assert not math.isnan(interval(self.values[:5])[0])
        assert all(math.isnan(end) for end in interval(self.values[:4]))
        assert all(math.isnan(end) for end in interval(np.append(self.values[:4], math.nan)))

    def test_it_works_in_parts(self):
        """With many patients the resamples are drawn in several batches."""
        low, high = interval(np.linspace(0, 1, 5001), np.mean)
        assert low == pytest.approx(0.5 - 1.96 * 0.2888 / math.sqrt(5001), abs=0.001)
        assert high == pytest.approx(0.5 + 1.96 * 0.2888 / math.sqrt(5001), abs=0.001)


def test_lead_order():
    assert lead_order(np.array(["V1", "Z", "aVR", "I", "MLII"])) == ["I", "aVR", "V1", "MLII", "Z"]


def test_no_beats():
    nothing = {name: column[:0] for name, column in table(("train", "I", "a", "1", 1)).items()}
    patients = by_patient(nothing)
    assert all(len(column) == 0 for column in patients.values())
    assert summarize(nothing, patients) == []
