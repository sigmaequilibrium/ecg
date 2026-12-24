"""Statistics by split and lead in which every patient counts once.

Beats of one patient look alike, so they are not independent. The beats are first
reduced to one row per patient. Medians, means and intervals come from those rows.
"""

from __future__ import annotations

import numpy as np

from .sources import LEADS, SPLITS

RESAMPLES = 2000
SEED = 1
MIN_PATIENTS = 5  # with fewer patients there is no interval

AREAS = ("area_q", "area_qrs", "area_t", "area_t_plus_q")
RATIOS = ("ratio_tq_qrs", "ratio_tq_qrs_abs")


def by_patient(beats: dict) -> dict[str, np.ndarray]:
    """Reduce the measured beats to one row per split, lead and patient.

    Areas and ratios are the median of the patient's beats, and ratio_mean is
    the mean of the signed ratio. A patient without a defined ratio has NaN there.
    """
    measured = beats["problem"] == ""
    keys = [beats[name][measured] for name in ("split", "lead", "patient_id")]
    codes, values = np.zeros(int(measured.sum()), dtype=np.int64), []
    for key in keys:
        names, code = np.unique(key, return_inverse=True)
        codes = codes * max(1, len(names)) + code
        values.append(names)
    cells, group = np.unique(codes, return_inverse=True)
    places = np.unravel_index(cells, [max(1, len(names)) for names in values])
    out = {
        name: names[place]
        for name, names, place in zip(("split", "lead", "patient_id"), values, places)
    }
    record = np.unique(beats["record_id"][measured], return_inverse=True)[1]
    ratio = beats["ratio_tq_qrs"][measured]
    has_ratio = ~np.isnan(ratio)
    size = len(cells)
    out["records"] = _count_different(group, record, size)
    out["beats"] = np.bincount(group, minlength=size)
    out["records_with_ratio"] = _count_different(group[has_ratio], record[has_ratio], size)
    out["beats_with_ratio"] = np.bincount(group[has_ratio], minlength=size)
    out["beats_with_q"] = np.bincount(group[beats["q_wave"][measured] != "none"], minlength=size)
    for name in (*AREAS, *RATIOS):
        out[name] = group_medians(group, beats[name][measured], size)
    total = np.bincount(group[has_ratio], weights=ratio[has_ratio], minlength=size)
    out["ratio_mean"] = np.full(size, np.nan)
    np.divide(total, out["beats_with_ratio"], out=out["ratio_mean"], where=out["beats_with_ratio"] > 0)
    return out


def summarize(beats: dict, patients: dict) -> list[dict]:
    """Return one row per split and lead that has beats."""
    rows = []
    for split in SPLITS:
        for lead in lead_order(beats["lead"]):
            listed = (beats["split"] == split) & (beats["lead"] == lead)
            if not listed.any():
                continue
            cell = (patients["split"] == split) & (patients["lead"] == lead)
            own = {name: column[cell] for name, column in patients.items()}
            with_ratio = own["beats_with_ratio"] > 0
            row = {
                "split": split,
                "lead": lead,
                "beats_listed": int(listed.sum()),
                "beats_rejected": int((beats["problem"][listed] != "").sum()),
                "patients": int(cell.sum()),
                "records": int(own["records"].sum()),
                "beats": int(own["beats"].sum()),
                "beats_with_q": int(own["beats_with_q"].sum()),
                **{f"{name}_median": middle(own[name]) for name in AREAS},
                "ratio_patients": int(with_ratio.sum()),
                "ratio_records": int(own["records_with_ratio"].sum()),
                "ratio_beats": int(own["beats_with_ratio"].sum()),
                "ratio_undefined": int(beats["ratio_undefined"][listed].sum()),
            }
            for name, values, statistic in (
                ("ratio_median", own["ratio_tq_qrs"][with_ratio], np.median),
                ("ratio_mean", own["ratio_mean"][with_ratio], np.mean),
                ("ratio_abs_median", own["ratio_tq_qrs_abs"], np.median),
            ):
                row[name] = middle(values, statistic)
                row[f"{name}_low"], row[f"{name}_high"] = interval(values, statistic)
            rows.append(row)
    return rows


def middle(values: np.ndarray, statistic=np.median) -> float:
    values = values[~np.isnan(values)]
    return float(statistic(values)) if len(values) else float("nan")


def interval(values: np.ndarray, statistic=np.median, resamples=RESAMPLES, seed=SEED):
    """95% bootstrap interval of a statistic, from one value per patient.

    Each resample draws as many patients as there are, with replacement. The
    interval runs from the 2.5th to the 97.5th percentile of the resamples.
    """
    values = values[~np.isnan(values)]
    if len(values) < MIN_PATIENTS:
        return float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    batch = max(1, 1_000_000 // len(values))
    estimates = []
    for start in range(0, resamples, batch):
        size = (min(batch, resamples - start), len(values))
        estimates.append(statistic(values[rng.integers(0, len(values), size)], axis=1))
    low, high = np.percentile(np.concatenate(estimates), [2.5, 97.5])
    return float(low), float(high)


def lead_order(leads) -> list[str]:
    """The leads that occur: the standard twelve in their usual order, then any others."""
    found = set(np.unique(leads).tolist())
    return [lead for lead in LEADS if lead in found] + sorted(found - set(LEADS))


def _count_different(group, item, size: int) -> np.ndarray:
    """Count the different items in each group."""
    width = int(item.max()) + 1 if len(item) else 1
    return np.bincount(np.unique(group * width + item) // width, minlength=size)


def group_medians(group, values, size: int) -> np.ndarray:
    """Median of each group without its NaN values, or NaN for a group with nothing else."""
    known = ~np.isnan(values)
    group, values = group[known], values[known]
    order = np.lexsort((values, group))
    values = values[order]
    count = np.bincount(group, minlength=size)
    start = np.cumsum(count) - count
    out = np.full(size, np.nan)
    some = count > 0
    lower, upper = start + (count - 1) // 2, start + count // 2
    out[some] = (values[lower[some]] + values[upper[some]]) / 2
    return out
