"""Areas under the Q wave, the QRS complex and the T wave of single beats.

docs/definitions.md states every rule in this module in words. Signals are in
mV, positions are sample numbers counted from 0, and areas are in mV·ms. A row
is one beat in one lead, and all rows of a recording are measured together.
"""

from __future__ import annotations

import numpy as np

PR_SEGMENT_MS = (20.0, 200.0)  # a PR segment of any other length is not used
PRE_QRS_MS = 20.0  # length of the fallback window, which ends at QRS onset
LEVEL_MV = 0.1  # largest step between the two halves of the baseline window
WAVE_MV = 0.04  # the smallest deflection that counts as a wave
QRS_MS = (40.0, 300.0)
T_MS = (40.0, 500.0)
MIN_NET_SHARE = 0.1  # smallest |signed QRS area| / absolute QRS area for a ratio

# Stored with every run, so a result can be traced to the rules behind it.
RULES = {
    "pr_segment_ms": PR_SEGMENT_MS,
    "pre_qrs_ms": PRE_QRS_MS,
    "level_mv": LEVEL_MV,
    "wave_mv": WAVE_MV,
    "qrs_ms": QRS_MS,
    "t_ms": T_MS,
    "min_net_share": MIN_NET_SHARE,
}

POINTS = ("p_offset", "qrs_onset", "q_offset", "qrs_offset", "t_onset", "t_offset")

AREAS = (
    "area_q",
    "area_q_abs",
    "area_qrs",
    "area_qrs_abs",
    "area_t",
    "area_t_abs",
    "area_t_plus_q",
    "area_t_plus_q_abs",
    "ratio_tq_qrs",
    "ratio_tq_qrs_abs",
)

# Why a beat was rejected, in the order in which the checks run.
QRS_PROBLEMS = {
    "qrs_missing": "QRS onset or offset is missing",
    "qrs_order": "QRS offset does not come after QRS onset",
    "qrs_outside": "QRS runs past the start or end of the recording",
    "qrs_length": f"QRS is shorter than {QRS_MS[0]:g} ms or longer than {QRS_MS[1]:g} ms",
    "no_baseline": f"Fewer than {PRE_QRS_MS:g} ms of signal before the QRS, so no baseline",
    "q_outside": "The given end of the Q wave is not inside the QRS",
}
T_PROBLEMS = {
    "t_missing": "T onset or offset is missing",
    "t_order": "T offset does not come after T onset",
    "t_before_qrs_offset": "T onset comes before QRS offset",
    "t_outside": "T wave runs past the end of the recording",
    "t_length": f"T wave is shorter than {T_MS[0]:g} ms or longer than {T_MS[1]:g} ms",
    "t_next_beat": "T wave runs into the QRS of the next beat",
}
SIGNAL_PROBLEMS = {
    "not_level": f"The signal is not level where the baseline is measured: a step above {LEVEL_MV:g} mV",
    "signal_gap": "Samples are missing from the signal",
}
PROBLEMS = {**QRS_PROBLEMS, **T_PROBLEMS, **SIGNAL_PROBLEMS}


def find_problems(points: dict, fs: float, n_samples: int, lead: np.ndarray) -> np.ndarray:
    """Check the points alone. Return the first problem of each row by its key, or "" for none."""
    ms = 1000.0 / fs
    onset, offset, q_offset = points["qrs_onset"], points["qrs_offset"], points["q_offset"]
    t_onset, t_offset = points["t_onset"], points["t_offset"]
    qrs_ms, t_ms = (offset - onset) * ms, (t_offset - t_onset) * ms

    # QRS onset of the next beat in the same lead, infinite after the last one.
    order = np.lexsort((onset, lead))
    next_onset = np.full(len(onset), np.inf)
    same_lead = lead[order[1:]] == lead[order[:-1]]
    next_onset[order[:-1][same_lead]] = onset[order[1:][same_lead]]

    checks = {
        "qrs_missing": np.isnan(onset) | np.isnan(offset),
        "qrs_order": offset <= onset,
        "qrs_outside": (onset < 0) | (offset > n_samples - 1),
        "qrs_length": (qrs_ms < QRS_MS[0]) | (qrs_ms > QRS_MS[1]),
        "no_baseline": onset < _samples(PRE_QRS_MS, fs),
        "q_outside": (q_offset < onset) | (q_offset > offset),
        "t_missing": np.isnan(t_onset) | np.isnan(t_offset),
        "t_order": t_offset <= t_onset,
        "t_before_qrs_offset": t_onset < offset,
        "t_outside": t_offset > n_samples - 1,
        "t_length": (t_ms < T_MS[0]) | (t_ms > T_MS[1]),
        "t_next_beat": t_offset >= next_onset,
    }
    return np.select(list(checks.values()), list(checks), default="").astype("<U20")


def measure(signal: np.ndarray, fs: float, lead: np.ndarray, points: dict) -> dict:
    """Measure every beat of a recording and return one array per column.

    signal has one row per sample and one column per lead. lead gives the signal
    column of each beat. points holds one float array for each name in POINTS,
    with NaN where a point is missing.
    """
    signal = np.asarray(signal, dtype=float)
    lead = np.asarray(lead, dtype=int)
    ms = 1000.0 / fs
    problem = find_problems(points, fs, len(signal), lead)
    out = {name: np.full(len(lead), np.nan) for name in ("baseline_mv", *AREAS)}
    q_offset = np.full(len(lead), np.nan)
    q_wave = np.full(len(lead), "", dtype="<U8")
    baseline_source = np.full(len(lead), "", dtype="<U12")
    not_level = np.zeros(len(lead), dtype=bool)

    rows = np.flatnonzero(~np.isin(problem, list(QRS_PROBLEMS)))
    if len(rows):
        onset = points["qrs_onset"][rows].astype(int)
        offset = points["qrs_offset"][rows].astype(int)

        p_offset = points["p_offset"][rows]
        pr_ms = (onset - p_offset) * ms
        has_pr = (p_offset >= 0) & (pr_ms >= PR_SEGMENT_MS[0]) & (pr_ms <= PR_SEGMENT_MS[1])
        start = np.where(has_pr, p_offset, onset - _samples(PRE_QRS_MS, fs)).astype(int)
        baseline = _median(*_windows(signal, lead[rows], start, onset))
        baseline_source[rows] = np.where(has_pr, "pr_segment", "pre_qrs")
        middle = (start + onset) // 2
        first_half = _median(*_windows(signal, lead[rows], start, middle))
        second_half = _median(*_windows(signal, lead[rows], middle, onset))
        not_level[rows] = np.abs(second_half - first_half) > LEVEL_MV

        wave, inside = _windows(signal, lead[rows], onset, offset)
        wave = wave - baseline[:, None]
        q_found, q_length = _q_wave(wave, inside)
        given = points["q_offset"][rows] - onset
        is_given = ~np.isnan(given)
        q_length = np.where(is_given, given, q_length)
        has_q = np.where(is_given, given > 0, q_found)
        in_q = inside & (np.arange(wave.shape[1]) <= q_length[:, None])

        out["baseline_mv"][rows] = baseline
        out["area_qrs"][rows], out["area_qrs_abs"][rows] = _areas(wave, inside, ms)
        signed, absolute = _areas(wave, in_q, ms)
        out["area_q"][rows] = np.where(has_q, signed, 0.0)
        out["area_q_abs"][rows] = np.where(has_q, absolute, 0.0)
        q_offset[rows] = np.where(has_q, onset + q_length, np.nan)
        q_wave[rows] = np.select([has_q & is_given, has_q], ["given", "derived"], "none")

    rows = np.flatnonzero(problem == "")
    if len(rows):
        t_onset = points["t_onset"][rows].astype(int)
        t_offset = points["t_offset"][rows].astype(int)
        wave, inside = _windows(signal, lead[rows], t_onset, t_offset)
        wave = wave - out["baseline_mv"][rows][:, None]
        out["area_t"][rows], out["area_t_abs"][rows] = _areas(wave, inside, ms)

    # A missing sample turns every area it touches into NaN. Say so.
    qrs_gap = np.isnan(out["area_qrs"]) & ~np.isin(problem, list(QRS_PROBLEMS))
    problem[qrs_gap | (np.isnan(out["area_t"]) & (problem == ""))] = "signal_gap"
    problem[not_level] = "not_level"
    lost = qrs_gap | not_level
    for name in ("baseline_mv", *AREAS):
        out[name][lost] = np.nan
    q_offset[lost] = np.nan
    q_wave[lost] = baseline_source[lost] = ""

    out["area_t_plus_q"] = out["area_t"] + out["area_q"]
    out["area_t_plus_q_abs"] = out["area_t_abs"] + out["area_q_abs"]
    undefined = _ratios(out)
    return {
        **{name: points[name] for name in POINTS if name != "q_offset"},
        "q_offset": q_offset,
        "q_wave": q_wave,
        "baseline_source": baseline_source,
        **out,
        "ratio_undefined": undefined,
        "problem": problem,
    }


def _samples(duration_ms: float, fs: float) -> int:
    return max(1, round(duration_ms * fs / 1000.0))


def _windows(signal, lead, start, stop):
    """Cut samples start to stop, both included, out of each row's lead.

    Rows are padded to one width. The mask is True where a value is real.
    """
    position = start[:, None] + np.arange(int((stop - start).max()) + 1)
    inside = position <= stop[:, None]
    return signal[np.where(inside, position, 0), lead[:, None]], inside


def _median(values, inside):
    ordered = np.sort(np.where(inside, values, np.inf), axis=1)
    count = inside.sum(axis=1)
    row = np.arange(len(values))
    middle = (ordered[row, (count - 1) // 2] + ordered[row, count // 2]) / 2
    has_gap = (np.isnan(values) & inside).any(axis=1)
    return np.where(has_gap, np.nan, middle)


def _areas(wave, inside, ms):
    """Signed and absolute area by the trapezoid rule, in mV·ms."""
    weight = inside.astype(float)
    weight[:, 0] -= 0.5
    weight[np.arange(len(wave)), inside.sum(axis=1) - 1] -= 0.5
    wave = np.where(inside, wave, 0.0)
    return (wave * weight).sum(axis=1) * ms, (np.abs(wave) * weight).sum(axis=1) * ms


def _q_wave(wave, inside):
    """Find the Q wave of each QRS: a dip below the baseline before any R wave.

    The R wave starts where the signal first rises WAVE_MV above the baseline.
    The Q wave runs from QRS onset to the last sample at or below the baseline
    before that rise. Without any R wave it takes up the whole QRS (a QS wave).
    """
    step = np.arange(wave.shape[1])
    count = inside.sum(axis=1)
    rise = (wave >= WAVE_MV) & inside
    has_r = rise.any(axis=1)
    before_r = inside & (step < np.where(has_r, rise.argmax(axis=1), count)[:, None])
    found = ((wave <= -WAVE_MV) & before_r).any(axis=1)
    low = (wave <= 0) & before_r
    last_low = wave.shape[1] - 1 - low[:, ::-1].argmax(axis=1)
    return found, np.where(has_r, last_low, count - 1).astype(float)


def _ratios(out: dict) -> np.ndarray:
    """Add both ratios. Return where the signed one is undefined although T and QRS are known."""
    measured = ~np.isnan(out["area_t"]) & ~np.isnan(out["area_qrs"])
    net, total = out["area_qrs"], out["area_qrs_abs"]
    with np.errstate(invalid="ignore"):
        defined = measured & (total > 0) & (np.abs(net) >= MIN_NET_SHARE * total)
    np.divide(out["area_t_plus_q"], net, out=out["ratio_tq_qrs"], where=defined)
    np.divide(out["area_t_plus_q_abs"], total, out=out["ratio_tq_qrs_abs"], where=measured & (total > 0))
    return measured & ~defined
