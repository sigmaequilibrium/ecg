"""The four figures of a report. Each function returns a matplotlib Figure.

A patient is one dot or one part of a box, so no patient counts more than once.
A lead without data leaves its place empty.
"""

from __future__ import annotations

import math
import textwrap
from contextlib import contextmanager

import matplotlib
import numpy as np
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from .sources import SPLITS
from .stats import MIN_PATIENTS, lead_order
from .waves import PRE_QRS_MS, PROBLEMS

INK, MUTED, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
SPLIT_COLORS = dict(zip(SPLITS, ("#257de0", "#f47230", "#00b894")))
SPLIT_SHIFT = dict(zip(SPLITS, (-0.25, 0.0, 0.25)))
WAVE_COLORS = {"q": "#ec4647", "qrs": "#6a4ce2", "t": "#008a17"}

STYLE = {
    "font.family": "DejaVu Sans",  # comes with matplotlib
    "font.size": 9,
    "text.color": INK,
    "axes.labelcolor": MUTED,
    "axes.edgecolor": AXIS,
    "axes.linewidth": 0.75,
    "axes.axisbelow": True,
    "axes.titlelocation": "left",
    "axes.titlesize": 10,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.color": GRID,
    "grid.linewidth": 0.75,
    "xtick.color": AXIS,
    "ytick.color": AXIS,
    "xtick.labelcolor": MUTED,
    "ytick.labelcolor": MUTED,
    "legend.frameon": False,
    "legend.handletextpad": 0.4,
    "legend.columnspacing": 1.4,
    "axes.formatter.useoffset": False,
}


@contextmanager
def _figure(width: float, height: float, title: str, note: str = ""):
    """Set up a figure with its title above the plots and a note below them."""
    with matplotlib.rc_context(STYLE):
        fig = Figure(figsize=(width, height), dpi=150, layout="constrained")
        fig.suptitle(title, x=0.01, ha="left", fontsize=12, fontweight="bold")
        if note:
            fig.supxlabel(note, x=0.01, ha="left", fontsize=9, color=MUTED)
        yield fig


def ratio_by_lead(rows: list[dict], note: str = "") -> Figure:
    """Median ratio with its 95% interval, by lead and split."""
    leads = lead_order([row["lead"] for row in rows])
    known = [row for row in rows if not math.isnan(row["ratio_median"])]
    title = "Median ratio (T + Q) / QRS by lead and split, with 95% intervals"
    with _figure(11, 4.8, title, note) as fig:
        ax = fig.subplots()
        _lead_axis(ax, leads)
        for row in known:
            x = leads.index(row["lead"]) + SPLIT_SHIFT[row["split"]]
            color = SPLIT_COLORS[row["split"]]
            if not math.isnan(row["ratio_median_low"]):
                ax.vlines(x, row["ratio_median_low"], row["ratio_median_high"], color=color, lw=2)
            ax.plot(x, row["ratio_median"], "o", ms=6.5, color=color)
        ax.axhline(1, color=MUTED, lw=1.1, dashes=(6, 4), zorder=1)
        ax.annotate(
            "T + Q = QRS", (1, 1), xycoords=("axes fraction", "data"), xytext=(4, 0),
            textcoords="offset points", va="center", color=MUTED,
        )
        ax.set_ylabel("(T + Q) / QRS")
        _split_legend(fig, {row["split"] for row in known})
    return fig


def distributions(patients: dict, note: str = "") -> Figure:
    """Areas and ratio of the patients, by lead and split."""
    leads = lead_order(patients["lead"])
    panels = (
        ("area_q", "Q wave area (mV·ms)"),
        ("area_qrs", "QRS area (mV·ms)"),
        ("area_t", "T wave area (mV·ms)"),
        ("ratio_tq_qrs", "Ratio (T + Q) / QRS"),
    )
    key = "Box: middle half of the patients. Line: 5th to 95th percentile. Dark mark: median."
    title = "Areas and ratio of the patients by lead and split"
    with _figure(11, 11, title, f"{key} {note}") as fig:
        for ax, (name, label) in zip(fig.subplots(len(panels), sharex=True), panels):
            _lead_axis(ax, leads)
            ax.set_title(label)
            ax.axhline(0, color=AXIS, lw=0.75, zorder=1)
            for split in SPLITS:
                for place, lead in enumerate(leads):
                    cell = (patients["split"] == split) & (patients["lead"] == lead)
                    values = patients[name][cell]
                    _box(ax, place + SPLIT_SHIFT[split], values[~np.isnan(values)], SPLIT_COLORS[split])
        _split_legend(fig, set(patients["split"].tolist()))
    return fig


def tq_against_qrs(patients: dict, note: str = "") -> Figure:
    """T + Q area against QRS area, one dot per patient and one panel per lead."""
    leads = lead_order(patients["lead"])
    x, y = patients["area_qrs"], patients["area_t_plus_q"]
    order = np.random.default_rng(0).permutation(len(x))  # so no split covers another
    colors = np.array([SPLIT_COLORS[split] for split in patients["split"].tolist()], dtype=object)
    many = len(x) > 500 * max(1, len(leads))
    look = {"s": 5, "alpha": 0.5, "lw": 0} if many else {"s": 26, "ec": "white", "lw": 0.6}
    with _figure(11, 8.6, "T + Q area against QRS area, one dot per patient", note) as fig:
        for ax, lead in _panels(fig, leads):
            own = order[patients["lead"][order] == lead]
            ax.scatter(x[own], y[own], c=colors[own].tolist(), **look)
            low, high = ax.get_xlim()
            ax.axline((0, 0), slope=1, color=MUTED, lw=1.1, dashes=(6, 4), zorder=1)
            ax.set_xlim(low, high)
            ax.set_title(lead, fontweight="bold")
        fig.supylabel("T + Q area (mV·ms)", fontsize=9, color=MUTED)
        for ax in fig.axes:
            if ax.get_subplotspec().is_last_row():
                ax.set_xlabel("QRS area (mV·ms)")
        line = Line2D([], [], color=MUTED, lw=1.1, dashes=(6, 4), label="T + Q = QRS")
        _split_legend(fig, set(patients["split"].tolist()), line)
    return fig


def one_beat(signal, fs: float, leads, beats: dict, title: str, note: str = "") -> Figure:
    """One beat in every lead, with its baseline, its boundaries and the measured areas.

    signal has one column per lead, and beats holds one row per lead of this beat.
    """
    ms = 1000.0 / fs
    zero = np.nanmin(beats["qrs_onset"]) if (~np.isnan(beats["qrs_onset"])).any() else 0.0
    wide = len(leads) > 3
    with _figure(12 if wide else 4 * len(leads) + 2, 8 if wide else 4.2, title) as fig:
        for ax, lead in _panels(fig, leads):
            for row in np.flatnonzero(beats["lead"] == lead)[:1]:
                beat = {name: column[row] for name, column in beats.items()}
                _draw_beat(ax, signal[:, list(leads).index(lead)], ms, zero, beat)
            ax.grid(False, axis="x")  # the only vertical lines are the boundaries
            caption = textwrap.wrap(_caption(beats, lead), 42)
            ax.set_title(lead, fontweight="bold", pad=6 + 10 * len(caption))
            ax.annotate(
                "\n".join(caption), (0, 1), xycoords="axes fraction", xytext=(0, 4),
                textcoords="offset points", va="bottom", fontsize=8, color=MUTED,
            )
        for ax in fig.axes:
            if ax.get_subplotspec().is_last_row():
                ax.set_xlabel("Time from the first QRS onset (ms)")
            if ax.get_subplotspec().is_first_col():
                ax.set_ylabel("mV")
        fig.legend(
            handles=[
                Patch(color=WAVE_COLORS["q"], alpha=0.5, lw=0, label="Q wave, part of the QRS"),
                Patch(color=WAVE_COLORS["qrs"], alpha=0.4, lw=0, label="QRS complex"),
                Patch(color=WAVE_COLORS["t"], alpha=0.4, lw=0, label="T wave"),
                Line2D([], [], color=MUTED, lw=1.1, dashes=(6, 4), label="Baseline"),
                Line2D([], [], color=INK, lw=3, label="Where the baseline was measured"),
                Line2D([], [], color=AXIS, lw=1, label="Boundaries"),
            ],
            loc="outside lower left",
            ncols=6 if wide else 2,
            title=note or None,
            alignment="left",
        )
    return fig


def _draw_beat(ax, signal, ms: float, zero: float, beat: dict) -> None:
    onset, offset, baseline = beat["qrs_onset"], beat["qrs_offset"], beat["baseline_mv"]
    edges = [beat[name] for name in ("p_offset", "qrs_onset", "qrs_offset", "t_onset", "t_offset")]
    edges = [edge for edge in edges if not np.isnan(edge)]
    if not edges:
        return
    first = max(0, int(min(edges) - 120 / ms))
    last = min(len(signal) - 1, int(max(edges) + 80 / ms))
    if last <= first:
        return
    place = np.arange(first, last + 1)
    for edge in edges:
        ax.axvline((edge - zero) * ms, color=AXIS, lw=1, zorder=1)
    if not np.isnan(baseline):
        ax.axhline(baseline, color=MUTED, lw=1.1, dashes=(6, 4), zorder=2)
        start = beat["p_offset"] if beat["baseline_source"] == "pr_segment" else onset - PRE_QRS_MS / ms
        ax.plot([(start - zero) * ms, (onset - zero) * ms], [baseline] * 2, color=INK, lw=3,
                solid_capstyle="butt", zorder=3)
        q_end = onset if np.isnan(beat["q_offset"]) else beat["q_offset"]
        parts = [("q", onset, q_end, 0.5), ("qrs", q_end, offset, 0.4)]
        if not np.isnan(beat["area_t"]):
            parts.append(("t", beat["t_onset"], beat["t_offset"], 0.4))
        for wave, start, stop, alpha in parts:
            inside = np.arange(int(start), int(stop) + 1)
            ax.fill_between((inside - zero) * ms, signal[inside], baseline,
                            color=WAVE_COLORS[wave], alpha=alpha, lw=0, zorder=2)
    ax.plot((place - zero) * ms, signal[place], color=INK, lw=1.3, zorder=4)


def _caption(beats: dict, lead: str) -> str:
    rows = np.flatnonzero(beats["lead"] == lead)
    if not len(rows):
        return "no boundaries"
    beat = {name: column[rows[0]] for name, column in beats.items()}
    if beat["problem"]:
        return PROBLEMS[str(beat["problem"])]
    ratio = "undefined" if beat["ratio_undefined"] else f"{beat['ratio_tq_qrs']:.2f}"
    text = f"Q {beat['area_q']:.1f}, QRS {beat['area_qrs']:.1f}, T {beat['area_t']:.1f}, ratio {ratio}"
    return text.replace("-", "\N{MINUS SIGN}")


def _box(ax, x: float, values: np.ndarray, color: str) -> None:
    if len(values) < MIN_PATIENTS:  # too few for a box, so show the patients
        ax.plot(np.full(len(values), x), values, "o", ms=6, color=color, mec="white", mew=1)
        return
    low, lower, median, upper, high = np.percentile(values, [5, 25, 50, 75, 95])
    ax.vlines(x, low, high, color=color, lw=1.5)
    ax.vlines(x, lower, upper, color=color, lw=9)
    ax.plot(x, median, "_", ms=12, color=INK, mew=1.5)


def _panels(fig, leads):
    """Yield one plot per lead, in the order of a paper ECG: down first, then across."""
    rows = 3 if len(leads) > 3 else 1
    axes = fig.subplots(rows, math.ceil(max(1, len(leads)) / rows), squeeze=False)
    for ax in axes.T.flat[len(leads):]:
        ax.set_visible(False)
    yield from zip(axes.T.flat, leads)


def _lead_axis(ax, leads) -> None:
    ax.set_xticks(range(len(leads)), leads)
    ax.set_xlim(-0.6, max(1, len(leads)) - 0.4)
    ax.grid(False, axis="x")
    ax.tick_params(axis="x", length=0)


def _split_legend(fig, splits, *extra) -> None:
    handles = [
        Line2D([], [], color="none", marker="o", ms=7.5, mfc=SPLIT_COLORS[split], mec="none", label=split)
        for split in SPLITS
        if split in splits
    ]
    fig.legend(handles=[*handles, *extra], loc="outside upper right", ncols=len(handles) + len(extra))
