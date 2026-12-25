# Definitions

Every number in this project follows the rules on this page. The code is in `src/ecg_analysis/waves.py`.

## Beats and units

- A row is one beat in one lead. One heartbeat in 12 leads makes 12 rows.
- Signals are in mV.
- Positions are sample numbers, counted from 0.
- Areas are in mV·ms. A wave of 1 mV that lasts 10 ms at full height has 10 mV·ms.

## Boundaries

The boundaries say where a wave starts and ends. For PTB-XL they come from PTB-XL+, where the program ECGdeli found them. Five points of each beat are used: the end of the P wave, the start and end of the QRS, and the start and end of the T wave.

PTB-XL+ has two sets:

- `global`: one set for all leads. This is the default.
- `lead`: one set for each lead. Choose it with `--boundaries lead`. It reads 12 files for each recording, so it takes about three times as long.

With the first set the T areas agree better with other programs. The QRS areas agree about equally well with both. [The check](validation.md) has the numbers.

Two habits of PTB-XL+ need care:

- It counts samples from 1. The reader subtracts 1.
- It writes the first or last three sample numbers for a wave that the recording cut off. The reader treats such a wave as missing. In all 101 records that were checked, this is the case for the T wave of the last beat.

## Baseline

Each beat has its own baseline in each lead. The areas of the Q wave, the QRS and the T wave all start from it.

- `pr_segment`: the median of the PR segment, from the end of the P wave to QRS onset. It is used if the segment lasts 20 to 200 ms.
- `pre_qrs`: the median of the last 20 ms before QRS onset. It is used if there is no such PR segment.

The column `baseline_source` says which one was used.

The signal must be level there. The program compares the median of the first half of the window with the median of the second half. If they differ by more than 0.1 mV, the beat is rejected. Such a step comes from noise, or from a QRS onset that is marked too late. In both cases the baseline would be wrong.

## Areas

The baseline is subtracted first. Then the trapezoid rule adds up the area between neighbouring samples. The time between two samples is part of it, so the sampling rate does not change the result.

- QRS: from QRS onset to QRS offset.
- T wave: from T onset to T offset.
- Q wave: from QRS onset to the end of the Q wave. It is a part of the QRS.

Each area is stored twice:

- Signed: the part below the baseline is negative.
- Absolute: every part counts as positive. The column name ends in `_abs`.

## Q wave

PTB-XL+ does not mark where the Q wave ends, so the program finds it:

1. The R wave starts where the signal first rises 0.04 mV above the baseline.
2. A dip of at least 0.04 mV below the baseline before that point is a Q wave.
3. The Q wave ends at the last sample at or below the baseline before that point.
4. A dip without any R wave is a QS complex. Then the Q wave takes up the whole QRS.
5. Without a dip there is no Q wave, and its area is 0.

The column `q_wave` says what was found: `derived`, `none` or `given`. A CSV file can give the end of the Q wave, and then that end is used. An end at QRS onset means that there is no Q wave.

## Ratio

`ratio_tq_qrs` is (T + Q) / QRS, with signed areas. At 1 both sides are equal.

In some leads the QRS is half above and half below the baseline. Its signed area is then close to zero, and the ratio would explode. So the ratio is undefined if the signed QRS area lies between -10% and 10% of the absolute QRS area. The column `ratio_undefined` marks these beats, and the report counts them. Their areas stay in the statistics.

`ratio_tq_qrs_abs` is the same ratio with absolute areas. It is undefined only if the QRS is a flat line.

## Rejected beats

A beat with a problem is not used in the statistics. It stays in the database, with its reason in the column `problem`. The report counts every reason.

These problems leave no area at all:

| Code | Reason |
| --- | --- |
| `qrs_missing` | QRS onset or offset is missing |
| `qrs_order` | QRS offset does not come after QRS onset |
| `qrs_outside` | QRS runs past the start or end of the recording |
| `qrs_length` | QRS is shorter than 40 ms or longer than 300 ms |
| `no_baseline` | Fewer than 20 ms of signal before the QRS, so no baseline |
| `q_outside` | The given end of the Q wave is not inside the QRS |
| `not_level` | The signal is not level where the baseline is measured: a step above 0.1 mV |

These problems concern the T wave. The areas of the Q wave and the QRS are still stored:

| Code | Reason |
| --- | --- |
| `t_missing` | T onset or offset is missing |
| `t_order` | T offset does not come after T onset |
| `t_before_qrs_offset` | T onset comes before QRS offset |
| `t_outside` | T wave runs past the end of the recording |
| `t_length` | T wave is shorter than 40 ms or longer than 500 ms |
| `t_next_beat` | T wave runs into the QRS of the next beat |

One problem can concern either part:

| Code | Reason |
| --- | --- |
| `signal_gap` | Samples are missing from the signal |

## Statistics

The splits follow the folds that PTB-XL recommends: folds 1 to 8 are `train`, fold 9 is `validation` and fold 10 is `test`.

Beats of one patient look alike, so they are not independent. Every patient therefore counts once in each lead:

- Median: first the median of the patient's beats, then the median over the patients.
- Mean: first the mean of the patient's beats, then the mean over the patients.

The median is the main result. The report gives the mean only for the ratio, because a few extreme ratios can pull it far away.

The 95% interval comes from a bootstrap over patients. It draws the patients 2,000 times with replacement, and takes the middle 95% of the results. More beats per patient do not make the interval narrower. With fewer than 5 patients there is no interval. The random numbers start from a fixed seed, so the same data give the same interval.

## Columns of the results

The table `beats` in the database and the file `beats-run1.csv` have one row for each beat and lead:

| Column | Meaning |
| --- | --- |
| `record_id`, `patient_id`, `split`, `lead`, `beat_index` | Which beat it is. The database keeps the patient and the split in the table `records` |
| `p_offset` | End of the P wave |
| `qrs_onset`, `qrs_offset` | Start and end of the QRS |
| `q_offset` | End of the Q wave, empty if there is none |
| `t_onset`, `t_offset` | Start and end of the T wave |
| `baseline_mv`, `baseline_source` | The baseline in mV, and where it was measured |
| `q_wave` | `derived`, `given` or `none` |
| `area_q`, `area_qrs`, `area_t`, `area_t_plus_q` | Signed areas in mV·ms |
| `area_q_abs`, `area_qrs_abs`, `area_t_abs`, `area_t_plus_q_abs` | Absolute areas in mV·ms |
| `ratio_tq_qrs`, `ratio_tq_qrs_abs` | The two ratios |
| `ratio_undefined` | 1 for a good beat without a defined signed ratio, or else 0 |
| `problem` | Why the beat was rejected, empty for a good beat |

The report keeps its numbers in `tables/statistics.csv`, with one row for each split and lead. Names that end in `_low` and `_high` are the two ends of an interval.
