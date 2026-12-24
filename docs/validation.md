# Check against two other programs

In 30 real recordings, the areas agree with two other ECG programs as well as those two agree with each other. The programs are Uni-G and 12SL. PTB-XL+ holds their results for PTB-XL.

## The data

The check uses the 30 records that `ecg-analysis fetch` downloads. They come from 30 patients, ten in each split. The rules were written with 71 other records, which are listed below.

The 30 records were drawn at random. In Python, `draw = random.Random(1)` was followed by `draw.sample(pool, 10)` for train, validation and test, in this order. Each pool holds the record numbers of the split in ascending order, without the patients of the 71 records.

Two choices rest on the 30 records too:

- The default boundaries, as explained below.
- The limit of 0.1 mV for a level baseline. Without it, the T area has a correlation of 0.979 with Uni-G, not 0.984. The other numbers of the first table stay the same.

Both programs find their own boundaries. They first compute a median beat, and measure that. The check compares their numbers with the median of our beats in the same record and lead. That makes 360 pairs.

## Areas

| Correlation | QRS area | T area |
| --- | --- | --- |
| Our areas and Uni-G | 0.999 | 0.984 |
| Our areas and 12SL | 0.998 | 0.989 |
| Uni-G and 12SL | 0.999 | 0.980 |

The size fits too. The median difference is 0.0 and 0.3 mV·ms for the QRS, and -2.3 and -0.1 mV·ms for the T wave. A typical QRS area in these records is 16 mV·ms.

The ratio (T + Q) / QRS can be compared with 12SL. The rank correlation is 0.906, and the sign is the same in 95% of the pairs.

## Q waves and durations

- Q waves: the programs agree with ours in 87% of the pairs on whether there is one.
- Area of the Q wave, if 12SL sees one too: the correlation is 0.934.
- QRS duration: ours is 40 ms longer than in Uni-G and about 30 ms longer than in 12SL, because ECGdeli sets the boundaries wider. The area hardly changes, because the signal is almost flat there.
- QT interval: ours is 16 ms and 5 ms longer.
- Durations agree less well than areas: the correlations are 0.59 to 0.68 for QRS and QT.

So trust the areas more than the durations.

## One set of boundaries for all leads, or one for each

PTB-XL+ has both. The table shows why one set for all leads is the default.

| Correlation with Uni-G / with 12SL | One set for all leads | One set for each lead |
| --- | --- | --- |
| QRS area | 0.999 / 0.998 | 0.995 / 0.989 |
| T area | 0.984 / 0.989 | 0.948 / 0.955 |
| Rejected beats | 414 of 4,620 | 524 of 4,620 |

The 71 records below agree with this for the T area: 0.951 and 0.942 against 0.917 and 0.915. For the QRS area they show no advantage: 0.970 with one set for all leads, and 0.975 with one for each.

## The baseline

In about half of the beats the PR segment is missing or shorter than 20 ms. Then the fallback is used. It does no harm: in beats that allow both, the QRS area has a correlation with Uni-G of 0.997 with the PR segment and 0.996 with the fallback.

## The records behind the rules

In the 71 records that shaped the rules, the correlations are lower: 0.970 for the QRS, and 0.951 and 0.942 for the T wave. Two records cause most of it:

- In record 21380 the published QRS onset comes too late. The rule for a level baseline comes from this record. It rejects 40 of its 120 beats.
- In record 14316 the beats change their shape half way. In lead V2 the QRS area is about 90 mV·ms at first and about -130 mV·ms later. The other programs measured the first kind, and our median falls between the two.

Without these two the correlations are 0.996 and 0.995 for the QRS, and 0.975 and 0.966 for the T wave.

The 71 records are: 716 959 1179 2395 2523 2604 3066 3256 3877 3953 4095 4659 4811 5454 5627 5643 5736 5746 5920 6513 7036 7669 7844 7907 7939 8039 8281 8761 8900 8977 9379 9517 10133 10136 10160 10594 10624 11400 11441 11602 12514 12560 12991 13058 13235 13481 13522 14139 14316 14389 14526 14746 15598 16165 16175 16915 17355 17653 18131 18507 19146 19261 19388 19841 19942 20000 20952 21372 21380 21438 21497.

## The unit of the other areas

The feature tables label their areas as mV\*ms, but the numbers are too small for that. An example from 12SL is record 30, lead II. Its R wave has 1.054 mV and 72 ms, so a triangle of that size has 38 mV·ms. The table says 1.539.

PTB-XL+ names factors for these areas in `feature_description.csv`: 0.002 for Uni-G and 0.001 for 12SL. They are applied already. In all 101 records used here, every area is a whole multiple of its factor.

The check therefore multiplies the areas of Uni-G by 10 and those of 12SL by 19.52. These two factors are an interpretation, and no document was found that confirms them. The second one would be steps of 4.88 µV and 4 ms. The data support both: our QRS areas are 9.8 and 19.0 times the numbers in the tables. The correlations do not depend on these factors.

## Repeat the check

```bash
ecg-analysis fetch
ecg-analysis analyze
python scripts/compare_features.py
```

The script reads two tables of 92 MB each from PhysioNet and keeps only the rows it needs. If you have the tables, name their folder with `--features`.
