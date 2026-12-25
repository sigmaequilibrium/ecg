# ECG wave areas

This program measures the areas of the Q wave, the QRS complex and the T wave in ECG recordings. It tests one idea: the QRS area is about as large as T + Q. For that it measures each beat in each lead. The recordings come from PTB-XL, a public collection of 21,799 ECGs, or from your own files. A report shows the ratio (T + Q) / QRS by lead and by data split.

This is a research tool. Do not use it for diagnosis.

![One beat of the demo in 12 leads, with the measured areas in colour](docs/demo-beat.png)

The picture comes from the demo, so the signals are made up. Red is the Q wave, violet is the QRS and green is the T wave.

## Install

You need Python 3.10 or later. Open a terminal in this folder.

On Linux and macOS:

```bash
bash scripts/install.sh
source .venv/bin/activate
```

On Windows, in PowerShell or the Command Prompt:

```powershell
python -m venv .venv
.venv\Scripts\activate
python -m pip install -e ".[wfdb]"
```

- If Windows does not find `python`, write `py` in the first line.
- If PowerShell refuses to run scripts, use the Command Prompt.
- In Git Bash you can use the script: `bash scripts/install.sh`, then `source .venv/Scripts/activate`.

The second line of each block activates the environment. Do this again in every new terminal.

The script creates the environment `.venv`, installs the program and sets up an empty results database. Two settings choose other places for the environment and the database:

```bash
VENV_DIR=$HOME/.venvs/ecg DB_PATH=$PWD/data/local.db bash scripts/install.sh
```

At the end, the script prints the line that activates this environment. The program does not remember your database, so name it each time: `ecg-analysis analyze --db data/local.db` and `ecg-analysis report --db data/local.db`.

The package `wfdb` reads the files of PTB-XL. Your own CSV files work without it.

## Try the demo

```bash
ecg-analysis demo
```

The demo needs no download and takes less than a minute. It makes 26 synthetic recordings in the file layout of PTB-XL, measures them and writes a report.

Open `ecg-demo/report/report.md`. It is a Markdown file, so use a viewer that shows its pictures. In VS Code, right-click the file and choose Open Preview.

Everything goes into the new folder `ecg-demo`. The demo stops if that folder holds a file that it did not write.

`python -m ecg_analysis` does the same as `ecg-analysis`, for example `python -m ecg_analysis demo`.

## Use real data

```bash
ecg-analysis fetch
ecg-analysis analyze
ecg-analysis report
```

- `fetch` downloads 30 recordings from PhysioNet, ten for each split: 11 MB in total. It takes a few minutes, because it asks for one file at a time. It checks each size and goes on after a break.
- `analyze` measures every beat in every lead. The results go into `data/ecg_analysis.db` and into CSV files in `data/processed`.
- `report` writes `reports/run1/report.md` with its tables and figures.

You can choose recordings, splits and leads:

```bash
ecg-analysis fetch --records 1-5 100
ecg-analysis analyze --records 1-5 100 --leads II V5
ecg-analysis analyze --split test
ecg-analysis report --run 1 --show 30 245
```

For the whole collection, download [PTB-XL](https://physionet.org/content/ptb-xl/1.0.3/) and [PTB-XL+](https://physionet.org/content/ptb-xl-plus/1.0.1/) first. Then name the two folders:

```bash
ecg-analysis analyze --ptb-xl path/to/ptb-xl --ptb-xl-plus path/to/ptb-xl-plus
```

The first folder holds `ptbxl_database.csv`, the second holds `fiducial_points`. The program reads the 500 Hz signals in `records500`, and not those in `records100`.

The speed was measured with a test folder of the full size, filled with copies of 101 real recordings. On one core of a busy 2.1 GHz server it took:

- `analyze`: 6 minutes, at about 70 recordings per second. It used 0.1 GB of memory, and 1.1 GB on the disk for the results.
- `report`: 72 seconds, with 2.4 GB of memory.

The copies were read from memory. Reading the real files from a disk takes longer. A few recordings run at a lower rate, because the start takes about a second.

`ecg-analysis --help` lists all commands, and `ecg-analysis analyze --help` lists all choices.

## Use your own recordings

Put your files into one folder:

```text
my-data/
  metadata.csv
  delineations.csv
  signals/a.csv
```

```bash
ecg-analysis analyze --csv-folder my-data
```

`metadata.csv` has one row for each recording:

```csv
record_id,patient_id,split,fs,leads
a,p1,train,500,"I,II"
```

- `split`: train, validation or test.
- `fs`: samples per second.
- `leads`: the names of the signal columns, in their order. Put commas between the names and quotes around the list.
- `patient_id`: you can leave this column out. Then each recording counts as one patient.

`delineations.csv` has one row for each beat:

```csv
record_id,beat_index,p_end,q_onset,q_offset,s_offset,t_onset,t_offset
a,0,80,100,,150,200,300
```

- `p_end`: the end of the P wave.
- `q_onset` and `s_offset`: the start and end of the QRS.
- `q_offset`: the end of the Q wave. If the cell is empty, the program finds it.
- `t_onset` and `t_offset`: the start and end of the T wave.
- `lead`: you can add this column. Then the row counts for that lead only.

These positions are sample numbers, counted from 0. `signals/a.csv` has one row for each sample and one column for each lead, in mV and without a header.

Save the files as UTF-8, with commas between the cells. In Excel, choose the file type "CSV UTF-8".

## Use your own boundaries for PTB-XL

A CSV file can replace the boundaries of PTB-XL+. Put it into the PTB-XL folder, here as `data/raw/ptb-xl/beat_annotations.csv`:

```csv
record_id,beat_index,lead,q_onset,q_offset,r_peak,s_offset,t_onset,t_offset
30,1,II,609,,644,668,743,826
```

Check it first, then use it:

```bash
python scripts/explore_ptbxl.py data/raw/ptb-xl --beats-csv beat_annotations.csv
ecg-analysis analyze --beats-csv beat_annotations.csv
```

The first command prints the number of recordings, the splits and the number of beats. It also lists beats with boundaries that cannot be used. The second command measures only the recordings in the file.

The columns are the same as in `delineations.csv`. The column `r_peak` is not needed.

## How it measures

- Baseline: the median of the PR segment. If there is no usable one, the median of the 20 ms before the QRS.
- Area: the signal minus the baseline, by the trapezoid rule, in mV·ms. Below the baseline it is negative.
- Q wave: from QRS onset to the point where the signal comes back to the baseline. Without a dip there is no Q wave, and its area is 0.
- Ratio: (T + Q) / QRS. It is undefined if the QRS parts above and below the baseline nearly cancel.
- Rejected beats: a beat is left out if its boundaries are missing or impossible, or if the signal is not level where the baseline is measured. The reason is stored and counted.
- Splits: folds 1 to 8 of PTB-XL are train, fold 9 is validation and fold 10 is test. PTB-XL recommends this for training and testing models.

[The definitions](docs/definitions.md) give every rule with its numbers.

## Read the report

Look at the single beats first. The grey lines are the boundaries, and they should fit the signal.

Then look at the ratio by lead:

- At 1, T + Q is as large as the QRS. Above 1 it is larger.
- Below 0, T + Q and the QRS point in different directions.
- The brackets hold the 95% interval. A wide interval means that there are too few patients.

Every patient counts once, however many beats there are. The tables say how many patients, recordings and beats each number rests on. The median is more reliable than the mean, because a few extreme ratios can pull the mean far away.

With the 30 recordings of `fetch`, the median ratio in lead II is 0.70, 1.11 and 1.08 in the three splits. In V1, V2 and V3 it is below 0, because QRS and T point in different directions there. The intervals are wide, so 30 recordings do not settle the question.

## Limits

- The areas are only as good as the boundaries. Those of PTB-XL+ come from a program, not from a person.
- In a check with 30 recordings, the QRS and T areas agree with two other programs as well as those two agree with each other. Durations agree less well. [The check](docs/validation.md) has the numbers.
- PTB-XL+ marks no T wave for the last beat of a recording. That beat is left out.
- The intervals show how much the choice of patients matters. They do not cover wrong boundaries.

## Results database

`data/ecg_analysis.db` is a SQLite file with three tables: `runs`, `records` and `beats`. A run keeps its settings, the program version and the place of the data. The same command on the same data replaces its earlier run, so nothing is stored twice.

With `--db` you can use another database. Its CSV files and reports go into a folder beside it, for example `data/local.db-results`. So two databases do not overwrite each other's files.

`analyze` creates the database if there is none. This command creates an empty one:

```bash
python scripts/init_db.py --db-path data/ecg_analysis.db
```

## Run the tests

```bash
python -m pip install -e ".[test]"
python -m pytest
```

## Data sources

PTB-XL 1.0.3 and PTB-XL+ 1.0.1 come from PhysioNet under the licence [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). If you publish results, cite both. [The note on the test data](tests/data/README.md) has the citations.
