"""The command line: ecg-analysis demo, fetch, analyze, report and explore."""

from __future__ import annotations

import argparse
import os
import sys
from collections import Counter
from pathlib import Path

from . import EcgError, __version__
from .analysis import analyze
from .demo import run_demo
from .fetch import fetch
from .report import write_report
from .sources import SPLIT_NAMES, SPLITS, CsvFolder, PtbXl, lead_name
from .store import DEFAULT_DB

RAW = Path("data") / "raw"


def main(argv=None) -> int:
    args = _parser().parse_args(argv)
    return guarded(args.run, args)


def guarded(run, *args) -> int:
    """Run a command. A problem that the user can fix becomes one line, not a traceback."""
    try:
        return run(*args)
    except EcgError as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1
    except OSError as error:
        place = error.filename2 or error.filename
        text = f"{error.strerror or error} ({place})." if place else f"{error.strerror or error}."
        if os.name == "nt" and isinstance(error, PermissionError):
            text += " Is the file open in another program?"
        print(f"Error: {text}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("Stopped.", file=sys.stderr)
        return 130


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="ecg-analysis",
        description="Measure the areas of the Q wave, the QRS complex and the T wave, "
        "and compare T + Q with the QRS. For research, not for diagnosis.",
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    commands = parser.add_subparsers(title="commands", required=True, metavar="COMMAND")

    def command(name, run, text):
        added = commands.add_parser(name, help=text, description=text)
        added.set_defaults(run=run)
        return added

    demo = command("demo", _demo, "Make a small synthetic data set, analyze it and write a report.")
    demo.add_argument("--out", type=Path, default=Path("ecg-demo"), metavar="FOLDER",
                      help="a new folder, or an earlier demo (default: %(default)s)")

    get = command("fetch", _fetch, "Download a few real records from PhysioNet.")
    get.add_argument("--records", nargs="+", metavar="ID",
                     help="record ids and ranges such as 1-20 (default: 30 records, 10 per split)")
    get.add_argument("--out", type=Path, default=RAW, metavar="FOLDER",
                     help="folder for ptb-xl and ptb-xl-plus (default: %(default)s)")

    measure = command("analyze", _analyze, "Measure the wave areas and store them.")
    data = measure.add_argument_group("data")
    data.add_argument("--ptb-xl", type=Path, default=RAW / "ptb-xl", metavar="FOLDER",
                      help="folder with ptbxl_database.csv (default: %(default)s)")
    data.add_argument("--ptb-xl-plus", type=Path, default=RAW / "ptb-xl-plus", metavar="FOLDER",
                      help="folder with fiducial_points/ecgdeli (default: %(default)s)")
    boundaries = data.add_mutually_exclusive_group()
    boundaries.add_argument("--boundaries", choices=("global", "lead"), default="global",
                            help="PTB-XL+ boundaries: one set for all leads, or one per lead "
                            "(default: %(default)s)")
    boundaries.add_argument("--beats-csv", metavar="FILE",
                            help="take the boundaries from this CSV file, not from PTB-XL+")
    boundaries.add_argument("--csv-folder", type=Path, metavar="FOLDER",
                            help="your own data: metadata.csv, delineations.csv and signals/")
    choice = measure.add_argument_group("choice")
    choice.add_argument("--records", nargs="+", metavar="ID", help="record ids and ranges such as 1-100")
    choice.add_argument("--split", choices=SPLIT_NAMES, help="only this split")
    choice.add_argument("--leads", nargs="+", metavar="LEAD", type=lead_name, help="for example II V5")
    results = measure.add_argument_group("results")
    results.add_argument("--db", type=Path, default=DEFAULT_DB, metavar="FILE",
                         help="results database (default: %(default)s)")
    results.add_argument("--out", type=Path, metavar="FOLDER",
                         help="folder for the CSV files (default: data/processed, "
                         "or with another database: FILE-results)")

    write = command("report", _report, "Write statistics, figures and a Markdown report.")
    write.add_argument("--db", type=Path, default=DEFAULT_DB, metavar="FILE",
                       help="results database (default: %(default)s)")
    write.add_argument("--run", dest="run_id", type=int, metavar="NUMBER", help="default: the last run")
    write.add_argument("--show", nargs="+", metavar="ID",
                       help="records to draw beat by beat (default: the first of each split)")
    write.add_argument("--out", type=Path, metavar="FOLDER",
                       help="default: reports/run<NUMBER>, or with another database: FILE-results/run<NUMBER>")

    look = command("explore", _explore, "Count the records of PTB-XL and check a CSV file of boundaries.")
    look.add_argument("root", type=Path, metavar="FOLDER", help="folder with ptbxl_database.csv")
    look.add_argument("--beats-csv", metavar="FILE", help="boundaries, looked up in FOLDER first")
    return parser


def _demo(args) -> int:
    summary, report = run_demo(args.out)
    _print_summary(summary, args.out / "ecg_analysis.db")
    print(f"Report: {report}")
    return 0


def _fetch(args) -> int:
    failed = fetch(args.out, args.records)
    if failed:
        print(f"Records that failed: {' '.join(failed)}. Run the command again to go on.")
        return 1
    print(f"Done. The files are in {args.out}")
    return 0


def _analyze(args) -> int:
    if args.csv_folder:
        source = CsvFolder(args.csv_folder)
    elif args.beats_csv:
        source = PtbXl(args.ptb_xl, beats_csv=_find_beats_csv(args.ptb_xl, args.beats_csv))
    else:
        source = PtbXl(args.ptb_xl, args.ptb_xl_plus, per_lead=args.boundaries == "lead")
    split = SPLIT_NAMES[args.split] if args.split else None
    summary = analyze(source, args.db, args.out, args.records, split, args.leads)
    for note in source.notes:
        print(note)
    _print_summary(summary, args.db)
    return 0 if summary.analysed else 1


def _print_summary(summary, db: Path) -> None:
    rate = summary.analysed / summary.seconds
    speed = f"{rate:.0f}" if rate >= 10 else f"{rate:.1f}"
    print(f"Run {summary.run_id}. Records measured: {summary.analysed:,}, at {speed} per second")
    print(f"Beats, counted once per lead: {summary.beats:,}, of which rejected: {summary.rejected:,}")
    if summary.absent:
        print(f"Listed records without a signal file here: {summary.absent:,}")
    if summary.failed:
        print(f"Records that could not be read: {len(summary.failed):,}")
        for record_id, problem in summary.failed[:10]:
            print(f"  {record_id}: {problem}")
    print(f"Database: {db}")
    for path in summary.csv_paths:
        print(f"CSV: {path}")


def _report(args) -> int:
    print(f"Report: {write_report(args.db, args.out, args.run_id, args.show)}")
    return 0


def _explore(args) -> int:
    beats_csv = _find_beats_csv(args.root, args.beats_csv) if args.beats_csv else None
    source = PtbXl(args.root, beats_csv=beats_csv)
    splits = Counter(info.split for info in source.records)
    print(f"Records: {len(source.records):,}")
    print("By split:")
    for split in SPLITS:
        print(f"  {split}: {splits[split]:,}")
    if not beats_csv:
        return 0
    count, issues = source.check_beats()
    print(f"Beat annotations: {count:,}")
    print(f"Validation issues: {len(issues):,}")
    for issue in issues[:10]:
        print(f"  {issue}")
    for note in source.notes:
        print(note)
    return 0


def _find_beats_csv(root: Path, name: str) -> Path:
    """A plain file name is looked up in the PTB-XL folder first, then in the current one."""
    for path in (root / name, Path(name)):
        if path.is_file():
            return path
    raise EcgError(f"There is no file {name}, neither in {root} nor in the current folder.")
