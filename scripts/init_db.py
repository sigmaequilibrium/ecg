#!/usr/bin/env python3
"""Create an empty results database, or leave an existing one as it is."""

import argparse
import sys
from pathlib import Path

from ecg_analysis import store
from ecg_analysis.cli import guarded


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db-path", type=Path, default=store.DEFAULT_DB)
    args = parser.parse_args()
    with store.connect(args.db_path, create=True):
        print(f"Initialized database at: {args.db_path}")
    return 0


if __name__ == "__main__":
    sys.exit(guarded(main))
