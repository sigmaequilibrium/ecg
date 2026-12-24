#!/usr/bin/env python3
"""The same as: ecg-analysis explore FOLDER --beats-csv FILE"""

import sys

from ecg_analysis.cli import main

if __name__ == "__main__":
    sys.exit(main(["explore", *sys.argv[1:]]))
