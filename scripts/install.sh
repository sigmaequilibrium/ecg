#!/usr/bin/env bash
# Create a virtual environment, install the package and set up the results database.
#   VENV_DIR  where the environment goes (default: .venv in this repository)
#   DB_PATH   the results database (default: data/ecg_analysis.db in this repository)
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
VENV_DIR="${VENV_DIR:-$ROOT_DIR/.venv}"
DB_PATH="${DB_PATH:-$ROOT_DIR/data/ecg_analysis.db}"

# Windows can have a python3 that only opens the Store, so try each name out.
find_python() {
  local name
  for name in python3 python py; do
    if "$name" -c 'import sys; sys.exit(sys.version_info < (3, 10))' >/dev/null 2>&1; then
      echo "$name"
      return
    fi
  done
  echo "Python 3.10 or later is needed, but python3, python and py do not start one." >&2
  return 1
}

# The environment keeps its programs in bin, or in Scripts on Windows.
venv_python() {
  local path
  for path in "$VENV_DIR/bin/python" "$VENV_DIR/Scripts/python.exe"; do
    if [ -x "$path" ]; then
      echo "$path"
      return
    fi
  done
  echo "There is no Python in $VENV_DIR." >&2
  return 1
}

PYTHON="$(find_python)"
"$PYTHON" -m venv "$VENV_DIR"
VENV_DIR="$(cd "$VENV_DIR" && pwd)"
VENV_PYTHON="$(venv_python)"

"$VENV_PYTHON" -m pip install --upgrade pip
(cd "$ROOT_DIR" && "$VENV_PYTHON" -m pip install -e ".[wfdb]")

mkdir -p "$ROOT_DIR/data/raw" "$ROOT_DIR/data/processed" "$ROOT_DIR/reports"
"$VENV_PYTHON" "$ROOT_DIR/scripts/init_db.py" --db-path "$DB_PATH"

echo
echo "Install/setup complete"
echo "- virtualenv: $VENV_DIR"
echo "- database:   $DB_PATH"
if [ "$DB_PATH" != "$ROOT_DIR/data/ecg_analysis.db" ]; then
  echo "Name this database in later commands, for example: ecg-analysis analyze --db \"$DB_PATH\""
fi
echo "Activate the environment with: source \"${VENV_PYTHON%/*}/activate\""
