#!/bin/sh
# tex2ldraw launcher: sets up a private Python environment on first run, then opens the UI.
#   ./run.sh            start the UI
#   ./run.sh --update   reinstall the dependencies first (after updating the code)
set -e
cd "$(dirname "$0")"
if [ "$1" = "--update" ]; then rm -f .venv/.installed; shift; fi
if [ ! -x .venv/bin/python ]; then
  # macOS's own python3 is too old: take the first that is 3.10 or newer
  for py in python3 python3.14 python3.13 python3.12 python3.11 python3.10 /opt/homebrew/bin/python3 /usr/local/bin/python3 none; do
    "$py" -c 'import sys; sys.exit(sys.version_info < (3, 10))' 2>/dev/null && break
  done
  if [ "$py" = none ]; then echo "tex2ldraw needs Python 3.10 or newer. Get it from python.org."; exit 1; fi
  echo "Creating the Python environment in .venv with $py ..."
  "$py" -m venv .venv || { echo "Python's venv module is missing."; exit 1; }
fi
if [ ! -f .venv/.installed ]; then
  echo "Installing dependencies, this takes a minute the first time ..."
  .venv/bin/python -m pip install --upgrade pip >/dev/null
  .venv/bin/python -m pip install -e .
  touch .venv/.installed
fi
exec .venv/bin/python -m tex2ldraw.ui --window "$@"
