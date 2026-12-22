#!/bin/sh
# tex2ldraw launcher: sets up a private Python environment on first run, then opens the UI.
#   ./run.sh            start the UI
#   ./run.sh --update   reinstall the dependencies first (after updating the code)
set -e
cd "$(dirname "$0")"
if [ "$1" = "--update" ]; then rm -f .venv/.installed; shift; fi
if [ ! -x .venv/bin/python ]; then
  echo "Creating the Python environment in .venv ..."
  python3 -m venv .venv || { echo "Python 3.10 or newer is needed (python3 with the venv module)."; exit 1; }
fi
if [ ! -f .venv/.installed ]; then
  echo "Installing dependencies, this takes a minute the first time ..."
  .venv/bin/python -m pip install --upgrade pip >/dev/null
  .venv/bin/python -m pip install -e .
  touch .venv/.installed
fi
exec .venv/bin/python -m tex2ldraw.ui --window "$@"
