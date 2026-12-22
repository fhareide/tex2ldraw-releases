"""Entry point of the packaged app: the UI with its control window."""
import sys

if sys.stdout is None or sys.stderr is None:  # windowed build: keep output in the logs folder (errlog.py)
    from tex2ldraw import errlog
    log = open(errlog.output_log(), "a", encoding="utf-8", buffering=1)
    sys.stdout = sys.stdout or log
    sys.stderr = sys.stderr or log

if __name__ == "__main__" and len(sys.argv) > 1 and sys.argv[1] == "cli":  # tex2ldraw cli ...: JSON for other programs
    from tex2ldraw.cli_tool import main as cli
    sys.exit(cli(sys.argv[2:]))

from tex2ldraw.ui.server import main

if __name__ == "__main__":
    main(["--window"] + [a for a in sys.argv[1:] if not a.startswith("-psn")])  # -psn_: old macOS Finder launch
