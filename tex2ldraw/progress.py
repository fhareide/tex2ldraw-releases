"""How far long work (fitting a part) has come, for the UI's progress bar.

The job that runs the work sets a reporter for its thread (reporting); the work, however deep,
marks its steps without a callback passed down every call. Each step owns a share of its
parent's range (share), so the bar runs 0 to 1 once whatever the steps nest into. Steps that
turn out not to be needed (a search a good fit skips) just leave the bar jumping ahead.

Without a reporter every call here does nothing.
"""
from __future__ import annotations

import threading
from contextlib import contextmanager

_local = threading.local()


class Cancelled(Exception):
    """The user stopped the work (raised at the next step it marks)."""


@contextmanager
def reporting(report, cancelled=lambda: False):
    """Run work on this thread with report(fraction 0-1, label) told how far it is.
    cancelled(): whether to stop it, checked at every step (raising Cancelled)."""
    _local.state = {"report": report, "cancelled": cancelled, "ranges": [(0.0, 1.0)], "at": 0.0, "label": ""}
    try:
        yield
    finally:
        _local.state = None


def _state():
    return getattr(_local, "state", None)


def _tell(st, at: float, label: str | None = None, check: bool = True) -> None:
    if check and st["cancelled"]():
        raise Cancelled("cancelled")
    at = max(st["at"], min(1.0, at))  # never backwards: a skipped step only jumps ahead
    if label is not None:
        st["label"] = label
    st["at"] = at
    st["report"](at, st["label"])


@contextmanager
def share(lo: float, hi: float, label: str | None = None):
    """The work inside takes lo..hi (0-1) of the current step's range, labelled label."""
    st = _state()
    if st is None:
        yield
        return
    a, b = st["ranges"][-1]
    st["ranges"].append((a + (b - a) * lo, a + (b - a) * hi))
    _tell(st, a + (b - a) * lo, label)
    try:
        yield
    finally:
        st["ranges"].pop()
    _tell(st, a + (b - a) * hi, check=False)  # what finished stays finished, even when cancelled meanwhile


@contextmanager
def no_cancel():
    """Work inside runs to its end even when the user cancels (stopping it halfway would
    leave things inconsistent); a cancel made meanwhile stops the work at the next step after."""
    st = _state()
    if st is None:
        yield
        return
    cancelled, st["cancelled"] = st["cancelled"], lambda: False
    try:
        yield
    finally:
        st["cancelled"] = cancelled


def restart(label: str) -> None:
    """A second piece of work found to be needed only now: the bar runs from the start again for it.
    Only outside every share (inside one, the bar keeps going as it is)."""
    st = _state()
    if st is not None and len(st["ranges"]) == 1:
        st["at"] = 0.0
        st["report"](0.0, label)
        st["label"] = label


def done(fraction: float, label: str | None = None) -> None:
    """The current step is fraction (0-1) of the way through."""
    st = _state()
    if st is not None:
        a, b = st["ranges"][-1]
        _tell(st, a + (b - a) * fraction, label)
