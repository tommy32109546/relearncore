# Copyright (c) 2026 Thomas David Forman.
# License: MIT. See LICENSE.md.
"""Shared wall-clock helpers for timestamped standalone ML run records."""

from datetime import datetime


def iso_now():
    """Local time with timezone offset, e.g. 2026-11-28T14:03:12-05:00."""
    return datetime.now().astimezone().isoformat(timespec="seconds")


def stamp(message=""):
    """Console prefix: [2026-11-28T14:03:12-05:00] message."""
    prefix = f"[{iso_now()}]"
    return f"{prefix} {message}" if message else prefix


def timed_record(started_at, finished_at, elapsed_seconds, **extra):
    """Small standard shape for a timestamped report section."""
    record = {
        "started_at": started_at,
        "finished_at": finished_at,
        "elapsed_seconds": round(elapsed_seconds, 2),
    }
    record.update(extra)
    return record
