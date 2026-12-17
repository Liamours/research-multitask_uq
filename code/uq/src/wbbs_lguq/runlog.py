"""Run logging for the scripts: same console output as before, plus a file that survives the run.

Before this module the 62 scripts carried 213 `print` calls and no logging, so once a terminal
scrolled away there was no record of which run produced which file, what arguments it had, or where
it wrote. Long jobs here run for hours, so that record is worth having.

Console output is deliberately unchanged: the console handler emits the bare message, so a converted
`print` looks exactly as it did. Everything extra goes to the file.

Each run writes `output/logs/<script stem>/<YYYYMMDD-HHMM>.log`, opening with a header that records
the script, its arguments, the resolved workspace, and the interpreter. A second run inside the same
minute appends to the same file rather than overwriting it, so nothing is lost.

Usage:

    from wbbs_lguq import runlog
    log = runlog.configure(__file__)
    log.info("started")

With argparse, so a caller can raise or lower verbosity without editing the script:

    parser = argparse.ArgumentParser()
    runlog.add_logging_arguments(parser)
    args = parser.parse_args()
    log = runlog.configure(__file__, args=args)
"""
from __future__ import annotations

import argparse
import datetime as _datetime
import logging
import sys
from pathlib import Path

from wbbs_lguq.paths import LOGS, WORKSPACE

__all__ = ["configure", "add_logging_arguments", "current_log_file", "LEVELS"]

LEVELS = ("DEBUG", "INFO", "WARNING", "ERROR")

_CONSOLE_FORMAT = "%(message)s"
_FILE_FORMAT = "%(asctime)s %(levelname)-7s %(message)s"
_TIME_FORMAT = "%H:%M:%S"

_log_files: dict[str, Path] = {}


def add_logging_arguments(parser: argparse.ArgumentParser) -> argparse.ArgumentParser:
    """Add `--log-level` and `--no-log-file`, the two knobs every script gets for free."""
    group = parser.add_argument_group("logging")
    group.add_argument("--log-level", default="INFO", choices=LEVELS,
                       help="Console verbosity. The file always records at DEBUG.")
    group.add_argument("--no-log-file", action="store_true",
                       help="Console only. Use for a throwaway run.")
    return parser


def current_log_file(script: str | Path) -> Path | None:
    """The file this run is writing to, or None when file logging is off."""
    return _log_files.get(Path(script).stem)


def configure(script: str | Path, args: argparse.Namespace | None = None,
              level: str | None = None, to_file: bool | None = None) -> logging.Logger:
    """Return the logger for one script, attaching a console and a file handler once.

    Explicit `level` and `to_file` win over the parsed `args`, which in turn win over the defaults.
    Calling twice returns the same logger without stacking handlers, so a script that is imported by
    another script does not double every line.
    """
    stem = Path(script).stem
    logger = logging.getLogger(f"wbbs.{stem}")
    if logger.handlers:
        return logger

    if level is None:
        level = getattr(args, "log_level", None) or "INFO"
    if to_file is None:
        to_file = not getattr(args, "no_log_file", False)

    logger.setLevel(logging.DEBUG)
    logger.propagate = False

    console = logging.StreamHandler(sys.stdout)
    console.setLevel(getattr(logging, level))
    console.setFormatter(logging.Formatter(_CONSOLE_FORMAT))
    logger.addHandler(console)

    if to_file:
        # Timestamps come from the clock at configure time, which is the run's identity. The minute
        # resolution follows the project's YYYYMMDD-HHMM naming rule; appending covers a rerun
        # inside the same minute.
        started = _datetime.datetime.now()
        directory = LOGS / stem
        directory.mkdir(parents=True, exist_ok=True)
        path = directory / f"{started:%Y%m%d-%H%M}.log"
        handler = logging.FileHandler(path, mode="a", encoding="utf-8")
        handler.setLevel(logging.DEBUG)
        handler.setFormatter(logging.Formatter(_FILE_FORMAT, datefmt=_TIME_FORMAT))
        logger.addHandler(handler)
        _log_files[stem] = path

        for line in (
            f"script    {Path(script).resolve()}",
            f"arguments {' '.join(sys.argv[1:]) or '(none)'}",
            f"workspace {WORKSPACE}",
            f"python    {sys.version.split()[0]}",
            f"started   {started:%Y-%m-%d %H:%M:%S}",
        ):
            handler.handle(logger.makeRecord(logger.name, logging.DEBUG, __file__, 0,
                                             line, (), None))

    return logger
