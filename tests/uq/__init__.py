"""Test package setup: put the source tree and every script group on the import path.

`src` is on the path so the tests run against the working tree even in an environment where the
package has not been installed editable.

The script groups are there because a few tests import a script by bare module name to exercise a
helper defined in it. Scripts moved from one flat directory into
`scripts/{figures,uq,evaluation,analysis,data}/` on 2026-08-13, so the groups are discovered rather
than listed: a later regrouping needs no edit here.
"""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
SCRIPTS = ROOT / "scripts"

_candidates = [SRC]
if SCRIPTS.is_dir():
    _candidates += [group for group in sorted(SCRIPTS.iterdir())
                    if group.is_dir() and group.name != "__pycache__"]

for _candidate in _candidates:
    if str(_candidate) not in sys.path:
        sys.path.insert(0, str(_candidate))
