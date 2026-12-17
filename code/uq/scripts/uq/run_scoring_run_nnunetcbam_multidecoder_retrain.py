"""The eight-method uncertainty sweep for the retrained `a3_dual_decoder_cbam` checkpoint.

Companion to `python -m wbbs_lguq.evaluation.scoring_run`, not an edit to it. That module's
`--models` flag already accepts arbitrary strings, and its own model resolution goes through
`resolve_lesion_model`, which is immune to import order (see `_retrained_a3_cbam.py`). The only thing
missing to run it for this model is the `GRADIENT_TARGETS` entry, added directly to `scoring_run.py`
(owner-authorized, logged in `context/general/session-coordination.md`), and this process needing the
registry patch applied before scoring starts. This wrapper does that, then delegates straight to the
module's own `main()`.
"""
from __future__ import annotations

import sys
from pathlib import Path

_SCRIPTS_ROOT = str(Path(__file__).resolve().parent.parent)
if _SCRIPTS_ROOT not in sys.path:
    sys.path.insert(0, _SCRIPTS_ROOT)
import _retrained_a3_cbam  # noqa: E402  (side effect: patches the nnU-Net registry)

from wbbs_lguq.evaluation.scoring_run import main  # noqa: E402

if __name__ == "__main__":
    main()
