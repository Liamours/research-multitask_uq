"""External classification for the retrained `a3_dual_decoder_cbam` checkpoint.

Companion to `run_external_classification.py`, not an edit to it. That script's `--models` flag
already accepts arbitrary strings (no `argparse choices=`), so the only thing missing is the registry
patch: `resolve_lesion_model` is immune to import order (it re-imports `get_wbbs_model_spec` fresh
inside its own function body on every call, per `_retrained_a3_cbam.py`), so importing the patch
anywhere in this process before a model is actually resolved is enough. This wrapper does that, then
delegates straight to the original's `main()`, so every stage (`score-validation`, `score`,
`evaluate`) and every flag behaves identically to running the original directly.
"""
from __future__ import annotations

import sys
from pathlib import Path

_SCRIPTS_ROOT = str(Path(__file__).resolve().parent.parent)
if _SCRIPTS_ROOT not in sys.path:
    sys.path.insert(0, _SCRIPTS_ROOT)
import _retrained_a3_cbam  # noqa: E402  (side effect: patches the nnU-Net registry)

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_external_classification import main  # noqa: E402

if __name__ == "__main__":
    main()
