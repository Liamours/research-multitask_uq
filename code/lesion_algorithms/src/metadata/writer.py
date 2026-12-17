from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def write_metadata(save_dir: str | Path, run_name: str, payload: dict[str, Any]) -> str:
    root = Path(save_dir).resolve()
    root.mkdir(parents=True, exist_ok=True)
    path = root / f"{run_name}.json"
    payload_to_write = dict(payload)
    payload_to_write["metadata_path"] = str(path)
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(payload_to_write, handle, indent=2, ensure_ascii=True)
    return str(path)
