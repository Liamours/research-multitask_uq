"""Print live status/ETA for the resumable A2 uncertainty evaluation."""

from __future__ import annotations

import json
from wbbs_lguq.paths import WBBS_FILTERING
from wbbs_lguq import runlog

log = runlog.configure(__file__)


OUTPUT_ROOT = WBBS_FILTERING / "nnunet_multihead"


def _duration(value: object) -> str:
    if not isinstance(value, (float, int)):
        return "unknown"
    seconds = max(0, round(float(value)))
    hours, remainder = divmod(seconds, 3600)
    minutes, seconds = divmod(remainder, 60)
    return f"{hours:02d}:{minutes:02d}:{seconds:02d}"


def main() -> None:
    statuses: list[dict[str, object]] = []
    for path in sorted(OUTPUT_ROOT.rglob("status.json")):
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as error:
            raise RuntimeError(f"Invalid status artifact: {path}") from error
        statuses.append(
            {
                "run": str(path.parent.relative_to(OUTPUT_ROOT)),
                "state": payload.get("state", "unknown"),
                "progress": f"{payload.get('completed_cases', '?')}/{payload.get('total_cases', '?')}",
                "current_case": payload.get("current_case_id") or "-",
                "eta": _duration(payload.get("estimated_remaining_seconds")),
                "updated_utc": payload.get("updated_at_utc", "unknown"),
            }
        )
    log.info(json.dumps(statuses, indent=2))


if __name__ == "__main__":
    main()
