"""Visible, restart-safe progress reporting for long sequential evaluations."""

from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
import sys
from time import monotonic, sleep

from tqdm import tqdm


class CaseProgressReporter:
    """Write live JSON status and a tqdm bar for one resumable case loop."""

    def __init__(
        self,
        *,
        status_path: Path | str,
        label: str,
        total_cases: int,
        completed_cases: int,
    ) -> None:
        if total_cases <= 0 or not 0 <= completed_cases <= total_cases:
            raise ValueError("completed_cases must be between zero and total_cases.")
        self.status_path = Path(status_path)
        self.label = label
        self.total_cases = total_cases
        self.initial_completed = completed_cases
        self.completed_cases = completed_cases
        self.current_case_id: str | None = None
        self.started = monotonic()
        self.bar = tqdm(
            total=total_cases,
            initial=completed_cases,
            desc=label,
            unit="case",
            file=sys.stdout,
            dynamic_ncols=True,
            mininterval=10.0,
        )
        self._write_status("running")

    @staticmethod
    def _utc_now() -> str:
        return datetime.now(timezone.utc).isoformat()

    @staticmethod
    def _format_duration(seconds: float | None) -> str:
        if seconds is None:
            return "unknown"
        rounded = max(0, round(seconds))
        hours, remainder = divmod(rounded, 3600)
        minutes, seconds_value = divmod(remainder, 60)
        return f"{hours:02d}:{minutes:02d}:{seconds_value:02d}"

    def _status_payload(self, state: str) -> dict[str, object]:
        elapsed = monotonic() - self.started
        newly_completed = self.completed_cases - self.initial_completed
        rate = None if newly_completed == 0 else newly_completed / elapsed
        eta = None if rate is None else (self.total_cases - self.completed_cases) / rate
        return {
            "state": state,
            "label": self.label,
            "current_case_id": self.current_case_id,
            "completed_cases": self.completed_cases,
            "total_cases": self.total_cases,
            "fraction_complete": self.completed_cases / self.total_cases,
            "elapsed_seconds": elapsed,
            "cases_per_hour": None if rate is None else rate * 3600.0,
            "estimated_remaining_seconds": eta,
            "updated_at_utc": self._utc_now(),
        }

    def _write_status(self, state: str) -> None:
        self.status_path.parent.mkdir(parents=True, exist_ok=True)
        temporary = self.status_path.with_suffix(".tmp")
        temporary.write_text(
            json.dumps(self._status_payload(state), indent=2, sort_keys=True),
            encoding="utf-8",
        )
        # Windows can briefly hold a read handle on a status file (for example,
        # while it is being inspected). Retrying preserves restart-safe scoring
        # instead of aborting a long evaluation over a transient lock.
        for attempt in range(10):
            try:
                temporary.replace(self.status_path)
                return
            except PermissionError:
                if attempt == 9:
                    raise
                sleep(0.1 * (attempt + 1))

    def on_case_start(self, case_id: str, completed_cases: int, total_cases: int) -> None:
        self._validate_event(completed_cases, total_cases)
        self.current_case_id = case_id
        self._write_status("running")

    def on_case_complete(self, case_id: str, completed_cases: int, total_cases: int) -> None:
        self._validate_event(completed_cases, total_cases)
        self.current_case_id = case_id
        self.bar.update(completed_cases - self.completed_cases)
        self.completed_cases = completed_cases
        payload = self._status_payload("running")
        eta = payload["estimated_remaining_seconds"]
        self.bar.set_postfix_str(f"eta={self._format_duration(eta if isinstance(eta, float) else None)}")
        self._write_status("running")
        if completed_cases == self.total_cases or completed_cases == self.initial_completed + 1 or completed_cases % 5 == 0:
            self.bar.write(
                f"PROGRESS {self.label}: {completed_cases}/{self.total_cases}; "
                f"elapsed={self._format_duration(float(payload['elapsed_seconds']))}; "
                f"eta={self._format_duration(eta if isinstance(eta, float) else None)}; "
                f"last_case={case_id}"
            )

    def _validate_event(self, completed_cases: int, total_cases: int) -> None:
        if total_cases != self.total_cases or not self.completed_cases <= completed_cases <= total_cases:
            raise ValueError("Invalid progress callback event.")

    def close(self, *, successful: bool) -> None:
        state = "completed" if successful else "failed"
        if successful:
            self.current_case_id = None
        self._write_status(state)
        self.bar.close()
