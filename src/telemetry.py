"""Atomic heartbeat and structured telemetry logging for Colab -> Drive monitoring."""
from __future__ import annotations

import json
import os
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict


class HeartbeatLogger:
    """Writes atomic heartbeat.json and append-only JSONL logs to Google Drive."""

    def __init__(self, run_dir: str | Path, run_id: str, phase: str) -> None:
        self.run_dir = Path(run_dir)
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.run_id = run_id
        self.phase = phase
        self.heartbeat_path = self.run_dir / "heartbeat.json"
        self.events_path = self.run_dir / f"{run_id}_events.jsonl"
        self.start_time = time.time()

    def update(
        self,
        status: str,
        step: str,
        metrics: Dict[str, Any] | None = None,
        note: str = "",
    ) -> Dict[str, Any]:
        payload = {
            "run_id": self.run_id,
            "phase": self.phase,
            "status": status,
            "step": step,
            "note": note,
            "elapsed_sec": round(time.time() - self.start_time, 2),
            "utc_timestamp": datetime.now(timezone.utc).isoformat(),
            "metrics": metrics or {},
        }
        tmp_path = self.heartbeat_path.with_suffix(".tmp")
        tmp_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        os.replace(tmp_path, self.heartbeat_path)
        with self.events_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(payload) + "\n")
        return payload
