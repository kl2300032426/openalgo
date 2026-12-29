"""
Atomic state persistence, emergency kill switch, and JSONL event journal
for the NIFTY & SENSEX Sweep + FVG strategy.
"""

from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass
from datetime import date, datetime
from pathlib import Path
from typing import Any

from sweep_fvg_signals import IST


@dataclass
class OpenTrade:
    market: str
    option_symbol: str
    option_exchange: str
    option_type: str
    quantity: int
    entry_premium: float
    index_stop: float
    index_target: float
    submitted_at: str
    option_stop_price: float = 0.0
    expected_entry_premium: float = 0.0
    status: str = "ENTERING"  # ENTERING until the fill is confirmed, then OPEN
    entry_order_id: str | None = None
    stop_order_id: str | None = None
    stop_attempts: int = 0
    exit_order_id: str | None = None
    exit_reason: str | None = None
    quote_failures: int = 0


def load_bot_state(state_file: Path) -> dict[str, Any] | None:
    """
    Load persisted strategy state from disk.
    A damaged JSON file intentionally raises so the bot never starts blind
    with an unmanaged open position.
    """
    if not state_file.exists():
        return None
    data = json.loads(state_file.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"Corrupt state file {state_file}: expected JSON object")
    return data


def save_bot_state(
    state_file: Path,
    *,
    current_date: date | None,
    trades_taken_today: int,
    realized_loss_today: float,
    seen_signal_keys: set[tuple[str, str, str]],
    open_trade: OpenTrade | None,
) -> None:
    """Atomically write strategy state using temp file + rename."""
    state_file.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "date": current_date.isoformat() if current_date else None,
        "trades": trades_taken_today,
        "loss": realized_loss_today,
        "seen": sorted(seen_signal_keys),
        "open_trade": asdict(open_trade) if open_trade else None,
    }
    tmp = state_file.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    tmp.replace(state_file)


def restore_open_trade(raw: dict[str, Any] | None) -> OpenTrade | None:
    if not raw:
        return None
    # Tolerate older saved state files that predate `expected_entry_premium`.
    known_fields = set(OpenTrade.__dataclass_fields__.keys())
    filtered = {k: v for k, v in raw.items() if k in known_fields}
    return OpenTrade(**filtered)


def is_emergency_stop_active(
    kill_switch_file: Path | None = None,
) -> tuple[bool, str]:
    """
    Emergency switch: blocks NEW entries while keeping any open trade managed.
    Triggered by either:
      - env var `PAUSE_NEW_ENTRIES=true` or `EMERGENCY_STOP=true`
      - existence of `kill_switch_file` on disk (touch to pause, delete to resume)
    """
    for env_name in ("EMERGENCY_STOP", "PAUSE_NEW_ENTRIES"):
        raw = os.getenv(env_name)
        if raw is not None and raw.strip().lower() in {"1", "true", "yes", "on"}:
            return True, f"env {env_name}=true"
    if kill_switch_file is not None and kill_switch_file.exists():
        return True, f"kill-switch file exists: {kill_switch_file.name}"
    return False, ""


class JournalLogger:
    """Append-only structured JSONL journal for daily reports and fill audits."""

    def __init__(self, journal_dir: Path, strategy_name: str) -> None:
        self.journal_dir = journal_dir
        self.strategy_name = strategy_name

    def path_for_date(self, day: date) -> Path:
        return self.journal_dir / f"sweep_fvg_journal_{day.isoformat()}.jsonl"

    def log(
        self,
        event: str,
        payload: dict[str, Any] | None = None,
        *,
        now_ist: datetime | None = None,
    ) -> None:
        ts = now_ist or datetime.now(IST)
        try:
            self.journal_dir.mkdir(parents=True, exist_ok=True)
            record: dict[str, Any] = {
                "timestamp": ts.isoformat(),
                "strategy": self.strategy_name,
                "event": event,
            }
            if payload:
                record.update(payload)
            path = self.path_for_date(ts.date())
            with path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(record, default=str) + "\n")
        except Exception as exc:
            print(f"[JOURNAL-ERR] Failed to write {event}: {exc}")
