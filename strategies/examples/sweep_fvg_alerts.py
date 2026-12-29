"""
Rate-limited, fail-safe phone alert dispatcher for OpenAlgo strategies.

Uses ONLY verified OpenAlgo SDK notification methods (`telegram`, `whatsapp`,
`discord`, `slack`) plus an optional HTTPS/HTTP webhook (`ALERT_WEBHOOK_URL`,
e.g. ntfy.sh or custom phone push relay). Alert failures NEVER raise into or
block position management.
"""

from __future__ import annotations

import json
import os
import time as time_mod
import urllib.request
from typing import Any, Callable


class AlertNotifier:
    """Send rate-limited alerts for critical strategy events."""

    def __init__(
        self,
        client: Any | None = None,
        strategy_name: str = "NIFTY_SENSEX_SWEEP_FVG",
        channels: list[str] | None = None,
        cooldown_seconds: float | None = None,
        telegram_username: str | None = None,
        whatsapp_to: str | None = None,
        whatsapp_username: str | None = None,
        webhook_url: str | None = None,
        journal_hook: Callable[[str, str, str], None] | None = None,
        clock: Callable[[], float] = time_mod.monotonic,
    ) -> None:
        self.client = client
        self.strategy_name = strategy_name
        raw_channels = (
            ",".join(channels)
            if channels is not None
            else os.getenv("ALERT_CHANNELS", "log")
        )
        self.channels = [c.strip().lower() for c in raw_channels.split(",") if c.strip()]
        self.cooldown_seconds = (
            float(cooldown_seconds)
            if cooldown_seconds is not None
            else float(os.getenv("ALERT_COOLDOWN_SECONDS", "300"))
        )
        self.telegram_username = (
            telegram_username
            if telegram_username is not None
            else os.getenv("ALERT_TELEGRAM_USERNAME", "").strip()
        )
        self.whatsapp_to = (
            whatsapp_to
            if whatsapp_to is not None
            else os.getenv("ALERT_WHATSAPP_TO", "").strip()
        )
        self.whatsapp_username = (
            whatsapp_username
            if whatsapp_username is not None
            else os.getenv("ALERT_WHATSAPP_USERNAME", "").strip()
        )
        self.webhook_url = (
            webhook_url
            if webhook_url is not None
            else os.getenv("ALERT_WEBHOOK_URL", "").strip()
        )
        self.journal_hook = journal_hook
        self._clock = clock
        self._last_sent: dict[str, float] = {}

    def _should_send(self, event_key: str, bypass_cooldown: bool = False) -> bool:
        if bypass_cooldown or self.cooldown_seconds <= 0:
            return True
        now = self._clock()
        prev = self._last_sent.get(event_key)
        if prev is not None and (now - prev) < self.cooldown_seconds:
            return False
        self._last_sent[event_key] = now
        return True

    def notify(
        self,
        event: str,
        message: str,
        *,
        severity: str = "HIGH",
        dedupe_key: str | None = None,
        bypass_cooldown: bool = False,
    ) -> list[str]:
        """
        Dispatch an alert to configured channels. Never raises.
        Returns list of channels that accepted delivery (excluding skipped duplicates).
        """
        key = dedupe_key or event
        if not self._should_send(key, bypass_cooldown=bypass_cooldown):
            return []

        formatted = f"[{self.strategy_name}][{severity}][{event}] {message}"
        delivered: list[str] = []

        if self.journal_hook is not None:
            try:
                self.journal_hook(event, severity, message)
            except Exception as exc:
                print(f"[ALERT-ERR] journal_hook failed: {exc}")

        for ch in self.channels:
            try:
                if ch == "log":
                    print(f"[PHONE-ALERT] {formatted}", flush=True)
                    delivered.append("log")
                elif ch == "telegram" and self.client is not None and self.telegram_username:
                    resp = self.client.telegram(
                        username=self.telegram_username,
                        message=formatted,
                        priority=1 if severity in {"CRITICAL", "HIGH"} else 5,
                    )
                    if isinstance(resp, dict) and resp.get("status") == "success":
                        delivered.append("telegram")
                    else:
                        print(f"[ALERT-ERR] telegram failed: {resp}")
                elif ch == "whatsapp" and self.client is not None and (
                    self.whatsapp_to or self.whatsapp_username
                ):
                    kw: dict[str, Any] = {"message": formatted, "wait_for_delivery": False}
                    if self.whatsapp_to:
                        kw["to"] = self.whatsapp_to
                    if self.whatsapp_username:
                        kw["username"] = self.whatsapp_username
                    resp = self.client.whatsapp(**kw)
                    if isinstance(resp, dict) and resp.get("status") == "success":
                        delivered.append("whatsapp")
                    else:
                        print(f"[ALERT-ERR] whatsapp failed: {resp}")
                elif ch == "discord" and self.client is not None:
                    resp = self.client.discord(formatted, wait_for_delivery=False)
                    if isinstance(resp, dict) and resp.get("status") == "success":
                        delivered.append("discord")
                    else:
                        print(f"[ALERT-ERR] discord failed: {resp}")
                elif ch == "slack" and self.client is not None:
                    resp = self.client.slack(formatted, wait_for_delivery=False)
                    if isinstance(resp, dict) and resp.get("status") == "success":
                        delivered.append("slack")
                    else:
                        print(f"[ALERT-ERR] slack failed: {resp}")
                elif ch == "webhook" and self.webhook_url:
                    self._post_webhook(formatted)
                    delivered.append("webhook")
            except Exception as exc:
                print(f"[ALERT-ERR] channel={ch} raised: {exc}")

        return delivered

    def _post_webhook(self, text: str) -> None:
        # Plain text works natively with ntfy.sh; JSON also accepted by custom relays.
        body = json.dumps({"text": text, "strategy": self.strategy_name}).encode("utf-8")
        req = urllib.request.Request(
            self.webhook_url,
            data=body,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=5):
            pass
