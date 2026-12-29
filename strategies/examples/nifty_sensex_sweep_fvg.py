#!/usr/bin/env python
"""
NIFTY & SENSEX Liquidity-Sweep + FVG Retest Options Strategy (Analyzer Mode Only)
=================================================================================
Thin orchestrator composing focused modules:
    - sweep_fvg_signals.py       : causal levels, sweeps, FVGs, signals
    - sweep_fvg_risk.py          : lot sizing, 20% stop math, charges, filters
    - sweep_fvg_state.py         : atomic state file, emergency switch, journal
    - sweep_fvg_orders.py        : verified OpenAlgo SDK gateway (None = unknown)
    - sweep_fvg_alerts.py        : rate-limited phone alerts (fail-safe)
    - sweep_fvg_recorder.py      : standalone real option bid/ask/LTP recorder
    - sweep_fvg_daily_report.py  : daily fill/skip/charges/P&L report generator

All public helpers and dataclasses are re-exported here so existing imports
(including `backtest_nifty_sensex_sweep_fvg.py` and tests) keep working.
"""

from __future__ import annotations

import os
import sys
import time as time_mod
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any

# Ensure sibling modules resolve cleanly when run directly by OpenAlgo's /python host
_SCRIPT_DIR = Path(__file__).resolve().parent
if str(_SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPT_DIR))

from sweep_fvg_alerts import AlertNotifier  # noqa: E402,F401
from sweep_fvg_orders import DONE_DEAD, RESTING, OrderGateway  # noqa: E402,F401
from sweep_fvg_risk import (  # noqa: E402,F401
    BROKERAGE_PER_ORDER,
    DEFAULT_CHARGES_SLIPPAGE_BUFFER,
    DEFAULT_ENABLE_SPREAD_FILTER,
    DEFAULT_EXIT_TIME,
    DEFAULT_LAST_ENTRY_TIME,
    DEFAULT_MAX_LOSS_PER_DAY,
    DEFAULT_MAX_SPREAD_PCT,
    DEFAULT_MAX_TRADES_PER_DAY,
    DEFAULT_PROTECT_STOP_PCT,
    DEFAULT_SKIP_EXPIRY_DAY,
    DEFAULT_SLIPPAGE_PCT,
    EXCH_TXN_BFO,
    EXCH_TXN_NFO,
    GST_RATE,
    SEBI_FEE_RATE,
    STAMP_BUY_RATE,
    STT_SELL_RATE,
    TICK,
    check_spread_filter,
    compute_net_trade_pnl,
    compute_position_lots,
    compute_protected_lots,
    compute_protective_stop_price,
    indian_option_roundtrip_charges,
    is_expiry_day,
    parse_bool_env as _parse_bool_env,
    round_tick,
)
from sweep_fvg_signals import (  # noqa: E402,F401
    CANDLE_MINUTES,
    DEFAULT_MAX_WAIT_BARS,
    DEFAULT_MIN_RR,
    IST,
    MAJOR_SOURCES,
    MARKET_OPEN_TIME,
    MARKET_SPECS,
    SWING_LOOKBACK,
    LiquidityLevel,
    PendingSetup,
    Signal,
    detect_signals_for_day,
    extract_strike_from_symbol,
    filter_closed_candles,
    find_confirmed_swings,
    format_expiry_for_option_api,
    format_signal_report,
    normalize_ohlc,
    parse_expiry_dt,
    parse_hhmm,
)
from sweep_fvg_state import (  # noqa: E402,F401
    JournalLogger,
    OpenTrade,
    is_emergency_stop_active,
    load_bot_state,
    restore_open_trade,
    save_bot_state,
)

# Backwards-compatible alias
DEFAULT_POLL_SECONDS = 15


class SweepFVGAnalyzerBot:
    def __init__(self) -> None:
        from openalgo import api  # Imported here so backtest/tests need no live client

        api_key = os.getenv("OPENALGO_API_KEY", "").strip()
        if not api_key:
            raise RuntimeError("OPENALGO_API_KEY is not set.")

        self.host = os.getenv("HOST_SERVER") or os.getenv("OPENALGO_HOST", "http://127.0.0.1:5000")
        self.ws_url = os.getenv("WEBSOCKET_URL") or (
            f"ws://{os.getenv('WEBSOCKET_HOST', '127.0.0.1')}:{os.getenv('WEBSOCKET_PORT', '8765')}"
        )
        self.strategy_name = os.getenv("STRATEGY_NAME", "NIFTY_SENSEX_SWEEP_FVG")
        self.product = os.getenv("PRODUCT", "MIS")
        self.min_rr = float(os.getenv("MIN_RR", str(DEFAULT_MIN_RR)))
        self.max_trades_per_day = int(os.getenv("MAX_TRADES_PER_DAY", str(DEFAULT_MAX_TRADES_PER_DAY)))
        self.max_wait_bars = int(os.getenv("MAX_WAIT_BARS", str(DEFAULT_MAX_WAIT_BARS)))
        self.entry_mode = os.getenv("ENTRY_MODE", "fvg_retest").strip().lower()
        self.sweep_scope = os.getenv("SWEEP_SCOPE", "all").strip().lower()
        self.target_mode = os.getenv("TARGET_MODE", "all").strip().lower()
        raw_fixed_rr = os.getenv("FIXED_RR_TARGET", "").strip()
        self.fixed_rr_target = float(raw_fixed_rr) if raw_fixed_rr else None
        if self.entry_mode not in {"fvg_retest", "direct_sweep"}:
            raise RuntimeError(f"Unsupported ENTRY_MODE={self.entry_mode}")
        if self.sweep_scope not in {"all", "major"}:
            raise RuntimeError(f"Unsupported SWEEP_SCOPE={self.sweep_scope}")
        if self.target_mode not in {"all", "major"}:
            raise RuntimeError(f"Unsupported TARGET_MODE={self.target_mode}")
        self.poll_seconds = int(os.getenv("POLL_SECONDS", str(DEFAULT_POLL_SECONDS)))
        self.exit_time = parse_hhmm(os.getenv("EXIT_TIME", DEFAULT_EXIT_TIME))
        self.last_entry_time = parse_hhmm(os.getenv("LAST_ENTRY_TIME", DEFAULT_LAST_ENTRY_TIME))
        self.dry_run_only = _parse_bool_env("DRY_RUN_ONLY", False)

        env_max_loss = os.getenv("MAX_LOSS_PER_DAY")
        if env_max_loss is None:
            self.max_loss_per_day = DEFAULT_MAX_LOSS_PER_DAY
        else:
            raw_max_loss = env_max_loss.strip()
            if not raw_max_loss:
                raise RuntimeError(
                    "MAX_LOSS_PER_DAY is blank. Set MAX_LOSS_PER_DAY (positive INR amount) or unset for default 2000."
                )
            self.max_loss_per_day = float(raw_max_loss)
        if self.max_loss_per_day <= 0:
            raise RuntimeError(f"MAX_LOSS_PER_DAY must be > 0, got {self.max_loss_per_day}")

        if self.max_trades_per_day < 1:
            raise RuntimeError(f"MAX_TRADES_PER_DAY must be >= 1, got {self.max_trades_per_day}")

        self.protect_stop_pct = float(os.getenv("PROTECT_STOP_PCT", str(DEFAULT_PROTECT_STOP_PCT)))
        if not (0.0 < self.protect_stop_pct < 100.0):
            raise RuntimeError(f"PROTECT_STOP_PCT must be in (0, 100), got {self.protect_stop_pct}")

        self.charges_slippage_buffer = float(
            os.getenv("CHARGES_SLIPPAGE_BUFFER", str(DEFAULT_CHARGES_SLIPPAGE_BUFFER))
        )
        if self.charges_slippage_buffer < 0:
            raise RuntimeError(
                f"CHARGES_SLIPPAGE_BUFFER must be >= 0, got {self.charges_slippage_buffer}"
            )

        self.slippage_pct = float(os.getenv("SLIPPAGE_PCT", str(DEFAULT_SLIPPAGE_PCT)))
        if self.slippage_pct < 0:
            raise RuntimeError(f"SLIPPAGE_PCT must be >= 0, got {self.slippage_pct}")

        self.enable_spread_filter = _parse_bool_env("ENABLE_SPREAD_FILTER", DEFAULT_ENABLE_SPREAD_FILTER)
        self.max_spread_pct = float(os.getenv("MAX_SPREAD_PCT", str(DEFAULT_MAX_SPREAD_PCT)))
        if self.max_spread_pct <= 0:
            raise RuntimeError(f"MAX_SPREAD_PCT must be > 0, got {self.max_spread_pct}")

        self.skip_expiry_day = _parse_bool_env("SKIP_EXPIRY_DAY", DEFAULT_SKIP_EXPIRY_DAY)

        self.max_signal_age = int(os.getenv("MAX_SIGNAL_AGE_SECONDS", "90"))
        self.entry_timeout = int(os.getenv("ENTRY_TIMEOUT_SECONDS", "30"))
        if self.max_signal_age <= 0 or self.entry_timeout <= 0:
            raise RuntimeError("MAX_SIGNAL_AGE_SECONDS and ENTRY_TIMEOUT_SECONDS must be > 0.")

        self.state_file = Path(
            os.getenv("STATE_FILE") or Path(__file__).with_name(f"{self.strategy_name}_state.json")
        )
        self.kill_switch_file = Path(
            os.getenv("KILL_SWITCH_FILE")
            or self.state_file.with_name(f"{self.strategy_name}.PAUSE")
        )
        self.journal = JournalLogger(
            journal_dir=Path(os.getenv("JOURNAL_DIR") or self.state_file.parent),
            strategy_name=self.strategy_name,
        )

        requested = [m.strip().upper() for m in os.getenv("MARKETS", "NIFTY,SENSEX").split(",") if m.strip()]
        invalid = [m for m in requested if m not in MARKET_SPECS]
        if invalid:
            raise RuntimeError(f"Unsupported MARKETS={invalid}. Allowed: {list(MARKET_SPECS)}")
        self.markets = requested

        self.client = api(api_key=api_key, host=self.host, ws_url=self.ws_url)
        self.gateway = OrderGateway(self.client, self.strategy_name, self.product)
        self.alerts = AlertNotifier(
            client=self.client,
            strategy_name=self.strategy_name,
            journal_hook=lambda ev, sev, msg: self.journal.log(
                "alert", {"alert_event": ev, "severity": sev, "message": msg}
            ),
        )

        # Daily state
        self.current_date: date | None = None
        self.trades_taken_today = 0
        self.realized_loss_today = 0.0
        self.seen_signal_keys: set[tuple[str, str, str]] = set()
        self.open_trade: OpenTrade | None = None
        self._load_state()

        print(f"[INIT] {self.strategy_name} | Host={self.host} | Markets={self.markets}")
        print(
            f"[INIT] MaxLoss/Day=Rs.{self.max_loss_per_day:,.2f} | Buffer=Rs.{self.charges_slippage_buffer:,.2f} | "
            f"ProtectStop={self.protect_stop_pct:g}% | Slippage/side={self.slippage_pct:g}% | "
            f"MinRR={self.min_rr:.2f} | MaxTrades/Day={self.max_trades_per_day} | "
            f"SpreadFilter={'ON' if self.enable_spread_filter else 'OFF'}(<={self.max_spread_pct:g}%) | "
            f"SkipExpiryDay={'ON' if self.skip_expiry_day else 'OFF'} | "
            f"KillSwitch={self.kill_switch_file.name} | "
            f"LastEntry={self.last_entry_time.strftime('%H:%M')} | "
            f"Exit={self.exit_time.strftime('%H:%M')} IST | DryRunOnly={self.dry_run_only}"
        )

    # ----- state persistence -----

    def _load_state(self) -> None:
        data = load_bot_state(self.state_file)
        if data is None:
            return
        self.current_date = date.fromisoformat(data["date"]) if data.get("date") else None
        self.trades_taken_today = data.get("trades", 0)
        self.realized_loss_today = data.get("loss", 0.0)
        self.seen_signal_keys = {tuple(k) for k in data.get("seen", [])}
        self.open_trade = restore_open_trade(data.get("open_trade"))
        print(f"[STATE] Restored from {self.state_file}")

    def _save_state(self) -> None:
        save_bot_state(
            self.state_file,
            current_date=self.current_date,
            trades_taken_today=self.trades_taken_today,
            realized_loss_today=self.realized_loss_today,
            seen_signal_keys=self.seen_signal_keys,
            open_trade=self.open_trade,
        )

    def _reset_day_if_needed(self, today: date) -> None:
        if self.current_date != today:
            self.current_date = today
            self.trades_taken_today = 0
            self.realized_loss_today = 0.0
            self.seen_signal_keys.clear()
            self._save_state()
            print(f"[DAY] Reset daily counters for {today.isoformat()}")

    def _log_skip(self, now: datetime, reason: str, market: str = "", detail: str = "") -> None:
        self.journal.log(
            "skip",
            {"market": market, "reason": reason, "detail": detail},
            now_ist=now,
        )

    # ----- thin delegates (kept for backwards compatibility with existing callers/tests) -----

    def _require_analyzer_mode(self) -> bool:
        ok = self.gateway.require_analyzer_mode()
        if not ok:
            self.alerts.notify(
                "analyzer_refused",
                "Analyzer Mode could not be verified or live mode was detected; trading paused.",
                severity="CRITICAL",
            )
        return ok

    def _check_available_funds(self, required_cash: float) -> tuple[bool, float | None, str]:
        return self.gateway.check_available_funds(required_cash)

    def _has_broker_open_position(self) -> bool:
        return self.gateway.has_broker_open_position()

    def _get_nearest_expiry(self, market: str) -> str | None:
        return self.gateway.nearest_expiry(market)

    def _resolve_atm_option(self, market: str, option_type: str, expiry_code: str) -> dict[str, Any] | None:
        return self.gateway.resolve_atm_option(market, option_type, expiry_code)

    def _fetch_closed_5m(self, market: str, now_ist: datetime) -> tuple[Any, Any]:
        return self.gateway.fetch_closed_5m(market, now_ist)

    def _call(self, name: str, **kwargs: Any) -> dict[str, Any] | None:
        return self.gateway.call(name, **kwargs)

    def _order(self, order_id: str) -> tuple[str, float]:
        return self.gateway.order_status(order_id)

    def _position_qty(self, trade: OpenTrade) -> int | None:
        return self.gateway.position_qty(trade)

    def _ltp(self, symbol: str, exchange: str) -> float | None:
        return self.gateway.ltp(symbol, exchange)

    def _resting_sells(self, trade: OpenTrade) -> list[str] | None:
        return self.gateway.resting_sells(trade)

    # ----- trade lifecycle -----

    def _finish(self, exit_price: float, reason: str, now_ist: datetime | None = None) -> None:
        trade = self.open_trade
        assert trade is not None
        gross_pnl, est_charges, est_slippage, net_pnl = compute_net_trade_pnl(
            entry_premium=trade.entry_premium,
            exit_price=exit_price,
            quantity=trade.quantity,
            exchange=trade.option_exchange,
            slippage_pct=self.slippage_pct,
        )
        self.realized_loss_today += max(0.0, -net_pnl)
        print(
            f"[CLOSED] {trade.option_symbol} | {reason} | entry={trade.entry_premium:.2f} "
            f"exit={exit_price:.2f} | Gross=Rs.{gross_pnl:,.2f} Charges~={est_charges:,.2f} "
            f"Slip~={est_slippage:,.2f} | NetPnL=Rs.{net_pnl:,.2f} | "
            f"RealizedLossToday=Rs.{self.realized_loss_today:,.2f}"
        )
        self.journal.log(
            "trade_closed",
            {
                "symbol": trade.option_symbol,
                "market": trade.market,
                "reason": reason,
                "quantity": trade.quantity,
                "expected_entry_premium": trade.expected_entry_premium or trade.entry_premium,
                "entry_premium": trade.entry_premium,
                "exit_price": exit_price,
                "gross_pnl": gross_pnl,
                "charges": est_charges,
                "slippage": est_slippage,
                "net_pnl": net_pnl,
                "realized_loss_today": self.realized_loss_today,
            },
            now_ist=now_ist,
        )
        self.open_trade = None

    def _confirm_entry(self, now: datetime) -> None:
        trade = self.open_trade
        assert trade is not None
        status, avg = self._order(trade.entry_order_id) if trade.entry_order_id else ("", 0.0)
        age = (now - datetime.fromisoformat(trade.submitted_at)).total_seconds()
        if status in RESTING or not status:
            if age < self.entry_timeout:
                return
            if trade.entry_order_id:
                self._call("cancelorder", order_id=trade.entry_order_id, strategy=self.strategy_name)
                status, avg = self._order(trade.entry_order_id)
                if status != "complete" and status not in DONE_DEAD:
                    return
        qty = self._position_qty(trade)
        if qty is None:
            self.alerts.notify(
                "missing_data",
                f"Cannot verify position qty while confirming entry for {trade.option_symbol}.",
            )
            return
        if qty <= 0:
            if status in DONE_DEAD or age >= self.entry_timeout:
                print(f"[ENTRY] Not filled: {trade.option_symbol}")
                self.journal.log(
                    "skip",
                    {"market": trade.market, "reason": "entry_not_filled", "detail": trade.option_symbol},
                    now_ist=now,
                )
                self.open_trade = None
            return
        expected_prem = trade.expected_entry_premium or trade.entry_premium
        trade.quantity = min(qty, trade.quantity)
        trade.entry_premium = avg or trade.entry_premium
        trade.option_stop_price = round_tick(trade.entry_premium * (1.0 - self.protect_stop_pct / 100.0))
        trade.status = "OPEN"
        self.journal.log(
            "entry_fill",
            {
                "symbol": trade.option_symbol,
                "market": trade.market,
                "quantity": trade.quantity,
                "expected_premium": expected_prem,
                "actual_premium": trade.entry_premium,
                "order_id": trade.entry_order_id,
            },
            now_ist=now,
        )
        print(
            f"[FILLED] {trade.option_symbol} qty={trade.quantity} @ {trade.entry_premium:.2f} "
            f"(stop target {trade.option_stop_price:.2f})"
        )

    def _protect(self, trade: OpenTrade, now_ist: datetime | None = None) -> None:
        """Keep one resting stop-loss order on the option, without ever placing two."""
        if trade.stop_order_id:
            return
        resting = self._resting_sells(trade)
        if resting is None:
            self.alerts.notify(
                "unprotected_position",
                f"{trade.option_symbol} x{trade.quantity}: cannot read orderbook to verify resting stop.",
            )
            return
        if resting:
            trade.stop_order_id = resting[0]
            return
        trigger = round_tick(trade.entry_premium * (1.0 - self.protect_stop_pct / 100.0))
        limit_price = round_tick(trigger * 0.95)
        trade.option_stop_price = trigger
        trade.stop_attempts += 1
        resp = self._call(
            "placeorder",
            strategy=self.strategy_name,
            symbol=trade.option_symbol,
            action="SELL",
            exchange=trade.option_exchange,
            price_type="SL",
            product=self.product,
            quantity=trade.quantity,
            trigger_price=trigger,
            price=limit_price,
        )
        if resp and resp.get("orderid"):
            trade.stop_order_id = str(resp["orderid"])
            self.journal.log(
                "stop_placed",
                {
                    "symbol": trade.option_symbol,
                    "order_id": trade.stop_order_id,
                    "trigger_price": trigger,
                    "limit_price": limit_price,
                    "quantity": trade.quantity,
                },
                now_ist=now_ist,
            )
            print(f"[STOP] Resting stop for {trade.option_symbol} at trigger {trigger:.2f}")
        else:
            self.alerts.notify(
                "unprotected_position",
                f"Attempt {trade.stop_attempts}/3 failed to place resting stop for "
                f"{trade.option_symbol} x{trade.quantity} (trigger {trigger:.2f}).",
                severity="CRITICAL",
            )
            if trade.stop_attempts >= 3:
                trade.exit_reason = "COULD_NOT_PLACE_STOP"

    def _exit_reason(self, trade: OpenTrade, now: datetime) -> str | None:
        if now.date() > datetime.fromisoformat(trade.submitted_at).date():
            return "CARRIED_OVER"
        if now.time() >= self.exit_time:
            return f"TIME_EXIT_{self.exit_time.strftime('%H:%M')}"
        spec = MARKET_SPECS[trade.market]
        idx = self._ltp(spec["index_symbol"], spec["index_exchange"])
        if idx is None:
            trade.quote_failures += 1
            if trade.quote_failures >= 2:
                self.alerts.notify(
                    "missing_data",
                    f"Missing index quotes for {trade.market} ({trade.quote_failures} consecutive failures).",
                )
            return "NO_INDEX_DATA" if trade.quote_failures >= 3 else None
        trade.quote_failures = 0
        up = trade.option_type == "CE"
        if (idx <= trade.index_stop) if up else (idx >= trade.index_stop):
            return "INDEX_STOP"
        if (idx >= trade.index_target) if up else (idx <= trade.index_target):
            return "INDEX_TARGET"
        return None

    def _manage_open_trade(self, now_ist: datetime) -> None:
        trade = self.open_trade
        if trade is None:
            return
        if trade.status == "ENTERING":
            self._confirm_entry(now_ist)
            if self.open_trade is None or trade.status != "OPEN":
                return

        # Check existing stop order (including triggered-but-unfilled limit SL: status == "open")
        if trade.stop_order_id:
            status, avg = self._order(trade.stop_order_id)
            if status == "complete":
                pos_qty = self._position_qty(trade)
                if pos_qty is None:
                    self.alerts.notify(
                        "missing_data",
                        f"Stop filled for {trade.option_symbol} but cannot read position qty.",
                    )
                    return
                if pos_qty == 0:
                    self._finish(avg, "PREMIUM_STOP", now_ist=now_ist)
                    return
                trade.stop_order_id = None
            elif status == "open":
                print(
                    f"[ALERT] Resting stop {trade.stop_order_id} for {trade.option_symbol} "
                    "is TRIGGERED but UNFILLED (status=open); cancelling to exit at market."
                )
                self.alerts.notify(
                    "failed_exit",
                    f"Stop {trade.stop_order_id} for {trade.option_symbol} triggered but unfilled; "
                    "cancelling and exiting at market.",
                    severity="CRITICAL",
                    dedupe_key=f"stop_open_{trade.stop_order_id}",
                )
                trade.exit_reason = trade.exit_reason or "STOP_TRIGGERED_UNFILLED"
            elif status in DONE_DEAD:
                trade.stop_order_id = None

        # Check earlier market exit order — never send a second sell while one is active or unknown
        if trade.exit_order_id:
            status, avg = self._order(trade.exit_order_id)
            if status == "complete":
                pos_qty = self._position_qty(trade)
                if pos_qty is None:
                    return
                if pos_qty == 0:
                    self._finish(avg, trade.exit_reason or "EXIT", now_ist=now_ist)
                    return
                trade.exit_order_id = None
            elif status in DONE_DEAD:
                self.alerts.notify(
                    "failed_exit",
                    f"Market exit order {trade.exit_order_id} for {trade.option_symbol} ended as {status}; retrying.",
                    severity="CRITICAL",
                    dedupe_key=f"exit_dead_{trade.exit_order_id}",
                )
                trade.exit_order_id = None
            else:
                print(
                    f"[WAIT] Exit order {trade.exit_order_id} for {trade.option_symbol} "
                    f"not finished (status={status or 'unknown'}); not placing a second sell."
                )
                return

        qty = self._position_qty(trade)
        if qty is None:
            print(f"[ALERT] Cannot read position for {trade.option_symbol}; will retry. CHECK IT BY HAND.")
            self.alerts.notify(
                "missing_data",
                f"Cannot read openposition for {trade.option_symbol}. Check position manually.",
                severity="CRITICAL",
            )
            return
        if qty <= 0:
            resting = self._resting_sells(trade)
            if resting is None:
                return
            for order_id in resting:
                self._call("cancelorder", order_id=order_id, strategy=self.strategy_name)
            self._finish(
                self._ltp(trade.option_symbol, trade.option_exchange) or 0.0,
                "CLOSED_OUTSIDE_BOT",
                now_ist=now_ist,
            )
            return
        trade.quantity = qty

        trade.exit_reason = trade.exit_reason or self._exit_reason(trade, now_ist)
        if not trade.exit_reason:
            self._protect(trade, now_ist=now_ist)
            if not trade.exit_reason:
                return

        # Exit: cancel stop + every resting sell FIRST, confirm cancellation, recheck position, then exit at market.
        if not self._require_analyzer_mode():
            return
        resting = self._resting_sells(trade)
        if resting is None:
            self.alerts.notify(
                "failed_exit",
                f"Cannot read orderbook before exiting {trade.option_symbol}; retrying.",
                severity="CRITICAL",
            )
            return
        to_cancel = list(dict.fromkeys(resting + ([trade.stop_order_id] if trade.stop_order_id else [])))
        for order_id in to_cancel:
            self._call("cancelorder", order_id=order_id, strategy=self.strategy_name)

        if trade.stop_order_id:
            stop_status, stop_avg = self._order(trade.stop_order_id)
            if stop_status == "complete":
                pos_qty = self._position_qty(trade)
                if pos_qty is None:
                    return
                if pos_qty == 0:
                    self._finish(stop_avg, "PREMIUM_STOP", now_ist=now_ist)
                    return
                trade.stop_order_id = None
            elif stop_status in DONE_DEAD:
                trade.stop_order_id = None
            else:
                print(
                    f"[WAIT] Stop {trade.stop_order_id} cancellation not confirmed "
                    f"(status={stop_status or 'unknown'}); refusing to place market sell."
                )
                self.alerts.notify(
                    "failed_exit",
                    f"Could not confirm cancellation of stop {trade.stop_order_id} for {trade.option_symbol} "
                    f"(status={stop_status or 'unknown'}). Check manually.",
                    severity="CRITICAL",
                    dedupe_key=f"cancel_wait_{trade.stop_order_id}",
                )
                return

        if to_cancel:
            remaining_resting = self._resting_sells(trade)
            if remaining_resting is None or remaining_resting != []:
                print(
                    f"[WAIT] Resting sell order(s) still active/unknown for {trade.option_symbol}: "
                    f"{remaining_resting}; refusing to place market sell."
                )
                self.alerts.notify(
                    "failed_exit",
                    f"Resting sell orders still active/unknown for {trade.option_symbol}: {remaining_resting}.",
                    severity="CRITICAL",
                )
                return

        qty = self._position_qty(trade)
        if qty is None:
            return
        if qty <= 0:
            self._finish(
                self._ltp(trade.option_symbol, trade.option_exchange) or 0.0,
                trade.exit_reason or "CLOSED_OUTSIDE_BOT",
                now_ist=now_ist,
            )
            return
        trade.quantity = qty
        resp = self._call(
            "placeorder",
            strategy=self.strategy_name,
            symbol=trade.option_symbol,
            action="SELL",
            exchange=trade.option_exchange,
            price_type="MARKET",
            product=self.product,
            quantity=qty,
        )
        trade.exit_order_id = str(resp["orderid"]) if resp and resp.get("orderid") else None
        if resp is None:
            self.alerts.notify(
                "failed_exit",
                f"MARKET SELL failed for {trade.option_symbol} qty={qty} reason={trade.exit_reason}; will retry.",
                severity="CRITICAL",
            )
        self.journal.log(
            "exit_submit",
            {
                "symbol": trade.option_symbol,
                "reason": trade.exit_reason,
                "quantity": qty,
                "order_id": trade.exit_order_id,
                "ok": resp is not None,
            },
            now_ist=now_ist,
        )
        print(f"[EXIT] {trade.exit_reason} | {trade.option_symbol} qty={qty} | resp={resp}")

    def run_once(self, now_ist: datetime | None = None) -> None:
        now = now_ist or datetime.now(IST)
        self._reset_day_if_needed(now.date())

        if not self._require_analyzer_mode():
            self._log_skip(now, "analyzer_mode_off")
            return

        # ALWAYS manage an existing open trade first — even when the emergency switch is active.
        if self.open_trade is not None:
            try:
                self._manage_open_trade(now)
            finally:
                self._save_state()
            return

        paused, pause_reason = is_emergency_stop_active(self.kill_switch_file)
        if paused:
            print(f"[{now.strftime('%H:%M:%S')}] EMERGENCY SWITCH ACTIVE ({pause_reason}) — No trade.")
            self._log_skip(now, "kill_switch", detail=pause_reason)
            return

        if now.time() >= self.exit_time:
            print(f"[{now.strftime('%H:%M:%S')}] Past exit time {self.exit_time.strftime('%H:%M')} IST — No trade.")
            return

        if self.trades_taken_today >= self.max_trades_per_day:
            print(f"[{now.strftime('%H:%M:%S')}] Max trades/day reached ({self.trades_taken_today}) — No trade.")
            return

        remaining_budget = self.max_loss_per_day - self.realized_loss_today
        if remaining_budget <= self.charges_slippage_buffer:
            print(
                f"[{now.strftime('%H:%M:%S')}] Daily loss budget exhausted "
                f"(remaining Rs.{remaining_budget:,.2f} <= buffer Rs.{self.charges_slippage_buffer:,.2f}) — No trade."
            )
            return

        if now.time() > self.last_entry_time:
            print(f"[{now.strftime('%H:%M:%S')}] Past last entry time — No trade.")
            return

        if not self.dry_run_only and self._has_broker_open_position():
            print(f"[{now.strftime('%H:%M:%S')}] Existing open position detected — skipping new entry.")
            self._log_skip(now, "broker_open_position")
            return

        found_signal = False
        for market in self.markets:
            expiry_code = self._get_nearest_expiry(market)
            if not expiry_code:
                self.alerts.notify(
                    "missing_data",
                    f"Could not fetch nearest expiry for {market}.",
                )
                continue
            if self.skip_expiry_day and is_expiry_day(expiry_code, now.date()):
                print(
                    f"[{now.strftime('%H:%M:%S')}] [SKIP] No trade — {market} expiry day ({expiry_code})."
                )
                self._log_skip(now, "expiry_day", market=market, detail=expiry_code)
                continue

            today_df, prev_df = self._fetch_closed_5m(market, now)
            if today_df.empty or prev_df is None:
                continue

            signals = detect_signals_for_day(
                market=market,
                day_df=today_df,
                prev_day_df=prev_df,
                min_rr=self.min_rr,
                max_wait_bars=self.max_wait_bars,
                last_entry_time=self.last_entry_time,
                entry_mode=self.entry_mode,
                sweep_scope=self.sweep_scope,
                target_mode=self.target_mode,
                fixed_rr_target=self.fixed_rr_target,
            )
            if not signals:
                continue

            latest_bar_time = today_df.index[-1]
            fresh = [s for s in signals if s.entry_time == latest_bar_time]
            if not fresh:
                continue

            sig = fresh[-1]
            age = (now - (sig.entry_time + timedelta(minutes=CANDLE_MINUTES))).total_seconds()
            if age > self.max_signal_age:
                print(f"[SKIP] Stale signal ({age:.0f}s old) — No trade.")
                self._log_skip(now, "stale_signal", market=market, detail=f"{age:.0f}s")
                continue
            sig_key = (sig.market, sig.option_type, sig.entry_time.isoformat())
            if sig_key in self.seen_signal_keys:
                continue
            self.seen_signal_keys.add(sig_key)

            self.journal.log(
                "signal",
                {
                    "market": sig.market,
                    "option_type": sig.option_type,
                    "index_entry": sig.index_entry,
                    "index_stop": sig.index_stop,
                    "index_target": sig.index_target,
                    "rr": sig.rr,
                    "sweep_source": sig.sweep_source,
                    "target_source": sig.target_source,
                    "entry_time": sig.entry_time.isoformat(),
                },
                now_ist=now,
            )

            opt = self._resolve_atm_option(market, sig.option_type, expiry_code)
            if not opt:
                self._log_skip(now, "missing_option_quote", market=market, detail=expiry_code)
                continue

            spread_ok, spread_pct, spread_reason = check_spread_filter(
                premium=opt["ltp"],
                bid=opt["bid"],
                ask=opt["ask"],
                max_spread_pct=self.max_spread_pct,
                enabled=self.enable_spread_filter,
            )
            if not spread_ok:
                print(f"[SKIP] No trade — {opt['symbol']}: {spread_reason}")
                reason_code = "missing_quote" if "missing" in spread_reason or "inverted" in spread_reason else "wide_spread"
                self._log_skip(now, reason_code, market=market, detail=spread_reason)
                continue

            lots, _stop_risk, risk_budget = compute_protected_lots(
                remaining_daily_loss_budget=remaining_budget,
                premium=opt["ltp"],
                lotsize=opt["lotsize"],
                protect_stop_pct=self.protect_stop_pct,
                charges_buffer=self.charges_slippage_buffer,
            )
            opt_stop_price = round_tick(compute_protective_stop_price(opt["ltp"], self.protect_stop_pct))

            funds_ok = False
            funds_status = "not checked (lots == 0)"
            if lots >= 1:
                required_cash = opt["ltp"] * lots * opt["lotsize"] + self.charges_slippage_buffer
                funds_ok, _avail, funds_status = self._check_available_funds(required_cash)

            report = format_signal_report(
                sig=sig,
                option_symbol=opt["symbol"],
                strike=opt["strike"],
                option_exchange=opt["exchange"],
                expiry_date=opt["expiry"],
                premium=opt["ltp"],
                lotsize=opt["lotsize"],
                lots=lots,
                bid=opt["bid"],
                ask=opt["ask"],
                protect_stop_pct=self.protect_stop_pct,
                option_stop_price=opt_stop_price,
                charges_buffer=self.charges_slippage_buffer,
                spread_pct=spread_pct,
                spread_status=spread_reason,
                funds_status=funds_status,
            )
            print(report, flush=True)
            found_signal = True

            if lots < 1:
                risk_per_lot = opt["ltp"] * (self.protect_stop_pct / 100.0) * opt["lotsize"]
                print(
                    f"[SKIP] No trade — lots=0 (risk budget Rs.{risk_budget:,.2f} "
                    f"< 1 lot {self.protect_stop_pct:g}% stop risk Rs.{risk_per_lot:,.2f})."
                )
                self._log_skip(now, "zero_lots", market=market, detail=f"prem={opt['ltp']:.2f}")
                continue

            if not funds_ok:
                print(f"[SKIP] No trade — {funds_status}")
                self._log_skip(now, "insufficient_funds", market=market, detail=funds_status)
                continue

            if not self._require_analyzer_mode():
                self._log_skip(now, "analyzer_mode_off", market=market)
                return

            qty = lots * opt["lotsize"]
            if self.dry_run_only:
                print(f"[DRY-RUN] Would BUY {opt['symbol']} qty={qty} (no order, no position tracked)")
                self._log_skip(now, "dry_run_only", market=market, detail=opt["symbol"])
                self._save_state()
                return

            # Saved BEFORE the order, so a crash or timeout cannot lose it.
            self.open_trade = OpenTrade(
                market=market,
                option_symbol=opt["symbol"],
                option_exchange=opt["exchange"],
                option_type=sig.option_type,
                quantity=qty,
                entry_premium=opt["ltp"],
                expected_entry_premium=opt["ltp"],
                index_stop=sig.index_stop,
                index_target=sig.index_target,
                submitted_at=now.isoformat(),
                option_stop_price=opt_stop_price,
            )
            self.trades_taken_today += 1
            self._save_state()
            resp = self._call(
                "placeorder",
                strategy=self.strategy_name,
                symbol=opt["symbol"],
                action="BUY",
                exchange=opt["exchange"],
                price_type="MARKET",
                product=self.product,
                quantity=qty,
            )
            print(f"[ORDER] BUY {opt['symbol']} qty={qty} | resp={resp}")
            if resp and resp.get("orderid"):
                self.open_trade.entry_order_id = str(resp["orderid"])
            self.journal.log(
                "entry_submit",
                {
                    "symbol": opt["symbol"],
                    "market": market,
                    "quantity": qty,
                    "expected_premium": opt["ltp"],
                    "order_id": self.open_trade.entry_order_id,
                    "ok": resp is not None,
                },
                now_ist=now,
            )
            self._save_state()
            return

        if not found_signal:
            print(f"[{now.strftime('%H:%M:%S')}] No trade")

    def run_forever(self) -> None:
        stop_reason = "stopped"
        try:
            while True:
                try:
                    self.run_once()
                except Exception as exc:
                    print(f"[ERROR] {exc}")
                    self.alerts.notify(
                        "script_error",
                        f"Unhandled loop error: {exc}",
                        severity="CRITICAL",
                    )
                time_mod.sleep(self.poll_seconds)
        except KeyboardInterrupt:
            stop_reason = "KeyboardInterrupt (stopped by user)"
            print("[STOP] Strategy stopped by user.")
        except BaseException as exc:
            stop_reason = f"Fatal crash: {exc}"
            raise
        finally:
            self.alerts.notify(
                "script_stopped",
                f"Strategy exited: {stop_reason}. Open trade: "
                f"{self.open_trade.option_symbol if self.open_trade else 'none'}.",
                severity="CRITICAL",
                bypass_cooldown=True,
            )


def main() -> None:
    bot = SweepFVGAnalyzerBot()
    bot.run_forever()


if __name__ == "__main__":
    main()
