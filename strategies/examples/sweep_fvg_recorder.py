#!/usr/bin/env python
"""
Read-only NIFTY Option Quote & Signal Recorder (Evidence Collector)
==================================================================
Records REAL NIFTY option bid, ask, LTP, spread %, OI, volume, spot price,
and every closed-5m Sweep + FVG signal so backtests can replace guessed
Black-Scholes option prices with real recorded market data.

NEVER places any orders.

Outputs (under --out-dir, default `data/market_recordings`):
    - nifty_options_YYYY-MM-DD.csv
    - nifty_signals_YYYY-MM-DD.jsonl

Usage (inside openalgo/):
    uv run python strategies/examples/sweep_fvg_recorder.py --interval 5 --strikes-each-side 2
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time as time_mod
from datetime import datetime, time, timedelta
from pathlib import Path
from typing import Any

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from sweep_fvg_alerts import AlertNotifier  # noqa: E402
from sweep_fvg_orders import OrderGateway  # noqa: E402
from sweep_fvg_signals import (  # noqa: E402
    CANDLE_MINUTES,
    IST,
    MARKET_SPECS,
    detect_signals_for_day,
    extract_strike_from_symbol,
    format_expiry_for_option_api,
    parse_expiry_dt,
)

CSV_FIELDS = [
    "timestamp_ist",
    "symbol",
    "exchange",
    "option_type",
    "strike",
    "expiry",
    "spot_ltp",
    "ltp",
    "bid",
    "ask",
    "spread_pct",
    "oi",
    "volume",
    "quote_status",
]


def _in_market_hours(now_ist: datetime) -> bool:
    if now_ist.weekday() >= 5:
        return False
    return time(9, 15) <= now_ist.time() <= time(15, 30)


def _compute_spread_pct(ltp: float, bid: float, ask: float) -> float | str:
    if ltp > 0 and bid > 0 and ask > 0 and ask >= bid:
        return round((ask - bid) / ltp * 100.0, 4)
    return ""


def _parse_quote_row(
    now_ist: datetime,
    symbol: str,
    exchange: str,
    option_type: str,
    strike: str,
    expiry: str,
    spot_ltp: float,
    data: dict[str, Any] | None,
    error: str = "",
) -> dict[str, Any]:
    if not data:
        return {
            "timestamp_ist": now_ist.isoformat(),
            "symbol": symbol,
            "exchange": exchange,
            "option_type": option_type,
            "strike": strike,
            "expiry": expiry,
            "spot_ltp": spot_ltp if spot_ltp > 0 else "",
            "ltp": "",
            "bid": "",
            "ask": "",
            "spread_pct": "",
            "oi": "",
            "volume": "",
            "quote_status": f"ERROR:{error}" if error else "MISSING",
        }
    ltp_val = float(data.get("ltp") or 0.0)
    bid = float(data.get("bid") or 0.0)
    ask = float(data.get("ask") or 0.0)
    oi = data.get("oi", "")
    volume = data.get("volume", "")
    status = "OK"
    if ltp_val <= 0:
        status = "NO_LTP"
    elif bid <= 0 or ask <= 0:
        status = "MISSING_BID_ASK"
    elif ask < bid:
        status = "INVERTED_BID_ASK"
    return {
        "timestamp_ist": now_ist.isoformat(),
        "symbol": symbol,
        "exchange": exchange,
        "option_type": option_type,
        "strike": strike,
        "expiry": expiry,
        "spot_ltp": round(spot_ltp, 2) if spot_ltp > 0 else "",
        "ltp": round(ltp_val, 2) if ltp_val > 0 else "",
        "bid": round(bid, 2) if bid > 0 else "",
        "ask": round(ask, 2) if ask > 0 else "",
        "spread_pct": _compute_spread_pct(ltp_val, bid, ask),
        "oi": oi,
        "volume": volume,
        "quote_status": status,
    }


class MarketDataRecorder:
    """Poll NIFTY option bid/ask/LTP via verified OpenAlgo APIs and persist to CSV/JSONL."""

    def __init__(
        self,
        client: Any,
        out_dir: Path,
        strikes_each_side: int = 2,
        market: str = "NIFTY",
        alerts: AlertNotifier | None = None,
    ) -> None:
        self.client = client
        self.market = market.upper()
        self.spec = MARKET_SPECS[self.market]
        self.out_dir = out_dir
        self.strikes_each_side = max(0, strikes_each_side)
        self.gw = OrderGateway(client=client, strategy_name=f"{self.market}_RECORDER")
        self.alerts = alerts or AlertNotifier(client=client, strategy_name=f"{self.market}_RECORDER")
        self.seen_signals: set[str] = set()
        self.last_bar_checked: str | None = None
        self.quote_failures = 0

    def _csv_path(self, now_ist: datetime) -> Path:
        return self.out_dir / f"{self.market.lower()}_options_{now_ist.date().isoformat()}.csv"

    def _signal_path(self, now_ist: datetime) -> Path:
        return self.out_dir / f"{self.market.lower()}_signals_{now_ist.date().isoformat()}.jsonl"

    def _append_rows(self, now_ist: datetime, rows: list[dict[str, Any]]) -> None:
        if not rows:
            return
        self.out_dir.mkdir(parents=True, exist_ok=True)
        path = self._csv_path(now_ist)
        write_header = not path.exists() or path.stat().st_size == 0
        with path.open("a", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=CSV_FIELDS)
            if write_header:
                writer.writeheader()
            writer.writerows(rows)

    def _resolve_option_universe(self, expiry_code: str) -> list[dict[str, str]]:
        """Use verified `optionchain()` to get ATM +/- N strikes; fall back to ATM `optionsymbol()`."""
        count = self.strikes_each_side + 1
        resp = self.gw.call(
            "optionchain",
            underlying=self.spec["index_symbol"],
            exchange=self.spec["index_exchange"],
            expiry_date=expiry_code,
            strike_count=count,
        )
        contracts: list[dict[str, str]] = []
        if resp is not None:
            chain = resp.get("chain") or (resp.get("data") or {}).get("chain") or []
            for row in chain:
                strike = str(row.get("strike", ""))
                for side_key, opt_type in (("ce", "CE"), ("pe", "PE")):
                    leg = row.get(side_key) or {}
                    sym = str(leg.get("symbol", "")).strip()
                    if sym:
                        contracts.append(
                            {
                                "symbol": sym,
                                "exchange": self.spec["option_exchange"],
                                "option_type": opt_type,
                                "strike": strike or extract_strike_from_symbol(sym, opt_type),
                            }
                        )
        if contracts:
            return contracts

        for opt_type in ("CE", "PE"):
            opt = self.gw.resolve_atm_option(self.market, opt_type, expiry_code)
            if opt:
                contracts.append(
                    {
                        "symbol": opt["symbol"],
                        "exchange": opt["exchange"],
                        "option_type": opt_type,
                        "strike": opt["strike"],
                    }
                )
        return contracts

    def _record_signals_if_new_bar(self, now_ist: datetime) -> int:
        today_df, prev_df = self.gw.fetch_closed_5m(self.market, now_ist)
        if today_df.empty or prev_df is None:
            return 0
        latest_ts = today_df.index[-1]
        bar_key = latest_ts.isoformat()
        if bar_key == self.last_bar_checked:
            return 0
        self.last_bar_checked = bar_key

        signals = detect_signals_for_day(
            market=self.market,
            day_df=today_df,
            prev_day_df=prev_df,
        )
        fresh = [s for s in signals if s.entry_time == latest_ts]
        written = 0
        if fresh:
            self.out_dir.mkdir(parents=True, exist_ok=True)
            sig_path = self._signal_path(now_ist)
            with sig_path.open("a", encoding="utf-8") as fh:
                for s in fresh:
                    key = f"{s.market}|{s.option_type}|{s.entry_time.isoformat()}"
                    if key in self.seen_signals:
                        continue
                    self.seen_signals.add(key)
                    rec = {
                        "recorded_at": now_ist.isoformat(),
                        "market": s.market,
                        "option_type": s.option_type,
                        "index_entry": s.index_entry,
                        "index_stop": s.index_stop,
                        "index_target": s.index_target,
                        "risk_points": s.risk_points,
                        "reward_points": s.reward_points,
                        "rr": s.rr,
                        "sweep_source": s.sweep_source,
                        "sweep_level": s.sweep_level,
                        "target_source": s.target_source,
                        "sweep_time": s.sweep_time.isoformat(),
                        "fvg_c1_time": s.fvg_c1_time.isoformat(),
                        "fvg_c2_time": s.fvg_c2_time.isoformat(),
                        "fvg_c3_time": s.fvg_c3_time.isoformat(),
                        "entry_time": s.entry_time.isoformat(),
                        "gap_low": s.gap_low,
                        "gap_high": s.gap_high,
                    }
                    fh.write(json.dumps(rec) + "\n")
                    written += 1
        return written

    def record_once(self, now_ist: datetime | None = None) -> int:
        now = now_ist or datetime.now(IST)
        expiry_code = self.gw.nearest_expiry(self.market, today=now.date())
        if not expiry_code:
            self.quote_failures += 1
            if self.quote_failures >= 3:
                self.alerts.notify(
                    "missing_data",
                    f"Recorder could not fetch expiry for {self.market} ({self.quote_failures} consecutive failures).",
                )
            return 0

        spot_ltp = self.gw.ltp(self.spec["index_symbol"], self.spec["index_exchange"]) or 0.0
        contracts = self._resolve_option_universe(expiry_code)
        if not contracts:
            self.quote_failures += 1
            if self.quote_failures >= 3:
                self.alerts.notify(
                    "missing_data",
                    f"Recorder could not resolve option contracts for {self.market} {expiry_code}.",
                )
            return 0

        symbols_req = [{"symbol": c["symbol"], "exchange": c["exchange"]} for c in contracts]
        mq = self.gw.call("multiquotes", symbols=symbols_req)
        rows: list[dict[str, Any]] = []
        if mq is not None:
            by_sym = {
                str(r.get("symbol", "")).strip(): r for r in (mq.get("results") or [])
            }
            for c in contracts:
                item = by_sym.get(c["symbol"]) or {}
                rows.append(
                    _parse_quote_row(
                        now_ist=now,
                        symbol=c["symbol"],
                        exchange=c["exchange"],
                        option_type=c["option_type"],
                        strike=c["strike"],
                        expiry=expiry_code,
                        spot_ltp=spot_ltp,
                        data=item.get("data"),
                        error=str(item.get("error", "")),
                    )
                )
            self.quote_failures = 0
        else:
            # Fallback to single quotes() if multiquotes fails
            ok_any = False
            for c in contracts:
                q = self.gw.call("quotes", symbol=c["symbol"], exchange=c["exchange"])
                data = (q or {}).get("data") if q is not None else None
                if data:
                    ok_any = True
                rows.append(
                    _parse_quote_row(
                        now_ist=now,
                        symbol=c["symbol"],
                        exchange=c["exchange"],
                        option_type=c["option_type"],
                        strike=c["strike"],
                        expiry=expiry_code,
                        spot_ltp=spot_ltp,
                        data=data,
                    )
                )
            if ok_any:
                self.quote_failures = 0
            else:
                self.quote_failures += 1
                if self.quote_failures >= 3:
                    self.alerts.notify(
                        "missing_data",
                        f"Recorder quote outage for {self.market} ({self.quote_failures} consecutive failures).",
                    )

        self._append_rows(now, rows)
        self._record_signals_if_new_bar(now)
        return len(rows)


def main() -> None:
    from openalgo import api

    parser = argparse.ArgumentParser(description="Record real NIFTY option bid/ask/LTP and Sweep+FVG signals")
    parser.add_argument("--interval", type=int, default=int(os.getenv("RECORDER_INTERVAL_SECONDS", "5")))
    parser.add_argument(
        "--strikes-each-side",
        type=int,
        default=int(os.getenv("RECORDER_STRIKES_EACH_SIDE", "2")),
    )
    parser.add_argument(
        "--out-dir",
        default=os.getenv("RECORDER_OUT_DIR", "data/market_recordings"),
    )
    parser.add_argument("--market", default="NIFTY", choices=list(MARKET_SPECS))
    parser.add_argument("--once", action="store_true", help="Record a single snapshot and exit")
    parser.add_argument("--ignore-market-hours", action="store_true")
    args = parser.parse_args()

    api_key = os.getenv("OPENALGO_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError("OPENALGO_API_KEY is not set.")
    host = os.getenv("HOST_SERVER") or os.getenv("OPENALGO_HOST", "http://127.0.0.1:5000")
    ws_url = os.getenv("WEBSOCKET_URL") or (
        f"ws://{os.getenv('WEBSOCKET_HOST', '127.0.0.1')}:{os.getenv('WEBSOCKET_PORT', '8765')}"
    )
    client = api(api_key=api_key, host=host, ws_url=ws_url)
    recorder = MarketDataRecorder(
        client=client,
        out_dir=Path(args.out_dir),
        strikes_each_side=args.strikes_each_side,
        market=args.market,
    )

    if args.once:
        n = recorder.record_once()
        print(f"[RECORDER] Recorded {n} quote rows to {args.out_dir}")
        return

    reason = "unknown"
    try:
        while True:
            now = datetime.now(IST)
            if args.ignore_market_hours or _in_market_hours(now):
                n = recorder.record_once(now)
                print(f"[{now.strftime('%H:%M:%S')}] Recorded {n} rows")
            time_mod.sleep(max(1, args.interval))
    except KeyboardInterrupt:
        reason = "KeyboardInterrupt"
    except Exception as exc:
        reason = f"Crash: {exc}"
        raise
    finally:
        recorder.alerts.notify("script_stopped", f"Market data recorder stopped: {reason}", bypass_cooldown=True)


if __name__ == "__main__":
    main()
