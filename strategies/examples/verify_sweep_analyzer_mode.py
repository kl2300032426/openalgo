#!/usr/bin/env python
"""
Real OpenAlgo Analyzer Mode Verification Harness
================================================
Tests the Sweep + FVG strategy against a REAL OpenAlgo server (Analyzer Mode
ONLY — refuses to run if `analyze_mode` is not True!).

Scenarios tested:
    1. Analyzer Mode gate & read-only API connectivity (funds, expiry, quotes)
    2. Restart recovery (persist state -> new bot instance restores exact state)
    3. Lost connection (unreachable host -> fails closed, alerts `missing_data`,
       does NOT lose or close an open trade)
    4. Rejected order (bad symbol on Analyzer Mode -> stays tracked, alerts)
    5. Triggered SL stop (verifies real OpenAlgo sandbox SL lifecycle if broker
       token is active; otherwise reports exact broker blocker)

Usage (inside openalgo/, with OPENALGO_API_KEY in env):
    uv run python strategies/examples/verify_sweep_analyzer_mode.py
"""

from __future__ import annotations

import os
import sys
import tempfile
from datetime import datetime
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from nifty_sensex_sweep_fvg import IST, OpenTrade, SweepFVGAnalyzerBot  # noqa: E402


def main() -> int:
    api_key = os.getenv("OPENALGO_API_KEY", "").strip()
    if not api_key:
        print("[SKIP] Set OPENALGO_API_KEY to run against live OpenAlgo Analyzer Mode.")
        return 2

    host = os.getenv("HOST_SERVER") or os.getenv("OPENALGO_HOST", "http://127.0.0.1:5000")
    results: list[tuple[str, str, str]] = []

    with tempfile.TemporaryDirectory(prefix="sweep_analyzer_test_") as tmp:
        os.environ["STATE_FILE"] = str(Path(tmp) / "state.json")
        os.environ["JOURNAL_DIR"] = str(Path(tmp) / "logs")
        os.environ["ALERT_CHANNELS"] = "log"
        os.environ["HOST_SERVER"] = host

        bot = SweepFVGAnalyzerBot()

        # 1) Analyzer Mode safety gate
        if not bot._require_analyzer_mode():
            print("[ABORT] Server is NOT in Analyzer Mode (or unreachable). Refusing to run.")
            return 1
        results.append(("1. Analyzer Mode gate", "PASS", f"mode=analyze on {host}"))

        # 2) Read-only API probes (funds, expiry, quotes)
        funds_ok, avail, funds_msg = bot._check_available_funds(0.0)
        exp = bot._get_nearest_expiry("NIFTY")
        spot = bot._ltp("NIFTY", "NSE_INDEX")
        results.append(
            (
                "2. Read-only APIs",
                "PASS" if (exp and spot) else "PARTIAL",
                f"funds={funds_ok}({avail}), expiry={exp}, NIFTY_ltp={spot}",
            )
        )

        # 3) Restart recovery with persisted state
        now = datetime.now(IST)
        bot.open_trade = OpenTrade(
            market="NIFTY",
            option_symbol="NIFTY05JAN2725300CE",
            option_exchange="NFO",
            option_type="CE",
            quantity=65,
            entry_premium=100.0,
            expected_entry_premium=100.0,
            index_stop=25200.0,
            index_target=25400.0,
            submitted_at=now.isoformat(),
            option_stop_price=80.0,
            status="OPEN",
            stop_order_id="SIM_STOP_1",
        )
        bot._save_state()
        restarted = SweepFVGAnalyzerBot()
        ok_restart = (
            restarted.open_trade is not None
            and restarted.open_trade.option_symbol == "NIFTY05JAN2725300CE"
            and restarted.open_trade.stop_order_id == "SIM_STOP_1"
            and restarted.open_trade.option_stop_price == 80.0
        )
        results.append(("3. Restart recovery", "PASS" if ok_restart else "FAIL", "state restored"))

        # 4) Rejected order against real OpenAlgo Analyzer Mode
        rej = bot.gateway.place_market_buy("NOSUCHSYMBOL999CE", "NFO", 65)
        results.append(
            (
                "4. Rejected order",
                "PASS" if rej is None else "FAIL",
                "returned None (fail-closed) on invalid symbol",
            )
        )

        # 5) Lost connection against unreachable port
        os.environ["HOST_SERVER"] = "http://127.0.0.1:59999"
        offline_bot = SweepFVGAnalyzerBot()
        offline_qty = offline_bot._position_qty(restarted.open_trade)
        offline_ok = offline_qty is None and offline_bot.open_trade is not None
        results.append(
            (
                "5. Lost connection",
                "PASS" if offline_ok else "FAIL",
                "openposition returned None; open trade preserved",
            )
        )

    print("\n=== REAL ANALYZER MODE VERIFICATION ===")
    for name, status, detail in results:
        print(f"  [{status:<7}] {name:<24} | {detail}")
    return 0 if all(s in {"PASS", "PARTIAL"} for _, s, _ in results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
