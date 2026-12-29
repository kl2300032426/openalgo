"""Unit tests for phone alerts, emergency kill switch, journal, daily report, and market recorder."""

from __future__ import annotations

import csv
import sys
from datetime import date, datetime
from pathlib import Path
from unittest.mock import MagicMock

import pandas as pd
import pytest

STRAT_DIR = Path(__file__).resolve().parent.parent / "strategies" / "examples"
sys.path.insert(0, str(STRAT_DIR))

import nifty_sensex_sweep_fvg as strat  # noqa: E402
import sweep_fvg_alerts as alerts_mod  # noqa: E402
import sweep_fvg_daily_report as report_mod  # noqa: E402
import sweep_fvg_recorder as rec_mod  # noqa: E402
import sweep_fvg_state as state_mod  # noqa: E402


def _at(hh: int, mm: int, dd: int = 29) -> datetime:
    return datetime(2026, 12, dd, hh, mm, tzinfo=strat.IST)


def test_alert_notifier_cooldown_and_fail_safe():
    now_box = [100.0]
    journal_events = []
    client = MagicMock()
    client.telegram.return_value = {"status": "success"}
    client.discord.side_effect = RuntimeError("discord down")

    notifier = alerts_mod.AlertNotifier(
        client=client,
        strategy_name="TEST_STRAT",
        channels=["log", "telegram", "discord"],
        cooldown_seconds=60.0,
        telegram_username="trader1",
        journal_hook=lambda ev, sev, msg: journal_events.append((ev, sev, msg)),
        clock=lambda: now_box[0],
    )

    # First alert sends to log + telegram; discord failure is swallowed safely
    sent = notifier.notify("failed_exit", "exit failed")
    assert sent == ["log", "telegram"]
    assert len(journal_events) == 1
    client.telegram.assert_called_once()

    # Within cooldown -> suppressed
    assert notifier.notify("failed_exit", "exit failed again") == []

    # bypass_cooldown overrides cooldown (used for script_stopped)
    sent_stop = notifier.notify("script_stopped", "stopped", bypass_cooldown=True)
    assert sent_stop == ["log", "telegram"]

    # After cooldown expires -> sends again
    now_box[0] = 200.0
    sent_later = notifier.notify("failed_exit", "still failing")
    assert sent_later == ["log", "telegram"]


def test_emergency_switch_blocks_new_entries_but_manages_open_trade(monkeypatch, tmp_path):
    state_file = tmp_path / "state.json"
    pause_file = tmp_path / "pause.flag"
    journal_dir = tmp_path / "logs"

    broker = MagicMock()
    broker.analyzerstatus.return_value = {
        "status": "success",
        "data": {"analyze_mode": True, "mode": "analyze"},
    }
    broker.expiry.return_value = {"status": "success", "data": ["05-JAN-27"]}
    broker.positionbook.return_value = {"status": "success", "data": []}
    broker.openposition.return_value = {"status": "success", "quantity": "65"}
    broker.orderbook.return_value = {"status": "success", "data": {"orders": []}}
    broker.orderstatus.return_value = {"status": "success", "data": {"order_status": "complete", "average_price": 45.0}}
    broker.placeorder.return_value = {"status": "success", "orderid": "EX1"}

    monkeypatch.setenv("OPENALGO_API_KEY", "dummy")
    monkeypatch.setenv("STATE_FILE", str(state_file))
    monkeypatch.setenv("KILL_SWITCH_FILE", str(pause_file))
    monkeypatch.setenv("JOURNAL_DIR", str(journal_dir))
    monkeypatch.setenv("ALERT_CHANNELS", "log")
    monkeypatch.setitem(sys.modules, "openalgo", MagicMock(api=lambda **_: broker))

    bot = strat.SweepFVGAnalyzerBot()
    pause_file.write_text("pause", encoding="utf-8")

    # No open trade + pause file -> blocks new entry, logs skip reason "kill_switch"
    bot.run_once(_at(10, 0, dd=30))
    broker.placeorder.assert_not_called()
    events = report_mod.load_journal_events(bot.journal.path_for_date(date(2026, 12, 30)))
    assert any(e["event"] == "skip" and e["reason"] == "kill_switch" for e in events)

    # Open trade + pause file -> STILL manages and exits the open trade at time exit!
    bot.open_trade = strat.OpenTrade(
        market="NIFTY",
        option_symbol="NIFTY05JAN2725300CE",
        option_exchange="NFO",
        option_type="CE",
        quantity=65,
        entry_premium=50.0,
        expected_entry_premium=49.0,
        index_stop=25200.0,
        index_target=25400.0,
        submitted_at=_at(10, 0, dd=30).isoformat(),
        status="OPEN",
    )
    bot.run_once(_at(14, 45, dd=30))
    broker.placeorder.assert_called_once()
    assert broker.placeorder.call_args.kwargs["action"] == "SELL"
    assert broker.placeorder.call_args.kwargs["price_type"] == "MARKET"


def test_bot_fires_alerts_for_unprotected_position_and_missing_data(monkeypatch, tmp_path):
    broker = MagicMock()
    broker.analyzerstatus.return_value = {
        "status": "success",
        "data": {"analyze_mode": True, "mode": "analyze"},
    }
    broker.openposition.return_value = {"status": "success", "quantity": "65"}
    broker.orderbook.return_value = {"status": "success", "data": {"orders": []}}
    broker.quotes.return_value = {"status": "error"}
    broker.placeorder.return_value = {"status": "error", "message": "rejected"}

    monkeypatch.setenv("OPENALGO_API_KEY", "dummy")
    monkeypatch.setenv("STATE_FILE", str(tmp_path / "state.json"))
    monkeypatch.setenv("JOURNAL_DIR", str(tmp_path / "logs"))
    monkeypatch.setenv("ALERT_CHANNELS", "log")
    monkeypatch.setitem(sys.modules, "openalgo", MagicMock(api=lambda **_: broker))

    bot = strat.SweepFVGAnalyzerBot()
    fired = []
    bot.alerts.notify = lambda ev, msg, **kw: fired.append(ev) or ["log"]
    bot.open_trade = strat.OpenTrade(
        market="NIFTY",
        option_symbol="NIFTY05JAN2725300CE",
        option_exchange="NFO",
        option_type="CE",
        quantity=65,
        entry_premium=50.0,
        index_stop=25200.0,
        index_target=25400.0,
        submitted_at=_at(10, 0, dd=30).isoformat(),
        status="OPEN",
    )

    # Pass 1: quotes fail (1) + stop placement fails -> unprotected_position alert
    bot.run_once(_at(10, 1, dd=30))
    assert "unprotected_position" in fired

    # Pass 2: quotes fail (2) -> missing_data alert
    bot.run_once(_at(10, 2, dd=30))
    assert "missing_data" in fired


def test_corrupt_state_file_raises(tmp_path):
    bad = tmp_path / "state.json"
    bad.write_text("{not valid json", encoding="utf-8")
    with pytest.raises(ValueError):
        state_mod.load_bot_state(bad)


def test_daily_report_aggregates_signals_skips_fills_charges_and_spreads(tmp_path):
    j = state_mod.JournalLogger(tmp_path, "TEST")
    day = date(2026, 12, 30)
    j.log("signal", {"market": "NIFTY", "option_type": "CE"}, now_ist=_at(10, 0, dd=30))
    j.log("signal", {"market": "SENSEX", "option_type": "PE"}, now_ist=_at(10, 15, dd=30))
    j.log("skip", {"market": "SENSEX", "reason": "wide_spread"}, now_ist=_at(10, 15, dd=30))
    j.log("skip", {"market": "NIFTY", "reason": "zero_lots"}, now_ist=_at(10, 20, dd=30))
    j.log(
        "entry_fill",
        {"symbol": "NIFTY05JAN2725300CE", "quantity": 65, "expected_premium": 100.0, "actual_premium": 101.5},
        now_ist=_at(10, 1, dd=30),
    )
    j.log(
        "trade_closed",
        {
            "symbol": "NIFTY05JAN2725300CE",
            "reason": "INDEX_TARGET",
            "entry_premium": 101.5,
            "exit_price": 120.0,
            "gross_pnl": 1202.5,
            "charges": 65.0,
            "slippage": 72.0,
            "net_pnl": 1065.5,
        },
        now_ist=_at(11, 0, dd=30),
    )
    j.log("alert", {"alert_event": "missing_data", "severity": "HIGH"}, now_ist=_at(11, 5, dd=30))

    rec_csv = tmp_path / "nifty_options_2026-12-30.csv"
    with rec_csv.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=rec_mod.CSV_FIELDS)
        w.writeheader()
        w.writerow({"quote_status": "OK", "spread_pct": "0.5"})
        w.writerow({"quote_status": "MISSING_BID_ASK", "spread_pct": ""})

    report = report_mod.build_daily_report(j.path_for_date(day), report_date=day, recording_csv=rec_csv)
    assert report["signals_count"] == 2
    assert report["skips_count"] == 2
    assert report["skip_reasons"] == {"wide_spread": 1, "zero_lots": 1}
    assert report["fills"][0]["diff_per_unit"] == pytest.approx(1.5)
    assert report["net_pnl"] == pytest.approx(1065.5)
    assert report["alerts_count"] == 1
    assert report["recorded_spreads"]["missing_or_bad_quotes"] == 1

    text = report_mod.format_daily_report(report)
    assert "expected Rs.100.00 vs actual Rs.101.50" in text
    assert "wide_spread: 1" in text
    assert "NET RESULT" in text


def test_market_data_recorder_writes_real_spread_csv_and_handles_missing_quotes(tmp_path):
    client = MagicMock()
    client.expiry.return_value = {"status": "success", "data": ["05-JAN-27"]}
    client.quotes.return_value = {"status": "success", "data": {"ltp": 25300.0}}
    client.optionchain.return_value = {
        "status": "success",
        "chain": [
            {
                "strike": 25300,
                "ce": {"symbol": "NIFTY05JAN2725300CE"},
                "pe": {"symbol": "NIFTY05JAN2725300PE"},
            }
        ],
    }
    client.multiquotes.return_value = {
        "status": "success",
        "results": [
            {
                "symbol": "NIFTY05JAN2725300CE",
                "data": {"ltp": 100.0, "bid": 99.5, "ask": 100.5, "oi": 120000, "volume": 50000},
            },
            {
                "symbol": "NIFTY05JAN2725300PE",
                "data": {"ltp": 90.0, "bid": 0.0, "ask": 91.0, "oi": 110000, "volume": 40000},
            },
        ],
    }
    client.history.return_value = pd.DataFrame()

    rec = rec_mod.MarketDataRecorder(client=client, out_dir=tmp_path, strikes_each_side=0)
    count = rec.record_once(_at(10, 0, dd=30))
    assert count == 2

    csv_path = tmp_path / "nifty_options_2026-12-30.csv"
    rows = list(csv.DictReader(csv_path.open("r", encoding="utf-8")))
    assert len(rows) == 2
    assert rows[0]["quote_status"] == "OK"
    assert float(rows[0]["spread_pct"]) == pytest.approx(1.0)
    assert rows[1]["quote_status"] == "MISSING_BID_ASK"
