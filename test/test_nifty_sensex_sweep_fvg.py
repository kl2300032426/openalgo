"""Unit tests for strategies/examples/nifty_sensex_sweep_fvg.py."""

from __future__ import annotations

import os
import sys
from datetime import datetime, time
from pathlib import Path
from unittest.mock import MagicMock

import pandas as pd
import pytest

STRAT_DIR = Path(__file__).resolve().parent.parent / "strategies" / "examples"
sys.path.insert(0, str(STRAT_DIR))

import nifty_sensex_sweep_fvg as strat  # noqa: E402
import backtest_nifty_sensex_sweep_fvg as bt  # noqa: E402


def _make_day(date_str: str, bars: list[tuple[str, float, float, float, float]]) -> pd.DataFrame:
    idx = pd.DatetimeIndex([pd.Timestamp(f"{date_str} {hhmm}", tz=strat.IST) for hhmm, *_ in bars])
    return pd.DataFrame(
        [
            {"open": o, "high": h, "low": low, "close": c, "volume": 1000.0}
            for _, o, h, low, c in bars
        ],
        index=idx,
    )


def test_find_confirmed_swings_is_causal():
    # Bar at 09:25 (idx 2) is a clear swing high: 100, 105, 120, 110, 102
    df = _make_day(
        "2026-12-28",
        [
            ("09:15", 99, 100, 95, 98),
            ("09:20", 98, 105, 97, 104),
            ("09:25", 104, 120, 103, 115),
            ("09:30", 115, 110, 105, 106),
            ("09:35", 106, 102, 99, 100),
        ],
    )
    swings = strat.find_confirmed_swings(df, lookback=2)
    highs = [lv for lv in swings if lv.kind == "high"]
    assert len(highs) == 1
    assert highs[0].price == 120.0
    assert highs[0].formed_at == df.index[2]
    # Must NOT be available until bar i+2 (09:35) closes
    assert highs[0].available_at == df.index[4]


def test_filter_closed_candles_drops_forming_bar():
    df = _make_day(
        "2026-12-28",
        [
            ("09:15", 100, 105, 99, 102),
            ("09:20", 102, 106, 101, 104),
            ("09:25", 104, 108, 103, 107),
        ],
    )
    # At 09:29:59, 09:25 bar (closes 09:30) is still forming
    closed = strat.filter_closed_candles(df, datetime(2026, 12, 28, 9, 29, 59, tzinfo=strat.IST))
    assert list(closed.index) == list(df.index[:2])
    # At 09:30:00, 09:25 bar is closed
    closed2 = strat.filter_closed_candles(df, datetime(2026, 12, 28, 9, 30, 0, tzinfo=strat.IST))
    assert len(closed2) == 3


def test_bullish_sweep_fvg_retest_ce_signal():
    # Previous day: PDL=100, PDH=220
    prev = _make_day(
        "2026-12-27",
        [
            ("09:15", 150, 220, 100, 160),
            ("09:20", 160, 200, 120, 180),
            ("09:25", 180, 190, 130, 175),
        ],
    )
    # Today:
    # 09:15-09:25 ORH=140, ORL=105
    # 09:30 sweeps PDL=100 (low=98, close=104) -> c1 of bullish FVG (c1.high=106)
    # 09:35 impulse up (c2)
    # 09:40 c3.low=110 > c1.high=106 -> bullish FVG [106, 110]
    # 09:45 retests gap (low=107 <= 110, close=108 >= 106) -> entry=108, stop=98 (risk=10), target=140 ORH (reward=32, RR=3.2 >= 2.0)
    today = _make_day(
        "2026-12-28",
        [
            ("09:15", 120, 135, 110, 125),
            ("09:20", 125, 140, 108, 120),
            ("09:25", 120, 128, 105, 112),
            ("09:30", 110, 106, 98, 104),   # Sweep PDL=100, c1
            ("09:35", 104, 116, 103, 115),  # c2
            ("09:40", 115, 118, 110, 117),  # c3 (low 110 > c1.high 106)
            ("09:45", 116, 116, 107, 108),  # retest inside [106, 110]
        ],
    )
    sigs = strat.detect_signals_for_day("NIFTY", today, prev, min_rr=2.0)
    assert len(sigs) == 1
    s = sigs[0]
    assert s.option_type == "CE"
    assert s.sweep_source == "PDL"
    assert s.index_stop == pytest.approx(98.0)
    assert s.index_entry == pytest.approx(108.0)
    assert s.index_target == pytest.approx(140.0)
    assert s.rr == pytest.approx(3.2)
    assert s.sweep_time == today.index[3]
    assert s.fvg_c3_time == today.index[5]
    assert s.entry_time == today.index[6]


def test_bearish_sweep_fvg_retest_pe_signal():
    # Previous day: PDH=200, PDL=80
    prev = _make_day(
        "2026-12-27",
        [
            ("09:15", 150, 200, 80, 140),
            ("09:20", 140, 190, 100, 150),
            ("09:25", 150, 180, 110, 160),
        ],
    )
    # 09:15-09:25 ORL=165, ORH=195
    # 09:30 sweeps PDH=200 (high=205, close=196) -> c1 (c1.low=194)
    # 09:35 impulse down (c2)
    # 09:40 c3.high=190 < c1.low=194 -> bearish FVG [190, 194]
    # 09:45 retests gap (high=193 >= 190, close=192 <= 194) -> entry=192, stop=205 (risk=13), target=165 ORL (reward=27, RR=2.08 >= 2.0)
    today = _make_day(
        "2026-12-28",
        [
            ("09:15", 175, 188, 165, 180),
            ("09:20", 180, 195, 170, 190),
            ("09:25", 190, 196, 180, 194),
            ("09:30", 194, 205, 194, 196),  # sweep PDH=200, c1
            ("09:35", 196, 197, 184, 185),  # c2
            ("09:40", 185, 190, 182, 183),  # c3 (high 190 < c1.low 194)
            ("09:45", 184, 193, 183, 192),  # retest inside [190, 194]
        ],
    )
    sigs = strat.detect_signals_for_day("SENSEX", today, prev, min_rr=2.0)
    assert len(sigs) == 1
    s = sigs[0]
    assert s.option_type == "PE"
    assert s.sweep_source == "PDH"
    assert s.index_stop == pytest.approx(205.0)
    assert s.index_entry == pytest.approx(192.0)
    assert s.index_target == pytest.approx(165.0)
    assert s.rr == pytest.approx(27.0 / 13.0)


def test_skips_signal_when_rr_below_2():
    prev = _make_day("2026-12-27", [("09:15", 100, 120, 100, 110)])
    today = _make_day(
        "2026-12-28",
        [
            ("09:15", 110, 118, 105, 112),
            ("09:20", 112, 119, 106, 111),
            ("09:25", 111, 118, 104, 110),
            ("09:30", 110, 106, 98, 104),   # sweep PDL=100, stop=98
            ("09:35", 104, 116, 103, 115),
            ("09:40", 115, 117, 110, 116),  # FVG [106, 110]
            ("09:45", 115, 115, 107, 110),  # entry=110, risk=12, nearest high=119 (reward=9, RR=0.75)
        ],
    )
    assert strat.detect_signals_for_day("NIFTY", today, prev, min_rr=2.0) == []


def test_skips_signal_after_last_entry_time():
    prev = _make_day("2026-12-27", [("09:15", 150, 220, 100, 160)])
    today = _make_day(
        "2026-12-28",
        [
            ("09:15", 120, 140, 105, 120),
            ("09:20", 120, 138, 108, 118),
            ("09:25", 118, 130, 105, 112),
            ("14:15", 110, 106, 98, 104),
            ("14:20", 104, 116, 103, 115),
            ("14:25", 115, 118, 110, 117),
            ("14:30", 116, 116, 107, 108),  # after 14:25 cutoff
        ],
    )
    assert strat.detect_signals_for_day("NIFTY", today, prev, min_rr=2.0, last_entry_time=time(14, 25)) == []


def test_full_premium_lot_sizing():
    # Budget 10,000, premium 60, lotsize 65 -> cost/lot 3,900 -> 2 lots (7,800)
    lots, risk = strat.compute_position_lots(10000.0, 60.0, 65)
    assert lots == 2
    assert risk == pytest.approx(7800.0)
    # Insufficient for 1 lot -> 0
    assert strat.compute_position_lots(3000.0, 60.0, 65) == (0, 0.0)
    # Zero/negative budget -> 0
    assert strat.compute_position_lots(0.0, 60.0, 65) == (0, 0.0)


def test_refuses_live_mode(monkeypatch):
    monkeypatch.setenv("OPENALGO_API_KEY", "dummy-test-key")
    monkeypatch.setenv("MAX_LOSS_PER_DAY", "5000")
    fake_client = MagicMock()
    fake_client.analyzerstatus.return_value = {
        "status": "success",
        "data": {"analyze_mode": False, "mode": "live", "total_logs": 0},
    }
    monkeypatch.setitem(sys.modules, "openalgo", MagicMock(api=lambda **_: fake_client))
    bot = strat.SweepFVGAnalyzerBot()
    assert bot._require_analyzer_mode() is False
    bot.run_once(datetime(2026, 12, 28, 10, 0, tzinfo=strat.IST))
    fake_client.placeorder.assert_not_called()


def test_requires_positive_max_loss_per_day(monkeypatch):
    monkeypatch.setenv("OPENALGO_API_KEY", "dummy-test-key")
    monkeypatch.delenv("MAX_LOSS_PER_DAY", raising=False)
    monkeypatch.setitem(sys.modules, "openalgo", MagicMock(api=lambda **_: MagicMock()))
    # Unset defaults to Rs.2,000, 1 trade/day, 20% protective stop, Rs.400 buffer
    bot = strat.SweepFVGAnalyzerBot()
    assert bot.max_loss_per_day == pytest.approx(2000.0)
    assert bot.max_trades_per_day == 1
    assert bot.protect_stop_pct == pytest.approx(20.0)
    assert bot.charges_slippage_buffer == pytest.approx(400.0)
    assert bot.enable_spread_filter is True
    assert bot.max_spread_pct == pytest.approx(1.0)
    assert bot.skip_expiry_day is True

    for bad in ("", "0", "-500"):
        monkeypatch.setenv("MAX_LOSS_PER_DAY", bad)
        with pytest.raises(RuntimeError, match="MAX_LOSS_PER_DAY"):
            strat.SweepFVGAnalyzerBot()


def test_format_expiry_and_strike():
    assert strat.format_expiry_for_option_api("29-DEC-26") == "29DEC26"
    assert strat.format_expiry_for_option_api("31DEC26") == "31DEC26"
    assert strat.extract_strike_from_symbol("NIFTY29DEC2625350CE", "CE") == "25350"
    assert strat.extract_strike_from_symbol("SENSEX31DEC2683500PE", "PE") == "83500"


def test_indian_charges_positive_and_reasonable():
    chg = bt.indian_option_roundtrip_charges(buy_val=6500.0, sell_val=6500.0, exchange="NFO")
    # Brokerage 40 + GST ~7.2 + STT 6.5 + exch/sebi/stamp ~5 = ~59
    assert 50.0 < chg < 75.0


def test_direct_major_sweep_fixed_2r_signal():
    prev = _make_day("2026-12-27", [("09:15", 150, 220, 100, 160)])
    today = _make_day(
        "2026-12-28",
        [
            ("09:15", 120, 140, 105, 120),
            ("09:20", 120, 138, 108, 118),
            ("09:25", 118, 130, 105, 112),
            ("09:30", 110, 108, 98, 106),  # sweeps PDL=100, closes back at 106 (risk=8 -> target=122)
        ],
    )
    sigs = strat.detect_signals_for_day(
        "NIFTY",
        today,
        prev,
        min_rr=2.0,
        entry_mode="direct_sweep",
        sweep_scope="major",
        fixed_rr_target=2.0,
    )
    assert len(sigs) == 1
    s = sigs[0]
    assert s.option_type == "CE"
    assert s.sweep_source == "PDL"
    assert s.target_source == "FIXED_2R"
    assert s.index_entry == pytest.approx(106.0)
    assert s.index_stop == pytest.approx(98.0)
    assert s.index_target == pytest.approx(122.0)
    assert s.rr == pytest.approx(2.0)


def test_major_target_mode_skips_internal_swing():
    prev = _make_day("2026-12-27", [("09:15", 150, 250, 100, 160)])
    today = _make_day(
        "2026-12-28",
        [
            ("09:15", 120, 140, 105, 120),
            ("09:20", 120, 138, 108, 118),
            ("09:25", 118, 130, 105, 112),
            ("09:30", 110, 106, 98, 104),   # sweep PDL=100, stop=98
            ("09:35", 104, 116, 103, 115),
            ("09:40", 115, 118, 110, 117),  # FVG [106, 110]
            ("09:45", 116, 116, 107, 108),  # retest entry=108, risk=10 -> ORH=140 (RR=3.2)
        ],
    )
    sigs = strat.detect_signals_for_day(
        "NIFTY",
        today,
        prev,
        min_rr=2.0,
        target_mode="major",
    )
    assert len(sigs) == 1
    assert sigs[0].target_source == "ORH"


def test_protected_lot_sizing_1600_formula():
    # Defaults: budget=2000, buffer=400 -> risk_budget=1600, stop_pct=20%
    # NIFTY lotsize=65, premium=100 -> risk/lot = 100 * 0.20 * 65 = 1300 -> 1 lot
    lots, stop_risk, budget = strat.compute_protected_lots(2000.0, 100.0, 65)
    assert budget == pytest.approx(1600.0)
    assert lots == 1
    assert stop_risk == pytest.approx(1300.0)

    # NIFTY lotsize=65, premium=130 -> risk/lot = 1690 > 1600 -> 0 lots ("No trade")
    lots0, stop_risk0, budget0 = strat.compute_protected_lots(2000.0, 130.0, 65)
    assert budget0 == pytest.approx(1600.0)
    assert lots0 == 0
    assert stop_risk0 == pytest.approx(0.0)

    # SENSEX lotsize=20, premium=400 -> risk/lot = 1600 -> exactly 1 lot
    lots_s, _, _ = strat.compute_protected_lots(2000.0, 400.0, 20)
    assert lots_s == 1

    # Remaining budget <= buffer -> 0 lots
    assert strat.compute_protected_lots(400.0, 50.0, 65) == (0, 0.0, 0.0)
    assert strat.compute_protected_lots(250.0, 50.0, 65) == (0, 0.0, 0.0)

    # Lower stop risk -> multiple lots
    lots2, stop_risk2, _ = strat.compute_protected_lots(2000.0, 50.0, 65)
    assert lots2 == 2  # risk/lot = 650 -> floor(1600/650) = 2
    assert stop_risk2 == pytest.approx(1300.0)


def test_spread_filter_cases():
    # Valid spread <= 1%
    ok, pct, _ = strat.check_spread_filter(100.0, 99.5, 100.5, max_spread_pct=1.0, enabled=True)
    assert ok is True
    assert pct == pytest.approx(1.0)

    # Too wide > 1%
    ok, pct, reason = strat.check_spread_filter(100.0, 99.0, 101.0, max_spread_pct=1.0, enabled=True)
    assert ok is False
    assert pct == pytest.approx(2.0)
    assert "spread" in reason

    # Missing / zero / inverted bid-ask
    assert strat.check_spread_filter(100.0, None, 100.0, max_spread_pct=1.0, enabled=True)[0] is False
    assert strat.check_spread_filter(100.0, 99.0, None, max_spread_pct=1.0, enabled=True)[0] is False
    assert strat.check_spread_filter(100.0, 0.0, 100.0, max_spread_pct=1.0, enabled=True)[0] is False
    assert strat.check_spread_filter(100.0, 101.0, 100.0, max_spread_pct=1.0, enabled=True)[0] is False

    # Disabled filter lets missing or wide quotes through
    assert strat.check_spread_filter(100.0, None, None, max_spread_pct=1.0, enabled=False)[0] is True
    assert strat.check_spread_filter(100.0, 90.0, 110.0, max_spread_pct=1.0, enabled=False)[0] is True


def test_is_expiry_day():
    tue = datetime(2026, 12, 29, 10, 0, tzinfo=strat.IST).date()
    assert strat.is_expiry_day("29DEC26", tue) is True
    assert strat.is_expiry_day("29-DEC-26", tue) is True
    assert strat.is_expiry_day("31DEC26", tue) is False
    assert strat.is_expiry_day("INVALID", tue) is False


def _make_analyzer_bot(monkeypatch, fake_client, **env):
    monkeypatch.setenv("OPENALGO_API_KEY", "dummy-test-key")
    for k, v in env.items():
        monkeypatch.setenv(k, str(v))
    fake_client.analyzerstatus.return_value = {
        "status": "success",
        "data": {"analyze_mode": True, "mode": "analyze", "total_logs": 0},
    }
    monkeypatch.setitem(sys.modules, "openalgo", MagicMock(api=lambda **_: fake_client))
    return strat.SweepFVGAnalyzerBot()


def test_funds_check_fail_closed(monkeypatch):
    fake_client = MagicMock()
    bot = _make_analyzer_bot(monkeypatch, fake_client)

    # Sufficient cash (string per OpenAlgo funds API spec)
    fake_client.funds.return_value = {"status": "success", "data": {"availablecash": "10000.50"}}
    ok, avail, _ = bot._check_available_funds(6900.0)
    assert ok is True
    assert avail == pytest.approx(10000.50)

    # Insufficient cash
    fake_client.funds.return_value = {"status": "success", "data": {"availablecash": "5000.00"}}
    ok, avail, reason = bot._check_available_funds(6900.0)
    assert ok is False
    assert "insufficient" in reason

    # Error response -> fail closed
    fake_client.funds.return_value = {"status": "error", "message": "Invalid Token"}
    assert bot._check_available_funds(100.0)[0] is False

    # Missing field -> fail closed
    fake_client.funds.return_value = {"status": "success", "data": {}}
    assert bot._check_available_funds(100.0)[0] is False

    # Exception -> fail closed
    fake_client.funds.side_effect = RuntimeError("network down")
    assert bot._check_available_funds(100.0)[0] is False


def test_protective_stop_triggers_and_counts_charges_and_slippage(monkeypatch):
    fake_client = MagicMock()
    bot = _make_analyzer_bot(monkeypatch, fake_client, SLIPPAGE_PCT="0.5")

    bot.open_trade = strat.OpenTrade(
        market="NIFTY",
        option_symbol="NIFTY05JAN2725300CE",
        option_exchange="NFO",
        option_type="CE",
        strike="25300",
        lotsize=65,
        lots=1,
        quantity=65,
        entry_premium=100.0,
        index_entry=25300.0,
        index_stop=25250.0,
        index_target=25400.0,
        rr=2.0,
        entry_time=datetime(2026, 12, 30, 10, 0, tzinfo=strat.IST),
        option_stop_price=strat.compute_protective_stop_price(100.0, 20.0),
    )
    assert bot.open_trade.option_stop_price == pytest.approx(80.0)

    # Index has NOT hit stop/target, but option dropped to 79.0 (below 80.0 protective stop)
    fake_client.quotes.side_effect = [
        {"status": "success", "data": {"ltp": 25290.0}},  # index
        {"status": "success", "data": {"ltp": 79.0}},     # option
    ]
    fake_client.openposition.return_value = {"status": "success", "quantity": 65}
    fake_client.placeorder.return_value = {"status": "success", "orderid": "ORD1"}

    bot._manage_open_trade(datetime(2026, 12, 30, 10, 15, tzinfo=strat.IST))

    assert bot.open_trade is None
    fake_client.placeorder.assert_called_once()
    assert fake_client.placeorder.call_args.kwargs["action"] == "SELL"
    # Gross loss = (100 - 79) * 65 = 1365; realized_loss_today MUST include charges + slippage too
    assert bot.realized_loss_today > 1365.0


def test_bot_skips_expiry_day_and_wide_spread_and_zero_lots(monkeypatch, capsys):
    fake_client = MagicMock()
    bot = _make_analyzer_bot(monkeypatch, fake_client, MARKETS="NIFTY")
    fake_client.positionbook.return_value = {"status": "success", "data": []}
    # Dec 29, 2026 is expiry day
    fake_client.expiry.return_value = {"status": "success", "data": ["29-DEC-26", "05-JAN-27"]}

    bot.run_once(datetime(2026, 12, 29, 10, 0, tzinfo=strat.IST))
    out = capsys.readouterr().out
    assert "No trade" in out
    assert "expiry day" in out
    fake_client.placeorder.assert_not_called()

    # Now run on non-expiry day with a fresh CE signal, wide spread -> skipped
    prev = _make_day(
        "2026-12-29",
        [
            ("09:15", 150, 220, 100, 160),
            ("09:20", 160, 200, 120, 180),
            ("09:25", 180, 190, 130, 175),
        ],
    )
    today = _make_day(
        "2026-12-30",
        [
            ("09:15", 120, 135, 110, 125),
            ("09:20", 125, 140, 108, 120),
            ("09:25", 120, 128, 105, 112),
            ("09:30", 110, 106, 98, 104),
            ("09:35", 104, 116, 103, 115),
            ("09:40", 115, 118, 110, 117),
            ("09:45", 116, 116, 107, 108),
        ],
    )
    combined = pd.concat([prev, today])
    fake_client.expiry.return_value = {"status": "success", "data": ["05-JAN-27"]}
    fake_client.history.return_value = combined
    fake_client.optionsymbol.return_value = {
        "status": "success",
        "symbol": "NIFTY05JAN27110CE",
        "exchange": "NFO",
        "lotsize": 65,
    }
    # Wide spread: bid=98, ask=102 on ltp=100 (4% > 1%)
    fake_client.quotes.return_value = {"status": "success", "data": {"ltp": 100.0, "bid": 98.0, "ask": 102.0}}
    bot.run_once(datetime(2026, 12, 30, 9, 50, 5, tzinfo=strat.IST))
    out2 = capsys.readouterr().out
    assert "No trade" in out2
    assert "bid-ask spread" in out2
    fake_client.placeorder.assert_not_called()

    # High premium -> lots == 0 -> "No trade" (tight spread passes)
    bot.seen_signal_keys.clear()
    fake_client.quotes.return_value = {"status": "success", "data": {"ltp": 150.0, "bid": 149.8, "ask": 150.2}}
    bot.run_once(datetime(2026, 12, 30, 9, 50, 10, tzinfo=strat.IST))
    out3 = capsys.readouterr().out
    assert "No trade" in out3
    assert "lots=0" in out3
    fake_client.placeorder.assert_not_called()

    # Valid premium (100, 1 lot) but insufficient funds -> "No trade"
    bot.seen_signal_keys.clear()
    fake_client.quotes.return_value = {"status": "success", "data": {"ltp": 100.0, "bid": 99.8, "ask": 100.2}}
    fake_client.funds.return_value = {"status": "success", "data": {"availablecash": "3000.00"}}
    bot.run_once(datetime(2026, 12, 30, 9, 50, 15, tzinfo=strat.IST))
    out4 = capsys.readouterr().out
    assert "No trade" in out4
    assert "insufficient funds" in out4
    fake_client.placeorder.assert_not_called()


def test_backtest_expiry_skip_and_gap_past_stop():
    # Previous day: Mon 2026-12-28 (NIFTY expiry is Tuesday 2026-12-29)
    prev = _make_day(
        "2026-12-28",
        [
            ("09:15", 25200, 25400, 25000, 25200),
            ("09:20", 25200, 25350, 25050, 25200),
            ("09:25", 25200, 25300, 25100, 25200),
        ],
    )
    # Tuesday 2026-12-29: direct_sweep CE signal followed by huge gap-down bar open at 09:35
    tue_gap = _make_day(
        "2026-12-29",
        [
            ("09:15", 25120, 25200, 25050, 25120),
            ("09:20", 25120, 25180, 25060, 25100),
            ("09:25", 25100, 25160, 25050, 25080),
            ("09:30", 25050, 25040, 24990, 25020),  # sweeps PDL=25000, closes 25020 (stop=24990)
            ("09:35", 24800, 24820, 24750, 24780),  # huge bar-OPEN gap past stop!
        ],
    )
    df = pd.concat([prev, tue_gap])

    # With skip_expiry_day=True, Tuesday NIFTY must be skipped
    trades_skip, stats_skip = bt.simulate_backtest_with_stats(
        market_dfs={"NIFTY": df},
        lot_sizes={"NIFTY": 65},
        max_loss_per_day=2000.0,
        max_trades_per_day=1,
        entry_mode="direct_sweep",
        sweep_scope="major",
        fixed_rr_target=2.0,
        skip_expiry_day=True,
        model_gaps=True,
        force_one_lot=True,
    )
    assert trades_skip == []
    assert stats_skip["skipped_expiry_day"] == 1

    # With skip_expiry_day=False, bar-open gap MUST trigger GAP_INDEX_STOP with loss beyond 20% stop
    trades_gap, stats_gap = bt.simulate_backtest_with_stats(
        market_dfs={"NIFTY": df},
        lot_sizes={"NIFTY": 65},
        max_loss_per_day=2000.0,
        max_trades_per_day=1,
        entry_mode="direct_sweep",
        sweep_scope="major",
        fixed_rr_target=2.0,
        skip_expiry_day=False,
        model_gaps=True,
        force_one_lot=True,
    )
    assert len(trades_gap) == 1
    assert trades_gap[0].exit_reason == "GAP_INDEX_STOP"
    assert trades_gap[0].gap_past_stop_inr > 0
    assert stats_gap["gap_exits"] == 1

    metrics = bt.compute_metrics(trades_gap)
    assert metrics["worst_day"] == pytest.approx(trades_gap[0].net_pnl_inr)
    assert metrics["worst_day_date"] == "2026-12-29"


def test_backtest_intraday_stop_gap_pct_and_one_trade_per_day():
    prev = _make_day(
        "2026-12-28",
        [
            ("09:15", 25200, 25400, 25000, 25200),
            ("09:20", 25200, 25350, 25050, 25200),
            ("09:25", 25200, 25300, 25100, 25200),
        ],
    )
    # Wednesday 2026-12-30 (non-expiry day): CE signal on 09:30, intra-bar drop breaches 20% option stop
    # without opening past stop; then a second sweep on 09:40 (must be skipped by max_trades_per_day=1).
    wed = _make_day(
        "2026-12-30",
        [
            ("09:15", 25120, 25200, 25050, 25120),
            ("09:20", 25120, 25180, 25060, 25100),
            ("09:25", 25100, 25160, 25050, 25080),
            ("09:30", 25050, 25040, 24990, 25020),  # sweeps PDL=25000, closes 25020 (stop=24990)
            ("09:35", 25020, 25030, 24850, 25010),  # opens above stop, drops intra-bar past opt stop
            ("09:40", 25010, 25030, 24980, 25025),  # second sweep — must NOT be taken (1 trade/day)
        ],
    )
    df = pd.concat([prev, wed])
    t0, _ = bt.simulate_backtest_with_stats(
        market_dfs={"NIFTY": df},
        lot_sizes={"NIFTY": 65},
        max_loss_per_day=2000.0,
        max_trades_per_day=1,
        entry_mode="direct_sweep",
        sweep_scope="major",
        fixed_rr_target=2.0,
        skip_expiry_day=True,
        model_gaps=True,
        stop_gap_pct=0.0,
        force_one_lot=True,
    )
    t10, s10 = bt.simulate_backtest_with_stats(
        market_dfs={"NIFTY": df},
        lot_sizes={"NIFTY": 65},
        max_loss_per_day=2000.0,
        max_trades_per_day=1,
        entry_mode="direct_sweep",
        sweep_scope="major",
        fixed_rr_target=2.0,
        skip_expiry_day=True,
        model_gaps=True,
        stop_gap_pct=10.0,
        force_one_lot=True,
    )
    assert len(t0) == 1
    assert len(t10) == 1
    assert t10[0].exit_reason == "PROTECT_STOP_GAP"
    assert s10["gap_exits"] == 1
    assert t10[0].net_pnl_inr < t0[0].net_pnl_inr
    assert t10[0].gap_past_stop_inr > t0[0].gap_past_stop_inr



