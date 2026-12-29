"""Unit tests for strategies/examples/nifty_sensex_sweep_fvg.py."""

from __future__ import annotations

import os
import sys
from datetime import date, datetime, time
from pathlib import Path
from unittest.mock import MagicMock

import pandas as pd
import pytest

STRAT_DIR = Path(__file__).resolve().parent.parent / "strategies" / "examples"
sys.path.insert(0, str(STRAT_DIR))

import nifty_sensex_sweep_fvg as strat  # noqa: E402
import backtest_nifty_sensex_sweep_fvg as bt  # noqa: E402


@pytest.fixture(autouse=True)
def _temp_state(monkeypatch, tmp_path):
    monkeypatch.setenv("STATE_FILE", str(tmp_path / "state.json"))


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
    # Brokerage 40 + GST ~7.2 + STT 9.75 (0.15% eff. 1 Apr 2026) + exch/sebi/stamp ~4.77 = ~62.57
    assert strat.STT_SELL_RATE == pytest.approx(0.0015)
    assert 55.0 < chg < 75.0
    # Increasing sell_val by 1000 adds 0.15% STT (1.50) + exch/sebi/GST
    chg_more_sell = bt.indian_option_roundtrip_charges(buy_val=6500.0, sell_val=7500.0, exchange="NFO")
    assert (chg_more_sell - chg) > 1.50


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


class FakeBroker:
    """Minimal in-memory broker: market orders fill, SL orders rest."""

    def __init__(self, fill_price: float = 50.0, available_cash: str = "50000.00"):
        self.orders, self.qty, self.index = [], 0, 110.0
        self.quotes_fail = self.reject_sell = self.lose_reply = False
        self.fill_price = fill_price
        self.available_cash = available_cash

    def analyzerstatus(self):
        return {"status": "success", "data": {"analyze_mode": True, "mode": "analyze"}}

    def funds(self):
        return {"status": "success", "data": {"availablecash": self.available_cash}}

    def positionbook(self):
        data = [{"quantity": str(self.qty)}] if self.qty else []
        return {"status": "success", "data": data}

    def placeorder(self, **kw):
        status = "trigger pending" if kw["price_type"] == "SL" else "complete"
        if self.reject_sell and kw["action"] == "SELL" and status == "complete":
            status = "rejected"
        if status == "complete":
            self.qty += kw["quantity"] if kw["action"] == "BUY" else -kw["quantity"]
        order = dict(
            kw,
            orderid=str(len(self.orders) + 1),
            order_status=status,
            average_price=self.fill_price,
        )
        self.orders.append(order)
        if self.lose_reply:
            return {"status": "error", "message": "timeout"}
        return {"status": "success", "orderid": order["orderid"]}

    def orderstatus(self, order_id, strategy):
        return {"status": "success", "data": self.orders[int(order_id) - 1]}

    def orderbook(self):
        return {"status": "success", "data": {"orders": self.orders}}

    def cancelorder(self, order_id, strategy):
        self.orders[int(order_id) - 1]["order_status"] = "cancelled"
        return {"status": "success"}

    def openposition(self, **kw):
        return {"status": "success", "quantity": str(self.qty)}

    def quotes(self, symbol, exchange):
        if self.quotes_fail:
            return {"status": "error"}
        return {"status": "success", "data": {"ltp": self.index}}


def _at(hh, mm):
    return datetime(2026, 12, 28, hh, mm, tzinfo=strat.IST)


@pytest.fixture
def env(monkeypatch, tmp_path):
    broker = FakeBroker()
    monkeypatch.setenv("OPENALGO_API_KEY", "dummy")
    monkeypatch.setenv("MAX_LOSS_PER_DAY", "2000")
    monkeypatch.setenv("STATE_FILE", str(tmp_path / "state.json"))
    monkeypatch.setitem(sys.modules, "openalgo", MagicMock(api=lambda **_: broker))

    def open_bot(order_id="1", lose_reply=False, submitted_premium=50.0):
        bot = strat.SweepFVGAnalyzerBot()
        bot.current_date = date(2026, 12, 28)
        broker.lose_reply = lose_reply
        broker.placeorder(symbol="X", action="BUY", price_type="MARKET", product="MIS", quantity=65)
        broker.lose_reply = False
        bot.open_trade = strat.OpenTrade(
            "NIFTY", "X", "NFO", "CE", 65, submitted_premium, 100.0, 140.0, _at(10, 0).isoformat(),
            entry_order_id=None if lose_reply else order_id,
        )
        bot.run_once(_at(10, 1))
        return bot

    return broker, open_bot


def _resting(broker):
    return [o for o in broker.orders if o["order_status"] == "trigger pending"]


def test_fill_places_one_resting_stop_and_restart_keeps_it(env):
    broker, open_bot = env
    open_bot()
    again = strat.SweepFVGAnalyzerBot()
    assert again.open_trade.status == "OPEN"
    again.run_once(_at(10, 2))
    assert len(_resting(broker)) == 1
    # Conflict resolution: default PROTECT_STOP_PCT=20 -> 50.0 * 0.80 = 40.0 (not 30.0)
    assert _resting(broker)[0]["trigger_price"] == 40.0


def test_rejected_exit_is_retried_not_forgotten(env):
    broker, open_bot = env
    bot = open_bot()
    broker.reject_sell, broker.index = True, 99.0
    bot.run_once(_at(10, 2))
    bot.run_once(_at(10, 3))
    assert bot.open_trade is not None and broker.qty == 65
    broker.reject_sell = False
    bot.run_once(_at(10, 4))
    bot.run_once(_at(10, 5))
    assert bot.open_trade is None and broker.qty == 0 and not _resting(broker)


def test_time_exit_works_without_quotes(env):
    broker, open_bot = env
    bot = open_bot()
    broker.quotes_fail = True
    bot.run_once(_at(14, 45))
    bot.run_once(_at(14, 46))
    assert broker.qty == 0 and bot.open_trade is None


def test_filled_stop_is_not_sold_again_and_counts_charges_and_slippage(env):
    broker, open_bot = env
    bot = open_bot()
    stop = _resting(broker)[0]
    stop["order_status"], stop["average_price"], broker.qty = "complete", 40.0, 0
    bot.run_once(_at(10, 2))
    assert bot.open_trade is None and broker.qty == 0
    gross_loss = 10.0 * 65
    expected_charges = strat.indian_option_roundtrip_charges(50.0 * 65, 40.0 * 65, "NFO")
    expected_slip = (50.0 + 40.0) * 65 * (0.5 / 100.0)
    assert bot.realized_loss_today == pytest.approx(gross_loss + expected_charges + expected_slip)


def test_lost_entry_reply_is_still_managed(env):
    broker, open_bot = env
    bot = open_bot(lose_reply=True)
    bot.run_once(_at(10, 2))
    assert bot.open_trade.status == "OPEN" and len(_resting(broker)) == 1


def test_conflict_single_resting_stop_20pct_below_confirmed_fill(env):
    broker, open_bot = env
    # Submitted estimate was 100.0, actual confirmed fill is 80.0 -> stop MUST be 64.0 (not 80.0)
    broker.fill_price = 80.0
    bot = open_bot(submitted_premium=100.0)
    assert bot.open_trade.entry_premium == pytest.approx(80.0)
    assert bot.open_trade.option_stop_price == pytest.approx(64.0)
    assert len(_resting(broker)) == 1
    assert _resting(broker)[0]["trigger_price"] == pytest.approx(64.0)
    # Subsequent passes must never place a second stop order
    bot.run_once(_at(10, 2))
    assert len(_resting(broker)) == 1


def test_broken_level_is_not_a_target():
    prev = _make_day("2026-12-27", [("09:15", 150, 220, 100, 160)])
    today = _make_day(
        "2026-12-28",
        [
            ("09:15", 120, 135, 110, 125),
            ("09:20", 125, 140, 108, 120),
            ("09:25", 120, 128, 105, 112),
            ("09:30", 110, 106, 98, 104),
            ("09:35", 104, 150, 103, 115),  # trades through ORH=140
            ("09:40", 115, 118, 110, 117),
            ("09:45", 116, 116, 107, 108),
        ],
    )
    sigs = strat.detect_signals_for_day("NIFTY", today, prev, min_rr=2.0)
    assert [s.index_target for s in sigs] == [150.0]  # not the broken 140


def test_bot_skips_expiry_stale_spread_zero_lots_and_insufficient_funds(monkeypatch, capsys):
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

    # Non-expiry day with fresh CE signal (09:45 bar closes 09:50:00)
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

    # Stale signal (> 90s after 09:50:00 bar close) -> "No trade"
    fake_client.quotes.return_value = {"status": "success", "data": {"ltp": 100.0, "bid": 99.8, "ask": 100.2}}
    bot.run_once(datetime(2026, 12, 30, 9, 52, 0, tzinfo=strat.IST))
    out_stale = capsys.readouterr().out
    assert "Stale signal" in out_stale
    assert "No trade" in out_stale
    fake_client.placeorder.assert_not_called()

    # Wide spread: bid=98, ask=102 on ltp=100 (4% > 1%) -> "No trade"
    fake_client.quotes.return_value = {"status": "success", "data": {"ltp": 100.0, "bid": 98.0, "ask": 102.0}}
    bot.run_once(datetime(2026, 12, 30, 9, 50, 5, tzinfo=strat.IST))
    out2 = capsys.readouterr().out
    assert "No trade" in out2
    assert "bid-ask spread" in out2
    fake_client.placeorder.assert_not_called()

    # High premium (150 * 0.20 * 65 = 1950 > 1600) -> lots == 0 -> "No trade"
    bot.seen_signal_keys.clear()
    fake_client.quotes.return_value = {"status": "success", "data": {"ltp": 150.0, "bid": 149.8, "ask": 150.2}}
    bot.run_once(datetime(2026, 12, 30, 9, 50, 10, tzinfo=strat.IST))
    out3 = capsys.readouterr().out
    assert "No trade" in out3
    assert "lots=0" in out3
    fake_client.placeorder.assert_not_called()

    # Valid premium (100, 1 lot on 1600 budget) but insufficient funds -> "No trade"
    bot.seen_signal_keys.clear()
    fake_client.quotes.return_value = {"status": "success", "data": {"ltp": 100.0, "bid": 99.8, "ask": 100.2}}
    fake_client.funds.return_value = {"status": "success", "data": {"availablecash": "3000.00"}}
    bot.run_once(datetime(2026, 12, 30, 9, 50, 15, tzinfo=strat.IST))
    out4 = capsys.readouterr().out
    assert "No trade" in out4
    assert "insufficient funds" in out4
    fake_client.placeorder.assert_not_called()


def test_conflict_entry_saved_before_order_sized_on_1600_budget(monkeypatch):
    broker = FakeBroker(fill_price=95.0, available_cash="10000.00")
    monkeypatch.setenv("OPENALGO_API_KEY", "dummy-test-key")
    monkeypatch.setenv("MARKETS", "NIFTY")
    monkeypatch.setitem(sys.modules, "openalgo", MagicMock(api=lambda **_: broker))
    bot = strat.SweepFVGAnalyzerBot()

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
    broker.expiry = lambda **_: {"status": "success", "data": ["05-JAN-27"]}
    broker.history = lambda **_: pd.concat([prev, today])
    broker.optionsymbol = lambda **_: {
        "status": "success",
        "symbol": "NIFTY05JAN27110CE",
        "exchange": "NFO",
        "lotsize": 65,
    }
    broker.quotes = lambda **_: {"status": "success", "data": {"ltp": 100.0, "bid": 99.8, "ask": 100.2}}

    bot.run_once(datetime(2026, 12, 30, 9, 50, 5, tzinfo=strat.IST))
    # Sized on 1600 / (100 * 0.20 * 65) = 1 lot (65 qty), saved as ENTERING before confirmation
    assert bot.open_trade is not None
    assert bot.open_trade.status == "ENTERING"
    assert bot.open_trade.quantity == 65
    assert bot.trades_taken_today == 1
    assert bot.state_file.exists()

    # Next pass confirms fill at 95.0 and places ONE resting stop at 20% below 95.0 = 76.0
    bot.run_once(datetime(2026, 12, 30, 9, 50, 20, tzinfo=strat.IST))
    assert bot.open_trade.status == "OPEN"
    assert bot.open_trade.entry_premium == pytest.approx(95.0)
    assert len(_resting(broker)) == 1
    assert _resting(broker)[0]["trigger_price"] == pytest.approx(76.0)


def test_backtest_expiry_skip_and_gap_past_stop():
    prev = _make_day(
        "2026-12-28",
        [
            ("09:15", 25200, 25400, 25000, 25200),
            ("09:20", 25200, 25350, 25050, 25200),
            ("09:25", 25200, 25300, 25100, 25200),
        ],
    )
    tue_gap = _make_day(
        "2026-12-29",
        [
            ("09:15", 25120, 25200, 25050, 25120),
            ("09:20", 25120, 25180, 25060, 25100),
            ("09:25", 25100, 25160, 25050, 25080),
            ("09:30", 25050, 25040, 24990, 25020),
            ("09:35", 24800, 24820, 24750, 24780),
        ],
    )
    df = pd.concat([prev, tue_gap])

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
    # Case 1: tight index_stop (24990) is reached BEFORE the 20% option stop -> exits at STOP
    # (does not pretend price kept falling to 24850 after the index stop would have exited).
    wed_tight = _make_day(
        "2026-12-30",
        [
            ("09:15", 25120, 25200, 25050, 25120),
            ("09:20", 25120, 25180, 25060, 25100),
            ("09:25", 25100, 25160, 25050, 25080),
            ("09:30", 25050, 25040, 24990, 25020),
            ("09:35", 25020, 25030, 24850, 25010),
            ("09:40", 25010, 25030, 24980, 25025),
        ],
    )
    t_tight, _ = bt.simulate_backtest_with_stats(
        market_dfs={"NIFTY": pd.concat([prev, wed_tight])},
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
    assert len(t_tight) == 1
    assert t_tight[0].exit_reason == "STOP"

    # Case 2: wide index_stop (24800) so the 20% option protective stop fires BEFORE index stop;
    # verifies extra intra-bar stop_gap_pct=10% and max_trades_per_day=1.
    wed_wide = _make_day(
        "2026-12-30",
        [
            ("09:15", 25120, 25200, 25050, 25120),
            ("09:20", 25120, 25180, 25060, 25100),
            ("09:25", 25100, 25160, 25050, 25080),
            ("09:30", 25050, 25040, 24800, 25020),  # sweeps PDL=25000, wide stop=24800
            ("09:35", 25020, 25030, 24820, 25010),  # drops intra-bar past 20% opt stop before 24800
            ("09:40", 25010, 25030, 24980, 25025),  # second sweep — must NOT be taken (1 trade/day)
        ],
    )
    df_wide = pd.concat([prev, wed_wide])
    t0, _ = bt.simulate_backtest_with_stats(
        market_dfs={"NIFTY": df_wide},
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
        market_dfs={"NIFTY": df_wide},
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


def _active_sells(broker):
    return [
        o for o in broker.orders
        if o["action"] == "SELL" and o["order_status"] in ("open", "trigger pending")
    ]


def test_triggered_unfilled_stop_cancels_confirms_rechecks_and_exits_at_market(env):
    broker, open_bot = env
    bot = open_bot()
    stop = _resting(broker)[0]
    # Simulate OpenAlgo sandbox: SL triggered, option gapped below limit -> status becomes "open",
    # unfilled, while index is still above index_stop (110.0 > 100.0).
    stop["order_status"] = "open"
    broker.fill_price = 35.0  # gap fill worse than 40.0 trigger and 38.0 limit

    bot.run_once(_at(10, 2))
    # Stop must be cancelled BEFORE market sell is placed; never two sells active at once.
    assert stop["order_status"] == "cancelled"
    assert len(_active_sells(broker)) == 0
    market_sells = [o for o in broker.orders if o["action"] == "SELL" and o["price_type"] == "MARKET"]
    assert len(market_sells) == 1
    assert market_sells[0]["quantity"] == 65
    assert broker.qty == 0
    assert bot.open_trade is not None  # stays tracked until fill is confirmed

    # Next pass confirms market exit fill and closes trade
    bot.run_once(_at(10, 3))
    assert bot.open_trade is None
    assert broker.qty == 0
    assert not _active_sells(broker)
    assert bot.realized_loss_today > (50.0 - 35.0) * 65


def test_triggered_unfilled_stop_waits_if_cancel_not_confirmed(env):
    broker, open_bot = env
    bot = open_bot()
    stop = _resting(broker)[0]
    stop["order_status"] = "open"
    orig_cancel = broker.cancelorder

    # Cancel temporarily fails (leaves order "open") -> MUST NOT send a second sell order
    broker.cancelorder = lambda order_id, strategy: {"status": "error", "message": "busy"}
    bot.run_once(_at(10, 2))
    assert len(_active_sells(broker)) == 1
    assert [o for o in broker.orders if o["action"] == "SELL" and o["price_type"] == "MARKET"] == []

    # Cancel now succeeds -> cancels, confirms, rechecks position, exits at market
    broker.cancelorder = orig_cancel
    bot.run_once(_at(10, 3))
    assert stop["order_status"] == "cancelled"
    assert len(_active_sells(broker)) == 0
    assert broker.qty == 0
    bot.run_once(_at(10, 4))
    assert bot.open_trade is None


def test_triggered_unfilled_stop_cancel_race_already_filled(env):
    broker, open_bot = env
    bot = open_bot()
    stop = _resting(broker)[0]
    stop["order_status"] = "open"

    # Simulate cancel race: stop fills completely right as cancelorder arrives
    def fill_on_cancel(order_id, strategy):
        stop["order_status"] = "complete"
        stop["average_price"] = 39.0
        broker.qty = 0
        return {"status": "error", "message": "already executed"}

    broker.cancelorder = fill_on_cancel
    bot.run_once(_at(10, 2))
    assert bot.open_trade is None
    assert broker.qty == 0
    # Must NOT place a market sell after stop already filled
    assert [o for o in broker.orders if o["action"] == "SELL" and o["price_type"] == "MARKET"] == []


def test_triggered_unfilled_stop_partial_fill_exits_only_remaining_qty(env):
    broker, open_bot = env
    bot = open_bot()
    stop = _resting(broker)[0]
    stop["order_status"] = "open"

    # Simulate partial fill of 30 qty before stop cancels, leaving 35 open
    def partial_fill_then_cancel(order_id, strategy):
        stop["order_status"] = "cancelled"
        broker.qty = 35
        return {"status": "success"}

    broker.cancelorder = partial_fill_then_cancel
    bot.run_once(_at(10, 2))
    market_sells = [o for o in broker.orders if o["action"] == "SELL" and o["price_type"] == "MARKET"]
    assert len(market_sells) == 1
    assert market_sells[0]["quantity"] == 35
    assert broker.qty == 0
    assert len(_active_sells(broker)) == 0
    bot.run_once(_at(10, 3))
    assert bot.open_trade is None


def test_pending_market_exit_never_places_second_sell(env):
    broker, open_bot = env
    bot = open_bot()
    stop = _resting(broker)[0]
    stop["order_status"] = "open"

    # Make the market exit stay "open" temporarily instead of completing immediately
    orig_place = broker.placeorder

    def open_market_exit(**kw):
        resp = orig_place(**kw)
        if kw["action"] == "SELL" and kw["price_type"] == "MARKET":
            order = broker.orders[-1]
            order["order_status"] = "open"
            broker.qty = 65
        return resp

    broker.placeorder = open_market_exit
    bot.run_once(_at(10, 2))
    assert len(_active_sells(broker)) == 1  # only the working market exit

    # Next pass while market exit is still open -> must NOT send a second sell
    bot.run_once(_at(10, 3))
    market_sells = [o for o in broker.orders if o["action"] == "SELL" and o["price_type"] == "MARKET"]
    assert len(market_sells) == 1
    assert len(_active_sells(broker)) == 1

    # Market exit fills -> closes cleanly
    market_sells[0]["order_status"] = "complete"
    market_sells[0]["average_price"] = 36.0
    broker.qty = 0
    bot.run_once(_at(10, 4))
    assert bot.open_trade is None
    assert not _active_sells(broker)
