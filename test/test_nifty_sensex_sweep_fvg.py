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

