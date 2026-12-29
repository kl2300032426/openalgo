#!/usr/bin/env python
"""
NIFTY & SENSEX Liquidity-Sweep + FVG Retest Options Strategy (Analyzer Mode Only)
=================================================================================
Designed for OpenAlgo's `/python` Strategy Host (and runnable standalone).

Markets (configured via API — no hardcoded lot sizes, expiries, or premiums):
    - NIFTY  : index on NSE_INDEX, options on NFO
    - SENSEX : index on BSE_INDEX, options on BFO

Setup (5-minute CLOSED candles only — zero look-ahead):
    - Liquidity levels:
        * Previous day high / low (PDH / PDL)
        * First 15-minute high / low (ORH / ORL from 09:15, 09:20, 09:25 bars)
        * Swing highs / lows with 2 candles on each side (confirmed causally
          only after bar i+2 has closed)
    - Sweep: price trades beyond a liquidity level and closes back inside
    - Bullish FVG: candle 3 low > candle 1 high  (gap = [c1.high, c3.low])
    - Bearish FVG: candle 3 high < candle 1 low  (gap = [c3.high, c1.low])
    - Buy CE: sweep of a low -> bullish FVG -> price returns into the gap
    - Buy PE: sweep of a high -> bearish FVG -> price returns into the gap

Levels & Filtering:
    - Index Stop   : sweep's extreme (sweep_low for CE, sweep_high for PE)
    - Index Target : nearest opposite liquidity level beyond entry
    - Skip if Reward / Risk < 2.0 on the index
    - Strike       : ATM resolved via `client.optionsymbol(offset="ATM", ...)`
    - Premium      : live quote via `client.quotes(...)`; no option target promised

Risk Controls:
    - ANALYZER MODE ONLY — refuses to place orders if `analyze_mode` is not True
    - MAX_LOSS_PER_DAY (INR) required from env var; refuses to trade if unset/<=0
    - Lots sized assuming FULL PREMIUM LOSS:
          lots = floor(remaining_daily_loss_budget / (premium * lotsize))
    - Max 2 trades per day, max 1 open position at a time across both indices
    - No new entries after LAST_ENTRY_TIME (default 14:25 IST)
    - Mandatory exit at EXIT_TIME (default 14:45 IST)

Environment Variables (OpenAlgo /python host):
    OPENALGO_API_KEY   : injected by OpenAlgo
    HOST_SERVER        : inherited from OpenAlgo .env (fallback OPENALGO_HOST)
    WEBSOCKET_URL      : inherited from OpenAlgo .env
    STRATEGY_NAME      : injected by OpenAlgo (default "NIFTY_SENSEX_SWEEP_FVG")
    MAX_LOSS_PER_DAY   : REQUIRED positive INR number (e.g. "5000")
    MARKETS            : comma list, default "NIFTY,SENSEX"
    MIN_RR             : default "2.0"
    MAX_TRADES_PER_DAY : default "2"
    MAX_WAIT_BARS      : max 5m bars from sweep to retest, default "12"
    ENTRY_MODE         : "fvg_retest" (default) or "direct_sweep"
    SWEEP_SCOPE        : "all" (default) or "major" (PDH/PDL/ORH/ORL only)
    TARGET_MODE        : "all" (default) or "major" (PDH/PDL/ORH/ORL only)
    FIXED_RR_TARGET    : optional float (e.g. "2.0") to use fixed R target
    POLL_SECONDS       : default "15"
    PRODUCT            : default "MIS"
    EXIT_TIME          : default "14:45" (HH:MM IST)
    LAST_ENTRY_TIME    : default "14:25" (HH:MM IST)
    DRY_RUN_ONLY       : "true" prints signals without calling placeorder()

All OpenAlgo calls use verified SDK methods from docs/api and examples/python:
    analyzerstatus, expiry, optionsymbol, quotes, symbol,
    history, positionbook, openposition, placeorder.
"""

from __future__ import annotations

import math
import os
import re
import time as time_mod
from dataclasses import dataclass, field
from datetime import date, datetime, time, timedelta
from typing import Any
from zoneinfo import ZoneInfo

import pandas as pd

IST = ZoneInfo("Asia/Kolkata")

MARKET_SPECS: dict[str, dict[str, str]] = {
    "NIFTY": {
        "index_symbol": "NIFTY",
        "index_exchange": "NSE_INDEX",
        "option_exchange": "NFO",
    },
    "SENSEX": {
        "index_symbol": "SENSEX",
        "index_exchange": "BSE_INDEX",
        "option_exchange": "BFO",
    },
}

DEFAULT_MIN_RR = 2.0
DEFAULT_MAX_TRADES_PER_DAY = 2
DEFAULT_MAX_WAIT_BARS = 12
DEFAULT_POLL_SECONDS = 15
DEFAULT_EXIT_TIME = "14:45"
DEFAULT_LAST_ENTRY_TIME = "14:25"
MARKET_OPEN_TIME = time(9, 15)
CANDLE_MINUTES = 5
SWING_LOOKBACK = 2


# =============================================================================
# Data structures
# =============================================================================


@dataclass(frozen=True)
class LiquidityLevel:
    price: float
    kind: str  # "high" or "low"
    source: str  # "PDH", "PDL", "ORH", "ORL", "SWING_H", "SWING_L"
    formed_at: pd.Timestamp
    available_at: pd.Timestamp


@dataclass
class PendingSetup:
    direction: str  # "CE" or "PE"
    sweep_idx: int
    sweep_time: pd.Timestamp
    sweep_level: float
    sweep_level_source: str
    sweep_extreme: float
    fvg_c1_idx: int | None = None
    fvg_c1_time: pd.Timestamp | None = None
    fvg_c2_time: pd.Timestamp | None = None
    fvg_c3_idx: int | None = None
    fvg_c3_time: pd.Timestamp | None = None
    gap_low: float | None = None
    gap_high: float | None = None


@dataclass(frozen=True)
class Signal:
    market: str
    option_type: str  # "CE" or "PE"
    index_entry: float
    index_stop: float
    index_target: float
    risk_points: float
    reward_points: float
    rr: float
    sweep_source: str
    sweep_level: float
    target_source: str
    sweep_time: pd.Timestamp
    fvg_c1_time: pd.Timestamp
    fvg_c2_time: pd.Timestamp
    fvg_c3_time: pd.Timestamp
    entry_time: pd.Timestamp
    gap_low: float
    gap_high: float
    entry_bar_idx: int


@dataclass
class OpenTrade:
    market: str
    option_symbol: str
    option_exchange: str
    option_type: str
    strike: str
    lotsize: int
    lots: int
    quantity: int
    entry_premium: float
    index_entry: float
    index_stop: float
    index_target: float
    rr: float
    entry_time: datetime
    trigger_info: dict[str, Any] = field(default_factory=dict)


# =============================================================================
# Helpers
# =============================================================================


def parse_hhmm(value: str) -> time:
    hh, mm = value.strip().split(":", 1)
    return time(int(hh), int(mm))


def format_expiry_for_option_api(expiry_str: str) -> str:
    """Convert expiry string like '29-DEC-26' -> '29DEC26' for optionsymbol/optionchain."""
    cleaned = expiry_str.strip().upper().replace("-", "")
    if re.fullmatch(r"\d{2}[A-Z]{3}\d{2}", cleaned):
        return cleaned
    for fmt in ("%d-%b-%y", "%d%b%y", "%d-%B-%y", "%d%B%y", "%Y-%m-%d"):
        try:
            return datetime.strptime(expiry_str.strip().upper(), fmt).strftime("%d%b%y").upper()
        except ValueError:
            continue
    return cleaned


def parse_expiry_dt(expiry_str: str) -> datetime:
    for fmt in ("%d-%b-%y", "%d%b%y", "%d-%B-%y", "%d%B%y", "%Y-%m-%d"):
        try:
            return datetime.strptime(expiry_str.strip().upper(), fmt)
        except ValueError:
            continue
    return datetime.max


def extract_strike_from_symbol(option_symbol: str, option_type: str) -> str:
    """Extract numeric strike from OpenAlgo symbol like 'NIFTY29DEC2625350CE'."""
    sym = option_symbol.upper().strip()
    otype = re.escape(option_type.upper())
    # Standard OpenAlgo format: <UNDERLYING><DDMMMYY><STRIKE><CE|PE>
    match = re.search(rf"\d{{2}}[A-Z]{{3}}\d{{2}}(\d+(?:\.\d+)?){otype}$", sym)
    if match:
        return match.group(1)
    fallback = re.search(rf"(\d+(?:\.\d+)?){otype}$", sym)
    return fallback.group(1) if fallback else option_symbol


def normalize_ohlc(df: pd.DataFrame) -> pd.DataFrame:
    """Ensure IST-indexed, sorted, numeric OHLC DataFrame without duplicate timestamps."""
    if df is None or not isinstance(df, pd.DataFrame) or df.empty:
        return pd.DataFrame(columns=["open", "high", "low", "close", "volume"])

    out = df.copy()
    if not isinstance(out.index, pd.DatetimeIndex):
        if "timestamp" in out.columns:
            ts = pd.to_datetime(out["timestamp"], unit="s", utc=True).dt.tz_convert(IST)
            out = out.set_index(ts)
        else:
            out.index = pd.to_datetime(out.index)

    if out.index.tz is None:
        out.index = out.index.tz_localize(IST)
    else:
        out.index = out.index.tz_convert(IST)

    out.columns = [str(c).lower() for c in out.columns]
    for col in ("open", "high", "low", "close"):
        out[col] = pd.to_numeric(out[col], errors="coerce")
    if "volume" in out.columns:
        out["volume"] = pd.to_numeric(out["volume"], errors="coerce").fillna(0.0)
    else:
        out["volume"] = 0.0

    out = out.dropna(subset=["open", "high", "low", "close"])
    out = out.sort_index()
    out = out[~out.index.duplicated(keep="first")]
    return out


def filter_closed_candles(
    df: pd.DataFrame,
    now_ist: datetime,
    interval_minutes: int = CANDLE_MINUTES,
) -> pd.DataFrame:
    """Drop any forming candle whose close time (start + interval) is after now_ist."""
    if df.empty:
        return df
    now_ts = pd.Timestamp(now_ist)
    if now_ts.tzinfo is None:
        now_ts = now_ts.tz_localize(IST)
    else:
        now_ts = now_ts.tz_convert(IST)
    cutoff = now_ts - timedelta(minutes=interval_minutes)
    return df[df.index <= cutoff]


def compute_position_lots(
    remaining_daily_loss_budget: float,
    premium: float,
    lotsize: int,
) -> tuple[int, float]:
    """
    Size lots assuming the FULL option premium can be lost.
    Returns (lots, full_premium_risk_inr).
    """
    if remaining_daily_loss_budget <= 0 or premium <= 0 or lotsize <= 0:
        return 0, 0.0
    risk_per_lot = premium * lotsize
    lots = int(math.floor(remaining_daily_loss_budget / risk_per_lot))
    return lots, lots * risk_per_lot


# =============================================================================
# Core Causal Price-Action Engine (shared between live host and backtest)
# =============================================================================


def find_confirmed_swings(
    day_df: pd.DataFrame,
    lookback: int = SWING_LOOKBACK,
) -> list[LiquidityLevel]:
    """
    Find swing highs/lows with `lookback` candles on each side.
    A swing at bar `i` is only marked `available_at` bar `i + lookback`
    so it can NEVER cause look-ahead bias.
    """
    levels: list[LiquidityLevel] = []
    n = len(day_df)
    if n < 2 * lookback + 1:
        return levels

    highs = day_df["high"].to_numpy()
    lows = day_df["low"].to_numpy()
    idx = day_df.index

    for i in range(lookback, n - lookback):
        left_h = highs[i - lookback : i]
        right_h = highs[i + 1 : i + lookback + 1]
        if highs[i] > left_h.max() and highs[i] > right_h.max():
            levels.append(
                LiquidityLevel(
                    price=float(highs[i]),
                    kind="high",
                    source="SWING_H",
                    formed_at=idx[i],
                    available_at=idx[i + lookback],
                )
            )

        left_l = lows[i - lookback : i]
        right_l = lows[i + 1 : i + lookback + 1]
        if lows[i] < left_l.min() and lows[i] < right_l.min():
            levels.append(
                LiquidityLevel(
                    price=float(lows[i]),
                    kind="low",
                    source="SWING_L",
                    formed_at=idx[i],
                    available_at=idx[i + lookback],
                )
            )

    return levels


MAJOR_SOURCES = frozenset({"PDH", "PDL", "ORH", "ORL"})


def _pick_opposite_target(
    levels: list[LiquidityLevel],
    direction: str,
    entry_price: float,
    stop_price: float,
    bar_time: pd.Timestamp,
    target_mode: str = "all",
    fixed_rr_target: float | None = None,
) -> LiquidityLevel | None:
    """Nearest confirmed opposite liquidity level strictly beyond entry (or fixed-R target)."""
    if fixed_rr_target is not None:
        risk = (entry_price - stop_price) if direction == "CE" else (stop_price - entry_price)
        if risk <= 0:
            return None
        price = (
            entry_price + risk * fixed_rr_target
            if direction == "CE"
            else entry_price - risk * fixed_rr_target
        )
        return LiquidityLevel(
            price=price,
            kind="high" if direction == "CE" else "low",
            source=f"FIXED_{fixed_rr_target:g}R",
            formed_at=bar_time,
            available_at=bar_time,
        )

    allowed = MAJOR_SOURCES if target_mode == "major" else None
    if direction == "CE":
        cands = [
            lv
            for lv in levels
            if lv.kind == "high"
            and lv.available_at <= bar_time
            and lv.price > entry_price
            and (allowed is None or lv.source in allowed)
        ]
        return min(cands, key=lambda lv: lv.price) if cands else None
    else:
        cands = [
            lv
            for lv in levels
            if lv.kind == "low"
            and lv.available_at <= bar_time
            and lv.price < entry_price
            and (allowed is None or lv.source in allowed)
        ]
        return max(cands, key=lambda lv: lv.price) if cands else None


def detect_signals_for_day(
    market: str,
    day_df: pd.DataFrame,
    prev_day_df: pd.DataFrame | None,
    min_rr: float = DEFAULT_MIN_RR,
    max_wait_bars: int = DEFAULT_MAX_WAIT_BARS,
    last_entry_time: time = time(14, 25),
    swing_lookback: int = SWING_LOOKBACK,
    entry_mode: str = "fvg_retest",
    sweep_scope: str = "all",
    target_mode: str = "all",
    fixed_rr_target: float | None = None,
) -> list[Signal]:
    """
    Causally detect Liquidity-Sweep + FVG-Retest signals on ONE trading day's
    closed 5-minute candles. Uses ONLY data known up to each bar's close.
    """
    if day_df.empty or prev_day_df is None or prev_day_df.empty:
        return []

    first_bar_time = day_df.index[0]
    levels: list[LiquidityLevel] = [
        LiquidityLevel(
            price=float(prev_day_df["high"].max()),
            kind="high",
            source="PDH",
            formed_at=prev_day_df.index[-1],
            available_at=first_bar_time,
        ),
        LiquidityLevel(
            price=float(prev_day_df["low"].min()),
            kind="low",
            source="PDL",
            formed_at=prev_day_df.index[-1],
            available_at=first_bar_time,
        ),
    ]

    # Include previous day's confirmed swing highs/lows (already known at market open)
    for lv in find_confirmed_swings(prev_day_df, lookback=swing_lookback):
        levels.append(
            LiquidityLevel(
                price=lv.price,
                kind=lv.kind,
                source=f"PREV_{lv.source}",
                formed_at=lv.formed_at,
                available_at=first_bar_time,
            )
        )

    # First 15-minute Opening Range (09:15, 09:20, 09:25 bars) — known after 09:25 bar closes
    or_bars = day_df[
        (day_df.index.time >= MARKET_OPEN_TIME) & (day_df.index.time < time(9, 30))
    ]
    if len(or_bars) >= 3:
        or_avail = or_bars.index[2]  # closing of 09:25 bar (usable on subsequent bars)
        levels.append(
            LiquidityLevel(
                price=float(or_bars["high"].max()),
                kind="high",
                source="ORH",
                formed_at=or_avail,
                available_at=or_avail,
            )
        )
        levels.append(
            LiquidityLevel(
                price=float(or_bars["low"].min()),
                kind="low",
                source="ORL",
                formed_at=or_avail,
                available_at=or_avail,
            )
        )

    # Add today's swing highs/lows, each strictly gated by `available_at = idx[i + lookback]`
    levels.extend(find_confirmed_swings(day_df, lookback=swing_lookback))

    highs = day_df["high"].to_numpy()
    lows = day_df["low"].to_numpy()
    closes = day_df["close"].to_numpy()
    times = day_df.index

    pending_ce: PendingSetup | None = None
    pending_pe: PendingSetup | None = None
    signals: list[Signal] = []

    for i in range(len(day_df)):
        ts = times[i]
        bar_high = float(highs[i])
        bar_low = float(lows[i])
        bar_close = float(closes[i])

        # Levels confirmed BEFORE this bar opened (prevents same-bar self-sweep)
        sweep_filter = MAJOR_SOURCES if sweep_scope == "major" else None
        active_highs = [
            lv
            for lv in levels
            if lv.kind == "high" and lv.available_at < ts and (sweep_filter is None or lv.source in sweep_filter)
        ]
        active_lows = [
            lv
            for lv in levels
            if lv.kind == "low" and lv.available_at < ts and (sweep_filter is None or lv.source in sweep_filter)
        ]

        # Optional direct-sweep mode (enter on sweep bar close without waiting for FVG retest)
        if entry_mode == "direct_sweep":
            if ts.time() <= last_entry_time:
                swept_lows = [lv for lv in active_lows if bar_low < lv.price < bar_close]
                if swept_lows:
                    chosen = min(swept_lows, key=lambda lv: lv.price)
                    entry = bar_close
                    stop = bar_low
                    risk = entry - stop
                    target_lv = _pick_opposite_target(
                        levels, "CE", entry, stop, ts, target_mode=target_mode, fixed_rr_target=fixed_rr_target
                    )
                    if risk > 0 and target_lv is not None:
                        reward = target_lv.price - entry
                        rr = reward / risk
                        if rr >= min_rr:
                            signals.append(
                                Signal(
                                    market=market,
                                    option_type="CE",
                                    index_entry=entry,
                                    index_stop=stop,
                                    index_target=target_lv.price,
                                    risk_points=risk,
                                    reward_points=reward,
                                    rr=rr,
                                    sweep_source=chosen.source,
                                    sweep_level=chosen.price,
                                    target_source=target_lv.source,
                                    sweep_time=ts,
                                    fvg_c1_time=ts,
                                    fvg_c2_time=ts,
                                    fvg_c3_time=ts,
                                    entry_time=ts,
                                    gap_low=entry,
                                    gap_high=entry,
                                    entry_bar_idx=i,
                                )
                            )
                swept_highs = [lv for lv in active_highs if bar_high > lv.price > bar_close]
                if swept_highs:
                    chosen = max(swept_highs, key=lambda lv: lv.price)
                    entry = bar_close
                    stop = bar_high
                    risk = stop - entry
                    target_lv = _pick_opposite_target(
                        levels, "PE", entry, stop, ts, target_mode=target_mode, fixed_rr_target=fixed_rr_target
                    )
                    if risk > 0 and target_lv is not None:
                        reward = entry - target_lv.price
                        rr = reward / risk
                        if rr >= min_rr:
                            signals.append(
                                Signal(
                                    market=market,
                                    option_type="PE",
                                    index_entry=entry,
                                    index_stop=stop,
                                    index_target=target_lv.price,
                                    risk_points=risk,
                                    reward_points=reward,
                                    rr=rr,
                                    sweep_source=chosen.source,
                                    sweep_level=chosen.price,
                                    target_source=target_lv.source,
                                    sweep_time=ts,
                                    fvg_c1_time=ts,
                                    fvg_c2_time=ts,
                                    fvg_c3_time=ts,
                                    entry_time=ts,
                                    gap_low=entry,
                                    gap_high=entry,
                                    entry_bar_idx=i,
                                )
                            )
            continue

        # ------------------------------------------------------------------
        # 1) Manage existing pending CE setup
        # ------------------------------------------------------------------
        if pending_ce is not None:
            if (i - pending_ce.sweep_idx) > max_wait_bars:
                pending_ce = None
            elif bar_low <= pending_ce.sweep_extreme:
                # Sweep extreme violated before valid entry -> setup invalidated
                pending_ce = None
            elif pending_ce.fvg_c3_idx is None:
                # Look for bullish FVG (c1 >= sweep_idx, c3 == i): c3.low > c1.high
                c1_idx = i - 2
                if c1_idx >= pending_ce.sweep_idx:
                    c1_high = float(highs[c1_idx])
                    if bar_low > c1_high:
                        pending_ce.fvg_c1_idx = c1_idx
                        pending_ce.fvg_c1_time = times[c1_idx]
                        pending_ce.fvg_c2_time = times[i - 1]
                        pending_ce.fvg_c3_idx = i
                        pending_ce.fvg_c3_time = ts
                        pending_ce.gap_low = c1_high
                        pending_ce.gap_high = bar_low
            else:
                # Wait for retest into bullish FVG [gap_low, gap_high] without closing below gap_low
                assert pending_ce.gap_low is not None and pending_ce.gap_high is not None
                if bar_low <= pending_ce.gap_high and bar_close >= pending_ce.gap_low:
                    if ts.time() <= last_entry_time:
                        entry = bar_close
                        stop = pending_ce.sweep_extreme
                        risk = entry - stop
                        target_lv = _pick_opposite_target(
                            levels, "CE", entry, stop, ts, target_mode=target_mode, fixed_rr_target=fixed_rr_target
                        )
                        if risk > 0 and target_lv is not None:
                            reward = target_lv.price - entry
                            rr = reward / risk
                            if rr >= min_rr:
                                signals.append(
                                    Signal(
                                        market=market,
                                        option_type="CE",
                                        index_entry=entry,
                                        index_stop=stop,
                                        index_target=target_lv.price,
                                        risk_points=risk,
                                        reward_points=reward,
                                        rr=rr,
                                        sweep_source=pending_ce.sweep_level_source,
                                        sweep_level=pending_ce.sweep_level,
                                        target_source=target_lv.source,
                                        sweep_time=pending_ce.sweep_time,
                                        fvg_c1_time=pending_ce.fvg_c1_time,  # type: ignore[arg-type]
                                        fvg_c2_time=pending_ce.fvg_c2_time,  # type: ignore[arg-type]
                                        fvg_c3_time=pending_ce.fvg_c3_time,  # type: ignore[arg-type]
                                        entry_time=ts,
                                        gap_low=pending_ce.gap_low,
                                        gap_high=pending_ce.gap_high,
                                        entry_bar_idx=i,
                                    )
                                )
                    pending_ce = None
                elif bar_close < pending_ce.gap_low:
                    # Broke straight through the FVG -> cancel setup
                    pending_ce = None

        # ------------------------------------------------------------------
        # 2) Manage existing pending PE setup
        # ------------------------------------------------------------------
        if pending_pe is not None:
            if (i - pending_pe.sweep_idx) > max_wait_bars:
                pending_pe = None
            elif bar_high >= pending_pe.sweep_extreme:
                pending_pe = None
            elif pending_pe.fvg_c3_idx is None:
                c1_idx = i - 2
                if c1_idx >= pending_pe.sweep_idx:
                    c1_low = float(lows[c1_idx])
                    if bar_high < c1_low:
                        pending_pe.fvg_c1_idx = c1_idx
                        pending_pe.fvg_c1_time = times[c1_idx]
                        pending_pe.fvg_c2_time = times[i - 1]
                        pending_pe.fvg_c3_idx = i
                        pending_pe.fvg_c3_time = ts
                        pending_pe.gap_low = bar_high
                        pending_pe.gap_high = c1_low
            else:
                assert pending_pe.gap_low is not None and pending_pe.gap_high is not None
                if bar_high >= pending_pe.gap_low and bar_close <= pending_pe.gap_high:
                    if ts.time() <= last_entry_time:
                        entry = bar_close
                        stop = pending_pe.sweep_extreme
                        risk = stop - entry
                        target_lv = _pick_opposite_target(
                            levels, "PE", entry, stop, ts, target_mode=target_mode, fixed_rr_target=fixed_rr_target
                        )
                        if risk > 0 and target_lv is not None:
                            reward = entry - target_lv.price
                            rr = reward / risk
                            if rr >= min_rr:
                                signals.append(
                                    Signal(
                                        market=market,
                                        option_type="PE",
                                        index_entry=entry,
                                        index_stop=stop,
                                        index_target=target_lv.price,
                                        risk_points=risk,
                                        reward_points=reward,
                                        rr=rr,
                                        sweep_source=pending_pe.sweep_level_source,
                                        sweep_level=pending_pe.sweep_level,
                                        target_source=target_lv.source,
                                        sweep_time=pending_pe.sweep_time,
                                        fvg_c1_time=pending_pe.fvg_c1_time,  # type: ignore[arg-type]
                                        fvg_c2_time=pending_pe.fvg_c2_time,  # type: ignore[arg-type]
                                        fvg_c3_time=pending_pe.fvg_c3_time,  # type: ignore[arg-type]
                                        entry_time=ts,
                                        gap_low=pending_pe.gap_low,
                                        gap_high=pending_pe.gap_high,
                                        entry_bar_idx=i,
                                    )
                                )
                    pending_pe = None
                elif bar_close > pending_pe.gap_high:
                    pending_pe = None

        # ------------------------------------------------------------------
        # 3) Detect fresh liquidity sweeps on this closed bar
        # ------------------------------------------------------------------
        if pending_ce is None and active_lows:
            swept_lows = [lv for lv in active_lows if bar_low < lv.price < bar_close]
            if swept_lows:
                chosen = min(swept_lows, key=lambda lv: lv.price)
                pending_ce = PendingSetup(
                    direction="CE",
                    sweep_idx=i,
                    sweep_time=ts,
                    sweep_level=chosen.price,
                    sweep_level_source=chosen.source,
                    sweep_extreme=bar_low,
                )

        if pending_pe is None and active_highs:
            swept_highs = [lv for lv in active_highs if bar_high > lv.price > bar_close]
            if swept_highs:
                chosen = max(swept_highs, key=lambda lv: lv.price)
                pending_pe = PendingSetup(
                    direction="PE",
                    sweep_idx=i,
                    sweep_time=ts,
                    sweep_level=chosen.price,
                    sweep_level_source=chosen.source,
                    sweep_extreme=bar_high,
                )

    return signals


def format_signal_report(
    sig: Signal,
    option_symbol: str,
    strike: str,
    option_exchange: str,
    expiry_date: str,
    premium: float,
    lotsize: int,
    lots: int,
    bid: float | None = None,
    ask: float | None = None,
) -> str:
    """Format a signal using every field requested by the trader."""
    full_risk = lots * lotsize * premium
    spread_txt = ""
    if bid and ask and bid > 0 and ask > 0:
        spread_txt = f" (Bid {bid:.2f} / Ask {ask:.2f})"
    return (
        "\n"
        "================================================================\n"
        f"SIGNAL: BUY {sig.market} {strike} {sig.option_type}\n"
        "----------------------------------------------------------------\n"
        f"Index          : {sig.market}\n"
        f"Option Symbol  : {option_symbol} ({option_exchange}, expiry {expiry_date})\n"
        f"Strike / Side  : {strike} {sig.option_type}\n"
        f"Live Premium   : Rs.{premium:.2f}{spread_txt}\n"
        f"Lot Size / Qty : {lotsize} x {lots} lot(s) = {lots * lotsize} qty\n"
        f"Full-Prem Risk : Rs.{full_risk:,.2f} (sized assuming 100% premium loss)\n"
        f"Index Entry    : {sig.index_entry:.2f}\n"
        f"Index Stop     : {sig.index_stop:.2f} (sweep of {sig.sweep_source} @ {sig.sweep_level:.2f})\n"
        f"Index Target   : {sig.index_target:.2f} ({sig.target_source})\n"
        f"Reward-to-Risk : {sig.rr:.2f}R (risk {sig.risk_points:.2f} pts / reward {sig.reward_points:.2f} pts)\n"
        f"FVG Gap Zone   : {sig.gap_low:.2f} - {sig.gap_high:.2f}\n"
        f"Trigger Times  : Sweep={sig.sweep_time.strftime('%Y-%m-%d %H:%M IST')} | "
        f"FVG=[{sig.fvg_c1_time.strftime('%H:%M')}, {sig.fvg_c2_time.strftime('%H:%M')}, {sig.fvg_c3_time.strftime('%H:%M')}] | "
        f"Entry={sig.entry_time.strftime('%H:%M IST')}\n"
        "Note           : Option target price is NOT promised (depends on IV, delta, gamma, theta).\n"
        "================================================================\n"
    )


# =============================================================================
# OpenAlgo /python Host Bot
# =============================================================================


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
        self.dry_run_only = os.getenv("DRY_RUN_ONLY", "false").strip().lower() == "true"

        raw_max_loss = os.getenv("MAX_LOSS_PER_DAY", "").strip()
        if not raw_max_loss:
            raise RuntimeError(
                "MAX_LOSS_PER_DAY is blank. Set MAX_LOSS_PER_DAY (positive INR amount) before running."
            )
        self.max_loss_per_day = float(raw_max_loss)
        if self.max_loss_per_day <= 0:
            raise RuntimeError(f"MAX_LOSS_PER_DAY must be > 0, got {self.max_loss_per_day}")

        requested = [m.strip().upper() for m in os.getenv("MARKETS", "NIFTY,SENSEX").split(",") if m.strip()]
        invalid = [m for m in requested if m not in MARKET_SPECS]
        if invalid:
            raise RuntimeError(f"Unsupported MARKETS={invalid}. Allowed: {list(MARKET_SPECS)}")
        self.markets = requested

        self.client = api(api_key=api_key, host=self.host, ws_url=self.ws_url)

        # Daily state
        self.current_date: date | None = None
        self.trades_taken_today = 0
        self.realized_loss_today = 0.0
        self.seen_signal_keys: set[tuple[str, str, str]] = set()
        self.open_trade: OpenTrade | None = None

        print(f"[INIT] {self.strategy_name} | Host={self.host} | Markets={self.markets}")
        print(
            f"[INIT] MaxLoss/Day=Rs.{self.max_loss_per_day:,.2f} | MinRR={self.min_rr:.2f} | "
            f"MaxTrades/Day={self.max_trades_per_day} | LastEntry={self.last_entry_time.strftime('%H:%M')} | "
            f"Exit={self.exit_time.strftime('%H:%M')} IST | DryRunOnly={self.dry_run_only}"
        )

    def _reset_day_if_needed(self, today: date) -> None:
        if self.current_date != today:
            self.current_date = today
            self.trades_taken_today = 0
            self.realized_loss_today = 0.0
            self.seen_signal_keys.clear()
            print(f"[DAY] Reset daily counters for {today.isoformat()}")

    def _require_analyzer_mode(self) -> bool:
        """
        Fail-closed safety gate: refuse to trade unless OpenAlgo confirms
        analyzer (sandbox) mode is ON.
        """
        resp = self.client.analyzerstatus()
        if not isinstance(resp, dict) or resp.get("status") != "success":
            print(f"[REFUSE] Could not verify analyzerstatus(): {resp}")
            return False
        data = resp.get("data") or {}
        if data.get("analyze_mode") is not True or data.get("mode") != "analyze":
            print(
                "[REFUSE] Live mode detected (analyze_mode="
                f"{data.get('analyze_mode')}, mode={data.get('mode')}). "
                "This strategy runs ONLY in Analyzer Mode. Refusing to place orders."
            )
            return False
        return True

    def _has_broker_open_position(self) -> bool:
        resp = self.client.positionbook()
        if not isinstance(resp, dict) or resp.get("status") != "success":
            print(f"[WARN] Could not verify positionbook(): {resp} — blocking new entry for safety.")
            return True
        positions = resp.get("data") or []
        for pos in positions:
            try:
                qty = int(float(pos.get("quantity", 0)))
            except (TypeError, ValueError):
                qty = 0
            if qty != 0:
                return True
        return False

    def _get_nearest_expiry(self, market: str) -> str | None:
        spec = MARKET_SPECS[market]
        resp = self.client.expiry(
            symbol=spec["index_symbol"],
            exchange=spec["option_exchange"],
            instrumenttype="options",
        )
        if not isinstance(resp, dict) or resp.get("status") != "success":
            print(f"[WARN] expiry() failed for {market}: {resp}")
            return None
        expiries = resp.get("data") or []
        if not expiries:
            print(f"[WARN] No expiries returned for {market}")
            return None
        today = datetime.now(IST).date()
        future_exps = [e for e in expiries if parse_expiry_dt(e).date() >= today]
        chosen = sorted(future_exps or expiries, key=parse_expiry_dt)[0]
        return format_expiry_for_option_api(chosen)

    def _resolve_atm_option(self, market: str, option_type: str, expiry_code: str) -> dict[str, Any] | None:
        spec = MARKET_SPECS[market]
        resp = self.client.optionsymbol(
            underlying=spec["index_symbol"],
            exchange=spec["index_exchange"],
            expiry_date=expiry_code,
            offset="ATM",
            option_type=option_type,
        )
        if not isinstance(resp, dict) or resp.get("status") != "success":
            print(f"[WARN] optionsymbol() failed for {market} {expiry_code} {option_type}: {resp}")
            return None

        opt_symbol = str(resp.get("symbol", "")).strip()
        opt_exchange = str(resp.get("exchange", spec["option_exchange"])).strip()
        lotsize = int(resp.get("lotsize") or 0)
        if lotsize <= 0 and opt_symbol:
            sym_info = self.client.symbol(symbol=opt_symbol, exchange=opt_exchange)
            if isinstance(sym_info, dict) and sym_info.get("status") == "success":
                lotsize = int((sym_info.get("data") or {}).get("lotsize") or 0)

        if not opt_symbol or lotsize <= 0:
            print(f"[WARN] Invalid option symbol/lotsize for {market}: {resp}")
            return None

        q = self.client.quotes(symbol=opt_symbol, exchange=opt_exchange)
        if not isinstance(q, dict) or q.get("status") != "success":
            print(f"[WARN] quotes() failed for {opt_symbol}: {q}")
            return None
        qdata = q.get("data") or {}
        ltp = float(qdata.get("ltp") or 0.0)
        bid = float(qdata.get("bid") or 0.0)
        ask = float(qdata.get("ask") or 0.0)
        if ltp <= 0:
            print(f"[WARN] Non-positive option LTP for {opt_symbol}: {qdata}")
            return None

        return {
            "symbol": opt_symbol,
            "exchange": opt_exchange,
            "strike": extract_strike_from_symbol(opt_symbol, option_type),
            "lotsize": lotsize,
            "ltp": ltp,
            "bid": bid if bid > 0 else None,
            "ask": ask if ask > 0 else None,
            "expiry": expiry_code,
        }

    def _fetch_closed_5m(self, market: str, now_ist: datetime) -> tuple[pd.DataFrame, pd.DataFrame | None]:
        spec = MARKET_SPECS[market]
        end_date = now_ist.strftime("%Y-%m-%d")
        start_date = (now_ist - timedelta(days=10)).strftime("%Y-%m-%d")
        raw = self.client.history(
            symbol=spec["index_symbol"],
            exchange=spec["index_exchange"],
            interval="5m",
            start_date=start_date,
            end_date=end_date,
        )
        if not isinstance(raw, pd.DataFrame) or raw.empty:
            print(f"[WARN] history() returned no data for {market}: {raw}")
            return pd.DataFrame(), None

        df = filter_closed_candles(normalize_ohlc(raw), now_ist, interval_minutes=CANDLE_MINUTES)
        if df.empty:
            return pd.DataFrame(), None

        today = now_ist.date()
        dates = sorted(set(df.index.date))
        prev_dates = [d for d in dates if d < today]
        if today not in dates or not prev_dates:
            return pd.DataFrame(), None

        today_df = df[df.index.date == today]
        prev_df = df[df.index.date == prev_dates[-1]]
        return today_df, prev_df

    def _manage_open_trade(self, now_ist: datetime) -> None:
        trade = self.open_trade
        if trade is None:
            return

        spec = MARKET_SPECS[trade.market]
        q_idx = self.client.quotes(symbol=spec["index_symbol"], exchange=spec["index_exchange"])
        if not isinstance(q_idx, dict) or q_idx.get("status") != "success":
            print(f"[WARN] Could not fetch index quote to manage {trade.option_symbol}: {q_idx}")
            return
        idx_ltp = float((q_idx.get("data") or {}).get("ltp") or 0.0)
        if idx_ltp <= 0:
            return

        exit_reason: str | None = None
        if now_ist.time() >= self.exit_time:
            exit_reason = f"TIME_EXIT_{self.exit_time.strftime('%H:%M')}"
        elif trade.option_type == "CE":
            if idx_ltp <= trade.index_stop:
                exit_reason = "INDEX_STOP"
            elif idx_ltp >= trade.index_target:
                exit_reason = "INDEX_TARGET"
        else:
            if idx_ltp >= trade.index_stop:
                exit_reason = "INDEX_STOP"
            elif idx_ltp <= trade.index_target:
                exit_reason = "INDEX_TARGET"

        if not exit_reason:
            print(
                f"[{now_ist.strftime('%H:%M:%S')}] OPEN {trade.option_symbol} x{trade.quantity} | "
                f"{trade.market}={idx_ltp:.2f} | Stop={trade.index_stop:.2f} | Target={trade.index_target:.2f}"
            )
            return

        if not self._require_analyzer_mode():
            return

        q_opt = self.client.quotes(symbol=trade.option_symbol, exchange=trade.option_exchange)
        exit_prem = trade.entry_premium
        if isinstance(q_opt, dict) and q_opt.get("status") == "success":
            exit_prem = float((q_opt.get("data") or {}).get("ltp") or exit_prem)

        pos = self.client.openposition(
            strategy=self.strategy_name,
            symbol=trade.option_symbol,
            exchange=trade.option_exchange,
            product=self.product,
        )
        open_qty = trade.quantity
        if isinstance(pos, dict) and pos.get("status") == "success":
            open_qty = abs(int(float(pos.get("quantity", 0))))

        if open_qty > 0 and not self.dry_run_only:
            resp = self.client.placeorder(
                strategy=self.strategy_name,
                symbol=trade.option_symbol,
                action="SELL",
                exchange=trade.option_exchange,
                price_type="MARKET",
                product=self.product,
                quantity=open_qty,
            )
            print(f"[EXIT] {exit_reason} | {trade.option_symbol} qty={open_qty} | resp={resp}")
        else:
            print(f"[EXIT-DRY] {exit_reason} | {trade.option_symbol} qty={trade.quantity}")

        est_pnl = (exit_prem - trade.entry_premium) * trade.quantity
        if est_pnl < 0:
            self.realized_loss_today += abs(est_pnl)
        print(
            f"[CLOSED] {trade.option_symbol} | Reason={exit_reason} | "
            f"EntryPrem={trade.entry_premium:.2f} ExitPrem~={exit_prem:.2f} | "
            f"EstPnL=Rs.{est_pnl:,.2f} | RealizedLossToday=Rs.{self.realized_loss_today:,.2f}"
        )
        self.open_trade = None

    def run_once(self, now_ist: datetime | None = None) -> None:
        now = now_ist or datetime.now(IST)
        self._reset_day_if_needed(now.date())

        if not self._require_analyzer_mode():
            return

        if self.open_trade is not None:
            self._manage_open_trade(now)
            return

        if now.time() >= self.exit_time:
            print(f"[{now.strftime('%H:%M:%S')}] Past exit time {self.exit_time.strftime('%H:%M')} IST — No trade.")
            return

        if self.trades_taken_today >= self.max_trades_per_day:
            print(f"[{now.strftime('%H:%M:%S')}] Max trades/day reached ({self.trades_taken_today}) — No trade.")
            return

        remaining_budget = self.max_loss_per_day - self.realized_loss_today
        if remaining_budget <= 0:
            print(f"[{now.strftime('%H:%M:%S')}] Daily loss budget exhausted — No trade.")
            return

        if now.time() > self.last_entry_time:
            print(f"[{now.strftime('%H:%M:%S')}] Past last entry time — No trade.")
            return

        if not self.dry_run_only and self._has_broker_open_position():
            print(f"[{now.strftime('%H:%M:%S')}] Existing open position detected — skipping new entry.")
            return

        found_signal = False
        for market in self.markets:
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
            # Only act on a signal triggered on the most recently closed 5m bar
            fresh = [s for s in signals if s.entry_time == latest_bar_time]
            if not fresh:
                continue

            sig = fresh[-1]
            sig_key = (sig.market, sig.option_type, sig.entry_time.isoformat())
            if sig_key in self.seen_signal_keys:
                continue
            self.seen_signal_keys.add(sig_key)

            expiry_code = self._get_nearest_expiry(market)
            if not expiry_code:
                continue
            opt = self._resolve_atm_option(market, sig.option_type, expiry_code)
            if not opt:
                continue

            lots, _full_risk = compute_position_lots(remaining_budget, opt["ltp"], opt["lotsize"])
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
            )
            print(report, flush=True)
            found_signal = True

            if lots < 1:
                print(
                    f"[SKIP] No trade — remaining daily risk budget Rs.{remaining_budget:,.2f} "
                    f"< 1 lot full premium Rs.{opt['ltp'] * opt['lotsize']:,.2f}."
                )
                continue

            # Re-verify analyzer mode right before placing order
            if not self._require_analyzer_mode():
                return

            qty = lots * opt["lotsize"]
            if not self.dry_run_only:
                resp = self.client.placeorder(
                    strategy=self.strategy_name,
                    symbol=opt["symbol"],
                    action="BUY",
                    exchange=opt["exchange"],
                    price_type="MARKET",
                    product=self.product,
                    quantity=qty,
                )
                print(f"[ORDER] BUY {opt['symbol']} qty={qty} | resp={resp}")
                if not isinstance(resp, dict) or resp.get("status") != "success":
                    print(f"[ERROR] Order rejected/failed — NOT tracking open position: {resp}")
                    continue
            else:
                print(f"[DRY-RUN] Would BUY {opt['symbol']} qty={qty} (Analyzer Mode verified)")

            self.open_trade = OpenTrade(
                market=market,
                option_symbol=opt["symbol"],
                option_exchange=opt["exchange"],
                option_type=sig.option_type,
                strike=opt["strike"],
                lotsize=opt["lotsize"],
                lots=lots,
                quantity=qty,
                entry_premium=opt["ltp"],
                index_entry=sig.index_entry,
                index_stop=sig.index_stop,
                index_target=sig.index_target,
                rr=sig.rr,
                entry_time=now,
            )
            self.trades_taken_today += 1
            return  # Enforce single open position

        if not found_signal:
            print(f"[{now.strftime('%H:%M:%S')}] No trade")

    def run_forever(self) -> None:
        while True:
            try:
                self.run_once()
            except KeyboardInterrupt:
                print("[STOP] Strategy stopped by user.")
                break
            except Exception as exc:
                print(f"[ERROR] {exc}")
            time_mod.sleep(self.poll_seconds)


def main() -> None:
    bot = SweepFVGAnalyzerBot()
    bot.run_forever()


if __name__ == "__main__":
    main()
