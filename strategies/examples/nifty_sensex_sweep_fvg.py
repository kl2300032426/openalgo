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
    - MAX_LOSS_PER_DAY (INR) defaults to 2000; refuses to trade if <= 0
    - PROTECT_STOP_PCT defaults to 20 (option stop at entry * (1 - stop% / 100))
    - CHARGES_SLIPPAGE_BUFFER defaults to 400 INR reserved for charges & slippage
    - Lots sized on protective stop risk using the LIVE lot size from the API:
          risk_budget = max(0, remaining_daily_loss_budget - CHARGES_SLIPPAGE_BUFFER)
          lots = floor(risk_budget / (premium * (PROTECT_STOP_PCT / 100) * lotsize))
          (with defaults: floor(1600 / (premium * 0.20 * lotsize)))
    - If lots == 0, outputs "No trade" and does not buy
    - Counts estimated charges AND slippage in daily realized loss
    - Checks available cash via `client.funds()` before buying (fail-closed)
    - Max 1 trade per day, max 1 open position at a time across both indices
    - No new entries after LAST_ENTRY_TIME (default 14:25 IST)
    - Mandatory exit at EXIT_TIME (default 14:45 IST)

Filters (each a configurable setting):
    - ENABLE_SPREAD_FILTER (default "true") / MAX_SPREAD_PCT (default "1.0"):
      skip if bid-ask spread > MAX_SPREAD_PCT % of premium, or bid/ask missing
    - SKIP_EXPIRY_DAY (default "true"):
      skip that index on its own expiry day

Environment Variables (OpenAlgo /python host):
    OPENALGO_API_KEY        : injected by OpenAlgo
    HOST_SERVER             : inherited from OpenAlgo .env (fallback OPENALGO_HOST)
    WEBSOCKET_URL           : inherited from OpenAlgo .env
    STRATEGY_NAME           : injected by OpenAlgo (default "NIFTY_SENSEX_SWEEP_FVG")
    MAX_LOSS_PER_DAY        : positive INR number, default "2000"
    PROTECT_STOP_PCT        : protective option stop %, default "20"
    CHARGES_SLIPPAGE_BUFFER : INR reserved for charges+slippage, default "400"
    SLIPPAGE_PCT            : per-side slippage % for daily loss tracking, default "0.5"
    ENABLE_SPREAD_FILTER    : "true" (default) or "false"
    MAX_SPREAD_PCT          : max bid-ask spread % of premium, default "1.0"
    SKIP_EXPIRY_DAY         : "true" (default) or "false"
    MARKETS                 : comma list, default "NIFTY,SENSEX"
    MIN_RR                  : default "2.0"
    MAX_TRADES_PER_DAY      : default "1"
    MAX_WAIT_BARS           : max 5m bars from sweep to retest, default "12"
    ENTRY_MODE              : "fvg_retest" (default) or "direct_sweep"
    SWEEP_SCOPE             : "all" (default) or "major" (PDH/PDL/ORH/ORL only)
    TARGET_MODE             : "all" (default) or "major" (PDH/PDL/ORH/ORL only)
    FIXED_RR_TARGET         : optional float (e.g. "2.0") to use fixed R target
    POLL_SECONDS            : default "15"
    PRODUCT                 : default "MIS"
    EXIT_TIME               : default "14:45" (HH:MM IST)
    LAST_ENTRY_TIME         : default "14:25" (HH:MM IST)
    DRY_RUN_ONLY            : "true" prints signals without calling placeorder()

All OpenAlgo calls use verified SDK methods from docs/api and examples/python:
    analyzerstatus, funds, expiry, optionsymbol, quotes, symbol,
    history, positionbook, openposition, placeorder.
"""

from __future__ import annotations

import json
import math
import os
import re
import time as time_mod
from dataclasses import asdict, dataclass
from pathlib import Path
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
DEFAULT_MAX_LOSS_PER_DAY = 2000.0
DEFAULT_MAX_TRADES_PER_DAY = 1
DEFAULT_PROTECT_STOP_PCT = 20.0
DEFAULT_CHARGES_SLIPPAGE_BUFFER = 400.0
DEFAULT_SLIPPAGE_PCT = 0.5
DEFAULT_ENABLE_SPREAD_FILTER = True
DEFAULT_MAX_SPREAD_PCT = 1.0
DEFAULT_SKIP_EXPIRY_DAY = True
DEFAULT_MAX_WAIT_BARS = 12
DEFAULT_POLL_SECONDS = 15
DEFAULT_EXIT_TIME = "14:45"
DEFAULT_LAST_ENTRY_TIME = "14:25"
MARKET_OPEN_TIME = time(9, 15)
CANDLE_MINUTES = 5
SWING_LOOKBACK = 2
TICK = 0.05
DONE_DEAD = ("rejected", "cancelled", "canceled")
RESTING = ("open", "trigger pending")

# Discount-broker statutory fee schedule (India, equity index options)
BROKERAGE_PER_ORDER = 20.0
STT_SELL_RATE = 0.001        # 0.1% on sell-side premium
EXCH_TXN_NFO = 0.0003503     # 0.03503% NSE FO options
EXCH_TXN_BFO = 0.000325      # 0.0325% BSE FO options
SEBI_FEE_RATE = 0.000001     # Rs.10 per crore
STAMP_BUY_RATE = 0.00003     # 0.003% on buy side
GST_RATE = 0.18              # 18% on brokerage + txn + SEBI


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
    quantity: int
    entry_premium: float
    index_stop: float
    index_target: float
    submitted_at: str
    option_stop_price: float = 0.0
    status: str = "ENTERING"  # ENTERING until the fill is confirmed, then OPEN
    entry_order_id: str | None = None
    stop_order_id: str | None = None
    stop_attempts: int = 0
    exit_order_id: str | None = None
    exit_reason: str | None = None
    quote_failures: int = 0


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


def round_tick(price: float) -> float:
    return round(max(TICK, math.floor(price / TICK + 1e-9) * TICK), 2)


def compute_position_lots(
    remaining_daily_loss_budget: float,
    premium: float,
    lotsize: int,
) -> tuple[int, float]:
    """
    Legacy sizing: assume the FULL option premium can be lost.
    Returns (lots, full_premium_risk_inr).
    """
    if remaining_daily_loss_budget <= 0 or premium <= 0 or lotsize <= 0:
        return 0, 0.0
    risk_per_lot = premium * lotsize
    lots = int(math.floor(remaining_daily_loss_budget / risk_per_lot))
    return lots, lots * risk_per_lot


def compute_protective_stop_price(
    entry_premium: float,
    protect_stop_pct: float = DEFAULT_PROTECT_STOP_PCT,
) -> float:
    """Compute option protective stop price given entry premium and stop %."""
    if entry_premium <= 0 or protect_stop_pct <= 0:
        return 0.0
    return max(0.05, entry_premium * (1.0 - protect_stop_pct / 100.0))


def compute_protected_lots(
    remaining_daily_loss_budget: float,
    premium: float,
    lotsize: int,
    protect_stop_pct: float = DEFAULT_PROTECT_STOP_PCT,
    charges_buffer: float = DEFAULT_CHARGES_SLIPPAGE_BUFFER,
) -> tuple[int, float, float]:
    """
    Size lots using the protective stop percentage while reserving
    `charges_buffer` INR for charges and slippage:

        risk_budget  = max(0, remaining_daily_loss_budget - charges_buffer)
        risk_per_lot = premium * (protect_stop_pct / 100) * lotsize
        lots         = floor(risk_budget / risk_per_lot)

    With defaults (budget=2000, buffer=400, protect_stop_pct=20):
        lots = floor(1600 / (premium * 0.20 * lotsize))

    Returns (lots, stop_risk_inr, risk_budget_inr).
    """
    risk_budget = max(0.0, remaining_daily_loss_budget - max(0.0, charges_buffer))
    if risk_budget <= 0 or premium <= 0 or lotsize <= 0 or protect_stop_pct <= 0:
        return 0, 0.0, risk_budget
    risk_per_lot = premium * (protect_stop_pct / 100.0) * lotsize
    if risk_per_lot <= 0:
        return 0, 0.0, risk_budget
    lots = int(math.floor(risk_budget / risk_per_lot))
    return lots, lots * risk_per_lot, risk_budget


def indian_option_roundtrip_charges(buy_val: float, sell_val: float, exchange: str) -> float:
    """Estimate round-trip discount-broker + Indian statutory charges for index options."""
    txn_rate = EXCH_TXN_NFO if exchange == "NFO" else EXCH_TXN_BFO
    brokerage = 2.0 * BROKERAGE_PER_ORDER
    stt = max(0.0, sell_val) * STT_SELL_RATE
    exch = (max(0.0, buy_val) + max(0.0, sell_val)) * txn_rate
    sebi = (max(0.0, buy_val) + max(0.0, sell_val)) * SEBI_FEE_RATE
    stamp = max(0.0, buy_val) * STAMP_BUY_RATE
    gst = (brokerage + exch + sebi) * GST_RATE
    return brokerage + stt + exch + sebi + stamp + gst


def check_spread_filter(
    premium: float,
    bid: float | None,
    ask: float | None,
    max_spread_pct: float = DEFAULT_MAX_SPREAD_PCT,
    enabled: bool = DEFAULT_ENABLE_SPREAD_FILTER,
) -> tuple[bool, float | None, str]:
    """
    Validate live option bid-ask spread.
    Returns (allowed, spread_pct_or_none, reason).
    """
    spread_pct: float | None = None
    if premium > 0 and bid is not None and ask is not None and bid > 0 and ask >= bid:
        spread_pct = (ask - bid) / premium * 100.0

    if not enabled:
        return True, spread_pct, "spread filter disabled"
    if premium <= 0:
        return False, None, f"invalid premium {premium}"
    if bid is None or ask is None or bid <= 0 or ask <= 0:
        return False, None, "missing bid/ask quote"
    if ask < bid:
        return False, None, f"inverted bid/ask ({bid:.2f} > {ask:.2f})"
    assert spread_pct is not None
    if spread_pct > max_spread_pct:
        return False, spread_pct, f"bid-ask spread {spread_pct:.2f}% > {max_spread_pct:.2f}%"
    return True, spread_pct, f"spread {spread_pct:.2f}% <= {max_spread_pct:.2f}%"


def is_expiry_day(expiry_str: str, today: date) -> bool:
    """Return True if `expiry_str` matches `today`."""
    dt = parse_expiry_dt(expiry_str)
    if dt == datetime.max:
        return False
    return dt.date() == today


def _parse_bool_env(name: str, default: bool) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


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

    # A level is used up once price has traded beyond it.
    def _broken(lv: LiquidityLevel, high: float, low: float) -> bool:
        return high > lv.price if lv.kind == "high" else low < lv.price

    for lv in list(levels):
        if lv.formed_at.date() < first_bar_time.date():
            later = prev_day_df[prev_day_df.index > lv.formed_at]
            if not later.empty and _broken(lv, later["high"].max(), later["low"].min()):
                levels.remove(lv)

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
        # This bar can still sweep them, but they cannot be a target or be swept again.
        levels = [
            lv for lv in levels if not (lv.formed_at < ts and _broken(lv, bar_high, bar_low))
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
    protect_stop_pct: float | None = None,
    option_stop_price: float | None = None,
    charges_buffer: float = DEFAULT_CHARGES_SLIPPAGE_BUFFER,
    spread_pct: float | None = None,
    spread_status: str = "",
    funds_status: str = "",
) -> str:
    """Format a signal using every field requested by the trader."""
    qty = lots * lotsize
    full_risk = qty * premium
    spread_txt = ""
    if bid is not None and ask is not None and bid > 0 and ask > 0:
        pct_part = f", spread {spread_pct:.2f}%" if spread_pct is not None else ""
        spread_txt = f" (Bid {bid:.2f} / Ask {ask:.2f}{pct_part})"
    elif spread_status:
        spread_txt = f" ({spread_status})"
    if protect_stop_pct is not None and option_stop_price is not None:
        stop_risk = qty * premium * (protect_stop_pct / 100.0)
        risk_line = (
            f"Stop Risk      : Rs.{stop_risk:,.2f} (at -{protect_stop_pct:g}% opt stop "
            f"Rs.{option_stop_price:.2f}) + Rs.{charges_buffer:,.2f} buffer | "
            f"Full prem outlay: Rs.{full_risk:,.2f}\n"
        )
    else:
        risk_line = f"Full-Prem Risk : Rs.{full_risk:,.2f} (sized assuming 100% premium loss)\n"
    funds_line = f"Funds Check    : {funds_status}\n" if funds_status else ""
    return (
        "\n"
        "================================================================\n"
        f"SIGNAL: BUY {sig.market} {strike} {sig.option_type}\n"
        "----------------------------------------------------------------\n"
        f"Index          : {sig.market}\n"
        f"Option Symbol  : {option_symbol} ({option_exchange}, expiry {expiry_date})\n"
        f"Strike / Side  : {strike} {sig.option_type}\n"
        f"Live Premium   : Rs.{premium:.2f}{spread_txt}\n"
        f"Lot Size / Qty : {lotsize} x {lots} lot(s) = {qty} qty\n"
        f"{risk_line}"
        f"{funds_line}"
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
        self.dry_run_only = _parse_bool_env("DRY_RUN_ONLY", False)

        # Risk & filter settings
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

        # Safety-fix lifecycle & persistence settings
        self.max_signal_age = int(os.getenv("MAX_SIGNAL_AGE_SECONDS", "90"))
        self.entry_timeout = int(os.getenv("ENTRY_TIMEOUT_SECONDS", "30"))
        if self.max_signal_age <= 0 or self.entry_timeout <= 0:
            raise RuntimeError("MAX_SIGNAL_AGE_SECONDS and ENTRY_TIMEOUT_SECONDS must be > 0.")
        self.state_file = Path(
            os.getenv("STATE_FILE") or Path(__file__).with_name(f"{self.strategy_name}_state.json")
        )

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
        self._load_state()

        print(f"[INIT] {self.strategy_name} | Host={self.host} | Markets={self.markets}")
        print(
            f"[INIT] MaxLoss/Day=Rs.{self.max_loss_per_day:,.2f} | Buffer=Rs.{self.charges_slippage_buffer:,.2f} | "
            f"ProtectStop={self.protect_stop_pct:g}% | Slippage/side={self.slippage_pct:g}% | "
            f"MinRR={self.min_rr:.2f} | MaxTrades/Day={self.max_trades_per_day} | "
            f"SpreadFilter={'ON' if self.enable_spread_filter else 'OFF'}(<={self.max_spread_pct:g}%) | "
            f"SkipExpiryDay={'ON' if self.skip_expiry_day else 'OFF'} | "
            f"LastEntry={self.last_entry_time.strftime('%H:%M')} | "
            f"Exit={self.exit_time.strftime('%H:%M')} IST | DryRunOnly={self.dry_run_only}"
        )

    def _load_state(self) -> None:
        if not self.state_file.exists():
            return
        # A damaged file raises: starting blind could leave a position unmanaged.
        data = json.loads(self.state_file.read_text())
        self.current_date = date.fromisoformat(data["date"]) if data.get("date") else None
        self.trades_taken_today = data.get("trades", 0)
        self.realized_loss_today = data.get("loss", 0.0)
        self.seen_signal_keys = {tuple(k) for k in data.get("seen", [])}
        self.open_trade = OpenTrade(**data["open_trade"]) if data.get("open_trade") else None
        print(f"[STATE] Restored from {self.state_file}")

    def _save_state(self) -> None:
        data = {
            "date": self.current_date.isoformat() if self.current_date else None,
            "trades": self.trades_taken_today,
            "loss": self.realized_loss_today,
            "seen": sorted(self.seen_signal_keys),
            "open_trade": asdict(self.open_trade) if self.open_trade else None,
        }
        tmp = self.state_file.with_suffix(".tmp")
        tmp.write_text(json.dumps(data, indent=2))
        tmp.replace(self.state_file)

    def _reset_day_if_needed(self, today: date) -> None:
        if self.current_date != today:
            self.current_date = today
            self.trades_taken_today = 0
            self.realized_loss_today = 0.0
            self.seen_signal_keys.clear()
            self._save_state()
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

    def _check_available_funds(self, required_cash: float) -> tuple[bool, float | None, str]:
        """
        Fail-closed check via verified `client.funds()`.
        OpenAlgo returns `data.availablecash` as a string.
        """
        try:
            resp = self.client.funds()
        except Exception as exc:
            return False, None, f"funds() raised error: {exc}"
        if not isinstance(resp, dict) or resp.get("status") != "success":
            return False, None, f"funds() failed: {resp}"
        data = resp.get("data") or {}
        raw_cash = data.get("availablecash")
        if raw_cash is None or str(raw_cash).strip() == "":
            return False, None, f"funds() missing availablecash: {data}"
        try:
            available_cash = float(raw_cash)
        except (TypeError, ValueError):
            return False, None, f"funds() invalid availablecash={raw_cash!r}"
        if available_cash < required_cash:
            return (
                False,
                available_cash,
                f"insufficient funds Rs.{available_cash:,.2f} < required Rs.{required_cash:,.2f}",
            )
        return (
            True,
            available_cash,
            f"OK Rs.{available_cash:,.2f} >= required Rs.{required_cash:,.2f}",
        )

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

    # ----- broker reads: None always means "unknown", never "nothing there" -----

    def _call(self, name: str, **kwargs: Any) -> dict[str, Any] | None:
        try:
            resp = getattr(self.client, name)(**kwargs)
        except Exception as exc:
            print(f"[ALERT] {name}() raised: {exc}")
            return None
        if not isinstance(resp, dict) or resp.get("status") != "success":
            print(f"[ALERT] {name}() failed: {resp}")
            return None
        return resp

    def _order(self, order_id: str) -> tuple[str, float]:
        resp = self._call("orderstatus", order_id=order_id, strategy=self.strategy_name)
        data = (resp or {}).get("data") or {}
        return str(data.get("order_status", "")).lower(), float(data.get("average_price") or 0)

    def _position_qty(self, trade: OpenTrade) -> int | None:
        resp = self._call(
            "openposition",
            strategy=self.strategy_name,
            symbol=trade.option_symbol,
            exchange=trade.option_exchange,
            product=self.product,
        )
        return None if resp is None else int(float(resp.get("quantity") or 0))

    def _ltp(self, symbol: str, exchange: str) -> float | None:
        resp = self._call("quotes", symbol=symbol, exchange=exchange)
        ltp = float(((resp or {}).get("data") or {}).get("ltp") or 0)
        return ltp if ltp > 0 else None

    def _resting_sells(self, trade: OpenTrade) -> list[str] | None:
        resp = self._call("orderbook")
        if resp is None:
            return None
        return [
            str(o.get("orderid"))
            for o in (resp.get("data") or {}).get("orders", [])
            if o.get("symbol") == trade.option_symbol
            and str(o.get("action", "")).upper() == "SELL"
            and o.get("product") == self.product
            and str(o.get("order_status", "")).lower() in RESTING
        ]

    # ----- trade lifecycle -----

    def _finish(self, exit_price: float, reason: str) -> None:
        trade = self.open_trade
        assert trade is not None
        # Unknown exit price (0.0) counts as a total loss; always count charges + slippage in daily loss.
        gross_pnl = (exit_price - trade.entry_premium) * trade.quantity
        est_charges = indian_option_roundtrip_charges(
            buy_val=trade.entry_premium * trade.quantity,
            sell_val=exit_price * trade.quantity,
            exchange=trade.option_exchange,
        )
        est_slippage = (trade.entry_premium + exit_price) * trade.quantity * (self.slippage_pct / 100.0)
        net_pnl = gross_pnl - est_charges - est_slippage
        self.realized_loss_today += max(0.0, -net_pnl)
        print(
            f"[CLOSED] {trade.option_symbol} | {reason} | entry={trade.entry_premium:.2f} "
            f"exit={exit_price:.2f} | Gross=Rs.{gross_pnl:,.2f} Charges~={est_charges:,.2f} "
            f"Slip~={est_slippage:,.2f} | NetPnL=Rs.{net_pnl:,.2f} | "
            f"RealizedLossToday=Rs.{self.realized_loss_today:,.2f}"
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
            return
        if qty <= 0:
            if status in DONE_DEAD or age >= self.entry_timeout:
                print(f"[ENTRY] Not filled: {trade.option_symbol}")
                self.open_trade = None
            return
        trade.quantity = min(qty, trade.quantity)  # covers partial fills
        trade.entry_premium = avg or trade.entry_premium
        trade.option_stop_price = round_tick(trade.entry_premium * (1.0 - self.protect_stop_pct / 100.0))
        trade.status = "OPEN"
        print(
            f"[FILLED] {trade.option_symbol} qty={trade.quantity} @ {trade.entry_premium:.2f} "
            f"(stop target {trade.option_stop_price:.2f})"
        )

    def _protect(self, trade: OpenTrade) -> None:
        """Keep one resting stop-loss order on the option, without ever placing two."""
        if trade.stop_order_id:
            return
        resting = self._resting_sells(trade)
        if resting is None:
            return
        if resting:
            trade.stop_order_id = resting[0]
            return
        trigger = round_tick(trade.entry_premium * (1.0 - self.protect_stop_pct / 100.0))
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
            price=round_tick(trigger * 0.95),
        )
        if resp and resp.get("orderid"):
            trade.stop_order_id = str(resp["orderid"])
            print(f"[STOP] Resting stop for {trade.option_symbol} at trigger {trigger:.2f}")
        elif trade.stop_attempts >= 3:
            trade.exit_reason = "COULD_NOT_PLACE_STOP"

    def _exit_reason(self, trade: OpenTrade, now: datetime) -> str | None:
        if now.date() > datetime.fromisoformat(trade.submitted_at).date():
            return "CARRIED_OVER"
        if now.time() >= self.exit_time:  # needs no market data
            return f"TIME_EXIT_{self.exit_time.strftime('%H:%M')}"
        spec = MARKET_SPECS[trade.market]
        idx = self._ltp(spec["index_symbol"], spec["index_exchange"])
        if idx is None:
            trade.quote_failures += 1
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
                    return
                if pos_qty == 0:
                    self._finish(avg, "PREMIUM_STOP")
                    return
                # Partial fill: keep managing remaining open quantity
                trade.stop_order_id = None
            elif status == "open":
                # SL order triggered (e.g. option gapped below its limit price) and is sitting unfilled.
                # Commit to exit: cancel stop, confirm cancellation, recheck position, then exit at market.
                print(
                    f"[ALERT] Resting stop {trade.stop_order_id} for {trade.option_symbol} "
                    "is TRIGGERED but UNFILLED (status=open); cancelling to exit at market."
                )
                trade.exit_reason = trade.exit_reason or "STOP_TRIGGERED_UNFILLED"
            elif status in DONE_DEAD:
                trade.stop_order_id = None

        # Check earlier market exit order — never send a second sell while one is still active or unknown
        if trade.exit_order_id:
            status, avg = self._order(trade.exit_order_id)
            if status == "complete":
                pos_qty = self._position_qty(trade)
                if pos_qty is None:
                    return
                if pos_qty == 0:
                    self._finish(avg, trade.exit_reason or "EXIT")
                    return
                trade.exit_order_id = None
            elif status in DONE_DEAD:
                trade.exit_order_id = None
            else:
                # Status is RESTING ("open"/"trigger pending") or unknown (""): wait instead of double-selling
                print(
                    f"[WAIT] Exit order {trade.exit_order_id} for {trade.option_symbol} "
                    f"not finished (status={status or 'unknown'}); not placing a second sell."
                )
                return

        qty = self._position_qty(trade)
        if qty is None:
            print(f"[ALERT] Cannot read position for {trade.option_symbol}; will retry. CHECK IT BY HAND.")
            return
        if qty <= 0:
            resting = self._resting_sells(trade)
            if resting is None:
                return
            for order_id in resting:
                self._call("cancelorder", order_id=order_id, strategy=self.strategy_name)
            self._finish(self._ltp(trade.option_symbol, trade.option_exchange) or 0.0, "CLOSED_OUTSIDE_BOT")
            return
        trade.quantity = qty

        trade.exit_reason = trade.exit_reason or self._exit_reason(trade, now_ist)
        if not trade.exit_reason:
            self._protect(trade)
            if not trade.exit_reason:
                return

        # Exit: cancel the stop and every resting sell FIRST, confirm cancellation,
        # recheck the position, and only then exit at market. Never leave two sells active.
        if not self._require_analyzer_mode():
            return
        resting = self._resting_sells(trade)
        if resting is None:
            return
        to_cancel = list(dict.fromkeys(resting + ([trade.stop_order_id] if trade.stop_order_id else [])))
        for order_id in to_cancel:
            self._call("cancelorder", order_id=order_id, strategy=self.strategy_name)

        # Confirm the tracked stop order itself is cancelled/rejected (or filled during cancel race)
        if trade.stop_order_id:
            stop_status, stop_avg = self._order(trade.stop_order_id)
            if stop_status == "complete":
                pos_qty = self._position_qty(trade)
                if pos_qty is None:
                    return
                if pos_qty == 0:
                    self._finish(stop_avg, "PREMIUM_STOP")
                    return
                trade.stop_order_id = None
            elif stop_status in DONE_DEAD:
                trade.stop_order_id = None
            else:
                print(
                    f"[WAIT] Stop {trade.stop_order_id} cancellation not confirmed "
                    f"(status={stop_status or 'unknown'}); refusing to place market sell."
                )
                return

        # Confirm orderbook also shows ZERO resting sell orders for this contract
        if to_cancel:
            remaining_resting = self._resting_sells(trade)
            if remaining_resting is None or remaining_resting != []:
                print(
                    f"[WAIT] Resting sell order(s) still active/unknown for {trade.option_symbol}: "
                    f"{remaining_resting}; refusing to place market sell."
                )
                return

        qty = self._position_qty(trade)
        if qty is None:
            return
        if qty <= 0:
            self._finish(
                self._ltp(trade.option_symbol, trade.option_exchange) or 0.0,
                trade.exit_reason or "CLOSED_OUTSIDE_BOT",
            )
            return  # already flat — never oversell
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
        # The trade stays open until the fill is confirmed on a later pass.
        trade.exit_order_id = str(resp["orderid"]) if resp and resp.get("orderid") else None
        print(f"[EXIT] {trade.exit_reason} | {trade.option_symbol} qty={qty} | resp={resp}")

    def run_once(self, now_ist: datetime | None = None) -> None:
        now = now_ist or datetime.now(IST)
        self._reset_day_if_needed(now.date())

        if not self._require_analyzer_mode():
            return

        if self.open_trade is not None:
            try:
                self._manage_open_trade(now)
            finally:
                self._save_state()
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
            return

        found_signal = False
        for market in self.markets:
            expiry_code = self._get_nearest_expiry(market)
            if not expiry_code:
                continue
            if self.skip_expiry_day and is_expiry_day(expiry_code, now.date()):
                print(
                    f"[{now.strftime('%H:%M:%S')}] [SKIP] No trade — {market} expiry day ({expiry_code})."
                )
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
            # Only act on a signal triggered on the most recently closed 5m bar
            fresh = [s for s in signals if s.entry_time == latest_bar_time]
            if not fresh:
                continue

            sig = fresh[-1]
            age = (now - (sig.entry_time + timedelta(minutes=CANDLE_MINUTES))).total_seconds()
            if age > self.max_signal_age:
                print(f"[SKIP] Stale signal ({age:.0f}s old) — No trade.")
                continue
            sig_key = (sig.market, sig.option_type, sig.entry_time.isoformat())
            if sig_key in self.seen_signal_keys:
                continue
            self.seen_signal_keys.add(sig_key)

            opt = self._resolve_atm_option(market, sig.option_type, expiry_code)
            if not opt:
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
                continue

            if not funds_ok:
                print(f"[SKIP] No trade — {funds_status}")
                continue

            # Re-verify analyzer mode right before placing order
            if not self._require_analyzer_mode():
                return

            qty = lots * opt["lotsize"]
            if self.dry_run_only:
                print(f"[DRY-RUN] Would BUY {opt['symbol']} qty={qty} (no order, no position tracked)")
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
            self._save_state()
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
