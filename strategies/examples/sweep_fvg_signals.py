"""
Causal price-action signal engine for NIFTY & SENSEX Sweep + FVG strategy.

NOTE: Entry rules are intentionally frozen here while work focuses on
evidence, data recording, and reliability.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import datetime, time, timedelta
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
DEFAULT_MAX_WAIT_BARS = 12
MARKET_OPEN_TIME = time(9, 15)
CANDLE_MINUTES = 5
SWING_LOOKBACK = 2
MAJOR_SOURCES = frozenset({"PDH", "PDL", "ORH", "ORL"})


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


# =============================================================================
# Time / symbol / OHLC helpers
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


# =============================================================================
# Causal Price-Action Engine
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

    or_bars = day_df[
        (day_df.index.time >= MARKET_OPEN_TIME) & (day_df.index.time < time(9, 30))
    ]
    if len(or_bars) >= 3:
        or_avail = or_bars.index[2]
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

        sweep_filter = MAJOR_SOURCES if sweep_scope == "major" else None
        active_highs = [
            lv
            for lv in levels
            if lv.kind == "high"
            and lv.available_at < ts
            and (sweep_filter is None or lv.source in sweep_filter)
        ]
        active_lows = [
            lv
            for lv in levels
            if lv.kind == "low"
            and lv.available_at < ts
            and (sweep_filter is None or lv.source in sweep_filter)
        ]
        # This bar can still sweep them, but they cannot be a target or be swept again.
        levels = [
            lv for lv in levels if not (lv.formed_at < ts and _broken(lv, bar_high, bar_low))
        ]

        if entry_mode == "direct_sweep":
            if ts.time() <= last_entry_time:
                swept_lows = [lv for lv in active_lows if bar_low < lv.price < bar_close]
                if swept_lows:
                    chosen = min(swept_lows, key=lambda lv: lv.price)
                    entry = bar_close
                    stop = bar_low
                    risk = entry - stop
                    target_lv = _pick_opposite_target(
                        levels,
                        "CE",
                        entry,
                        stop,
                        ts,
                        target_mode=target_mode,
                        fixed_rr_target=fixed_rr_target,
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
                        levels,
                        "PE",
                        entry,
                        stop,
                        ts,
                        target_mode=target_mode,
                        fixed_rr_target=fixed_rr_target,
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

        if pending_ce is not None:
            if (i - pending_ce.sweep_idx) > max_wait_bars:
                pending_ce = None
            elif bar_low <= pending_ce.sweep_extreme:
                pending_ce = None
            elif pending_ce.fvg_c3_idx is None:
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
                assert pending_ce.gap_low is not None and pending_ce.gap_high is not None
                if bar_low <= pending_ce.gap_high and bar_close >= pending_ce.gap_low:
                    if ts.time() <= last_entry_time:
                        entry = bar_close
                        stop = pending_ce.sweep_extreme
                        risk = entry - stop
                        target_lv = _pick_opposite_target(
                            levels,
                            "CE",
                            entry,
                            stop,
                            ts,
                            target_mode=target_mode,
                            fixed_rr_target=fixed_rr_target,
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
                    pending_ce = None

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
                            levels,
                            "PE",
                            entry,
                            stop,
                            ts,
                            target_mode=target_mode,
                            fixed_rr_target=fixed_rr_target,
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
    charges_buffer: float = 400.0,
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
