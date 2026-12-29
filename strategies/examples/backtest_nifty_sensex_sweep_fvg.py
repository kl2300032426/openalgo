#!/usr/bin/env python
"""
Backtest for NIFTY & SENSEX Liquidity-Sweep + FVG Retest Options Strategy
=========================================================================
Reuses the EXACT causal signal engine from `nifty_sensex_sweep_fvg.py`.

IMPORTANT TRANSPARENCY NOTE:
    Indian brokers generally do not serve historical 5-minute OHLC bars for
    EXPIRED option contracts. Therefore, this backtest reports TWO views:
      1) EXACT index-level price-action stats (points & R-multiples directly
         from real 5-minute index candles — zero option-pricing assumptions).
      2) MODELLED ATM option P&L using Black-Scholes (sigma from trailing
         20-session realized vol, r=6.5%, weekly DTE approximated to next
         Tuesday for NIFTY / Thursday for SENSEX) PLUS realistic Indian
         discount-broker charges and per-side slippage.

    Treat (2) as a conservative stress test of theta + costs + slippage, NOT
    exact historical option fills.

Usage (inside openalgo/):
    uv run python strategies/examples/backtest_nifty_sensex_sweep_fvg.py \
        --compare --slippage-pct 0.5 --stop-gap-pct 5.0
"""

from __future__ import annotations

import argparse
import math
import sys
from dataclasses import dataclass
from datetime import date, datetime, time, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

# Allow running directly as a script
SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from nifty_sensex_sweep_fvg import (  # noqa: E402
    DEFAULT_CHARGES_SLIPPAGE_BUFFER,
    DEFAULT_EXIT_TIME,
    DEFAULT_LAST_ENTRY_TIME,
    DEFAULT_MAX_LOSS_PER_DAY,
    DEFAULT_MAX_TRADES_PER_DAY,
    DEFAULT_MAX_WAIT_BARS,
    DEFAULT_MIN_RR,
    DEFAULT_PROTECT_STOP_PCT,
    DEFAULT_SLIPPAGE_PCT,
    IST,
    Signal,
    compute_position_lots,
    compute_protected_lots,
    compute_protective_stop_price,
    detect_signals_for_day,
    indian_option_roundtrip_charges,
    normalize_ohlc,
    parse_hhmm,
)

# Weekly expiry weekday (Mon=0, Tue=1, Wed=2, Thu=3, Fri=4)
EXPIRY_WEEKDAY = {"NIFTY": 1, "SENSEX": 3}  # Tuesday for NIFTY, Thursday for SENSEX
STRIKE_STEP = {"NIFTY": 50.0, "SENSEX": 100.0}
EXCHANGE_FOR = {"NIFTY": "NFO", "SENSEX": "BFO"}

HISTORICAL_DATA_LIMITATIONS = """
--- WHAT HISTORICAL INDEX DATA CANNOT TEST ---
1. Live bid-ask spreads & missing/stale quotes: yfinance index bars have no option
   bid/ask quotes, so the 1% spread filter and missing-quote guard cannot be evaluated.
2. Actual expired option 5m OHLC & fills: option prices are approximated via
   Black-Scholes using trailing 20-day realized volatility (r=6.5%), NOT real
   traded premiums, IV skew, intraday IV spikes/crushes, or expiry-day gamma jumps.
3. Exact intra-bar stop execution path: 5m bars hide tick ordering inside each candle;
   real stops can slip more (or less) than the modeled bar-open/stop-gap assumptions.
4. Broker/exchange execution frictions: partial fills, order rejection, queue
   priority, freeze-quantity splits, broker API/WebSocket latency, and margin spikes.
5. Account-state nuances: live OpenAlgo funds/availablecash fluctuations and
   corporate/holiday expiry shifts (expiry day is approximated by weekday only).
""".strip()


def _norm_cdf(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def bs_option_price(spot: float, strike: float, t_years: float, sigma: float, opt_type: str, r: float = 0.065) -> float:
    if t_years <= 1e-6 or sigma <= 1e-6:
        return max(0.0, (spot - strike) if opt_type == "CE" else (strike - spot))
    d1 = (math.log(spot / strike) + (r + 0.5 * sigma * sigma) * t_years) / (sigma * math.sqrt(t_years))
    d2 = d1 - sigma * math.sqrt(t_years)
    if opt_type == "CE":
        return max(0.05, spot * _norm_cdf(d1) - strike * math.exp(-r * t_years) * _norm_cdf(d2))
    return max(0.05, strike * math.exp(-r * t_years) * _norm_cdf(-d2) - spot * _norm_cdf(-d1))


def time_to_weekly_expiry_years(ts: pd.Timestamp, market: str) -> float:
    target_wd = EXPIRY_WEEKDAY[market]
    d = ts.date()
    days_ahead = (target_wd - d.weekday()) % 7
    expiry_dt = datetime(d.year, d.month, d.day, 15, 30, tzinfo=IST) + timedelta(days=days_ahead)
    if expiry_dt <= ts:
        expiry_dt += timedelta(days=7)
    # Use trading-hours fraction floor so expiry-day afternoon decays sharply
    secs = max(60.0, (expiry_dt - ts).total_seconds())
    return secs / (365.0 * 24.0 * 3600.0)


def fetch_yfinance_5m(ticker: str, period: str = "60d") -> pd.DataFrame:
    import yfinance as yf

    df = yf.download(ticker, period=period, interval="5m", progress=False, auto_adjust=False)
    if df is None or df.empty:
        return pd.DataFrame()
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = [c[0] for c in df.columns]
    return normalize_ohlc(df)


def trailing_daily_vol(df: pd.DataFrame, default_iv: float = 0.14) -> dict[date, float]:
    """Compute strictly causal trailing 20-day realized annualized vol (used as IV proxy)."""
    daily_close = df["close"].resample("1D").last().dropna()
    rets = np.log(daily_close / daily_close.shift(1))
    rolling = rets.rolling(20, min_periods=5).std() * math.sqrt(252.0)
    # Shift by 1 day so day t only uses data through day t-1
    rolling = rolling.shift(1)
    out: dict[date, float] = {}
    for ts, val in rolling.items():
        if pd.notna(val) and 0.05 <= float(val) <= 0.60:
            out[ts.date()] = float(val)
        else:
            out[ts.date()] = default_iv
    return out


@dataclass
class TradeResult:
    market: str
    trade_date: date
    option_type: str
    strike: float
    entry_time: pd.Timestamp
    exit_time: pd.Timestamp
    exit_reason: str
    index_entry: float
    index_exit: float
    index_stop: float
    index_target: float
    planned_rr: float
    index_r: float
    index_points: float
    iv_proxy: float
    entry_prem_raw: float
    exit_prem_raw: float
    entry_prem_fill: float
    exit_prem_fill: float
    lotsize: int
    lots: int
    gross_pnl_inr: float
    charges_inr: float
    slippage_inr: float
    net_pnl_inr: float
    option_stop_price: float | None = None
    gap_past_stop_inr: float = 0.0


def simulate_backtest_with_stats(
    market_dfs: dict[str, pd.DataFrame],
    lot_sizes: dict[str, int],
    max_loss_per_day: float = DEFAULT_MAX_LOSS_PER_DAY,
    slippage_pct: float = DEFAULT_SLIPPAGE_PCT / 100.0,
    min_rr: float = DEFAULT_MIN_RR,
    max_trades_per_day: int = DEFAULT_MAX_TRADES_PER_DAY,
    max_wait_bars: int = DEFAULT_MAX_WAIT_BARS,
    last_entry_time: time = parse_hhmm(DEFAULT_LAST_ENTRY_TIME),
    exit_time: time = parse_hhmm(DEFAULT_EXIT_TIME),
    force_one_lot: bool = False,
    entry_mode: str = "fvg_retest",
    sweep_scope: str = "all",
    target_mode: str = "all",
    fixed_rr_target: float | None = None,
    sizing_mode: str = "protected",
    protect_stop_pct: float | None = DEFAULT_PROTECT_STOP_PCT,
    charges_buffer: float = DEFAULT_CHARGES_SLIPPAGE_BUFFER,
    skip_expiry_day: bool = True,
    model_gaps: bool = True,
    stop_gap_pct: float = 0.0,
    available_cash: float | None = None,
) -> tuple[list[TradeResult], dict[str, int]]:
    """
    Chronologically simulate the strategy across all dates in `market_dfs`,
    enforcing single open position, daily trade cap, daily loss cap (including
    charges and slippage), optional expiry-day skip, protective option stop,
    and gap-through-stop modeling.
    """
    all_dates = sorted({d for df in market_dfs.values() for d in df.index.date})
    vols = {m: trailing_daily_vol(df) for m, df in market_dfs.items()}
    day_frames = {
        m: {d: g for d, g in df.groupby(df.index.date)} for m, df in market_dfs.items()
    }
    sorted_dates_per_m = {m: sorted(frames.keys()) for m, frames in day_frames.items()}

    results: list[TradeResult] = []
    stats = {
        "skipped_expiry_day": 0,
        "skipped_zero_lots": 0,
        "skipped_funds": 0,
        "gap_exits": 0,
        "protect_stop_exits": 0,
    }

    for d in all_dates:
        # Collect all candidate signals for date `d` across both markets
        day_signals: list[Signal] = []
        for m, frames in day_frames.items():
            if d not in frames:
                continue
            if skip_expiry_day and d.weekday() == EXPIRY_WEEKDAY[m]:
                stats["skipped_expiry_day"] += 1
                continue
            m_dates = sorted_dates_per_m[m]
            idx_pos = m_dates.index(d)
            if idx_pos == 0:
                continue
            prev_df = frames[m_dates[idx_pos - 1]]
            day_df = frames[d]
            day_signals.extend(
                detect_signals_for_day(
                    market=m,
                    day_df=day_df,
                    prev_day_df=prev_df,
                    min_rr=min_rr,
                    max_wait_bars=max_wait_bars,
                    last_entry_time=last_entry_time,
                    entry_mode=entry_mode,
                    sweep_scope=sweep_scope,
                    target_mode=target_mode,
                    fixed_rr_target=fixed_rr_target,
                )
            )

        day_signals.sort(key=lambda s: (s.entry_time, -s.rr))

        trades_today = 0
        realized_loss_today = 0.0
        busy_until: pd.Timestamp | None = None

        for sig in day_signals:
            if trades_today >= max_trades_per_day:
                break
            if busy_until is not None and sig.entry_time <= busy_until:
                continue
            remaining_budget = max_loss_per_day - realized_loss_today
            if not force_one_lot:
                if sizing_mode == "protected" and remaining_budget <= charges_buffer:
                    break
                if sizing_mode != "protected" and remaining_budget <= 0:
                    break

            m = sig.market
            day_df = day_frames[m][d]
            step = STRIKE_STEP[m]
            strike = round(sig.index_entry / step) * step
            iv = vols[m].get(d, 0.14)
            t_in = time_to_weekly_expiry_years(sig.entry_time, m)
            entry_prem_raw = bs_option_price(sig.index_entry, strike, t_in, iv, sig.option_type)
            entry_prem_fill = entry_prem_raw * (1.0 + slippage_pct)

            lotsize = lot_sizes[m]
            if force_one_lot:
                lots = 1
            elif sizing_mode == "protected":
                eff_stop_pct = protect_stop_pct if protect_stop_pct is not None else DEFAULT_PROTECT_STOP_PCT
                lots, _, _ = compute_protected_lots(
                    remaining_daily_loss_budget=remaining_budget,
                    premium=entry_prem_fill,
                    lotsize=lotsize,
                    protect_stop_pct=eff_stop_pct,
                    charges_buffer=charges_buffer,
                )
                if lots < 1:
                    stats["skipped_zero_lots"] += 1
                    continue
            else:
                lots, _ = compute_position_lots(remaining_budget, entry_prem_fill, lotsize)
                if lots < 1:
                    stats["skipped_zero_lots"] += 1
                    continue

            qty = lots * lotsize
            if available_cash is not None:
                required_cash = entry_prem_fill * qty + (charges_buffer if sizing_mode == "protected" else 0.0)
                if available_cash < required_cash:
                    stats["skipped_funds"] += 1
                    continue

            opt_stop: float | None = None
            if protect_stop_pct is not None:
                opt_stop = compute_protective_stop_price(entry_prem_fill, protect_stop_pct)

            # Walk forward bar by bar strictly after entry bar
            post = day_df.iloc[sig.entry_bar_idx + 1 :]
            exit_bar_ts = sig.entry_time
            exit_idx_price = sig.index_entry
            exit_prem_raw: float | None = None
            exit_reason = f"TIME_EXIT_{exit_time.strftime('%H:%M')}"

            for ts, row in post.iterrows():
                bo, bh, bl, bc = (
                    float(row["open"]),
                    float(row["high"]),
                    float(row["low"]),
                    float(row["close"]),
                )
                t_bar = time_to_weekly_expiry_years(ts, m)

                if ts.time() >= exit_time:
                    exit_bar_ts = ts
                    exit_idx_price = bc
                    exit_reason = f"TIME_EXIT_{exit_time.strftime('%H:%M')}"
                    break

                # 1) Gap-through checks at bar OPEN (cannot fill better than the open)
                if model_gaps:
                    open_idx_breach = (
                        bo <= sig.index_stop if sig.option_type == "CE" else bo >= sig.index_stop
                    )
                    bs_open = bs_option_price(bo, strike, t_bar, iv, sig.option_type)
                    if open_idx_breach:
                        exit_bar_ts = ts
                        exit_idx_price = bo
                        exit_prem_raw = bs_open
                        exit_reason = "GAP_INDEX_STOP"
                        stats["gap_exits"] += 1
                        break
                    if opt_stop is not None and bs_open <= opt_stop:
                        exit_bar_ts = ts
                        exit_idx_price = bo
                        exit_prem_raw = bs_open
                        exit_reason = "GAP_PROTECT_STOP"
                        stats["gap_exits"] += 1
                        stats["protect_stop_exits"] += 1
                        break

                # 2) Intra-bar checks (conservative: stop before target)
                adv_idx = bl if sig.option_type == "CE" else bh
                idx_stop_hit = (
                    bl <= sig.index_stop if sig.option_type == "CE" else bh >= sig.index_stop
                )
                opt_stop_hit = False
                if opt_stop is not None:
                    bs_adv = bs_option_price(adv_idx, strike, t_bar, iv, sig.option_type)
                    opt_stop_hit = bs_adv <= opt_stop

                if opt_stop is not None and opt_stop_hit:
                    exit_bar_ts = ts
                    exit_idx_price = sig.index_stop if idx_stop_hit else adv_idx
                    gap_mult = (1.0 - max(0.0, stop_gap_pct) / 100.0) if model_gaps else 1.0
                    exit_prem_raw = max(0.05, opt_stop * gap_mult)
                    exit_reason = "PROTECT_STOP_GAP" if (model_gaps and stop_gap_pct > 0) else "PROTECT_STOP"
                    stats["protect_stop_exits"] += 1
                    if model_gaps and stop_gap_pct > 0:
                        stats["gap_exits"] += 1
                    break

                if idx_stop_hit:
                    exit_bar_ts = ts
                    exit_idx_price = sig.index_stop
                    exit_reason = "STOP"
                    break

                target_hit = (
                    bh >= sig.index_target if sig.option_type == "CE" else bl <= sig.index_target
                )
                if target_hit:
                    exit_bar_ts = ts
                    exit_idx_price = sig.index_target
                    exit_reason = "TARGET"
                    break
            else:
                if not post.empty:
                    exit_bar_ts = post.index[-1]
                    exit_idx_price = float(post["close"].iloc[-1])

            if exit_prem_raw is None:
                t_out = time_to_weekly_expiry_years(exit_bar_ts, m)
                exit_prem_raw = bs_option_price(exit_idx_price, strike, t_out, iv, sig.option_type)

            exit_prem_fill = max(0.05, exit_prem_raw * (1.0 - slippage_pct))
            gap_past_stop_inr = 0.0
            if opt_stop is not None and exit_prem_fill < opt_stop:
                gap_past_stop_inr = (opt_stop - exit_prem_fill) * qty

            raw_pnl = (exit_prem_raw - entry_prem_raw) * qty
            gross_pnl_after_slip = (exit_prem_fill - entry_prem_fill) * qty
            slippage_inr = raw_pnl - gross_pnl_after_slip
            charges = indian_option_roundtrip_charges(
                buy_val=entry_prem_fill * qty,
                sell_val=exit_prem_fill * qty,
                exchange=EXCHANGE_FOR[m],
            )
            net_pnl = gross_pnl_after_slip - charges

            idx_pts = (exit_idx_price - sig.index_entry) if sig.option_type == "CE" else (sig.index_entry - exit_idx_price)
            idx_r = idx_pts / sig.risk_points if sig.risk_points > 0 else 0.0

            results.append(
                TradeResult(
                    market=m,
                    trade_date=d,
                    option_type=sig.option_type,
                    strike=strike,
                    entry_time=sig.entry_time,
                    exit_time=exit_bar_ts,
                    exit_reason=exit_reason,
                    index_entry=sig.index_entry,
                    index_exit=exit_idx_price,
                    index_stop=sig.index_stop,
                    index_target=sig.index_target,
                    planned_rr=sig.rr,
                    index_r=idx_r,
                    index_points=idx_pts,
                    iv_proxy=iv,
                    entry_prem_raw=entry_prem_raw,
                    exit_prem_raw=exit_prem_raw,
                    entry_prem_fill=entry_prem_fill,
                    exit_prem_fill=exit_prem_fill,
                    lotsize=lotsize,
                    lots=lots,
                    gross_pnl_inr=raw_pnl,
                    charges_inr=charges,
                    slippage_inr=slippage_inr,
                    net_pnl_inr=net_pnl,
                    option_stop_price=opt_stop,
                    gap_past_stop_inr=gap_past_stop_inr,
                )
            )
            trades_today += 1
            busy_until = exit_bar_ts
            # Count BOTH charges and slippage in daily loss
            if net_pnl < 0:
                realized_loss_today += abs(net_pnl)

    return results, stats


def simulate_backtest(
    market_dfs: dict[str, pd.DataFrame],
    lot_sizes: dict[str, int],
    max_loss_per_day: float = DEFAULT_MAX_LOSS_PER_DAY,
    slippage_pct: float = DEFAULT_SLIPPAGE_PCT / 100.0,
    min_rr: float = DEFAULT_MIN_RR,
    max_trades_per_day: int = DEFAULT_MAX_TRADES_PER_DAY,
    max_wait_bars: int = DEFAULT_MAX_WAIT_BARS,
    last_entry_time: time = parse_hhmm(DEFAULT_LAST_ENTRY_TIME),
    exit_time: time = parse_hhmm(DEFAULT_EXIT_TIME),
    force_one_lot: bool = False,
    entry_mode: str = "fvg_retest",
    sweep_scope: str = "all",
    target_mode: str = "all",
    fixed_rr_target: float | None = None,
    sizing_mode: str = "protected",
    protect_stop_pct: float | None = DEFAULT_PROTECT_STOP_PCT,
    charges_buffer: float = DEFAULT_CHARGES_SLIPPAGE_BUFFER,
    skip_expiry_day: bool = True,
    model_gaps: bool = True,
    stop_gap_pct: float = 0.0,
    available_cash: float | None = None,
) -> list[TradeResult]:
    trades, _ = simulate_backtest_with_stats(
        market_dfs=market_dfs,
        lot_sizes=lot_sizes,
        max_loss_per_day=max_loss_per_day,
        slippage_pct=slippage_pct,
        min_rr=min_rr,
        max_trades_per_day=max_trades_per_day,
        max_wait_bars=max_wait_bars,
        last_entry_time=last_entry_time,
        exit_time=exit_time,
        force_one_lot=force_one_lot,
        entry_mode=entry_mode,
        sweep_scope=sweep_scope,
        target_mode=target_mode,
        fixed_rr_target=fixed_rr_target,
        sizing_mode=sizing_mode,
        protect_stop_pct=protect_stop_pct,
        charges_buffer=charges_buffer,
        skip_expiry_day=skip_expiry_day,
        model_gaps=model_gaps,
        stop_gap_pct=stop_gap_pct,
        available_cash=available_cash,
    )
    return trades


def compute_metrics(trades: list[TradeResult]) -> dict[str, float | int | str]:
    if not trades:
        return {
            "trades": 0,
            "win_rate": 0.0,
            "avg_win": 0.0,
            "avg_loss": 0.0,
            "net_pnl": 0.0,
            "max_dd": 0.0,
            "worst_day": 0.0,
            "worst_day_date": "-",
            "total_charges": 0.0,
            "total_slip": 0.0,
            "total_gap_loss": 0.0,
            "index_total_r": 0.0,
            "pf": 0.0,
        }

    pnls = np.array([t.net_pnl_inr for t in trades], dtype=float)
    rs = np.array([t.index_r for t in trades], dtype=float)
    wins = pnls[pnls > 0]
    losses = pnls[pnls <= 0]

    equity = np.cumsum(pnls)
    peak = np.maximum.accumulate(np.insert(equity, 0, 0.0))[1:]
    drawdowns = equity - peak
    max_dd = float(drawdowns.min()) if len(drawdowns) else 0.0

    daily_pnl: dict[date, float] = {}
    for t in trades:
        daily_pnl[t.trade_date] = daily_pnl.get(t.trade_date, 0.0) + t.net_pnl_inr
    worst_day_date, worst_day_val = min(daily_pnl.items(), key=lambda kv: kv[1])

    pf = float(wins.sum() / abs(losses.sum())) if len(losses) and losses.sum() != 0 else float("inf")
    return {
        "trades": len(trades),
        "win_rate": len(wins) / len(pnls) * 100.0,
        "avg_win": float(wins.mean()) if len(wins) else 0.0,
        "avg_loss": float(losses.mean()) if len(losses) else 0.0,
        "net_pnl": float(pnls.sum()),
        "max_dd": max_dd,
        "worst_day": float(worst_day_val),
        "worst_day_date": worst_day_date.isoformat(),
        "total_charges": float(sum(t.charges_inr for t in trades)),
        "total_slip": float(sum(t.slippage_inr for t in trades)),
        "total_gap_loss": float(sum(t.gap_past_stop_inr for t in trades)),
        "index_total_r": float(rs.sum()),
        "pf": pf,
    }


def summarize(trades: list[TradeResult], label: str) -> dict[str, float | int | str]:
    print(f"\n--- {label} ---")
    if not trades:
        print("Trades        : 0 (No trades triggered)")
        return compute_metrics(trades)

    m = compute_metrics(trades)
    pnls = np.array([t.net_pnl_inr for t in trades], dtype=float)
    rs = np.array([t.index_r for t in trades], dtype=float)
    wins = pnls[pnls > 0]
    losses = pnls[pnls <= 0]
    idx_wins = rs[rs > 0]

    r_eq = np.cumsum(rs)
    r_peak = np.maximum.accumulate(np.insert(r_eq, 0, 0.0))[1:]
    r_max_dd = float((r_eq - r_peak).min()) if len(r_eq) else 0.0

    idx_wr = len(idx_wins) / len(rs) * 100.0
    total_gross = float(sum(t.gross_pnl_inr for t in trades))

    by_exit: dict[str, int] = {}
    for t in trades:
        key = t.exit_reason.split("_", 1)[0]
        by_exit[key] = by_exit.get(key, 0) + 1

    print(f"Trades             : {m['trades']}  (exits: {by_exit})")
    print(f"Index-only stats   : WinRate={idx_wr:.1f}% | TotalR={rs.sum():+.2f}R | AvgR={rs.mean():+.3f}R | MaxDD={r_max_dd:.2f}R")
    print(f"Option Win Rate    : {m['win_rate']:.1f}% ({len(wins)}W / {len(losses)}L)")
    print(f"Avg Win (net)      : Rs.{m['avg_win']:,.2f}")
    print(f"Avg Loss (net)     : Rs.{m['avg_loss']:,.2f}")
    print(f"Gross Option P&L   : Rs.{total_gross:,.2f}")
    print(f"Slippage Cost      : Rs.{m['total_slip']:,.2f}")
    print(f"Statutory+Brokerage: Rs.{m['total_charges']:,.2f}")
    print(f"Gap Beyond Stop    : Rs.{m['total_gap_loss']:,.2f}")
    print(f"NET P&L (after all): Rs.{m['net_pnl']:,.2f}")
    print(f"Profit Factor      : {m['pf']:.2f}")
    print(f"Max Drawdown       : Rs.{m['max_dd']:,.2f}")
    print(f"Worst Day          : Rs.{m['worst_day']:,.2f} ({m['worst_day_date']})")
    total_net = float(m["net_pnl"])
    verdict = "LOSES MONEY" if total_net < 0 else ("BREAKEVEN" if total_net == 0 else "PROFITABLE (modelled)")
    print(f"Plain Verdict      : {verdict}")
    return m


def _print_comparison_table(rows: list[tuple[str, dict[str, float | int | str]]]) -> None:
    print("\n" + "=" * 96)
    print(f"{'Scenario':<38} {'Trades':>6} {'Net P&L':>12} {'Max DD':>12} {'Worst Day':>12} {'WR%':>6}")
    print("-" * 96)
    for name, m in rows:
        print(
            f"{name:<38} {int(m['trades']):>6} "
            f"Rs.{float(m['net_pnl']):>9,.0f} "
            f"Rs.{float(m['max_dd']):>9,.0f} "
            f"Rs.{float(m['worst_day']):>9,.0f} "
            f"{float(m['win_rate']):>5.1f}%"
        )
    print("=" * 96)


def main() -> None:
    parser = argparse.ArgumentParser(description="Backtest NIFTY & SENSEX Sweep+FVG strategy")
    parser.add_argument("--period", default="60d", help="yfinance lookback period (e.g. 60d)")
    parser.add_argument("--split", type=float, default=0.65, help="Fraction of trading days for In-Sample")
    parser.add_argument("--max-loss-per-day", type=float, default=DEFAULT_MAX_LOSS_PER_DAY)
    parser.add_argument("--max-trades-per-day", type=int, default=DEFAULT_MAX_TRADES_PER_DAY)
    parser.add_argument("--protect-stop-pct", type=float, default=DEFAULT_PROTECT_STOP_PCT)
    parser.add_argument("--charges-buffer", type=float, default=DEFAULT_CHARGES_SLIPPAGE_BUFFER)
    parser.add_argument("--nifty-lotsize", type=int, default=65, help="NIFTY lot size (verified from OpenAlgo NFO)")
    parser.add_argument("--sensex-lotsize", type=int, default=20, help="SENSEX lot size assumption (verify via API live)")
    parser.add_argument("--slippage-pct", type=float, default=DEFAULT_SLIPPAGE_PCT, help="Per-side option slippage in percent")
    parser.add_argument("--stop-gap-pct", type=float, default=0.0, help="Extra adverse gap %% past option protective stop on intra-bar breaches")
    parser.add_argument("--no-skip-expiry-day", action="store_true", help="Disable skipping an index on its expiry day")
    parser.add_argument("--no-gap-model", action="store_true", help="Disable bar-open and intra-bar gap modeling")
    parser.add_argument("--available-cash", type=float, default=None, help="Optional simulated available cash cap (INR)")
    parser.add_argument("--min-rr", type=float, default=DEFAULT_MIN_RR)
    parser.add_argument("--max-wait-bars", type=int, default=DEFAULT_MAX_WAIT_BARS)
    parser.add_argument("--entry-mode", choices=["fvg_retest", "direct_sweep"], default="fvg_retest")
    parser.add_argument("--sweep-scope", choices=["all", "major"], default="all")
    parser.add_argument("--target-mode", choices=["all", "major"], default="all")
    parser.add_argument("--fixed-rr-target", type=float, default=None)
    parser.add_argument("--force-one-lot", action="store_true", help="Test 1 lot per trade regardless of budget")
    parser.add_argument("--compare", action="store_true", help="Compare BEFORE (old rules) vs AFTER (new rules) and gap stress")
    args = parser.parse_args()

    print("Fetching 5m historical index candles via yfinance (^NSEI, ^BSESN)...")
    nifty_df = fetch_yfinance_5m("^NSEI", period=args.period)
    sensex_df = fetch_yfinance_5m("^BSESN", period=args.period)
    if nifty_df.empty or sensex_df.empty:
        raise RuntimeError("Failed to fetch 5m historical data from yfinance.")

    common_dates = sorted(set(nifty_df.index.date) & set(sensex_df.index.date))
    split_idx = int(len(common_dates) * args.split)
    split_date = common_dates[split_idx]
    is_dates = set(common_dates[:split_idx])
    oos_dates = set(common_dates[split_idx:])

    market_dfs = {"NIFTY": nifty_df, "SENSEX": sensex_df}
    lot_sizes = {"NIFTY": args.nifty_lotsize, "SENSEX": args.sensex_lotsize}

    print(f"Data range    : {common_dates[0]} -> {common_dates[-1]} ({len(common_dates)} common trading days)")
    print(f"In-Sample     : {common_dates[0]} -> {common_dates[split_idx - 1]} ({len(is_dates)} days)")
    print(f"Unseen OOS    : {split_date} -> {common_dates[-1]} ({len(oos_dates)} days)")
    print(f"Lot sizes     : NIFTY={args.nifty_lotsize}, SENSEX={args.sensex_lotsize} (live bot reads from API)")
    print(
        f"Setup         : entry={args.entry_mode}, sweep={args.sweep_scope}, target={args.target_mode}, "
        f"fixed_rr={args.fixed_rr_target}, min_rr={args.min_rr:.2f}, slip/side={args.slippage_pct:.2f}%"
    )

    if args.compare:
        before_trades, before_stats = simulate_backtest_with_stats(
            market_dfs=market_dfs,
            lot_sizes=lot_sizes,
            max_loss_per_day=15000.0,
            max_trades_per_day=2,
            slippage_pct=args.slippage_pct / 100.0,
            min_rr=args.min_rr,
            max_wait_bars=args.max_wait_bars,
            force_one_lot=args.force_one_lot,
            entry_mode=args.entry_mode,
            sweep_scope=args.sweep_scope,
            target_mode=args.target_mode,
            fixed_rr_target=args.fixed_rr_target,
            sizing_mode="full_premium",
            protect_stop_pct=None,
            charges_buffer=0.0,
            skip_expiry_day=False,
            model_gaps=False,
            stop_gap_pct=0.0,
        )
        after_trades, after_stats = simulate_backtest_with_stats(
            market_dfs=market_dfs,
            lot_sizes=lot_sizes,
            max_loss_per_day=args.max_loss_per_day,
            max_trades_per_day=args.max_trades_per_day,
            slippage_pct=args.slippage_pct / 100.0,
            min_rr=args.min_rr,
            max_wait_bars=args.max_wait_bars,
            force_one_lot=args.force_one_lot,
            entry_mode=args.entry_mode,
            sweep_scope=args.sweep_scope,
            target_mode=args.target_mode,
            fixed_rr_target=args.fixed_rr_target,
            sizing_mode="protected",
            protect_stop_pct=args.protect_stop_pct,
            charges_buffer=args.charges_buffer,
            skip_expiry_day=not args.no_skip_expiry_day,
            model_gaps=not args.no_gap_model,
            stop_gap_pct=args.stop_gap_pct,
            available_cash=args.available_cash,
        )
        gap10_trades, _ = simulate_backtest_with_stats(
            market_dfs=market_dfs,
            lot_sizes=lot_sizes,
            max_loss_per_day=args.max_loss_per_day,
            max_trades_per_day=args.max_trades_per_day,
            slippage_pct=args.slippage_pct / 100.0,
            min_rr=args.min_rr,
            max_wait_bars=args.max_wait_bars,
            force_one_lot=args.force_one_lot,
            entry_mode=args.entry_mode,
            sweep_scope=args.sweep_scope,
            target_mode=args.target_mode,
            fixed_rr_target=args.fixed_rr_target,
            sizing_mode="protected",
            protect_stop_pct=args.protect_stop_pct,
            charges_buffer=args.charges_buffer,
            skip_expiry_day=not args.no_skip_expiry_day,
            model_gaps=True,
            stop_gap_pct=10.0,
            available_cash=args.available_cash,
        )
        gap25_trades, _ = simulate_backtest_with_stats(
            market_dfs=market_dfs,
            lot_sizes=lot_sizes,
            max_loss_per_day=args.max_loss_per_day,
            max_trades_per_day=args.max_trades_per_day,
            slippage_pct=args.slippage_pct / 100.0,
            min_rr=args.min_rr,
            max_wait_bars=args.max_wait_bars,
            force_one_lot=args.force_one_lot,
            entry_mode=args.entry_mode,
            sweep_scope=args.sweep_scope,
            target_mode=args.target_mode,
            fixed_rr_target=args.fixed_rr_target,
            sizing_mode="protected",
            protect_stop_pct=args.protect_stop_pct,
            charges_buffer=args.charges_buffer,
            skip_expiry_day=not args.no_skip_expiry_day,
            model_gaps=True,
            stop_gap_pct=25.0,
            available_cash=args.available_cash,
        )

        rows = [
            ("BEFORE Combined (old 15k, 2/d, no stop)", compute_metrics(before_trades)),
            ("BEFORE Unseen OOS", compute_metrics([t for t in before_trades if t.trade_date in oos_dates])),
            (f"AFTER Combined (gap={args.stop_gap_pct:g}%)", compute_metrics(after_trades)),
            ("AFTER In-Sample", compute_metrics([t for t in after_trades if t.trade_date in is_dates])),
            ("AFTER Unseen OOS", compute_metrics([t for t in after_trades if t.trade_date in oos_dates])),
            ("AFTER Combined (+10% gap past stop)", compute_metrics(gap10_trades)),
            ("AFTER Combined (+25% gap past stop)", compute_metrics(gap25_trades)),
        ]
        _print_comparison_table(rows)
        print(f"BEFORE stats : {before_stats}")
        print(f"AFTER stats  : {after_stats}")

        summarize(before_trades, "BEFORE (old rules — full period)")
        summarize([t for t in after_trades if t.trade_date in is_dates], "AFTER — IN-SAMPLE (65%)")
        summarize([t for t in after_trades if t.trade_date in oos_dates], "AFTER — UNSEEN OOS (35%)")
        summarize(after_trades, "AFTER — COMBINED FULL PERIOD")
        print(f"\n{HISTORICAL_DATA_LIMITATIONS}")
        return

    print(
        f"Risk rules    : MaxLoss/Day=Rs.{args.max_loss_per_day:,.2f} | Buffer=Rs.{args.charges_buffer:,.2f} | "
        f"ProtectStop={args.protect_stop_pct:g}% | MaxTrades/Day={args.max_trades_per_day} | "
        f"SkipExpiry={not args.no_skip_expiry_day} | Gaps={not args.no_gap_model} (extra {args.stop_gap_pct:g}%)"
    )

    trades, stats = simulate_backtest_with_stats(
        market_dfs=market_dfs,
        lot_sizes=lot_sizes,
        max_loss_per_day=args.max_loss_per_day,
        max_trades_per_day=args.max_trades_per_day,
        slippage_pct=args.slippage_pct / 100.0,
        min_rr=args.min_rr,
        max_wait_bars=args.max_wait_bars,
        force_one_lot=args.force_one_lot,
        entry_mode=args.entry_mode,
        sweep_scope=args.sweep_scope,
        target_mode=args.target_mode,
        fixed_rr_target=args.fixed_rr_target,
        sizing_mode="protected",
        protect_stop_pct=args.protect_stop_pct,
        charges_buffer=args.charges_buffer,
        skip_expiry_day=not args.no_skip_expiry_day,
        model_gaps=not args.no_gap_model,
        stop_gap_pct=args.stop_gap_pct,
        available_cash=args.available_cash,
    )

    # Split trades strictly by date (OOS unseen — no tuning performed on OOS)
    is_trades = [t for t in trades if t.trade_date in is_dates]
    oos_trades = [t for t in trades if t.trade_date in oos_dates]

    summarize(is_trades, "IN-SAMPLE (first 65% of days)")
    summarize(oos_trades, "UNSEEN OUT-OF-SAMPLE (last 35% of days)")
    summarize(trades, "COMBINED FULL PERIOD")
    print(f"\nSkip/Exit Stats: {stats}")

    print("\n--- SAMPLE SIGNALS (LAST 5 TRADES) ---")
    for t in trades[-5:]:
        print(
            f"  {t.trade_date} {t.market:<6} {t.strike:>6.0f} {t.option_type} | "
            f"in={t.entry_time.strftime('%H:%M')} out={t.exit_time.strftime('%H:%M')} ({t.exit_reason:<16}) | "
            f"idx={t.index_entry:.1f}->{t.index_exit:.1f} ({t.index_r:+.2f}R) | "
            f"prem={t.entry_prem_fill:.1f}->{t.exit_prem_fill:.1f} x{t.lots*t.lotsize} | "
            f"net=Rs.{t.net_pnl_inr:+,.0f}"
        )

    print(f"\n{HISTORICAL_DATA_LIMITATIONS}")


if __name__ == "__main__":
    main()
