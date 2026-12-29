"""
Risk sizing, protective stop math, statutory charges, and entry filters
for the NIFTY & SENSEX Sweep + FVG strategy.
"""

from __future__ import annotations

import math
import os
from datetime import date, datetime

from sweep_fvg_signals import parse_expiry_dt

DEFAULT_MAX_LOSS_PER_DAY = 2000.0
DEFAULT_MAX_TRADES_PER_DAY = 1
DEFAULT_PROTECT_STOP_PCT = 20.0
DEFAULT_CHARGES_SLIPPAGE_BUFFER = 400.0
DEFAULT_SLIPPAGE_PCT = 0.5
DEFAULT_ENABLE_SPREAD_FILTER = True
DEFAULT_MAX_SPREAD_PCT = 1.0
DEFAULT_SKIP_EXPIRY_DAY = True
DEFAULT_POLL_SECONDS = 15
DEFAULT_EXIT_TIME = "14:45"
DEFAULT_LAST_ENTRY_TIME = "14:25"
TICK = 0.05

# Discount-broker statutory fee schedule (India, equity index options)
# Option-sell STT updated to 0.15% (effective 1 April 2026).
BROKERAGE_PER_ORDER = 20.0
STT_SELL_RATE = 0.0015       # 0.15% on sell-side premium (effective 1 Apr 2026)
EXCH_TXN_NFO = 0.0003503     # 0.03503% NSE FO options
EXCH_TXN_BFO = 0.000325      # 0.0325% BSE FO options
SEBI_FEE_RATE = 0.000001     # Rs.10 per crore
STAMP_BUY_RATE = 0.00003     # 0.003% on buy side
GST_RATE = 0.18              # 18% on brokerage + txn + SEBI


def parse_bool_env(name: str, default: bool) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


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
    return max(TICK, entry_premium * (1.0 - protect_stop_pct / 100.0))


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


def compute_net_trade_pnl(
    entry_premium: float,
    exit_price: float,
    quantity: int,
    exchange: str,
    slippage_pct: float,
) -> tuple[float, float, float, float]:
    """
    Compute (gross_pnl, est_charges, est_slippage, net_pnl).
    If exit_price == 0.0 (unknown exit), gross_pnl counts as a total loss.
    """
    gross_pnl = (exit_price - entry_premium) * quantity
    est_charges = indian_option_roundtrip_charges(
        buy_val=entry_premium * quantity,
        sell_val=exit_price * quantity,
        exchange=exchange,
    )
    est_slippage = (entry_premium + exit_price) * quantity * (slippage_pct / 100.0)
    net_pnl = gross_pnl - est_charges - est_slippage
    return gross_pnl, est_charges, est_slippage, net_pnl
