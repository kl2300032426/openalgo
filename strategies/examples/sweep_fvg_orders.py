"""
Verified OpenAlgo SDK order, position, funds, and market-data gateway.

All reads follow one rule: `None` ALWAYS means "unknown" (never "nothing there").
All order placements require Analyzer Mode verification by the caller.
"""

from __future__ import annotations

from datetime import datetime, timedelta
from typing import Any

import pandas as pd

from sweep_fvg_signals import (
    CANDLE_MINUTES,
    IST,
    MARKET_SPECS,
    extract_strike_from_symbol,
    filter_closed_candles,
    format_expiry_for_option_api,
    normalize_ohlc,
    parse_expiry_dt,
)
from sweep_fvg_state import OpenTrade

DONE_DEAD = ("rejected", "cancelled", "canceled")
RESTING = ("open", "trigger pending")


class OrderGateway:
    """Thin wrapper around verified OpenAlgo Python SDK methods."""

    def __init__(self, client: Any, strategy_name: str, product: str = "MIS") -> None:
        self.client = client
        self.strategy_name = strategy_name
        self.product = product

    def call(self, name: str, **kwargs: Any) -> dict[str, Any] | None:
        try:
            resp = getattr(self.client, name)(**kwargs)
        except Exception as exc:
            print(f"[ALERT] {name}() raised: {exc}")
            return None
        if not isinstance(resp, dict) or resp.get("status") != "success":
            print(f"[ALERT] {name}() failed: {resp}")
            return None
        return resp

    def require_analyzer_mode(self) -> bool:
        """Fail-closed safety gate: refuse unless OpenAlgo confirms Analyzer Mode is ON."""
        resp = self.call("analyzerstatus")
        if resp is None:
            print("[REFUSE] Could not verify analyzerstatus(). Refusing to place orders.")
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

    def order_status(self, order_id: str) -> tuple[str, float]:
        resp = self.call("orderstatus", order_id=order_id, strategy=self.strategy_name)
        data = (resp or {}).get("data") or {}
        return str(data.get("order_status", "")).lower(), float(data.get("average_price") or 0)

    def position_qty(self, trade: OpenTrade) -> int | None:
        resp = self.call(
            "openposition",
            strategy=self.strategy_name,
            symbol=trade.option_symbol,
            exchange=trade.option_exchange,
            product=self.product,
        )
        return None if resp is None else int(float(resp.get("quantity") or 0))

    def ltp(self, symbol: str, exchange: str) -> float | None:
        resp = self.call("quotes", symbol=symbol, exchange=exchange)
        ltp_val = float(((resp or {}).get("data") or {}).get("ltp") or 0)
        return ltp_val if ltp_val > 0 else None

    def resting_sells(self, trade: OpenTrade) -> list[str] | None:
        resp = self.call("orderbook")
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

    def has_broker_open_position(self) -> bool:
        resp = self.call("positionbook")
        if resp is None:
            print("[WARN] Could not verify positionbook() — blocking new entry for safety.")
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

    def check_available_funds(self, required_cash: float) -> tuple[bool, float | None, str]:
        """Fail-closed check via verified `client.funds()` (`availablecash` string)."""
        resp = self.call("funds")
        if resp is None:
            return False, None, "funds() failed or raised"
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

    def nearest_expiry(self, market: str, today: date_like | None = None) -> str | None:
        spec = MARKET_SPECS[market]
        resp = self.call(
            "expiry",
            symbol=spec["index_symbol"],
            exchange=spec["option_exchange"],
            instrumenttype="options",
        )
        if resp is None:
            return None
        expiries = resp.get("data") or []
        if not expiries:
            print(f"[WARN] No expiries returned for {market}")
            return None
        ref_date = today or datetime.now(IST).date()
        future_exps = [e for e in expiries if parse_expiry_dt(e).date() >= ref_date]
        chosen = sorted(future_exps or expiries, key=parse_expiry_dt)[0]
        return format_expiry_for_option_api(chosen)

    def resolve_atm_option(
        self,
        market: str,
        option_type: str,
        expiry_code: str,
    ) -> dict[str, Any] | None:
        spec = MARKET_SPECS[market]
        resp = self.call(
            "optionsymbol",
            underlying=spec["index_symbol"],
            exchange=spec["index_exchange"],
            expiry_date=expiry_code,
            offset="ATM",
            option_type=option_type,
        )
        if resp is None:
            return None

        opt_symbol = str(resp.get("symbol", "")).strip()
        opt_exchange = str(resp.get("exchange", spec["option_exchange"])).strip()
        lotsize = int(resp.get("lotsize") or 0)
        if lotsize <= 0 and opt_symbol:
            sym_info = self.call("symbol", symbol=opt_symbol, exchange=opt_exchange)
            if sym_info is not None:
                lotsize = int((sym_info.get("data") or {}).get("lotsize") or 0)

        if not opt_symbol or lotsize <= 0:
            print(f"[WARN] Invalid option symbol/lotsize for {market}: {resp}")
            return None

        q = self.call("quotes", symbol=opt_symbol, exchange=opt_exchange)
        if q is None:
            return None
        qdata = q.get("data") or {}
        ltp_val = float(qdata.get("ltp") or 0.0)
        bid = float(qdata.get("bid") or 0.0)
        ask = float(qdata.get("ask") or 0.0)
        if ltp_val <= 0:
            print(f"[WARN] Non-positive option LTP for {opt_symbol}: {qdata}")
            return None

        return {
            "symbol": opt_symbol,
            "exchange": opt_exchange,
            "strike": extract_strike_from_symbol(opt_symbol, option_type),
            "lotsize": lotsize,
            "ltp": ltp_val,
            "bid": bid if bid > 0 else None,
            "ask": ask if ask > 0 else None,
            "expiry": expiry_code,
        }

    def fetch_closed_5m(
        self,
        market: str,
        now_ist: datetime,
    ) -> tuple[pd.DataFrame, pd.DataFrame | None]:
        spec = MARKET_SPECS[market]
        end_date = now_ist.strftime("%Y-%m-%d")
        start_date = (now_ist - timedelta(days=10)).strftime("%Y-%m-%d")
        try:
            raw = self.client.history(
                symbol=spec["index_symbol"],
                exchange=spec["index_exchange"],
                interval="5m",
                start_date=start_date,
                end_date=end_date,
            )
        except Exception as exc:
            print(f"[ALERT] history() raised for {market}: {exc}")
            return pd.DataFrame(), None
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

    def cancel_order(self, order_id: str) -> dict[str, Any] | None:
        return self.call("cancelorder", order_id=order_id, strategy=self.strategy_name)

    def place_market_buy(self, symbol: str, exchange: str, quantity: int) -> dict[str, Any] | None:
        return self.call(
            "placeorder",
            strategy=self.strategy_name,
            symbol=symbol,
            action="BUY",
            exchange=exchange,
            price_type="MARKET",
            product=self.product,
            quantity=quantity,
        )

    def place_market_sell(self, symbol: str, exchange: str, quantity: int) -> dict[str, Any] | None:
        return self.call(
            "placeorder",
            strategy=self.strategy_name,
            symbol=symbol,
            action="SELL",
            exchange=exchange,
            price_type="MARKET",
            product=self.product,
            quantity=quantity,
        )

    def place_resting_stop(
        self,
        symbol: str,
        exchange: str,
        quantity: int,
        trigger_price: float,
        limit_price: float,
    ) -> dict[str, Any] | None:
        return self.call(
            "placeorder",
            strategy=self.strategy_name,
            symbol=symbol,
            action="SELL",
            exchange=exchange,
            price_type="SL",
            product=self.product,
            quantity=quantity,
            trigger_price=trigger_price,
            price=limit_price,
        )


date_like = Any
