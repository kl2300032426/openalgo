#!/usr/bin/env python
"""
Daily Report Generator for NIFTY & SENSEX Sweep + FVG Strategy
==============================================================
Reads the append-only JSONL journal written by `nifty_sensex_sweep_fvg.py`
and reports:
    - Signals seen (total & by market/side)
    - Skipped trades and exact reasons
    - Expected vs. actual entry fills (Rs. & % slippage)
    - Closed trades, charges, slippage, and net result
    - Alerts fired during the day

Usage (inside openalgo/):
    uv run python strategies/examples/sweep_fvg_daily_report.py --date 2026-12-29
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from datetime import date, datetime
from pathlib import Path
from typing import Any

from sweep_fvg_signals import IST


def load_journal_events(journal_path: Path) -> list[dict[str, Any]]:
    if not journal_path.exists():
        return []
    events: list[dict[str, Any]] = []
    for line in journal_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            events.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return events


def summarize_recorded_spreads(csv_path: Path | None) -> dict[str, Any] | None:
    if csv_path is None or not csv_path.exists():
        return None
    total = 0
    missing_bid_ask = 0
    spreads: list[float] = []
    with csv_path.open("r", encoding="utf-8", newline="") as fh:
        for row in csv.DictReader(fh):
            total += 1
            if row.get("quote_status") != "OK":
                missing_bid_ask += 1
            raw_sp = row.get("spread_pct", "")
            if raw_sp not in ("", None):
                try:
                    spreads.append(float(raw_sp))
                except ValueError:
                    pass
    if total == 0:
        return None
    spreads.sort()
    median = spreads[len(spreads) // 2] if spreads else None
    p95 = spreads[min(len(spreads) - 1, int(len(spreads) * 0.95))] if spreads else None
    return {
        "rows": total,
        "missing_or_bad_quotes": missing_bid_ask,
        "median_spread_pct": median,
        "p95_spread_pct": p95,
    }


def build_daily_report(
    journal_path: Path,
    report_date: date | None = None,
    recording_csv: Path | None = None,
) -> dict[str, Any]:
    events = load_journal_events(journal_path)
    day_str = report_date.isoformat() if report_date else datetime.now(IST).date().isoformat()

    signals = [e for e in events if e.get("event") == "signal"]
    skips = [e for e in events if e.get("event") == "skip"]
    fills = [e for e in events if e.get("event") == "entry_fill"]
    closes = [e for e in events if e.get("event") == "trade_closed"]
    alerts = [e for e in events if e.get("event") == "alert"]

    skip_reasons = Counter(str(e.get("reason", "unknown")) for e in skips)
    signal_breakdown = Counter(
        f"{e.get('market', '?')} {e.get('option_type', '?')}" for e in signals
    )
    alert_counts = Counter(str(e.get("alert_event", "unknown")) for e in alerts)

    gross_pnl = sum(float(e.get("gross_pnl", 0.0)) for e in closes)
    charges = sum(float(e.get("charges", 0.0)) for e in closes)
    slippage = sum(float(e.get("slippage", 0.0)) for e in closes)
    net_pnl = sum(float(e.get("net_pnl", 0.0)) for e in closes)

    fill_diffs: list[dict[str, Any]] = []
    for f in fills:
        exp = float(f.get("expected_premium") or 0.0)
        act = float(f.get("actual_premium") or 0.0)
        diff = act - exp if (exp > 0 and act > 0) else 0.0
        pct = (diff / exp * 100.0) if exp > 0 else 0.0
        fill_diffs.append(
            {
                "symbol": f.get("symbol", "?"),
                "quantity": f.get("quantity", 0),
                "expected_premium": exp,
                "actual_premium": act,
                "diff_per_unit": diff,
                "diff_pct": pct,
                "adverse_inr": diff * float(f.get("quantity") or 0),
            }
        )

    return {
        "date": day_str,
        "journal_path": str(journal_path),
        "events_count": len(events),
        "signals_count": len(signals),
        "signal_breakdown": dict(signal_breakdown),
        "skips_count": len(skips),
        "skip_reasons": dict(skip_reasons),
        "fills": fill_diffs,
        "closed_trades": closes,
        "gross_pnl": gross_pnl,
        "charges": charges,
        "slippage": slippage,
        "net_pnl": net_pnl,
        "alerts_count": len(alerts),
        "alert_counts": dict(alert_counts),
        "recorded_spreads": summarize_recorded_spreads(recording_csv),
    }


def format_daily_report(report: dict[str, Any]) -> str:
    lines = [
        "=" * 68,
        f"DAILY REPORT — {report['date']}",
        "=" * 68,
        f"Journal          : {report['journal_path']} ({report['events_count']} events)",
        f"Signals Seen     : {report['signals_count']}  {report['signal_breakdown'] or ''}",
        f"Trades Skipped   : {report['skips_count']}",
    ]
    if report["skip_reasons"]:
        for reason, cnt in sorted(report["skip_reasons"].items(), key=lambda kv: (-kv[1], kv[0])):
            lines.append(f"  - {reason}: {cnt}")

    lines.append(f"Entry Fills      : {len(report['fills'])}")
    for f in report["fills"]:
        lines.append(
            f"  - {f['symbol']} x{f['quantity']}: expected Rs.{f['expected_premium']:.2f} "
            f"vs actual Rs.{f['actual_premium']:.2f} "
            f"(diff {f['diff_per_unit']:+.2f} / {f['diff_pct']:+.2f}%, "
            f"cost Rs.{f['adverse_inr']:+,.2f})"
        )

    lines.append(f"Closed Trades    : {len(report['closed_trades'])}")
    for t in report["closed_trades"]:
        lines.append(
            f"  - {t.get('symbol', '?')} [{t.get('reason', '?')}]: "
            f"entry={float(t.get('entry_premium', 0)):.2f} -> exit={float(t.get('exit_price', 0)):.2f} | "
            f"net=Rs.{float(t.get('net_pnl', 0)):+,.2f}"
        )

    lines.extend(
        [
            "-" * 68,
            f"Gross P&L        : Rs.{report['gross_pnl']:+,.2f}",
            f"Charges (est.)   : Rs.{report['charges']:,.2f}",
            f"Slippage (est.)  : Rs.{report['slippage']:,.2f}",
            f"NET RESULT       : Rs.{report['net_pnl']:+,.2f}",
            f"Alerts Fired     : {report['alerts_count']}  {report['alert_counts'] or ''}",
        ]
    )
    sp = report.get("recorded_spreads")
    if sp:
        lines.append(
            f"Recorded Quotes  : {sp['rows']} rows | missing/bad={sp['missing_or_bad_quotes']} | "
            f"median spread={sp['median_spread_pct']}% | p95={sp['p95_spread_pct']}%"
        )
    lines.append("=" * 68)
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate daily report from Sweep+FVG journal")
    parser.add_argument("--date", default=datetime.now(IST).date().isoformat(), help="YYYY-MM-DD")
    parser.add_argument("--journal-dir", default="logs")
    parser.add_argument("--recording-csv", default="")
    parser.add_argument("--out", default="", help="Optional path to save text report")
    args = parser.parse_args()

    day = date.fromisoformat(args.date)
    journal_path = Path(args.journal_dir) / f"sweep_fvg_journal_{day.isoformat()}.jsonl"
    rec_csv = Path(args.recording_csv) if args.recording_csv else None
    report = build_daily_report(journal_path, report_date=day, recording_csv=rec_csv)
    text = format_daily_report(report)
    print(text)
    if args.out:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(text + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
