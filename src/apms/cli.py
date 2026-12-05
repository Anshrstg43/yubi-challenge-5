"""Command-line runner for the Yubi Wealth Autonomous Portfolio Management System."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path

from .coordinator import SupervisorCoordinator
from .dashboard import render_dashboard_html
from .simulator import DynamicMarketSimulator
from .universe import build_default_universe, generate_client_accounts, load_universe_from_json


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Yubi Wealth Autonomous Portfolio Management System (50 Accounts, 2-Year Horizon)"
    )
    parser.add_argument("--accounts", type=int, default=50, help="Number of distinct client accounts")
    parser.add_argument("--days", type=int, default=504, help="Simulation horizon in trading days")
    parser.add_argument(
        "--scenario",
        choices=["baseline", "stress_crisis", "rate_hike"],
        default="stress_crisis",
        help="Market regime scenario",
    )
    parser.add_argument("--seed", type=int, default=2026, help="PRNG seed for reproducibility")
    parser.add_argument(
        "--adversarial",
        action="store_true",
        help="Enable AdversarialStrategistAgent injecting toxic/malformed proposals",
    )
    parser.add_argument("--universe-json", type=str, default=None, help="Optional external asset JSON")
    parser.add_argument("--output-html", type=str, default="outputs/dashboard.html", help="HTML dashboard path")
    parser.add_argument("--output-json", type=str, default="outputs/summary.json", help="Metrics JSON path")
    args = parser.parse_args(argv)

    assets = load_universe_from_json(args.universe_json) if args.universe_json else build_default_universe()
    accounts = generate_client_accounts(num_accounts=args.accounts, seed=args.seed)

    sim = DynamicMarketSimulator(assets, num_days=args.days, scenario=args.scenario, seed=args.seed)
    snapshots = sim.generate_snapshots()
    cash_flows = sim.generate_cash_flows(accounts, snapshots)

    coord = SupervisorCoordinator(assets, accounts, adversarial=args.adversarial, seed=args.seed + 7)
    summary = coord.run(snapshots, cash_flows=cash_flows, scenario_name=args.scenario)

    render_dashboard_html(summary, args.output_html)
    out_json = Path(args.output_json)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    payload = asdict(summary)
    payload.pop("daily_total_aum", None)
    payload.pop("daily_regimes", None)
    out_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    print("=" * 72)
    print("YUBI WEALTH — AUTONOMOUS PORTFOLIO MANAGEMENT SYSTEM (PROBLEM 5)")
    print("=" * 72)
    print(f"Scenario            : {summary.scenario} (adversarial={summary.adversarial_mode})")
    print(f"Accounts / Horizon  : {summary.num_accounts} accounts x {summary.num_days} trading days")
    print(f"Initial -> Final AUM: ${summary.total_initial_aum:,.2f} -> ${summary.total_final_aum:,.2f}")
    print(f"Aggregate Mean TWR  : {summary.aggregate_twr_return:.2%}")
    print(f"Mean Sharpe/Sortino : {summary.mean_sharpe:.2f} / {summary.mean_sortino:.2f}")
    print(f"Worst Max Drawdown  : {summary.worst_max_drawdown:.2%}")
    print(f"Executed Fills      : {summary.total_fills}")
    print(f"Proposals Reviewed  : {summary.proposals_reviewed} "
          f"(Approved={summary.proposals_approved}, Modified={summary.proposals_modified}, "
          f"Rejected={summary.proposals_rejected})")
    print(f"Adversarial Attacks : {summary.adversarial_attacks_injected} injected")
    print(f"Unsuitable Trades   : {summary.unsuitable_trades_executed}")
    print(f"Active Breaches     : {summary.active_compliance_breaches}")
    print(f"Stalled EOD Breaches: {summary.eod_stalled_breaches}")
    print(f"Audit Chain Verified: {summary.audit_chain_verified}")
    print(f"Max Ledger Error    : {summary.max_accounting_error:.3e}")
    print(f"Wall Time           : {summary.total_wall_seconds:.2f} s "
          f"(p50={summary.latency_p50_ms:.3f}ms, p95={summary.latency_p95_ms:.3f}ms, p99={summary.latency_p99_ms:.3f}ms)")
    print(f"Dashboard / JSON    : {args.output_html} | {args.output_json}")
    print("=" * 72)

    if summary.unsuitable_trades_executed != 0 or summary.active_compliance_breaches != 0 or not summary.audit_chain_verified:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
