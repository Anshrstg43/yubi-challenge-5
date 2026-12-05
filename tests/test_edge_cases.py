"""Edge-case, adversarial replay, credit downgrade, and out-of-sample tests."""

from __future__ import annotations

import json
from pathlib import Path
import pytest

from apms.agents import MarketRegimeAgent, PortfolioStrategistAgent, SuitabilityAndRiskAgent
from apms.coordinator import SupervisorCoordinator
from apms.ledger import ExecutionLedgerAgent, LedgerInvariantError
from apms.models import (
    AssetClass,
    CashFlowEvent,
    CreditRating,
    MarketRegime,
    MarketSnapshot,
    TradeIntent,
    TradeSide,
)
from apms.simulator import DynamicMarketSimulator
from apms.universe import build_default_universe, generate_client_accounts, load_universe_from_json


def test_credit_downgrade_triggers_mandatory_liquidation() -> None:
    """When a held A-rated bond is downgraded to BB, conservative accounts must exit it."""
    assets = build_default_universe()
    asset_map = {a.asset_id: a for a in assets}
    # Account 3 is CONSERVATIVE_INCOME (min_credit_rating = A)
    acc = generate_client_accounts(num_accounts=6, seed=42)[2]
    assert acc.mandate.min_credit_rating == CreditRating.A

    # Seed an existing holding in CORP_IND_A (initially rated A)
    acc.holdings["CORP_IND_A"] = 2000.0
    acc.cash = 500_000.0

    # Day 10: sudden downgrade of CORP_IND_A to BB
    ratings = {a.asset_id: a.credit_rating for a in assets}
    ratings["CORP_IND_A"] = CreditRating.BB
    snap = MarketSnapshot(
        day_idx=10,
        date_str="2025-01-16",
        prices={a.asset_id: a.initial_price for a in assets},
        ratings=ratings,
        adv_notionals={a.asset_id: a.adv_notional for a in assets},
        spreads_bps={a.asset_id: a.bid_ask_bps for a in assets},
        risk_free_rate=0.064,
        regime=MarketRegime.STRESS_CRISIS,
    )

    est = MarketRegimeAgent(assets).update(snap)
    strat = PortfolioStrategistAgent(assets)
    shield = SuitabilityAndRiskAgent(assets, max_adv_participation=0.10)
    ledger = ExecutionLedgerAgent(asset_map, max_adv_participation=0.10)

    proposed = strat.propose_trades(acc, snap, est)
    assert any(o.asset_id == "CORP_IND_A" and o.side == TradeSide.SELL for o in proposed)

    approved = shield.verify_and_filter(acc, proposed, snap, est)
    # Must NOT approve any BUY of CORP_IND_A or any non-T-bill BUY while downgraded holding exists
    assert not any(o.asset_id == "CORP_IND_A" and o.side == TradeSide.BUY for o in approved)
    ledger.execute_orders(acc, approved, snap)
    assert "CORP_IND_A" not in acc.holdings  # 200k notional easily fits inside 10% ADV ($1.1M)


def test_ledger_rejects_duplicate_order_id_replay() -> None:
    """Direct ledger execution must raise LedgerInvariantError on duplicate order_id."""
    assets = build_default_universe()
    asset_map = {a.asset_id: a for a in assets}
    acc = generate_client_accounts(num_accounts=2, seed=1)[0]
    snap = DynamicMarketSimulator(assets, num_days=3, seed=1).generate_snapshots()[0]

    ledger = ExecutionLedgerAgent(asset_map)
    order = TradeIntent(
        order_id="UNIQUE-001",
        account_id=acc.account_id,
        asset_id="TBILL_91D",
        side=TradeSide.BUY,
        quantity=100.0,
        limit_price=100.0,
        rationale="TEST",
        proposed_by="UnitTest",
    )
    ledger.execute_orders(acc, [order], snap)
    with pytest.raises(LedgerInvariantError, match="Duplicate order_id"):
        ledger.execute_orders(acc, [order], snap)


def test_large_redemption_triggers_liquidation_and_freezes_buys() -> None:
    """Redemption exceeding cash must liquidate assets and block new BUYs on that tick."""
    assets = build_default_universe()
    asset_map = {a.asset_id: a for a in assets}
    acc = generate_client_accounts(num_accounts=1, seed=7)[0]
    acc.cash = 10_000.0
    acc.holdings["TBILL_91D"] = 5_000.0  # $500,000 in liquid T-Bills

    snap = DynamicMarketSimulator(assets, num_days=3, seed=7).generate_snapshots()[1]
    est = MarketRegimeAgent(assets).update(snap)
    strat = PortfolioStrategistAgent(assets)
    shield = SuitabilityAndRiskAgent(assets, max_adv_participation=0.10)
    ledger = ExecutionLedgerAgent(asset_map, max_adv_participation=0.10)

    shortfall = ledger.apply_cash_flow(acc, CashFlowEvent(1, acc.account_id, -120_000.0), snap.prices)
    assert shortfall == pytest.approx(110_000.0)
    assert acc.cash == 0.0

    proposed = strat.propose_trades(acc, snap, est, redemption_shortfall=shortfall)
    # Add an unauthorized BUY alongside redemption to prove shield blocks it
    proposed.append(
        TradeIntent("BUY-BAD", acc.account_id, "TBILL_364D", TradeSide.BUY, 50.0, 100.0, "BAD", "Rogue")
    )
    approved = shield.verify_and_filter(acc, proposed, snap, est, redemption_shortfall=shortfall)
    assert all(o.side == TradeSide.SELL for o in approved)

    ledger.execute_orders(acc, approved, snap)
    assert acc.cash >= shortfall


def test_out_of_sample_custom_universe_json(tmp_path: Path) -> None:
    """Verify dynamic generalization when loading an external out-of-sample universe JSON."""
    custom_universe = [
        {
            "asset_id": "OOS_TBILL",
            "symbol": "OTB",
            "name": "OOS Sovereign Bill",
            "issuer_id": "OOS_SOV",
            "asset_class": "TREASURY_BILL",
            "sector": "SOVEREIGN",
            "credit_rating": "AAA",
            "duration_years": 0.25,
            "liquidity_tier": "T0_INSTANT",
            "adv_notional": 80000000.0,
            "bid_ask_bps": 2.0,
            "expected_yield_annual": 0.055,
            "initial_price": 100.0,
        },
        {
            "asset_id": "OOS_GSEC",
            "symbol": "OGB",
            "name": "OOS Govt Bond",
            "issuer_id": "OOS_SOV",
            "asset_class": "GOV_BOND",
            "sector": "SOVEREIGN",
            "credit_rating": "AAA",
            "duration_years": 3.5,
            "liquidity_tier": "T1_HIGH",
            "adv_notional": 60000000.0,
            "bid_ask_bps": 4.0,
            "expected_yield_annual": 0.062,
            "initial_price": 100.0,
        },
        {
            "asset_id": "OOS_CORP",
            "symbol": "OCB",
            "name": "OOS AA Corp Bond",
            "issuer_id": "OOS_CORP_ISS",
            "asset_class": "CORP_BOND",
            "sector": "TECHNOLOGY",
            "credit_rating": "AA",
            "duration_years": 3.0,
            "liquidity_tier": "T2_MODERATE",
            "adv_notional": 25000000.0,
            "bid_ask_bps": 12.0,
            "expected_yield_annual": 0.075,
            "initial_price": 100.0,
        },
        {
            "asset_id": "OOS_EQ",
            "symbol": "OEQ",
            "name": "OOS Broad Equity",
            "issuer_id": "OOS_EQ_ISS",
            "asset_class": "EQUITY",
            "sector": "HEALTHCARE",
            "credit_rating": "A",
            "duration_years": 0.0,
            "liquidity_tier": "T1_HIGH",
            "adv_notional": 75000000.0,
            "bid_ask_bps": 6.0,
            "expected_yield_annual": 0.115,
            "initial_price": 120.0,
        },
    ]
    json_path = tmp_path / "oos_universe.json"
    json_path.write_text(json.dumps(custom_universe), encoding="utf-8")

    assets = load_universe_from_json(json_path)
    accounts = generate_client_accounts(num_accounts=12, seed=999)
    sim = DynamicMarketSimulator(assets, num_days=60, scenario="baseline", seed=999)
    snapshots = sim.generate_snapshots()

    coord = SupervisorCoordinator(assets, accounts, adversarial=True, seed=999)
    summary = coord.run(snapshots, scenario_name="oos_custom")
    assert summary.unsuitable_trades_executed == 0
    assert summary.active_compliance_breaches == 0
    assert summary.audit_chain_verified is True
