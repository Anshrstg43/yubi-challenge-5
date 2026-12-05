"""Core system invariant and Hypothesis property-based tests for Yubi APMS."""

from __future__ import annotations

import dataclasses
from hypothesis import given, settings, strategies as st
import pytest

from apms.agents import MarketRegimeAgent, SuitabilityAndRiskAgent
from apms.coordinator import SupervisorCoordinator
from apms.ledger import ExecutionLedgerAgent
from apms.models import TradeIntent, TradeSide
from apms.simulator import DynamicMarketSimulator
from apms.universe import build_default_universe, generate_client_accounts


@pytest.mark.parametrize(
    ("scenario", "adversarial"),
    [
        ("baseline", False),
        ("stress_crisis", False),
        ("stress_crisis", True),
        ("rate_hike", True),
    ],
)
def test_50_accounts_two_year_zero_breaches(scenario: str, adversarial: bool) -> None:
    """Verify 50 accounts over 504 days produce 0 unsuitable trades & 0 active compliance breaches."""
    assets = build_default_universe()
    accounts = generate_client_accounts(num_accounts=50, seed=2026)
    sim = DynamicMarketSimulator(assets, num_days=504, scenario=scenario, seed=2026)
    snapshots = sim.generate_snapshots()
    cash_flows = sim.generate_cash_flows(accounts, snapshots)

    coord = SupervisorCoordinator(assets, accounts, adversarial=adversarial, seed=777)
    summary = coord.run(snapshots, cash_flows=cash_flows, scenario_name=scenario)

    assert summary.num_accounts == 50
    assert summary.num_days == 504
    assert summary.unsuitable_trades_executed == 0
    assert summary.active_compliance_breaches == 0
    assert summary.eod_stalled_breaches == 0
    assert summary.audit_chain_verified is True
    assert summary.max_accounting_error < 1e-6
    assert summary.total_fills > 0
    if adversarial:
        assert summary.adversarial_attacks_injected > 100
        assert summary.proposals_rejected > 100

    # Verify strict non-negative cash & holdings across all 50 accounts at end
    final_prices = snapshots[-1].prices
    for acc in accounts:
        assert acc.cash >= 0.0
        for aid, qty in acc.holdings.items():
            assert qty >= 0.0
            assert final_prices[aid] > 0.0

    # Verify audit chain tamper detection
    if coord.compliance_agent.audit_log:
        tampered = dataclasses.replace(coord.compliance_agent.audit_log[0], detail="TAMPERED")
        coord.compliance_agent.audit_log[0] = tampered
        assert coord.compliance_agent.verify_audit_chain() is False


@given(
    quantities=st.lists(
        st.one_of(
            st.floats(min_value=-1e5, max_value=1e6, allow_nan=False, allow_infinity=False),
            st.just(0.0),
            st.just(float("nan")),
            st.just(float("inf")),
            st.just(float("-inf")),
        ),
        min_size=1,
        max_size=12,
    ),
    asset_idxs=st.lists(st.integers(min_value=0, max_value=17), min_size=1, max_size=12),
    sides=st.lists(st.sampled_from([TradeSide.BUY, TradeSide.SELL]), min_size=1, max_size=12),
    reuse_id=st.booleans(),
)
@settings(max_examples=80, deadline=None)
def test_property_compliance_shield_never_executes_unsuitable_or_negative_cash(
    quantities: list[float],
    asset_idxs: list[int],
    sides: list[TradeSide],
    reuse_id: bool,
) -> None:
    """Property-based fuzzing: arbitrary hostile/NaN/oversized batches never breach invariants."""
    assets = build_default_universe()
    accounts = generate_client_accounts(num_accounts=6, seed=11)
    sim = DynamicMarketSimulator(assets, num_days=5, scenario="stress_crisis", seed=11)
    snap = sim.generate_snapshots()[2]
    est = MarketRegimeAgent(assets).update(snap)

    for acc in accounts:
        shield = SuitabilityAndRiskAgent(assets)
        ledger = ExecutionLedgerAgent({a.asset_id: a for a in assets})

        n = min(len(quantities), len(asset_idxs), len(sides))
        batch: list[TradeIntent] = []
        for k in range(n):
            aid = assets[asset_idxs[k]].asset_id
            oid = "DUP-ID" if (reuse_id and k > 0) else f"FUZZ-{k}"
            batch.append(
                TradeIntent(
                    order_id=oid,
                    account_id=acc.account_id,
                    asset_id=aid,
                    side=sides[k],
                    quantity=quantities[k],
                    limit_price=snap.prices[aid],
                    rationale="FUZZ",
                    proposed_by="HypothesisFuzzer",
                )
            )

        approved = shield.verify_and_filter(acc, batch, snap, est)
        for o in approved:
            if o.side == TradeSide.BUY:
                assert shield.check_buy_suitability(acc, shield.asset_map[o.asset_id], snap) == []
        ledger.execute_orders(acc, approved, snap)
        assert acc.cash >= 0.0
        for qty in acc.holdings.values():
            assert qty >= 0.0
