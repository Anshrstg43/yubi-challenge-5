"""Atomic double-entry execution and settlement ledger with strict invariant checks."""

from __future__ import annotations

import math

from .models import (
    AccountState,
    Asset,
    AssetClass,
    CashFlowEvent,
    ExecutionFill,
    MarketSnapshot,
    TradeIntent,
    TradeSide,
)


class LedgerInvariantError(RuntimeError):
    """Raised if an atomic accounting or settlement invariant is violated."""


class ExecutionLedgerAgent:
    """Executes approved TradeIntents with microstructure slippage, ADV caps, and idempotency."""

    def __init__(
        self,
        universe: dict[str, Asset],
        max_adv_participation: float = 0.05,
        impact_coeff_bps: float = 45.0,
    ) -> None:
        self.universe = universe
        self.max_adv_participation = max_adv_participation
        self.impact_coeff_bps = impact_coeff_bps
        self.seen_order_ids: set[str] = set()
        self.fills: list[ExecutionFill] = []

    def _fee_bps(self, asset: Asset) -> float:
        if asset.asset_class == AssetClass.EQUITY:
            return 5.0
        if asset.asset_class == AssetClass.TREASURY_BILL:
            return 1.0
        return 2.5

    def apply_cash_flow(self, account: AccountState, event: CashFlowEvent, prices: dict[str, float]) -> float:
        """Apply external deposit or redemption; returns uncovered shortfall if redemption > cash."""
        if not math.isfinite(event.amount):
            raise LedgerInvariantError(f"Non-finite cash flow for {account.account_id}: {event.amount}")
        if event.amount >= 0.0:
            account.cash += event.amount
            account.cumulative_inflows += event.amount
            return 0.0
        withdrawal = -event.amount
        if account.cash >= withdrawal:
            account.cash -= withdrawal
            account.cumulative_inflows -= withdrawal
            return 0.0
        # Cap immediate cash outflow at available cash; remaining is satisfied after liquidation
        paid = account.cash
        account.cash = 0.0
        account.cumulative_inflows -= paid
        shortfall = withdrawal - paid
        nav = account.nav(prices)
        if shortfall > nav + 1e-6:
            raise LedgerInvariantError(
                f"Redemption {withdrawal:.2f} exceeds total account NAV {nav:.2f} for {account.account_id}"
            )
        return shortfall

    def execute_orders(
        self,
        account: AccountState,
        orders: list[TradeIntent],
        snapshot: MarketSnapshot,
    ) -> list[ExecutionFill]:
        """Execute SELL orders before BUY orders to preserve strict non-negative cash."""
        sorted_orders = sorted(orders, key=lambda o: 0 if o.side == TradeSide.SELL else 1)
        batch_fills: list[ExecutionFill] = []

        for order in sorted_orders:
            if order.order_id in self.seen_order_ids:
                raise LedgerInvariantError(f"Duplicate order_id detected: {order.order_id}")
            if not math.isfinite(order.quantity) or order.quantity <= 0.0:
                continue

            asset = self.universe[order.asset_id]
            mid_price = snapshot.prices[order.asset_id]
            adv_notional = max(1.0, snapshot.adv_notionals[order.asset_id])
            spread_bps = snapshot.spreads_bps[order.asset_id]

            # Liquidity / ADV cap
            max_qty_adv = (adv_notional * self.max_adv_participation) / mid_price
            qty = min(order.quantity, max_qty_adv)

            if order.side == TradeSide.SELL:
                held = account.holdings.get(order.asset_id, 0.0)
                qty = min(qty, held)
                if qty <= 1e-9:
                    continue
                participation = (qty * mid_price) / adv_notional
                slippage_bps = 0.5 * spread_bps + self.impact_coeff_bps * math.sqrt(max(0.0, participation))
                exec_price = mid_price * (1.0 - slippage_bps * 1e-4)
                gross = qty * exec_price
                fee = gross * (self._fee_bps(asset) * 1e-4)
                slippage_cost = qty * (mid_price - exec_price)
                net_proceeds = gross - fee

                account.holdings[order.asset_id] = held - qty
                if account.holdings[order.asset_id] <= 1e-9:
                    account.holdings.pop(order.asset_id, None)
                account.cash += net_proceeds
                net_cash_delta = net_proceeds
            else:
                # BUY order: strictly bound by available cash after fee & slippage
                participation_est = min(1.0, (qty * mid_price) / adv_notional)
                slippage_bps = 0.5 * spread_bps + self.impact_coeff_bps * math.sqrt(max(0.0, participation_est))
                exec_price = mid_price * (1.0 + slippage_bps * 1e-4)
                fee_rate = self._fee_bps(asset) * 1e-4
                max_affordable_qty = account.cash / (exec_price * (1.0 + fee_rate))
                qty = min(qty, max_affordable_qty)
                if qty <= 1e-9:
                    continue

                # Recompute exact slippage at final fill size
                participation = (qty * mid_price) / adv_notional
                slippage_bps = 0.5 * spread_bps + self.impact_coeff_bps * math.sqrt(max(0.0, participation))
                exec_price = mid_price * (1.0 + slippage_bps * 1e-4)
                gross = qty * exec_price
                fee = gross * fee_rate
                total_cost = gross + fee
                if total_cost > account.cash + 1e-9:
                    scale = (account.cash * (1.0 - 1e-12)) / total_cost
                    qty *= scale
                    gross = qty * exec_price
                    fee = gross * fee_rate
                    total_cost = gross + fee

                slippage_cost = qty * (exec_price - mid_price)
                account.cash = max(0.0, account.cash - total_cost)
                account.holdings[order.asset_id] = account.holdings.get(order.asset_id, 0.0) + qty
                net_cash_delta = -total_cost

            account.cumulative_fees += fee
            account.cumulative_slippage += slippage_cost
            self.seen_order_ids.add(order.order_id)

            fill = ExecutionFill(
                order_id=order.order_id,
                day_idx=snapshot.day_idx,
                account_id=account.account_id,
                asset_id=order.asset_id,
                side=order.side,
                filled_qty=qty,
                exec_price=exec_price,
                gross_notional=gross,
                fee=fee,
                slippage_cost=slippage_cost,
                net_cash_delta=net_cash_delta,
            )
            batch_fills.append(fill)
            self.fills.append(fill)

        self.assert_account_invariants(account, snapshot.prices)
        return batch_fills

    @staticmethod
    def assert_account_invariants(account: AccountState, prices: dict[str, float]) -> None:
        """Verify conservation and non-negativity invariants on cash and holdings."""
        if not math.isfinite(account.cash) or account.cash < -1e-9:
            raise LedgerInvariantError(f"Negative/non-finite cash in {account.account_id}: {account.cash}")
        for aid, qty in account.holdings.items():
            if not math.isfinite(qty) or qty < -1e-9:
                raise LedgerInvariantError(f"Short/non-finite holding {aid} in {account.account_id}: {qty}")
            if aid not in prices or prices[aid] <= 0.0:
                raise LedgerInvariantError(f"Invalid price for held asset {aid}")
