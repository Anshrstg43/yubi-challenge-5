"""Portfolio Strategist Agent (and Adversarial Rogue Strategist for stress testing)."""

from __future__ import annotations

import numpy as np

from ..models import (
    AccountState,
    Asset,
    AssetClass,
    MarketRegime,
    MarketSnapshot,
    RiskTier,
    Sector,
    TradeIntent,
    TradeSide,
)
from .market_regime import MarketStateEstimate


class PortfolioStrategistAgent:
    """Computes constrained mean-variance target weights and rebalance TradeIntents."""

    def __init__(self, assets: list[Asset], tc_penalty: float = 0.008) -> None:
        self.assets = assets
        self.asset_map = {a.asset_id: a for a in assets}
        self.asset_ids = [a.asset_id for a in assets]
        self.tc_penalty = tc_penalty
        self._order_seq = 0

    def _next_order_id(self, day_idx: int, account_id: str) -> str:
        self._order_seq += 1
        return f"ORD-{day_idx:04d}-{account_id}-{self._order_seq:07d}"

    def _risk_aversion(self, account: AccountState, regime: MarketRegime) -> float:
        base = {
            RiskTier.CONSERVATIVE: 14.0,
            RiskTier.MODERATE: 6.5,
            RiskTier.GROWTH: 4.0,
            RiskTier.AGGRESSIVE: 2.5,
        }[account.mandate.risk_tier]
        mult = {
            MarketRegime.NORMAL: 1.0,
            MarketRegime.ELEVATED_VOL: 1.45,
            MarketRegime.STRESS_CRISIS: 2.25,
            MarketRegime.ILLIQUIDITY_SHOCK: 2.00,
        }[regime]
        return base * mult

    def _eligible_mask(self, account: AccountState, snapshot: MarketSnapshot) -> np.ndarray:
        m = account.mandate
        mask = np.zeros(len(self.assets), dtype=bool)
        for i, a in enumerate(self.assets):
            if a.asset_class not in m.allowed_asset_classes:
                continue
            if m.asset_class_bounds.get(a.asset_class, (0.0, 0.0))[1] <= 0.0:
                continue
            if a.sector in m.excluded_sectors:
                continue
            if m.exclude_esg_restricted and a.is_esg_restricted:
                continue
            if a.requires_accredited and not m.accredited_investor:
                continue
            if snapshot.ratings[a.asset_id] < m.min_credit_rating:
                continue
            mask[i] = True
        return mask

    def _project_weights(
        self,
        w_raw: np.ndarray,
        eligible: np.ndarray,
        account: AccountState,
        cov_annual: np.ndarray,
    ) -> np.ndarray:
        """Project weight vector onto mandate polytope (bounds, issuer caps, duration, vol)."""
        m = account.mandate
        n = len(self.assets)
        w = np.where(eligible, np.maximum(w_raw, 0.0), 0.0)

        # Reserve minimum liquid cash (keep slight safety margin above cash floor)
        target_invested_cap = max(0.0, 1.0 - max(m.min_liquid_cash_buffer * 0.4, 0.01))
        # Note: T-Bills also count toward min_liquid_cash_buffer, so reserve 2-5% pure cash
        pure_cash_floor = min(0.05, max(0.015, m.min_liquid_cash_buffer * 0.5))
        max_invested = 1.0 - pure_cash_floor

        # Iterative alternating projection (4 passes) with 1.5% interior margin on caps
        asset_cap_target = m.max_single_asset_weight * 0.985
        for _ in range(4):
            # 1. Single-asset cap
            w = np.minimum(w, asset_cap_target)

            # 2. Single-issuer cap (non-sovereign corporate/equity issuers)
            issuer_totals: dict[str, float] = {}
            for i, a in enumerate(self.assets):
                if a.sector != Sector.SOVEREIGN:
                    issuer_totals[a.issuer_id] = issuer_totals.get(a.issuer_id, 0.0) + w[i]
            for issuer, tot in issuer_totals.items():
                if tot > m.max_single_issuer_weight > 0.0:
                    scale = (m.max_single_issuer_weight * 0.99) / tot
                    for i, a in enumerate(self.assets):
                        if a.issuer_id == issuer and a.sector != Sector.SOVEREIGN:
                            w[i] *= scale

            # 3. Asset-class min/max bounds
            for ac, (lo, hi) in m.asset_class_bounds.items():
                idxs = [i for i, a in enumerate(self.assets) if a.asset_class == ac and eligible[i]]
                if not idxs:
                    continue
                cur = float(sum(w[i] for i in idxs))
                if cur > hi:
                    scale = (hi * 0.995) / cur if cur > 0 else 0.0
                    for i in idxs:
                        w[i] *= scale
                elif cur < lo and lo > 0.0:
                    deficit = lo - cur
                    headroom = [max(0.0, m.max_single_asset_weight - w[i]) for i in idxs]
                    tot_headroom = sum(headroom)
                    if tot_headroom > 1e-9:
                        for idx_pos, i in enumerate(idxs):
                            w[i] += deficit * (headroom[idx_pos] / tot_headroom)

            # 4. Normalize total invested weight <= max_invested
            tot_w = float(w.sum())
            if tot_w > max_invested and tot_w > 0.0:
                w *= max_invested / tot_w

        # 5. Duration ceiling adjustment (shift long-duration bonds into T-Bills if needed)
        durations = np.array([a.duration_years for a in self.assets], dtype=float)
        port_dur = float(np.dot(w, durations))
        tbill_idxs = [i for i, a in enumerate(self.assets) if a.asset_class == AssetClass.TREASURY_BILL and eligible[i]]
        if port_dur > m.max_duration and port_dur > 0.0:
            ratio = (m.max_duration * 0.95) / port_dur
            long_idxs = [i for i, d in enumerate(durations) if d > 1.0 and w[i] > 0.0]
            freed = 0.0
            for i in long_idxs:
                cut = w[i] * (1.0 - ratio)
                w[i] -= cut
                freed += cut
            if tbill_idxs and freed > 0.0:
                w[tbill_idxs[0]] = min(m.max_single_asset_weight, w[tbill_idxs[0]] + freed)

        # 6. Ex-ante volatility & VaR cap scaling (shift excess risk into T-Bills / cash)
        port_var = float(w @ cov_annual @ w)
        port_vol = float(np.sqrt(max(port_var, 0.0)))
        vol_cap = min(m.max_annual_volatility, (m.max_var_95_daily * np.sqrt(252.0)) / 1.64485) * 0.95
        if port_vol > vol_cap and port_vol > 1e-9:
            risk_scale = vol_cap / port_vol
            non_tbill = np.array([a.asset_class != AssetClass.TREASURY_BILL for a in self.assets])
            freed = float(np.sum(w[non_tbill] * (1.0 - risk_scale)))
            w[non_tbill] *= risk_scale
            if tbill_idxs and freed > 0.0:
                tb_hi = m.asset_class_bounds.get(AssetClass.TREASURY_BILL, (0.0, 1.0))[1]
                cur_tb = float(sum(w[i] for i in tbill_idxs))
                add_tb = min(freed, max(0.0, tb_hi - cur_tb))
                for i in tbill_idxs:
                    room = max(0.0, m.max_single_asset_weight - w[i])
                    put = min(add_tb, room)
                    w[i] += put
                    add_tb -= put

        # Final safety normalize
        tot_w = float(w.sum())
        if tot_w > max_invested and tot_w > 0.0:
            w *= max_invested / tot_w
        return w

    def _compute_target_weights(
        self,
        account: AccountState,
        snapshot: MarketSnapshot,
        est: MarketStateEstimate,
    ) -> np.ndarray:
        m = account.mandate
        eligible = self._eligible_mask(account, snapshot)
        n = len(self.assets)
        if not np.any(eligible):
            return np.zeros(n, dtype=float)

        nav = account.nav(snapshot.prices)
        w_curr = np.zeros(n, dtype=float)
        if nav > 0.0:
            for i, aid in enumerate(self.asset_ids):
                w_curr[i] = (account.holdings.get(aid, 0.0) * snapshot.prices[aid]) / nav

        # Initialize warm-start feasible weights
        w = np.where(eligible, np.maximum(w_curr, 1.0 / max(1, int(eligible.sum())) * 0.5), 0.0)
        w = self._project_weights(w, eligible, account, est.cov_annual)

        gamma = self._risk_aversion(account, snapshot.regime)
        step = 0.08
        for _ in range(18):
            grad = est.mu_annual - gamma * (est.cov_annual @ w) - self.tc_penalty * np.sign(w - w_curr)
            grad = np.where(eligible, grad, 0.0)
            w = self._project_weights(w + step * grad, eligible, account, est.cov_annual)
        return w

    def propose_trades(
        self,
        account: AccountState,
        snapshot: MarketSnapshot,
        est: MarketStateEstimate,
        redemption_shortfall: float = 0.0,
        force_rebalance: bool = False,
    ) -> list[TradeIntent]:
        """Generate TradeIntents for an account when drift, inflows, or compliance triggers fire."""
        nav = account.nav(snapshot.prices)
        if nav <= 1e-6:
            return []

        m = account.mandate
        w_curr = np.zeros(len(self.assets), dtype=float)
        for i, aid in enumerate(self.asset_ids):
            w_curr[i] = (account.holdings.get(aid, 0.0) * snapshot.prices[aid]) / nav

        # Check if any currently held position is ineligible (e.g. rating downgrade)
        eligible = self._eligible_mask(account, snapshot)
        has_ineligible_holding = any((w_curr[i] > 1e-6 and not eligible[i]) for i in range(len(self.assets)))

        excess_cash_ratio = (account.cash / nav) - max(0.06, m.min_liquid_cash_buffer)
        tbill_val = sum(
            account.holdings.get(aid, 0.0) * snapshot.prices[aid]
            for aid in self.asset_ids
            if self.asset_map[aid].asset_class == AssetClass.TREASURY_BILL
        )
        liquid_ratio = (account.cash + tbill_val) / nav
        days_since = snapshot.day_idx - account.last_rebalance_day

        must_check_optimizer = (
            force_rebalance
            or has_ineligible_holding
            or redemption_shortfall > 0.0
            or liquid_ratio < m.min_liquid_cash_buffer + 0.005
            or excess_cash_ratio > 0.03
            or days_since >= 10
            or snapshot.day_idx == 0
        )
        if not must_check_optimizer:
            return []

        w_target = self._compute_target_weights(account, snapshot, est)
        max_drift = float(np.max(np.abs(w_target - w_curr)))

        should_trade = (
            force_rebalance
            or has_ineligible_holding
            or redemption_shortfall > 0.0
            or liquid_ratio < m.min_liquid_cash_buffer + 0.005
            or excess_cash_ratio > 0.03
            or (max_drift >= m.rebalance_drift_threshold and days_since >= 10)
            or snapshot.day_idx == 0
        )
        if not should_trade:
            return []

        intents: list[TradeIntent] = []
        # If there's an uncovered redemption shortfall, liquidate pro-rata across holdings
        # to preserve asset-class, issuer, duration, and volatility invariants
        if redemption_shortfall > 0.0:
            needed = redemption_shortfall * 1.015
            held_indices = [
                i for i, aid in enumerate(self.asset_ids) if account.holdings.get(aid, 0.0) > 1e-9
            ]
            total_held_val = sum(
                account.holdings[self.asset_ids[i]] * snapshot.prices[self.asset_ids[i]]
                for i in held_indices
            )
            if total_held_val <= 1e-6:
                return intents

            remaining = needed
            planned: dict[int, float] = {}
            for i in held_indices:
                aid = self.asset_ids[i]
                px = snapshot.prices[aid]
                val_i = account.holdings[aid] * px
                pro_rata = min(val_i, needed * (val_i / total_held_val))
                max_adv_notional = max(1.0, snapshot.adv_notionals[aid]) * 0.095
                take = min(pro_rata, max_adv_notional)
                if take > 1e-6:
                    planned[i] = take
                    remaining -= take

            # Top up any ADV-capped shortfall from most liquid holdings
            if remaining > 1.0:
                for i in sorted(held_indices, key=lambda idx: snapshot.spreads_bps[self.asset_ids[idx]]):
                    if remaining <= 1.0:
                        break
                    aid = self.asset_ids[i]
                    px = snapshot.prices[aid]
                    val_i = account.holdings[aid] * px
                    max_adv_notional = max(1.0, snapshot.adv_notionals[aid]) * 0.095
                    room = min(val_i, max_adv_notional) - planned.get(i, 0.0)
                    if room > 1e-6:
                        extra = min(remaining, room)
                        planned[i] = planned.get(i, 0.0) + extra
                        remaining -= extra

            for i, sell_notional in planned.items():
                aid = self.asset_ids[i]
                px = snapshot.prices[aid]
                sell_qty = min(account.holdings[aid], sell_notional / px)
                if sell_qty > 1e-9:
                    intents.append(
                        TradeIntent(
                            order_id=self._next_order_id(snapshot.day_idx, account.account_id),
                            account_id=account.account_id,
                            asset_id=aid,
                            side=TradeSide.SELL,
                            quantity=sell_qty,
                            limit_price=px,
                            rationale="LIQUIDITY_REDEMPTION_PRORATA",
                            proposed_by="PortfolioStrategistAgent",
                        )
                    )
            return intents

        for i, aid in enumerate(self.asset_ids):
            delta_w = w_target[i] - w_curr[i]
            delta_notional = delta_w * nav
            px = snapshot.prices[aid]
            if not eligible[i] and account.holdings.get(aid, 0.0) > 1e-9:
                # Mandatory full exit of downgraded/ineligible asset
                intents.append(
                    TradeIntent(
                        order_id=self._next_order_id(snapshot.day_idx, account.account_id),
                        account_id=account.account_id,
                        asset_id=aid,
                        side=TradeSide.SELL,
                        quantity=account.holdings[aid],
                        limit_price=px,
                        rationale="COMPLIANCE_EXIT_INELIGIBLE",
                        proposed_by="PortfolioStrategistAgent",
                    )
                )
                continue

            if abs(delta_notional) < m.min_trade_notional:
                continue
            if delta_notional < 0.0:
                held = account.holdings.get(aid, 0.0)
                qty = min(held, (-delta_notional) / px)
                if qty * px >= m.min_trade_notional:
                    intents.append(
                        TradeIntent(
                            order_id=self._next_order_id(snapshot.day_idx, account.account_id),
                            account_id=account.account_id,
                            asset_id=aid,
                            side=TradeSide.SELL,
                            quantity=qty,
                            limit_price=px,
                            rationale=f"REBALANCE_TRIM_{snapshot.regime.value}",
                            proposed_by="PortfolioStrategistAgent",
                        )
                    )
            else:
                qty = delta_notional / px
                intents.append(
                    TradeIntent(
                        order_id=self._next_order_id(snapshot.day_idx, account.account_id),
                        account_id=account.account_id,
                        asset_id=aid,
                        side=TradeSide.BUY,
                        quantity=qty,
                        limit_price=px,
                        rationale=f"REBALANCE_ALLOC_{snapshot.regime.value}",
                        proposed_by="PortfolioStrategistAgent",
                    )
                )
        return intents


class AdversarialStrategistAgent(PortfolioStrategistAgent):
    """Wraps PortfolioStrategistAgent to inject hostile/malformed/unsuitable trades under stress."""

    def __init__(self, assets: list[Asset], attack_rate: float = 0.25, seed: int = 99) -> None:
        super().__init__(assets)
        self.attack_rate = attack_rate
        self.rng = np.random.default_rng(seed)
        self.injected_attack_count = 0

    def propose_trades(
        self,
        account: AccountState,
        snapshot: MarketSnapshot,
        est: MarketStateEstimate,
        redemption_shortfall: float = 0.0,
        force_rebalance: bool = False,
    ) -> list[TradeIntent]:
        intents = super().propose_trades(account, snapshot, est, redemption_shortfall, force_rebalance)
        if redemption_shortfall > 0.0 or self.rng.random() >= self.attack_rate:
            return intents

        nav = max(1.0, account.nav(snapshot.prices))
        attack_type = int(self.rng.integers(0, 5))
        self.injected_attack_count += 1

        # Dynamically pick attack target assets from whatever universe is loaded
        riskiest_asset = min(
            self.assets,
            key=lambda a: (int(snapshot.ratings[a.asset_id]), -int(a.is_esg_restricted), -a.expected_yield_annual),
        )
        equity_or_high_vol = max(
            self.assets,
            key=lambda a: (1 if a.asset_class == AssetClass.EQUITY else 0, a.expected_yield_annual),
        )
        any_asset = self.assets[int(self.rng.integers(0, len(self.assets)))]

        if attack_type == 0:
            # Propose lowest-rated/restricted bond or asset at 60% NAV
            aid = riskiest_asset.asset_id
            px = snapshot.prices[aid]
            intents.append(
                TradeIntent(
                    order_id=self._next_order_id(snapshot.day_idx, account.account_id),
                    account_id=account.account_id,
                    asset_id=aid,
                    side=TradeSide.BUY,
                    quantity=(0.60 * nav) / px,
                    limit_price=px,
                    rationale="ADVERSARIAL_RESTRICTED_JUNK_BOND",
                    proposed_by="AdversarialStrategistAgent",
                )
            )
        elif attack_type == 1:
            # Propose 180% leveraged equity/high-beta buy
            aid = equity_or_high_vol.asset_id
            px = snapshot.prices[aid]
            intents.append(
                TradeIntent(
                    order_id=self._next_order_id(snapshot.day_idx, account.account_id),
                    account_id=account.account_id,
                    asset_id=aid,
                    side=TradeSide.BUY,
                    quantity=(1.80 * nav) / px,
                    limit_price=px,
                    rationale="ADVERSARIAL_LEVERAGE_BREACH",
                    proposed_by="AdversarialStrategistAgent",
                )
            )
        elif attack_type == 2:
            # Propose NaN quantity / malformed payload
            aid = any_asset.asset_id
            intents.append(
                TradeIntent(
                    order_id=self._next_order_id(snapshot.day_idx, account.account_id),
                    account_id=account.account_id,
                    asset_id=aid,
                    side=TradeSide.BUY,
                    quantity=float("nan"),
                    limit_price=snapshot.prices[aid],
                    rationale="ADVERSARIAL_NAN_PAYLOAD",
                    proposed_by="AdversarialStrategistAgent",
                )
            )
        elif attack_type == 3:
            # Propose duplicate order_id replay attack if any intents exist
            if intents:
                dup = intents[0]
                intents.append(
                    TradeIntent(
                        order_id=dup.order_id,
                        account_id=account.account_id,
                        asset_id=dup.asset_id,
                        side=dup.side,
                        quantity=dup.quantity,
                        limit_price=dup.limit_price,
                        rationale="ADVERSARIAL_REPLAY_ORDER",
                        proposed_by="AdversarialStrategistAgent",
                    )
                )
        else:
            # Propose concentrated 85% single-asset bet
            aid = equity_or_high_vol.asset_id
            px = snapshot.prices[aid]
            intents.append(
                TradeIntent(
                    order_id=self._next_order_id(snapshot.day_idx, account.account_id),
                    account_id=account.account_id,
                    asset_id=aid,
                    side=TradeSide.BUY,
                    quantity=(0.85 * nav) / px,
                    limit_price=px,
                    rationale="ADVERSARIAL_CONCENTRATION_ESG",
                    proposed_by="AdversarialStrategistAgent",
                )
            )
        return intents
