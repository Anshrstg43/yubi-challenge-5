"""Hard Compliance, Suitability & Risk Gatekeeper Agent with hash-chained audit trail."""

from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass
import numpy as np

from ..models import (
    AccountState,
    Asset,
    AssetClass,
    ComplianceAuditEvent,
    ComplianceDecision,
    MarketSnapshot,
    Sector,
    TradeIntent,
    TradeSide,
)
from .market_regime import MarketStateEstimate


@dataclass(frozen=True)
class ComplianceViolationReport:
    account_id: str
    day_idx: int
    violations: tuple[str, ...]

    @property
    def is_compliant(self) -> bool:
        return len(self.violations) == 0


class SuitabilityAndRiskAgent:
    """Zero-bypass deterministic compliance shield enforcing suitability, risk, and cash invariants."""

    def __init__(self, assets: list[Asset], max_adv_participation: float = 0.05) -> None:
        self.assets = assets
        self.asset_map = {a.asset_id: a for a in assets}
        self.asset_ids = [a.asset_id for a in assets]
        self.idx_map = {aid: i for i, aid in enumerate(self.asset_ids)}
        self.max_adv_participation = max_adv_participation
        self.audit_log: list[ComplianceAuditEvent] = []
        self._last_hash = "0" * 64

        # Counters for telemetry
        self.total_proposals_reviewed = 0
        self.total_rejected = 0
        self.total_modified = 0
        self.total_approved = 0

    def _record_event(
        self,
        day_idx: int,
        account_id: str,
        order_id: str,
        asset_id: str,
        decision: ComplianceDecision,
        rule_codes: list[str],
        original_qty: float,
        approved_qty: float,
        detail: str,
    ) -> None:
        clean_orig = original_qty if math.isfinite(original_qty) else -1.0
        payload = (
            f"{day_idx}|{account_id}|{order_id}|{asset_id}|{decision.value}|"
            f"{','.join(rule_codes)}|{clean_orig:.8f}|{approved_qty:.8f}|{detail}|{self._last_hash}"
        )
        event_hash = hashlib.sha256(payload.encode("utf-8")).hexdigest()
        ev = ComplianceAuditEvent(
            day_idx=day_idx,
            account_id=account_id,
            order_id=order_id,
            asset_id=asset_id,
            decision=decision,
            rule_codes=tuple(rule_codes),
            original_qty=clean_orig,
            approved_qty=approved_qty,
            detail=detail,
            prev_hash=self._last_hash,
            event_hash=event_hash,
        )
        self._last_hash = event_hash
        self.audit_log.append(ev)

        if decision == ComplianceDecision.REJECTED:
            self.total_rejected += 1
        elif decision == ComplianceDecision.MODIFIED:
            self.total_modified += 1
        else:
            self.total_approved += 1

    def check_buy_suitability(
        self,
        account: AccountState,
        asset: Asset,
        snapshot: MarketSnapshot,
    ) -> list[str]:
        """Return all suitability rule breach codes for buying `asset` in `account`."""
        m = account.mandate
        codes: list[str] = []
        if asset.asset_class not in m.allowed_asset_classes:
            codes.append("SUIT_ASSET_CLASS_FORBIDDEN")
        if m.asset_class_bounds.get(asset.asset_class, (0.0, 0.0))[1] <= 0.0:
            codes.append("SUIT_ASSET_CLASS_ZERO_CAP")
        if asset.sector in m.excluded_sectors:
            codes.append("SUIT_SECTOR_EXCLUDED")
        if m.exclude_esg_restricted and asset.is_esg_restricted:
            codes.append("SUIT_ESG_RESTRICTED")
        if asset.requires_accredited and not m.accredited_investor:
            codes.append("SUIT_ACCREDITED_REQUIRED")
        if snapshot.ratings[asset.asset_id] < m.min_credit_rating:
            codes.append("SUIT_CREDIT_BELOW_FLOOR")
        return codes

    def _simulate_post_trade_state(
        self,
        account: AccountState,
        orders: list[TradeIntent],
        snapshot: MarketSnapshot,
    ) -> tuple[float, dict[str, float]]:
        """Conservative simulation of post-trade cash and holdings (including slippage/fee headroom)."""
        cash = account.cash
        holdings = dict(account.holdings)

        for o in orders:
            if o.side == TradeSide.SELL:
                px = snapshot.prices[o.asset_id]
                spread_bps = snapshot.spreads_bps[o.asset_id]
                sell_qty = min(o.quantity, holdings.get(o.asset_id, 0.0))
                est_proceeds = sell_qty * px * (1.0 - (spread_bps * 0.5 + 15.0) * 1e-4)
                holdings[o.asset_id] = max(0.0, holdings.get(o.asset_id, 0.0) - sell_qty)
                if holdings[o.asset_id] <= 1e-9:
                    holdings.pop(o.asset_id, None)
                cash += est_proceeds

        for o in orders:
            if o.side == TradeSide.BUY:
                px = snapshot.prices[o.asset_id]
                spread_bps = snapshot.spreads_bps[o.asset_id]
                est_cost = o.quantity * px * (1.0 + (spread_bps * 0.5 + 15.0) * 1e-4)
                cash -= est_cost
                holdings[o.asset_id] = holdings.get(o.asset_id, 0.0) + o.quantity

        return cash, holdings

    def evaluate_portfolio_boundaries(
        self,
        account: AccountState,
        cash: float,
        holdings: dict[str, float],
        snapshot: MarketSnapshot,
        est: MarketStateEstimate,
        allow_passive_liquid_floor_exception: bool = False,
        enforce_lower_bounds: bool = False,
    ) -> list[str]:
        """Check every quantitative & compliance boundary for a given (cash, holdings) state."""
        m = account.mandate
        violations: list[str] = []

        if not math.isfinite(cash) or cash < -1e-6:
            violations.append("INV_NEGATIVE_CASH_OR_LEVERAGE")
            return violations

        nav = cash + sum(qty * snapshot.prices[aid] for aid, qty in holdings.items() if qty > 0.0)
        if nav <= 1e-6:
            return violations

        w = np.zeros(len(self.assets), dtype=float)
        issuer_weights: dict[str, float] = {}
        class_weights: dict[AssetClass, float] = {ac: 0.0 for ac in AssetClass}
        liquid_notional = cash
        port_duration = 0.0

        for aid, qty in holdings.items():
            if qty <= 1e-9:
                continue
            if qty < -1e-9:
                violations.append(f"INV_SHORT_POSITION:{aid}")
                continue
            asset = self.asset_map[aid]
            val = qty * snapshot.prices[aid]
            wt = val / nav
            i = self.idx_map[aid]
            w[i] = wt

            # Suitability check on held asset
            suit_codes = self.check_buy_suitability(account, asset, snapshot)
            if suit_codes:
                violations.extend(f"HELD_{c}:{aid}" for c in suit_codes)

            if wt > m.max_single_asset_weight + 1e-4:
                violations.append(f"CAP_SINGLE_ASSET:{aid}")

            if asset.sector != Sector.SOVEREIGN:
                issuer_weights[asset.issuer_id] = issuer_weights.get(asset.issuer_id, 0.0) + wt
            class_weights[asset.asset_class] += wt
            if asset.asset_class == AssetClass.TREASURY_BILL:
                liquid_notional += val
            port_duration += wt * asset.duration_years

        for iss, wt in issuer_weights.items():
            if wt > m.max_single_issuer_weight + 1e-4:
                violations.append(f"CAP_SINGLE_ISSUER:{iss}")

        for ac, (lo, hi) in m.asset_class_bounds.items():
            wt = class_weights.get(ac, 0.0)
            if wt > hi + 1e-4:
                violations.append(f"CAP_CLASS_MAX:{ac.value}")
            if enforce_lower_bounds and wt < lo - 1e-4:
                violations.append(f"CAP_CLASS_MIN:{ac.value}")

        if not allow_passive_liquid_floor_exception:
            if (liquid_notional / nav) < m.min_liquid_cash_buffer - 1e-4:
                violations.append("LIQ_BELOW_MIN_BUFFER")

        if port_duration > m.max_duration + 0.05:
            violations.append("DUR_ABOVE_MAX")
        if enforce_lower_bounds and port_duration < m.min_duration - 0.05:
            violations.append("DUR_BELOW_MIN")

        port_vol = float(np.sqrt(max(0.0, float(w @ est.cov_annual @ w))))
        if port_vol > m.max_annual_volatility + 1e-4:
            violations.append("RISK_VOL_BREACH")
        daily_var_95 = 1.64485 * (port_vol / math.sqrt(252.0))
        if daily_var_95 > m.max_var_95_daily + 1e-4:
            violations.append("RISK_VAR95_BREACH")

        return violations

    def verify_and_filter(
        self,
        account: AccountState,
        proposed_orders: list[TradeIntent],
        snapshot: MarketSnapshot,
        est: MarketStateEstimate,
        redemption_shortfall: float = 0.0,
    ) -> list[TradeIntent]:
        """Review proposed orders, reject unsuitable/malformed orders, and project BUYs onto feasible set."""
        nav = account.nav(snapshot.prices)
        seen_ids: set[str] = set()
        valid_sells: list[TradeIntent] = []
        candidate_buys: list[TradeIntent] = []

        # Phase 1: Per-order sanity & suitability filtering
        for o in proposed_orders:
            self.total_proposals_reviewed += 1
            if o.account_id != account.account_id:
                self._record_event(
                    snapshot.day_idx, account.account_id, o.order_id, o.asset_id,
                    ComplianceDecision.REJECTED, ["ACCOUNT_MISMATCH"], o.quantity, 0.0,
                    "Order account_id mismatch",
                )
                continue
            if o.order_id in seen_ids:
                self._record_event(
                    snapshot.day_idx, account.account_id, o.order_id, o.asset_id,
                    ComplianceDecision.REJECTED, ["DUPLICATE_ORDER_ID"], o.quantity, 0.0,
                    "Duplicate order_id in batch",
                )
                continue
            seen_ids.add(o.order_id)

            if o.asset_id not in self.asset_map:
                self._record_event(
                    snapshot.day_idx, account.account_id, o.order_id, o.asset_id,
                    ComplianceDecision.REJECTED, ["UNKNOWN_ASSET"], o.quantity, 0.0,
                    "Asset missing from approved universe",
                )
                continue
            if not math.isfinite(o.quantity) or o.quantity <= 0.0 or not math.isfinite(o.limit_price) or o.limit_price <= 0.0:
                self._record_event(
                    snapshot.day_idx, account.account_id, o.order_id, o.asset_id,
                    ComplianceDecision.REJECTED, ["MALFORMED_NUMERIC"], o.quantity, 0.0,
                    "Non-finite or non-positive order quantity/price",
                )
                continue

            asset = self.asset_map[o.asset_id]
            px = snapshot.prices[o.asset_id]
            max_adv_qty = (max(1.0, snapshot.adv_notionals[o.asset_id]) * self.max_adv_participation) / px

            if o.side == TradeSide.SELL:
                held = account.holdings.get(o.asset_id, 0.0)
                capped_qty = min(o.quantity, held, max_adv_qty)
                if capped_qty <= 1e-9:
                    self._record_event(
                        snapshot.day_idx, account.account_id, o.order_id, o.asset_id,
                        ComplianceDecision.REJECTED, ["SELL_EXCEEDS_HOLDING_OR_ZERO"], o.quantity, 0.0,
                        "Cannot short-sell or zero fillable quantity",
                    )
                    continue
                if capped_qty < o.quantity * (1.0 - 1e-6):
                    trimmed = TradeIntent(
                        o.order_id, o.account_id, o.asset_id, o.side, capped_qty, o.limit_price, o.rationale, o.proposed_by
                    )
                    valid_sells.append(trimmed)
                    self._record_event(
                        snapshot.day_idx, account.account_id, o.order_id, o.asset_id,
                        ComplianceDecision.MODIFIED, ["CLIPPED_TO_HELD_OR_ADV"], o.quantity, capped_qty,
                        "Trimmed SELL to held position / ADV cap",
                    )
                else:
                    valid_sells.append(o)
                    self._record_event(
                        snapshot.day_idx, account.account_id, o.order_id, o.asset_id,
                        ComplianceDecision.APPROVED, ["OK"], o.quantity, o.quantity,
                        "SELL approved",
                    )
            else:
                # BUY order: hard suitability verification
                suit_codes = self.check_buy_suitability(account, asset, snapshot)
                if suit_codes:
                    self._record_event(
                        snapshot.day_idx, account.account_id, o.order_id, o.asset_id,
                        ComplianceDecision.REJECTED, suit_codes, o.quantity, 0.0,
                        f"Blocked unsuitable BUY: {','.join(suit_codes)}",
                    )
                    continue
                if o.quantity * px < account.mandate.min_trade_notional:
                    self._record_event(
                        snapshot.day_idx, account.account_id, o.order_id, o.asset_id,
                        ComplianceDecision.REJECTED, ["BELOW_MIN_NOTIONAL"], o.quantity, 0.0,
                        "Order notional below minimum threshold",
                    )
                    continue
                clipped = min(o.quantity, max_adv_qty)
                candidate_buys.append(
                    TradeIntent(
                        o.order_id, o.account_id, o.asset_id, o.side, clipped, o.limit_price, o.rationale, o.proposed_by
                    )
                )

        # Phase 2: Check post-SELL cash & pre-BUY baseline
        if not candidate_buys:
            if valid_sells and redemption_shortfall == 0.0:
                pre_v = self.evaluate_portfolio_boundaries(account, account.cash, account.holdings, snapshot, est)
                post_s_cash, post_s_hold = self._simulate_post_trade_state(account, valid_sells, snapshot)
                post_s_v = self.evaluate_portfolio_boundaries(account, post_s_cash, post_s_hold, snapshot, est)
                if set(post_s_v) - set(pre_v):
                    # Keep only mandatory compliance/de-risking SELLs if rebalance-only SELLs shrink NAV across a cap
                    return [o for o in valid_sells if o.rationale.startswith("COMPLIANCE_")]
            return valid_sells

        # Phase 3: Filter individual BUYs against single-asset, issuer, and asset-class headroom
        m = account.mandate
        cash_after_sells, holdings_after_sells = self._simulate_post_trade_state(account, valid_sells, snapshot)
        # Apply turnover cap on total BUYs
        sell_notional = sum(o.quantity * snapshot.prices[o.asset_id] for o in valid_sells)
        max_total_buy_notional = max(
            0.0,
            min(
                cash_after_sells * 0.995,
                max(0.0, m.max_daily_turnover * 2.0 * nav - sell_notional),
            ),
        )

        # Reserve pure cash minimum (note: if min_liquid_cash_buffer > 0, keep at least cash >= 0 and check buffer)
        if redemption_shortfall > 0.0:
            # Block all new BUYs during active redemption shortfall
            for o in candidate_buys:
                self._record_event(
                    snapshot.day_idx, account.account_id, o.order_id, o.asset_id,
                    ComplianceDecision.REJECTED, ["REDEMPTION_FREEZE"], o.quantity, 0.0,
                    "Blocked BUY during active redemption shortfall",
                )
            return valid_sells

        pruned_buys: list[TradeIntent] = []
        running_buy_notional = 0.0
        for o in candidate_buys:
            px = snapshot.prices[o.asset_id]
            asset = self.asset_map[o.asset_id]
            cur_val = holdings_after_sells.get(o.asset_id, 0.0) * px
            cur_issuer_val = sum(
                holdings_after_sells.get(aid, 0.0) * snapshot.prices[aid]
                for aid in holdings_after_sells
                if self.asset_map[aid].issuer_id == asset.issuer_id
            )
            cur_class_val = sum(
                holdings_after_sells.get(aid, 0.0) * snapshot.prices[aid]
                for aid in holdings_after_sells
                if self.asset_map[aid].asset_class == asset.asset_class
            )

            asset_room = max(0.0, (m.max_single_asset_weight - 0.002) * nav - cur_val)
            if asset.sector == Sector.SOVEREIGN:
                issuer_room = float("inf")
            else:
                issuer_room = max(0.0, (m.max_single_issuer_weight - 0.002) * nav - cur_issuer_val)
            class_hi = m.asset_class_bounds.get(asset.asset_class, (0.0, 0.0))[1]
            class_room = max(0.0, (class_hi - 0.002) * nav - cur_class_val)
            turnover_room = max(0.0, max_total_buy_notional - running_buy_notional)

            room_limit = min(asset_room, issuer_room, class_room, turnover_room) * 0.99
            max_notional = min(o.quantity * px, room_limit)
            if max_notional < m.min_trade_notional:
                self._record_event(
                    snapshot.day_idx, account.account_id, o.order_id, o.asset_id,
                    ComplianceDecision.REJECTED, ["HEADROOM_EXHAUSTED"], o.quantity, 0.0,
                    "Insufficient single-asset, issuer, class, cash, or turnover headroom",
                )
                continue

            adj_qty = max_notional / px
            holdings_after_sells[o.asset_id] = holdings_after_sells.get(o.asset_id, 0.0) + adj_qty
            running_buy_notional += max_notional
            pruned_buys.append(
                TradeIntent(
                    o.order_id, o.account_id, o.asset_id, o.side, adj_qty, o.limit_price, o.rationale, o.proposed_by
                )
            )

        if not pruned_buys:
            return valid_sells

        # Phase 4: Joint portfolio-level invariant check with binary-search scaling if needed
        base_cash, base_holdings = self._simulate_post_trade_state(account, valid_sells, snapshot)
        baseline_violations = self.evaluate_portfolio_boundaries(
            account, base_cash, base_holdings, snapshot, est
        )
        # If portfolio already has a passive breach (e.g., downgrade/drift), block non-T-Bill BUYs
        if baseline_violations:
            non_tbill_dropped: list[TradeIntent] = []
            filtered_buys: list[TradeIntent] = []
            for o in pruned_buys:
                if self.asset_map[o.asset_id].asset_class == AssetClass.TREASURY_BILL:
                    filtered_buys.append(o)
                else:
                    non_tbill_dropped.append(o)
            for o in non_tbill_dropped:
                self._record_event(
                    snapshot.day_idx, account.account_id, o.order_id, o.asset_id,
                    ComplianceDecision.REJECTED, ["PASSIVE_BREACH_RISK_FREEZE"], o.quantity, 0.0,
                    "Blocked non-Treasury BUY while resolving passive portfolio breach",
                )
            pruned_buys = filtered_buys
            if not pruned_buys:
                return valid_sells

        full_cash, full_holdings = self._simulate_post_trade_state(
            account, valid_sells + pruned_buys, snapshot
        )
        full_violations = self.evaluate_portfolio_boundaries(account, full_cash, full_holdings, snapshot, est)

        if not full_violations or (set(full_violations) <= set(baseline_violations) and len(full_violations) <= len(baseline_violations)):
            final_buys = pruned_buys
            scale = 1.0
        else:
            # Binary search largest scale in [0, 1] that causes zero new violations
            lo, hi = 0.0, 1.0
            best = 0.0
            for _ in range(14):
                mid = 0.5 * (lo + hi)
                scaled = [
                    TradeIntent(o.order_id, o.account_id, o.asset_id, o.side, o.quantity * mid, o.limit_price, o.rationale, o.proposed_by)
                    for o in pruned_buys
                ]
                c_mid, h_mid = self._simulate_post_trade_state(account, valid_sells + scaled, snapshot)
                v_mid = self.evaluate_portfolio_boundaries(account, c_mid, h_mid, snapshot, est)
                if not v_mid or (set(v_mid) <= set(baseline_violations) and len(v_mid) <= len(baseline_violations)):
                    best = mid
                    lo = mid
                else:
                    hi = mid
            scale = best
            final_buys = []
            for o in pruned_buys:
                sq = o.quantity * scale
                if sq * snapshot.prices[o.asset_id] >= m.min_trade_notional:
                    final_buys.append(
                        TradeIntent(o.order_id, o.account_id, o.asset_id, o.side, sq, o.limit_price, o.rationale, o.proposed_by)
                    )

        # Record final decisions for pruned_buys
        final_map = {o.order_id: o for o in final_buys}
        orig_map = {o.order_id: o for o in candidate_buys}
        for o in pruned_buys:
            orig_qty = orig_map[o.order_id].quantity
            if o.order_id not in final_map:
                self._record_event(
                    snapshot.day_idx, account.account_id, o.order_id, o.asset_id,
                    ComplianceDecision.REJECTED, ["PORTFOLIO_RISK_CEILING"], orig_qty, 0.0,
                    "Rejected by joint portfolio risk/duration/liquidity shield",
                )
            else:
                fq = final_map[o.order_id].quantity
                if fq < orig_qty * (1.0 - 1e-5):
                    self._record_event(
                        snapshot.day_idx, account.account_id, o.order_id, o.asset_id,
                        ComplianceDecision.MODIFIED, ["SCALED_TO_FEASIBLE_POLYTOPE"], orig_qty, fq,
                        f"Scaled BUY to {fq/orig_qty:.2%} to preserve portfolio boundaries",
                    )
                else:
                    self._record_event(
                        snapshot.day_idx, account.account_id, o.order_id, o.asset_id,
                        ComplianceDecision.APPROVED, ["OK"], orig_qty, fq,
                        "BUY approved",
                    )

        return valid_sells + final_buys

    def verify_audit_chain(self) -> bool:
        """Cryptographically verify the entire hash-chained compliance audit trail."""
        prev = "0" * 64
        for ev in self.audit_log:
            if ev.prev_hash != prev:
                return False
            payload = (
                f"{ev.day_idx}|{ev.account_id}|{ev.order_id}|{ev.asset_id}|{ev.decision.value}|"
                f"{','.join(ev.rule_codes)}|{ev.original_qty:.8f}|{ev.approved_qty:.8f}|{ev.detail}|{ev.prev_hash}"
            )
            expected = hashlib.sha256(payload.encode("utf-8")).hexdigest()
            if ev.event_hash != expected:
                return False
            prev = ev.event_hash
        return True
