"""Causal multi-regime stochastic market simulator with credit migrations and liquidity shocks."""

from __future__ import annotations

from datetime import date, timedelta
import numpy as np

from .models import (
    AccountState,
    Asset,
    AssetClass,
    CashFlowEvent,
    CreditRating,
    MarketRegime,
    MarketSnapshot,
)


class DynamicMarketSimulator:
    """Simulates multi-asset price paths, regimes, spread shocks, and credit rating migrations."""

    def __init__(
        self,
        assets: list[Asset],
        num_days: int = 504,
        scenario: str = "baseline",
        seed: int = 2026,
    ) -> None:
        self.assets = assets
        self.num_days = num_days
        self.scenario = scenario
        self.rng = np.random.default_rng(seed)

    def _build_factor_covariance(self) -> np.ndarray:
        """Build 3-factor + idiosyncratic daily covariance (Equity, Rates, Credit)."""
        n = len(self.assets)
        # Factors: [EquityMarket, InterestRateChange, CreditSpread]
        loadings = np.zeros((n, 3), dtype=float)
        idio_vol_annual = np.zeros(n, dtype=float)

        for i, a in enumerate(self.assets):
            if a.asset_class == AssetClass.EQUITY:
                beta_eq = 1.15 if a.credit_rating <= CreditRating.BBB else 0.95
                loadings[i] = [beta_eq * 0.16, -0.02, -0.03]
                idio_vol_annual[i] = 0.08
            elif a.asset_class == AssetClass.GOV_BOND:
                loadings[i] = [-0.01, -0.011 * a.duration_years, 0.0]
                idio_vol_annual[i] = 0.012
            elif a.asset_class == AssetClass.CORP_BOND:
                spread_sens = 0.018 if a.credit_rating <= CreditRating.BB else 0.008
                loadings[i] = [0.02, -0.009 * a.duration_years, -spread_sens]
                idio_vol_annual[i] = 0.022 if a.credit_rating <= CreditRating.BB else 0.014
            else:  # T-Bill
                loadings[i] = [0.0, -0.001 * a.duration_years, 0.0]
                idio_vol_annual[i] = 0.002

        factor_cov_annual = np.array(
            [
                [1.00, -0.15, 0.45],
                [-0.15, 1.00, -0.20],
                [0.45, -0.20, 1.00],
            ],
            dtype=float,
        )
        cov_annual = loadings @ factor_cov_annual @ loadings.T + np.diag(idio_vol_annual**2)
        return cov_annual / 252.0

    def _regime_schedule(self) -> list[MarketRegime]:
        regimes: list[MarketRegime] = []
        cur = MarketRegime.NORMAL
        for d in range(self.num_days):
            if self.scenario == "stress_crisis":
                if 110 <= d < 165:
                    cur = MarketRegime.STRESS_CRISIS
                elif 165 <= d < 200:
                    cur = MarketRegime.ILLIQUIDITY_SHOCK
                elif 310 <= d < 355:
                    cur = MarketRegime.ELEVATED_VOL
                else:
                    cur = MarketRegime.NORMAL
            elif self.scenario == "rate_hike":
                if 80 <= d < 210:
                    cur = MarketRegime.ELEVATED_VOL
                elif 210 <= d < 245:
                    cur = MarketRegime.STRESS_CRISIS
                else:
                    cur = MarketRegime.NORMAL
            else:
                # Markov switching baseline
                r = float(self.rng.random())
                if cur == MarketRegime.NORMAL:
                    if r < 0.012:
                        cur = MarketRegime.ELEVATED_VOL
                    elif r < 0.016:
                        cur = MarketRegime.STRESS_CRISIS
                elif cur == MarketRegime.ELEVATED_VOL:
                    if r < 0.06:
                        cur = MarketRegime.NORMAL
                    elif r < 0.08:
                        cur = MarketRegime.STRESS_CRISIS
                elif cur == MarketRegime.STRESS_CRISIS:
                    if r < 0.05:
                        cur = MarketRegime.ILLIQUIDITY_SHOCK
                    elif r < 0.11:
                        cur = MarketRegime.ELEVATED_VOL
                else:
                    if r < 0.12:
                        cur = MarketRegime.ELEVATED_VOL
            regimes.append(cur)
        return regimes

    def generate_snapshots(self) -> list[MarketSnapshot]:
        """Simulate causal daily MarketSnapshots across the full horizon."""
        n = len(self.assets)
        cov_daily = self._build_factor_covariance()
        chol = np.linalg.cholesky(cov_daily + np.eye(n) * 1e-10)
        regimes = self._regime_schedule()

        prices = np.array([a.initial_price for a in self.assets], dtype=float)
        ratings = {a.asset_id: a.credit_rating for a in self.assets}
        base_mu_daily = np.array([a.expected_yield_annual / 252.0 for a in self.assets], dtype=float)

        start_dt = date(2025, 1, 2)
        snapshots: list[MarketSnapshot] = []

        for d in range(self.num_days):
            regime = regimes[d]
            if d > 0:
                vol_mult = {
                    MarketRegime.NORMAL: 1.0,
                    MarketRegime.ELEVATED_VOL: 1.55,
                    MarketRegime.STRESS_CRISIS: 2.35,
                    MarketRegime.ILLIQUIDITY_SHOCK: 1.85,
                }[regime]
                # Student-t(df=6) innovations for realistic fat tails
                z_norm = self.rng.standard_normal(n)
                chi = self.rng.chisquare(6.0) / 6.0
                z_t = z_norm / np.sqrt(chi)
                shock = (chol @ z_t) * vol_mult

                drift = base_mu_daily.copy()
                if regime == MarketRegime.STRESS_CRISIS:
                    for i, a in enumerate(self.assets):
                        if a.asset_class == AssetClass.EQUITY:
                            drift[i] -= 0.0018
                        elif a.asset_class == AssetClass.CORP_BOND and ratings[a.asset_id] <= CreditRating.BBB:
                            drift[i] -= 0.0008
                elif self.scenario == "rate_hike" and 80 <= d < 210:
                    for i, a in enumerate(self.assets):
                        if a.asset_class in (AssetClass.GOV_BOND, AssetClass.CORP_BOND):
                            drift[i] -= 0.00025 * a.duration_years

                log_ret = drift - 0.5 * np.diag(cov_daily) * (vol_mult**2) + shock
                prices = np.maximum(1.0, prices * np.exp(log_ret))

                # Exogenous credit rating downgrade events during stress
                if self.scenario == "stress_crisis" and d == 125:
                    ratings["CORP_IND_A"] = CreditRating.BB
                if self.scenario == "stress_crisis" and d == 140:
                    ratings["CORP_FIN_BBB"] = CreditRating.BB
                if self.scenario == "baseline" and d == 260:
                    ratings["CORP_FIN_BBB"] = CreditRating.BB

            liq_mult = {
                MarketRegime.NORMAL: 1.0,
                MarketRegime.ELEVATED_VOL: 0.75,
                MarketRegime.STRESS_CRISIS: 0.50,
                MarketRegime.ILLIQUIDITY_SHOCK: 0.30,
            }[regime]
            spread_mult = {
                MarketRegime.NORMAL: 1.0,
                MarketRegime.ELEVATED_VOL: 1.5,
                MarketRegime.STRESS_CRISIS: 2.5,
                MarketRegime.ILLIQUIDITY_SHOCK: 3.5,
            }[regime]

            snap = MarketSnapshot(
                day_idx=d,
                date_str=(start_dt + timedelta(days=int(d * 7 // 5))).isoformat(),
                prices={a.asset_id: float(prices[i]) for i, a in enumerate(self.assets)},
                ratings=dict(ratings),
                adv_notionals={a.asset_id: a.adv_notional * liq_mult for a in self.assets},
                spreads_bps={a.asset_id: a.bid_ask_bps * spread_mult for a in self.assets},
                risk_free_rate=0.064 + (0.02 if self.scenario == "rate_hike" and d >= 80 else 0.0),
                regime=regime,
            )
            snapshots.append(snap)
        return snapshots

    def generate_cash_flows(
        self,
        accounts: list[AccountState],
        snapshots: list[MarketSnapshot],
    ) -> dict[int, list[CashFlowEvent]]:
        """Generate dynamic client contributions and unexpected liquidity redemptions."""
        events: dict[int, list[CashFlowEvent]] = {}
        for d in range(1, self.num_days):
            regime = snapshots[d].regime
            redemption_prob = 0.025 if regime in (MarketRegime.STRESS_CRISIS, MarketRegime.ILLIQUIDITY_SHOCK) else 0.008
            deposit_prob = 0.015
            day_events: list[CashFlowEvent] = []
            for acc in accounts:
                r = float(self.rng.random())
                base_aum = acc.cash
                if r < deposit_prob:
                    amt = float(np.round(base_aum * self.rng.uniform(0.02, 0.06), 2))
                    if amt > 500.0:
                        day_events.append(CashFlowEvent(d, acc.account_id, amt))
                elif r < deposit_prob + redemption_prob:
                    # Redemption bounded to realistic 3% - 7% of initial cash scale
                    amt = -float(np.round(base_aum * self.rng.uniform(0.03, 0.07), 2))
                    if amt < -500.0:
                        day_events.append(CashFlowEvent(d, acc.account_id, amt))
            if day_events:
                events[d] = day_events
        return events
