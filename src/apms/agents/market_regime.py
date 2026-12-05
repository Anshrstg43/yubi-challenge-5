"""Market & Regime Intelligence Agent with causal EWMA + shrinkage covariance estimation."""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np

from ..models import Asset, AssetClass, MarketRegime, MarketSnapshot


@dataclass(frozen=True)
class MarketStateEstimate:
    day_idx: int
    asset_ids: tuple[str, ...]
    mu_annual: np.ndarray
    cov_annual: np.ndarray
    vols_annual: np.ndarray
    regime: MarketRegime


class MarketRegimeAgent:
    """Strictly causal market estimator using EWMA covariance with diagonal/constant-correlation shrinkage."""

    def __init__(
        self,
        assets: list[Asset],
        ewma_lambda: float = 0.94,
        shrinkage: float = 0.25,
    ) -> None:
        self.assets = assets
        self.asset_ids = tuple(a.asset_id for a in assets)
        self.idx_map = {aid: i for i, aid in enumerate(self.asset_ids)}
        self.ewma_lambda = ewma_lambda
        self.shrinkage = shrinkage

        n = len(assets)
        self._last_prices: np.ndarray | None = None
        self._ewma_mean_daily = np.array([a.expected_yield_annual / 252.0 for a in assets], dtype=float)
        self._prior_cov_daily = self._build_prior_cov_daily()
        self._ewma_cov_daily = self._prior_cov_daily.copy()
        self._n_obs = 0

        # Ensure positive definiteness on prior
        self._prior_cov_daily = self._make_psd(self._prior_cov_daily)
        if n > 0:
            self._ewma_cov_daily = self._prior_cov_daily.copy()

    def _build_prior_cov_daily(self) -> np.ndarray:
        n = len(self.assets)
        vols = np.zeros(n, dtype=float)
        for i, a in enumerate(self.assets):
            if a.asset_class == AssetClass.TREASURY_BILL:
                vols[i] = 0.006
            elif a.asset_class == AssetClass.GOV_BOND:
                vols[i] = 0.030 + 0.003 * a.duration_years
            elif a.asset_class == AssetClass.CORP_BOND:
                vols[i] = 0.035 + 0.004 * a.duration_years + (0.04 if a.credit_rating <= 2 else 0.0)
            else:
                vols[i] = 0.175
        corr = np.eye(n, dtype=float)
        for i in range(n):
            for j in range(i + 1, n):
                ai, aj = self.assets[i], self.assets[j]
                if ai.asset_class == aj.asset_class:
                    rho = 0.55 if ai.asset_class == AssetClass.EQUITY else 0.45
                elif {ai.asset_class, aj.asset_class} <= {AssetClass.GOV_BOND, AssetClass.CORP_BOND}:
                    rho = 0.35
                elif AssetClass.TREASURY_BILL in (ai.asset_class, aj.asset_class):
                    rho = 0.05
                else:
                    rho = 0.10
                corr[i, j] = corr[j, i] = rho
        cov_annual = np.outer(vols, vols) * corr
        return cov_annual / 252.0

    @staticmethod
    def _make_psd(mat: np.ndarray, floor: float = 1e-8) -> np.ndarray:
        sym = 0.5 * (mat + mat.T)
        eigvals, eigvecs = np.linalg.eigh(sym)
        eigvals = np.maximum(eigvals, floor)
        return (eigvecs * eigvals) @ eigvecs.T

    def update(self, snapshot: MarketSnapshot) -> MarketStateEstimate:
        """Observe causal snapshot `t` and update covariance & expected return estimates."""
        cur_prices = np.array([snapshot.prices[aid] for aid in self.asset_ids], dtype=float)
        if self._last_prices is not None:
            ret = np.log(np.maximum(cur_prices, 1e-9) / np.maximum(self._last_prices, 1e-9))
            self._n_obs += 1
            lam = self.ewma_lambda
            diff = ret - self._ewma_mean_daily
            self._ewma_mean_daily = lam * self._ewma_mean_daily + (1.0 - lam) * ret
            self._ewma_cov_daily = lam * self._ewma_cov_daily + (1.0 - lam) * np.outer(diff, diff)
        self._last_prices = cur_prices

        # Blend sample EWMA with structured prior (shrinkage stabilizes early days & collinear shocks)
        alpha = self.shrinkage if self._n_obs >= 20 else max(self.shrinkage, 0.70 - 0.025 * self._n_obs)
        blended_daily = (1.0 - alpha) * self._ewma_cov_daily + alpha * self._prior_cov_daily
        blended_daily = self._make_psd(blended_daily, floor=1e-9)
        cov_annual = blended_daily * 252.0

        # Regime-conditioned expected returns (shrunk toward structural carry/yield)
        structural_mu = np.array([a.expected_yield_annual for a in self.assets], dtype=float)
        ewma_mu_annual = np.clip(self._ewma_mean_daily * 252.0, -0.20, 0.30)
        mu_annual = 0.75 * structural_mu + 0.25 * ewma_mu_annual

        if snapshot.regime in (MarketRegime.STRESS_CRISIS, MarketRegime.ILLIQUIDITY_SHOCK):
            for i, a in enumerate(self.assets):
                if a.asset_class == AssetClass.EQUITY:
                    mu_annual[i] -= 0.06
                elif a.asset_class == AssetClass.CORP_BOND and snapshot.ratings[a.asset_id] <= 3:
                    mu_annual[i] -= 0.03
        elif snapshot.regime == MarketRegime.ELEVATED_VOL:
            for i, a in enumerate(self.assets):
                if a.asset_class == AssetClass.EQUITY:
                    mu_annual[i] -= 0.02

        vols_annual = np.sqrt(np.maximum(np.diag(cov_annual), 1e-10))
        return MarketStateEstimate(
            day_idx=snapshot.day_idx,
            asset_ids=self.asset_ids,
            mu_annual=mu_annual,
            cov_annual=cov_annual,
            vols_annual=vols_annual,
            regime=snapshot.regime,
        )
