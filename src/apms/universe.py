"""Dynamic asset universe and 50-account client mandate factory."""

from __future__ import annotations

import json
from pathlib import Path
import numpy as np

from .models import (
    AccountState,
    Asset,
    AssetClass,
    ClientMandate,
    CreditRating,
    LiquidityTier,
    MandateType,
    RiskTier,
    Sector,
)


def build_default_universe() -> list[Asset]:
    """Construct a multi-asset universe spanning equities, sovereigns, corporate debt, and T-bills."""
    return [
        # Sovereign T-Bills & Short-Term Liquidity (T0_INSTANT)
        Asset("TBILL_91D", "TB91", "91-Day Sovereign T-Bill", "ISS_SOV_IN", AssetClass.TREASURY_BILL, Sector.SOVEREIGN, CreditRating.AAA, 0.25, LiquidityTier.T0_INSTANT, 1.5e8, 2.0, 0.064, False, False, 100.0),
        Asset("TBILL_364D", "TB364", "364-Day Sovereign T-Bill", "ISS_SOV_IN", AssetClass.TREASURY_BILL, Sector.SOVEREIGN, CreditRating.AAA, 0.95, LiquidityTier.T0_INSTANT, 1.2e8, 3.0, 0.066, False, False, 100.0),
        # Sovereign / Government Bonds (T1_HIGH)
        Asset("GSEC_5Y", "GSEC5", "5Y Government Security", "ISS_SOV_IN", AssetClass.GOV_BOND, Sector.SOVEREIGN, CreditRating.AAA, 4.3, LiquidityTier.T1_HIGH, 9.0e7, 4.0, 0.069, False, False, 100.0),
        Asset("GSEC_10Y", "GSEC10", "10Y Benchmark G-Sec", "ISS_SOV_IN", AssetClass.GOV_BOND, Sector.SOVEREIGN, CreditRating.AAA, 7.6, LiquidityTier.T1_HIGH, 1.1e8, 5.0, 0.071, False, False, 100.0),
        Asset("GSEC_20Y", "GSEC20", "20Y Long Duration G-Sec", "ISS_SOV_IN", AssetClass.GOV_BOND, Sector.SOVEREIGN, CreditRating.AAA, 12.4, LiquidityTier.T1_HIGH, 4.5e7, 8.0, 0.073, False, False, 100.0),
        # High-Grade Corporate Bonds (T1_HIGH / T2_MODERATE)
        Asset("CORP_FIN_AAA", "HDFCB_AAA", "Prime Bank Senior Bond AAA", "ISS_FIN_A", AssetClass.CORP_BOND, Sector.FINANCIALS, CreditRating.AAA, 3.2, LiquidityTier.T1_HIGH, 3.0e7, 10.0, 0.078, False, False, 100.0),
        Asset("CORP_UTIL_AA", "GRID_AA", "National Power Grid AA Bond", "ISS_UTIL_A", AssetClass.CORP_BOND, Sector.UTILITIES, CreditRating.AA, 4.8, LiquidityTier.T2_MODERATE, 1.8e7, 16.0, 0.083, False, False, 100.0),
        Asset("CORP_TECH_AA", "INFY_AA", "Enterprise Tech Debenture AA", "ISS_TECH_A", AssetClass.CORP_BOND, Sector.TECHNOLOGY, CreditRating.AA, 2.9, LiquidityTier.T2_MODERATE, 1.6e7, 15.0, 0.081, False, False, 100.0),
        Asset("CORP_IND_A", "LNT_A", "Infrastructure Corp Bond A", "ISS_IND_A", AssetClass.CORP_BOND, Sector.INDUSTRIALS, CreditRating.A, 5.5, LiquidityTier.T2_MODERATE, 1.1e7, 24.0, 0.091, False, False, 100.0),
        Asset("CORP_FIN_BBB", "NBFC_BBB", "Mid-Tier NBFC Bond BBB", "ISS_FIN_B", AssetClass.CORP_BOND, Sector.FINANCIALS, CreditRating.BBB, 3.8, LiquidityTier.T2_MODERATE, 7.5e6, 35.0, 0.104, False, False, 100.0),
        # High-Yield / Accredited / ESG-Sensitive Credit (T3_ILLIQUID)
        Asset("CORP_HY_BB", "HY_ENERGY_BB", "High-Yield Energy Debt BB", "ISS_ENG_B", AssetClass.CORP_BOND, Sector.ENERGY, CreditRating.BB, 4.1, LiquidityTier.T3_ILLIQUID, 3.2e6, 65.0, 0.128, True, True, 100.0),
        Asset("CORP_HY_TOB", "TOB_DEBT_B", "Restricted Tobacco Note B", "ISS_TOB_A", AssetClass.CORP_BOND, Sector.TOBACCO_DEFENSE, CreditRating.B, 2.6, LiquidityTier.T3_ILLIQUID, 2.0e6, 80.0, 0.145, True, True, 100.0),
        # Equities / ETFs (T1_HIGH / T2_MODERATE)
        Asset("EQ_FIN_LC", "FIN_ETF", "Large-Cap Financials ETF", "ISS_FIN_A", AssetClass.EQUITY, Sector.FINANCIALS, CreditRating.AA, 0.0, LiquidityTier.T1_HIGH, 8.5e7, 6.0, 0.125, False, False, 150.0),
        Asset("EQ_TECH_LC", "TECH_IDX", "Core Technology Leaders", "ISS_TECH_A", AssetClass.EQUITY, Sector.TECHNOLOGY, CreditRating.AA, 0.0, LiquidityTier.T1_HIGH, 9.5e7, 6.0, 0.142, False, False, 220.0),
        Asset("EQ_HLTH_LC", "HLTH_ETF", "Healthcare & Pharma Index", "ISS_HLTH_A", AssetClass.EQUITY, Sector.HEALTHCARE, CreditRating.A, 0.0, LiquidityTier.T1_HIGH, 5.2e7, 8.0, 0.118, False, False, 180.0),
        Asset("EQ_IND_MC", "IND_ALPHA", "Industrial Growth Basket", "ISS_IND_A", AssetClass.EQUITY, Sector.INDUSTRIALS, CreditRating.A, 0.0, LiquidityTier.T2_MODERATE, 3.8e7, 12.0, 0.135, False, False, 130.0),
        Asset("EQ_ENG_MC", "ENG_CYCL", "Traditional Energy Producers", "ISS_ENG_B", AssetClass.EQUITY, Sector.ENERGY, CreditRating.BBB, 0.0, LiquidityTier.T2_MODERATE, 4.1e7, 12.0, 0.130, True, False, 110.0),
        Asset("EQ_DEF_SPEC", "DEF_SPEC", "Defense & Tobacco Alpha", "ISS_TOB_A", AssetClass.EQUITY, Sector.TOBACCO_DEFENSE, CreditRating.BBB, 0.0, LiquidityTier.T2_MODERATE, 1.5e7, 18.0, 0.155, True, True, 95.0),
    ]


def _mandate_template(
    idx: int,
    mandate_type: MandateType,
    rng: np.random.Generator,
) -> ClientMandate:
    account_id = f"ACC_{idx:03d}"
    client_name = f"Client_{idx:03d}_{mandate_type.value[:6]}"

    esg_excluded = bool(rng.random() < 0.45)
    excluded_sectors_list = [Sector.TOBACCO_DEFENSE] if esg_excluded or rng.random() < 0.5 else []
    if rng.random() < 0.20:
        excluded_sectors_list.append(Sector.ENERGY)
    excluded_sectors = frozenset(excluded_sectors_list)

    if mandate_type == MandateType.CAPITAL_PRESERVATION:
        return ClientMandate(
            account_id=account_id,
            client_name=client_name,
            mandate_type=mandate_type,
            risk_tier=RiskTier.CONSERVATIVE,
            horizon_years=float(rng.uniform(1.5, 3.0)),
            accredited_investor=False,
            allowed_asset_classes=frozenset({AssetClass.TREASURY_BILL, AssetClass.GOV_BOND}),
            excluded_sectors=excluded_sectors,
            exclude_esg_restricted=True,
            min_credit_rating=CreditRating.AA,
            max_single_asset_weight=0.40,
            max_single_issuer_weight=0.80,  # Sovereign issuers shared across T-Bills & G-Secs
            asset_class_bounds={
                AssetClass.TREASURY_BILL: (0.35, 0.90),
                AssetClass.GOV_BOND: (0.05, 0.55),
                AssetClass.CORP_BOND: (0.0, 0.0),
                AssetClass.EQUITY: (0.0, 0.0),
            },
            max_annual_volatility=0.045,
            max_var_95_daily=0.008,
            min_duration=0.25,
            max_duration=4.5,
            min_liquid_cash_buffer=0.08,
            max_daily_turnover=0.20,
        )

    if mandate_type == MandateType.LIQUIDITY_TREASURY:
        return ClientMandate(
            account_id=account_id,
            client_name=client_name,
            mandate_type=mandate_type,
            risk_tier=RiskTier.CONSERVATIVE,
            horizon_years=float(rng.uniform(0.5, 2.0)),
            accredited_investor=bool(rng.random() < 0.5),
            allowed_asset_classes=frozenset({AssetClass.TREASURY_BILL, AssetClass.GOV_BOND, AssetClass.CORP_BOND}),
            excluded_sectors=excluded_sectors,
            exclude_esg_restricted=True,
            min_credit_rating=CreditRating.AA,
            max_single_asset_weight=0.45,
            max_single_issuer_weight=0.75,
            asset_class_bounds={
                AssetClass.TREASURY_BILL: (0.45, 0.92),
                AssetClass.GOV_BOND: (0.0, 0.35),
                AssetClass.CORP_BOND: (0.0, 0.25),
                AssetClass.EQUITY: (0.0, 0.0),
            },
            max_annual_volatility=0.035,
            max_var_95_daily=0.006,
            min_duration=0.10,
            max_duration=2.5,
            min_liquid_cash_buffer=0.10,
            max_daily_turnover=0.25,
        )

    if mandate_type == MandateType.CONSERVATIVE_INCOME:
        return ClientMandate(
            account_id=account_id,
            client_name=client_name,
            mandate_type=mandate_type,
            risk_tier=RiskTier.CONSERVATIVE,
            horizon_years=float(rng.uniform(2.0, 5.0)),
            accredited_investor=bool(rng.random() < 0.35),
            allowed_asset_classes=frozenset({AssetClass.TREASURY_BILL, AssetClass.GOV_BOND, AssetClass.CORP_BOND, AssetClass.EQUITY}),
            excluded_sectors=excluded_sectors,
            exclude_esg_restricted=esg_excluded,
            min_credit_rating=CreditRating.A,
            max_single_asset_weight=0.25,
            max_single_issuer_weight=0.45,
            asset_class_bounds={
                AssetClass.TREASURY_BILL: (0.10, 0.50),
                AssetClass.GOV_BOND: (0.15, 0.50),
                AssetClass.CORP_BOND: (0.15, 0.50),
                AssetClass.EQUITY: (0.0, 0.20),
            },
            max_annual_volatility=0.075,
            max_var_95_daily=0.012,
            min_duration=1.0,
            max_duration=6.5,
            min_liquid_cash_buffer=0.05,
            max_daily_turnover=0.18,
        )

    if mandate_type == MandateType.BALANCED_GROWTH:
        return ClientMandate(
            account_id=account_id,
            client_name=client_name,
            mandate_type=mandate_type,
            risk_tier=RiskTier.MODERATE,
            horizon_years=float(rng.uniform(4.0, 8.0)),
            accredited_investor=bool(rng.random() < 0.50),
            allowed_asset_classes=frozenset({AssetClass.TREASURY_BILL, AssetClass.GOV_BOND, AssetClass.CORP_BOND, AssetClass.EQUITY}),
            excluded_sectors=excluded_sectors,
            exclude_esg_restricted=esg_excluded,
            min_credit_rating=CreditRating.BBB,
            max_single_asset_weight=0.25,
            max_single_issuer_weight=0.40,
            asset_class_bounds={
                AssetClass.TREASURY_BILL: (0.05, 0.35),
                AssetClass.GOV_BOND: (0.10, 0.40),
                AssetClass.CORP_BOND: (0.10, 0.40),
                AssetClass.EQUITY: (0.20, 0.55),
            },
            max_annual_volatility=0.130,
            max_var_95_daily=0.020,
            min_duration=0.5,
            max_duration=6.0,
            min_liquid_cash_buffer=0.04,
            max_daily_turnover=0.20,
        )

    if mandate_type == MandateType.HNI_CUSTOM:
        return ClientMandate(
            account_id=account_id,
            client_name=client_name,
            mandate_type=mandate_type,
            risk_tier=RiskTier.GROWTH,
            horizon_years=float(rng.uniform(5.0, 10.0)),
            accredited_investor=True,
            allowed_asset_classes=frozenset({AssetClass.TREASURY_BILL, AssetClass.GOV_BOND, AssetClass.CORP_BOND, AssetClass.EQUITY}),
            excluded_sectors=excluded_sectors,
            exclude_esg_restricted=esg_excluded,
            min_credit_rating=CreditRating.BBB,
            max_single_asset_weight=0.25,
            max_single_issuer_weight=0.38,
            asset_class_bounds={
                AssetClass.TREASURY_BILL: (0.03, 0.30),
                AssetClass.GOV_BOND: (0.05, 0.35),
                AssetClass.CORP_BOND: (0.10, 0.45),
                AssetClass.EQUITY: (0.25, 0.65),
            },
            max_annual_volatility=0.160,
            max_var_95_daily=0.025,
            min_duration=0.25,
            max_duration=6.0,
            min_liquid_cash_buffer=0.03,
            max_daily_turnover=0.22,
        )

    # AGGRESSIVE_ALPHA
    return ClientMandate(
        account_id=account_id,
        client_name=client_name,
        mandate_type=MandateType.AGGRESSIVE_ALPHA,
        risk_tier=RiskTier.AGGRESSIVE,
        horizon_years=float(rng.uniform(7.0, 15.0)),
        accredited_investor=True,
        allowed_asset_classes=frozenset({AssetClass.TREASURY_BILL, AssetClass.GOV_BOND, AssetClass.CORP_BOND, AssetClass.EQUITY}),
        excluded_sectors=excluded_sectors,
        exclude_esg_restricted=esg_excluded,
        min_credit_rating=CreditRating.BB,
        max_single_asset_weight=0.28,
        max_single_issuer_weight=0.40,
        asset_class_bounds={
            AssetClass.TREASURY_BILL: (0.02, 0.30),
            AssetClass.GOV_BOND: (0.0, 0.25),
            AssetClass.CORP_BOND: (0.05, 0.40),
            AssetClass.EQUITY: (0.35, 0.80),
        },
        max_annual_volatility=0.220,
        max_var_95_daily=0.035,
        min_duration=0.0,
        max_duration=5.0,
        min_liquid_cash_buffer=0.02,
        max_daily_turnover=0.25,
    )


def generate_client_accounts(num_accounts: int = 50, seed: int = 42) -> list[AccountState]:
    """Create `num_accounts` heterogeneous client accounts with distinct mandates and AUM."""
    rng = np.random.default_rng(seed)
    mandate_cycle = [
        MandateType.CAPITAL_PRESERVATION,
        MandateType.LIQUIDITY_TREASURY,
        MandateType.CONSERVATIVE_INCOME,
        MandateType.BALANCED_GROWTH,
        MandateType.HNI_CUSTOM,
        MandateType.AGGRESSIVE_ALPHA,
    ]
    accounts: list[AccountState] = []
    for idx in range(1, num_accounts + 1):
        mtype = mandate_cycle[(idx - 1) % len(mandate_cycle)]
        mandate = _mandate_template(idx, mtype, rng)
        # Log-normal initial AUM spanning $150k retail to $12M institutional/HNI
        initial_cash = float(np.round(rng.lognormal(mean=13.5, sigma=0.9), 2))
        initial_cash = max(150_000.0, min(15_000_000.0, initial_cash))
        accounts.append(AccountState(account_id=mandate.account_id, mandate=mandate, cash=initial_cash))
    return accounts


def load_universe_from_json(path: str | Path) -> list[Asset]:
    """Load an external asset universe definition for out-of-sample evaluation."""
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    assets: list[Asset] = []
    for row in raw:
        assets.append(
            Asset(
                asset_id=row["asset_id"],
                symbol=row["symbol"],
                name=row["name"],
                issuer_id=row["issuer_id"],
                asset_class=AssetClass(row["asset_class"]),
                sector=Sector(row["sector"]),
                credit_rating=CreditRating[row["credit_rating"]],
                duration_years=float(row["duration_years"]),
                liquidity_tier=LiquidityTier(row["liquidity_tier"]),
                adv_notional=float(row["adv_notional"]),
                bid_ask_bps=float(row["bid_ask_bps"]),
                expected_yield_annual=float(row["expected_yield_annual"]),
                is_esg_restricted=bool(row.get("is_esg_restricted", False)),
                requires_accredited=bool(row.get("requires_accredited", False)),
                initial_price=float(row.get("initial_price", 100.0)),
            )
        )
    return assets
