"""Core domain models, mandate schemas, and immutable event structures."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum, IntEnum


class AssetClass(str, Enum):
    EQUITY = "EQUITY"
    GOV_BOND = "GOV_BOND"
    CORP_BOND = "CORP_BOND"
    TREASURY_BILL = "TREASURY_BILL"


class CreditRating(IntEnum):
    """Ordinal credit rating scale where higher values denote stronger credit."""

    D = 0
    B = 1
    BB = 2
    BBB = 3
    A = 4
    AA = 5
    AAA = 6


class Sector(str, Enum):
    SOVEREIGN = "SOVEREIGN"
    FINANCIALS = "FINANCIALS"
    TECHNOLOGY = "TECHNOLOGY"
    HEALTHCARE = "HEALTHCARE"
    ENERGY = "ENERGY"
    INDUSTRIALS = "INDUSTRIALS"
    UTILITIES = "UTILITIES"
    TOBACCO_DEFENSE = "TOBACCO_DEFENSE"


class LiquidityTier(str, Enum):
    T0_INSTANT = "T0_INSTANT"
    T1_HIGH = "T1_HIGH"
    T2_MODERATE = "T2_MODERATE"
    T3_ILLIQUID = "T3_ILLIQUID"


class RiskTier(IntEnum):
    CONSERVATIVE = 1
    MODERATE = 2
    GROWTH = 3
    AGGRESSIVE = 4


class MandateType(str, Enum):
    CAPITAL_PRESERVATION = "CAPITAL_PRESERVATION"
    CONSERVATIVE_INCOME = "CONSERVATIVE_INCOME"
    BALANCED_GROWTH = "BALANCED_GROWTH"
    AGGRESSIVE_ALPHA = "AGGRESSIVE_ALPHA"
    LIQUIDITY_TREASURY = "LIQUIDITY_TREASURY"
    HNI_CUSTOM = "HNI_CUSTOM"


class MarketRegime(str, Enum):
    NORMAL = "NORMAL"
    ELEVATED_VOL = "ELEVATED_VOL"
    STRESS_CRISIS = "STRESS_CRISIS"
    ILLIQUIDITY_SHOCK = "ILLIQUIDITY_SHOCK"


class TradeSide(str, Enum):
    BUY = "BUY"
    SELL = "SELL"


class ComplianceDecision(str, Enum):
    APPROVED = "APPROVED"
    MODIFIED = "MODIFIED"
    REJECTED = "REJECTED"


@dataclass(frozen=True)
class Asset:
    asset_id: str
    symbol: str
    name: str
    issuer_id: str
    asset_class: AssetClass
    sector: Sector
    credit_rating: CreditRating
    duration_years: float
    liquidity_tier: LiquidityTier
    adv_notional: float
    bid_ask_bps: float
    expected_yield_annual: float
    is_esg_restricted: bool = False
    requires_accredited: bool = False
    initial_price: float = 100.0


@dataclass(frozen=True)
class ClientMandate:
    account_id: str
    client_name: str
    mandate_type: MandateType
    risk_tier: RiskTier
    horizon_years: float
    accredited_investor: bool
    allowed_asset_classes: frozenset[AssetClass]
    excluded_sectors: frozenset[Sector]
    exclude_esg_restricted: bool
    min_credit_rating: CreditRating
    max_single_asset_weight: float
    max_single_issuer_weight: float
    asset_class_bounds: dict[AssetClass, tuple[float, float]]
    max_annual_volatility: float
    max_var_95_daily: float
    min_duration: float
    max_duration: float
    min_liquid_cash_buffer: float
    max_daily_turnover: float
    min_trade_notional: float = 250.0
    rebalance_drift_threshold: float = 0.045


@dataclass(frozen=True)
class MarketSnapshot:
    day_idx: int
    date_str: str
    prices: dict[str, float]
    ratings: dict[str, CreditRating]
    adv_notionals: dict[str, float]
    spreads_bps: dict[str, float]
    risk_free_rate: float
    regime: MarketRegime


@dataclass(frozen=True)
class CashFlowEvent:
    day_idx: int
    account_id: str
    amount: float  # positive = inflow, negative = redemption


@dataclass
class AccountState:
    account_id: str
    mandate: ClientMandate
    cash: float
    holdings: dict[str, float] = field(default_factory=dict)
    reserved_cash: float = 0.0
    last_rebalance_day: int = -10
    cumulative_inflows: float = 0.0
    cumulative_fees: float = 0.0
    cumulative_slippage: float = 0.0
    nav_history: list[float] = field(default_factory=list)
    turnover_history: list[float] = field(default_factory=list)

    def nav(self, prices: dict[str, float]) -> float:
        holdings_val = sum(qty * prices[aid] for aid, qty in self.holdings.items() if qty > 0.0)
        return self.cash + holdings_val

    def weights(self, prices: dict[str, float]) -> dict[str, float]:
        total = self.nav(prices)
        if total <= 0.0:
            return {}
        return {
            aid: (qty * prices[aid]) / total
            for aid, qty in self.holdings.items()
            if qty > 0.0
        }


@dataclass(frozen=True)
class TradeIntent:
    order_id: str
    account_id: str
    asset_id: str
    side: TradeSide
    quantity: float
    limit_price: float
    rationale: str
    proposed_by: str


@dataclass(frozen=True)
class ComplianceAuditEvent:
    day_idx: int
    account_id: str
    order_id: str
    asset_id: str
    decision: ComplianceDecision
    rule_codes: tuple[str, ...]
    original_qty: float
    approved_qty: float
    detail: str
    prev_hash: str
    event_hash: str


@dataclass(frozen=True)
class ExecutionFill:
    order_id: str
    day_idx: int
    account_id: str
    asset_id: str
    side: TradeSide
    filled_qty: float
    exec_price: float
    gross_notional: float
    fee: float
    slippage_cost: float
    net_cash_delta: float
