**Submission Header:** Problem 5 – Autonomous Portfolio Management System  
**Candidate Name:** Anshul Rastogi  
**Institution & Roll Identifier:** VIT Bhopal University | 23BEY10069  
**GitHub Repository Link:** https://github.com/Anshrstg43/yubi-challenge-5  
**Target Commit Hash:** f588228358dee640630d16ef0071e07d02f2aa1b  

---

### 1. Problem Definition
Autonomous wealth management requires continuously rebalancing heterogeneous client portfolios across equities, sovereign bonds, corporate debt, and T-bills over multi-year market cycles while guaranteeing **zero compliance breaches** and **zero unsuitable trades** under volatile regimes, rating migrations, client cash flows, and faulty or adversarial trade proposals.

### 2. Solution Approach with Use Case
**Use Case:** Yubi Wealth manages 50 distinct mandates (`CAPITAL_PRESERVATION`, `LIQUIDITY_TREASURY`, `CONSERVATIVE_INCOME`, `BALANCED_GROWTH`, `HNI_CUSTOM`, `AGGRESSIVE_ALPHA`) over 504 trading days (~2 years).
1. **Market Ingestion:** `MarketRegimeAgent` updates causal covariance and return estimates on day $t$ without lookahead.
2. **Proposal Generation:** `PortfolioStrategistAgent` triggers rebalancing only when drift ($\ge 4.5\%$), cash buffer, inflows/redemptions, or passive boundary breaches fire.
3. **Zero-Bypass Compliance Shield:** `SuitabilityAndRiskAgent` filters unsuitable buys, scales risk-increasing orders into the feasible polytope, and appends SHA-256 hash-chained audit events.
4. **Atomic Settlement:** `ExecutionLedgerAgent` executes SELLs before BUYs with square-root slippage, ADV caps, and order-ID idempotency.

**Decision Trade-Off:** Decoupling proposal generation from deterministic pre-trade verification prevents optimizer approximations or rogue agents from ever reaching execution.

### 3. User Interface Design
- **CLI Telemetry (`src/apms/cli.py`):** Prints per-run AUM, TWR, Sharpe/Sortino, max drawdown, shield interceptions, breach counts, audit-chain status, and latency percentiles.
- **Offline HTML Dashboard (`outputs/dashboard.html`):** Standalone SVG telemetry showing aggregate AUM across stress regimes, 50-account realized volatility vs. mandate caps, mandate cohort tables, and intercepted trade logs.

### 4. System Architecture & Technical Approach
- **Causal Risk Model (`MarketRegimeAgent`):** Computes daily EWMA covariance ($\lambda=0.94$) blended with a structured prior (shrinkage $\alpha \ge 0.25$) and eigenvalue clipping ($\ge 10^{-9}$) for strict positive definiteness.
- **Optimization (`PortfolioStrategistAgent`):** Solves $\max_w \mu^\top w - \frac{\gamma}{2} w^\top \Sigma w - c_{\text{tc}} \|w - w_{\text{curr}}\|_1$ via projected gradient ascent onto mandate bounds, single-asset/corporate-issuer caps, duration limits, and ex-ante volatility/95% VaR ceilings.
- **Compliance & Ledger (`SuitabilityAndRiskAgent`, `ExecutionLedgerAgent`):** Enforces ordinal `CreditRating` floors, sector/ESG/accreditation exclusions, binary-search joint scaling, and double-entry conservation ($\text{NAV} = \text{Cash} + \sum q_i p_i$).

### 5. Invariants, Concurrency & Edge Conditions
- **Non-Negotiable Invariants:** `unsuitable_trades_executed == 0`, `active_compliance_breaches == 0`, `eod_stalled_breaches == 0`, `cash >= 0`, `qty >= 0`, `audit_chain_verified == True`, and `seen_order_ids` idempotency.
- **Targeted Edge Cases:** Verified via `pytest` + `hypothesis` fuzzing (`tests/`): mid-horizon credit downgrades (`A` $\to$ `BB`) forcing immediate exits, redemptions exceeding cash freezing BUYs and liquidating pro-rata, replay order-ID attacks, `NaN`/`Inf` quantities, and out-of-sample external JSON universes.

### 6. Empirical Benchmarks & Performance Metrics
**Environment:** Apple M1, 8 GB RAM, macOS, Python 3.14.3, `numpy==2.4.2`, `pytest==9.0.2`, `hypothesis==6.130.5`.  
**Baseline Data:** 18-asset multi-class universe; Student-$t$ ($\text{df}=6$) regime-switching simulator with 10% ADV participation cap and 50 heterogeneous accounts over 504 days (`$67.93M` initial AUM).

- **`stress_crisis` + Adversarial (`make run`):** Final AUM `$74.55M`, Mean 2Y TWR `11.60%`, Worst Max Drawdown `-17.35%`, `35,281` proposals reviewed (`29,995` approved, `764` modified, `4,522` rejected across `5,018` adversarial injections), `0` unsuitable trades, `0` active breaches, `0` stalled EOD breaches, ledger error `0.000e+00`, wall time `11.40 s` (`p50=0.061 ms`, `p95=1.235 ms`, `p99=1.343 ms`).
- **Cohort Vol vs. Cap:** `LIQUIDITY_TREASURY` `2.66% / 3.50%`, `CAPITAL_PRESERVATION` `3.21% / 4.50%`, `CONSERVATIVE_INCOME` `5.14% / 7.50%`, `BALANCED_GROWTH` `8.07% / 13.00%`, `HNI_CUSTOM` `9.46% / 16.00%`, `AGGRESSIVE_ALPHA` `10.80% / 22.00%`.

### 7. Trade-Off Analysis & Scalability Limits
- **Trade-Off:** Iterative alternating projection + 14-step binary-search shield scaling achieves sub-millisecond tail latency (`1.34 ms` p99) without external QP solver binaries, trading exact KKT optimality for bounded deterministic runtime.
- **10× Bottleneck & Remediation:** At 500 accounts × 5,040 days, sequential Python per-account loops become CPU-bound (~110 s). Remediation: shard independent `AccountState` partitions across worker processes by `account_id`, vectorize batch matrix-vector products (`cov @ W`), and stream audit events asynchronously.

### 8. AI Assistance Audit Log (Mandatory)
- **Tools Used:** Antigravity AI engineering assistant (Gemini 4 Hydrogen).
- **Diagnosed Flaws & Fixes:**
  1. *Audit Hash `NaN` Mismatch:* Initial code formatted raw `NaN` into the SHA-256 payload before clamping `original_qty` to `-1.0` on `ComplianceAuditEvent`, breaking `verify_audit_chain()`. Fixed by canonicalizing `clean_orig` prior to hashing.
  2. *Redemption Concentration Drift:* Initial redemption logic sold only `TBILL_91D`, shrinking post-redemption NAV and pushing remaining `CORP_BOND`/`EQUITY` weights over mandate caps (`15` breaches). Fixed by implementing pro-rata liquidation across all holdings in `PortfolioStrategistAgent` and scoping `max_single_issuer_weight` to non-sovereign issuers.
