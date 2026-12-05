# Yubi Wealth — Autonomous Portfolio Management System (Problem 5)

An enterprise-grade, invariant-verified **multi-agent portfolio management system** managing **50 distinct client accounts** continuously across a **2-year (504 trading days)** simulated horizon with **zero compliance breaches** and **zero unsuitable trades**.

---

## Architecture & Multi-Agent Pipeline

```
MarketSnapshot (t) ──► [1. MarketRegimeAgent]
                              │  (Causal EWMA + Ledoit-Wolf shrinkage covariance,
                              │   regime-conditioned expected returns)
                              ▼
ClientMandate + State ─► [2. PortfolioStrategistAgent] (or AdversarialStrategistAgent)
                              │  (Projected-gradient utility optimization with
                              │   turnover L1 penalty & cash-flow liquidity triggers)
                              ▼
TradeIntents ───────────► [3. SuitabilityAndRiskAgent (Compliance Shield)]
                              │  (Zero-bypass pre-trade suitability gate, convex
                              │   polytope scaling, SHA-256 hash-chained audit log)
                              ▼
Approved Orders ────────► [4. ExecutionLedgerAgent]
                              │  (Double-entry atomic settlement, ADV participation
                              │   caps, square-root slippage, order-id idempotency)
                              ▼
Telemetry & Verification ► [5. SupervisorCoordinator + HTML Dashboard]
```

### Core Repository Structure

```
yubi-challenge-5/
├── README.md               # Architectural flow & one-command execution
├── SUBMISSION.md           # Technical engineering write-up (<= 800 words)
├── Dockerfile              # Reproducible Python 3.14 container image
├── Makefile                # One-command build, test, and run targets
├── pyproject.toml          # Pinned project metadata
├── requirements.lock       # Exact pinned dependency lockfile
├── src/apms/
│   ├── models.py           # Domain schemas, credit ratings, mandates, events
│   ├── universe.py         # 18-asset multi-class universe & 50-account factory
│   ├── ledger.py           # Atomic double-entry settlement & conservation guard
│   ├── simulator.py        # Causal regime-switching Student-t market simulator
│   ├── coordinator.py      # Multi-agent orchestration & quantitative telemetry
│   ├── dashboard.py        # Standalone offline SVG/HTML dashboard generator
│   ├── cli.py              # CLI entrypoint
│   └── agents/
│       ├── market_regime.py      # Causal EWMA + shrinkage covariance estimator
│       ├── strategist.py         # Constrained strategist + adversarial injector
│       └── compliance_shield.py  # Hard suitability/risk shield & audit chain
└── tests/
    ├── test_invariants.py  # 50-account x 504-day invariants + Hypothesis fuzzing
    └── test_edge_cases.py  # Credit downgrades, replay attacks, OOS universe JSON
```

---

## One-Command Execution

### Option A: Local (`make`)
```bash
make setup && make run
```
If `.venv` is already initialized (or using system Python with `requirements.lock` installed):
```bash
make run
```
This runs all **50 accounts over 504 trading days** under `stress_crisis` with live `AdversarialStrategistAgent` attacks enabled, verifies all invariants, prints the quantitative report, and outputs `outputs/dashboard.html` and `outputs/summary.json`.

### Option B: Docker
```bash
docker build -t yubi-apms . && docker run --rm yubi-apms
```

### Running the Automated Test Suite
```bash
make test
```

### CLI Options
```bash
PYTHONPATH=src python3 -m apms.cli \
  --accounts 50 \
  --days 504 \
  --scenario stress_crisis \
  --adversarial \
  --seed 2026
```
Supported `--scenario` modes: `baseline`, `stress_crisis`, `rate_hike`. You can also supply an external out-of-sample asset feed via `--universe-json <path>`.
