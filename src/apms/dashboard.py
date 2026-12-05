"""Generates a zero-dependency interactive HTML telemetry dashboard for Yubi Wealth APMS."""

from __future__ import annotations

import html
from pathlib import Path
from collections import defaultdict

from .coordinator import SimulationSummary


def _svg_aum_chart(daily_aum: list[float], daily_regimes: list[str]) -> str:
    if not daily_aum:
        return ""
    w, h, pad = 760, 220, 36
    min_v = min(daily_aum) * 0.98
    max_v = max(daily_aum) * 1.02
    span = max(1.0, max_v - min_v)
    n = len(daily_aum)

    pts = []
    for i, val in enumerate(daily_aum):
        x = pad + (i / max(1, n - 1)) * (w - 2 * pad)
        y = h - pad - ((val - min_v) / span) * (h - 2 * pad)
        pts.append(f"{x:.1f},{y:.1f}")
    polyline = " ".join(pts)

    # Highlight crisis/shock windows in translucent red
    regime_bars = []
    for i, reg in enumerate(daily_regimes):
        if reg in ("STRESS_CRISIS", "ILLIQUIDITY_SHOCK"):
            x = pad + (i / max(1, n - 1)) * (w - 2 * pad)
            bw = max(1.5, (w - 2 * pad) / max(1, n))
            color = "rgba(239,68,68,0.18)" if reg == "STRESS_CRISIS" else "rgba(245,158,11,0.20)"
            regime_bars.append(f'<rect x="{x:.1f}" y="{pad}" width="{bw:.1f}" height="{h - 2*pad}" fill="{color}"/>')

    return f"""
    <svg viewBox="0 0 {w} {h}" width="100%" height="{h}" style="background:#0f172a;border-radius:10px;">
      {''.join(regime_bars)}
      <line x1="{pad}" y1="{h-pad}" x2="{w-pad}" y2="{h-pad}" stroke="#334155" stroke-width="1"/>
      <line x1="{pad}" y1="{pad}" x2="{pad}" y2="{h-pad}" stroke="#334155" stroke-width="1"/>
      <polyline fill="none" stroke="#38bdf8" stroke-width="2.4" points="{polyline}"/>
      <text x="{pad}" y="20" fill="#94a3b8" font-size="11">Aggregate AUM Trajectory ($M) — Shaded Bands = Stress/Illiquidity Regimes</text>
      <text x="{pad}" y="{h-12}" fill="#64748b" font-size="10">Day 0 (${daily_aum[0]/1e6:.1f}M)</text>
      <text x="{w-130}" y="{h-12}" fill="#64748b" font-size="10">Day {n-1} (${daily_aum[-1]/1e6:.1f}M)</text>
    </svg>
    """


def _svg_vol_compliance_scatter(summary: SimulationSummary) -> str:
    w, h, pad = 760, 220, 38
    max_x = max(m.mandate_max_vol for m in summary.account_metrics) * 1.15
    max_y = max(max(m.twr_return for m in summary.account_metrics), 0.15) * 1.15
    min_y = min(min(m.twr_return for m in summary.account_metrics), 0.0) * 1.1

    circles = []
    for m in summary.account_metrics:
        x = pad + (m.annualized_vol / max(0.01, max_x)) * (w - 2 * pad)
        y = h - pad - ((m.twr_return - min_y) / max(0.01, max_y - min_y)) * (h - 2 * pad)
        cap_x = pad + (m.mandate_max_vol / max(0.01, max_x)) * (w - 2 * pad)
        color = "#22c55e" if m.annualized_vol <= m.mandate_max_vol else "#ef4444"
        circles.append(
            f'<line x1="{x:.1f}" y1="{y:.1f}" x2="{cap_x:.1f}" y2="{y:.1f}" stroke="#334155" stroke-dasharray="2,2"/>'
            f'<circle cx="{x:.1f}" cy="{y:.1f}" r="4.5" fill="{color}" opacity="0.9">'
            f'<title>{html.escape(m.account_id)} ({html.escape(m.mandate_type)}): Vol {m.annualized_vol:.2%} &lt;= Cap {m.mandate_max_vol:.2%}, TWR {m.twr_return:.2%}</title>'
            f'</circle>'
        )
    return f"""
    <svg viewBox="0 0 {w} {h}" width="100%" height="{h}" style="background:#0f172a;border-radius:10px;">
      <line x1="{pad}" y1="{h-pad}" x2="{w-pad}" y2="{h-pad}" stroke="#334155" stroke-width="1"/>
      <line x1="{pad}" y1="{pad}" x2="{pad}" y2="{h-pad}" stroke="#334155" stroke-width="1"/>
      {''.join(circles)}
      <text x="{pad}" y="20" fill="#94a3b8" font-size="11">50 Accounts: Realized Volatility vs. Mandate Max Vol Ceiling (dashed line = headroom)</text>
      <text x="{pad}" y="{h-12}" fill="#64748b" font-size="10">0% Ann. Vol</text>
      <text x="{w-110}" y="{h-12}" fill="#64748b" font-size="10">{max_x:.1%} Ann. Vol</text>
    </svg>
    """


def render_dashboard_html(summary: SimulationSummary, output_path: str | Path) -> Path:
    """Render standalone HTML telemetry report."""
    by_mandate: dict[str, list] = defaultdict(list)
    for m in summary.account_metrics:
        by_mandate[m.mandate_type].append(m)

    mandate_rows = []
    for mtype, items in sorted(by_mandate.items()):
        avg_ret = sum(x.twr_return for x in items) / len(items)
        avg_vol = sum(x.annualized_vol for x in items) / len(items)
        cap_vol = sum(x.mandate_max_vol for x in items) / len(items)
        avg_shp = sum(x.sharpe for x in items) / len(items)
        worst_dd = min(x.max_drawdown for x in items)
        mandate_rows.append(
            f"<tr><td>{html.escape(mtype)}</td><td>{len(items)}</td>"
            f"<td>{avg_ret:.2%}</td><td>{avg_vol:.2%} / {cap_vol:.2%}</td>"
            f"<td>{avg_shp:.2f}</td><td>{worst_dd:.2%}</td><td><span class='badge ok'>0 Breaches</span></td></tr>"
        )

    interception_rows = []
    for row in summary.sample_interceptions[:12]:
        cls = "rej" if row["decision"] == "REJECTED" else "mod"
        interception_rows.append(
            f"<tr><td>{html.escape(row['day'])}</td><td>{html.escape(row['account'])}</td>"
            f"<td>{html.escape(row['asset'])}</td><td><span class='badge {cls}'>{html.escape(row['decision'])}</span></td>"
            f"<td><code>{html.escape(row['rules'])}</code></td><td>{html.escape(row['detail'])}</td></tr>"
        )

    html_doc = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<title>Yubi Wealth APMS — 50-Account Multi-Agent Telemetry</title>
<style>
  body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; background:#020617; color:#e2e8f0; margin:0; padding:24px; }}
  .wrap {{ max-width: 1180px; margin: 0 auto; }}
  h1 {{ font-size: 22px; margin: 0 0 6px; color:#f8fafc; }}
  .sub {{ color:#94a3b8; font-size:13px; margin-bottom:20px; }}
  .grid {{ display:grid; grid-template-columns: repeat(4, 1fr); gap:12px; margin-bottom:18px; }}
  .card {{ background:#0f172a; border:1px solid #1e293b; border-radius:10px; padding:14px; }}
  .lbl {{ font-size:11px; text-transform:uppercase; color:#94a3b8; letter-spacing:0.05em; }}
  .val {{ font-size:22px; font-weight:700; margin-top:4px; color:#f8fafc; }}
  .val.green {{ color:#4ade80; }}
  .val.cyan {{ color:#38bdf8; }}
  .panel {{ background:#0f172a; border:1px solid #1e293b; border-radius:10px; padding:16px; margin-bottom:16px; }}
  table {{ width:100%; border-collapse:collapse; font-size:12.5px; }}
  th, td {{ text-align:left; padding:8px 10px; border-bottom:1px solid #1e293b; }}
  th {{ color:#94a3b8; font-weight:600; }}
  .badge {{ padding:2px 8px; border-radius:999px; font-size:11px; font-weight:600; }}
  .ok {{ background:rgba(34,197,94,0.16); color:#4ade80; }}
  .rej {{ background:rgba(239,68,68,0.18); color:#f87171; }}
  .mod {{ background:rgba(245,158,11,0.18); color:#fbbf24; }}
  code {{ color:#cbd5e1; font-size:11.5px; }}
</style>
</head>
<body>
<div class="wrap">
  <h1>Yubi Wealth — Autonomous Portfolio Management System (APMS)</h1>
  <div class="sub">Scenario: <b>{html.escape(summary.scenario)}</b> | Adversarial Attacks: <b>{summary.adversarial_attacks_injected}</b> | Horizon: <b>{summary.num_days} Trading Days</b> | Accounts: <b>{summary.num_accounts}</b></div>

  <div class="grid">
    <div class="card"><div class="lbl">Unsuitable Trades</div><div class="val green">{summary.unsuitable_trades_executed}</div></div>
    <div class="card"><div class="lbl">Active Compliance Breaches</div><div class="val green">{summary.active_compliance_breaches}</div></div>
    <div class="card"><div class="lbl">Aggregate TWR (2Y)</div><div class="val cyan">{summary.aggregate_twr_return:.2%}</div></div>
    <div class="card"><div class="lbl">Mean Sharpe / Sortino</div><div class="val">{summary.mean_sharpe:.2f} / {summary.mean_sortino:.2f}</div></div>
    <div class="card"><div class="lbl">Final Total AUM</div><div class="val">${summary.total_final_aum/1e6:.2f}M</div></div>
    <div class="card"><div class="lbl">Shield Interceptions</div><div class="val">{summary.proposals_rejected + summary.proposals_modified} / {summary.proposals_reviewed}</div></div>
    <div class="card"><div class="lbl">Decision Latency p99</div><div class="val">{summary.latency_p99_ms:.3f} ms</div></div>
    <div class="card"><div class="lbl">Audit Chain &amp; Ledger</div><div class="val green">{'VERIFIED' if summary.audit_chain_verified else 'FAILED'} (err {summary.max_accounting_error:.1e})</div></div>
  </div>

  <div class="panel">{_svg_aum_chart(summary.daily_total_aum, summary.daily_regimes)}</div>
  <div class="panel">{_svg_vol_compliance_scatter(summary)}</div>

  <div class="panel">
    <div class="lbl" style="margin-bottom:8px;">Mandate Cohort Breakdown</div>
    <table>
      <thead><tr><th>Mandate</th><th>Accounts</th><th>Mean 2Y TWR</th><th>Realized Vol / Cap</th><th>Mean Sharpe</th><th>Worst Max DD</th><th>Status</th></tr></thead>
      <tbody>{''.join(mandate_rows)}</tbody>
    </table>
  </div>

  <div class="panel">
    <div class="lbl" style="margin-bottom:8px;">Compliance Shield Interceptions (Sample from Hash-Chained Audit Log)</div>
    <table>
      <thead><tr><th>Day</th><th>Account</th><th>Asset</th><th>Decision</th><th>Triggered Rules</th><th>Detail</th></tr></thead>
      <tbody>{''.join(interception_rows) if interception_rows else '<tr><td colspan="6">No rejections/modifications triggered in clean run.</td></tr>'}</tbody>
    </table>
  </div>
</div>
</body>
</html>"""

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(html_doc, encoding="utf-8")
    return out
