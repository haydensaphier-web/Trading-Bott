"""
Alerts Agent
============
Deterministic agent responsible for all email notifications.
Sends HTML-formatted emails with visual trade cards, score bars, and tables.

Sends:
  - scan_recap   : after each of the 3 daily scans
  - sl_tp_alert  : when RiskManagementAgent closes a position intraday
  - eod_recap    : after EOD close of all positions
"""

import json
import os
import smtplib
from dataclasses import dataclass
from datetime import datetime
from email.mime.multipart import MIMEMultipart
from email.mime.text import MIMEText
from agents.execution import ExecutionResult
from broker.order_manager import TradeDecision
from config import config, ET
from utils.logger import get_logger

_ALERTS_DIR = os.path.join(os.path.dirname(__file__), "..", "alerts")
_LOG_FILE   = os.path.join(_ALERTS_DIR, "alerts_log.json")

logger = get_logger(__name__)


@dataclass
class ScanEntry:
    """Bundles the orchestrator decision with the execution result for one ticker."""
    decision: TradeDecision
    result:   ExecutionResult
    score:    float = 0.0
    selected: bool  = False


# ── Color palette ──────────────────────────────────────────────────────────────
C = {
    "bg":         "#0f172a",
    "card":       "#1e293b",
    "card2":      "#263148",
    "border":     "#334155",
    "text":       "#e2e8f0",
    "muted":      "#94a3b8",
    "green":      "#22c55e",
    "green_dim":  "#15803d",
    "red":        "#ef4444",
    "red_dim":    "#b91c1c",
    "orange":     "#f97316",
    "yellow":     "#eab308",
    "blue":       "#3b82f6",
    "purple":     "#a855f7",
    "white":      "#ffffff",
    "accent":     "#38bdf8",
}


# ══════════════════════════════════════════════════════════════════════════════
#  Public API
# ══════════════════════════════════════════════════════════════════════════════

class AlertsAgent:

    def send_scan_recap(
        self,
        sector: str,
        sector_bias: str,
        sector_reasoning: str,
        entries: list[ScanEntry],
        dry_run: bool = False,
        opening_scan: bool = False,
    ):
        now       = datetime.now(ET)
        mode      = "DRY RUN" if dry_run else "LIVE"
        scan_lbl  = "9:45 AM OPEN" if opening_scan else now.strftime("%-I:%M %p")
        executed  = [e for e in entries if e.result.success]

        # No trades executed — log it and skip the full email
        if not executed:
            logger.info(f"[AlertsAgent] {scan_lbl} scan — no trades executed ({len(entries)} analyzed, all skipped)")
            self._write_log({
                "type":        "scan_recap",
                "timestamp":   now.isoformat(),
                "dry_run":     dry_run,
                "sector":      sector,
                "sector_bias": sector_bias,
                "counts":      {"executed": 0, "passed": 0, "skipped": len(entries), "rejected": 0},
                "entries":     [self._build_log_entry(e) for e in entries],
            })
            return

        passed    = [e for e in entries if e.result.action == "passed"]
        skipped   = [e for e in entries if e.result.action == "skip"]
        rejected  = [e for e in entries if e.result.action == "rejected"]
        deployed  = sum(e.result.total_cost or 0 for e in executed)

        subject = (
            f"[{scan_lbl}] {sector} | {mode} | "
            f"{len(executed)} executed | {now.strftime('%Y-%m-%d')}"
        )

        # ── Header ──
        mode_color = C["yellow"] if dry_run else C["green"]
        html = _base_open()
        html += _header(
            title=f"{'🔔 ' if not dry_run else '🧪 '}SCAN REPORT",
            subtitle=f"{now.strftime('%A, %B %-d %Y')}  ·  {now.strftime('%-I:%M %p ET')}",
            badge=mode, badge_color=mode_color,
        )

        # ── Sector strip ──
        bias_color = C["green"] if "bull" in sector_bias.lower() else C["red"] if "bear" in sector_bias.lower() else C["yellow"]
        html += _section_row([
            ("SECTOR",  sector,                        C["accent"]),
            ("BIAS",    sector_bias.upper(),           bias_color),
            ("TICKERS", " · ".join(e.decision.ticker for e in entries), C["muted"]),
        ])

        # ── Sector debrief ──
        if opening_scan and sector_reasoning:
            html += _card_block("TODAY'S SECTOR DEBRIEF", _prose(sector_reasoning), icon="📊")

        # ── Results header ──
        stats_parts = [
            (str(len(entries)), "ANALYZED",  C["muted"]),
            (str(len(executed)), "EXECUTED",  C["green"] if executed else C["muted"]),
            (str(len(passed)),  "RUNNER-UPS", C["orange"] if passed else C["muted"]),
            (str(len(skipped)), "SKIPPED",    C["muted"]),
            (str(len(rejected)),"REJECTED",   C["red"] if rejected else C["muted"]),
        ]
        if deployed:
            stats_parts.append((f"${deployed:,.0f}", "DEPLOYED", C["accent"]))
        html += _stat_row(stats_parts)

        # ── Per-ticker cards — full detail only for executed trades ──
        card_num = 0
        for entry in entries:
            if entry.result.success:
                card_num += 1
                html += _ticker_card(card_num, entry)

        # ── Compact summary for non-executed tickers ──
        non_executed = [e for e in entries if not e.result.success]
        if non_executed:
            html += _compact_summary(non_executed)

        # ── Footer summary ──
        html += _footer(now)
        html += _base_close()

        self._write_log({
            "type":           "scan_recap",
            "timestamp":      now.isoformat(),
            "dry_run":        dry_run,
            "sector":         sector,
            "sector_bias":    sector_bias,
            "counts": {
                "executed": len(executed),
                "passed":   len(passed),
                "skipped":  len(skipped),
                "rejected": len(rejected),
            },
            "entries": [
                self._build_log_entry(e)
                for e in entries
            ],
        })
        self._send(subject, html)

    def send_premarket_brief(self, regime, sector, context, dry_run: bool = False):
        """Write a premarket_brief entry to the dashboard log (no email)."""
        now = datetime.now(ET)
        self._write_log({
            "type":      "premarket_brief",
            "timestamp": now.isoformat(),
            "dry_run":   dry_run,
            "regime": {
                "regime":       regime.regime,
                "spy_change":   regime.spy_change_pct,
                "realized_vol": regime.realized_vol,
                "reason":       regime.reason,
                "skip_trading": regime.skip_trading,
            },
            "sector": {
                "sector":    sector.sector,
                "bias":      sector.bias,
                "reasoning": sector.reasoning,
                "n_tickers": len(sector.tickers),
            },
            "context": {
                "available":      context.available,
                "market_tone":    context.market_tone,
                "spy_pm_change":  context.spy_pm_change,
                "spy_bar_agg":    context.spy_bar_agg,
                "sector_changes": context.sector_changes,
                "ticker_gaps":    context.ticker_gaps,
                "ticker_bar_agg": context.ticker_bar_agg,
                "ticker_pm_vol":  context.ticker_pm_vol,
            },
        })
        logger.info(
            f"[AlertsAgent] Pre-market brief logged | "
            f"tone={context.market_tone} | SPY={context.spy_pm_change:+.2%}"
        )

    def send_sl_tp_alert(self, signals: list, dry_run: bool = False):
        actionable = [s for s in signals if s.action in ("stop", "target")]
        if not actionable:
            return

        now  = datetime.now(ET)
        mode = "DRY RUN" if dry_run else "LIVE"
        subject = (
            f"[SL/TP] {len(actionable)} closed | {mode} | "
            f"{now.strftime('%Y-%m-%d %-I:%M %p ET')}"
        )

        html = _base_open()
        html += _header(
            title="⚡ INTRADAY ALERT",
            subtitle=f"{now.strftime('%-I:%M %p ET')}  ·  {len(actionable)} position(s) closed",
            badge=mode, badge_color=C["yellow"] if dry_run else C["red"],
        )

        for s in signals:
            action_map = {"stop": ("STOP LOSS", C["red"]), "target": ("TAKE PROFIT", C["green"]),
                          "trail": ("TRAILING", C["orange"]), "hold": ("HOLDING", C["muted"])}
            label, color = action_map.get(s.action, (s.action.upper(), C["muted"]))
            pnl_color = C["green"] if s.pnl_pct >= 0 else C["red"]

            html += f"""
            <table width="100%" cellpadding="0" cellspacing="0" style="margin-bottom:12px;">
              <tr><td style="background:{C['card']};border:1px solid {C['border']};
                             border-radius:10px;padding:20px;">
                <table width="100%" cellpadding="0" cellspacing="0">
                  <tr>
                    <td style="font-size:18px;font-weight:700;color:{C['white']};
                               font-family:monospace;">{s.symbol}</td>
                    <td align="right">
                      <span style="background:{color}22;color:{color};
                                   border:1px solid {color};border-radius:20px;
                                   padding:4px 14px;font-size:13px;font-weight:700;">
                        {label}
                      </span>
                    </td>
                  </tr>
                </table>
                <div style="height:12px;"></div>
                {_pnl_bar_html(s.pnl_pct)}
                <div style="height:12px;"></div>
                <table width="100%" cellpadding="4" cellspacing="0">
                  <tr>
                    <td style="color:{C['muted']};font-size:12px;">P&L</td>
                    <td style="color:{pnl_color};font-size:15px;font-weight:700;">
                      {s.pnl_pct:+.1%}</td>
                    <td style="color:{C['muted']};font-size:12px;">Stop</td>
                    <td style="color:{C['text']};font-size:13px;">{s.stop_threshold:.1%}</td>
                    <td style="color:{C['muted']};font-size:12px;">Target</td>
                    <td style="color:{C['text']};font-size:13px;">{s.target_threshold:.1%}</td>
                    {'<td style="color:'+C['muted']+';font-size:12px;">DTE</td><td style="color:'+C['text']+';font-size:13px;">'+str(s.dte)+'</td>' if s.dte is not None else ''}
                  </tr>
                  {('<tr><td style="color:'+C['muted']+';font-size:12px;">Momentum</td><td style="color:'+C['text']+';font-size:13px;">'+str(getattr(s, 'momentum', ''))+'</td><td style="color:'+C['muted']+';font-size:12px;">Velocity</td><td style="color:'+C['text']+';font-size:13px;">'+(f"{getattr(s, 'velocity', 0):+.2%}" if getattr(s, 'velocity', None) else 'n/a')+'</td><td style="color:'+C['muted']+';font-size:12px;">Peak</td><td style="color:'+C['text']+';font-size:13px;">'+(f"{getattr(s, 'peak_pnl', 0):+.1%}" if getattr(s, 'peak_pnl', None) else 'n/a')+'</td></tr>' if getattr(s, 'momentum', None) else '')}
                </table>
                <div style="margin-top:10px;padding:10px;background:{C['bg']};border-radius:6px;
                            color:{C['muted']};font-size:12px;line-height:1.5;">
                  {s.reasoning}
                </div>
              </td></tr>
            </table>"""

        html += _footer(now)
        html += _base_close()

        self._write_log({
            "type":      "sl_tp_alert",
            "timestamp": now.isoformat(),
            "dry_run":   dry_run,
            "signals": [
                {
                    "symbol":           s.symbol,
                    "action":           s.action,
                    "pnl_pct":          s.pnl_pct,
                    "stop_threshold":   s.stop_threshold,
                    "target_threshold": s.target_threshold,
                    "dte":              s.dte,
                    "momentum":         getattr(s, "momentum", None),
                    "velocity":         getattr(s, "velocity", None),
                    "peak_pnl":         getattr(s, "peak_pnl", None),
                    "reasoning":        s.reasoning,
                }
                for s in signals
            ],
        })
        self._send(subject, html)

    def send_eod_recap(self, positions: list, dry_run: bool = False, stats: dict | None = None):
        now  = datetime.now(ET)
        mode = "DRY RUN" if dry_run else "LIVE"
        subject = f"[EOD] {len(positions)} closed | {mode} | {now.strftime('%Y-%m-%d')}"

        html = _base_open()
        html += _header(
            title="🔔 END OF DAY RECAP",
            subtitle=f"{now.strftime('%-I:%M %p ET')}  ·  All positions closed",
            badge=mode, badge_color=C["yellow"] if dry_run else C["blue"],
        )

        if not positions:
            html += f"""<div style="text-align:center;padding:40px;color:{C['muted']};
                                    font-size:15px;">No open positions at market close.</div>"""
        else:
            winners = [p for p in positions if float(p.unrealized_plpc) >= 0]
            losers  = [p for p in positions if float(p.unrealized_plpc) < 0]

            html += f"""
            <table width="100%" cellpadding="0" cellspacing="0" style="margin-bottom:20px;">
              <tr><td style="background:{C['card']};border:1px solid {C['border']};
                             border-radius:10px;padding:20px;">
                <div style="color:{C['muted']};font-size:11px;font-weight:700;
                            letter-spacing:1px;margin-bottom:16px;">CLOSED POSITIONS</div>"""

            for pos in positions:
                pnl     = float(pos.unrealized_plpc)
                pnl_usd = float(pos.unrealized_pl) if hasattr(pos, "unrealized_pl") else None
                color   = C["green"] if pnl >= 0 else C["red"]
                tag     = "WIN" if pnl >= 0 else "LOSS"
                usd_str = f" (${pnl_usd:+,.2f})" if pnl_usd is not None else ""
                html += f"""
                <table width="100%" cellpadding="6" cellspacing="0"
                       style="border-bottom:1px solid {C['border']};margin-bottom:4px;">
                  <tr>
                    <td style="color:{C['white']};font-family:monospace;font-size:14px;">
                      {pos.symbol}</td>
                    <td align="center">
                      <span style="background:{color}22;color:{color};border:1px solid {color};
                                   border-radius:12px;padding:2px 10px;font-size:11px;
                                   font-weight:700;">{tag}</span>
                    </td>
                    <td align="right" style="color:{color};font-size:15px;font-weight:700;">
                      {pnl:+.1%}{usd_str}</td>
                  </tr>
                  <tr><td colspan="3">{_pnl_bar_html(pnl)}</td></tr>
                </table>"""

            html += f"""
                <div style="height:12px;"></div>
                <table width="100%" cellpadding="0" cellspacing="0">
                  <tr>
                    <td style="text-align:center;padding:8px;">
                      <div style="color:{C['muted']};font-size:11px;">TOTAL</div>
                      <div style="color:{C['white']};font-size:20px;font-weight:700;">
                        {len(positions)}</div>
                    </td>
                    <td style="text-align:center;padding:8px;">
                      <div style="color:{C['muted']};font-size:11px;">WINNERS</div>
                      <div style="color:{C['green']};font-size:20px;font-weight:700;">
                        {len(winners)}</div>
                    </td>
                    <td style="text-align:center;padding:8px;">
                      <div style="color:{C['muted']};font-size:11px;">LOSERS</div>
                      <div style="color:{C['red']};font-size:20px;font-weight:700;">
                        {len(losers)}</div>
                    </td>
                  </tr>
                </table>
              </td></tr>
            </table>"""

        # ── Performance & adaptive weights ──
        if stats:
            html += _performance_block(stats)

        html += _footer(now)
        html += _base_close()

        self._write_log({
            "type":      "eod_recap",
            "timestamp": now.isoformat(),
            "dry_run":   dry_run,
            "positions": [
                {
                    "symbol":  pos.symbol,
                    "pnl_pct": float(pos.unrealized_plpc),
                    "pnl_usd": float(pos.unrealized_pl) if hasattr(pos, "unrealized_pl") else None,
                }
                for pos in positions
            ],
            "stats": stats,
        })
        self._send(subject, html)

    @staticmethod
    def _build_log_entry(e: ScanEntry) -> dict:
        """Full detail for executed trades, compact for everything else."""
        status = (
            "executed" if e.result.success else
            e.result.action if e.result.action in ("passed", "rejected", "skip") else "skip"
        )
        base = {
            "ticker": e.decision.ticker,
            "action": e.decision.action,
            "status": status,
            "bb_score": e.decision.bull_bear_score,
            "reasoning": (e.decision.reasoning or "")[:120],
        }
        if status != "executed":
            base["rejection_reason"] = e.result.rejection_reason
            return base
        # Full detail for executed trades
        base.update({
            "score_summary":    e.decision.score_summary or "",
            "contract_score":   e.score,
            "option_symbol":    e.result.option_symbol,
            "strike":           e.result.strike,
            "expiry":           str(e.result.expiry) if e.result.expiry else None,
            "dte":              e.result.dte,
            "premium":          (e.result.premium_per_contract or 0) / 100
                                if e.result.premium_per_contract else None,
            "delta":            e.result.delta,
            "gamma":            e.result.gamma,
            "theta":            e.result.theta,
            "vega":             e.result.vega,
            "spread_pct":       e.result.spread_pct,
            "contracts":        e.result.contracts,
            "total_cost":       e.result.total_cost,
            "limit_price":      e.result.limit_price,
            "order_id":         e.result.order_id,
            "reasoning":        e.decision.reasoning or "",
            "signals":          dict(e.decision.signals) if e.decision.signals else {},
        })
        return base

    # ── JSON log (feeds dashboard) ─────────────────────────────────────────────

    def _write_log(self, record: dict):
        """Append an alert record to alerts_log.json for the dashboard."""
        os.makedirs(_ALERTS_DIR, exist_ok=True)
        records = []
        if os.path.exists(_LOG_FILE):
            try:
                with open(_LOG_FILE) as f:
                    records = json.load(f)
            except Exception:
                records = []
        records.append(record)
        # Keep last 200 alerts to avoid unbounded growth
        records = records[-200:]
        with open(_LOG_FILE, "w") as f:
            json.dump(records, f, default=str)

    # ── SMTP ──────────────────────────────────────────────────────────────────

    def _send(self, subject: str, html: str):
        if not config.EMAIL_SENDER or not config.EMAIL_PASSWORD:
            logger.warning("[AlertsAgent] Email not configured — skipping")
            return
        try:
            msg = MIMEMultipart("alternative")
            msg["From"]    = config.EMAIL_SENDER
            msg["To"]      = config.EMAIL_RECIPIENT
            msg["Subject"] = subject
            msg.attach(MIMEText(html, "html"))

            with smtplib.SMTP(config.EMAIL_SMTP_SERVER, config.EMAIL_SMTP_PORT) as srv:
                srv.starttls()
                srv.login(config.EMAIL_SENDER, config.EMAIL_PASSWORD)
                srv.sendmail(config.EMAIL_SENDER, config.EMAIL_RECIPIENT, msg.as_string())

            logger.info(f"[AlertsAgent] Sent: {subject}")
        except Exception as e:
            logger.error(f"[AlertsAgent] Failed: {e}")


# ══════════════════════════════════════════════════════════════════════════════
#  HTML building blocks
# ══════════════════════════════════════════════════════════════════════════════

def _base_open() -> str:
    return f"""<!DOCTYPE html>
<html><head><meta charset="UTF-8">
<meta name="viewport" content="width=device-width,initial-scale=1.0">
</head>
<body style="margin:0;padding:0;background:{C['bg']};font-family:-apple-system,BlinkMacSystemFont,
             'Segoe UI',Roboto,sans-serif;">
<table width="100%" cellpadding="0" cellspacing="0" style="background:{C['bg']};padding:24px 0;">
<tr><td align="center">
<table width="600" cellpadding="0" cellspacing="0" style="max-width:600px;width:100%;">
"""


def _base_close() -> str:
    return "</table></td></tr></table></body></html>"


def _header(title: str, subtitle: str, badge: str, badge_color: str) -> str:
    return f"""
<tr><td style="background:linear-gradient(135deg,{C['card']} 0%,{C['card2']} 100%);
               border:1px solid {C['border']};border-radius:14px;
               padding:28px 28px 20px;margin-bottom:16px;">
  <table width="100%" cellpadding="0" cellspacing="0">
    <tr>
      <td>
        <div style="color:{C['white']};font-size:22px;font-weight:800;
                    letter-spacing:-0.5px;">{title}</div>
        <div style="color:{C['muted']};font-size:13px;margin-top:4px;">{subtitle}</div>
      </td>
      <td align="right" valign="top">
        <span style="background:{badge_color}22;color:{badge_color};
                     border:1px solid {badge_color};border-radius:20px;
                     padding:5px 16px;font-size:12px;font-weight:700;
                     letter-spacing:0.5px;">{badge}</span>
      </td>
    </tr>
  </table>
</td></tr>
<tr><td style="height:12px;"></td></tr>
"""


def _section_row(items: list[tuple]) -> str:
    """Horizontal key-value strip."""
    cells = ""
    for label, value, color in items:
        cells += f"""
        <td style="padding:14px 16px;border-right:1px solid {C['border']};">
          <div style="color:{C['muted']};font-size:10px;font-weight:700;
                      letter-spacing:1px;margin-bottom:4px;">{label}</div>
          <div style="color:{color};font-size:13px;font-weight:600;">{value}</div>
        </td>"""
    # Remove last border
    cells = cells.rsplit('border-right:1px solid', 1)
    cells = ('border-right:1px solid'.join(cells[:-1]) + cells[-1]) if len(cells) > 1 else ''.join(cells)

    return f"""
<tr><td style="background:{C['card']};border:1px solid {C['border']};
               border-radius:10px;overflow:hidden;margin-bottom:12px;">
  <table width="100%" cellpadding="0" cellspacing="0"><tr>{cells}</tr></table>
</td></tr>
<tr><td style="height:12px;"></td></tr>
"""


def _stat_row(items: list[tuple]) -> str:
    """Large number stat blocks."""
    cells = ""
    for value, label, color in items:
        cells += f"""
        <td style="text-align:center;padding:16px 8px;
                   border-right:1px solid {C['border']};">
          <div style="color:{color};font-size:24px;font-weight:800;">{value}</div>
          <div style="color:{C['muted']};font-size:10px;font-weight:700;
                      letter-spacing:1px;margin-top:2px;">{label}</div>
        </td>"""

    return f"""
<tr><td style="background:{C['card']};border:1px solid {C['border']};
               border-radius:10px;overflow:hidden;">
  <table width="100%" cellpadding="0" cellspacing="0"><tr>{cells}</tr></table>
</td></tr>
<tr><td style="height:12px;"></td></tr>
"""


def _card_block(title: str, content: str, icon: str = "") -> str:
    return f"""
<tr><td style="background:{C['card']};border:1px solid {C['border']};
               border-radius:10px;padding:20px;margin-bottom:12px;">
  <div style="color:{C['muted']};font-size:10px;font-weight:700;letter-spacing:1px;
              margin-bottom:12px;">{icon + '  ' if icon else ''}{title}</div>
  {content}
</td></tr>
<tr><td style="height:12px;"></td></tr>
"""


def _prose(text: str) -> str:
    return f"""<div style="color:{C['text']};font-size:13px;line-height:1.7;">{text}</div>"""


def _ticker_card(i: int, entry: ScanEntry) -> str:
    d = entry.decision
    r = entry.result

    # ── Status badge ──
    if r.success:
        status, status_color, status_bg = "✓ EXECUTED", C["green"], C["green"]
    elif r.action == "passed":
        status, status_color, status_bg = "● RUNNER-UP", C["orange"], C["orange"]
    elif r.action == "rejected":
        status, status_color, status_bg = "✕ REJECTED", C["red"], C["red"]
    else:
        status, status_color, status_bg = "— SKIP", C["muted"], C["muted"]

    # ── Action badge ──
    action_str = d.action.upper().replace("_", " ")
    if "CALL" in action_str:
        action_color = C["green"]
    elif "PUT" in action_str:
        action_color = C["red"]
    else:
        action_color = C["muted"]

    # ── Bull/bear score bar ──
    bb_score = d.bull_bear_score
    bb_label = _bb_label(bb_score)
    bb_bar   = _score_bar_html(bb_score)

    # ── Contract quality score ──
    score_html = ""
    if entry.score > 0:
        score_html = f"""
        <span style="color:{C['muted']};font-size:11px;margin-left:8px;">
          contract score <strong style="color:{C['accent']};">{entry.score:.0f}/100</strong>
        </span>"""

    # ── Contract details table ──
    details_html = ""
    if r.success or r.action == "passed":
        rows = []
        if r.option_symbol:
            rows.append(("CONTRACT", f'<span style="font-family:monospace;">{r.option_symbol}</span>'))
        if r.strike:
            rows.append(("STRIKE", f"${r.strike:.2f}"))
        if r.expiry:
            rows.append(("EXPIRY", f"{r.expiry.strftime('%b %-d, %Y')}  ({r.dte} DTE)"))
        rows.append(("CONTRACTS", str(r.contracts)))
        if r.premium_per_contract:
            prem = f"${r.premium_per_contract:.2f} / contract"
            if r.total_cost:
                prem += f'  <span style="color:{C["muted"]};">(${r.total_cost:,.2f} total)</span>'
            rows.append(("PREMIUM", prem))

        greeks = []
        if r.delta is not None: greeks.append(("Δ Delta", f"{r.delta:+.3f}"))
        if r.gamma is not None: greeks.append(("Γ Gamma", f"{r.gamma:.5f}"))
        if r.theta is not None: greeks.append(("Θ Theta", f"{r.theta:+.3f}"))
        if r.vega  is not None: greeks.append(("ν Vega",  f"{r.vega:.3f}"))

        details_html = f"""
        <div style="height:14px;"></div>
        <table width="100%" cellpadding="6" cellspacing="0"
               style="background:{C['bg']};border-radius:8px;overflow:hidden;">"""
        for label, val in rows:
            details_html += f"""
          <tr style="border-bottom:1px solid {C['border']};">
            <td style="color:{C['muted']};font-size:11px;font-weight:700;
                       letter-spacing:0.5px;width:30%;padding:8px 12px;">{label}</td>
            <td style="color:{C['text']};font-size:13px;padding:8px 12px;">{val}</td>
          </tr>"""
        details_html += "</table>"

        if greeks:
            details_html += f"""
            <div style="height:10px;"></div>
            <table width="100%" cellpadding="0" cellspacing="0">
              <tr>"""
            for glabel, gval in greeks:
                details_html += f"""
                <td style="text-align:center;padding:10px;
                           background:{C['bg']};border-radius:8px;margin:2px;">
                  <div style="color:{C['muted']};font-size:10px;
                              font-weight:700;">{glabel}</div>
                  <div style="color:{C['accent']};font-size:14px;
                              font-weight:700;font-family:monospace;">{gval}</div>
                </td>"""
            details_html += "</tr></table>"

    # ── Note / rejection reason ──
    note_html = ""
    if r.action in ("rejected", "passed") and r.rejection_reason:
        note_html = f"""
        <div style="margin-top:12px;padding:10px 14px;
                    background:{status_bg}11;border-left:3px solid {status_color};
                    border-radius:0 6px 6px 0;">
          <div style="color:{status_color};font-size:11px;font-weight:700;
                      margin-bottom:4px;">NOTE</div>
          <div style="color:{C['text']};font-size:12px;line-height:1.5;">
            {r.rejection_reason}</div>
        </div>"""

    # ── Reasoning ──
    reasoning_html = ""
    if d.reasoning:
        reasoning_html = f"""
        <div style="margin-top:12px;">
          <div style="color:{C['muted']};font-size:10px;font-weight:700;
                      letter-spacing:1px;margin-bottom:6px;">REASONING</div>
          <div style="color:{C['muted']};font-size:12px;line-height:1.6;
                      background:{C['bg']};padding:12px;border-radius:6px;">
            {d.reasoning[:500]}{'…' if len(d.reasoning) > 500 else ''}
          </div>
        </div>"""

    return f"""
<tr><td style="background:{C['card']};border:1px solid {C['border']};
               border-radius:12px;padding:20px;margin-bottom:10px;">
  <table width="100%" cellpadding="0" cellspacing="0">
    <tr>
      <td valign="middle">
        <span style="color:{C['muted']};font-size:12px;">#{i}</span>
        <span style="color:{C['white']};font-size:20px;font-weight:800;
                     margin:0 8px;font-family:monospace;">{d.ticker}</span>
        <span style="background:{action_color}22;color:{action_color};
                     border:1px solid {action_color};border-radius:20px;
                     padding:3px 12px;font-size:11px;font-weight:700;">
          {action_str}</span>
        {score_html}
      </td>
      <td align="right" valign="middle">
        <span style="background:{status_bg}22;color:{status_color};
                     border:1px solid {status_color};border-radius:20px;
                     padding:4px 14px;font-size:12px;font-weight:700;">
          {status}</span>
      </td>
    </tr>
  </table>

  <div style="height:14px;"></div>
  {bb_bar}
  <div style="text-align:right;color:{C['muted']};font-size:11px;margin-top:4px;">
    {bb_label}  ·  {bb_score:.2f}
  </div>

  {('<div style="margin-top:10px;color:' + C["muted"] + ';font-size:12px;line-height:1.5;font-style:italic;">' + d.score_summary[:200] + '</div>') if d.score_summary else ''}

  {details_html}
  {note_html}
  {reasoning_html}
</td></tr>
<tr><td style="height:10px;"></td></tr>
"""


def _performance_block(stats: dict) -> str:
    w = stats["current_weights"]
    today_w = stats["today_wins"]
    today_l = stats["today_losses"]
    winrate = stats["all_time_winrate"]

    # Win rate color
    wr_color = C["green"] if winrate >= 0.5 else C["red"]

    weight_rows = ""
    for agent, weight in sorted(w.items(), key=lambda x: -x[1]):
        pct = int(weight * 100)
        bar_w = int(weight * 160)
        agent_color = C["accent"] if weight == max(w.values()) else C["text"]
        weight_rows += f"""
        <tr>
          <td style="color:{C['muted']};font-size:11px;font-weight:700;
                     letter-spacing:0.5px;width:120px;padding:6px 0;">{agent.upper()}</td>
          <td style="padding:6px 0;">
            <div style="background:{C['border']};border-radius:4px;height:8px;width:160px;">
              <div style="background:{agent_color};border-radius:4px;height:8px;
                          width:{bar_w}px;"></div>
            </div>
          </td>
          <td style="color:{agent_color};font-size:13px;font-weight:700;
                     padding:6px 0 6px 12px;">{pct}%</td>
        </tr>"""

    history_html = ""
    if stats.get("weight_history"):
        history_html = f"""
        <div style="margin-top:20px;">
          <div style="color:{C['muted']};font-size:10px;font-weight:700;
                      letter-spacing:1px;margin-bottom:10px;">RECENT ADJUSTMENTS</div>"""
        for entry in stats["weight_history"]:
            outcome = entry["outcome"]
            out_color = C["green"] if outcome == "win" else C["red"]
            aligned = [k for k, v in entry["alignment"].items() if v == 1]
            wrong   = [k for k, v in entry["alignment"].items() if v == -1]
            history_html += f"""
          <div style="padding:10px;background:{C['bg']};border-radius:6px;
                      margin-bottom:6px;">
            <table width="100%" cellpadding="0" cellspacing="0"><tr>
              <td style="color:{C['text']};font-size:12px;
                         font-family:monospace;">{entry['trade'][:22]}</td>
              <td align="right">
                <span style="color:{out_color};font-size:11px;font-weight:700;">
                  {outcome.upper()}</span>
                <span style="color:{C['muted']};font-size:11px;margin-left:6px;">
                  ({entry['correct_direction']})</span>
              </td>
            </tr></table>
            {f'<div style="color:{C["green"]};font-size:11px;margin-top:4px;">↑ {", ".join(aligned)}</div>' if aligned else ''}
            {f'<div style="color:{C["red"]};font-size:11px;margin-top:2px;">↓ {", ".join(wrong)}</div>' if wrong else ''}
          </div>"""
        history_html += "</div>"

    return f"""
<tr><td style="height:12px;"></td></tr>
<tr><td style="background:{C['card']};border:1px solid {C['border']};
               border-radius:12px;padding:24px;">
  <div style="color:{C['muted']};font-size:10px;font-weight:700;
              letter-spacing:1px;margin-bottom:20px;">📈 PERFORMANCE & ADAPTIVE WEIGHTS</div>

  <table width="100%" cellpadding="0" cellspacing="0" style="margin-bottom:20px;">
    <tr>
      <td style="text-align:center;padding:12px;background:{C['bg']};
                 border-radius:8px;">
        <div style="color:{C['muted']};font-size:10px;font-weight:700;">TODAY W/L</div>
        <div style="font-size:22px;font-weight:800;margin-top:4px;">
          <span style="color:{C['green']};">{today_w}W</span>
          <span style="color:{C['muted']};font-size:16px;"> / </span>
          <span style="color:{C['red']};">{today_l}L</span>
        </div>
        {f'<div style="color:{C["muted"]};font-size:11px;margin-top:4px;">avg win {stats["today_avg_win"]:+.1%}</div>' if today_w else ''}
        {f'<div style="color:{C["muted"]};font-size:11px;">avg loss {stats["today_avg_loss"]:+.1%}</div>' if today_l else ''}
      </td>
      <td style="width:12px;"></td>
      <td style="text-align:center;padding:12px;background:{C['bg']};
                 border-radius:8px;">
        <div style="color:{C['muted']};font-size:10px;font-weight:700;">ALL-TIME WIN RATE</div>
        <div style="color:{wr_color};font-size:22px;font-weight:800;margin-top:4px;">
          {winrate:.0%}</div>
        <div style="color:{C['muted']};font-size:11px;margin-top:4px;">
          {stats['all_time_trades']} trades</div>
      </td>
    </tr>
  </table>

  <div style="color:{C['muted']};font-size:10px;font-weight:700;
              letter-spacing:1px;margin-bottom:12px;">AGENT WEIGHTS (adaptive)</div>
  <table cellpadding="0" cellspacing="0">{weight_rows}</table>
  {history_html}
</td></tr>
"""


def _score_bar_html(score: float) -> str:
    """Gradient bull/bear bar. Score 0.0 (bear) → 1.0 (bull)."""
    pct = int(score * 100)
    # Color: red at 0, yellow at 0.5, green at 1.0
    if score >= 0.65:
        fill_color = C["green"]
    elif score >= 0.45:
        fill_color = C["yellow"]
    else:
        fill_color = C["red"]

    return f"""
    <div style="background:{C['border']};border-radius:6px;height:10px;
                position:relative;overflow:hidden;">
      <div style="background:{fill_color};border-radius:6px;height:10px;
                  width:{pct}%;transition:width 0.3s;"></div>
      <div style="position:absolute;top:0;left:50%;width:1px;height:10px;
                  background:{C['bg']}44;"></div>
    </div>
    <div style="display:flex;justify-content:space-between;
                color:{C['muted']};font-size:10px;margin-top:3px;">
      <span>BEAR</span><span>NEUTRAL</span><span>BULL</span>
    </div>"""


def _pnl_bar_html(pnl: float) -> str:
    clamped = max(-1.0, min(1.0, pnl))
    color   = C["green"] if pnl >= 0 else C["red"]
    # Bar width as % of half the container (center-origin bar)
    half_pct = int(abs(clamped) * 50)
    if pnl >= 0:
        left = 50
        width = half_pct
    else:
        left = 50 - half_pct
        width = half_pct

    return f"""
    <div style="background:{C['border']};border-radius:4px;height:6px;
                position:relative;overflow:hidden;">
      <div style="position:absolute;top:0;left:{left}%;width:{width}%;
                  height:6px;background:{color};border-radius:4px;"></div>
      <div style="position:absolute;top:0;left:50%;width:1px;
                  height:6px;background:{C['bg']};"></div>
    </div>"""


def _footer(now: datetime) -> str:
    return f"""
<tr><td style="height:24px;"></td></tr>
<tr><td style="text-align:center;padding:16px;
               color:{C['muted']};font-size:11px;line-height:1.6;">
  Trading Bot  ·  Paper Trading Only  ·  Not Financial Advice<br>
  Generated {now.strftime('%Y-%m-%d %H:%M:%S ET')}
</td></tr>
"""


def _bb_label(score: float) -> str:
    if score >= 0.80: return "STRONG BULL"
    if score >= 0.65: return "BULLISH"
    if score >= 0.55: return "SLIGHTLY BULL"
    if score >= 0.45: return "NEUTRAL"
    if score >= 0.35: return "SLIGHTLY BEAR"
    if score >= 0.20: return "BEARISH"
    return "STRONG BEAR"


def _compact_summary(entries: list) -> str:
    """One-line-per-ticker summary for skipped/rejected/passed trades."""
    rows = ""
    for e in entries:
        d, r = e.decision, e.result
        status = r.action.upper() if r.action in ("skip", "rejected", "passed") else "SKIP"
        status_color = {
            "SKIP": C["muted"], "REJECTED": C["red"], "PASSED": C["orange"],
        }.get(status, C["muted"])
        reason = (r.rejection_reason or d.reasoning or "")[:80]
        rows += f"""
        <tr style="border-bottom:1px solid {C['border']};">
          <td style="color:{C['white']};font-family:monospace;font-size:13px;
                     padding:8px 12px;">{d.ticker}</td>
          <td style="padding:8px 4px;">
            <span style="color:{status_color};font-size:11px;font-weight:700;">{status}</span>
          </td>
          <td style="color:{C['muted']};font-size:11px;padding:8px 12px;
                     max-width:300px;overflow:hidden;text-overflow:ellipsis;
                     white-space:nowrap;">{reason}</td>
        </tr>"""

    return f"""
<tr><td style="background:{C['card']};border:1px solid {C['border']};
               border-radius:10px;padding:16px;margin-bottom:10px;">
  <div style="color:{C['muted']};font-size:10px;font-weight:700;
              letter-spacing:1px;margin-bottom:10px;">OTHER TICKERS</div>
  <table width="100%" cellpadding="0" cellspacing="0">{rows}</table>
</td></tr>
<tr><td style="height:10px;"></td></tr>
"""
