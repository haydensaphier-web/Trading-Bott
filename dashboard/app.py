"""
Trading Bot Dashboard
=====================
Session-based login. Live account stats. Per-ticker sub-agent analysis dropdowns.

Access:  http://YOUR_DROPLET_IP:8080
Start:   python3 dashboard/app.py
Stop:    kill $(cat dashboard.pid)
"""

import json
import os
import sys
from datetime import datetime
from zoneinfo import ZoneInfo

# Make bot modules importable
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from flask import Flask, redirect, render_template_string, request, session, url_for

ET = ZoneInfo("America/New_York")

DASHBOARD_USER = os.getenv("DASHBOARD_USER", "Hayden")
DASHBOARD_PASS = os.getenv("DASHBOARD_PASS", "Saphier")
PORT           = int(os.getenv("DASHBOARD_PORT", "8080"))
SECRET_KEY     = os.getenv("DASHBOARD_SECRET", "tb-secret-2024-xk9")
LOG_FILE       = os.path.join(os.path.dirname(__file__), "..", "alerts", "alerts_log.json")

app            = Flask(__name__)
app.secret_key = SECRET_KEY

C = {
    "bg":     "#0f172a",
    "card":   "#1e293b",
    "card2":  "#263148",
    "border": "#334155",
    "text":   "#e2e8f0",
    "muted":  "#94a3b8",
    "green":  "#22c55e",
    "red":    "#ef4444",
    "orange": "#f97316",
    "yellow": "#eab308",
    "blue":   "#3b82f6",
    "purple": "#a855f7",
    "white":  "#ffffff",
    "accent": "#38bdf8",
}


# ── Auth ───────────────────────────────────────────────────────────────────────

def _logged_in() -> bool:
    return session.get("authed") is True


@app.route("/login", methods=["GET", "POST"])
def login():
    error = ""
    if request.method == "POST":
        if request.form.get("username") == DASHBOARD_USER and request.form.get("password") == DASHBOARD_PASS:
            session["authed"] = True
            return redirect(url_for("dashboard"))
        error = "Invalid credentials"
    return render_template_string(_LOGIN_PAGE, error=error, C=C)


@app.route("/logout")
def logout():
    session.clear()
    return redirect(url_for("login"))


# ── Routes ─────────────────────────────────────────────────────────────────────

@app.route("/")
def dashboard():
    if not _logged_in():
        return redirect(url_for("login"))
    alerts = _load_alerts()
    live   = _get_live_stats()
    now    = datetime.now(ET)
    return _render_page(alerts, now, live)


@app.route("/api/alerts")
def api_alerts():
    if not _logged_in():
        return {"error": "unauthorized"}, 401
    return json.dumps(_load_alerts(), default=str), 200, {"Content-Type": "application/json"}


@app.route("/api/account")
def api_account():
    if not _logged_in():
        return {"error": "unauthorized"}, 401
    return json.dumps(_get_live_stats(), default=str), 200, {"Content-Type": "application/json"}


# ── Live account data ──────────────────────────────────────────────────────────

def _get_live_stats() -> dict:
    try:
        from broker.alpaca_client import AlpacaClient
        from performance.tracker import PerformanceTracker

        alpaca    = AlpacaClient()
        account   = alpaca.get_account()
        positions = alpaca.get_open_positions()

        equity      = float(account.equity)
        last_equity = float(account.last_equity)
        daily_pnl   = equity - last_equity
        daily_pct   = daily_pnl / last_equity if last_equity > 0 else 0.0
        open_pnl    = sum(float(p.unrealized_pl) for p in positions)

        # Per-position detail for open P&L section
        open_detail = [
            {
                "symbol":  p.symbol,
                "pnl":     float(p.unrealized_pl),
                "pnl_pct": float(p.unrealized_plpc),
                "qty":     int(float(p.qty)),
                "cost":    float(p.cost_basis),
            }
            for p in positions
        ]

        perf = PerformanceTracker().get_daily_stats()

        # All-time P&L from tracker (sum of closed trade pnl in dollar terms isn't tracked,
        # so we show win/loss counts and average pct returns)
        closed = perf.get("today_trades", [])
        all_closed_pnl = sum(
            t.get("pnl_pct", 0) * t.get("premium", 0) * t.get("contracts", 1) * 100
            for t in closed if t.get("pnl_pct") is not None
        )

        return {
            "portfolio_value":  equity,
            "buying_power":     float(account.buying_power),
            "daily_pnl":        daily_pnl,
            "daily_pct":        daily_pct,
            "open_positions":   len(positions),
            "open_pnl":         open_pnl,
            "open_detail":      open_detail,
            "all_time_winrate": perf["all_time_winrate"],
            "all_time_trades":  perf["all_time_trades"],
            "today_wins":       perf["today_wins"],
            "today_losses":     perf["today_losses"],
            "today_avg_win":    perf.get("today_avg_win", 0.0),
            "today_avg_loss":   perf.get("today_avg_loss", 0.0),
            "error":            None,
        }
    except Exception as e:
        return {"error": str(e), "portfolio_value": None}


# ── Alert log ──────────────────────────────────────────────────────────────────

def _load_alerts() -> list:
    if not os.path.exists(LOG_FILE):
        return []
    try:
        with open(LOG_FILE) as f:
            data = json.load(f)
        return sorted(data, key=lambda x: x.get("timestamp", ""), reverse=True)
    except Exception:
        return []


# ── Login page ─────────────────────────────────────────────────────────────────

_LOGIN_PAGE = """<!DOCTYPE html>
<html><head>
<meta charset="UTF-8"><meta name="viewport" content="width=device-width,initial-scale=1.0">
<title>Trading Bot</title>
<style>
* { box-sizing: border-box; margin: 0; padding: 0; }
html, body { height: 100%; background: {{ C.bg }}; font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif; display: flex; align-items: center; justify-content: center; }
body::before { content: ''; position: fixed; inset: 0; background-image: linear-gradient({{ C.border }}44 1px, transparent 1px), linear-gradient(90deg, {{ C.border }}44 1px, transparent 1px); background-size: 40px 40px; mask-image: radial-gradient(ellipse 80% 80% at 50% 50%, black 40%, transparent 100%); pointer-events: none; }
body::after { content: ''; position: fixed; width: 600px; height: 600px; background: radial-gradient(circle, {{ C.accent }}18 0%, transparent 70%); top: 50%; left: 50%; transform: translate(-50%, -50%); pointer-events: none; }
.card { position: relative; z-index: 1; background: {{ C.card }}; border: 1px solid {{ C.border }}; border-radius: 20px; padding: 44px 40px 40px; width: 100%; max-width: 400px; box-shadow: 0 25px 60px #00000060; }
.logo { text-align: center; margin-bottom: 28px; }
.logo-icon { display: inline-flex; align-items: center; justify-content: center; width: 64px; height: 64px; border-radius: 18px; background: linear-gradient(135deg, {{ C.accent }}22, {{ C.blue }}22); border: 1px solid {{ C.accent }}55; font-size: 28px; margin-bottom: 16px; }
.logo-title { font-size: 22px; font-weight: 800; color: {{ C.white }}; letter-spacing: -0.5px; }
.logo-sub { font-size: 13px; color: {{ C.muted }}; margin-top: 4px; }
.ticks { display: flex; gap: 10px; justify-content: center; margin-bottom: 28px; flex-wrap: wrap; }
.tick { font-size: 11px; font-weight: 700; font-family: monospace; padding: 3px 10px; border-radius: 6px; }
.tg { color: {{ C.green }}; background: {{ C.green }}18; border: 1px solid {{ C.green }}44; }
.tr { color: {{ C.red }};   background: {{ C.red }}18;   border: 1px solid {{ C.red }}44; }
label { display: block; font-size: 11px; font-weight: 700; letter-spacing: 1px; color: {{ C.muted }}; margin-bottom: 8px; margin-top: 18px; }
input { width: 100%; background: {{ C.bg }}; border: 1px solid {{ C.border }}; border-radius: 10px; padding: 12px 16px; color: {{ C.white }}; font-size: 15px; outline: none; transition: border-color 0.2s, box-shadow 0.2s; }
input:focus { border-color: {{ C.accent }}; box-shadow: 0 0 0 3px {{ C.accent }}22; }
input::placeholder { color: {{ C.border }}; }
.error { margin-top: 14px; padding: 10px 14px; background: {{ C.red }}18; border: 1px solid {{ C.red }}44; border-radius: 8px; color: {{ C.red }}; font-size: 13px; text-align: center; }
button { width: 100%; margin-top: 24px; padding: 14px; background: linear-gradient(135deg, {{ C.accent }}, {{ C.blue }}); border: none; border-radius: 10px; color: {{ C.bg }}; font-size: 15px; font-weight: 800; cursor: pointer; transition: opacity 0.2s, transform 0.1s; }
button:hover { opacity: 0.9; transform: translateY(-1px); }
.footer { text-align: center; margin-top: 24px; font-size: 11px; color: {{ C.muted }}; line-height: 1.7; }
</style></head><body>
<div class="card">
  <div class="logo">
    <div class="logo-icon">📈</div>
    <div class="logo-title">Trading Bot</div>
    <div class="logo-sub">Options Intelligence Platform</div>
  </div>
  <div class="ticks">
    <span class="tick tg">SPY +0.42%</span>
    <span class="tick tr">QQQ -0.18%</span>
    <span class="tick tg">AAPL +1.2%</span>
    <span class="tick tr">TSLA -2.1%</span>
  </div>
  <form method="POST">
    <label>USERNAME</label>
    <input type="text" name="username" placeholder="Enter username" autofocus autocomplete="off">
    <label>PASSWORD</label>
    <input type="password" name="password" placeholder="Enter password">
    {% if error %}<div class="error">{{ error }}</div>{% endif %}
    <button type="submit">SIGN IN &nbsp;→</button>
  </form>
  <div class="footer">Paper Trading Only &nbsp;·&nbsp; Not Financial Advice<br>Powered by Claude + Alpaca</div>
</div></body></html>"""


# ── Dashboard render ───────────────────────────────────────────────────────────

def _render_page(alerts: list, now: datetime, live: dict) -> str:
    alert_html = "".join(_render_alert(a) for a in alerts) if alerts else (
        f'<div class="empty">No alerts yet — bot will populate this page on the next scan.</div>'
    )

    return f"""<!DOCTYPE html>
<html><head>
<meta charset="UTF-8"><meta name="viewport" content="width=device-width,initial-scale=1.0">
<meta http-equiv="refresh" content="30">
<title>Trading Bot Dashboard</title>
<style>
* {{ box-sizing: border-box; margin: 0; padding: 0; }}
body {{ background:{C['bg']}; color:{C['text']}; font-family:-apple-system,BlinkMacSystemFont,'Segoe UI',sans-serif; }}
.wrap {{ max-width:760px; margin:0 auto; padding:24px 16px; }}

/* Header */
.hdr {{ background:linear-gradient(135deg,{C['card']},{C['card2']}); border:1px solid {C['border']}; border-radius:14px; padding:22px 24px; margin-bottom:16px; display:flex; justify-content:space-between; align-items:center; }}
.hdr-title {{ font-size:22px; font-weight:800; color:{C['white']}; }}
.hdr-sub {{ color:{C['muted']}; font-size:13px; margin-top:3px; }}
.hdr-right {{ display:flex; flex-direction:column; align-items:flex-end; gap:8px; }}
.badge {{ border-radius:20px; padding:4px 14px; font-size:12px; font-weight:700; border:1px solid; white-space:nowrap; }}
.logout {{ color:{C['muted']}; font-size:11px; text-decoration:none; }}
.logout:hover {{ color:{C['accent']}; }}

/* Live stats bar */
.stats-bar {{ display:grid; grid-template-columns:repeat(2,1fr); gap:10px; margin-bottom:16px; }}
@media(min-width:560px) {{ .stats-bar {{ grid-template-columns:repeat(4,1fr); }} }}
.stat-tile {{ background:{C['card']}; border:1px solid {C['border']}; border-radius:12px; padding:16px; }}
.stat-label {{ font-size:10px; font-weight:700; letter-spacing:1px; color:{C['muted']}; margin-bottom:6px; }}
.stat-big {{ font-size:22px; font-weight:800; line-height:1.1; }}
.stat-sub {{ font-size:11px; color:{C['muted']}; margin-top:3px; }}

/* Open positions detail */
.open-pos {{ background:{C['bg']}; border-radius:8px; padding:10px; margin-top:10px; }}
.open-pos-row {{ display:flex; justify-content:space-between; padding:4px 0; font-size:12px; border-bottom:1px solid {C['border']}; }}
.open-pos-row:last-child {{ border-bottom:none; }}

/* Alert cards */
.card {{ background:{C['card']}; border:1px solid {C['border']}; border-radius:12px; padding:20px; margin-bottom:14px; }}
.card-hdr {{ display:flex; justify-content:space-between; align-items:flex-start; margin-bottom:14px; }}
.card-type {{ font-size:11px; font-weight:700; letter-spacing:1px; color:{C['muted']}; }}
.card-title {{ font-size:15px; font-weight:700; color:{C['white']}; margin-top:4px; }}
.ts {{ color:{C['muted']}; font-size:12px; }}
.stat-grid {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(76px,1fr)); gap:8px; margin-top:12px; }}
.stat-box {{ background:{C['bg']}; border-radius:8px; padding:10px; text-align:center; }}
.stat-val {{ font-size:22px; font-weight:800; }}
.stat-lbl {{ font-size:10px; font-weight:700; letter-spacing:1px; color:{C['muted']}; margin-top:2px; }}

/* Ticker rows */
.row {{ padding:12px 0; border-bottom:1px solid {C['border']}; }}
.row:last-child {{ border-bottom:none; }}
.row-top {{ display:flex; justify-content:space-between; align-items:center; }}
.ticker {{ font-family:monospace; font-size:16px; font-weight:700; color:{C['white']}; }}
.act {{ border-radius:12px; padding:2px 10px; font-size:11px; font-weight:700; border:1px solid; }}
.act-call {{ color:{C['green']}; border-color:{C['green']}; background:{C['green']}22; }}
.act-put  {{ color:{C['red']};   border-color:{C['red']};   background:{C['red']}22; }}
.act-skip {{ color:{C['muted']}; border-color:{C['border']}; background:{C['border']}44; }}
.score-bar {{ background:{C['border']}; border-radius:4px; height:8px; margin:7px 0 3px; overflow:hidden; }}
.score-fill {{ height:8px; border-radius:4px; }}
.pnl-bar {{ background:{C['border']}; border-radius:4px; height:6px; position:relative; overflow:hidden; margin-top:6px; }}
.pnl-fill {{ position:absolute; top:0; height:6px; border-radius:4px; }}

/* Analysis dropdown */
details {{ margin-top:10px; }}
details > summary {{ cursor:pointer; color:{C['muted']}; font-size:11px; font-weight:700; letter-spacing:0.5px; list-style:none; padding:6px 0 4px; user-select:none; }}
details > summary::-webkit-details-marker {{ display:none; }}
details > summary::before {{ content:'▶  ANALYSIS BREAKDOWN'; }}
details[open] > summary::before {{ content:'▼  ANALYSIS BREAKDOWN'; color:{C['accent']}; }}
.analysis-wrap {{ margin-top:10px; background:{C['bg']}; border-radius:10px; padding:14px; display:flex; flex-direction:column; gap:10px; }}
.agent-section {{ background:{C['card']}; border:1px solid {C['border']}; border-radius:10px; padding:14px; }}
.agent-section-hdr {{ display:flex; justify-content:space-between; align-items:center; margin-bottom:2px; }}
.agent-section-name {{ font-size:10px; font-weight:800; letter-spacing:1px; }}
.agent-section-badge {{ font-size:10px; font-weight:700; border:1px solid; border-radius:20px; padding:2px 10px; }}
.greeks-row {{ display:flex; gap:8px; flex-wrap:wrap; }}
.greek {{ background:{C['bg']}; border:1px solid {C['border']}; border-radius:6px; padding:5px 9px; font-size:11px; font-family:monospace; color:{C['accent']}; }}
.summary-box {{ background:{C['card2']}; border-radius:8px; padding:12px 14px; font-size:12px; line-height:1.6; color:{C['text']}; border-left:3px solid {C['accent']}; }}
.reasoning-box {{ background:{C['card']}; border-radius:8px; padding:12px 14px; font-size:12px; line-height:1.7; color:{C['muted']}; }}
.note {{ background:{C['card']}; border-radius:6px; padding:10px 14px; margin-top:8px; font-size:12px; line-height:1.6; color:{C['muted']}; border-left:3px solid; }}

.empty {{ text-align:center; padding:60px 20px; color:{C['muted']}; font-size:15px; }}
.footer {{ text-align:center; color:{C['muted']}; font-size:11px; padding:20px 0 8px; }}
</style></head>
<body><div class="wrap">

<div class="hdr">
  <div>
    <div class="hdr-title">Trading Bot</div>
    <div class="hdr-sub">{now.strftime('%A, %B %-d %Y')} &nbsp;·&nbsp; {now.strftime('%-I:%M %p ET')}</div>
  </div>
  <div class="hdr-right">
    <span class="badge" style="color:{C['green']};border-color:{C['green']};background:{C['green']}22;">LIVE</span>
    <a href="/logout" class="logout">Sign out</a>
  </div>
</div>

{_render_live_stats(live)}

{alert_html}

<div class="footer">Auto-refreshes every 30s &nbsp;·&nbsp; {len(alerts)} alerts logged</div>
</div></body></html>"""


def _render_live_stats(live: dict) -> str:
    if live.get("error") and live.get("portfolio_value") is None:
        return f"""<div style="background:{C['card']};border:1px solid {C['border']};border-radius:12px;
                              padding:14px 20px;margin-bottom:16px;color:{C['muted']};font-size:13px;">
          ⚠️ &nbsp;Account data unavailable: {live['error'][:80]}
        </div>"""

    pv         = live.get("portfolio_value", 0) or 0
    bp         = live.get("buying_power", 0) or 0
    dpnl       = live.get("daily_pnl", 0) or 0
    dpct       = live.get("daily_pct", 0) or 0
    opnl       = live.get("open_pnl", 0) or 0
    opos       = live.get("open_positions", 0)
    wr         = live.get("all_time_winrate", 0) or 0
    at         = live.get("all_time_trades", 0)
    tw         = live.get("today_wins", 0)
    tl         = live.get("today_losses", 0)
    tw_avg     = live.get("today_avg_win", 0) or 0
    tl_avg     = live.get("today_avg_loss", 0) or 0

    dpnl_color = C["green"] if dpnl >= 0 else C["red"]
    opnl_color = C["green"] if opnl >= 0 else C["red"]
    wr_color   = C["green"] if wr >= 0.5 else C["red"]

    # Open positions detail rows
    open_rows = ""
    for pos in live.get("open_detail", []):
        pc = pos["pnl_pct"]
        pc_color = C["green"] if pc >= 0 else C["red"]
        clamped  = max(-1.0, min(1.0, pc))
        half     = int(abs(clamped) * 50)
        bar_l    = 50 if pc >= 0 else 50 - half
        open_rows += f"""<div class="open-pos-row">
          <span style="font-family:monospace;color:{C['white']};font-weight:700;">{pos['symbol'][:20]}</span>
          <span style="color:{C['muted']};">{pos['qty']} × ${pos['cost']/max(pos['qty'],1):.2f}</span>
          <span style="color:{pc_color};font-weight:700;">{pc:+.1%} &nbsp;(${pos['pnl']:+,.2f})</span>
        </div>
        <div class="pnl-bar" style="margin:3px 0 6px;">
          <div class="pnl-fill" style="left:{bar_l}%;width:{half}%;background:{pc_color};"></div>
        </div>"""

    open_detail_html = (
        f'<div class="open-pos">{open_rows}</div>' if open_rows else ""
    )

    # Daily avg win/loss note
    today_note = ""
    if tw or tl:
        today_note = f'<div class="stat-sub">'
        if tw: today_note += f'avg win {tw_avg:+.1%}'
        if tw and tl: today_note += ' &nbsp;|&nbsp; '
        if tl: today_note += f'avg loss {tl_avg:+.1%}'
        today_note += '</div>'

    return f"""<div class="stats-bar">
  <div class="stat-tile">
    <div class="stat-label">PORTFOLIO VALUE</div>
    <div class="stat-big" style="color:{C['white']};">${pv:,.2f}</div>
    <div class="stat-sub">Buying power: ${bp:,.2f}</div>
  </div>
  <div class="stat-tile">
    <div class="stat-label">DAILY P&amp;L</div>
    <div class="stat-big" style="color:{dpnl_color};">{dpnl:+,.2f}</div>
    <div class="stat-sub" style="color:{dpnl_color};">{dpct:+.2%} today</div>
  </div>
  <div class="stat-tile">
    <div class="stat-label">OPEN P&amp;L &nbsp;·&nbsp; {opos} pos</div>
    <div class="stat-big" style="color:{opnl_color};">{opnl:+,.2f}</div>
    {open_detail_html}
  </div>
  <div class="stat-tile">
    <div class="stat-label">ALL-TIME</div>
    <div class="stat-big" style="color:{wr_color};">{wr:.0%}</div>
    <div class="stat-sub">{tw}W / {tl}L today &nbsp;·&nbsp; {at} total</div>
    {today_note}
  </div>
</div>"""


# ── Alert card renderers ────────────────────────────────────────────────────────

def _render_alert(a: dict) -> str:
    t = a.get("type", "")
    if t == "scan_recap":  return _render_scan(a)
    if t == "sl_tp_alert": return _render_sltp(a)
    if t == "eod_recap":   return _render_eod(a)
    return ""


def _render_scan(a: dict) -> str:
    ts      = _fmt_ts(a.get("timestamp"))
    sector  = a.get("sector", "—")
    bias    = a.get("sector_bias", "neutral")
    dry     = a.get("dry_run", False)
    entries = a.get("entries", [])
    counts  = a.get("counts", {})

    bias_color  = C["green"] if "bull" in bias.lower() else C["red"] if "bear" in bias.lower() else C["yellow"]
    badge_color = C["yellow"] if dry else C["accent"]
    mode        = "DRY RUN" if dry else "SCAN"

    stats = f"""<div class="stat-grid">
  {_stat(counts.get('executed',0), 'EXECUTED',  C['green']  if counts.get('executed') else C['muted'])}
  {_stat(counts.get('passed',0),   'RUNNER-UP', C['orange'] if counts.get('passed')   else C['muted'])}
  {_stat(counts.get('skipped',0),  'SKIPPED',   C['muted'])}
  {_stat(counts.get('rejected',0), 'REJECTED',  C['red']    if counts.get('rejected') else C['muted'])}
</div>"""

    rows = ""
    for e in entries:
        action  = e.get("action", "skip")
        status  = e.get("status", "skip")
        score   = e.get("bb_score", 0.5)
        cs      = e.get("contract_score", 0)
        prem    = e.get("premium")
        delta   = e.get("delta")
        gamma   = e.get("gamma")
        theta   = e.get("theta")
        vega    = e.get("vega")
        spread  = e.get("spread_pct")
        dte     = e.get("dte")
        reason  = e.get("rejection_reason", "")
        sym     = e.get("option_symbol", "")
        signals = e.get("signals", {})
        summary = e.get("score_summary", "")
        reasoning = e.get("reasoning", "")

        if "call" in action:  act_cls, act_txt = "act-call", "BUY CALL"
        elif "put" in action: act_cls, act_txt = "act-put",  "BUY PUT"
        else:                 act_cls, act_txt = "act-skip", action.upper().replace("_"," ")

        if status == "executed":   sc, st = C["green"],  "✓ EXECUTED"
        elif status == "passed":   sc, st = C["orange"], "● RUNNER-UP"
        elif status == "rejected": sc, st = C["red"],    "✕ REJECTED"
        else:                      sc, st = C["muted"],  "— SKIP"

        pct  = int(score * 100)
        fill = C["green"] if score >= 0.65 else C["yellow"] if score >= 0.45 else C["red"]

        meta = " &nbsp;·&nbsp; ".join(filter(None, [
            f"score {cs:.0f}/100"  if cs    else "",
            f"${prem:.2f}/c"       if prem  else "",
            f"Δ{delta:+.3f}"       if delta is not None else "",
            f"{dte}DTE"            if dte   else "",
            f'<span style="font-family:monospace;font-size:10px;">{sym}</span>'
                                   if sym and status == "executed" else "",
        ]))

        note = ""
        if reason and status in ("rejected", "passed"):
            border_c = C["red"] if status == "rejected" else C["orange"]
            note = f'<div class="note" style="border-color:{border_c};">{reason[:300]}</div>'

        analysis = _render_analysis_dropdown(signals, summary, reasoning, delta, gamma, theta, vega, spread)

        rows += f"""<div class="row">
  <div class="row-top">
    <div>
      <span class="ticker">{e.get('ticker','')}</span>
      <span class="act {act_cls}" style="margin-left:8px;">{act_txt}</span>
    </div>
    <span style="color:{sc};font-size:12px;font-weight:700;white-space:nowrap;margin-left:12px;">{st}</span>
  </div>
  <div class="score-bar"><div class="score-fill" style="width:{pct}%;background:{fill};"></div></div>
  <div style="display:flex;justify-content:space-between;color:{C['muted']};font-size:11px;margin-top:3px;">
    <span>BEAR &nbsp;&nbsp; NEUTRAL &nbsp;&nbsp; BULL</span>
    <span style="color:{fill};font-weight:700;">{score:.2f}</span>
  </div>
  <div style="color:{C['muted']};font-size:11px;margin-top:6px;">{meta}</div>
  {note}
  {analysis}
</div>"""

    return f"""<div class="card">
<div class="card-hdr">
  <div>
    <div class="card-type">📊 {mode}</div>
    <div class="card-title">{sector} &nbsp;<span style="color:{bias_color};font-size:13px;">{bias.upper()}</span></div>
  </div>
  <div style="text-align:right;">
    <span class="badge" style="color:{badge_color};border-color:{badge_color};background:{badge_color}22;">{mode}</span>
    <div class="ts" style="margin-top:6px;">{ts}</div>
  </div>
</div>
{stats}
<div style="margin-top:14px;">{rows}</div>
</div>"""


def _render_analysis_dropdown(
    signals: dict, summary: str, reasoning: str,
    delta, gamma, theta, vega, spread
) -> str:
    if not signals and not summary and not reasoning:
        return ""

    def _dir_color(d):
        return C["green"] if d == "bull" else C["red"] if d == "bear" else C["muted"]

    # ── TECHNICAL section ────────────────────────────────────────────────────
    tech_dir  = signals.get("tech_direction", "neutral")
    tech_conf = signals.get("tech_confidence", 0.0)
    tech_rsi  = signals.get("tech_rsi")
    tech_macd = signals.get("tech_macd")
    tech_rv   = signals.get("tech_rv")
    tech_atr  = signals.get("tech_atr_pct")
    tech_close = signals.get("tech_close")
    tech_ema20 = signals.get("tech_ema20")
    tech_ema50 = signals.get("tech_ema50")
    tech_ema200 = signals.get("tech_ema200")
    tech_vwap  = signals.get("tech_vwap")
    tech_above_vwap = signals.get("tech_above_vwap", False)
    tech_pattern = signals.get("tech_pattern", "none")
    tech_pattern_conf = signals.get("tech_pattern_conf", False)
    tech_confluences = signals.get("tech_confluences", [])
    tech_color = _dir_color(tech_dir)

    rsi_bar = ""
    if tech_rsi is not None:
        rsi_color = C["green"] if tech_rsi > 55 else C["red"] if tech_rsi < 45 else C["yellow"]
        rsi_bar = f"""<div style="margin-top:8px;">
  <div style="display:flex;justify-content:space-between;font-size:10px;color:{C['muted']};margin-bottom:3px;">
    <span>RSI(14)</span><span style="color:{rsi_color};font-weight:700;">{tech_rsi:.1f}</span>
  </div>
  <div class="score-bar"><div class="score-fill" style="width:{min(int(tech_rsi),100)}%;background:{rsi_color};"></div></div>
  <div style="display:flex;justify-content:space-between;color:{C['muted']};font-size:9px;margin-top:2px;"><span>0 oversold</span><span>30</span><span>70</span><span>100 overbought</span></div>
</div>"""

    ema_rows = ""
    if tech_close and tech_ema200:
        vs200 = "above" if tech_close > tech_ema200 else "below"
        c200  = C["green"] if tech_close > tech_ema200 else C["red"]
        ema_rows += f'<div style="font-size:11px;margin-top:6px;">Price <span style="color:{c200};font-weight:700;">{vs200}</span> EMA200 (${tech_ema200:.2f})'
        if tech_ema50:
            vs50 = "above" if tech_close > tech_ema50 else "below"
            c50  = C["green"] if tech_close > tech_ema50 else C["red"]
            ema_rows += f'  ·  <span style="color:{c50};">{vs50}</span> EMA50 (${tech_ema50:.2f})'
        ema_rows += "</div>"

    vwap_txt = ""
    if tech_vwap:
        vc = C["green"] if tech_above_vwap else C["red"]
        vwap_txt = f'<div style="font-size:11px;margin-top:4px;">VWAP: <span style="color:{vc};font-weight:700;">{"above" if tech_above_vwap else "below"}</span> ${tech_vwap:.2f}'
        if tech_macd is not None:
            mc = C["green"] if tech_macd > 0 else C["red"]
            vwap_txt += f'  ·  MACD hist: <span style="color:{mc};">{tech_macd:+.3f}</span>'
        vwap_txt += "</div>"

    rv_txt = ""
    if tech_rv is not None:
        rv_color = C["green"] if tech_rv >= 1.5 else C["red"] if tech_rv < 0.5 else C["muted"]
        rv_txt = f'<div style="font-size:11px;margin-top:4px;">Rel. Volume: <span style="color:{rv_color};font-weight:700;">{tech_rv:.2f}x</span>'
        if tech_atr is not None:
            rv_txt += f'  ·  ATR: <span style="color:{C["muted"]};">{tech_atr:.2f}%</span>'
        rv_txt += "</div>"

    pat_txt = ""
    if tech_pattern and tech_pattern != "none":
        pat_status = "CONFIRMED" if tech_pattern_conf else "PENDING"
        pat_color  = C["green"] if tech_pattern_conf else C["yellow"]
        pat_txt = f'<div style="font-size:11px;margin-top:4px;">Pattern: <span style="color:{C["white"]};">{tech_pattern.replace("_"," ").title()}</span> &nbsp;<span style="color:{pat_color};font-size:10px;font-weight:700;">{pat_status}</span></div>'

    conf_txt = ""
    if tech_confluences:
        bullets = "".join(f'<li style="margin-bottom:3px;">{c}</li>' for c in tech_confluences)
        conf_txt = f'<div style="font-size:10px;font-weight:700;letter-spacing:0.5px;color:{C["muted"]};margin-top:10px;margin-bottom:4px;">CONFLUENCES ({len(tech_confluences)})</div><ul style="margin:0;padding-left:16px;color:{C["text"]};font-size:11px;line-height:1.6;">{bullets}</ul>'

    tech_section = f"""<div class="agent-section">
  <div class="agent-section-hdr" style="color:{tech_color};">
    <span class="agent-section-name">TECHNICAL ANALYSIS</span>
    <span class="agent-section-badge" style="color:{tech_color};border-color:{tech_color};background:{tech_color}22;">{tech_dir.upper()} &nbsp;{tech_conf:.0%}</span>
  </div>
  {rsi_bar}
  {ema_rows}
  {vwap_txt}
  {rv_txt}
  {pat_txt}
  {conf_txt}
</div>"""

    # ── SENTIMENT section ────────────────────────────────────────────────────
    sent_score   = signals.get("sentiment_score", 0.0)
    sent_summary = signals.get("sentiment_summary", "")
    sent_themes  = signals.get("sentiment_themes", [])

    if sent_score >= 0.5:   sent_lbl, sent_d = "BULLISH",  "bull"
    elif sent_score >= 0.1: sent_lbl, sent_d = "SL. BULL", "bull"
    elif sent_score <= -0.5:sent_lbl, sent_d = "BEARISH",  "bear"
    elif sent_score <= -0.1:sent_lbl, sent_d = "SL. BEAR", "bear"
    else:                   sent_lbl, sent_d = "NEUTRAL",  "neutral"
    sent_color = _dir_color(sent_d)

    sent_pct  = int((sent_score + 1) / 2 * 100)
    sent_fill = C["green"] if sent_score > 0.1 else C["red"] if sent_score < -0.1 else C["yellow"]
    themes_html = ""
    if sent_themes:
        themes_html = '<div style="display:flex;gap:6px;flex-wrap:wrap;margin-top:8px;">' + "".join(
            f'<span style="font-size:10px;background:{C["card2"]};border:1px solid {C["border"]};border-radius:10px;padding:2px 8px;color:{C["muted"]};">{t}</span>'
            for t in sent_themes[:6]
        ) + "</div>"

    sent_section = f"""<div class="agent-section">
  <div class="agent-section-hdr" style="color:{sent_color};">
    <span class="agent-section-name">SENTIMENT</span>
    <span class="agent-section-badge" style="color:{sent_color};border-color:{sent_color};background:{sent_color}22;">{sent_lbl} &nbsp;{sent_score:+.2f}</span>
  </div>
  <div style="margin-top:8px;">
    <div class="score-bar"><div class="score-fill" style="width:{sent_pct}%;background:{sent_fill};"></div></div>
    <div style="display:flex;justify-content:space-between;color:{C['muted']};font-size:9px;margin-top:2px;"><span>-1.0 bearish</span><span>0</span><span>+1.0 bullish</span></div>
  </div>
  {f'<div style="font-size:12px;line-height:1.6;color:{C["text"]};margin-top:10px;">{sent_summary}</div>' if sent_summary else ''}
  {themes_html}
</div>"""

    # ── LLM ANALYSIS section ─────────────────────────────────────────────────
    llm_bias     = signals.get("llm_bias", "neutral")
    llm_conf     = signals.get("llm_confidence", 0.0)
    llm_pattern  = signals.get("llm_pattern", "")
    llm_analysis = signals.get("llm_analysis", "")
    llm_levels   = signals.get("llm_key_levels", [])
    llm_suitable = signals.get("llm_options_suitable", True)
    llm_note     = signals.get("llm_options_note", "")
    llm_color    = _dir_color(llm_bias)

    levels_html = ""
    if llm_levels:
        levels_html = '<div style="display:flex;gap:6px;flex-wrap:wrap;margin-top:8px;">' + "".join(
            f'<span style="font-size:11px;font-family:monospace;background:{C["card2"]};border:1px solid {C["border"]};border-radius:6px;padding:3px 8px;color:{C["accent"]};">${lvl:.2f}</span>'
            for lvl in llm_levels[:6]
        ) + "</div>"

    suitable_html = ""
    if not llm_suitable:
        suitable_html = f'<div style="margin-top:8px;padding:6px 10px;background:{C["red"]}18;border:1px solid {C["red"]}44;border-radius:6px;color:{C["red"]};font-size:11px;">⚠ Options not suitable: {llm_note}</div>'
    elif llm_note:
        suitable_html = f'<div style="margin-top:8px;font-size:11px;color:{C["muted"]};">{llm_note}</div>'

    llm_section = f"""<div class="agent-section">
  <div class="agent-section-hdr" style="color:{llm_color};">
    <span class="agent-section-name">LLM PRICE ACTION</span>
    <span class="agent-section-badge" style="color:{llm_color};border-color:{llm_color};background:{llm_color}22;">{llm_bias.upper()} &nbsp;{llm_conf:.0%}</span>
  </div>
  {f'<div style="font-size:11px;color:{C["muted"]};margin-top:6px;">Pattern: <span style="color:{C["white"]};">{llm_pattern.replace("_"," ").title()}</span></div>' if llm_pattern and llm_pattern != "none" else ''}
  {f'<div style="font-size:12px;line-height:1.6;color:{C["text"]};margin-top:8px;">{llm_analysis}</div>' if llm_analysis else ''}
  {f'<div style="font-size:10px;font-weight:700;letter-spacing:0.5px;color:{C["muted"]};margin-top:10px;margin-bottom:4px;">KEY PRICE LEVELS</div>{levels_html}' if levels_html else ''}
  {suitable_html}
</div>"""

    # ── OPTIONS section ──────────────────────────────────────────────────────
    opts_strat    = signals.get("options_strategy", "skip")
    opts_iv_rank  = signals.get("options_iv_rank")
    opts_pc       = signals.get("options_pc_ratio")
    opts_mp       = signals.get("options_max_pain")
    opts_skew     = signals.get("options_iv_skew")
    opts_rsn      = signals.get("options_reasoning", "")
    opts_color    = C["green"] if "call" in opts_strat else C["red"] if "put" in opts_strat else C["muted"]
    opts_label    = opts_strat.replace("_"," ").upper() if opts_strat != "skip" else "NO SIGNAL"

    iv_bar = ""
    if opts_iv_rank is not None:
        iv_color = C["red"] if opts_iv_rank > 60 else C["yellow"] if opts_iv_rank > 30 else C["green"]
        iv_bar = f"""<div style="margin-top:8px;">
  <div style="display:flex;justify-content:space-between;font-size:10px;color:{C['muted']};margin-bottom:3px;">
    <span>IV RANK</span><span style="color:{iv_color};font-weight:700;">{opts_iv_rank:.1f}</span>
  </div>
  <div class="score-bar"><div class="score-fill" style="width:{min(int(opts_iv_rank),100)}%;background:{iv_color};"></div></div>
  <div style="display:flex;justify-content:space-between;color:{C['muted']};font-size:9px;margin-top:2px;"><span>0 cheap</span><span>80 skip gate</span><span>100 expensive</span></div>
</div>"""

    opts_stats = []
    if opts_pc  is not None: opts_stats.append(f"P/C Ratio: <span style=\"color:{C['text']};font-weight:700;\">{opts_pc:.2f}</span>")
    if opts_mp  is not None: opts_stats.append(f"Max Pain: <span style=\"color:{C['accent']};font-weight:700;\">${opts_mp:.2f}</span>")
    if opts_skew is not None:
        sk_color = C["red"] if opts_skew > 0 else C["green"]
        sk_lbl   = "bearish lean" if opts_skew > 0 else "bullish lean"
        opts_stats.append(f"IV Skew: <span style=\"color:{sk_color};font-weight:700;\">{opts_skew:+.2f}% ({sk_lbl})</span>")
    opts_stats_html = '<div style="font-size:11px;line-height:2;margin-top:8px;color:{};"> '.format(C["muted"]) + "<br>".join(opts_stats) + "</div>" if opts_stats else ""

    # Greeks row
    greeks = []
    if delta  is not None: greeks.append(f"Δ {delta:+.3f}")
    if gamma  is not None: greeks.append(f"Γ {gamma:.5f}")
    if theta  is not None: greeks.append(f"Θ {theta:+.3f}")
    if vega   is not None: greeks.append(f"ν {vega:.3f}")
    if spread is not None: greeks.append(f"Spd {spread:.1%}")
    greeks_html = ""
    if greeks:
        greeks_html = '<div style="font-size:10px;font-weight:700;letter-spacing:0.5px;color:{};margin-top:10px;margin-bottom:6px;">CONTRACT GREEKS</div>'.format(C["muted"])
        greeks_html += '<div class="greeks-row">' + "".join(
            f'<span class="greek">{g}</span>' for g in greeks
        ) + "</div>"

    opts_section = f"""<div class="agent-section">
  <div class="agent-section-hdr" style="color:{opts_color};">
    <span class="agent-section-name">OPTIONS SIGNALS</span>
    <span class="agent-section-badge" style="color:{opts_color};border-color:{opts_color};background:{opts_color}22;">{opts_label}</span>
  </div>
  {iv_bar}
  {opts_stats_html}
  {f'<div style="font-size:12px;line-height:1.6;color:{C["muted"]};margin-top:8px;">{opts_rsn}</div>' if opts_rsn else ''}
  {greeks_html}
</div>"""

    # ── Score summary + orchestrator reasoning ────────────────────────────────
    summary_html = ""
    if summary:
        summary_html = f'<div class="summary-box">{summary}</div>'

    reasoning_html = ""
    if reasoning:
        reasoning_html = f"""<div style="font-size:10px;font-weight:700;letter-spacing:0.5px;color:{C['muted']};margin-bottom:6px;">ORCHESTRATOR REASONING</div>
<div class="reasoning-box">{reasoning}</div>"""

    return f"""<details>
  <summary></summary>
  <div class="analysis-wrap">
    {tech_section}
    {sent_section}
    {llm_section}
    {opts_section}
    {summary_html}
    {reasoning_html}
  </div>
</details>"""


def _render_sltp(a: dict) -> str:
    ts      = _fmt_ts(a.get("timestamp"))
    signals = a.get("signals", [])
    dry     = a.get("dry_run", False)
    mode    = "DRY RUN" if dry else "LIVE"
    badge_c = C["yellow"] if dry else C["red"]

    rows = ""
    for s in signals:
        sym    = s.get("symbol","")
        action = s.get("action","hold")
        pnl    = s.get("pnl_pct", 0.0)
        stop   = s.get("stop_threshold", -0.40)
        target = s.get("target_threshold", 0.75)
        dte    = s.get("dte")
        rsn    = s.get("reasoning", "")

        color, label = {
            "stop":   (C["red"],    "STOP LOSS"),
            "target": (C["green"],  "TAKE PROFIT"),
            "trail":  (C["orange"], "TRAILING"),
            "hold":   (C["muted"],  "HOLDING"),
        }.get(action, (C["muted"], action.upper()))

        pnl_color = C["green"] if pnl >= 0 else C["red"]
        clamped   = max(-1.0, min(1.0, pnl))
        half      = int(abs(clamped) * 50)
        bar_left  = 50 if pnl >= 0 else 50 - half
        dte_txt   = f"&nbsp;·&nbsp; {dte}DTE" if dte is not None else ""

        rows += f"""<div class="row">
  <div class="row-top">
    <div>
      <span class="ticker">{sym}</span>
      <div style="color:{pnl_color};font-size:20px;font-weight:800;margin-top:4px;">{pnl:+.1%}</div>
      <div class="pnl-bar">
        <div class="pnl-fill" style="left:{bar_left}%;width:{half}%;background:{pnl_color};"></div>
      </div>
      <div style="color:{C['muted']};font-size:11px;margin-top:4px;">
        stop {stop:.0%} &nbsp;·&nbsp; target {target:.0%}{dte_txt}
      </div>
      {f'<div style="color:{C[chr(109)+chr(117)+chr(116)+chr(101)+chr(100)]};font-size:11px;margin-top:6px;">{rsn}</div>' if rsn else ''}
    </div>
    <span class="act" style="color:{color};border-color:{color};background:{color}22;white-space:nowrap;align-self:flex-start;">{label}</span>
  </div>
</div>"""

    return f"""<div class="card">
<div class="card-hdr">
  <div><div class="card-type">⚡ INTRADAY ALERT</div><div class="card-title">{len(signals)} position(s)</div></div>
  <div style="text-align:right;">
    <span class="badge" style="color:{badge_c};border-color:{badge_c};background:{badge_c}22;">{mode}</span>
    <div class="ts" style="margin-top:6px;">{ts}</div>
  </div>
</div>
{rows}
</div>"""


def _render_eod(a: dict) -> str:
    ts        = _fmt_ts(a.get("timestamp"))
    positions = a.get("positions", [])
    dry       = a.get("dry_run", False)
    stats     = a.get("stats", {})
    mode      = "DRY RUN" if dry else "LIVE"

    rows = ""
    for p in positions:
        sym     = p.get("symbol","")
        pnl     = p.get("pnl_pct", 0.0)
        pnl_usd = p.get("pnl_usd")
        color   = C["green"] if pnl >= 0 else C["red"]
        tag     = "WIN" if pnl >= 0 else "LOSS"
        usd_str = f" (${pnl_usd:+,.2f})" if pnl_usd is not None else ""
        clamped = max(-1.0, min(1.0, pnl))
        half    = int(abs(clamped) * 50)
        bar_l   = 50 if pnl >= 0 else 50 - half

        rows += f"""<div class="row">
  <div class="row-top">
    <span class="ticker">{sym}</span>
    <div>
      <span style="color:{color};font-size:16px;font-weight:700;">{pnl:+.1%}{usd_str}</span>
      &nbsp;
      <span class="act" style="color:{color};border-color:{color};background:{color}22;">{tag}</span>
    </div>
  </div>
  <div class="pnl-bar" style="margin-top:6px;">
    <div class="pnl-fill" style="left:{bar_l}%;width:{half}%;background:{color};"></div>
  </div>
</div>"""

    if not rows:
        rows = f'<div style="color:{C["muted"]};padding:16px 0;text-align:center;">No positions closed today</div>'

    stats_html = ""
    if stats:
        wr   = stats.get("all_time_winrate", 0)
        wr_c = C["green"] if wr >= 0.5 else C["red"]
        tw   = stats.get("today_wins", 0)
        tl   = stats.get("today_losses", 0)
        at   = stats.get("all_time_trades", 0)
        tw_avg = stats.get("today_avg_win", 0) or 0
        tl_avg = stats.get("today_avg_loss", 0) or 0
        stats_html = f"""<div class="stat-grid" style="margin-top:14px;">
  {_stat(f'{tw}W', 'TODAY WINS',   C['green'])}
  {_stat(f'{tl}L', 'TODAY LOSSES', C['red'])}
  {_stat(f'{wr:.0%}', 'WIN RATE',  wr_c)}
  {_stat(at, 'ALL-TIME',           C['accent'])}
</div>
<div style="color:{C['muted']};font-size:11px;margin-top:8px;text-align:center;">
  avg win {tw_avg:+.1%} &nbsp;·&nbsp; avg loss {tl_avg:+.1%}
</div>"""

    return f"""<div class="card">
<div class="card-hdr">
  <div><div class="card-type">🔔 END OF DAY</div><div class="card-title">{len(positions)} position(s) closed</div></div>
  <div style="text-align:right;">
    <span class="badge" style="color:{C['purple']};border-color:{C['purple']};background:{C['purple']}22;">{mode}</span>
    <div class="ts" style="margin-top:6px;">{ts}</div>
  </div>
</div>
{rows}
{stats_html}
</div>"""


# ── Helpers ────────────────────────────────────────────────────────────────────

def _stat(val, label: str, color: str) -> str:
    return f"""<div class="stat-box"><div class="stat-val" style="color:{color};">{val}</div><div class="stat-lbl">{label}</div></div>"""


def _fmt_ts(ts: str | None) -> str:
    if not ts:
        return "—"
    try:
        dt = datetime.fromisoformat(ts)
        return dt.strftime("%-I:%M %p &nbsp;·&nbsp; %b %-d")
    except Exception:
        return str(ts)[:16]


# ── Entry point ────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    pid_file = os.path.join(os.path.dirname(__file__), "..", "dashboard.pid")
    with open(pid_file, "w") as f:
        f.write(str(os.getpid()))
    print(f"Dashboard: http://0.0.0.0:{PORT}")
    print(f"Login: {DASHBOARD_USER} / {DASHBOARD_PASS}")
    app.run(host="0.0.0.0", port=PORT, debug=False)
