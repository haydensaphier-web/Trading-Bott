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
import re
import sys
from datetime import date, datetime, timedelta

# Make bot modules importable
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from flask import Flask, redirect, render_template_string, request, session, url_for
from config import ET

DASHBOARD_USER = os.getenv("DASHBOARD_USER", "Hayden")
DASHBOARD_PASS = os.getenv("DASHBOARD_PASS", "Saphier")
PORT           = int(os.getenv("DASHBOARD_PORT", "8080"))
SECRET_KEY     = os.getenv("DASHBOARD_SECRET", "tb-secret-2024-xk9")
LOG_FILE       = os.path.join(os.path.dirname(__file__), "..", "alerts", "alerts_log.json")

app            = Flask(__name__)
app.secret_key = SECRET_KEY

C = {
    "bg":     "#0b0e11",
    "card":   "#131720",
    "card2":  "#1a1f2e",
    "border": "#1e2636",
    "text":   "#c8ccd4",
    "muted":  "#5d6577",
    "green":  "#00d26a",
    "red":    "#ff4757",
    "orange": "#ff9f43",
    "yellow": "#feca57",
    "blue":   "#4da6ff",
    "purple": "#a55eea",
    "white":  "#eef0f4",
    "accent": "#00d26a",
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
    alerts        = _load_alerts()
    live          = _get_live_stats()
    positions     = _get_positions_detail()
    closed_trades = _get_closed_trades()
    now           = datetime.now(ET)
    return _render_page(alerts, now, live, positions, closed_trades)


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


@app.route("/api/positions")
def api_positions():
    if not _logged_in():
        return {"error": "unauthorized"}, 401
    return json.dumps(_get_positions_detail(), default=str), 200, {"Content-Type": "application/json"}


@app.route("/api/strategy-stats")
def api_strategy_stats():
    if not _logged_in():
        return {"error": "unauthorized"}, 401
    return json.dumps(_load_strategy_stats(), default=str), 200, {"Content-Type": "application/json"}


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


# ── OCC symbol parser ──────────────────────────────────────────────────────────

def _parse_occ_symbol(symbol: str) -> dict:
    """Parse OCC option symbol e.g. AVGO260311C00350000 → dict of fields."""
    m = re.match(r'^([A-Z]+)(\d{2})(\d{2})(\d{2})([CP])(\d{8})$', symbol)
    if not m:
        return {}
    ticker, yy, mm, dd, opt_type, strike_raw = m.groups()
    expiry = f"20{yy}-{mm}-{dd}"
    strike = int(strike_raw) / 1000
    try:
        exp_date = date(int(f"20{yy}"), int(mm), int(dd))
        dte = (exp_date - date.today()).days
    except Exception:
        dte = None
    return {"ticker": ticker, "expiry": expiry, "opt_type": opt_type, "strike": strike, "dte": dte}


# ── Open positions detail ───────────────────────────────────────────────────────

TRADES_FILE  = os.path.join(os.path.dirname(__file__), "..", "performance", "trades.json")
STATS_FILE   = os.path.join(os.path.dirname(__file__), "..", "performance", "strategy_stats.json")


def _sig(p: float) -> str:
    if p < 0.001: return "***"
    if p < 0.01:  return "**"
    if p < 0.05:  return "*"
    if p < 0.10:  return "~"
    return "ns"


def _load_strategy_stats() -> dict:
    try:
        if os.path.exists(STATS_FILE):
            with open(STATS_FILE) as f:
                return json.load(f)
    except Exception:
        pass
    return {}


def _load_trades() -> list:
    if not os.path.exists(TRADES_FILE):
        return []
    try:
        with open(TRADES_FILE) as f:
            return json.load(f)
    except Exception:
        return []


def _get_closed_trades() -> list:
    """Return closed (non-cancelled) trades, newest first."""
    trades = _load_trades()
    closed = [t for t in trades if t.get("closed") and t.get("outcome") not in (None, "cancelled")]
    return sorted(
        closed,
        key=lambda t: ((t.get("close_date") or ""), (t.get("open_time") or "")),
        reverse=True,
    )


def _get_positions_detail() -> list:
    """Return enriched open positions: Alpaca live data + parsed OCC + trades.json metadata."""
    try:
        from broker.alpaca_client import AlpacaClient
        positions = AlpacaClient().get_open_positions()
    except Exception as e:
        return [{"error": str(e)}]

    trades_index = {t["option_symbol"]: t for t in _load_trades() if "option_symbol" in t}

    result = []
    for p in positions:
        sym    = p.symbol
        parsed = _parse_occ_symbol(sym)
        trade  = trades_index.get(sym, {})

        current_price = float(p.current_price)
        avg_entry     = float(p.avg_entry_price)
        qty           = int(float(p.qty))
        cost_basis    = float(p.cost_basis)
        market_value  = float(p.market_value)
        unreal_pl     = float(p.unrealized_pl)
        unreal_plpc   = float(p.unrealized_plpc)
        change_today  = float(p.change_today)
        lastday_price = float(p.lastday_price)

        result.append({
            "symbol":          sym,
            "ticker":          parsed.get("ticker", sym),
            "opt_type":        parsed.get("opt_type", "?"),
            "strike":          parsed.get("strike"),
            "expiry":          parsed.get("expiry"),
            "dte":             parsed.get("dte"),
            "contracts":       qty,
            "entry_price":     avg_entry,
            "current_price":   current_price,
            "lastday_price":   lastday_price,
            "cost_basis":      cost_basis,
            "market_value":    market_value,
            "unrealized_pl":   unreal_pl,
            "unrealized_plpc": unreal_plpc,
            "change_today":    change_today,
            "open_date":       trade.get("open_date"),
            "action":          trade.get("action", ""),
            "entry_delta":     trade.get("delta"),
            "entry_theta":     trade.get("theta"),
            "entry_gamma":     trade.get("gamma"),
            "entry_vega":      trade.get("vega"),
            "bull_bear_score": trade.get("bull_bear_score"),
        })
    return result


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
<link href="https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&display=swap" rel="stylesheet">
<style>
* { box-sizing: border-box; margin: 0; padding: 0; }
html, body { height: 100%; background: {{ C.bg }}; font-family: 'Plus Jakarta Sans', system-ui, sans-serif; display: flex; align-items: center; justify-content: center; -webkit-font-smoothing: antialiased; }
.card { position: relative; z-index: 1; background: {{ C.card }}; border: 1px solid {{ C.border }}; border-radius: 20px; padding: 40px 36px 36px; width: 100%; max-width: 400px; }
.logo { display: flex; align-items: center; gap: 14px; margin-bottom: 28px; }
.logo-icon { width: 48px; height: 48px; border-radius: 50%; background: {{ C.green }}; display: flex; align-items: center; justify-content: center; font-size: 22px; flex-shrink: 0; }
.logo-text h1 { font-size: 20px; font-weight: 800; color: {{ C.white }}; }
.logo-text p { font-size: 12px; color: {{ C.muted }}; margin-top: 2px; }
label { display: block; font-size: 12px; font-weight: 600; color: {{ C.muted }}; margin-bottom: 6px; margin-top: 20px; }
input { width: 100%; background: {{ C.bg }}; border: 1px solid {{ C.border }}; border-radius: 12px; padding: 13px 16px; color: {{ C.white }}; font-size: 14px; font-family: inherit; font-weight: 500; outline: none; transition: border-color 0.2s; }
input:focus { border-color: {{ C.green }}; }
input::placeholder { color: {{ C.muted }}60; }
.error { margin-top: 16px; padding: 12px 16px; background: {{ C.red }}12; border: 1px solid {{ C.red }}25; border-radius: 12px; color: {{ C.red }}; font-size: 13px; font-weight: 600; text-align: center; }
button { width: 100%; margin-top: 24px; padding: 14px; background: {{ C.green }}; border: none; border-radius: 12px; color: {{ C.bg }}; font-size: 14px; font-weight: 700; font-family: inherit; cursor: pointer; transition: opacity 0.15s, transform 0.1s; }
button:hover { opacity: 0.9; }
button:active { transform: scale(0.985); }
.footer { text-align: center; margin-top: 28px; font-size: 11px; color: {{ C.muted }}50; line-height: 1.8; }
</style></head><body>
<div class="card">
  <div class="logo">
    <div class="logo-icon">📈</div>
    <div class="logo-text">
      <h1>Welcome back</h1>
      <p>Sign in to your trading dashboard</p>
    </div>
  </div>
  <form method="POST">
    <label>Username</label>
    <input type="text" name="username" placeholder="Enter username" autofocus autocomplete="off">
    <label>Password</label>
    <input type="password" name="password" placeholder="Enter password">
    {% if error %}<div class="error">{{ error }}</div>{% endif %}
    <button type="submit">Sign In</button>
  </form>
  <div class="footer">Paper Trading &middot; Not Financial Advice<br>Powered by Claude + Alpaca</div>
</div></body></html>"""


# ── Dashboard render ───────────────────────────────────────────────────────────

def _render_page(alerts: list, now: datetime, live: dict, positions: list, closed_trades: list) -> str:
    strategy_stats = _load_strategy_stats()
    alert_html = "".join(_render_alert(a) for a in alerts) if alerts else (
        f'<div class="empty">No alerts yet — bot will populate this page on the next scan.</div>'
    )

    return f"""<!DOCTYPE html>
<html><head>
<meta charset="UTF-8"><meta name="viewport" content="width=device-width,initial-scale=1.0">
<meta http-equiv="refresh" content="30">
<title>Trading Bot</title>
<link href="https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&family=Space+Mono:wght@400;700&display=swap" rel="stylesheet">
<style>
* {{ box-sizing: border-box; margin: 0; padding: 0; }}
body {{ background:{C['bg']}; color:{C['text']}; font-family:'Plus Jakarta Sans',system-ui,sans-serif; font-size:14px; -webkit-font-smoothing:antialiased; }}
.wrap {{ max-width:820px; margin:0 auto; padding:20px 16px 48px; }}
@media(min-width:640px) {{ .wrap {{ padding:24px 28px 48px; }} }}

/* Top bar */
.topbar {{ display:flex; justify-content:space-between; align-items:center; padding-bottom:24px; }}
.topbar-left {{ display:flex; align-items:center; gap:12px; }}
.topbar-logo {{ width:32px; height:32px; border-radius:50%; background:{C['green']}; display:flex; align-items:center; justify-content:center; font-size:16px; flex-shrink:0; }}
.topbar-brand {{ font-size:16px; font-weight:800; color:{C['white']}; }}
.topbar-right {{ display:flex; align-items:center; gap:16px; }}
.topbar-time {{ font-size:12px; color:{C['muted']}; }}
.live-pill {{ display:inline-flex; align-items:center; gap:6px; font-size:11px; font-weight:700; color:{C['green']}; background:{C['green']}12; padding:4px 12px 4px 10px; border-radius:100px; }}
.live-pill::before {{ content:''; width:6px; height:6px; border-radius:50%; background:{C['green']}; animation:blink 2s ease-in-out infinite; }}
@keyframes blink {{ 0%,100% {{ opacity:1; }} 50% {{ opacity:.25; }} }}
.badge {{ border-radius:100px; padding:3px 12px; font-size:10px; font-weight:700; white-space:nowrap; }}
.logout {{ color:{C['muted']}; font-size:12px; text-decoration:none; transition:color 0.15s; }}
.logout:hover {{ color:{C['text']}; }}

/* Stats bar */
.stats-bar {{ display:grid; grid-template-columns:repeat(2,1fr); gap:10px; margin-bottom:20px; }}
@media(min-width:560px) {{ .stats-bar {{ grid-template-columns:repeat(4,1fr); }} }}
.stat-tile {{ background:{C['card']}; border:1px solid {C['border']}; border-radius:16px; padding:18px 20px; }}
.stat-label {{ font-size:11px; font-weight:600; color:{C['muted']}; margin-bottom:8px; }}
.stat-big {{ font-size:22px; font-weight:800; line-height:1.1; letter-spacing:-0.3px; font-feature-settings:'tnum'; }}
.stat-sub {{ font-size:11px; color:{C['muted']}; margin-top:6px; font-weight:500; }}

/* Open positions detail */
.open-pos {{ background:{C['bg']}; border-radius:10px; padding:10px; margin-top:10px; }}
.open-pos-row {{ display:flex; justify-content:space-between; padding:5px 0; font-size:12px; border-bottom:1px solid {C['border']}60; }}
.open-pos-row:last-child {{ border-bottom:none; }}

/* Alert cards */
.card {{ background:{C['card']}; border:1px solid {C['border']}; border-radius:16px; padding:20px; margin-bottom:12px; transition:border-color 0.15s; }}
.card:hover {{ border-color:{C['border']}cc; }}
.card-hdr {{ display:flex; justify-content:space-between; align-items:flex-start; margin-bottom:14px; }}
.card-type {{ font-size:10px; font-weight:700; letter-spacing:0.8px; color:{C['muted']}; }}
.card-title {{ font-size:16px; font-weight:700; color:{C['white']}; margin-top:3px; }}
.ts {{ color:{C['muted']}; font-size:11px; font-family:'Space Mono',monospace; }}
.stat-grid {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(76px,1fr)); gap:10px; margin-top:12px; }}
.stat-box {{ background:{C['bg']}; border-radius:12px; padding:12px; text-align:center; }}
.stat-val {{ font-size:22px; font-weight:800; font-feature-settings:'tnum'; }}
.stat-lbl {{ font-size:9px; font-weight:700; letter-spacing:0.5px; color:{C['muted']}; margin-top:3px; }}

/* Ticker rows */
.row {{ padding:14px 0; border-bottom:1px solid {C['border']}60; }}
.row:last-child {{ border-bottom:none; }}
.row-top {{ display:flex; justify-content:space-between; align-items:center; }}
.ticker {{ font-size:15px; font-weight:800; color:{C['white']}; letter-spacing:0.3px; }}
.act {{ border-radius:100px; padding:3px 12px; font-size:10px; font-weight:700; letter-spacing:0.3px; }}
.act-call {{ color:{C['green']}; background:{C['green']}15; }}
.act-put  {{ color:{C['red']};   background:{C['red']}15; }}
.act-skip {{ color:{C['muted']}; background:{C['muted']}15; }}
.score-bar {{ background:{C['border']}; border-radius:100px; height:4px; margin:8px 0 4px; overflow:hidden; }}
.score-fill {{ height:4px; border-radius:100px; transition:width 0.4s cubic-bezier(.25,.46,.45,.94); }}
.pnl-bar {{ background:{C['border']}; border-radius:100px; height:4px; position:relative; overflow:hidden; margin-top:6px; }}
.pnl-fill {{ position:absolute; top:0; height:4px; border-radius:100px; }}

/* Analysis dropdown */
details {{ margin-top:10px; }}
details > summary {{ cursor:pointer; color:{C['muted']}; font-size:11px; font-weight:700; letter-spacing:0.5px; list-style:none; padding:6px 0 4px; user-select:none; }}
details > summary::-webkit-details-marker {{ display:none; }}
details > summary::before {{ content:'\25B6  View Analysis'; }}
details[open] > summary::before {{ content:'\25BC  Hide Analysis'; color:{C['green']}; }}
.analysis-wrap {{ margin-top:10px; background:{C['bg']}; border:1px solid {C['border']}; border-radius:16px; padding:14px; display:flex; flex-direction:column; gap:8px; }}
.agent-section {{ background:{C['card']}; border:1px solid {C['border']}; border-radius:12px; padding:14px 16px; }}
.agent-section-hdr {{ display:flex; justify-content:space-between; align-items:center; margin-bottom:4px; }}
.agent-section-name {{ font-size:10px; font-weight:800; letter-spacing:0.8px; }}
.agent-section-badge {{ font-size:11px; font-weight:700; font-family:'Space Mono',monospace; }}
.greeks-row {{ display:flex; gap:8px; flex-wrap:wrap; }}
.greek {{ background:{C['bg']}; border:1px solid {C['border']}; border-radius:100px; padding:3px 10px; font-size:11px; font-family:'Space Mono',monospace; color:{C['text']}; font-weight:500; }}
.summary-box {{ background:{C['card2']}; border-radius:12px; padding:12px 14px; font-size:12px; line-height:1.6; color:{C['text']}; border-left:3px solid {C['green']}; }}
.reasoning-box {{ background:{C['card']}; border-radius:12px; padding:12px 14px; font-size:12px; line-height:1.7; color:{C['muted']}; }}
.note {{ background:{C['card']}; border-radius:8px; padding:10px 14px; margin-top:8px; font-size:12px; line-height:1.6; color:{C['muted']}; border-left:3px solid; }}

.empty {{ text-align:center; padding:60px 20px; color:{C['muted']}; font-size:14px; }}
.footer {{ text-align:center; color:{C['muted']}50; font-size:11px; padding:24px 0 8px; font-weight:500; }}

/* Tabs */
.tabs {{ display:flex; gap:4px; margin-bottom:20px; background:{C['card']}; border:1px solid {C['border']}; border-radius:12px; padding:4px; }}
.tab-btn {{ flex:1; padding:10px 0; background:transparent; border:none; border-radius:8px; color:{C['muted']}; font-size:13px; font-weight:600; cursor:pointer; font-family:inherit; transition:all 0.15s; display:flex; align-items:center; justify-content:center; gap:8px; }}
.tab-btn.active {{ background:{C['card2']}; color:{C['white']}; }}
.tab-btn:hover:not(.active) {{ color:{C['text']}; }}
.tab-pane {{ display:none; }}
.tab-pane.active {{ display:block; }}

/* Position cards */
.pos-card {{ background:{C['card']}; border:1px solid {C['border']}; border-radius:16px; padding:20px; margin-bottom:12px; transition:border-color 0.15s; }}
.pos-card:hover {{ border-color:{C['border']}cc; }}
.pos-top {{ display:flex; justify-content:space-between; align-items:flex-start; margin-bottom:14px; }}
.pos-ticker {{ font-size:22px; font-weight:800; color:{C['white']}; letter-spacing:-0.3px; }}
.pos-pnl {{ text-align:right; }}
.pos-grid {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(120px,1fr)); gap:10px; margin-top:14px; }}
.pos-cell {{ background:{C['bg']}; border-radius:12px; padding:14px 16px; }}
.pos-cell-lbl {{ font-size:10px; font-weight:700; color:{C['muted']}; margin-bottom:6px; text-transform:uppercase; letter-spacing:0.5px; }}
.pos-cell-val {{ font-size:14px; font-weight:700; font-feature-settings:'tnum'; }}
.greeks-row {{ display:flex; gap:8px; flex-wrap:wrap; margin-top:12px; }}
.greek {{ background:{C['bg']}; border:1px solid {C['border']}; border-radius:100px; padding:3px 10px; font-size:11px; font-family:'Space Mono',monospace; color:{C['text']}; }}

/* Entrance animation */
@keyframes fadeUp {{ from {{ opacity:0; transform:translateY(12px); }} to {{ opacity:1; transform:translateY(0); }} }}
.card, .pos-card {{ animation:fadeUp 0.35s cubic-bezier(.25,.46,.45,.94) both; }}
</style></head>
<body><div class="wrap">

<div class="topbar">
  <div class="topbar-left">
    <div class="topbar-logo">📈</div>
    <span class="topbar-brand">Trading Bot</span>
  </div>
  <div class="topbar-right">
    <span class="topbar-time">{now.strftime('%a, %b %-d')} &middot; {now.strftime('%-I:%M %p ET')}</span>
    <span class="live-pill">Live</span>
    <a href="/logout" class="logout">Sign out</a>
  </div>
</div>

{_render_live_stats(live)}

<div class="tabs">
  <button class="tab-btn active" onclick="switchTab('activity',this)">Activity</button>
  <button class="tab-btn" onclick="switchTab('positions',this)">Positions <span style="background:{C['green']}18;color:{C['green']};border-radius:100px;padding:2px 8px;font-size:11px;font-weight:700;">{len(positions)}</span></button>
  <button class="tab-btn" onclick="switchTab('closed',this)">Closed <span style="background:{C['blue']}18;color:{C['blue']};border-radius:100px;padding:2px 8px;font-size:11px;font-weight:700;">{len(closed_trades)}</span></button>
  <button class="tab-btn" onclick="switchTab('analysis',this)">Analysis</button>
</div>

<div id="tab-activity" class="tab-pane active">
{alert_html}
<div class="footer">Auto-refreshes every 30s &nbsp;·&nbsp; {len(alerts)} alerts logged</div>
</div>

<div id="tab-positions" class="tab-pane">
{_render_positions_tab(positions)}
<div class="footer">Auto-refreshes every 30s</div>
</div>

<div id="tab-closed" class="tab-pane">
{_render_closed_tab(closed_trades)}
</div>

<div id="tab-analysis" class="tab-pane">
{_render_analysis_tab(strategy_stats)}
</div>

<script>
function switchTab(name, btn) {{
  document.querySelectorAll('.tab-pane').forEach(p => p.classList.remove('active'));
  document.querySelectorAll('.tab-btn').forEach(b => b.classList.remove('active'));
  document.getElementById('tab-' + name).classList.add('active');
  btn.classList.add('active');
  localStorage.setItem('activeTab', name);
}}
(function() {{
  var t = localStorage.getItem('activeTab');
  if (t) {{
    var btn = document.querySelector('.tab-btn[onclick*="' + t + '"]');
    if (btn) switchTab(t, btn);
  }}
}})();
</script>
</div></body></html>"""


def _render_positions_tab(positions: list) -> str:
    if not positions:
        return f'<div class="empty">No open positions.</div>'
    if len(positions) == 1 and positions[0].get("error"):
        return f'<div class="empty">Could not load positions: {positions[0]["error"]}</div>'

    cards = ""
    for p in positions:
        ticker    = p["ticker"]
        opt_type  = p["opt_type"]          # "C" or "P"
        strike    = p["strike"]
        expiry    = p.get("expiry", "—")
        dte       = p.get("dte")
        contracts = p["contracts"]
        entry     = p["entry_price"]
        cur       = p["current_price"]
        lastday   = p["lastday_price"]
        cost      = p["cost_basis"]
        mktval    = p["market_value"]
        upl       = p["unrealized_pl"]
        uplpc     = p["unrealized_plpc"]
        chg       = p["change_today"]
        action    = p.get("action", "")
        open_date = p.get("open_date", "—")
        bb_score  = p.get("bull_bear_score")

        is_call    = opt_type == "C"
        type_label = "CALL" if is_call else "PUT"
        type_color = C["green"] if is_call else C["red"]
        pnl_color  = C["green"] if upl >= 0 else C["red"]
        chg_color  = C["green"] if chg >= 0 else C["red"]

        # P&L progress bar (centred at 0, ±40% = full bar)
        clamped  = max(-0.40, min(0.75, uplpc))
        half_pct = int(abs(clamped) / 0.40 * 50)
        bar_left = 50 if uplpc >= 0 else 50 - half_pct

        # DTE color
        dte_color = C["red"] if dte is not None and dte <= 3 else C["yellow"] if dte is not None and dte <= 7 else C["accent"]
        dte_str   = f"{dte} DTE" if dte is not None else "— DTE"

        # Stop / target markers
        stop_val   = entry * (1 - 0.40)
        target_val = entry * (1 + 0.75)

        # Greeks from trade entry
        delta = p.get("entry_delta")
        theta = p.get("entry_theta")
        gamma = p.get("entry_gamma")
        vega  = p.get("entry_vega")
        greeks_html = ""
        greeks = []
        if delta is not None: greeks.append(f"Δ {delta:+.3f}")
        if gamma is not None: greeks.append(f"Γ {gamma:.5f}")
        if theta is not None: greeks.append(f"Θ {theta:+.3f}")
        if vega  is not None: greeks.append(f"ν {vega:.3f}")
        if greeks:
            greeks_html = '<div class="greeks-row">' + "".join(
                f'<span class="greek">{g}</span>' for g in greeks
            ) + "</div>"

        bb_html = ""
        if bb_score is not None:
            bb_fill  = C["green"] if bb_score >= 0.65 else C["yellow"] if bb_score >= 0.45 else C["red"]
            bb_html  = f'''<div style="margin-top:12px;">
  <div style="display:flex;justify-content:space-between;font-size:10px;color:{C["muted"]};margin-bottom:3px;">
    <span>ENTRY CONVICTION</span><span style="color:{bb_fill};font-weight:700;">{bb_score:.2f}</span>
  </div>
  <div class="score-bar"><div class="score-fill" style="width:{int(bb_score*100)}%;background:{bb_fill};"></div></div>
  <div style="display:flex;justify-content:space-between;color:{C["muted"]};font-size:9px;margin-top:2px;"><span>BEAR</span><span>NEUTRAL</span><span>BULL</span></div>
</div>'''

        cards += f'''<div class="pos-card">
  <div class="pos-top">
    <div>
      <div style="display:flex;align-items:center;gap:10px;">
        <span class="pos-ticker">{ticker}</span>
        <span style="font-size:12px;font-weight:800;padding:3px 10px;border-radius:10px;border:1px solid {type_color};color:{type_color};background:{type_color}22;">{type_label}</span>
      </div>
      <div style="margin-top:6px;display:flex;gap:8px;align-items:center;flex-wrap:wrap;">
        <span style="font-size:13px;font-weight:800;font-family:monospace;background:{type_color}22;border:1px solid {type_color}55;border-radius:8px;padding:3px 10px;color:{type_color};">STRIKE ${strike:,.2f}</span>
        <span style="font-size:13px;font-weight:800;font-family:monospace;background:{dte_color}22;border:1px solid {dte_color}55;border-radius:8px;padding:3px 10px;color:{dte_color};">{dte_str}</span>
        <span style="font-size:11px;color:{C["muted"]};">exp {expiry}</span>
      </div>
    </div>
    <div class="pos-pnl">
      <div style="font-size:22px;font-weight:800;color:{pnl_color};">{uplpc:+.1%}</div>
      <div style="font-size:13px;font-weight:700;color:{pnl_color};">${upl:+,.2f}</div>
      <div style="font-size:11px;color:{chg_color};margin-top:2px;">today {chg:+.1%}</div>
    </div>
  </div>

  <div class="pnl-bar" style="height:8px;">
    <div class="pnl-fill" style="left:{bar_left}%;width:{half_pct}%;background:{pnl_color};height:8px;"></div>
  </div>
  <div style="display:flex;justify-content:space-between;font-size:9px;color:{C["muted"]};margin-top:2px;">
    <span>stop −40%</span><span>0</span><span>target +75%</span>
  </div>

  <div class="pos-grid">
    <div class="pos-cell">
      <div class="pos-cell-lbl">ENTRY PRICE</div>
      <div class="pos-cell-val" style="color:{C["white"]};">${entry:.2f}</div>
      <div style="font-size:10px;color:{C["muted"]};margin-top:2px;">{contracts} contracts</div>
    </div>
    <div class="pos-cell">
      <div class="pos-cell-lbl">CURRENT PRICE</div>
      <div class="pos-cell-val" style="color:{C["text"]};">${cur:.2f}</div>
      <div style="font-size:10px;color:{C["muted"]};margin-top:2px;">last close ${lastday:.2f}</div>
    </div>
    <div class="pos-cell">
      <div class="pos-cell-lbl">OPTION VALUE</div>
      <div class="pos-cell-val" style="color:{C["accent"]};">${mktval:,.2f}</div>
      <div style="font-size:10px;color:{C["muted"]};margin-top:2px;">cost ${cost:,.2f}</div>
    </div>
    <div class="pos-cell">
      <div class="pos-cell-lbl">STOP / TARGET</div>
      <div class="pos-cell-val" style="color:{C["muted"]};">${stop_val:.2f} / ${target_val:.2f}</div>
      <div style="font-size:10px;color:{C["muted"]};margin-top:2px;">opened {open_date}</div>
    </div>
  </div>

  {greeks_html}
  {bb_html}
</div>'''

    return cards


def _render_analysis_tab(stats: dict) -> str:
    """Render the statistical analysis tab from strategy_stats.json."""
    if not stats or stats.get("insufficient_data"):
        n = stats.get("n_trades", 0) if stats else 0
        return (
            f'<div class="empty">Statistical analysis needs ≥8 closed trades. '
            f'Currently {n} trades recorded. Analysis runs nightly at EOD.</div>'
        )

    grade        = stats.get("grade", "?")
    n            = stats.get("n_trades", 0)
    generated    = stats.get("generated_at", "")[:10]
    signals      = stats.get("actionable_signals", [])
    tests        = stats.get("tests", {})

    grade_colors = {
        "A+": C["green"], "A": C["green"], "B": C["blue"],
        "C": C["yellow"], "D": C["red"], "F": C["red"],
    }
    grade_color = grade_colors.get(grade, C["muted"])

    # ── Grade + key metrics row ──────────────────────────────────────────────
    wr_test   = tests.get("win_rate", {})
    mr_test   = tests.get("mean_return", {})
    exp_test  = tests.get("expectancy", {})
    sh_test   = tests.get("sharpe", {})
    kelly_t   = tests.get("kelly", {})

    wr_val    = wr_test.get("win_rate", 0)
    wr_sig    = "✓" if wr_test.get("significant") else "~"
    mean_pnl  = mr_test.get("mean_pnl", 0)
    sharpe    = sh_test.get("sharpe_ratio", 0)
    sortino   = sh_test.get("sortino_ratio")
    exp_val   = exp_test.get("expectancy_per_trade", 0)
    pf        = exp_test.get("profit_factor", 0)
    kelly_hk  = kelly_t.get("half_kelly_fraction", 0) if isinstance(kelly_t.get("half_kelly_fraction"), float) else 0
    edge_mg   = exp_test.get("edge_margin", 0)
    be_wr     = exp_test.get("breakeven_win_rate_needed", 0)

    mean_color  = C["green"] if mean_pnl > 0 else C["red"]
    exp_color   = C["green"] if exp_val > 0 else C["red"]
    edge_color  = C["green"] if edge_mg > 0 else C["red"]
    sharpe_color= C["green"] if sharpe > 0.5 else (C["yellow"] if sharpe > 0 else C["red"])
    kelly_color = C["green"] if kelly_hk > 0 else C["red"]

    metrics_html = f"""
<div class="stat-grid" style="margin-bottom:20px;">
  <div class="stat-item">
    <div class="stat-label">Strategy Grade</div>
    <div class="stat-value" style="color:{grade_color};font-size:28px;">{grade}</div>
    <div class="stat-sub">{n} trades · {generated}</div>
  </div>
  <div class="stat-item">
    <div class="stat-label">Win Rate {wr_sig}</div>
    <div class="stat-value" style="color:{C['text']};">{wr_val:.0%}</div>
    <div class="stat-sub">breakeven @ {be_wr:.0%}</div>
  </div>
  <div class="stat-item">
    <div class="stat-label">Mean P&L / Trade</div>
    <div class="stat-value" style="color:{mean_color};">{mean_pnl:+.1%}</div>
    <div class="stat-sub">expectancy {exp_val:+.1%}</div>
  </div>
  <div class="stat-item">
    <div class="stat-label">Edge Margin</div>
    <div class="stat-value" style="color:{edge_color};">{edge_mg:+.1%}</div>
    <div class="stat-sub">WR above breakeven</div>
  </div>
  <div class="stat-item">
    <div class="stat-label">Sharpe (Ann.)</div>
    <div class="stat-value" style="color:{sharpe_color};">{sharpe:.2f}</div>
    <div class="stat-sub">{'Sortino ' + f'{sortino:.2f}' if sortino else 'Sortino n/a'}</div>
  </div>
  <div class="stat-item">
    <div class="stat-label">Profit Factor</div>
    <div class="stat-value" style="color:{C['text']};">{pf:.2f}x</div>
    <div class="stat-sub">½-Kelly {kelly_hk:.1%}</div>
  </div>
</div>"""

    # ── Actionable signals ────────────────────────────────────────────────────
    def sig_color(s: str) -> str:
        if "CRITICAL" in s: return C["red"]
        if "WARNING"  in s: return C["yellow"]
        if "EDGE"     in s or "edge" in s.lower(): return C["green"]
        return C["text"]

    if signals:
        sig_rows = "".join(
            f'<div style="padding:8px 12px;border-left:3px solid {sig_color(s)};'
            f'background:{sig_color(s)}10;border-radius:0 6px 6px 0;margin-bottom:6px;'
            f'font-size:12px;line-height:1.5;color:{C["text"]};">{s}</div>'
            for s in signals
        )
        signals_html = f"""
<div style="margin-bottom:20px;">
  <div style="font-size:11px;font-weight:700;color:{C['muted']};text-transform:uppercase;
              letter-spacing:.08em;margin-bottom:10px;">Actionable Signals</div>
  {sig_rows}
</div>"""
    else:
        signals_html = ""

    # ── Agent performance table ───────────────────────────────────────────────
    agent_tests = tests.get("agents", {})
    agent_rows  = ""
    for aname, adata in agent_tests.items():
        if adata.get("skipped"):
            agent_rows += (
                f'<tr><td style="color:{C["muted"]}">{aname}</td>'
                f'<td colspan="4" style="color:{C["muted"]};font-style:italic;">insufficient data</td></tr>'
            )
            continue
        r     = adata.get("spearman_r", 0)
        p     = adata.get("spearman_p", 1)
        stars = adata.get("spearman_stars", "ns")
        aw    = adata.get("avg_score_wins")
        al    = adata.get("avg_score_losses")
        chi   = adata.get("chi_square") or {}
        al_wr = chi.get("aligned_win_rate")
        anti_wr = chi.get("anti_win_rate")
        r_color = C["green"] if r > 0.1 else (C["red"] if r < -0.1 else C["muted"])
        agent_rows += (
            f'<tr>'
            f'<td style="font-weight:600;">{aname}</td>'
            f'<td style="color:{r_color};">{r:+.3f} <span style="color:{C["muted"]};font-size:10px;">{stars}</span></td>'
            f'<td style="color:{C["muted"]};">{p:.3f}</td>'
            f'<td>{f"{al_wr:.0%}" if al_wr is not None else "—"} / {f"{anti_wr:.0%}" if anti_wr is not None else "—"}</td>'
            f'<td style="color:{C["muted"]};font-size:11px;">'
            f'{f"wins avg {aw:.2f}" if aw is not None else ""}'
            f'</td>'
            f'</tr>'
        )

    agents_html = f"""
<div style="margin-bottom:20px;">
  <div style="font-size:11px;font-weight:700;color:{C['muted']};text-transform:uppercase;
              letter-spacing:.08em;margin-bottom:10px;">Agent Signal Quality</div>
  <div style="overflow-x:auto;">
  <table style="width:100%;border-collapse:collapse;font-size:12px;">
    <thead>
      <tr style="color:{C['muted']};border-bottom:1px solid {C['border']};">
        <th style="text-align:left;padding:6px 8px;">Agent</th>
        <th style="text-align:left;padding:6px 8px;">Spearman r</th>
        <th style="text-align:left;padding:6px 8px;">p-value</th>
        <th style="text-align:left;padding:6px 8px;">Aligned / Anti WR</th>
        <th style="text-align:left;padding:6px 8px;">Notes</th>
      </tr>
    </thead>
    <tbody style="color:{C['text']};">
      {agent_rows}
    </tbody>
  </table>
  </div>
</div>"""

    # ── Conviction buckets ────────────────────────────────────────────────────
    conv  = tests.get("conviction_buckets", {})
    bkts  = conv.get("buckets", {})
    spear = conv.get("spearman_score_vs_pnl") or {}
    bucket_rows = ""
    for bname in ["very_bear", "bear", "neutral", "bull", "very_bull"]:
        b = bkts.get(bname)
        if not b:
            continue
        mp = b.get("mean_pnl", 0)
        mp_color = C["green"] if mp > 0 else C["red"]
        bucket_rows += (
            f'<tr><td>{bname.replace("_", " ")}</td>'
            f'<td>{b["n"]}</td>'
            f'<td style="color:{mp_color};">{mp:+.1%}</td>'
            f'<td>{b["win_rate"]:.0%}</td></tr>'
        )

    conv_spear_line = ""
    if spear:
        r = spear.get("r", 0)
        p = spear.get("p", 1)
        conv_spear_line = (
            f'<div style="font-size:11px;color:{C["muted"]};margin-top:6px;">'
            f'Score vs P&L Spearman r={r:.3f}, p={p:.3f} '
            f'{"✓ significant" if spear.get("significant") else "(ns)"}</div>'
        )

    conviction_html = f"""
<div style="margin-bottom:20px;">
  <div style="font-size:11px;font-weight:700;color:{C['muted']};text-transform:uppercase;
              letter-spacing:.08em;margin-bottom:10px;">Conviction Gate Analysis</div>
  <table style="width:100%;border-collapse:collapse;font-size:12px;">
    <thead>
      <tr style="color:{C['muted']};border-bottom:1px solid {C['border']};">
        <th style="text-align:left;padding:6px 8px;">Score Bucket</th>
        <th style="text-align:left;padding:6px 8px;">N</th>
        <th style="text-align:left;padding:6px 8px;">Mean P&L</th>
        <th style="text-align:left;padding:6px 8px;">Win Rate</th>
      </tr>
    </thead>
    <tbody style="color:{C['text']};">{bucket_rows}</tbody>
  </table>
  {conv_spear_line}
</div>"""

    # ── Call vs Put ───────────────────────────────────────────────────────────
    cvp       = tests.get("call_vs_put", {})
    c_stats   = cvp.get("calls", {})
    p_stats   = cvp.get("puts",  {})
    mw        = cvp.get("mann_whitney", {})
    cvp_sig   = f'Mann-Whitney p={mw["p_value"]:.3f} {_sig(mw["p_value"])}' if mw else ""
    cvp_html  = f"""
<div style="margin-bottom:20px;">
  <div style="font-size:11px;font-weight:700;color:{C['muted']};text-transform:uppercase;
              letter-spacing:.08em;margin-bottom:10px;">Calls vs Puts</div>
  <div style="display:grid;grid-template-columns:1fr 1fr;gap:12px;">
    <div style="background:{C['card']};border:1px solid {C['border']};border-radius:10px;padding:14px;">
      <div style="color:{C['muted']};font-size:11px;font-weight:600;margin-bottom:6px;">CALLS</div>
      <div style="font-size:20px;font-weight:700;color:{C['green'] if (c_stats.get('mean_pnl') or 0) > 0 else C['red']};">
        {f"{c_stats['mean_pnl']:+.1%}" if c_stats.get('mean_pnl') is not None else "—"}
      </div>
      <div style="color:{C['muted']};font-size:11px;">
        n={c_stats.get('n', 0)} &middot; WR {f"{c_stats['win_rate']:.0%}" if c_stats.get('win_rate') is not None else "—"}
      </div>
    </div>
    <div style="background:{C['card']};border:1px solid {C['border']};border-radius:10px;padding:14px;">
      <div style="color:{C['muted']};font-size:11px;font-weight:600;margin-bottom:6px;">PUTS</div>
      <div style="font-size:20px;font-weight:700;color:{C['green'] if (p_stats.get('mean_pnl') or 0) > 0 else C['red']};">
        {f"{p_stats['mean_pnl']:+.1%}" if p_stats.get('mean_pnl') is not None else "—"}
      </div>
      <div style="color:{C['muted']};font-size:11px;">
        n={p_stats.get('n', 0)} &middot; WR {f"{p_stats['win_rate']:.0%}" if p_stats.get('win_rate') is not None else "—"}
      </div>
    </div>
  </div>
  {f'<div style="font-size:11px;color:{C["muted"]};margin-top:8px;">{cvp_sig}</div>' if cvp_sig else ""}
</div>"""

    # ── Scan time table ───────────────────────────────────────────────────────
    sc_test  = tests.get("scan_time", {})
    windows  = sc_test.get("scan_windows", {})
    sc_rows  = ""
    for wname, wdata in sorted(windows.items()):
        mp = wdata.get("mean_pnl", 0)
        sc_rows += (
            f'<tr><td>{wname}</td><td>{wdata["n"]}</td>'
            f'<td style="color:{C["green"] if mp > 0 else C["red"]};">{mp:+.1%}</td>'
            f'<td>{wdata["win_rate"]:.0%}</td></tr>'
        )
    sc_kw  = sc_test.get("kruskal_wallis", {})
    sc_sig = f'Kruskal-Wallis p={sc_kw["p_value"]:.3f} {_sig(sc_kw["p_value"])}' if sc_kw else ""
    scan_html = f"""
<div style="margin-bottom:20px;">
  <div style="font-size:11px;font-weight:700;color:{C['muted']};text-transform:uppercase;
              letter-spacing:.08em;margin-bottom:10px;">Performance by Scan Window</div>
  <table style="width:100%;border-collapse:collapse;font-size:12px;">
    <thead>
      <tr style="color:{C['muted']};border-bottom:1px solid {C['border']};">
        <th style="text-align:left;padding:6px 8px;">Scan Time (ET)</th>
        <th style="text-align:left;padding:6px 8px;">N</th>
        <th style="text-align:left;padding:6px 8px;">Mean P&L</th>
        <th style="text-align:left;padding:6px 8px;">Win Rate</th>
      </tr>
    </thead>
    <tbody style="color:{C['text']};">{sc_rows or f'<tr><td colspan="4" style="color:{C["muted"]};padding:8px;">Insufficient data</td></tr>'}</tbody>
  </table>
  {f'<div style="font-size:11px;color:{C["muted"]};margin-top:6px;">{sc_sig}</div>' if sc_sig else ""}
</div>"""

    # ── EMA200 validation ────────────────────────────────────────────────────
    ema = tests.get("ema200_filter", {})
    ema_al_pnl = ema.get("aligned_mean_pnl", 0)
    ema_vl_pnl = ema.get("violated_mean_pnl", 0)
    violated_n = ema.get("violated_n", 0)
    ema_violated_str = (
        f' &nbsp;&middot;&nbsp; Violated: <strong style="color:{C["red"]};">'
        f'{ema_vl_pnl:+.1%} avg</strong> (n={violated_n})'
        if violated_n else
        ' &nbsp;&middot;&nbsp; No violations (filter working ✓)'
    )
    ema_html = f"""
<div style="margin-bottom:20px;">
  <div style="font-size:11px;font-weight:700;color:{C['muted']};text-transform:uppercase;
              letter-spacing:.08em;margin-bottom:8px;">EMA200 Filter Validation</div>
  <div style="font-size:12px;color:{C['text']};">
    Aligned trades: <strong style="color:{C['green'] if ema_al_pnl > 0 else C['red']};">
      {ema_al_pnl:+.1%} avg</strong> (n={ema.get('aligned_n', 0)},
      WR {ema.get('aligned_win_rate', 0):.0%})
    {ema_violated_str}
  </div>
</div>"""

    return f"""
<div style="padding:4px 0 20px;">
  {metrics_html}
  {signals_html}
  {agents_html}
  {conviction_html}
  {cvp_html}
  {scan_html}
  {ema_html}
  <div style="font-size:11px;color:{C['muted']};text-align:center;margin-top:16px;">
    Analysis updates nightly at EOD learning (3:45 PM ET) &nbsp;·&nbsp;
    <a href="/api/strategy-stats" style="color:{C['muted']};">Raw JSON</a>
  </div>
</div>"""


def _render_closed_tab(closed_trades: list) -> str:
    if not closed_trades:
        return f'<div class="empty">No closed trades yet — closed trades will appear here.</div>'

    today_dt = date.today()
    period_defs = [
        ("1d",  "Today",    today_dt),
        ("7d",  "1 Week",   today_dt - timedelta(days=6)),
        ("1m",  "1 Month",  today_dt - timedelta(days=29)),
        ("6m",  "6 Months", today_dt - timedelta(days=179)),
        ("1y",  "1 Year",   today_dt - timedelta(days=364)),
        ("all", "All Time", None),
    ]

    def _period_trades(cutoff):
        if cutoff is None:
            return closed_trades
        iso = cutoff.isoformat()
        return [t for t in closed_trades if (t.get("close_date") or "") >= iso]

    def _stats_html(trades):
        wins   = [t for t in trades if t.get("outcome") == "win"]
        losses = [t for t in trades if t.get("outcome") == "loss"]
        wr     = len(wins) / len(trades) if trades else 0.0
        total  = sum(t.get("pnl_pct") or 0.0 for t in trades)
        avg_w  = (sum(t.get("pnl_pct") or 0.0 for t in wins)   / len(wins))   if wins   else None
        avg_l  = (sum(t.get("pnl_pct") or 0.0 for t in losses) / len(losses)) if losses else None
        wr_c   = C["green"] if wr >= 0.5 else C["red"]
        pnl_c  = C["green"] if total >= 0 else C["red"]
        avg_parts = []
        if avg_w is not None: avg_parts.append(f'<span style="color:{C["green"]};">{avg_w:+.1%} avg win</span>')
        if avg_l is not None: avg_parts.append(f'<span style="color:{C["red"]};">{avg_l:+.1%} avg loss</span>')
        avg_str = " &nbsp;·&nbsp; ".join(avg_parts) if avg_parts else "—"
        return (
            f'<div style="display:grid;grid-template-columns:repeat(3,1fr);gap:10px;margin-bottom:16px;">'
            f'<div class="stat-tile" style="padding:14px 16px;">'
            f'<div class="stat-label">Trades</div>'
            f'<div class="stat-big" style="color:{C["white"]};">{len(trades)}</div>'
            f'<div class="stat-sub"><span style="color:{C["green"]};">{len(wins)}W</span> / <span style="color:{C["red"]};">{len(losses)}L</span></div>'
            f'</div>'
            f'<div class="stat-tile" style="padding:14px 16px;">'
            f'<div class="stat-label">Win Rate</div>'
            f'<div class="stat-big" style="color:{wr_c};">{wr:.0%}</div>'
            f'<div class="stat-sub">of {len(trades)} closed</div>'
            f'</div>'
            f'<div class="stat-tile" style="padding:14px 16px;">'
            f'<div class="stat-label">Total P&amp;L</div>'
            f'<div class="stat-big" style="font-size:18px;color:{pnl_c};">{total:+.1%}</div>'
            f'<div class="stat-sub" style="font-size:10px;">{avg_str}</div>'
            f'</div>'
            f'</div>'
        )

    # Pre-render stats panels per period (JS toggles visibility)
    stats_sections = ""
    for pid, _lbl, cutoff in period_defs:
        disp = "block" if pid == "all" else "none"
        stats_sections += f'<div id="cstats-{pid}" style="display:{disp};">{_stats_html(_period_trades(cutoff))}</div>'

    # Period filter buttons
    btns = ""
    for pid, label, _cutoff in period_defs:
        is_default = pid == "all"
        bg  = C["card2"] if is_default else "transparent"
        col = C["white"]  if is_default else C["muted"]
        btns += (
            f'<button class="subtab-btn" data-period="{pid}" onclick="filterClosed(\'{pid}\',this)" '
            f'style="flex:1;padding:8px 4px;background:{bg};border:none;border-radius:8px;color:{col};'
            f'font-size:11px;font-weight:600;cursor:pointer;font-family:inherit;transition:all 0.15s;">'
            f'{label}</button>'
        )

    # Trade cards
    reason_map = {
        "stop":     (C["red"],    "STOP LOSS"),
        "target":   (C["green"],  "TAKE PROFIT"),
        "eod":      (C["blue"],   "EOD CLOSE"),
        "trail":    (C["orange"], "TRAILING"),
        "unfilled": (C["muted"],  "UNFILLED"),
    }
    cards_html = ""
    for t in closed_trades:
        ticker     = t.get("ticker", "")
        action     = t.get("action", "")
        sym        = t.get("option_symbol", "")
        contracts  = t.get("contracts", 0)
        premium    = t.get("premium")
        open_date  = t.get("open_date", "—")
        close_date = t.get("close_date") or "—"
        pnl_pct    = t.get("pnl_pct") or 0.0
        outcome    = t.get("outcome", "")
        reason     = t.get("close_reason", "") or ""
        bb_score   = t.get("bull_bear_score")

        is_call  = "call" in action
        type_lbl = "CALL" if is_call else "PUT"
        type_col = C["green"] if is_call else C["red"]
        pnl_col  = C["green"] if pnl_pct >= 0 else C["red"]
        out_lbl  = "WIN" if outcome == "win" else "LOSS"
        rsn_col, rsn_lbl = reason_map.get(reason, (C["muted"], reason.upper().replace("_", " ") if reason else "CLOSED"))

        clamped  = max(-1.0, min(1.0, pnl_pct))
        half     = int(abs(clamped) * 50)
        bar_l    = 50 if pnl_pct >= 0 else 50 - half
        cost_str = f"${premium * contracts * 100:,.0f} cost" if premium and contracts else ""

        bb_html = ""
        if bb_score is not None:
            bb_fill = C["green"] if bb_score >= 0.65 else C["yellow"] if bb_score >= 0.45 else C["red"]
            bb_html = (
                f'<div style="margin-top:10px;">'
                f'<div style="display:flex;justify-content:space-between;font-size:10px;color:{C["muted"]};margin-bottom:3px;">'
                f'<span>ENTRY CONVICTION</span>'
                f'<span style="color:{bb_fill};font-weight:700;">{bb_score:.2f}</span></div>'
                f'<div class="score-bar"><div class="score-fill" style="width:{int(bb_score*100)}%;background:{bb_fill};"></div></div>'
                f'</div>'
            )

        cards_html += (
            f'<div class="pos-card" data-close-date="{close_date}">'
            f'<div class="pos-top">'
            f'<div>'
            f'<div style="display:flex;align-items:center;gap:8px;flex-wrap:wrap;">'
            f'<span class="pos-ticker">{ticker}</span>'
            f'<span style="font-size:11px;font-weight:800;padding:3px 10px;border-radius:10px;'
            f'border:1px solid {type_col};color:{type_col};background:{type_col}22;">{type_lbl}</span>'
            f'<span style="font-size:10px;font-weight:700;padding:2px 8px;border-radius:8px;'
            f'color:{rsn_col};background:{rsn_col}18;border:1px solid {rsn_col}44;">{rsn_lbl}</span>'
            f'</div>'
            f'<div style="margin-top:5px;font-size:10px;font-family:monospace;color:{C["muted"]};">{sym}</div>'
            f'<div style="margin-top:3px;font-size:11px;color:{C["muted"]};">'
            f'{open_date} → {close_date}{(" · " + cost_str) if cost_str else ""}</div>'
            f'</div>'
            f'<div class="pos-pnl">'
            f'<div style="font-size:22px;font-weight:800;color:{pnl_col};">{pnl_pct:+.1%}</div>'
            f'<span style="font-size:10px;font-weight:700;padding:2px 8px;border-radius:8px;'
            f'color:{pnl_col};background:{pnl_col}18;border:1px solid {pnl_col}44;">{out_lbl}</span>'
            f'</div>'
            f'</div>'
            f'<div class="pnl-bar" style="height:6px;margin-top:10px;">'
            f'<div class="pnl-fill" style="left:{bar_l}%;width:{half}%;background:{pnl_col};height:6px;"></div>'
            f'</div>'
            f'{bb_html}'
            f'</div>'
        )

    js = (
        f'<script>\n'
        f'function filterClosed(period, btn) {{\n'
        f'  document.querySelectorAll(\'.subtab-btn\').forEach(function(b) {{\n'
        f'    b.style.background = \'transparent\';\n'
        f'    b.style.color = \'{C["muted"]}\';\n'
        f'  }});\n'
        f'  btn.style.background = \'{C["card2"]}\';\n'
        f'  btn.style.color = \'{C["white"]}\';\n'
        f'  [\'1d\',\'7d\',\'1m\',\'6m\',\'1y\',\'all\'].forEach(function(p) {{\n'
        f'    var el = document.getElementById(\'cstats-\' + p);\n'
        f'    if (el) el.style.display = (p === period) ? \'block\' : \'none\';\n'
        f'  }});\n'
        f'  var today = new Date(); today.setHours(0,0,0,0);\n'
        f'  var cutoff = null;\n'
        f'  if (period === \'1d\')      {{ cutoff = new Date(today); }}\n'
        f'  else if (period === \'7d\') {{ cutoff = new Date(today); cutoff.setDate(today.getDate() - 6); }}\n'
        f'  else if (period === \'1m\') {{ cutoff = new Date(today); cutoff.setDate(today.getDate() - 29); }}\n'
        f'  else if (period === \'6m\') {{ cutoff = new Date(today); cutoff.setDate(today.getDate() - 179); }}\n'
        f'  else if (period === \'1y\') {{ cutoff = new Date(today); cutoff.setDate(today.getDate() - 364); }}\n'
        f'  var visible = 0;\n'
        f'  document.querySelectorAll(\'#closed-cards .pos-card\').forEach(function(card) {{\n'
        f'    var d = card.getAttribute(\'data-close-date\');\n'
        f'    var show = !cutoff || !d || new Date(d + \'T00:00:00\') >= cutoff;\n'
        f'    card.style.display = show ? \'\' : \'none\';\n'
        f'    if (show) visible++;\n'
        f'  }});\n'
        f'  var emptyEl = document.getElementById(\'closed-empty\');\n'
        f'  if (emptyEl) emptyEl.style.display = visible === 0 ? \'\' : \'none\';\n'
        f'  try {{ localStorage.setItem(\'closedPeriod\', period); }} catch(e) {{}}\n'
        f'}}\n'
        f'(function() {{\n'
        f'  var saved = \'all\';\n'
        f'  try {{ saved = localStorage.getItem(\'closedPeriod\') || \'all\'; }} catch(e) {{}}\n'
        f'  var btn = document.querySelector(\'.subtab-btn[data-period="\' + saved + \'"]\');\n'
        f'  if (btn) filterClosed(saved, btn);\n'
        f'}})();\n'
        f'</script>'
    )

    return (
        f'<div style="display:flex;gap:4px;background:{C["card"]};border:1px solid {C["border"]};'
        f'border-radius:12px;padding:4px;margin-bottom:16px;">{btns}</div>'
        f'{stats_sections}'
        f'<div id="closed-cards">{cards_html}</div>'
        f'<div id="closed-empty" class="empty" style="display:none;">No trades in this period.</div>'
        f'<div class="footer">Auto-refreshes every 30s &nbsp;·&nbsp; {len(closed_trades)} closed trades total</div>'
        f'{js}'
    )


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

    pnl_arrow = "\u25B2" if dpnl >= 0 else "\u25BC"

    return f"""<div style="margin-bottom:24px;">
  <div style="font-size:12px;font-weight:600;color:{C['muted']};margin-bottom:4px;">Portfolio Value</div>
  <div style="font-size:clamp(32px,5vw,42px);font-weight:800;color:{C['white']};letter-spacing:-1px;line-height:1.1;font-feature-settings:'tnum';">${pv:,.2f}</div>
  <div style="display:inline-flex;align-items:center;gap:6px;margin-top:8px;font-size:14px;font-weight:700;color:{dpnl_color};">{pnl_arrow} ${dpnl:+,.2f} ({dpct:+.2%}) today</div>
  <div style="font-size:12px;color:{C['muted']};margin-top:10px;font-weight:500;"><span style="color:{opnl_color};">Open P&amp;L {opnl:+,.2f}</span> &middot; Buying power ${bp:,.2f}</div>
  {open_detail_html}
</div>
<div class="stats-bar" style="grid-template-columns:repeat(3,1fr);">
  <div class="stat-tile">
    <div class="stat-label">Today</div>
    <div class="stat-big"><span style="color:{C['green']};">{tw}W</span> <span style="color:{C['muted']};">/</span> <span style="color:{C['red']};">{tl}L</span></div>
    <div class="stat-sub">{at} all-time trades</div>
    {today_note}
  </div>
  <div class="stat-tile">
    <div class="stat-label">Win Rate</div>
    <div class="stat-big" style="color:{wr_color};">{wr:.0%}</div>
    <div class="stat-sub">across all closed</div>
  </div>
  <div class="stat-tile">
    <div class="stat-label">Open Positions</div>
    <div class="stat-big" style="color:{C['white']};">{opos}</div>
    <div class="stat-sub">buying power limited</div>
  </div>
</div>"""


# ── Alert card renderers ────────────────────────────────────────────────────────

def _render_alert(a: dict) -> str:
    t = a.get("type", "")
    if t == "premarket_brief": return _render_premarket(a)
    if t == "scan_recap":      return _render_scan(a)
    if t == "sl_tp_alert":     return _render_sltp(a)
    if t == "eod_recap":       return _render_eod(a)
    return ""


def _render_premarket(a: dict) -> str:
    ts      = _fmt_ts(a.get("timestamp"))
    regime  = a.get("regime", {})
    sector  = a.get("sector", {})
    ctx     = a.get("context", {})
    dry     = a.get("dry_run", False)

    reg_name  = regime.get("regime", "normal").upper()
    reg_color = C["green"] if reg_name == "NORMAL" else C["orange"] if reg_name == "ELEVATED" else C["red"]
    tone      = ctx.get("market_tone", "neutral")
    tone_color = C["green"] if tone == "bull" else C["red"] if tone == "bear" else C["yellow"]
    spy_chg   = ctx.get("spy_pm_change", 0.0)
    spy_agg   = ctx.get("spy_bar_agg", 0.5)
    spy_chg_color = C["green"] if spy_chg >= 0 else C["red"]

    # ── Regime + sector strip ────────────────────────────────────────────────
    sector_bias_color = C["green"] if "bull" in sector.get("bias","").lower() else C["red"] if "bear" in sector.get("bias","").lower() else C["yellow"]
    strip = f"""<div style="display:grid;grid-template-columns:repeat(auto-fit,minmax(100px,1fr));gap:8px;margin-bottom:14px;">
  <div class="stat-box"><div class="stat-val" style="font-size:16px;color:{reg_color};">{reg_name}</div><div class="stat-lbl">REGIME</div></div>
  <div class="stat-box"><div class="stat-val" style="font-size:16px;color:{tone_color};">{tone.upper()}</div><div class="stat-lbl">MARKET TONE</div></div>
  <div class="stat-box"><div class="stat-val" style="font-size:16px;color:{spy_chg_color};">{spy_chg:+.2%}</div><div class="stat-lbl">SPY OVERNIGHT</div></div>
  <div class="stat-box"><div class="stat-val" style="font-size:16px;color:{C['accent']};">{spy_agg:.2f}</div><div class="stat-lbl">SPY BAR AGG</div></div>
  <div class="stat-box"><div class="stat-val" style="font-size:14px;color:{sector_bias_color};">{sector.get('sector','—')}</div><div class="stat-lbl">SECTOR · {sector.get('n_tickers',0)} TICKERS</div></div>
</div>"""

    # ── Sector heatmap ───────────────────────────────────────────────────────
    sector_changes = ctx.get("sector_changes", {})
    ORDER = ["XLK", "XLF", "XLE", "XLC", "XLV", "XLI", "XLY", "XLB", "XLRE", "XLU"]
    heat_cells = ""
    for etf in ORDER:
        chg = sector_changes.get(etf)
        if chg is None:
            continue
        fc = C["green"] if chg > 0.003 else C["red"] if chg < -0.003 else C["yellow"]
        heat_cells += f"""<div style="text-align:center;padding:8px 6px;background:{C['bg']};border-radius:8px;">
  <div style="font-size:11px;font-weight:800;color:{C['white']};font-family:monospace;">{etf}</div>
  <div style="font-size:13px;font-weight:700;color:{fc};margin-top:2px;">{chg:+.2%}</div>
</div>"""

    sector_html = ""
    if heat_cells:
        sector_html = f"""<div style="margin-bottom:12px;">
  <div style="font-size:10px;font-weight:700;letter-spacing:0.8px;color:{C['muted']};margin-bottom:8px;">SECTOR ROTATION (YESTERDAY CLOSE)</div>
  <div style="display:grid;grid-template-columns:repeat(auto-fill,minmax(72px,1fr));gap:6px;">{heat_cells}</div>
</div>"""

    # ── Ticker gaps table (top movers) ───────────────────────────────────────
    gaps       = ctx.get("ticker_gaps", {})
    bar_aggs   = ctx.get("ticker_bar_agg", {})
    vol_ratios = ctx.get("ticker_pm_vol", {})
    # Sort by abs gap, show top 8
    sorted_gaps = sorted(gaps.items(), key=lambda x: abs(x[1]), reverse=True)[:8]
    rows = ""
    for tk, gap in sorted_gaps:
        gc   = C["green"] if gap > 0 else C["red"]
        agg  = bar_aggs.get(tk, 0.5)
        volr = vol_ratios.get(tk)
        vol_str = f"{volr:.1f}x" if volr else "—"
        agg_color = C["green"] if agg > 0.6 else C["red"] if agg < 0.4 else C["yellow"]
        rows += f"""<tr style="border-bottom:1px solid {C['border']}60;">
  <td style="padding:6px 10px;font-family:monospace;font-size:12px;font-weight:700;color:{C['white']};">{tk}</td>
  <td style="padding:6px 10px;font-size:12px;font-weight:700;color:{gc};">{gap:+.2%}</td>
  <td style="padding:6px 10px;font-size:12px;color:{agg_color};">{agg:.2f}</td>
  <td style="padding:6px 10px;font-size:11px;color:{C['muted']};">{vol_str}</td>
</tr>"""
    ticker_html = ""
    if rows:
        ticker_html = f"""<div>
  <div style="font-size:10px;font-weight:700;letter-spacing:0.8px;color:{C['muted']};margin-bottom:8px;">TOP OVERNIGHT MOVERS</div>
  <table width="100%" cellpadding="0" cellspacing="0" style="background:{C['bg']};border-radius:8px;overflow:hidden;">
    <tr style="border-bottom:1px solid {C['border']};">
      <th style="padding:5px 10px;font-size:9px;font-weight:700;letter-spacing:0.5px;color:{C['muted']};text-align:left;">TICKER</th>
      <th style="padding:5px 10px;font-size:9px;color:{C['muted']};text-align:left;">GAP</th>
      <th style="padding:5px 10px;font-size:9px;color:{C['muted']};text-align:left;">BAR AGG</th>
      <th style="padding:5px 10px;font-size:9px;color:{C['muted']};text-align:left;">VOL RATIO</th>
    </tr>
    {rows}
  </table>
</div>"""

    # ── Regime reason ────────────────────────────────────────────────────────
    reason_html = ""
    if regime.get("reason"):
        reason_html = f"""<div style="margin-top:12px;padding:10px 14px;background:{C['bg']};border-radius:8px;
  font-size:11px;color:{C['muted']};line-height:1.6;">{regime['reason']}</div>"""

    return f"""<div class="card">
<div class="card-hdr">
  <div>
    <div class="card-type">🌅 PRE-MARKET BRIEF</div>
    <div class="card-title">Overnight Context &nbsp;<span style="color:{tone_color};font-size:13px;">{tone.upper()}</span></div>
  </div>
  <div style="text-align:right;">
    <span class="badge" style="color:{reg_color};border-color:{reg_color};background:{reg_color}22;">{reg_name}</span>
    <div class="ts" style="margin-top:6px;">{ts}</div>
  </div>
</div>
{strip}
{sector_html}
{ticker_html}
{reason_html}
</div>"""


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

    # Only render full cards for executed trades; show a compact summary for the rest
    executed_entries = [e for e in entries if e.get("status") == "executed"]
    non_executed     = [e for e in entries if e.get("status") != "executed"]

    rows = ""
    for e in executed_entries:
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
        strike  = e.get("strike")
        expiry  = e.get("expiry", "")
        sym     = e.get("option_symbol", "")
        signals = e.get("signals", {})
        summary = e.get("score_summary", "")
        reasoning = e.get("reasoning", "")

        if "call" in action:  act_cls, act_txt = "act-call", "BUY CALL"
        elif "put" in action: act_cls, act_txt = "act-put",  "BUY PUT"
        else:                 act_cls, act_txt = "act-skip", action.upper().replace("_"," ")

        sc, st = C["green"], "✓ EXECUTED"
        limit_price = e.get("limit_price")
        limit_badge = (
            f'<span style="font-size:10px;font-weight:700;font-family:monospace;'
            f'color:{C["yellow"]};background:{C["yellow"]}18;border:1px solid {C["yellow"]}55;'
            f'border-radius:4px;padding:2px 7px;margin-left:8px;letter-spacing:.04em;">'
            f'LIMIT @ ${limit_price:.2f}</span>'
        ) if limit_price else ""

        pct  = int(score * 100)
        fill = C["green"] if score >= 0.65 else C["yellow"] if score >= 0.45 else C["red"]

        meta = " &nbsp;·&nbsp; ".join(filter(None, [
            f"score {cs:.0f}/100"  if cs    else "",
            f"${prem:.2f}/c"       if prem  else "",
            f"Δ{delta:+.3f}"       if delta is not None else "",
            f'<span style="font-family:monospace;font-size:10px;">{sym}</span>' if sym else "",
        ]))

        pills = []
        if strike is not None:
            strike_color = C["green"] if "call" in action else C["red"]
            pills.append(f'<span style="font-size:12px;font-weight:800;font-family:monospace;background:{strike_color}22;border:1px solid {strike_color}55;border-radius:8px;padding:4px 10px;color:{strike_color};">STRIKE ${strike:,.2f}</span>')
        if dte is not None:
            dte_color = C["red"] if dte <= 3 else C["yellow"] if dte <= 7 else C["accent"]
            pills.append(f'<span style="font-size:12px;font-weight:800;font-family:monospace;background:{dte_color}22;border:1px solid {dte_color}55;border-radius:8px;padding:4px 10px;color:{dte_color};">{dte} DTE</span>')
        if expiry:
            pills.append(f'<span style="font-size:11px;color:{C["muted"]};padding:4px 2px;">exp {expiry}</span>')
        executed_detail = f'<div style="display:flex;gap:8px;flex-wrap:wrap;align-items:center;margin-top:8px;">{"".join(pills)}</div>' if pills else ""

        analysis = _render_analysis_dropdown(signals, summary, reasoning, delta, gamma, theta, vega, spread)

        rows += f"""<div class="row">
  <div class="row-top">
    <div>
      <span class="ticker">{e.get('ticker','')}</span>
      <span class="act {act_cls}" style="margin-left:8px;">{act_txt}</span>
    </div>
    <span style="color:{sc};font-size:12px;font-weight:700;white-space:nowrap;margin-left:12px;">{st}</span>{limit_badge}
  </div>
  <div class="score-bar"><div class="score-fill" style="width:{pct}%;background:{fill};"></div></div>
  <div style="display:flex;justify-content:space-between;color:{C['muted']};font-size:11px;margin-top:3px;">
    <span>BEAR &nbsp;&nbsp; NEUTRAL &nbsp;&nbsp; BULL</span>
    <span style="color:{fill};font-weight:700;">{score:.2f}</span>
  </div>
  {executed_detail}
  <div style="color:{C['muted']};font-size:11px;margin-top:6px;">{meta}</div>
  {analysis}
</div>"""

    # Compact footer: scanned tickers not executed
    if non_executed:
        n_passed   = sum(1 for e in non_executed if e.get("status") == "passed")
        n_rejected = sum(1 for e in non_executed if e.get("status") == "rejected")
        n_skipped  = len(non_executed) - n_passed - n_rejected
        parts = []
        if n_skipped:  parts.append(f"{n_skipped} skipped")
        if n_passed:   parts.append(f'<span style="color:{C["orange"]};">{n_passed} runner-up</span>')
        if n_rejected: parts.append(f'<span style="color:{C["red"]};">{n_rejected} rejected</span>')
        scanned_tickers = ", ".join(e.get("ticker","") for e in non_executed)
        rows += f"""<div style="margin-top:10px;padding:10px 14px;background:{C['card2']};border-radius:8px;
                               border:1px solid {C['border']};">
  <div style="color:{C['muted']};font-size:11px;">
    {len(non_executed)} of {len(entries)} scanned tickers not executed &nbsp;·&nbsp; {" &nbsp;·&nbsp; ".join(parts)}
  </div>
  <div style="color:{C['muted']};font-size:10px;margin-top:4px;opacity:0.6;">{scanned_tickers}</div>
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

    # ── TabPFN shadow prediction section ─────────────────────────────────────
    tabpfn_section = ""
    tabpfn_skipped = signals.get("tabpfn_skipped")
    tabpfn_1d_prob  = signals.get("tabpfn_1d_dir_prob")
    tabpfn_1d_ret   = signals.get("tabpfn_1d_return_est")
    tabpfn_5d_prob  = signals.get("tabpfn_5d_dir_prob")
    tabpfn_5d_ret   = signals.get("tabpfn_5d_return_est")
    tabpfn_n_train  = signals.get("tabpfn_n_train", 0)
    tabpfn_reason   = signals.get("tabpfn_skip_reason", "")

    if tabpfn_skipped is not None:  # only show if TabPFN ran (even if skipped)
        if tabpfn_skipped:
            tabpfn_section = f"""<div class="agent-section">
  <div class="agent-section-hdr" style="color:{C['muted']};">
    <span class="agent-section-name">TABPFN SHADOW</span>
    <span class="agent-section-badge" style="color:{C['muted']};border-color:{C['muted']};background:{C['muted']}22;">SKIPPED</span>
  </div>
  <div style="font-size:11px;color:{C['muted']};margin-top:6px;">{tabpfn_reason or 'prediction unavailable'}</div>
</div>"""
        elif tabpfn_1d_prob is not None:
            def _prob_bar(prob, label):
                pct = int(prob * 100)
                color = C["green"] if prob >= 0.6 else C["red"] if prob <= 0.4 else C["yellow"]
                return f"""<div style="margin-top:8px;">
  <div style="display:flex;justify-content:space-between;font-size:10px;color:{C['muted']};margin-bottom:3px;">
    <span>{label} direction prob</span>
    <span style="color:{color};font-weight:700;">{prob:.1%}</span>
  </div>
  <div class="score-bar"><div class="score-fill" style="width:{pct}%;background:{color};"></div></div>
  <div style="display:flex;justify-content:space-between;color:{C['muted']};font-size:9px;margin-top:2px;">
    <span>bearish</span><span>neutral</span><span>bullish</span>
  </div>
</div>"""

            bar_1d = _prob_bar(tabpfn_1d_prob, "1d")
            bar_5d = _prob_bar(tabpfn_5d_prob, "5d") if tabpfn_5d_prob is not None else ""

            ret_1d_color = C["green"] if (tabpfn_1d_ret or 0) >= 0 else C["red"]
            ret_5d_color = C["green"] if (tabpfn_5d_ret or 0) >= 0 else C["red"]

            ret_row = f"""<div style="display:flex;gap:16px;margin-top:8px;font-size:11px;">
  <div>Est 1d return: <span style="color:{ret_1d_color};font-weight:700;">{tabpfn_1d_ret:+.2f}%</span></div>
  {'<div>Est 5d return: <span style="color:' + ret_5d_color + ';font-weight:700;">' + f"{tabpfn_5d_ret:+.2f}%" + '</span></div>' if tabpfn_5d_ret is not None else ''}
</div>"""

            shadow_label = C["purple"]
            tabpfn_section = f"""<div class="agent-section">
  <div class="agent-section-hdr" style="color:{shadow_label};">
    <span class="agent-section-name">TABPFN SHADOW</span>
    <span class="agent-section-badge" style="color:{shadow_label};border-color:{shadow_label};background:{shadow_label}22;">SHADOW ONLY</span>
  </div>
  <div style="font-size:10px;color:{C['muted']};margin-top:4px;">
    Trained on {tabpfn_n_train} historical days · read-only · zero trade impact
  </div>
  {bar_1d}
  {bar_5d}
  {ret_row}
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
    {tabpfn_section}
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


# ── C5: Phase C analytical dashboard endpoints ─────────────────────────────────

@app.route("/api/governance-log")
def governance_log():
    """Return last 50 governance decisions."""
    if not _logged_in():
        return {"error": "unauthorized"}, 401
    path = os.path.join(os.path.dirname(__file__), "..", "performance", "governance_log.json")
    try:
        with open(path) as f:
            data = json.load(f)
        return json.dumps(list(reversed(data[-50:])), default=str), 200, {"Content-Type": "application/json"}
    except Exception:
        return json.dumps([]), 200, {"Content-Type": "application/json"}


@app.route("/api/portfolio-heat")
def portfolio_heat_api():
    """Return current portfolio heat score."""
    if not _logged_in():
        return {"error": "unauthorized"}, 401
    try:
        from performance.tracker import PerformanceTracker
        from agents.risk_manager import portfolio_heat
        tracker = PerformanceTracker()
        open_trades = tracker.get_open_trades()
        net_delta, level = portfolio_heat(open_trades)
        return json.dumps({"net_delta": net_delta, "level": level, "open_count": len(open_trades)}), 200, {"Content-Type": "application/json"}
    except Exception as e:
        return json.dumps({"error": str(e), "net_delta": 0.0, "level": "unknown"}), 200, {"Content-Type": "application/json"}


@app.route("/api/signal-log-summary")
def signal_log_summary():
    """Return direction accuracy from signal log."""
    if not _logged_in():
        return {"error": "unauthorized"}, 401
    path = os.path.join(os.path.dirname(__file__), "..", "performance", "signal_log.json")
    try:
        with open(path) as f:
            entries = json.load(f)
        checked = [e for e in entries if e.get("outcome_checked")]
        if not checked:
            return json.dumps({"checked": 0, "direction_accuracy": None}), 200, {"Content-Type": "application/json"}
        correct = sum(1 for e in checked if e.get("direction_correct"))
        return json.dumps({
            "checked": len(checked),
            "direction_accuracy": round(correct / len(checked), 4),
            "recent_30": len(checked[-30:]),
        }), 200, {"Content-Type": "application/json"}
    except Exception:
        return json.dumps({"checked": 0, "direction_accuracy": None}), 200, {"Content-Type": "application/json"}


@app.route("/api/tabpfn-stats")
def tabpfn_stats_api():
    """Return TabPFN nightly walk-forward accuracy stats."""
    if not _logged_in():
        return {"error": "unauthorized"}, 401
    path = os.path.join(os.path.dirname(__file__), "..", "performance", "tabpfn_stats.json")
    try:
        with open(path) as f:
            data = json.load(f)
        return json.dumps(data, default=str), 200, {"Content-Type": "application/json"}
    except Exception:
        return json.dumps({
            "dir_accuracy_1d": None,
            "dir_accuracy_5d": None,
            "mae_1d": None,
            "mae_5d": None,
            "n_evaluated": 0,
            "last_run": None,
        }), 200, {"Content-Type": "application/json"}


# ── Entry point ────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    pid_file = os.path.join(os.path.dirname(__file__), "..", "dashboard.pid")
    with open(pid_file, "w") as f:
        f.write(str(os.getpid()))
    print(f"Dashboard: http://0.0.0.0:{PORT}")
    print(f"Login: {DASHBOARD_USER} / {DASHBOARD_PASS}")
    app.run(host="0.0.0.0", port=PORT, debug=False)
