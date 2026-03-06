import smtplib
from datetime import datetime
from email.mime.multipart import MIMEMultipart
from email.mime.text import MIMEText
from typing import Optional

from config import config
from utils.logger import get_logger

logger = get_logger(__name__)


def send_trade_recap(
    symbol: str,
    action: str,
    option_symbol: Optional[str],
    strike: Optional[float],
    expiry,
    contracts: int,
    reasoning: str,
    sector: str,
    dry_run: bool = False,
):
    """Send a trade execution recap email."""
    status = "DRY RUN" if dry_run else "LIVE ORDER"
    direction = "BUY CALL" if action == "buy_call" else "BUY PUT" if action == "buy_put" else "SKIP"
    subject = f"Trade Recap | {symbol} | {direction} | {datetime.now().strftime('%Y-%m-%d %H:%M')}"

    body = f"""
============================================================
TRADE RECAP — {datetime.now().strftime("%Y-%m-%d %H:%M ET")}
============================================================

STATUS      : {status}
SECTOR      : {sector}

------------------------------------------------------------
TRADE DETAILS
------------------------------------------------------------
Symbol      : {symbol}
Direction   : {direction}
Option      : {option_symbol or "N/A"}
Strike      : {f"${strike:.2f}" if strike else "N/A"}
Expiry      : {expiry or "N/A"}
Contracts   : {contracts}

------------------------------------------------------------
REASONING
------------------------------------------------------------
{reasoning}

============================================================
"""

    _send(subject, body)


def send_scan_summary(
    sector: str,
    sector_bias: str,
    sector_reasoning: str,
    decisions: list,
    dry_run: bool = False,
    include_sector_debrief: bool = False,
):
    """Send end-of-scan summary email with all decisions."""
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M ET")
    mode = "DRY RUN" if dry_run else "LIVE"
    scan_label = "9:45 AM OPEN" if include_sector_debrief else datetime.now().strftime("%I:%M %p")
    subject = f"[{scan_label}] {sector} | {mode} | {datetime.now().strftime('%Y-%m-%d')}"

    lines = [
        f"TRADING BOT — {timestamp}",
        f"{'=' * 60}",
        f"",
        f"MODE        : {mode}",
        f"SECTOR      : {sector} ({sector_bias.upper()})",
        f"",
    ]

    # Sector debrief only on the 9:45 AM scan
    if include_sector_debrief:
        lines += [
            f"{'=' * 60}",
            f"TODAY'S SECTOR DEBRIEF",
            f"{'=' * 60}",
            f"",
            f"  {sector_reasoning}",
            f"",
            f"  Bias     : {sector_bias.upper()}",
            f"  Watching : {', '.join(d.ticker for d in decisions)}",
            f"",
        ]

    lines += [
        f"{'=' * 60}",
        f"SCAN DECISIONS",
        f"{'=' * 60}",
        f"",
    ]

    for d in decisions:
        action_str = d.action.upper().replace("_", " ")
        lines.append(f"  {d.ticker:<6} → {action_str}")
        if d.action != "skip":
            lines.append(f"         Strike: ${d.strike} | Expiry: {d.expiry} | Contracts: {d.contracts}")
        lines.append(f"         {d.reasoning}")
        lines.append("")

    trades_placed = sum(1 for d in decisions if d.action != "skip")
    lines += [
        f"{'=' * 60}",
        f"Tickers scanned : {len(decisions)}",
        f"Trades placed   : {trades_placed}",
        f"{'=' * 60}",
    ]

    _send(subject, "\n".join(lines))


def _send(subject: str, body: str):
    if not config.EMAIL_SENDER or not config.EMAIL_PASSWORD:
        logger.warning("[Emailer] Email not configured — skipping send")
        return

    try:
        msg = MIMEMultipart()
        msg["From"] = config.EMAIL_SENDER
        msg["To"] = config.EMAIL_RECIPIENT
        msg["Subject"] = subject
        msg.attach(MIMEText(body, "plain"))

        with smtplib.SMTP(config.EMAIL_SMTP_SERVER, config.EMAIL_SMTP_PORT) as server:
            server.starttls()
            server.login(config.EMAIL_SENDER, config.EMAIL_PASSWORD)
            server.sendmail(config.EMAIL_SENDER, config.EMAIL_RECIPIENT, msg.as_string())

        logger.info(f"[Emailer] Sent: {subject}")
    except Exception as e:
        logger.error(f"[Emailer] Failed to send email: {e}")
