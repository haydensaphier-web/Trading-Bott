"""
FETCH LIVE OPTIONS CHAIN WITH GREEKS
=====================================
This script connects to Alpaca's paper trading API and pulls
real options data with Greeks for any stock you choose.

BEFORE RUNNING THIS SCRIPT:
1. Go to https://alpaca.markets and create a free account
2. In your dashboard, go to "API Keys" and generate a key pair
3. Copy your API Key and Secret Key
4. Create a file called .env in your trading-bot folder with:

   ALPACA_API_KEY=your_key_here
   ALPACA_SECRET_KEY=your_secret_here

HOW TO RUN:
    cd ~/trading-bot
    source trading_env/bin/activate
    pip install alpaca-py python-dotenv pandas tabulate
    python3 options_greeks.py
"""

import os
from datetime import datetime, timedelta
from dotenv import load_dotenv
import pandas as pd

# ============================================================
# STEP 1: Connect to Alpaca
# ============================================================

# Load your API keys from the .env file
# This keeps your keys safe and out of your code
load_dotenv()

API_KEY = os.getenv("ALPACA_API_KEY")
SECRET_KEY = os.getenv("ALPACA_SECRET_KEY")

# Check if keys are set
if not API_KEY or not SECRET_KEY:
    print("=" * 55)
    print("  ⚠️  API KEYS NOT FOUND")
    print("=" * 55)
    print()
    print("You need to create a .env file in your trading-bot")
    print("folder with your Alpaca API keys.")
    print()
    print("Step 1: Go to https://alpaca.markets")
    print("Step 2: Create a free account")
    print("Step 3: Go to 'API Keys' in your dashboard")
    print("Step 4: Click 'Generate' to create keys")
    print("Step 5: Create a file called .env with:")
    print()
    print('   ALPACA_API_KEY=PKxxxxxxxxxxxx')
    print('   ALPACA_SECRET_KEY=xxxxxxxxxxxxxxxx')
    print()
    print("Then run this script again!")
    print()

    # ── DEMO MODE ──
    # Since you don't have keys yet, let's show you what
    # the output will look like with sample data
    print("=" * 55)
    print("  📊 RUNNING IN DEMO MODE (sample data)")
    print("=" * 55)
    print()

    run_demo_mode()
    exit()


def run_demo_mode():
    """Shows what the real output looks like using sample data"""

    ticker = "AAPL"
    stock_price = 228.50

    print(f"Ticker: {ticker}")
    print(f"Current Price: ${stock_price:.2f}")
    print()

    # Sample options chain data (realistic values)
    sample_calls = pd.DataFrame([
        {"Strike": 230, "Exp": "2026-04-17", "DTE": 44, "Bid": 5.20,
         "Ask": 5.45, "Delta": 0.45, "Gamma": 0.032, "Theta": -0.08,
         "Vega": 0.28, "IV": 0.31, "Volume": 1250},
        {"Strike": 235, "Exp": "2026-04-17", "DTE": 44, "Bid": 3.10,
         "Ask": 3.30, "Delta": 0.32, "Gamma": 0.028, "Theta": -0.07,
         "Vega": 0.25, "IV": 0.30, "Volume": 890},
        {"Strike": 240, "Exp": "2026-04-17", "DTE": 44, "Bid": 1.65,
         "Ask": 1.80, "Delta": 0.21, "Gamma": 0.022, "Theta": -0.06,
         "Vega": 0.20, "IV": 0.29, "Volume": 2100},
        {"Strike": 245, "Exp": "2026-04-17", "DTE": 44, "Bid": 0.75,
         "Ask": 0.88, "Delta": 0.13, "Gamma": 0.015, "Theta": -0.04,
         "Vega": 0.14, "IV": 0.28, "Volume": 1560},
        {"Strike": 250, "Exp": "2026-04-17", "DTE": 44, "Bid": 0.30,
         "Ask": 0.38, "Delta": 0.07, "Gamma": 0.008, "Theta": -0.02,
         "Vega": 0.08, "IV": 0.27, "Volume": 3200},
    ])

    sample_puts = pd.DataFrame([
        {"Strike": 225, "Exp": "2026-04-17", "DTE": 44, "Bid": 4.80,
         "Ask": 5.05, "Delta": -0.42, "Gamma": 0.030, "Theta": -0.07,
         "Vega": 0.27, "IV": 0.30, "Volume": 980},
        {"Strike": 220, "Exp": "2026-04-17", "DTE": 44, "Bid": 2.90,
         "Ask": 3.10, "Delta": -0.30, "Gamma": 0.026, "Theta": -0.06,
         "Vega": 0.23, "IV": 0.29, "Volume": 1150},
        {"Strike": 215, "Exp": "2026-04-17", "DTE": 44, "Bid": 1.55,
         "Ask": 1.72, "Delta": -0.20, "Gamma": 0.020, "Theta": -0.05,
         "Vega": 0.18, "IV": 0.28, "Volume": 760},
        {"Strike": 210, "Exp": "2026-04-17", "DTE": 44, "Bid": 0.70,
         "Ask": 0.82, "Delta": -0.12, "Gamma": 0.013, "Theta": -0.03,
         "Vega": 0.12, "IV": 0.27, "Volume": 1430},
        {"Strike": 205, "Exp": "2026-04-17", "DTE": 44, "Bid": 0.25,
         "Ask": 0.35, "Delta": -0.06, "Gamma": 0.007, "Theta": -0.02,
         "Vega": 0.07, "IV": 0.26, "Volume": 2870},
    ])

    # ── Display calls ──
    print("=" * 70)
    print(f"  📞 CALL OPTIONS — strikes above ${stock_price:.2f}")
    print("  (You would SELL these for naked call strategy)")
    print("=" * 70)
    print()
    print(format_options_table(sample_calls))
    print()

    # ── Display puts ──
    print("=" * 70)
    print(f"  📉 PUT OPTIONS — strikes below ${stock_price:.2f}")
    print("  (You would SELL these for naked put strategy)")
    print("=" * 70)
    print()
    print(format_options_table(sample_puts))
    print()

    # ── Analysis for naked call ──
    print("=" * 70)
    print("  🔍 NAKED CALL ANALYSIS")
    print("=" * 70)
    print()
    analyze_naked_options(sample_calls, stock_price, "call")

    # ── Analysis for naked put ──
    print()
    print("=" * 70)
    print("  🔍 NAKED PUT ANALYSIS")
    print("=" * 70)
    print()
    analyze_naked_options(sample_puts, stock_price, "put")

    # ── Greek explanations ──
    print()
    print_greek_guide()


def format_options_table(df):
    """Formats the options data into a readable table"""

    lines = []
    header = (
        f"{'Strike':>7} │ {'DTE':>4} │ {'Bid':>6} │ {'Ask':>6} │ "
        f"{'Delta':>7} │ {'Gamma':>7} │ {'Theta':>7} │ {'Vega':>6} │ "
        f"{'IV':>6} │ {'Volume':>7}"
    )
    separator = "─" * len(header)

    lines.append(header)
    lines.append(separator)

    for _, row in df.iterrows():
        line = (
            f"${row['Strike']:>5.0f} │ {row['DTE']:>4} │ "
            f"${row['Bid']:>5.2f} │ ${row['Ask']:>5.2f} │ "
            f"{row['Delta']:>+7.3f} │ {row['Gamma']:>7.4f} │ "
            f"{row['Theta']:>+7.3f} │ {row['Vega']:>6.3f} │ "
            f"{row['IV']:>5.0%} │ {row['Volume']:>7,}"
        )
        lines.append(line)

    return "\n".join(lines)


def analyze_naked_options(chain, stock_price, option_type):
    """
    Analyzes each contract and scores it for a naked selling strategy.
    This is the logic your Signal Agent would use.
    """

    print(f"  Scoring each strike for naked {option_type} selling:")
    print(f"  (Higher score = better candidate)")
    print()

    results = []

    for _, row in chain.iterrows():
        delta = abs(row["Delta"])
        theta = abs(row["Theta"])
        gamma = row["Gamma"]
        vega = row["Vega"]
        bid = row["Bid"]
        strike = row["Strike"]

        # ── SCORE COMPONENTS ──

        # 1. Delta score (0-30 points)
        #    Sweet spot: 0.15-0.30 for calls, 0.20-0.35 for puts
        if option_type == "call":
            ideal_low, ideal_high = 0.15, 0.30
        else:
            ideal_low, ideal_high = 0.20, 0.35

        if ideal_low <= delta <= ideal_high:
            delta_score = 30  # Perfect range
        elif delta < ideal_low:
            delta_score = 15  # Too far OTM (safe but low premium)
        else:
            delta_score = 10  # Too close to ATM (risky)

        # 2. Theta efficiency score (0-30 points)
        #    Higher theta relative to delta = more income per unit of risk
        if delta > 0:
            theta_efficiency = theta / delta
        else:
            theta_efficiency = 0
        theta_score = min(30, theta_efficiency * 100)

        # 3. Gamma risk score (0-20 points)
        #    Lower gamma = more predictable position
        if gamma < 0.015:
            gamma_score = 20  # Low gamma — safe
        elif gamma < 0.025:
            gamma_score = 12  # Moderate gamma
        else:
            gamma_score = 5   # High gamma — risky

        # 4. Premium score (0-20 points)
        #    Is the bid price worth the risk?
        #    Minimum $0.50 premium to justify commission + risk
        if bid >= 1.50:
            premium_score = 20
        elif bid >= 0.75:
            premium_score = 12
        elif bid >= 0.50:
            premium_score = 8
        else:
            premium_score = 2  # Not worth trading

        total_score = delta_score + theta_score + gamma_score + premium_score

        # Calculate key metrics
        if option_type == "call":
            distance = strike - stock_price
            distance_pct = (distance / stock_price) * 100
        else:
            distance = stock_price - strike
            distance_pct = (distance / stock_price) * 100

        # Probability of profit (rough approximation from delta)
        prob_profit = (1 - delta) * 100

        # Max daily income per contract
        daily_income = theta * 100  # theta is per share, contracts are 100 shares

        # Annual return on margin (rough: margin ≈ 20% of stock price × 100)
        margin_required = stock_price * 0.20 * 100
        if margin_required > 0:
            annual_return = (bid * 100 / margin_required) * (365 / row["DTE"]) * 100
        else:
            annual_return = 0

        results.append({
            "strike": strike,
            "score": total_score,
            "prob_profit": prob_profit,
            "daily_income": daily_income,
            "annual_return": annual_return,
            "distance_pct": distance_pct,
            "bid": bid,
            "delta_score": delta_score,
            "theta_score": theta_score,
            "gamma_score": gamma_score,
            "premium_score": premium_score,
        })

    # Sort by score
    results.sort(key=lambda x: x["score"], reverse=True)

    # Display results
    for i, r in enumerate(results):
        marker = " 👈 BEST" if i == 0 else ""
        print(f"  Strike ${r['strike']:.0f}  │  Score: {r['score']:.0f}/100{marker}")
        print(f"    ├─ {r['distance_pct']:.1f}% out of the money")
        print(f"    ├─ ~{r['prob_profit']:.0f}% probability of profit")
        print(f"    ├─ ${r['daily_income']:.2f}/day theta income per contract")
        print(f"    ├─ ~{r['annual_return']:.0f}% annualized return on margin")
        print(f"    ├─ Premium collected: ${r['bid']:.2f} (${r['bid']*100:.0f} per contract)")
        print(f"    └─ Breakdown: Delta={r['delta_score']:.0f} Theta={r['theta_score']:.0f} "
              f"Gamma={r['gamma_score']:.0f} Premium={r['premium_score']:.0f}")
        print()


def print_greek_guide():
    """Prints a reference guide explaining what each Greek means"""

    print("=" * 70)
    print("  📖 GREEKS QUICK REFERENCE")
    print("=" * 70)
    print()
    print("  DELTA (Δ) — Directional Risk")
    print("  ─────────────────────────────────────────────────")
    print("  What it means:  Price change per $1 stock move")
    print("  You want:       -0.15 to -0.30 (calls) or -0.20 to -0.35 (puts)")
    print("  Example:        Delta -0.20 → stock up $1 → you lose $20/contract")
    print("  Rule:           Lower delta = farther OTM = safer but less premium")
    print()
    print("  THETA (Θ) — Time Decay (YOUR PROFIT ENGINE)")
    print("  ─────────────────────────────────────────────────")
    print("  What it means:  How much value the option loses per day")
    print("  You want:       As HIGH as possible (you collect this as seller)")
    print("  Example:        Theta -0.06 → you earn $6/day per contract")
    print("  Rule:           Peaks at 25-45 DTE — this is your entry window")
    print()
    print("  GAMMA (Γ) — Acceleration Risk")
    print("  ─────────────────────────────────────────────────")
    print("  What it means:  How fast delta changes during big moves")
    print("  You want:       As LOW as possible (predictable risk)")
    print("  Example:        High gamma → safe position can flip dangerous fast")
    print("  Rule:           Spikes near expiration — close before 10 DTE")
    print()
    print("  VEGA (ν) — Volatility Risk")
    print("  ─────────────────────────────────────────────────")
    print("  What it means:  Price change per 1% change in implied volatility")
    print("  You want:       Sell when IV is HIGH (above 50th percentile)")
    print("  Example:        Vega 0.20, IV drops 5% → you profit $100/contract")
    print("  Rule:           Never sell options into low IV — bad premiums + risk")
    print()
    print("  IMPLIED VOLATILITY (IV) — The Market's Fear Gauge")
    print("  ─────────────────────────────────────────────────")
    print("  What it means:  How much the market expects the stock to move")
    print("  You want:       Sell when IV is high, buy back when IV is low")
    print("  Example:        IV 30% → market expects ~30% annual price swing")
    print("  Rule:           Check IV Rank — above 50 is good for selling")
    print()
    print("=" * 70)
    print("  🎯 THE KEY INSIGHT FOR OPTION SELLERS:")
    print("  Theta is how you MAKE money.")
    print("  Delta, Gamma, and Vega are how you LOSE money.")
    print("  Your job is to maximize theta while keeping the others in check.")
    print("=" * 70)


# ============================================================
# LIVE MODE — runs when API keys are present
# ============================================================

def run_live_mode():
    """Fetches real options data from Alpaca"""

    from alpaca.trading.client import TradingClient
    from alpaca.data.historical.option import OptionHistoricalDataClient
    from alpaca.data.requests import OptionChainRequest, OptionSnapshotRequest
    from alpaca.trading.requests import GetOptionContractsRequest
    from alpaca.trading.enums import AssetStatus

    print("🔌 Connecting to Alpaca...")

    # Connect to Alpaca
    trading_client = TradingClient(API_KEY, SECRET_KEY, paper=True)
    option_data_client = OptionHistoricalDataClient(API_KEY, SECRET_KEY)

    # Get account info
    account = trading_client.get_account()
    print(f"✅ Connected! Account equity: ${float(account.equity):,.2f}")
    print()

    # ── Choose your ticker ──
    ticker = input("Enter a stock ticker (e.g., AAPL, MSFT, TSLA): ").upper().strip()
    if not ticker:
        ticker = "AAPL"

    print(f"\n📥 Fetching options chain for {ticker}...")

    # ── Get current stock price ──
    from alpaca.data.historical.stock import StockHistoricalDataClient
    from alpaca.data.requests import StockLatestQuoteRequest

    stock_client = StockHistoricalDataClient(API_KEY, SECRET_KEY)
    quote = stock_client.get_stock_latest_quote(StockLatestQuoteRequest(
        symbol_or_symbols=ticker
    ))
    stock_price = float(quote[ticker].ask_price + quote[ticker].bid_price) / 2
    print(f"💲 {ticker} current price: ${stock_price:.2f}")

    # ── Fetch options contracts ──
    # Look for options expiring 25-45 days from now
    min_expiry = datetime.now().date() + timedelta(days=25)
    max_expiry = datetime.now().date() + timedelta(days=45)

    try:
        contracts_request = GetOptionContractsRequest(
            underlying_symbols=[ticker],
            status=AssetStatus.ACTIVE,
            expiration_date_gte=str(min_expiry),
            expiration_date_lte=str(max_expiry),
        )
        contracts = trading_client.get_option_contracts(contracts_request)

        if not contracts or len(contracts) == 0:
            print(f"No options found for {ticker} in the 25-45 DTE window.")
            print("Try a larger stock like AAPL, MSFT, or SPY.")
            return

        print(f"📊 Found {len(contracts)} option contracts")

        # Get snapshots with Greeks
        symbols = [c.symbol for c in contracts]

        # Alpaca limits snapshot requests, so we batch
        batch_size = 50
        all_snapshots = {}
        for i in range(0, len(symbols), batch_size):
            batch = symbols[i:i + batch_size]
            try:
                snapshot_request = OptionSnapshotRequest(
                    symbol_or_symbols=batch
                )
                snapshots = option_data_client.get_option_snapshot(snapshot_request)
                all_snapshots.update(snapshots)
            except Exception as e:
                print(f"  ⚠️  Batch {i // batch_size + 1} partial error: {e}")

        # ── Build the options chain DataFrame ──
        rows = []
        for contract in contracts:
            snap = all_snapshots.get(contract.symbol)
            if not snap or not snap.greeks:
                continue

            dte = (contract.expiration_date - datetime.now().date()).days

            rows.append({
                "Symbol": contract.symbol,
                "Type": contract.type.value,
                "Strike": float(contract.strike_price),
                "Exp": str(contract.expiration_date),
                "DTE": dte,
                "Bid": float(snap.latest_quote.bid_price) if snap.latest_quote else 0,
                "Ask": float(snap.latest_quote.ask_price) if snap.latest_quote else 0,
                "Delta": float(snap.greeks.delta) if snap.greeks.delta else 0,
                "Gamma": float(snap.greeks.gamma) if snap.greeks.gamma else 0,
                "Theta": float(snap.greeks.theta) if snap.greeks.theta else 0,
                "Vega": float(snap.greeks.vega) if snap.greeks.vega else 0,
                "IV": float(snap.implied_volatility) if snap.implied_volatility else 0,
                "Volume": int(snap.latest_trade.size) if snap.latest_trade else 0,
            })

        if not rows:
            print("Could not fetch Greek data for these contracts.")
            print("This can happen outside market hours. Try during 9:30-4:00 ET.")
            return

        chain = pd.DataFrame(rows)

        # ── Split into calls and puts ──
        calls = chain[
            (chain["Type"] == "call") &
            (chain["Strike"] > stock_price) &
            (chain["Strike"] <= stock_price * 1.15)
        ].sort_values("Strike").head(5)

        puts = chain[
            (chain["Type"] == "put") &
            (chain["Strike"] < stock_price) &
            (chain["Strike"] >= stock_price * 0.85)
        ].sort_values("Strike", ascending=False).head(5)

        # ── Display results ──
        print()
        print("=" * 70)
        print(f"  📞 CALL OPTIONS — strikes above ${stock_price:.2f}")
        print("  (You would SELL these for naked call strategy)")
        print("=" * 70)
        print()
        if len(calls) > 0:
            print(format_options_table(calls))
            print()
            analyze_naked_options(calls, stock_price, "call")
        else:
            print("  No suitable call options found in this range.")

        print()
        print("=" * 70)
        print(f"  📉 PUT OPTIONS — strikes below ${stock_price:.2f}")
        print("  (You would SELL these for naked put strategy)")
        print("=" * 70)
        print()
        if len(puts) > 0:
            print(format_options_table(puts))
            print()
            analyze_naked_options(puts, stock_price, "put")
        else:
            print("  No suitable put options found in this range.")

        print()
        print_greek_guide()

    except Exception as e:
        print(f"\n❌ Error fetching options: {e}")
        print("\nCommon causes:")
        print("  - Options data requires a funded account (even $1)")
        print("  - Market may be closed (try during 9:30 AM - 4:00 PM ET)")
        print("  - The ticker may not have listed options")
        print(f"\nRunning demo mode instead...\n")
        run_demo_mode()


# ============================================================
# MAIN — decides whether to run live or demo
# ============================================================

if __name__ == "__main__":
    if API_KEY and SECRET_KEY:
        run_live_mode()
    else:
        # Demo mode already runs above when keys are missing
        pass
