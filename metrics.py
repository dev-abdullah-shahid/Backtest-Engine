# metrics.py
# Responsibility: Calculate all trade performance metrics from
# the standardized DataFrame.

import pandas as pd
import numpy as np
from drawdown import compute_max_drawdown, compute_calmar_ratio


def compute_all_metrics(df: pd.DataFrame) -> dict:
    """
    Master function. Accepts the standardized DataFrame and
    returns a dictionary of all key performance metrics.
    """
    profits = df["profit"]
    balance = df["balance"]

    winning_trades = profits[profits > 0]
    losing_trades = profits[profits < 0]

    # ── Core counts ──────────────────────────────────────────────────────────
    total_trades = len(profits)
    win_count = len(winning_trades)
    loss_count = len(losing_trades)

    # ── Win rate ─────────────────────────────────────────────────────────────
    # What percentage of trades were profitable?
    win_rate = (win_count / total_trades * 100) if total_trades > 0 else 0.0

    # ── Net profit ───────────────────────────────────────────────────────────
    net_profit = float(profits.sum())

    # ── Profit factor ────────────────────────────────────────────────────────
    # Gross Wins / Gross Losses (absolute).
    # A PF > 1 means the system makes more than it loses.
    # PF of 1.5 means for every $1 lost, you make $1.50.
    gross_profit = float(winning_trades.sum())
    gross_loss = float(losing_trades.sum())  # this is negative
    profit_factor = (
        round(gross_profit / abs(gross_loss), 2)
        if gross_loss != 0 else float("inf")
    )

    # ── Average win and loss ─────────────────────────────────────────────────
    avg_win = float(winning_trades.mean()) if len(winning_trades) > 0 else 0.0
    avg_loss = float(losing_trades.mean()) if len(losing_trades) > 0 else 0.0  # negative

    # ── Expectancy ───────────────────────────────────────────────────────────
    # Expected value per trade in dollar terms.
    # Formula: (Win Rate × Avg Win) + (Loss Rate × Avg Loss)
    # A positive expectancy means the system is profitable on average per trade.
    loss_rate = 1.0 - (win_rate / 100)
    expectancy = round(
        (win_rate / 100 * avg_win) + (loss_rate * avg_loss), 2
    )

    # ── Drawdown ─────────────────────────────────────────────────────────────
    max_dd = compute_max_drawdown(balance)

    # ── Net profit as percentage of starting balance ──────────────────────────
    starting_balance = float(balance.iloc[0] - df["profit"].iloc[0])
    net_profit_pct = round((net_profit / starting_balance * 100), 2) if starting_balance > 0 else 0.0

    # ── Calmar ratio ─────────────────────────────────────────────────────────
    calmar = compute_calmar_ratio(net_profit_pct, max_dd)

    # ── Largest single win and loss ───────────────────────────────────────────
    largest_win = float(winning_trades.max()) if len(winning_trades) > 0 else 0.0
    largest_loss = float(losing_trades.min()) if len(losing_trades) > 0 else 0.0

    return {
        "total_trades": total_trades,
        "win_count": win_count,
        "loss_count": loss_count,
        "win_rate": round(win_rate, 1),
        "net_profit": round(net_profit, 2),
        "net_profit_pct": net_profit_pct,
        "gross_profit": round(gross_profit, 2),
        "gross_loss": round(gross_loss, 2),
        "profit_factor": profit_factor,
        "avg_win": round(avg_win, 2),
        "avg_loss": round(avg_loss, 2),
        "expectancy": expectancy,
        "max_drawdown_pct": round(max_dd, 2),
        "calmar_ratio": calmar,
        "largest_win": round(largest_win, 2),
        "largest_loss": round(largest_loss, 2),
        "starting_balance": round(starting_balance, 2),
    }