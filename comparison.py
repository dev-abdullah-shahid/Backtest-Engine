# comparison.py
# Responsibility: Compare backtest vs forward trade metrics.
#
# This module:
#   1. Computes metrics for both datasets (reuses metrics.py logic)
#   2. Calculates percentage deviation for each metric
#   3. Flags metrics that exceed deviation thresholds
#   4. Returns structured comparison data for UI and PDF rendering

import pandas as pd
import numpy as np
from metrics import compute_all_metrics


# ─────────────────────────────────────────────────────────────────────────────
# DEVIATION THRESHOLDS
# These define what counts as a "significant" divergence between
# backtest and forward performance. Tune these to your risk tolerance.
# ─────────────────────────────────────────────────────────────────────────────
DEVIATION_THRESHOLDS = {
    "expectancy":        30.0,   # % — forward expectancy deviates > 30% from backtest
    "profit_factor":     25.0,   # % — forward PF deviates > 25%
    "max_drawdown_pct":  40.0,   # % — forward max DD is > 40% worse than backtest
    "win_rate":          15.0,   # % — win rate deviates > 15 percentage points
    "trade_frequency":   30.0,   # % — trades per month drops > 30%
}


def compute_trade_frequency(df: pd.DataFrame) -> float:
    """
    Computes average number of trades per calendar month.

    Why this matters: If a strategy was trading 40x/month in backtest
    but only 15x/month in forward, that's a signal the entry conditions
    are not triggering as expected in live markets.
    """
    if len(df) < 2:
        return float(len(df))

    date_range_days = (df["close_time"].max() - df["close_time"].min()).days
    if date_range_days == 0:
        return float(len(df))

    months = max(date_range_days / 30.44, 0.1)  # 30.44 = avg days per month
    return round(len(df) / months, 2)


def safe_deviation(forward_val: float, backtest_val: float) -> float:
    """
    Calculates percentage deviation of forward vs backtest.

    Formula: ((Forward - Backtest) / abs(Backtest)) * 100

    Positive = forward is higher than backtest (good for profit, bad for drawdown)
    Negative = forward is lower than backtest

    Returns 0.0 if backtest value is zero to avoid division by zero.
    """
    if backtest_val == 0 or np.isnan(backtest_val) or np.isnan(forward_val):
        return 0.0
    return round(((forward_val - backtest_val) / abs(backtest_val)) * 100, 2)


def build_comparison_table(
    backtest_df: pd.DataFrame,
    forward_df: pd.DataFrame
) -> pd.DataFrame:
    """
    Master comparison function.

    Computes all metrics for both datasets, calculates deviations,
    and flags metrics that exceed the defined thresholds.

    Returns a DataFrame where each row is one metric, with columns:
        Metric | Backtest | Forward | Deviation % | Flagged | Higher_is_Better
    """
    bt_metrics = compute_all_metrics(backtest_df)
    fw_metrics = compute_all_metrics(forward_df)

    bt_freq = compute_trade_frequency(backtest_df)
    fw_freq = compute_trade_frequency(forward_df)

    # ── Define which metrics to compare ──────────────────────────────────────
    # Format: (display_name, bt_key, fw_key, higher_is_better, threshold_key)
    metric_definitions = [
        ("Net Profit ($)",      "net_profit",       "net_profit",       True,  None),
        ("Net Profit (%)",      "net_profit_pct",   "net_profit_pct",   True,  None),
        ("Profit Factor",       "profit_factor",    "profit_factor",    True,  "profit_factor"),
        ("Win Rate (%)",        "win_rate",         "win_rate",         True,  "win_rate"),
        ("Expectancy ($)",      "expectancy",       "expectancy",       True,  "expectancy"),
        ("Avg Win ($)",         "avg_win",          "avg_win",          True,  None),
        ("Avg Loss ($)",        "avg_loss",         "avg_loss",         False, None),
        ("Max Drawdown (%)",    "max_drawdown_pct", "max_drawdown_pct", False, "max_drawdown_pct"),
        ("Total Trades",        "total_trades",     "total_trades",     True,  None),
        ("Largest Win ($)",     "largest_win",      "largest_win",      True,  None),
        ("Largest Loss ($)",    "largest_loss",     "largest_loss",     False, None),
        ("Calmar Ratio",        "calmar_ratio",     "calmar_ratio",     True,  None),
    ]

    rows = []
    for display_name, bt_key, fw_key, higher_is_better, threshold_key in metric_definitions:
        bt_val = bt_metrics.get(bt_key, 0.0)
        fw_val = fw_metrics.get(fw_key, 0.0)
        deviation = safe_deviation(fw_val, bt_val)

        # Check if this metric exceeds the deviation threshold
        flagged = False
        if threshold_key and threshold_key in DEVIATION_THRESHOLDS:
            threshold = DEVIATION_THRESHOLDS[threshold_key]
            # For metrics where lower is better (like drawdown),
            # a positive deviation (forward is WORSE) is the danger signal
            if not higher_is_better:
                flagged = deviation > threshold
            else:
                flagged = abs(deviation) > threshold

        rows.append({
            "Metric":            display_name,
            "Backtest":          bt_val,
            "Forward":           fw_val,
            "Deviation (%)":     deviation,
            "Flagged":           flagged,
            "Higher_is_Better":  higher_is_better,
        })

    # Add trade frequency as a special row (computed separately)
    freq_deviation = safe_deviation(fw_freq, bt_freq)
    freq_flagged = abs(freq_deviation) > DEVIATION_THRESHOLDS["trade_frequency"]

    rows.append({
        "Metric":           "Trade Freq (per month)",
        "Backtest":         bt_freq,
        "Forward":          fw_freq,
        "Deviation (%)":    freq_deviation,
        "Flagged":          freq_flagged,
        "Higher_is_Better": True,
    })

    return pd.DataFrame(rows)


def get_flagged_warnings(comparison_df: pd.DataFrame) -> list[dict]:
    """
    Extracts only the flagged (threshold-exceeded) metrics
    and returns human-readable warning messages for the UI.
    """
    warnings = []
    flagged = comparison_df[comparison_df["Flagged"] == True]

    for _, row in flagged.iterrows():
        direction = "increased" if row["Deviation (%)"] > 0 else "decreased"
        warnings.append({
            "metric":    row["Metric"],
            "deviation": row["Deviation (%)"],
            "message": (
                f"⚠️ **{row['Metric']}** has {direction} by "
                f"{abs(row['Deviation (%)']):.1f}% in forward trading "
                f"(Backtest: {row['Backtest']:.2f} → Forward: {row['Forward']:.2f})"
            )
        })

    return warnings


def get_metrics_for_scoring(
    backtest_df: pd.DataFrame,
    forward_df: pd.DataFrame
) -> dict:
    """
    Returns a clean dict of just the metrics needed by the scoring engine.
    Keeps comparison.py and scoring.py loosely coupled.
    """
    bt = compute_all_metrics(backtest_df)
    fw = compute_all_metrics(forward_df)

    return {
        "bt_profit_factor":    bt["profit_factor"],
        "fw_profit_factor":    fw["profit_factor"],
        "bt_expectancy":       bt["expectancy"],
        "fw_expectancy":       fw["expectancy"],
        "bt_max_drawdown":     bt["max_drawdown_pct"],
        "fw_max_drawdown":     fw["max_drawdown_pct"],
        "bt_win_rate":         bt["win_rate"],
        "fw_win_rate":         fw["win_rate"],
        "bt_trade_frequency":  compute_trade_frequency(backtest_df),
        "fw_trade_frequency":  compute_trade_frequency(forward_df),
    }