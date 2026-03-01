# drawdown.py
# Responsibility: Compute the running drawdown series and
# the maximum drawdown (peak-to-trough, percentage-based).

import pandas as pd
import numpy as np


def compute_drawdown(balance_series: pd.Series) -> pd.Series:
    """
    Given a Series of balance values (one per trade),
    returns a Series of the same length where each value
    is the current drawdown percentage from the running peak.

    A drawdown of 0 means we are at or above all-time-high.
    A drawdown of 25 means we are 25% below the last peak.
    """
    # The running maximum up to each point in time.
    # .cummax() returns, at each index, the maximum value
    # seen from the start up to and including that index.
    running_peak = balance_series.cummax()

    # How far are we below the peak, in percentage terms?
    # When balance == peak, this is 0 (no drawdown).
    # When balance < peak, this is a positive number (drawdown depth).
    drawdown_pct = (running_peak - balance_series) / running_peak * 100

    return drawdown_pct


def compute_max_drawdown(balance_series: pd.Series) -> float:
    """
    Returns the maximum drawdown percentage across the full history.
    This is the single worst peak-to-trough dip, expressed as a percentage.
    """
    drawdown_pct = compute_drawdown(balance_series)
    return float(drawdown_pct.max())


def compute_calmar_ratio(net_profit_pct: float, max_drawdown_pct: float) -> float:
    """
    Calmar Ratio = Annual Return % / Max Drawdown %
    We approximate it as net profit % / max drawdown % for backtests
    where the time period isn't always 1 year.
    Returns 0 if max drawdown is 0 (no losing period).
    """
    if max_drawdown_pct == 0:
        return 0.0
    return round(net_profit_pct / max_drawdown_pct, 2)