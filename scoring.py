# scoring.py
# Responsibility: Compute a Robustness Score (0–100) that summarises
# how closely the forward trading results match the backtest.
#
# WHY THIS MATTERS:
# A strategy might look great in backtest but fall apart in live markets
# due to overfitting, data snooping, or changed market conditions.
# The robustness score quantifies that gap.
#
# SCORING MODEL:
# Each component measures a different dimension of stability.
# A small deviation from backtest → high sub-score.
# A large deviation → low sub-score.
# The final score is a weighted average of all components.

import numpy as np


# ─────────────────────────────────────────────────────────────────────────────
# WEIGHT CONFIGURATION
# Weights must sum to 1.0
# Tune these based on what matters most for your trading style.
# ─────────────────────────────────────────────────────────────────────────────
SCORE_WEIGHTS = {
    "profit_factor":    0.20,   # How stable is the gross win/loss ratio?
    "expectancy":       0.20,   # How stable is expected value per trade?
    "drawdown":         0.25,   # Has risk/drawdown changed significantly? (highest weight)
    "win_rate":         0.15,   # Has the win/loss frequency changed?
    "trade_frequency":  0.20,   # Is the strategy still triggering as expected?
}

# Interpretation bands
SCORE_BANDS = [
    (80, 100, "Strong",   "✅", "#26a69a"),
    (60,  79, "Moderate", "⚡", "#ffa726"),
    (40,  59, "Weak",     "⚠️", "#ef6c00"),
    ( 0,  39, "Unstable", "🚨", "#ef5350"),
]


def _component_score(bt_val: float, fw_val: float, max_allowed_pct: float) -> float:
    """
    Core scoring function for a single metric.

    Logic:
    - Compute the absolute percentage deviation between forward and backtest.
    - Map deviation → score on a 0–100 scale.
    - 0% deviation → score of 100 (perfect match).
    - deviation >= max_allowed_pct → score of 0 (completely broken).
    - Linear interpolation between those two extremes.

    max_allowed_pct: the deviation at which the score hits zero.
    Think of it as the "red line" for each metric.
    """
    if bt_val == 0 or np.isnan(bt_val) or np.isnan(fw_val):
        return 50.0  # Neutral score when we can't compute

    deviation_pct = abs((fw_val - bt_val) / abs(bt_val)) * 100

    # Linear decay: score = 100 × (1 - deviation / max_allowed)
    raw_score = 100 * (1 - deviation_pct / max_allowed_pct)

    # Cap between 0 and 100 — can't go negative or above perfect
    return float(np.clip(raw_score, 0.0, 100.0))


def compute_robustness_score(metrics: dict) -> dict:
    """
    Master scoring function.

    Accepts the output of comparison.get_metrics_for_scoring().
    Returns a dict with:
        - overall_score (float 0–100)
        - sub_scores (dict of component → score)
        - interpretation (str label)
        - color (hex for UI rendering)
        - emoji (for visual indicator)
        - weights used (for transparency)

    MAX ALLOWED DEVIATIONS (the "red lines"):
    These define how much deviation makes a score hit zero.
    They are intentionally more lenient than the FLAG thresholds —
    flags catch specific dangers, scores measure overall stability.
    """

    # Max allowed deviation per component before score hits 0
    max_deviations = {
        "profit_factor":   60.0,   # PF can swing a lot in short forward periods
        "expectancy":      80.0,   # Expectancy is volatile with small sample sizes
        "drawdown":        100.0,  # Drawdown doubling in forward is a red line
        "win_rate":        40.0,   # Win rate shouldn't drift massively
        "trade_frequency": 70.0,   # Frequency can vary with market conditions
    }

    sub_scores = {
        "profit_factor": _component_score(
            metrics["bt_profit_factor"],
            metrics["fw_profit_factor"],
            max_deviations["profit_factor"]
        ),
        "expectancy": _component_score(
            metrics["bt_expectancy"],
            metrics["fw_expectancy"],
            max_deviations["expectancy"]
        ),
        "drawdown": _component_score(
            metrics["bt_max_drawdown"],
            metrics["fw_max_drawdown"],
            max_deviations["drawdown"]
        ),
        "win_rate": _component_score(
            metrics["bt_win_rate"],
            metrics["fw_win_rate"],
            max_deviations["win_rate"]
        ),
        "trade_frequency": _component_score(
            metrics["bt_trade_frequency"],
            metrics["fw_trade_frequency"],
            max_deviations["trade_frequency"]
        ),
    }

    # Weighted average
    overall = sum(
        sub_scores[k] * SCORE_WEIGHTS[k]
        for k in SCORE_WEIGHTS
    )
    overall = round(float(np.clip(overall, 0.0, 100.0)), 1)

    # Look up interpretation band
    interpretation = "Unstable"
    emoji = "🚨"
    color = "#ef5350"
    for low, high, label, em, col in SCORE_BANDS:
        if low <= overall <= high:
            interpretation = label
            emoji = em
            color = col
            break

    return {
        "overall_score":    overall,
        "sub_scores":       sub_scores,
        "interpretation":   interpretation,
        "emoji":            emoji,
        "color":            color,
        "weights":          SCORE_WEIGHTS,
    }


def format_sub_scores_table(score_result: dict) -> list[dict]:
    """
    Formats sub-scores into a clean list of dicts for table rendering.
    Makes the scoring transparent to the user.
    """
    label_map = {
        "profit_factor":   "Profit Factor Stability",
        "expectancy":      "Expectancy Stability",
        "drawdown":        "Drawdown Stability",
        "win_rate":        "Win Rate Consistency",
        "trade_frequency": "Trade Frequency Consistency",
    }

    rows = []
    for key, score in score_result["sub_scores"].items():
        weight = score_result["weights"][key]
        weighted = round(score * weight, 1)
        rows.append({
            "Component":       label_map[key],
            "Score (0–100)":   round(score, 1),
            "Weight":          f"{int(weight * 100)}%",
            "Weighted Score":  weighted,
            "Status":          "✅" if score >= 70 else "⚡" if score >= 50 else "🚨",
        })

    return rows