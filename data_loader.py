# data_loader.py
# EXTENDED in Phase 2:
# - Added load_forward_csv() for forward/demo trade history
# - Added normalize_to_schema() for common column mapping
# - Both loaders return identical schema for comparison engine

import pandas as pd
import numpy as np
import io


# ─────────────────────────────────────────────────────────────────────────────
# COMMON SCHEMA (what both backtest and forward DataFrames must look like)
# Columns: trade_id, close_time, profit, balance
# ─────────────────────────────────────────────────────────────────────────────

COMMON_SCHEMA = ["trade_id", "close_time", "profit", "balance"]


def load_mt5_csv(uploaded_file) -> pd.DataFrame:
    """
    Original backtest loader — unchanged from Phase 1.
    Returns normalized DataFrame with COMMON_SCHEMA columns.
    """
    raw_text = uploaded_file.read().decode("utf-8", errors="replace")
    df = _parse_raw(raw_text)
    df = _standardize(df)
    return df


def load_forward_csv(uploaded_file) -> pd.DataFrame:
    """
    NEW in Phase 2.
    Forward/demo trade history loader.
    Handles the same MT5 formats as the backtest loader,
    but also handles broker statement exports which may
    have slightly different column arrangements.

    Returns normalized DataFrame with COMMON_SCHEMA columns.
    """
    raw_text = uploaded_file.read().decode("utf-8", errors="replace")
    df = _parse_raw(raw_text)
    df = _standardize(df)
    return df


def _parse_raw(raw_text: str) -> pd.DataFrame:
    """
    Scans for the real header row (contains 'profit' and time/deal keyword).
    Skips MT5 metadata lines at the top of the export.
    """
    lines = raw_text.splitlines()
    header_index = None

    for i, line in enumerate(lines):
        lower = line.lower()
        if "profit" in lower and ("time" in lower or "deal" in lower or "#" in lower):
            header_index = i
            break

    if header_index is None:
        raise ValueError(
            "Could not detect a valid MT5 table header. "
            "Ensure the file was exported from MT5 Strategy Tester "
            "or your broker's trade history (Deals or Results tab)."
        )

    clean_csv = "\n".join(lines[header_index:])
    df = pd.read_csv(io.StringIO(clean_csv), sep=",", engine="python")
    df.columns = df.columns.str.strip()
    return df


def _standardize(df: pd.DataFrame) -> pd.DataFrame:
    """
    Maps raw MT5 columns to the internal COMMON_SCHEMA.
    Handles Format A (deals) and Format B (orders/results).
    Reconstructs balance if missing.
    """
    df = df.copy()

    # ── Profit ───────────────────────────────────────────────────────────────
    profit_col = _find_column(df, ["Profit", "profit", "Net profit"])
    df.rename(columns={profit_col: "profit"}, inplace=True)

    # ── Time ─────────────────────────────────────────────────────────────────
    time_col = _find_column(
        df, ["Close Time", "Time", "close_time", "CloseTime", "Date"], optional=True
    )
    if time_col:
        df.rename(columns={time_col: "close_time"}, inplace=True)
        df["close_time"] = pd.to_datetime(df["close_time"], errors="coerce")
    else:
        df["close_time"] = pd.date_range(
            start="2020-01-01", periods=len(df), freq="h"
        )

    # ── Balance ───────────────────────────────────────────────────────────────
    balance_col = _find_column(df, ["Balance", "balance"], optional=True)
    if balance_col:
        df.rename(columns={balance_col: "balance"}, inplace=True)
    else:
        df["balance"] = np.nan

    # ── Numeric conversion ────────────────────────────────────────────────────
    df["profit"] = pd.to_numeric(
        df["profit"].astype(str).str.replace(",", ""), errors="coerce"
    )
    df["balance"] = pd.to_numeric(
        df["balance"].astype(str).str.replace(",", ""), errors="coerce"
    )

    # ── Drop non-trade rows (deposits, credits, balance adjustments) ──────────
    for col in ["Type", "type"]:
        if col in df.columns:
            df = df[
                ~df[col].astype(str).str.lower().isin(["balance", "credit", "deposit"])
            ]
            break

    # ── Keep only closed trade rows (Direction == "out") ─────────────────────
    # This avoids double-counting open + close rows from Format A
    for col in ["Direction", "direction"]:
        if col in df.columns:
            df = df[df[col].astype(str).str.lower() == "out"]
            break

    df = df.dropna(subset=["profit"])
    df = df[df["profit"] != 0.0]

    # ── Sort chronologically ──────────────────────────────────────────────────
    df = df.sort_values("close_time").reset_index(drop=True)
    df["trade_id"] = df.index + 1

    # ── Reconstruct balance if missing ────────────────────────────────────────
    if df["balance"].isna().all():
        df["balance"] = 10_000.0 + df["profit"].cumsum()

    return df[COMMON_SCHEMA].copy()


def _find_column(
    df: pd.DataFrame, candidates: list, optional: bool = False
) -> str | None:
    for name in candidates:
        if name in df.columns:
            return name
    if optional:
        return None
    raise ValueError(
        f"Could not find any of: {candidates}. "
        f"Found columns: {list(df.columns)}"
    )


def get_dataset_summary(df: pd.DataFrame, label: str) -> dict:
    """
    NEW in Phase 2.
    Returns a quick summary dict for display — used in comparison UI.
    """
    return {
        "label": label,
        "trades": len(df),
        "date_from": df["close_time"].min().strftime("%Y-%m-%d"),
        "date_to": df["close_time"].max().strftime("%Y-%m-%d"),
        "starting_balance": round(float(df["balance"].iloc[0] - df["profit"].iloc[0]), 2),
        "ending_balance": round(float(df["balance"].iloc[-1]), 2),
    }