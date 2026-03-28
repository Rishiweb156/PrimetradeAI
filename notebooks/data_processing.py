# data_processing.py

import pandas as pd
import numpy as np
from pathlib import Path

SENTIMENT_ORDER = ["Extreme Fear", "Fear", "Neutral", "Greed", "Extreme Greed"]

SENTIMENT_COLORS = {
    "Extreme Fear":  "#ff4d94",
    "Fear":          "#c77dff",
    "Neutral":       "#9d4edd",
    "Greed":         "#e040fb",
    "Extreme Greed": "#f72585",
}

SENTIMENT_BINS   = [0, 25, 45, 55, 75, 100]
SENTIMENT_LABELS = SENTIMENT_ORDER


# 1. Loaders

def load_fear_greed(path: str | Path) -> pd.DataFrame:
    """
    Load and clean the Fear & Greed Index CSV.
    Returns DataFrame with columns:
        date (datetime64), fgi_value (int), classification (Categorical)
    """
    df = pd.read_csv("data/fear_greed_index.csv")
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values("date").reset_index(drop=True)

    # Re-derive classification from value bins for full consistency
    df["classification"] = pd.cut(
        df["value"],
        bins=SENTIMENT_BINS,
        labels=SENTIMENT_LABELS,
        include_lowest=True,
    ).astype(str)

    df["classification"] = pd.Categorical(
        df["classification"], categories=SENTIMENT_ORDER, ordered=True
    )

    return df.rename(columns={"value": "fgi_value"})[["date", "fgi_value", "classification"]]


def read_trade_data(path: str | Path) -> pd.DataFrame:
    """
    Load and clean the Hyperliquid historical trade CSV.
    Normalises column names, parses timestamps, coerces numerics,
    and adds outcome flags used throughout the pipeline.
    """
    df = pd.read_csv("data/historical_data.csv")

    # Normalise column names to snake_case
    df.columns = (
        df.columns
        .str.strip()
        .str.lower()
        .str.replace(" ", "_", regex=False)
    )

    # Parse IST timestamp string (format: DD-MM-YYYY HH:MM)
    df["datetime"] = pd.to_datetime(df["timestamp_ist"], dayfirst=True, errors="coerce")
    df["date"]     = df["datetime"].dt.normalize()

    # Numeric coercion
    for col in ["execution_price", "size_tokens", "size_usd",
                "closed_pnl", "fee", "start_position"]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    # String cleanup
    df["side"]      = df["side"].str.strip().str.upper()
    df["direction"] = df["direction"].str.strip()

    # Trade outcome flags (used by helper functions below)
    df["is_closing_trade"] = np.where(df["closed_pnl"] != 0, True, False)
    df["is_winner"]        = df["closed_pnl"] > 0
    df["is_loser"]         = df["closed_pnl"] < 0

    return df.sort_values("datetime").reset_index(drop=True)

# 2. Merger


def merge_sentiment(trades: pd.DataFrame, fgi: pd.DataFrame) -> pd.DataFrame:
    """
    Left-join trades with the Fear & Greed Index on normalised date.
    Adds columns: fgi_value, classification.
    Prints coverage stats.
    """
    fgi_map        = fgi.copy()
    fgi_map["date"] = pd.to_datetime(fgi_map["date"]).dt.normalize()

    # Drop pre-existing sentiment columns to avoid conflicts on re-run
    trades = trades.drop(columns=["fgi_value", "classification"], errors="ignore")

    merged = trades.merge(fgi_map, on="date", how="left")
    merged["classification"] = pd.Categorical(
        merged["classification"], categories=SENTIMENT_ORDER, ordered=True
    )

    coverage  = merged["classification"].notna().mean() * 100
    unmatched = merged["classification"].isna().sum()
    print(f"[merge_sentiment] {len(merged):,} rows · {coverage:.1f}% matched · {unmatched} unmatched dates")
    return merged


# 3. Derived subsets

def get_closed_trades(df: pd.DataFrame) -> pd.DataFrame:
    """Filter dataset to include only trades where position is closed"""
    return df[df["is_closing_trade"]].copy()


def get_opening_trades(df: pd.DataFrame) -> pd.DataFrame:
    """Filter dataset to include only trades where position is opened"""
    return df[df["direction"].isin(["Open Long", "Open Short"])].copy()


def get_liquidations(df: pd.DataFrame) -> pd.DataFrame:
    """Return liquidation / auto-deleveraging events."""
    liq_types = [
        "Liquidated Isolated Short", "Liquidated Isolated Long",
        "Auto-Deleveraging",
    ]
    return df[df["direction"].isin(liq_types)].copy()

# 4. Aggregation helpers


def pnl_by_sentiment(closed: pd.DataFrame) -> pd.DataFrame:
    """
    Full PnL statistics per sentiment regime.
    Columns: total_pnl, avg_pnl, median_pnl, trade_count,
             win_rate, avg_win, avg_loss, profit_factor
    """
    def agg(g):
        wins   = g.loc[g["closed_pnl"] > 0, "closed_pnl"]
        losses = g.loc[g["closed_pnl"] < 0, "closed_pnl"]
        pf     = abs(wins.sum() / losses.sum()) if len(losses) and losses.sum() != 0 else np.inf
        return pd.Series({
            "total_pnl":     g["closed_pnl"].sum(),
            "avg_pnl":       g["closed_pnl"].mean(),
            "median_pnl":    g["closed_pnl"].median(),
            "trade_count":   len(g),
            "win_rate":      (g["closed_pnl"] > 0).mean() * 100,
            "avg_win":       wins.mean()   if len(wins)   else 0.0,
            "avg_loss":      losses.mean() if len(losses) else 0.0,
            "profit_factor": pf,
        })

    return (
        closed.groupby("classification", observed=True)
        .apply(agg)
        .reindex(SENTIMENT_ORDER)
        .round(2)
    )


def volume_by_sentiment(df: pd.DataFrame) -> pd.DataFrame:
    """Total and average trade volume (USD) per sentiment regime."""
    return (
        df.groupby("classification", observed=True)["size_usd"]
        .agg(total_volume="sum", avg_volume="mean", trade_count="count")
        .reindex(SENTIMENT_ORDER)
        .round(2)
    )


def long_short_by_sentiment(df: pd.DataFrame) -> pd.DataFrame:
    """
    Long vs Short open-position count per sentiment regime.
    Correctly counts only Open Long / Open Short direction rows.
    Adds L/S Ratio column.
    """
    opens = get_opening_trades(df)
    ls = (
        opens.groupby(["classification", "direction"], observed=True)
        .size()
        .unstack(fill_value=0)
        .reindex(SENTIMENT_ORDER)
    )
    for col in ["Open Long", "Open Short"]:
        if col not in ls.columns:
            ls[col] = 0
    ls["L/S Ratio"] = (ls["Open Long"] / ls["Open Short"].replace(0, np.nan)).round(2)
    return ls


def trader_summary(closed: pd.DataFrame) -> pd.DataFrame:
    """
    Per-trader aggregate statistics sorted by total PnL.
    Columns: total_pnl, trade_count, win_rate, avg_win,
             avg_loss, total_fees, net_pnl, best_trade, worst_trade
    """
    def agg(g):
        wins   = g.loc[g["closed_pnl"] > 0, "closed_pnl"]
        losses = g.loc[g["closed_pnl"] < 0, "closed_pnl"]
        return pd.Series({
            "total_pnl":   g["closed_pnl"].sum(),
            "trade_count": len(g),
            "win_rate":    (g["closed_pnl"] > 0).mean() * 100,
            "avg_win":     wins.mean()   if len(wins)   else 0.0,
            "avg_loss":    losses.mean() if len(losses) else 0.0,
            "total_fees":  g["fee"].sum(),
            "net_pnl":     g["closed_pnl"].sum() - g["fee"].sum(),
            "best_trade":  g["closed_pnl"].max(),
            "worst_trade": g["closed_pnl"].min(),
        })

    return (
        closed.groupby("account")
        .apply(agg)
        .sort_values("total_pnl", ascending=False)
        .round(2)
    )


def monthly_summary(closed: pd.DataFrame) -> pd.DataFrame:
    """
    Monthly PnL, average FGI score, and trade count.
    Index is pandas Period('M').
    """
    c = closed.copy()
    c["month"] = c["datetime"].dt.to_period("M")
    return (
        c.groupby("month")
        .agg(
            total_pnl   = ("closed_pnl", "sum"),
            avg_fgi     = ("fgi_value",  "mean"),
            trade_count = ("closed_pnl", "count"),
        )
        .round(2)
    )


def summary_stats(merged: pd.DataFrame) -> dict:
    """
    High-level dataset summary dictionary.
    Used by main.py for reporting and by the AI context builder.
    """
    closed = get_closed_trades(merged)
    return {
        "total_rows":     len(merged),
        "closed_trades":  len(closed),
        "total_pnl":      round(float(closed["closed_pnl"].sum()), 2),
        "total_volume":   round(float(merged["size_usd"].sum()), 2),
        "total_fees":     round(float(closed["fee"].sum()), 2),
        "net_pnl":        round(float(closed["closed_pnl"].sum() - closed["fee"].sum()), 2),
        "overall_wr":     round(float((closed["closed_pnl"] > 0).mean() * 100), 2),
        "unique_traders": int(merged["account"].nunique()),
        "unique_assets":  int(merged["coin"].nunique()),
        "date_start":     str(merged["date"].min()),
        "date_end":       str(merged["date"].max()),
    }


if __name__ == "__main__":
    import json, sys

    trades_path = sys.argv[1] if len(sys.argv) > 1 else "historical_data_csv"
    fgi_path    = sys.argv[2] if len(sys.argv) > 2 else "fear_greed_index.csv"

    trades = read_trade_data(trades_path)
    fgi    = load_fear_greed(fgi_path)
    merged = merge_sentiment(trades, fgi)
    print(json.dumps(summary_stats(merged), indent=2))