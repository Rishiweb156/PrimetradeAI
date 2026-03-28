"""
analysis.py
-----------
Statistical analysis, pattern detection, and strategy signal
generation for the Hyperliquid × Fear & Greed study.

Functions:
  1.  sentiment_performance      — full per-regime stats table
  2.  contrarian_signal_pnl      — close longs on Fear vs Greed days
  3.  sentiment_transitions      — regime-to-regime probability matrix
  4.  lag_correlation            — FGI[t-lag] → daily PnL Pearson r
  5.  classify_trader_archetypes — Contrarian / Momentum / All-Weather
  6.  coin_performance_by_sentiment — top N coins per regime
  7.  risk_metrics_by_sentiment  — Sharpe proxy, profit factor, max win/loss
  8.  strategy_summary           — Buy Fear vs Ride Greed vs Baseline
  9.  trader_leaderboard         — top N traders by closed PnL
"""

import pandas as pd
import numpy as np
from scipy import stats

from data_processing import SENTIMENT_ORDER

# 1. Per-sentiment performance table

def sentiment_performance(closed: pd.DataFrame) -> pd.DataFrame:
    """
    Full performance table per sentiment regime.
    Combines pnl_by_sentiment + volume for a single master table.
    """
    def compute(g):
        wins   = g[g["closed_pnl"] > 0]
        losses = g[g["closed_pnl"] < 0]
        pf     = abs(wins["closed_pnl"].sum() / losses["closed_pnl"].sum()) \
                 if len(losses) and losses["closed_pnl"].sum() != 0 else np.inf
        return pd.Series({
            "trades":         len(g),
            "win_rate":       round((g["closed_pnl"] > 0).mean() * 100, 2),
            "total_pnl":      round(g["closed_pnl"].sum(), 2),
            "avg_pnl":        round(g["closed_pnl"].mean(), 2),
            "median_pnl":     round(g["closed_pnl"].median(), 2),
            "avg_win":        round(wins["closed_pnl"].mean(), 2) if len(wins) else 0.0,
            "avg_loss":       round(losses["closed_pnl"].mean(), 2) if len(losses) else 0.0,
            "profit_factor":  round(pf, 2),
            "volume_usd":     round(g["size_usd"].sum(), 2),
        })

    return (
        closed.groupby("classification", observed=True)
        .apply(compute)
        .reindex(SENTIMENT_ORDER)
    )

# 2. Contrarian signal: close longs on Fear vs Greed


def contrarian_signal_pnl(closed: pd.DataFrame) -> pd.DataFrame:
    """
    Compare PnL from closing Long positions on Fear vs Greed days.
    Hypothesis: Longs entered during fear and closed later produce
    superior returns vs longs closed during greed.
    """
    fear_labels  = ["Extreme Fear", "Fear"]
    greed_labels = ["Extreme Greed", "Greed"]
    close_longs  = closed[closed["direction"] == "Close Long"]

    return pd.DataFrame({
        "regime":      ["Fear Days", "Greed Days"],
        "total_pnl":   [
            close_longs[close_longs["classification"].isin(fear_labels)]["closed_pnl"].sum(),
            close_longs[close_longs["classification"].isin(greed_labels)]["closed_pnl"].sum(),
        ],
        "trade_count": [
            close_longs[close_longs["classification"].isin(fear_labels)].shape[0],
            close_longs[close_longs["classification"].isin(greed_labels)].shape[0],
        ],
    }).round(2)

# 3. Sentiment transition matrix

def sentiment_transitions(fgi: pd.DataFrame) -> pd.DataFrame:
    """
    Compute a transition matrix: probability (%) of moving from
    one sentiment regime to another on the following day.
    Useful for identifying momentum vs mean-reversion patterns.
    High diagonal = persistence. Off-diagonal spikes = regime change signals.
    """
    df = fgi.copy().sort_values("date")
    df["next_classification"] = df["classification"].shift(-1)
    df = df.dropna(subset=["next_classification"])

    matrix = pd.crosstab(
        df["classification"],
        df["next_classification"],
        normalize="index",
    ).reindex(index=SENTIMENT_ORDER, columns=SENTIMENT_ORDER, fill_value=0)

    return (matrix * 100).round(1)

# 4. Lag correlation: FGI → next-N-day PnL

def lag_correlation(merged: pd.DataFrame, max_lag: int = 7) -> pd.DataFrame:
    """
    Pearson correlation between FGI value and daily PnL
    at lag offsets 0 to max_lag days.
    Answers: does today's sentiment predict future returns?
    """
    daily = (
        merged.groupby("date")
        .agg(daily_pnl=("closed_pnl", "sum"), fgi=("fgi_value", "first"))
        .dropna()
        .sort_index()
    )

    results = []
    for lag in range(0, max_lag + 1):
        shifted = daily["fgi"].shift(lag)
        mask    = shifted.notna() & daily["daily_pnl"].notna()
        r, p    = stats.pearsonr(shifted[mask], daily["daily_pnl"][mask])
        results.append({"lag_days": lag, "correlation": round(r, 4), "p_value": round(p, 4)})

    return pd.DataFrame(results)

# 5. Trader classification

def classify_trader_archetypes(closed: pd.DataFrame) -> pd.DataFrame:
    """
    Classify each trader as:
        Contrarian  — >60% of PnL from Fear / Extreme Fear days
        Momentum    — <35% of PnL from Fear days (mostly Greed)
        All-Weather — consistent across regimes
    """
    fear_labels  = ["Extreme Fear", "Fear"]
    greed_labels = ["Extreme Greed", "Greed"]

    fear_pnl  = (
        closed[closed["classification"].isin(fear_labels)]
        .groupby("account")["closed_pnl"].sum()
    )
    greed_pnl = (
        closed[closed["classification"].isin(greed_labels)]
        .groupby("account")["closed_pnl"].sum()
    )

    df = pd.DataFrame({"fear_pnl": fear_pnl, "greed_pnl": greed_pnl}).fillna(0)
    df["total_pnl"] = df["fear_pnl"] + df["greed_pnl"]

    def archetype(row):
        share = row["fear_pnl"] / row["total_pnl"] if row["total_pnl"] != 0 else 0
        if share > 0.60:
            return "Contrarian"
        elif share < 0.35:
            return "Momentum"
        return "All-Weather"

    df["archetype"] = df.apply(archetype, axis=1)
    return df.sort_values("total_pnl", ascending=False).round(2)

# 6. Coin performance by sentiment
def coin_performance_by_sentiment(closed: pd.DataFrame, top_n: int = 15) -> pd.DataFrame:
    """
    PnL pivot: coins × sentiment regimes.
    Returns top_n coins by total PnL with a 'total' column.
    """
    pivot = (
        closed.groupby(["coin", "classification"], observed=True)["closed_pnl"]
        .sum()
        .unstack(fill_value=0)
        .reindex(columns=SENTIMENT_ORDER, fill_value=0)
    )
    pivot["total"] = pivot.sum(axis=1)
    return pivot.sort_values("total", ascending=False).head(top_n).round(2)

# 7. Risk-adjusted metrics

def risk_metrics_by_sentiment(closed: pd.DataFrame) -> pd.DataFrame:
    """
    Compute Sharpe-like ratio, profit factor, and extreme trade
    statistics per sentiment regime.
    """
    def compute(g):
        pnl    = g["closed_pnl"]
        wins   = pnl[pnl > 0]
        losses = pnl[pnl < 0]
        sharpe = (pnl.mean() / pnl.std()) * np.sqrt(252) if pnl.std() != 0 else 0
        pf     = abs(wins.sum() / losses.sum()) \
                 if len(losses) and losses.sum() != 0 else np.inf
        return pd.Series({
            "sharpe_proxy":    round(sharpe, 4),
            "profit_factor":   round(pf, 2),
            "max_single_win":  round(pnl.max(), 2),
            "max_single_loss": round(pnl.min(), 2),
            "pnl_std":         round(pnl.std(), 2),
        })

    return (
        closed.groupby("classification", observed=True)
        .apply(compute)
        .reindex(SENTIMENT_ORDER)
    )

# 8. Strategy summary

def strategy_summary(closed: pd.DataFrame) -> pd.DataFrame:
    """
    Compare three strategies:
        'Buy the Fear'       — trade only in Fear / Extreme Fear
        'Ride the Greed'     — trade only in Greed / Extreme Greed
        'All Regimes (Baseline)' — trade regardless of sentiment
    """
    fear_trades  = closed[closed["classification"].isin(["Extreme Fear", "Fear"])]
    greed_trades = closed[closed["classification"].isin(["Extreme Greed", "Greed"])]

    def metrics(df, label):
        return {
            "strategy":    label,
            "trade_count": len(df),
            "total_pnl":   round(df["closed_pnl"].sum(), 2),
            "win_rate":    round((df["closed_pnl"] > 0).mean() * 100, 2),
            "avg_pnl":     round(df["closed_pnl"].mean(), 2),
            "total_fees":  round(df["fee"].sum(), 2),
            "net_pnl":     round(df["closed_pnl"].sum() - df["fee"].sum(), 2),
        }

    return pd.DataFrame([
        metrics(fear_trades,  "Buy the Fear"),
        metrics(greed_trades, "Ride the Greed"),
        metrics(closed,       "All Regimes (Baseline)"),
    ])


# 9. Trader leaderboard


def trader_leaderboard(closed: pd.DataFrame, top_n: int = 10) -> pd.DataFrame:
    """
    Top N traders by total closed PnL.
    Includes win_rate, trade count, net PnL after fees.
    """
    lb = closed.groupby("account").agg(
        total_pnl  = ("closed_pnl", "sum"),
        trades     = ("closed_pnl", "count"),
        wins       = ("closed_pnl", lambda x: (x > 0).sum()),
        total_fees = ("fee", "sum"),
    ).reset_index()
    lb["win_rate"] = (lb["wins"] / lb["trades"] * 100).round(1)
    lb["net_pnl"]  = (lb["total_pnl"] - lb["total_fees"]).round(2)
    return lb.sort_values("total_pnl", ascending=False).head(top_n).round(2)