#visualization.py

import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import seaborn as sns
import numpy as np
import pandas as pd
from pathlib import Path

from data_processing import SENTIMENT_ORDER, SENTIMENT_COLORS

# Theme
plt.rcParams.update({
    "figure.facecolor":  "#06030f",
    "axes.facecolor":    "#0d0720",
    "axes.edgecolor":    "#1a0f35",
    "axes.labelcolor":   "#8b7aa8",
    "axes.titlecolor":   "#f3eeff",
    "axes.titlesize":    13,
    "axes.titleweight":  "bold",
    "axes.grid":         True,
    "grid.color":        "#1e2a3a",
    "grid.linestyle":    "--",
    "grid.alpha":        0.4,
    "xtick.color":       "#8b7aa8",
    "ytick.color":       "#8b7aa8",
    "text.color":        "#f3eeff",
    "legend.facecolor":  "#0d0720",
    "legend.edgecolor":  "#1a0f35",
    "legend.fontsize":   9,
    "font.family":       "monospace",
})

COLORS = [SENTIMENT_COLORS[s] for s in SENTIMENT_ORDER]


def _save(fig, path):
    """Save figure to disk if path is provided."""
    if path:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
        print(f"  Saved → {path}")


# 01. FGI Distribution (histogram + pie)


def plot_fgi_distribution(fgi: pd.DataFrame, save_path=None):
    """FGI score histogram and regime pie chart side-by-side."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle("Fear & Greed Index — Distribution Overview (2018–2025)", fontsize=14, y=1.02)

    ax = axes[0]
    ax.hist(fgi["fgi_value"], bins=40, color="#c77dff", alpha=0.7, edgecolor="#080c14")
    ax.set_xlabel("FGI Score")
    ax.set_ylabel("Days")
    ax.set_title("Score Distribution")
    for x, color in [(12.5,"#ff3b5c"),(35,"#ff8c42"),(50,"#f0c040"),(65,"#4ade80"),(87.5,"#00f5a0")]:
        ax.axvline(x, color=color, alpha=0.4, linewidth=1.2)

    ax2 = axes[1]
    counts = fgi["classification"].value_counts().reindex(SENTIMENT_ORDER)
    wedges, texts, autotexts = ax2.pie(
        counts, labels=SENTIMENT_ORDER, colors=COLORS,
        autopct="%1.1f%%", startangle=140,
        textprops={"color": "#9aa3b5", "fontsize": 9},
        wedgeprops={"linewidth": 1.5, "edgecolor": "#080c14"},
    )
    for at in autotexts:
        at.set_color("#e8edf5")
    ax2.set_title("Regime Distribution")

    plt.tight_layout()
    _save(fig, save_path)
    return fig, axes


# 02. FGI Daily Timeline (from notebook)

def plot_fgi_timeline(fgi: pd.DataFrame, start_year: int = 2024, save_path=None):
    """Daily FGI bar chart coloured by sentiment regime."""
    df = fgi[fgi["date"].dt.year >= start_year].copy()

    fig, ax = plt.subplots(figsize=(16, 4))
    colors  = [SENTIMENT_COLORS.get(str(c), "#888") for c in df["classification"]]
    ax.bar(df["date"], df["fgi_value"], color=colors, width=1, alpha=0.85)
    ax.axhline(50, color="white", linewidth=0.6, linestyle="--", alpha=0.3)
    for level, color in [(25, "#ff8c42"), (75, "#4ade80")]:
        ax.axhline(level, color=color, linewidth=0.5, linestyle=":", alpha=0.5)
    ax.set_title(f"Fear & Greed Index Daily Values ({start_year}–2025)", fontsize=13)
    ax.set_ylabel("FGI Score")
    ax.set_ylim(0, 100)
    plt.tight_layout()
    _save(fig, save_path)
    return fig, ax



# 03. PnL Distribution Histogram (from notebook)


def plot_pnl_distribution(closed: pd.DataFrame, clip: float = 2000, save_path=None):
    """PnL distribution histogram clipped for readability."""
    fig, ax = plt.subplots(figsize=(12, 4))
    clipped = closed["closed_pnl"].clip(-clip, clip)
    ax.hist(clipped, bins=100, color="#c77dff", alpha=0.7, edgecolor="#080c14")
    ax.axvline(0, color="white", linewidth=1.2, linestyle="--")
    ax.set_xlabel("Closed PnL ($)")
    ax.set_ylabel("Trade Count")
    ax.set_title(f"PnL Distribution (clipped at ±${clip:,.0f} for clarity)")
    plt.tight_layout()
    _save(fig, save_path)
    return fig, ax



# 04. PnL by Sentiment (3-panel: total, avg, win rate)


def plot_pnl_by_sentiment(pnl_df: pd.DataFrame, save_path=None):
    """Three panels: total PnL, avg PnL per trade, win rate."""
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    fig.suptitle("Trader PnL Performance by Market Sentiment", fontsize=14)

    labels     = list(pnl_df.index)
    bar_colors = [SENTIMENT_COLORS[l] for l in labels]

    # Total PnL
    ax = axes[0]
    bars = ax.bar(labels, pnl_df["total_pnl"] / 1e6, color=bar_colors, alpha=0.8, width=0.6)
    ax.set_title("Total PnL ($M)")
    ax.set_ylabel("PnL ($ millions)")
    ax.tick_params(axis="x", rotation=25)
    for bar, val in zip(bars, pnl_df["total_pnl"]):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.02,
                f"${val/1e6:.2f}M", ha="center", va="bottom", fontsize=8, color="#9aa3b5")

    # Avg PnL per trade
    ax = axes[1]
    ax.bar(labels, pnl_df["avg_pnl"], color=bar_colors, alpha=0.8, width=0.6)
    ax.set_title("Avg PnL per Trade ($)")
    ax.set_ylabel("Avg PnL ($)")
    ax.tick_params(axis="x", rotation=25)

    # Win rate
    ax = axes[2]
    bars = ax.bar(labels, pnl_df["win_rate"], color=bar_colors, alpha=0.8, width=0.6)
    ax.set_title("Win Rate (%)")
    ax.set_ylabel("Win Rate (%)")
    ax.set_ylim(0, 100)
    ax.tick_params(axis="x", rotation=25)
    ax.axhline(80, color="#ffffff", linewidth=0.8, linestyle="--", alpha=0.3)
    for bar, val in zip(bars, pnl_df["win_rate"]):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.5,
                f"{val:.1f}%", ha="center", va="bottom", fontsize=8, color="#9aa3b5")

    plt.tight_layout()
    _save(fig, save_path)
    return fig, axes


# 05. Long / Short Positioning


def plot_long_short(ls_df: pd.DataFrame, save_path=None):
    """Grouped bar chart: Open Long vs Open Short per sentiment."""
    fig, ax = plt.subplots(figsize=(12, 5))
    x = np.arange(len(SENTIMENT_ORDER))
    w = 0.35

    long_vals  = [ls_df.loc[s, "Open Long"]  if s in ls_df.index else 0 for s in SENTIMENT_ORDER]
    short_vals = [ls_df.loc[s, "Open Short"] if s in ls_df.index else 0 for s in SENTIMENT_ORDER]

    ax.bar(x - w / 2, long_vals,  w, label="Open Long",  color="#e0aaff", alpha=0.8)
    ax.bar(x + w / 2, short_vals, w, label="Open Short", color="#f72585", alpha=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(SENTIMENT_ORDER)
    ax.set_ylabel("Number of Trades")
    ax.set_title("Long vs Short Positioning by Market Sentiment")
    ax.legend()

    for i, (l, s) in enumerate(zip(long_vals, short_vals)):
        if s > 0:
            ax.text(i, max(l, s) + 200, f"{l/s:.1f}×", ha="center", fontsize=8, color="#9aa3b5")

    plt.tight_layout()
    _save(fig, save_path)
    return fig, ax



# 06. Monthly PnL vs FGI


def plot_monthly_trend(monthly_df: pd.DataFrame, save_path=None):
    """Dual-axis: monthly PnL bars + FGI line."""
    df = monthly_df.copy()
    df.index = df.index.astype(str)
    df = df[df.index >= "2024-01"]

    fig, ax1 = plt.subplots(figsize=(16, 6))
    ax2 = ax1.twinx()

    bar_colors = ["#e0aaff" if v >= 0 else "#f72585" for v in df["total_pnl"]]
    ax1.bar(range(len(df)), df["total_pnl"] / 1e6, color=bar_colors, alpha=0.75, width=0.6)
    ax1.set_ylabel("Monthly PnL ($ millions)", color="#9aa3b5")
    ax1.set_xticks(range(len(df)))
    ax1.set_xticklabels(df.index, rotation=35, ha="right")
    ax1.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"${x:.1f}M"))

    ax2.plot(range(len(df)), df["avg_fgi"], color="#b5179e", linewidth=2,
             marker="o", markersize=5, label="Avg FGI")
    ax2.fill_between(range(len(df)), df["avg_fgi"], alpha=0.1, color="#b5179e")
    ax2.set_ylabel("Avg Fear & Greed Index", color="#b5179e")
    ax2.set_ylim(0, 100)
    ax2.axhline(50, color="#ffffff", linewidth=0.5, linestyle="--", alpha=0.2)

    ax1.set_title("Monthly PnL vs Fear & Greed Index (2024–2025)", fontsize=14)
    ax2.legend(loc="upper left")
    plt.tight_layout()
    _save(fig, save_path)
    return fig, (ax1, ax2)


# 07. Win vs Loss Size + Profit Factor


def plot_win_loss_size(pnl_df: pd.DataFrame, save_path=None):
    """Avg win/loss bars + profit factor by sentiment."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle("Avg Win vs Avg Loss Size & Profit Factor by Sentiment", fontsize=14)

    labels     = list(pnl_df.index)
    bar_colors = [SENTIMENT_COLORS[l] for l in labels]
    x = np.arange(len(labels))
    w = 0.35

    ax = axes[0]
    ax.bar(x - w / 2, pnl_df["avg_win"],         w, label="Avg Win",  color="#e0aaff", alpha=0.8)
    ax.bar(x + w / 2, pnl_df["avg_loss"].abs(),  w, label="Avg Loss", color="#f72585", alpha=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=25)
    ax.set_ylabel("USD ($)")
    ax.set_title("Average Win vs Loss Size")
    ax.legend()

    ax2 = axes[1]
    pf_vals = pnl_df["profit_factor"].replace(
        np.inf, pnl_df["profit_factor"].replace(np.inf, 0).max() * 1.2
    )
    bars = ax2.bar(labels, pf_vals, color=bar_colors, alpha=0.8, width=0.6)
    ax2.axhline(1.0, color="#ffffff", linewidth=1, linestyle="--", alpha=0.4)
    ax2.set_title("Profit Factor (Win $ / Loss $)")
    ax2.set_ylabel("Profit Factor")
    ax2.tick_params(axis="x", rotation=25)
    for bar, val in zip(bars, pf_vals):
        ax2.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.02,
                 f"{val:.2f}×", ha="center", va="bottom", fontsize=8, color="#9aa3b5")

    plt.tight_layout()
    _save(fig, save_path)
    return fig, axes


# 08. Top Coins (Volume + PnL dual bar)


def plot_top_coins(merged: pd.DataFrame, closed: pd.DataFrame, top_n: int = 15, save_path=None):
    """Top N coins by volume and by closed PnL — side-by-side."""
    top_vol = merged.groupby("coin")["size_usd"].sum().sort_values(ascending=False).head(top_n)
    top_pnl = closed.groupby("coin")["closed_pnl"].sum().sort_values(ascending=False).head(top_n)

    fig, axes = plt.subplots(1, 2, figsize=(16, 5))

    axes[0].barh(top_vol.index[::-1], top_vol.values[::-1] / 1e6, color="#c77dff", alpha=0.8)
    axes[0].set_xlabel("Volume ($ millions)")
    axes[0].set_title(f"Top {top_n} Coins by Trading Volume")

    pnl_colors = ["#e0aaff" if v >= 0 else "#f72585" for v in top_pnl.values[::-1]]
    axes[1].barh(top_pnl.index[::-1], top_pnl.values[::-1] / 1e6, color=pnl_colors, alpha=0.8)
    axes[1].set_xlabel("PnL ($ millions)")
    axes[1].set_title(f"Top {top_n} Coins by Closed PnL")

    plt.tight_layout()
    _save(fig, save_path)
    return fig, axes


# 09. Top Traders (PnL + Win Rate)

def plot_top_traders(trader_df: pd.DataFrame, top_n: int = 10, save_path=None):
    """Top N traders: total PnL and win rate side-by-side."""
    df = trader_df.head(top_n).copy()
    df.index = [f"0x...{a[-6:]}" for a in df.index]

    fig, axes = plt.subplots(1, 2, figsize=(16, 5))
    fig.suptitle(f"Top {top_n} Trader Performance", fontsize=14)

    axes[0].barh(df.index[::-1], df["total_pnl"][::-1] / 1e6, color="#c77dff", alpha=0.8)
    axes[0].set_xlabel("Total PnL ($ millions)")
    axes[0].set_title("Total PnL")
    axes[0].xaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"${x:.1f}M"))

    wr_colors = ["#00f5a0" if w >= 90 else "#4ade80" if w >= 80 else "#b5179e"
                 for w in df["win_rate"]]
    axes[1].barh(df.index[::-1], df["win_rate"][::-1], color=wr_colors[::-1], alpha=0.8)
    axes[1].axvline(80, color="#ffffff", linewidth=0.8, linestyle="--", alpha=0.3)
    axes[1].set_xlabel("Win Rate (%)")
    axes[1].set_title("Win Rate")
    axes[1].set_xlim(0, 105)

    plt.tight_layout()
    _save(fig, save_path)
    return fig, axes



# 10. Sentiment Transition Heatmap


def plot_transition_matrix(matrix: pd.DataFrame, save_path=None):
    """Heatmap of sentiment day-over-day transition probabilities (%)."""
    fig, ax = plt.subplots(figsize=(8, 6))
    sns.heatmap(
        matrix, annot=True, fmt=".1f", cmap="YlOrRd",
        linewidths=0.5, linecolor="#080c14",
        cbar_kws={"label": "Transition Probability (%)"},
        ax=ax,
    )
    ax.set_title("Sentiment Transition Matrix (% probability)", fontsize=13)
    ax.set_xlabel("Next Day Sentiment")
    ax.set_ylabel("Current Day Sentiment")
    plt.tight_layout()
    _save(fig, save_path)
    return fig, ax


# 11. Coin × Sentiment PnL Heatmap


def plot_coin_heatmap(coin_df: pd.DataFrame, save_path=None):
    """Seaborn heatmap: top coins × sentiment regime PnL ($K)."""
    data = coin_df.drop(columns=["total"], errors="ignore")
    fig, ax = plt.subplots(figsize=(12, 7))
    sns.heatmap(
        data / 1e3, annot=True, fmt=".0f", cmap="RdYlGn",
        linewidths=0.5, linecolor="#080c14",
        cbar_kws={"label": "PnL ($K)"},
        ax=ax,
    )
    ax.set_title("Coin PnL by Sentiment Regime ($K)", fontsize=13)
    ax.set_xlabel("Sentiment")
    ax.set_ylabel("Coin")
    plt.tight_layout()
    _save(fig, save_path)
    return fig, ax


# 12. Trader × Sentiment Heatmap (from notebook)


def plot_trader_sentiment_heatmap(closed: pd.DataFrame, save_path=None):
    """PnL breakdown per trader × sentiment regime ($K)."""
    ts = (
        closed.groupby(["account", "classification"], observed=True)["closed_pnl"]
        .sum().unstack(fill_value=0).reindex(columns=SENTIMENT_ORDER)
    )
    ts.index = [f"0x...{a[-6:]}" for a in ts.index]

    fig, ax = plt.subplots(figsize=(12, 9))
    sns.heatmap(
        ts / 1e3, annot=True, fmt=".0f", cmap="RdYlGn",
        linewidths=0.4, linecolor="#080c14",
        cbar_kws={"label": "PnL ($K)"},
        ax=ax,
    )
    ax.set_title("Trader PnL by Sentiment Regime ($K)", fontsize=13)
    ax.set_xlabel("Sentiment")
    ax.set_ylabel("Trader")
    plt.tight_layout()
    _save(fig, save_path)
    return fig, ax


# 13. Lag Correlation Bar Chart (from notebook)


def plot_lag_correlation(lag_df: pd.DataFrame, save_path=None):
    """Bar chart: Pearson correlation between FGI[t-lag] and daily PnL[t]."""
    fig, ax = plt.subplots(figsize=(10, 4))
    colors = ["#e0aaff" if r > 0 else "#f72585" for r in lag_df["correlation"]]
    ax.bar(lag_df["lag_days"], lag_df["correlation"], color=colors, alpha=0.8, width=0.6)
    ax.axhline(0, color="white", linewidth=0.8)
    ax.set_xlabel("Lag (days)")
    ax.set_ylabel("Pearson Correlation")
    ax.set_title("Correlation: FGI[t-lag] → Daily PnL[t]")
    ax.set_xticks(lag_df["lag_days"])
    plt.tight_layout()
    _save(fig, save_path)
    return fig, ax


# 14. Contrarian Signal Bar Chart (from notebook)


def plot_contrarian_signal(contrarian_df: pd.DataFrame, save_path=None):
    """Bar chart: total PnL from closing longs on Fear vs Greed days."""
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.bar(contrarian_df["regime"], contrarian_df["total_pnl"] / 1e6,
           color=["#ff8c42", "#4ade80"], alpha=0.85, width=0.5)
    ax.set_ylabel("Total PnL ($ millions)")
    ax.set_title("PnL from Closing Longs: Fear Days vs Greed Days")
    ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"${x:.2f}M"))
    plt.tight_layout()
    _save(fig, save_path)
    return fig, ax



# 15. Strategy Comparison (3-metric)


def plot_strategy_comparison(strategy_df: pd.DataFrame, save_path=None):
    """Three panels: net PnL, win rate, avg PnL per trade per strategy."""
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    fig.suptitle("Strategy Comparison: Buy Fear vs Ride Greed vs Baseline", fontsize=14)
    strat_colors = ["#ff8c42", "#4ade80", "#c77dff"]

    for ax, col, label in zip(
        axes,
        ["net_pnl", "win_rate", "avg_pnl"],
        ["Net PnL ($)", "Win Rate (%)", "Avg PnL / Trade ($)"]
    ):
        vals = strategy_df[col] / (1e6 if col == "net_pnl" else 1)
        ax.bar(strategy_df["strategy"], vals, color=strat_colors, alpha=0.85, width=0.5)
        ax.set_title(label)
        ax.tick_params(axis="x", rotation=15)
        if col == "net_pnl":
            ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"${x:.1f}M"))
        elif col == "win_rate":
            ax.set_ylim(0, 100)

    plt.tight_layout()
    _save(fig, save_path)
    return fig, axes