# Hyperliquid Traders × Bitcoin Fear & Greed Index

> **Sentiment-Driven Trading Performance Analysis**  
> AI Internship Assignment — Data Analysis & Strategy Insights

---

##  Objective

Explore the relationship between **trader performance** and **market sentiment**, uncover hidden behavioural patterns, and derive **actionable trading strategy insights** using two datasets:

1. **Bitcoin Fear & Greed Index** — Daily sentiment score (0–100) from 2018 to 2025
2. **Hyperliquid Historical Trader Data** — 211,224 trades across 32 accounts and 246 assets

--- 
```
main.py
Entry point for the Hyperliquid × Fear & Greed Intelligence pipeline.

Usage:
    python main.py                                           # default paths
    python main.py path/to/trades.csv path/to/fgi.csv       # custom paths
    python main.py --export                                  # save CSV + JSON results
    python main.py --charts                                  # also generate all charts
    python main.py --export --charts                        # everything

Output (--export):
    results/
        sentiment_performance.csv
        risk_metrics.csv
        strategy_comparison.csv
        contrarian_signal.csv
        lag_correlation.csv
        sentiment_transitions.csv
        trader_archetypes.csv
        top_coins.csv
        leaderboard.csv
        monthly_pnl_fgi.csv
        summary.json

Output (--charts):
    results/figures/
        01_fgi_distribution.png
        02_fgi_timeline.png
        03_pnl_distribution.png
        04_pnl_by_sentiment.png
        05_volume_by_sentiment.png
        06_long_short.png
        07_monthly_trend.png
        08_win_loss_size.png
        09_top_coins.png
        10_top_traders.png
        11_transition_matrix.png
        12_coin_heatmap.png
        13_trader_sentiment_heatmap.png
        14_lag_correlation.png
        15_contrarian_signal.png
        16_strategy_comparison.png
```
---

```
"""
# data_processing.py
------------------
Data loading, cleaning, and merging utilities for the
Hyperliquid × Fear & Greed Index analysis pipeline.

Best-of merge:
  - Outcome flags (is_closing_trade, is_winner, is_loser) from uploaded v2
  - Liquidation detection from uploaded v2
  - pnl_by_sentiment with median_pnl + profit_factor from uploaded v2
  - volume_by_sentiment as a dedicated function from uploaded v2
  - long_short_by_sentiment using correct Open Long/Short filter from uploaded v2
  - trader_summary with best_trade / worst_trade from uploaded v2
  - monthly_summary using Period groupby from uploaded v2
  - summary_stats() helper for main.py and AI context from v1
  - Re-derives classification from FGI value bins for consistency (v1 approach)
"""
```

---
```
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
```

---

```
"""
#visualization.py
----------------
Reusable chart generation functions using Matplotlib / Seaborn.

Best-of merge:
  - Dark theme + monospace font matching the dashboard aesthetic
  - All 9 chart types from the uploaded visualization.py
  - FGI daily timeline from the notebook (inline function)
  - PnL distribution histogram from the notebook
  - Lag correlation bar chart from the notebook
  - Trader sentiment heatmap from the notebook
  - Contrarian signal bar chart from the notebook

Every function returns (fig, ax) and optionally saves to disk.
"""
```
---

## Getting Started

### 1. Clone the repository
```bash
git clone https://github.com/your-username/trading-sentiment-analysis.git
cd trading-sentiment-analysis
```

### 2. Install dependencies
```bash
pip install -r requirements.txt
```

### 3. Run the notebook
```bash
jupyter notebook notebooks/analysis.ipynb
```

### 4. View the interactive dashboard
Open `outputs/dashboard.html` in any browser — no server required.

---

## Key Findings

| Sentiment | Total PnL | Win Rate | Avg PnL/Trade | Avg Loss |
|---|---|---|---|---|
| Extreme Fear | $739K | 76.2% | $71.03 | -$257.10 |
| Fear | **$3.36M** | 87.3% | **$112.63** | -$156.66 |
| Neutral | $1.29M | 82.4% | $71.20 | -$121.73 |
| Greed | $2.15M | 76.9% | $85.40 | -$181.97 |
| Extreme Greed | $2.72M | **89.2%** | $130.21 | **-$119.92** |

### Top Insights

1. **Fear = Most profitable regime** — $3.36M total PnL with 87.3% win rate. Contrarian buy-the-dip strategies outperform.
2. **Extreme Greed = Highest win rate** (89.2%) but smallest trade sizes — experienced traders manage risk tightly at market peaks.
3. **Extreme Fear = Danger zone** — average loss of -$257.10. Over-leveraging during panic is the primary cause of large drawdowns.
4. **Directional bias flips with sentiment** — traders go 2.2× more Long in Extreme Fear and flip to net Short in Greed.
5. **Sentiment is persistent** — the transition matrix shows regimes tend to persist day-over-day, making transitions high-probability entry signals.
6. **December 2024 outlier** — $3.01M in a single month driven by HYPE token launch.

---

## Strategy Framework

| Condition | FGI Range | Recommended Action |
|---|---|---|
| Buy the Fear | FGI < 35 | Open Longs, reduced sizing |
| Fade the Greed | FGI > 70 | Open Shorts or take profit |
| Regime Transition | Fear → Neutral | Aggressive Long entry |
| Extreme Fear | FGI < 20 | Halve position size, widen stops |
| Top Assets | Any | Focus on @107, HYPE, SOL, ETH, BTC |

---

## Tech Stack

- **Python 3.12** — core language
- **Pandas / NumPy** — data processing
- **Matplotlib / Seaborn** — visualisation
- **SciPy** — statistical analysis
- **Plotly** — interactive charts
- **Jupyter** — notebook environment

---

## Dataset Summary

| Metric | Value |
|---|---|
| Total trades | 211,224 |
| Unique traders | 32 |
| Unique assets | 246 |
| Date range | Jan 2024 – May 2025 |
| Total volume | $1.19 Billion |
| Total closed PnL | $10.25 Million |
| FGI records | 2,644 daily |

---

*Submitted as part of the AI Internship .*
