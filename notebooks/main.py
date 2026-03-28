#main.py
import sys
import json
import argparse
from pathlib import Path

import pandas as pd

from data_processing import (
    read_trade_data, load_fear_greed, merge_sentiment,
    get_closed_trades, get_opening_trades,
    pnl_by_sentiment, volume_by_sentiment, long_short_by_sentiment,
    trader_summary, monthly_summary, summary_stats,
)
from analysis import (
    sentiment_performance,
    contrarian_signal_pnl,
    sentiment_transitions,
    lag_correlation,
    classify_trader_archetypes,
    coin_performance_by_sentiment,
    risk_metrics_by_sentiment,
    strategy_summary,
    trader_leaderboard,
)

DEFAULT_TRADES = "data/historical_data.csv"
DEFAULT_FGI    = "data/fear_greed_index.csv"


def run(trades_path: str, fgi_path: str, export: bool = False, charts: bool = False):

    print("Hyperliquid + Fear & Greed Analysis")

    # Loading and merging
    print("Loading Datasets")
    trades = read_trade_data(trades_path)
    fgi    = load_fear_greed(fgi_path)
    merged = merge_sentiment(trades, fgi)
    closed = get_closed_trades(merged)

    stats = summary_stats(merged)
    print(f"{stats['total_rows']:,} total rows  |  {stats['closed_trades']:,} closed trades")
    print(f"{stats['unique_traders']} traders  |  {stats['unique_assets']} assets")
    print(f" {stats['date_start']}  →  {stats['date_end']}")
    print(f"Total PnL: ${stats['total_pnl']:,.2f}  |  Net PnL: ${stats['net_pnl']:,.2f}")
    print(f"Total Volume: ${stats['total_volume']:,.0f}")
    print(f"Overall Win Rate: {stats['overall_wr']}%")

    # Analysis
    print("Module Analysis")
    sent_perf   = sentiment_performance(closed)
    pnl_stats   = pnl_by_sentiment(closed)        # used by visualizations
    vol_stats   = volume_by_sentiment(merged)
    ls_stats    = long_short_by_sentiment(merged)
    monthly     = monthly_summary(closed)
    traders     = trader_summary(closed)
    risk_m      = risk_metrics_by_sentiment(closed)
    strategy    = strategy_summary(closed)
    contrarian  = contrarian_signal_pnl(closed)
    lag_corr    = lag_correlation(merged)
    transitions = sentiment_transitions(fgi)
    archetypes  = classify_trader_archetypes(closed)
    top_coins   = coin_performance_by_sentiment(closed, top_n=15)
    leaderboard = trader_leaderboard(closed, top_n=10)
    print("      ✓ All 13 analysis modules complete.")

    # Report
    print("Report")

    print("Sentiment Analysis:",sent_perf)
    print("\nRISK METRICS BY SENTIMENT:",risk_m)
    print("\n STRATEGY COMPARISON",strategy)
    print("\n CONTRARIAN SIGNAL (Close Longs):",contrarian)
    print("\n LAG CORRELATION (FGI → Daily PnL):",lag_corr)
    print("\nSENTIMENT TRANSITION MATRIX (%):",transitions)
    print("\nTRADER ARCHETYPES :")
    print(archetypes["archetype"].value_counts().to_string())

    print("\nLONG / SHORT BY SENTIMENT:",ls_stats)
    print("\n TOP 15 COINS BY PnL:",top_coins)
    print("\n TOP 10 TRADERS :")
    lb_display = leaderboard.copy()
    lb_display["account"] = lb_display["account"].str[:10] + "..."
    print(lb_display[["account","total_pnl","trades","win_rate","net_pnl"]].to_string(index=False))

    # Export CSVs and JSON
    if export:
        print("\nExporting results...")
        out = Path("results")
        out.mkdir(exist_ok=True)

        sent_perf.to_csv(out / "sentiment_performance.csv")
        risk_m.to_csv(out / "risk_metrics.csv")
        strategy.to_csv(out / "strategy_comparison.csv", index=False)
        contrarian.to_csv(out / "contrarian_signal.csv", index=False)
        lag_corr.to_csv(out / "lag_correlation.csv", index=False)
        transitions.to_csv(out / "sentiment_transitions.csv")
        archetypes.to_csv(out / "trader_archetypes.csv")
        top_coins.to_csv(out / "top_coins.csv")
        leaderboard.to_csv(out / "leaderboard.csv", index=False)
        monthly.to_csv(out / "monthly_pnl_fgi.csv")

        # JSON summary for dashboard / AI context
        summary_json = {
            "meta":      stats,
            "sentiment": sent_perf.to_dict(),
            "strategy":  strategy.to_dict("records"),
            "monthly":   monthly.reset_index().to_dict("records"),
            "archetypes": archetypes["archetype"].value_counts().to_dict(),
        }
        with open(out / "summary.json", "w") as f:
            json.dump(summary_json, f, indent=2, default=str)

        print(f"CSVs + summary.json written to ./{out}/")

    # 4b. Generate charts 
    if charts:
        print("\n[4/4] Generating charts...")
        import matplotlib
        matplotlib.use("Agg")   # headless mode
        from visualization import (
            plot_fgi_distribution, plot_fgi_timeline, plot_pnl_distribution,
            plot_pnl_by_sentiment, plot_long_short, plot_monthly_trend,
            plot_win_loss_size, plot_top_coins, plot_top_traders,
            plot_transition_matrix, plot_coin_heatmap,
            plot_trader_sentiment_heatmap, plot_lag_correlation,
            plot_contrarian_signal, plot_strategy_comparison,
        )

        fig_dir = Path("results/figures")
        fig_dir.mkdir(parents=True, exist_ok=True)

        plot_fgi_distribution(fgi,                      save_path=fig_dir/"01_fgi_distribution.png")
        plot_fgi_timeline(fgi,                          save_path=fig_dir/"02_fgi_timeline.png")
        plot_pnl_distribution(closed,                   save_path=fig_dir/"03_pnl_distribution.png")
        plot_pnl_by_sentiment(pnl_stats,                save_path=fig_dir/"04_pnl_by_sentiment.png")
        # volume bar (inline)
        import matplotlib.pyplot as plt
        from data_processing import SENTIMENT_COLORS
        fig, ax = plt.subplots(figsize=(10, 4))
        ax.bar(list(vol_stats.index),
               [vol_stats.loc[s,"total_volume"]/1e6 if s in vol_stats.index else 0
                for s in list(vol_stats.index)],
               color=[SENTIMENT_COLORS.get(s,"#888") for s in list(vol_stats.index)],
               alpha=0.8, width=0.6)
        ax.set_ylabel("Total Volume ($ millions)"); ax.set_title("Trading Volume by Market Sentiment")
        fig.savefig(fig_dir/"05_volume_by_sentiment.png", dpi=150, bbox_inches="tight", facecolor="#080c14")
        plt.close(fig)

        plot_long_short(ls_stats,                       save_path=fig_dir/"06_long_short.png")
        plot_monthly_trend(monthly,                     save_path=fig_dir/"07_monthly_trend.png")
        plot_win_loss_size(pnl_stats,                   save_path=fig_dir/"08_win_loss_size.png")
        plot_top_coins(merged, closed,                  save_path=fig_dir/"09_top_coins.png")
        plot_top_traders(traders,                       save_path=fig_dir/"10_top_traders.png")
        plot_transition_matrix(transitions,             save_path=fig_dir/"11_transition_matrix.png")
        plot_coin_heatmap(top_coins,                    save_path=fig_dir/"12_coin_heatmap.png")
        plot_trader_sentiment_heatmap(closed,           save_path=fig_dir/"13_trader_sentiment_heatmap.png")
        plot_lag_correlation(lag_corr,                  save_path=fig_dir/"14_lag_correlation.png")
        plot_contrarian_signal(contrarian,              save_path=fig_dir/"15_contrarian_signal.png")
        plot_strategy_comparison(strategy,              save_path=fig_dir/"16_strategy_comparison.png")

        print(f"16 charts written to ./{fig_dir}/")

    print("Hyperliquid + Fear & Greed Analysis")
    print("  Pipeline complete.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Hyperliquid × FGI Analysis Pipeline")
    parser.add_argument("trades",    nargs="?", default=DEFAULT_TRADES, help="Path to trades CSV / .gz")
    parser.add_argument("fgi",       nargs="?", default=DEFAULT_FGI,    help="Path to FGI CSV")
    parser.add_argument("--export",  action="store_true", help="Export results to CSV + JSON")
    parser.add_argument("--charts",  action="store_true", help="Generate all chart PNGs")
    args = parser.parse_args()

    run(args.trades, args.fgi, export=args.export, charts=args.charts)