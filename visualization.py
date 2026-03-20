"""
visualization.py
================
Publication-quality visualizations for the forecasting pipeline.

All plots are saved to outputs/plots/.
"""

from __future__ import annotations

import os
from typing import Dict, List, Optional

import matplotlib
matplotlib.use("Agg")  # non-interactive backend for server environments
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from src.utils import ensure_dirs, get_logger

logger = get_logger(__name__)

# ── Style Configuration ────────────────────────────────────────────────────────
PALETTE = {
    "actual":   "#2196F3",
    "arima":    "#FF9800",
    "lstm":     "#9C27B0",
    "hybrid":   "#4CAF50",
    "garch":    "#F44336",
    "neutral":  "#607D8B",
}
sns.set_theme(style="whitegrid", palette="muted")
plt.rcParams.update({
    "figure.facecolor": "white",
    "axes.facecolor":   "white",
    "font.family":      "DejaVu Sans",
    "axes.titlesize":   13,
    "axes.labelsize":   11,
})


# ─────────────────────────────────────────────────────────────────────────────
class Visualizer:
    """All plotting methods for the project."""

    def __init__(self, cfg: dict):
        self.cfg      = cfg
        self.plot_dir = cfg["paths"]["plots"]
        ensure_dirs(self.plot_dir)

    # ── Time Series Plots ─────────────────────────────────────────────────────

    def plot_price_and_returns(
        self,
        prices: pd.Series,
        returns: pd.Series,
        ticker: str = "XLV",
    ) -> str:
        fig, axes = plt.subplots(2, 1, figsize=(14, 8), sharex=True)
        fig.suptitle(f"{ticker} — Price & Log Returns", fontsize=15, fontweight="bold")

        axes[0].plot(prices.index, prices.values, color=PALETTE["actual"], linewidth=1.2)
        axes[0].set_ylabel("Adjusted Close Price ($)")
        axes[0].set_title("Price")

        axes[1].plot(returns.index, returns.values, color=PALETTE["neutral"],
                     linewidth=0.8, alpha=0.8)
        axes[1].axhline(0, color="black", linewidth=0.5, linestyle="--")
        axes[1].set_ylabel("Log Return")
        axes[1].set_title("Log Returns")
        axes[1].xaxis.set_major_formatter(mdates.DateFormatter("%Y"))

        fig.tight_layout()
        path = os.path.join(self.plot_dir, f"{ticker}_price_returns.png")
        fig.savefig(path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        logger.info("Saved → %s", path)
        return path

    def plot_return_distribution(self, returns: pd.Series, ticker: str = "XLV") -> str:
        from scipy import stats as scipy_stats

        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        fig.suptitle(f"{ticker} Return Distribution", fontsize=14, fontweight="bold")

        # Histogram + KDE
        axes[0].hist(returns.dropna(), bins=80, density=True,
                     color=PALETTE["actual"], alpha=0.6, label="Empirical")
        mu, sigma = returns.mean(), returns.std()
        x = np.linspace(returns.min(), returns.max(), 300)
        axes[0].plot(x, scipy_stats.norm.pdf(x, mu, sigma),
                     color=PALETTE["garch"], linewidth=2, label="Normal")
        axes[0].set_title("Return Distribution")
        axes[0].set_xlabel("Log Return")
        axes[0].legend()

        # Q-Q plot
        (osm, osr), _ = scipy_stats.probplot(returns.dropna(), dist="norm")
        axes[1].scatter(osm, osr, color=PALETTE["actual"], s=8, alpha=0.5)
        axes[1].plot(osm, osm, color=PALETTE["garch"], linewidth=2, label="Normal line")
        axes[1].set_title("Q-Q Plot")
        axes[1].set_xlabel("Theoretical Quantiles")
        axes[1].set_ylabel("Sample Quantiles")
        axes[1].legend()

        fig.tight_layout()
        path = os.path.join(self.plot_dir, f"{ticker}_return_distribution.png")
        fig.savefig(path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        logger.info("Saved → %s", path)
        return path

    # ── GARCH Plots ───────────────────────────────────────────────────────────

    def plot_volatility_clustering(
        self,
        returns: pd.Series,
        cond_vol: pd.Series,
        ticker: str = "XLV",
    ) -> str:
        fig, axes = plt.subplots(2, 1, figsize=(14, 8), sharex=True)
        fig.suptitle(f"{ticker} — Volatility Clustering (GARCH)", fontsize=14, fontweight="bold")

        axes[0].plot(returns.index, returns.values, color=PALETTE["neutral"],
                     linewidth=0.7, alpha=0.8, label="Log Returns")
        axes[0].set_ylabel("Log Return")
        axes[0].legend(loc="upper left")
        axes[0].set_title("Daily Log Returns")

        axes[1].plot(cond_vol.index, cond_vol.values, color=PALETTE["garch"],
                     linewidth=1.2, label="GARCH Conditional Volatility")
        axes[1].fill_between(cond_vol.index, 0, cond_vol.values,
                              color=PALETTE["garch"], alpha=0.2)
        axes[1].set_ylabel("Annualised Volatility")
        axes[1].legend(loc="upper left")
        axes[1].set_title("GARCH Conditional Volatility")
        axes[1].xaxis.set_major_formatter(mdates.DateFormatter("%Y"))

        fig.tight_layout()
        path = os.path.join(self.plot_dir, f"{ticker}_volatility_clustering.png")
        fig.savefig(path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        logger.info("Saved → %s", path)
        return path

    def plot_garch_forecast(
        self,
        cond_vol: pd.Series,
        vol_forecast: pd.DataFrame,
        ticker: str = "XLV",
    ) -> str:
        fig, ax = plt.subplots(figsize=(14, 5))
        ax.plot(cond_vol.index[-252:], cond_vol.values[-252:],
                color=PALETTE["actual"], linewidth=1.2, label="In-sample Vol (1Y)")
        ax.plot(vol_forecast.index, vol_forecast["vol_forecast"].values,
                color=PALETTE["garch"], linewidth=2, linestyle="--", label="GARCH Forecast")
        ax.axvline(cond_vol.index[-1], color="black", linewidth=0.8, linestyle=":")
        ax.set_ylabel("Annualised Volatility")
        ax.set_title(f"{ticker} — GARCH Volatility Forecast")
        ax.legend()
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
        fig.tight_layout()
        path = os.path.join(self.plot_dir, f"{ticker}_garch_forecast.png")
        fig.savefig(path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        logger.info("Saved → %s", path)
        return path

    # ── VAR / IRF Plots ───────────────────────────────────────────────────────

    def plot_irf(self, irf_result, variables: List[str], periods: int = 20) -> str:
        n = len(variables)
        fig, axes = plt.subplots(n, n, figsize=(4 * n, 3 * n), sharex=True)
        fig.suptitle("Impulse Response Functions (VAR)", fontsize=14, fontweight="bold")

        for i in range(n):
            for j in range(n):
                ax = axes[i][j] if n > 1 else axes
                irf_vals = irf_result.orth_irfs[:, i, j]
                ax.plot(range(periods), irf_vals[:periods],
                        color=PALETTE["actual"], linewidth=1.5)
                ax.axhline(0, color="black", linewidth=0.6, linestyle="--")
                ax.fill_between(
                    range(periods),
                    irf_result.cum_effect_stderr[:periods, i, j] * (-1.96),
                    irf_result.cum_effect_stderr[:periods, i, j] *  1.96,
                    alpha=0.15, color=PALETTE["actual"],
                )
                if i == 0:
                    ax.set_title(f"→ {variables[j]}", fontsize=9)
                if j == 0:
                    ax.set_ylabel(variables[i], fontsize=9)

        fig.tight_layout()
        path = os.path.join(self.plot_dir, "var_irf.png")
        fig.savefig(path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        logger.info("Saved → %s", path)
        return path

    def plot_fevd(self, fevd_df: pd.DataFrame) -> str:
        variables = fevd_df["variable"].unique()
        shock_cols = [c for c in fevd_df.columns if c not in ["variable", "horizon"]]
        n = len(variables)

        fig, axes = plt.subplots(1, n, figsize=(5 * n, 5), sharey=True)
        if n == 1:
            axes = [axes]

        colors = plt.cm.Set2(np.linspace(0, 1, len(shock_cols)))

        for ax, var in zip(axes, variables):
            sub = fevd_df[fevd_df["variable"] == var]
            bottoms = np.zeros(len(sub))
            for k, shock in enumerate(shock_cols):
                ax.bar(sub["horizon"], sub[shock], bottom=bottoms,
                       label=shock, color=colors[k], alpha=0.8)
                bottoms += sub[shock].values
            ax.set_title(f"FEVD: {var}")
            ax.set_xlabel("Horizon (days)")
            ax.set_ylim(0, 1)
            if ax == axes[0]:
                ax.set_ylabel("Variance Share")

        axes[-1].legend(bbox_to_anchor=(1.05, 1), loc="upper left", fontsize=8)
        fig.suptitle("Forecast Error Variance Decomposition", fontsize=13, fontweight="bold")
        fig.tight_layout()
        path = os.path.join(self.plot_dir, "var_fevd.png")
        fig.savefig(path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        logger.info("Saved → %s", path)
        return path

    # ── Forecast Comparison Plots ─────────────────────────────────────────────

    def plot_forecast_comparison(
        self,
        actual: pd.Series,
        forecasts: Dict[str, pd.Series],
        title: str = "Model Forecast Comparison",
    ) -> str:
        fig, ax = plt.subplots(figsize=(14, 6))

        ax.plot(actual.index, actual.values,
                color=PALETTE["actual"], linewidth=1.5, label="Actual", zorder=5)

        model_colors = {
            "ARIMA":  PALETTE["arima"],
            "LSTM":   PALETTE["lstm"],
            "Hybrid": PALETTE["hybrid"],
            "GARCH":  PALETTE["garch"],
        }

        for name, series in forecasts.items():
            color = model_colors.get(name, PALETTE["neutral"])
            ax.plot(series.index, series.values,
                    color=color, linewidth=1.2, linestyle="--",
                    label=name, alpha=0.85)

        ax.set_title(title, fontsize=14, fontweight="bold")
        ax.set_ylabel("Log Return")
        ax.legend(loc="upper left")
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
        fig.tight_layout()

        path = os.path.join(self.plot_dir, "forecast_comparison.png")
        fig.savefig(path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        logger.info("Saved → %s", path)
        return path

    def plot_residual_diagnostics(
        self,
        residuals: pd.Series,
        model_name: str = "ARIMA",
    ) -> str:
        from scipy import stats as scipy_stats
        import statsmodels.api as sm

        fig, axes = plt.subplots(2, 2, figsize=(12, 8))
        fig.suptitle(f"{model_name} Residual Diagnostics", fontsize=13, fontweight="bold")

        # 1. Residual time plot
        axes[0, 0].plot(residuals.index, residuals.values,
                        color=PALETTE["neutral"], linewidth=0.8, alpha=0.8)
        axes[0, 0].axhline(0, color="black", linewidth=0.6, linestyle="--")
        axes[0, 0].set_title("Residuals over Time")
        axes[0, 0].set_ylabel("Residual")

        # 2. Histogram
        axes[0, 1].hist(residuals.dropna(), bins=60, density=True,
                        color=PALETTE["actual"], alpha=0.6)
        x = np.linspace(residuals.min(), residuals.max(), 200)
        axes[0, 1].plot(x, scipy_stats.norm.pdf(x, residuals.mean(), residuals.std()),
                        color=PALETTE["garch"], linewidth=2)
        axes[0, 1].set_title("Residual Histogram")

        # 3. ACF
        sm.graphics.tsa.plot_acf(residuals.dropna(), lags=40, ax=axes[1, 0], alpha=0.05)
        axes[1, 0].set_title("ACF of Residuals")

        # 4. Q-Q Plot
        (osm, osr), _ = scipy_stats.probplot(residuals.dropna(), dist="norm")
        axes[1, 1].scatter(osm, osr, color=PALETTE["actual"], s=8, alpha=0.5)
        axes[1, 1].plot(osm, osm, color=PALETTE["garch"], linewidth=2)
        axes[1, 1].set_title("Q-Q Plot")

        fig.tight_layout()
        path = os.path.join(self.plot_dir, f"{model_name.lower()}_residual_diagnostics.png")
        fig.savefig(path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        logger.info("Saved → %s", path)
        return path

    def plot_model_comparison_bar(self, comparison_df: pd.DataFrame) -> str:
        metrics = ["RMSE", "MAE", "DirectionalAccuracy"]
        available = [m for m in metrics if m in comparison_df.columns]
        n = len(available)

        fig, axes = plt.subplots(1, n, figsize=(5 * n, 5))
        if n == 1:
            axes = [axes]

        colors = [PALETTE["arima"], PALETTE["lstm"], PALETTE["hybrid"], PALETTE["garch"],
                  PALETTE["neutral"]]

        for ax, metric in zip(axes, available):
            vals   = comparison_df[metric].values
            models = comparison_df.index.tolist()
            bars   = ax.bar(models, vals, color=colors[: len(models)], alpha=0.8, edgecolor="white")
            ax.set_title(metric, fontweight="bold")
            ax.set_ylabel(metric)
            ax.set_xticklabels(models, rotation=30, ha="right")
            for bar, val in zip(bars, vals):
                ax.text(bar.get_x() + bar.get_width() / 2,
                        bar.get_height() + 0.0001,
                        f"{val:.4f}", ha="center", va="bottom", fontsize=9)

        fig.suptitle("Model Performance Comparison", fontsize=14, fontweight="bold")
        fig.tight_layout()
        path = os.path.join(self.plot_dir, "model_comparison_bar.png")
        fig.savefig(path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        logger.info("Saved → %s", path)
        return path

    def plot_lstm_training(self, history: dict) -> str:
        fig, axes = plt.subplots(1, 2, figsize=(12, 4))

        axes[0].plot(history["loss"], color=PALETTE["actual"], label="Train Loss")
        if "val_loss" in history:
            axes[0].plot(history["val_loss"], color=PALETTE["garch"], label="Val Loss")
        axes[0].set_title("LSTM Training Loss (MSE)")
        axes[0].set_xlabel("Epoch")
        axes[0].set_ylabel("Loss")
        axes[0].legend()

        if "mae" in history:
            axes[1].plot(history["mae"], color=PALETTE["actual"], label="Train MAE")
            if "val_mae" in history:
                axes[1].plot(history["val_mae"], color=PALETTE["garch"], label="Val MAE")
            axes[1].set_title("LSTM Training MAE")
            axes[1].set_xlabel("Epoch")
            axes[1].set_ylabel("MAE")
            axes[1].legend()

        fig.tight_layout()
        path = os.path.join(self.plot_dir, "lstm_training_history.png")
        fig.savefig(path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        logger.info("Saved → %s", path)
        return path

    def plot_correlation_heatmap(self, df: pd.DataFrame, title: str = "Feature Correlations") -> str:
        corr = df.select_dtypes(include=np.number).corr()

        fig, ax = plt.subplots(figsize=(max(8, len(corr) * 0.7), max(7, len(corr) * 0.65)))
        sns.heatmap(corr, annot=False, cmap="RdBu_r", center=0,
                    vmin=-1, vmax=1, ax=ax, square=True,
                    linewidths=0.3, cbar_kws={"shrink": 0.7})
        ax.set_title(title, fontsize=13, fontweight="bold")
        fig.tight_layout()
        path = os.path.join(self.plot_dir, "feature_correlation_heatmap.png")
        fig.savefig(path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        logger.info("Saved → %s", path)
        return path

    def plot_actual_vs_predicted(
        self,
        actual: pd.Series,
        predicted: pd.Series,
        model_name: str = "Hybrid",
    ) -> str:
        n = min(len(actual), len(predicted))
        a = actual.values[-n:]
        p = predicted.values[-n:]
        idx = actual.index[-n:]

        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        fig.suptitle(f"{model_name} — Actual vs Predicted", fontsize=13, fontweight="bold")

        # Time plot
        axes[0].plot(idx, a, color=PALETTE["actual"], linewidth=1.2, label="Actual")
        axes[0].plot(idx, p, color=PALETTE["hybrid"], linewidth=1.2,
                     linestyle="--", label="Predicted")
        axes[0].set_title("Time Series")
        axes[0].set_ylabel("Log Return")
        axes[0].legend()
        axes[0].xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))

        # Scatter
        axes[1].scatter(a, p, color=PALETTE["hybrid"], alpha=0.4, s=15)
        lo = min(a.min(), p.min()) - 0.001
        hi = max(a.max(), p.max()) + 0.001
        axes[1].plot([lo, hi], [lo, hi], color="black", linewidth=1, linestyle="--")
        axes[1].set_xlabel("Actual")
        axes[1].set_ylabel("Predicted")
        axes[1].set_title("Scatter Plot")

        fig.tight_layout()
        fname = model_name.lower().replace(" ", "_")
        path = os.path.join(self.plot_dir, f"{fname}_actual_vs_predicted.png")
        fig.savefig(path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        logger.info("Saved → %s", path)
        return path
