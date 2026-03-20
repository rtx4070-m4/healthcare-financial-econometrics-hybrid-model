"""
main.py
=======
Entry point for the Hybrid Financial Econometrics Framework.

Runs the full pipeline:
  1. Data loading
  2. Preprocessing
  3. Feature engineering
  4. GARCH modelling
  5. VAR modelling
  6. ARIMA + LSTM hybrid modelling
  7. Evaluation & visualizations

Usage
-----
    python main.py
    python main.py --config config/config.yaml
    python main.py --skip-var --skip-lstm
"""

from __future__ import annotations

import argparse
import sys
import traceback
from pathlib import Path

import numpy as np
import pandas as pd

# ── Add project root to path ───────────────────────────────────────────────────
sys.path.insert(0, str(Path(__file__).parent))

from src.utils import (
    ensure_dirs,
    get_logger,
    load_config,
    save_dataframe,
    set_seeds,
    split_time_series,
    timer,
)

logger = get_logger(__name__)


# ─────────────────────────────────────────────────────────────────────────────
def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Hybrid Financial Econometrics Framework"
    )
    parser.add_argument(
        "--config", default="config/config.yaml",
        help="Path to YAML config file (default: config/config.yaml)"
    )
    parser.add_argument("--skip-var",  action="store_true", help="Skip VAR modelling")
    parser.add_argument("--skip-lstm", action="store_true", help="Skip LSTM (ARIMA only)")
    parser.add_argument("--no-plots",  action="store_true", help="Skip plot generation")
    return parser.parse_args()


# ─────────────────────────────────────────────────────────────────────────────
@timer
def run_pipeline(args: argparse.Namespace) -> None:
    """Master pipeline orchestration function."""

    # ── 0. Setup ──────────────────────────────────────────────────────────────
    cfg = load_config(args.config)
    set_seeds(cfg["project"]["random_seed"])

    ensure_dirs(
        cfg["paths"]["raw_data"],
        cfg["paths"]["processed_data"],
        cfg["paths"]["models"],
        cfg["paths"]["plots"],
        cfg["paths"]["metrics"],
    )

    target     = cfg["data"]["target_ticker"]
    target_col = f"{target}_log_return"

    # ── 1. Data Loading ───────────────────────────────────────────────────────
    logger.info("━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━")
    logger.info("STEP 1 | Data Loading")
    logger.info("━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━")
    from src.data_loader import DataLoader
    loader = DataLoader(cfg)
    data   = loader.load_all()

    prices = data["prices"]
    vix    = data["vix"]
    macro  = data["macro"]

    # ── 2. Preprocessing ──────────────────────────────────────────────────────
    logger.info("━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━")
    logger.info("STEP 2 | Preprocessing")
    logger.info("━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━")
    from src.preprocessing import Preprocessor
    preprocessor = Preprocessor(cfg)
    processed_df = preprocessor.run(prices, vix, macro)

    # Extract target return series
    target_series = processed_df[target_col].dropna()
    train_df, val_df, test_df = split_time_series(
        processed_df,
        test_size=cfg["data"]["test_size"],
        val_size=cfg["data"]["val_size"],
    )
    train_series = train_df[target_col].dropna()
    test_series  = test_df[target_col].dropna()

    # ── 3. GARCH Modelling ────────────────────────────────────────────────────
    logger.info("━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━")
    logger.info("STEP 3 | GARCH Volatility Modelling")
    logger.info("━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━")
    from src.garch_model import GARCHModel
    garch = GARCHModel(cfg)
    garch.fit(train_series)

    cond_vol      = garch.conditional_volatility()
    vol_forecast  = garch.forecast()
    garch_comparison = garch.compare_models(train_series)

    save_dataframe(cond_vol.to_frame("cond_vol"),
                   f"{cfg['paths']['processed_data']}/cond_vol.csv")
    save_dataframe(vol_forecast,
                   f"{cfg['paths']['metrics']}/garch_vol_forecast.csv")

    # ── 4. Feature Engineering ────────────────────────────────────────────────
    logger.info("━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━")
    logger.info("STEP 4 | Feature Engineering")
    logger.info("━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━")
    from src.feature_engineering import FeatureEngineer
    engineer = FeatureEngineer(cfg)
    features_df = engineer.build(processed_df, cond_vol=cond_vol)

    # ── 5. VAR Modelling ──────────────────────────────────────────────────────
    var_fitted = None
    var_cols   = None

    if not args.skip_var:
        logger.info("━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━")
        logger.info("STEP 5 | VAR Macroeconomic Interactions")
        logger.info("━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━")
        from src.var_model import VARModel

        macro_cols = [c for c in processed_df.columns
                      if c in ["interest_rate", "gdp_growth", "healthcare_spending", "cpi"]]
        var_input_cols = [target_col] + macro_cols

        if len(macro_cols) >= 2:
            var_df    = processed_df[var_input_cols].dropna()
            var_train = var_df.iloc[: int(len(var_df) * (1 - cfg["data"]["test_size"]))]

            var_model = VARModel(cfg, variables=var_input_cols)
            stationary_df = var_model.prepare(var_train)
            var_model.fit(stationary_df)

            granger_df = var_model.granger_causality()
            fevd_df    = var_model.fevd()
            var_cols   = var_input_cols
            var_fitted = var_model

            save_dataframe(granger_df, f"{cfg['paths']['metrics']}/granger_causality.csv")
            logger.info("VAR complete. Granger causality saved.")
        else:
            logger.warning("Not enough macro columns for VAR — skipping.")
    else:
        logger.info("STEP 5 | VAR modelling SKIPPED (--skip-var flag)")

    # ── 6. Hybrid ARIMA + LSTM ────────────────────────────────────────────────
    logger.info("━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━")
    logger.info("STEP 6 | Hybrid ARIMA + LSTM")
    logger.info("━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━")

    # Align feature_df to have the same dates
    train_feats = features_df[features_df.index.isin(train_df.index)]
    test_feats  = features_df[features_df.index.isin(test_df.index)]

    from src.hybrid_model import HybridARIMALSTM
    hybrid = HybridARIMALSTM(cfg, preprocessor)

    if args.skip_lstm:
        # ARIMA only
        from src.arima_model import ARIMAModel
        arima_only = ARIMAModel(cfg)
        arima_only.fit(train_series)
        arima_fc_vals, arima_ci = arima_only.forecast(steps=len(test_series))
        arima_fc = pd.Series(
            arima_fc_vals[: len(test_series)],
            index=test_series.index[: len(arima_fc_vals)],
        )
        predictions_df = pd.DataFrame({
            "actual":   test_series.values[: len(arima_fc)],
            "arima_fc": arima_fc.values,
        }, index=arima_fc.index)
        predictions_df["hybrid_fc"] = predictions_df["arima_fc"]
        save_dataframe(predictions_df, f"{cfg['paths']['metrics']}/hybrid_predictions.csv")
    else:
        hybrid.fit(train_series, train_feats, target_col)
        predictions_df = hybrid.predict(test_series, test_feats, target_col)

    # ── 7. Evaluation ─────────────────────────────────────────────────────────
    logger.info("━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━")
    logger.info("STEP 7 | Model Evaluation")
    logger.info("━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━")
    from src.evaluation import ModelEvaluator
    evaluator = ModelEvaluator(cfg)

    actual = predictions_df["actual"].values

    if "arima_fc" in predictions_df.columns:
        evaluator.evaluate("ARIMA", actual, predictions_df["arima_fc"].values)

    if "lstm_correction" in predictions_df.columns:
        evaluator.evaluate("LSTM",  actual, predictions_df["lstm_correction"].values)

    if "hybrid_fc" in predictions_df.columns:
        evaluator.evaluate("Hybrid", actual, predictions_df["hybrid_fc"].values)

    comparison_df = evaluator.comparison_table()

    # ── 8. Visualizations ─────────────────────────────────────────────────────
    if not args.no_plots:
        logger.info("━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━")
        logger.info("STEP 8 | Generating Visualizations")
        logger.info("━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━")
        _generate_plots(
            cfg, target_series, target_col, cond_vol, vol_forecast,
            processed_df, predictions_df, comparison_df,
            var_fitted, var_cols, hybrid, args.skip_lstm,
        )

    # ── Final Summary ──────────────────────────────────────────────────────────
    logger.info("━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━")
    logger.info("PIPELINE COMPLETE ✓")
    logger.info("━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━")
    logger.info("Outputs written to:")
    logger.info("  Plots   → %s/", cfg["paths"]["plots"])
    logger.info("  Metrics → %s/", cfg["paths"]["metrics"])
    logger.info("  Models  → %s/", cfg["paths"]["models"])
    if not comparison_df.empty:
        logger.info("\nModel Comparison Summary:\n%s", comparison_df.to_string())


# ─────────────────────────────────────────────────────────────────────────────
def _generate_plots(
    cfg, target_series, target_col, cond_vol, vol_forecast,
    processed_df, predictions_df, comparison_df,
    var_fitted, var_cols, hybrid, skip_lstm,
):
    from src.visualization import Visualizer
    viz = Visualizer(cfg)
    target = cfg["data"]["target_ticker"]

    # 1. Price & returns
    try:
        price_col = target
        if price_col in processed_df.columns:
            viz.plot_price_and_returns(processed_df[price_col], target_series, target)
        viz.plot_return_distribution(target_series, target)
    except Exception as e:
        logger.warning("Price/return plot failed: %s", e)

    # 2. GARCH
    try:
        viz.plot_volatility_clustering(target_series, cond_vol, target)
        viz.plot_garch_forecast(cond_vol, vol_forecast, target)
    except Exception as e:
        logger.warning("GARCH plot failed: %s", e)

    # 3. VAR IRF / FEVD
    if var_fitted is not None and var_cols is not None:
        try:
            irf = var_fitted.irf()
            viz.plot_irf(irf, var_cols)
            fevd_df = var_fitted.fevd()
            viz.plot_fevd(fevd_df)
        except Exception as e:
            logger.warning("VAR plot failed: %s", e)

    # 4. ARIMA residuals
    if not skip_lstm and hybrid.arima_resid_ is not None:
        try:
            viz.plot_residual_diagnostics(hybrid.arima_resid_, "ARIMA")
        except Exception as e:
            logger.warning("ARIMA residual plot failed: %s", e)

    # 5. LSTM training
    if not skip_lstm and hybrid.lstm_model is not None:
        try:
            hist = hybrid.lstm_model.training_history()
            if hist:
                viz.plot_lstm_training(hist)
        except Exception as e:
            logger.warning("LSTM training plot failed: %s", e)

    # 6. Forecast comparison
    try:
        forecast_dict = {}
        if "arima_fc" in predictions_df.columns:
            forecast_dict["ARIMA"] = predictions_df["arima_fc"]
        if "lstm_correction" in predictions_df.columns:
            forecast_dict["LSTM"] = predictions_df["lstm_correction"]
        if "hybrid_fc" in predictions_df.columns:
            forecast_dict["Hybrid"] = predictions_df["hybrid_fc"]

        actual_s = pd.Series(predictions_df["actual"].values, index=predictions_df.index)
        viz.plot_forecast_comparison(actual_s, forecast_dict)
        viz.plot_actual_vs_predicted(actual_s, predictions_df["hybrid_fc"], "Hybrid")
    except Exception as e:
        logger.warning("Forecast comparison plot failed: %s", e)

    # 7. Model comparison bar
    if not comparison_df.empty:
        try:
            viz.plot_model_comparison_bar(comparison_df)
        except Exception as e:
            logger.warning("Comparison bar plot failed: %s", e)

    # 8. Correlation heatmap
    try:
        num_cols = [c for c in processed_df.select_dtypes(include=np.number).columns
                    if processed_df[c].notna().sum() > 100]
        viz.plot_correlation_heatmap(processed_df[num_cols[:20]])
    except Exception as e:
        logger.warning("Correlation heatmap failed: %s", e)

    logger.info("All visualizations saved to %s/", cfg["paths"]["plots"])


# ─────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    args = parse_args()
    try:
        run_pipeline(args)
    except KeyboardInterrupt:
        logger.info("Pipeline interrupted by user.")
        sys.exit(0)
    except Exception:
        logger.error("Pipeline failed with exception:\n%s", traceback.format_exc())
        sys.exit(1)
