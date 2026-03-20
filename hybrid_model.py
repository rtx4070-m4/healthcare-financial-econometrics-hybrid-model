"""
hybrid_model.py
===============
Hybrid ARIMA + LSTM model.

Pipeline
--------
1. Fit ARIMA on the target return series.
2. Extract in-sample residuals.
3. Train LSTM on the residuals (augmented with macro + GARCH vol features).
4. Combine ARIMA linear forecast + LSTM non-linear correction.

final_forecast = w_arima * ARIMA_forecast + w_lstm * LSTM_correction
"""

from __future__ import annotations

import os
from typing import Dict, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler

from src.arima_model import ARIMAModel
from src.lstm_model import LSTMModel
from src.preprocessing import Preprocessor
from src.utils import create_sequences, ensure_dirs, get_logger, save_dataframe

logger = get_logger(__name__)


# ─────────────────────────────────────────────────────────────────────────────
class HybridARIMALSTM:
    """
    End-to-end ARIMA + LSTM hybrid forecasting model.

    Parameters
    ----------
    cfg          : project configuration dict.
    preprocessor : fitted Preprocessor (for scaling / inverse scaling).
    """

    def __init__(self, cfg: dict, preprocessor: Preprocessor):
        self.cfg          = cfg
        self.prep         = preprocessor
        self.hcfg         = cfg["hybrid"]
        self.w_arima      = self.hcfg["weight_arima"]
        self.w_lstm       = self.hcfg["weight_lstm"]
        self.seq_len      = cfg["lstm"]["sequence_length"]
        self.save_dir     = cfg["paths"]["models"]
        self.metrics_dir  = cfg["paths"]["metrics"]
        ensure_dirs(self.save_dir, self.metrics_dir)

        self.arima_model: Optional[ARIMAModel]  = None
        self.lstm_model:  Optional[LSTMModel]   = None

        # Scalers specific to hybrid pipeline
        self._X_scaler = MinMaxScaler(feature_range=(-1, 1))
        self._y_scaler = MinMaxScaler(feature_range=(-1, 1))

        # Storage for diagnostics
        self.arima_fitted_: Optional[pd.Series]  = None
        self.arima_resid_:  Optional[pd.Series]  = None
        self.lstm_train_pred_: Optional[np.ndarray] = None

    # ── Public API ────────────────────────────────────────────────────────────

    def fit(
        self,
        train_series: pd.Series,
        feature_df: pd.DataFrame,
        target_col: str,
    ) -> "HybridARIMALSTM":
        """
        Full training pipeline.

        Parameters
        ----------
        train_series : training portion of the target return series.
        feature_df   : feature matrix (including target, macro, GARCH vol).
        target_col   : name of target column in feature_df.
        """
        logger.info("===== Hybrid ARIMA-LSTM Training =====")

        # ── Step 1: Fit ARIMA ────────────────────────────────────────────────
        logger.info("[Step 1] Fitting ARIMA …")
        self.arima_model = ARIMAModel(self.cfg)
        self.arima_model.fit(train_series)

        self.arima_fitted_ = self.arima_model.fitted_values(train_series)
        self.arima_resid_  = self.arima_model.residuals(train_series)

        logger.info(
            "ARIMA residuals: mean=%.6f  std=%.6f",
            self.arima_resid_.mean(), self.arima_resid_.std(),
        )

        # ── Step 2: Prepare LSTM features ───────────────────────────────────
        logger.info("[Step 2] Preparing LSTM input features …")
        feature_cols = [c for c in feature_df.columns if c != target_col]
        lstm_features = self._build_lstm_features(
            feature_df, feature_cols, self.arima_resid_
        )

        X = lstm_features.values
        y = lstm_features.index.map(
            lambda d: self.arima_resid_.get(d, np.nan)
        ).values.astype(float)

        # Drop NaN y rows
        mask = ~np.isnan(y)
        X, y = X[mask], y[mask]

        # Scale
        X_s = self._X_scaler.fit_transform(X)
        y_s = self._y_scaler.fit_transform(y.reshape(-1, 1)).flatten()

        # Create sequences
        X_seq, y_seq = create_sequences(X_s, y_s, self.seq_len)
        logger.info("LSTM sequences: X=%s  y=%s", X_seq.shape, y_seq.shape)

        # Train / val split (no shuffle — time series)
        split = int(len(X_seq) * 0.9)
        X_tr, X_vl = X_seq[:split], X_seq[split:]
        y_tr, y_vl = y_seq[:split], y_seq[split:]

        # ── Step 3: Train LSTM ───────────────────────────────────────────────
        logger.info("[Step 3] Training LSTM on residuals …")
        self.lstm_model = LSTMModel(self.cfg, feature_names=list(lstm_features.columns))
        self.lstm_model.build(n_features=X_seq.shape[2])
        self.lstm_model.fit(X_tr, y_tr, X_vl, y_vl)

        # In-sample LSTM predictions for diagnostics
        lstm_pred_scaled = self.lstm_model.predict(X_seq)
        self.lstm_train_pred_ = self._y_scaler.inverse_transform(
            lstm_pred_scaled.reshape(-1, 1)
        ).flatten()

        logger.info("===== Hybrid Training Complete =====")
        return self

    def predict(
        self,
        test_series: pd.Series,
        feature_df: pd.DataFrame,
        target_col: str,
    ) -> pd.DataFrame:
        """
        Generate hybrid forecasts on the test set.

        Returns
        -------
        DataFrame with columns:
            actual, arima_fc, lstm_correction, hybrid_fc
        """
        logger.info("===== Hybrid Prediction =====")
        self._check_fitted()

        # ── ARIMA rolling forecast ───────────────────────────────────────────
        # Use the full series up to test start as training history
        arima_fc = self.arima_model.rolling_forecast(
            pd.Series(self.arima_model.get_model().predict_in_sample()),
            test_series,
        )

        # ── LSTM features for test set ───────────────────────────────────────
        feature_cols = [c for c in feature_df.columns if c != target_col]
        # Use dummy zero residuals for test period (we don't know them a-priori)
        dummy_resid = pd.Series(0.0, index=feature_df.index)
        lstm_features = self._build_lstm_features(feature_df, feature_cols, dummy_resid)

        # Filter to test dates
        test_dates = test_series.index
        lstm_test = lstm_features.reindex(test_dates).dropna()

        X_test_raw = lstm_test.values
        X_test_s   = self._X_scaler.transform(X_test_raw)

        # We need at least seq_len rows
        if len(X_test_s) < self.seq_len:
            logger.warning("Not enough test rows for LSTM sequences — padding with zeros.")
            pad = np.zeros((self.seq_len - len(X_test_s), X_test_s.shape[1]))
            X_test_s = np.vstack([pad, X_test_s])

        # Create sequences
        lstm_corrections_scaled = []
        for i in range(self.seq_len, len(X_test_s) + 1):
            x_seq = X_test_s[i - self.seq_len : i].reshape(1, self.seq_len, -1)
            pred = self.lstm_model.predict(x_seq)
            lstm_corrections_scaled.append(pred[0])

        lstm_corrections = self._y_scaler.inverse_transform(
            np.array(lstm_corrections_scaled).reshape(-1, 1)
        ).flatten()

        # Align lengths
        n = min(len(arima_fc), len(lstm_corrections), len(test_dates))
        arima_vals  = arima_fc.values[-n:]
        lstm_vals   = lstm_corrections[-n:]
        actual_vals = test_series.values[-n:]
        dates       = test_dates[-n:]

        # ── Combine ──────────────────────────────────────────────────────────
        hybrid_vals = self.w_arima * arima_vals + self.w_lstm * lstm_vals

        result = pd.DataFrame(
            {
                "actual":           actual_vals,
                "arima_fc":         arima_vals,
                "lstm_correction":  lstm_vals,
                "hybrid_fc":        hybrid_vals,
            },
            index=dates,
        )

        save_dataframe(result, f"{self.metrics_dir}/hybrid_predictions.csv")
        logger.info(
            "Hybrid predictions → n=%d  ARIMA_mean=%.6f  LSTM_mean=%.6f  Hybrid_mean=%.6f",
            n, arima_vals.mean(), lstm_vals.mean(), hybrid_vals.mean(),
        )
        return result

    # ── Private Helpers ───────────────────────────────────────────────────────

    def _build_lstm_features(
        self,
        feature_df: pd.DataFrame,
        feature_cols: list,
        residuals: pd.Series,
    ) -> pd.DataFrame:
        """
        Construct LSTM feature matrix:
        selected features + lagged residuals.
        """
        df = feature_df[feature_cols].copy()

        # Add lagged residuals
        resid_aligned = residuals.reindex(df.index).ffill().bfill()
        for lag in [1, 2, 3]:
            df[f"resid_lag{lag}"] = resid_aligned.shift(lag)

        df.dropna(inplace=True)
        return df

    def _check_fitted(self) -> None:
        if self.arima_model is None or self.lstm_model is None:
            raise RuntimeError("Model not fitted. Call .fit() first.")
