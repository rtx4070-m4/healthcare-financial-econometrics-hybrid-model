"""
lstm_model.py
=============
LSTM neural network for modelling ARIMA residuals with macro / volatility
features. Implements rolling-window evaluation with no data leakage.
"""

from __future__ import annotations

import os
from typing import List, Optional, Tuple

import numpy as np
import pandas as pd

from src.utils import create_sequences, ensure_dirs, get_logger

logger = get_logger(__name__)

# ── Lazy TensorFlow import ─────────────────────────────────────────────────────
try:
    import tensorflow as tf
    from tensorflow import keras
    from tensorflow.keras import layers, regularizers
    from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau
    TF_AVAILABLE = True
except ImportError:
    TF_AVAILABLE = False
    logger.warning("TensorFlow not installed — LSTM will use fallback (linear regression).")


# ─────────────────────────────────────────────────────────────────────────────
class LSTMModel:
    """
    Multi-layer LSTM for residual / return forecasting.

    Parameters
    ----------
    cfg : dict
        Project configuration.
    feature_names : list[str]
        Names of input feature columns (informational only).
    """

    def __init__(self, cfg: dict, feature_names: Optional[List[str]] = None):
        self.cfg           = cfg
        self.lcfg          = cfg["lstm"]
        self.seq_len       = self.lcfg["sequence_length"]
        self.units         = self.lcfg["units"]
        self.dropout       = self.lcfg["dropout"]
        self.rec_dropout   = self.lcfg["recurrent_dropout"]
        self.dense_units   = self.lcfg["dense_units"]
        self.lr            = self.lcfg["learning_rate"]
        self.batch_size    = self.lcfg["batch_size"]
        self.epochs        = self.lcfg["epochs"]
        self.patience      = self.lcfg["patience"]
        self.save_dir      = cfg["paths"]["models"]
        self.feature_names = feature_names or []
        ensure_dirs(self.save_dir)

        self._model    = None
        self._history  = None
        self._n_features: int = 0
        self._use_fallback = not TF_AVAILABLE

    # ── Public API ────────────────────────────────────────────────────────────

    def build(self, n_features: int) -> "LSTMModel":
        """
        Build Keras LSTM model.

        Parameters
        ----------
        n_features : number of input features per time step.
        """
        if self._use_fallback:
            logger.warning("Using linear-regression fallback instead of LSTM.")
            return self

        self._n_features = n_features
        inputs = keras.Input(shape=(self.seq_len, n_features), name="sequence_input")
        x = inputs

        for i, units in enumerate(self.units):
            return_seq = (i < len(self.units) - 1)
            x = layers.LSTM(
                units,
                return_sequences=return_seq,
                dropout=self.dropout,
                recurrent_dropout=self.rec_dropout,
                name=f"lstm_{i+1}",
            )(x)

        for j, d_units in enumerate(self.dense_units):
            x = layers.Dense(d_units, activation="relu", name=f"dense_{j+1}")(x)
            x = layers.Dropout(self.dropout, name=f"dropout_{j+1}")(x)

        output = layers.Dense(1, activation="linear", name="output")(x)

        self._model = keras.Model(inputs=inputs, outputs=output, name="LSTM_Residual")
        self._model.compile(
            optimizer=keras.optimizers.Adam(learning_rate=self.lr),
            loss="mse",
            metrics=["mae"],
        )
        logger.info("LSTM model built:\n%s", self._model.summary())
        return self

    def fit(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: Optional[np.ndarray] = None,
        y_val: Optional[np.ndarray] = None,
    ) -> "LSTMModel":
        """
        Train the LSTM model.

        Parameters
        ----------
        X_train : (N, seq_len, features)
        y_train : (N,)
        X_val, y_val : optional validation arrays
        """
        if self._use_fallback:
            return self._fit_fallback(X_train, y_train)

        if self._model is None:
            self.build(X_train.shape[2])

        ckpt_path = os.path.join(self.save_dir, "lstm_best.keras")
        callbacks = [
            EarlyStopping(
                monitor="val_loss" if X_val is not None else "loss",
                patience=self.patience,
                restore_best_weights=True,
                min_delta=self.lcfg["min_delta"],
            ),
            ModelCheckpoint(
                ckpt_path,
                monitor="val_loss" if X_val is not None else "loss",
                save_best_only=True,
            ),
            ReduceLROnPlateau(
                monitor="val_loss" if X_val is not None else "loss",
                factor=0.5,
                patience=5,
                min_lr=1e-6,
            ),
        ]

        val_data = (X_val, y_val) if (X_val is not None and y_val is not None) else None

        self._history = self._model.fit(
            X_train, y_train,
            epochs=self.epochs,
            batch_size=self.batch_size,
            validation_data=val_data,
            validation_split=0.0 if val_data else self.lcfg["validation_split"],
            callbacks=callbacks,
            verbose=0,
            shuffle=False,          # preserve time order
        )

        best_val = min(self._history.history.get("val_loss", self._history.history["loss"]))
        logger.info("LSTM training complete. Best val_loss=%.6f", best_val)
        self._save_model()
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        """
        Generate predictions.

        Parameters
        ----------
        X : (N, seq_len, features)

        Returns
        -------
        y_pred : (N,)
        """
        if self._use_fallback:
            return self._predict_fallback(X)
        self._check_built()
        return self._model.predict(X, verbose=0).flatten()

    def rolling_predict(
        self,
        X_scaled: np.ndarray,
        y_scaled: np.ndarray,
        seq_len: int,
        preprocessor,
    ) -> np.ndarray:
        """
        Walk-forward (rolling) prediction without data leakage.

        Parameters
        ----------
        X_scaled    : full scaled feature array (train + test)
        y_scaled    : full scaled target array
        seq_len     : look-back window
        preprocessor: Preprocessor with inverse_target method

        Returns
        -------
        predictions : unscaled predictions array (length = len - seq_len)
        """
        predictions = []
        n = len(X_scaled)
        for i in range(seq_len, n):
            x_seq = X_scaled[i - seq_len : i].reshape(1, seq_len, -1)
            pred_scaled = self.predict(x_seq)
            pred_unscaled = preprocessor.inverse_target(pred_scaled)
            predictions.append(pred_unscaled[0])

        logger.info("LSTM rolling prediction: %d steps done", len(predictions))
        return np.array(predictions)

    def training_history(self) -> Optional[dict]:
        if self._history is None:
            return None
        return self._history.history

    # ── Fallback (no TF) ─────────────────────────────────────────────────────

    def _fit_fallback(self, X_train, y_train) -> "LSTMModel":
        """Simple linear regression as fallback when TF is unavailable."""
        from sklearn.linear_model import Ridge
        X_flat = X_train.reshape(len(X_train), -1)
        self._fallback_model = Ridge(alpha=1.0)
        self._fallback_model.fit(X_flat, y_train)
        logger.info("Fallback (Ridge) model fitted.")
        return self

    def _predict_fallback(self, X: np.ndarray) -> np.ndarray:
        X_flat = X.reshape(len(X), -1)
        return self._fallback_model.predict(X_flat)

    # ── Private ───────────────────────────────────────────────────────────────

    def _check_built(self) -> None:
        if self._model is None:
            raise RuntimeError("Model not built. Call .build() first.")

    def _save_model(self) -> None:
        if self._use_fallback:
            return
        path = os.path.join(self.save_dir, "lstm_final.keras")
        self._model.save(path)
        logger.info("LSTM model saved → %s", path)

    @classmethod
    def load(cls, path: str, cfg: dict) -> "LSTMModel":
        if not TF_AVAILABLE:
            raise ImportError("TensorFlow required to load LSTM model.")
        instance = cls(cfg)
        instance._model = keras.models.load_model(path)
        instance._n_features = instance._model.input_shape[-1]
        return instance
