"""
arima_model.py
==============
ARIMA model with automatic order selection via pmdarima (auto_arima).
Generates fitted values, residuals, and multi-step forecasts.
"""

from __future__ import annotations

import os
import pickle
from typing import Optional, Tuple

import numpy as np
import pandas as pd
import pmdarima as pm

from src.utils import ensure_dirs, get_logger, save_dataframe

logger = get_logger(__name__)


# ─────────────────────────────────────────────────────────────────────────────
class ARIMAModel:
    """
    Auto-ARIMA wrapper using pmdarima.

    Parameters
    ----------
    cfg : dict
        Project configuration.
    """

    def __init__(self, cfg: dict):
        self.cfg      = cfg
        acfg          = cfg["arima"]
        self.max_p    = acfg["max_p"]
        self.max_q    = acfg["max_q"]
        self.max_d    = acfg["max_d"]
        self.seasonal = acfg["seasonal"]
        self.ic       = acfg["information_criterion"]
        self.stepwise = acfg["stepwise"]
        self.save_dir = cfg["paths"]["models"]
        ensure_dirs(self.save_dir)

        self._model   = None
        self._order   = None

    # ── Public API ────────────────────────────────────────────────────────────

    def fit(self, series: pd.Series) -> "ARIMAModel":
        """
        Fit auto-ARIMA model to the given time series.

        Parameters
        ----------
        series : target return series (index = dates)
        """
        logger.info("=== Fitting Auto-ARIMA ===")
        y = series.dropna().values

        self._model = pm.auto_arima(
            y,
            max_p=self.max_p,
            max_q=self.max_q,
            max_d=self.max_d,
            seasonal=self.seasonal,
            information_criterion=self.ic,
            stepwise=self.stepwise,
            error_action="ignore",
            suppress_warnings=True,
            trace=False,
        )

        self._order = self._model.order
        logger.info("ARIMA order selected: %s", self._order)
        logger.info("AIC=%.4f  BIC=%.4f", self._model.aic(), self._model.bic())

        self._save_model()
        return self

    def fitted_values(self, series: pd.Series) -> pd.Series:
        """
        Return in-sample fitted values aligned to series index.
        """
        self._check_fitted()
        fv = self._model.predict_in_sample()
        idx = series.dropna().index[: len(fv)]
        return pd.Series(fv, index=idx, name="arima_fitted")

    def residuals(self, series: pd.Series) -> pd.Series:
        """
        Return in-sample residuals: actual - ARIMA fitted.
        """
        fitted = self.fitted_values(series)
        actual = series.dropna().reindex(fitted.index)
        resid  = actual - fitted
        resid.name = "arima_residuals"
        logger.info(
            "ARIMA residuals → mean=%.6f  std=%.6f",
            resid.mean(), resid.std()
        )
        return resid

    def forecast(
        self,
        steps: int = 22,
        return_conf_int: bool = True,
        alpha: float = 0.05,
    ) -> Tuple[np.ndarray, Optional[np.ndarray]]:
        """
        Generate out-of-sample forecasts.

        Parameters
        ----------
        steps           : number of periods ahead
        return_conf_int : whether to return confidence intervals
        alpha           : significance level for confidence intervals

        Returns
        -------
        (forecast_values, conf_intervals) — conf_intervals is None if not requested
        """
        self._check_fitted()
        if return_conf_int:
            fc, ci = self._model.predict(
                n_periods=steps,
                return_conf_int=True,
                alpha=alpha,
            )
            logger.info("ARIMA %d-step forecast done. Mean=%.6f", steps, fc.mean())
            return fc, ci
        else:
            fc = self._model.predict(n_periods=steps, return_conf_int=False)
            return fc, None

    def rolling_forecast(
        self,
        train: pd.Series,
        test: pd.Series,
    ) -> pd.Series:
        """
        Expanding-window (walk-forward) rolling forecast on test set.

        Parameters
        ----------
        train : training series
        test  : test series to forecast

        Returns
        -------
        Series of one-step-ahead forecasts aligned to test.index
        """
        logger.info("ARIMA rolling forecast: %d test steps …", len(test))
        history = list(train.dropna().values)
        predictions = []

        for i, val in enumerate(test.values):
            model = pm.ARIMA(order=self._order)
            model.fit(history)
            fc = model.predict(n_periods=1)[0]
            predictions.append(fc)
            history.append(val)
            if (i + 1) % 50 == 0:
                logger.info("  … %d/%d done", i + 1, len(test))

        result = pd.Series(predictions, index=test.index, name="arima_rolling_fc")
        logger.info("ARIMA rolling forecast complete.")
        return result

    def summary(self) -> str:
        self._check_fitted()
        return str(self._model.summary())

    @property
    def order(self) -> Tuple[int, int, int]:
        self._check_fitted()
        return self._order

    def get_model(self):
        self._check_fitted()
        return self._model

    # ── Private ───────────────────────────────────────────────────────────────

    def _check_fitted(self) -> None:
        if self._model is None:
            raise RuntimeError("Model not fitted. Call .fit() first.")

    def _save_model(self) -> None:
        path = os.path.join(self.save_dir, "arima_model.pkl")
        with open(path, "wb") as f:
            pickle.dump(self._model, f)
        logger.info("ARIMA model saved → %s", path)

    @classmethod
    def load(cls, path: str, cfg: dict) -> "ARIMAModel":
        with open(path, "rb") as f:
            model = pickle.load(f)
        instance = cls(cfg)
        instance._model = model
        instance._order = model.order
        return instance
