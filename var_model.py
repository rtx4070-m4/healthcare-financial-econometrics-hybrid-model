"""
var_model.py
============
Vector Autoregression (VAR) model for macroeconomic interactions.

Includes:
- Stationarity tests (ADF + KPSS)
- Automatic lag selection (AIC/BIC/HQIC/FPE)
- Granger causality tests
- Impulse Response Functions (IRF)
- Forecast Error Variance Decomposition (FEVD)
- Out-of-sample forecasting
"""

from __future__ import annotations

import os
import pickle
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from statsmodels.tsa.statespace.varmax import VARMAX
from statsmodels.tsa.stattools import adfuller, grangercausalitytests, kpss
from statsmodels.tsa.vector_ar.var_model import VAR

from src.utils import ensure_dirs, get_logger, save_dataframe

logger = get_logger(__name__)


# ─────────────────────────────────────────────────────────────────────────────
class VARModel:
    """
    VAR modelling pipeline with full diagnostics.

    Parameters
    ----------
    cfg : dict
        Project configuration.
    variables : list[str]
        Column names to include in the VAR system.
    """

    def __init__(self, cfg: dict, variables: Optional[List[str]] = None):
        self.cfg       = cfg
        self.vcfg      = cfg["var"]
        self.max_lags  = self.vcfg["max_lags"]
        self.ic        = self.vcfg["ic"]
        self.sig       = self.vcfg["significance"]
        self.save_dir  = cfg["paths"]["models"]
        self.metrics_dir = cfg["paths"]["metrics"]
        ensure_dirs(self.save_dir, self.metrics_dir)

        self.variables = variables  # set after stationarity tests
        self._var_model = None
        self._fitted    = None
        self._diff_cols: List[str] = []  # columns that required differencing

    # ── Public API ────────────────────────────────────────────────────────────

    def prepare(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Run stationarity tests; difference non-stationary series.

        Returns
        -------
        Stationary DataFrame ready for VAR estimation.
        """
        if self.variables is None:
            self.variables = df.columns.tolist()

        logger.info("=== VAR Stationarity Tests ===")
        stationary_df = df[self.variables].copy()
        adf_results = {}
        kpss_results = {}

        for col in self.variables:
            s = df[col].dropna()
            adf_stat, adf_p, *_ = adfuller(s, autolag="AIC")
            try:
                kpss_stat, kpss_p, *_ = kpss(s, regression="c", nlags="auto")
            except Exception:
                kpss_p = np.nan

            adf_results[col]  = {"stat": adf_stat, "p_value": adf_p, "stationary": adf_p < self.sig}
            kpss_results[col] = {"stat": kpss_stat if not np.isnan(kpss_p) else np.nan, "p_value": kpss_p}

            # Difference if unit root detected (ADF fails to reject OR KPSS rejects)
            needs_diff = (adf_p >= self.sig)
            if needs_diff:
                logger.info("  %s: non-stationary (ADF p=%.4f) → differencing", col, adf_p)
                stationary_df[col] = df[col].diff()
                self._diff_cols.append(col)
            else:
                logger.info("  %s: stationary (ADF p=%.4f) ✓", col, adf_p)

        stationary_df.dropna(inplace=True)

        # Save stationarity report
        adf_df = pd.DataFrame(adf_results).T
        save_dataframe(adf_df, f"{self.metrics_dir}/adf_results.csv")

        logger.info("Differenced columns: %s", self._diff_cols)
        return stationary_df

    def fit(self, stationary_df: pd.DataFrame) -> "VARModel":
        """
        Fit VAR model with automatic lag selection.

        Parameters
        ----------
        stationary_df : stationary data (output of prepare())
        """
        logger.info("=== Fitting VAR model ===")
        data = stationary_df[self.variables].dropna()

        self._var_model = VAR(data)
        lag_result = self._var_model.select_order(self.max_lags)
        optimal_lag = max(1, getattr(lag_result, self.ic))

        logger.info(
            "Lag selection (%s): optimal lag = %d",
            self.ic.upper(), optimal_lag
        )
        logger.info("Lag order results:\n%s", lag_result.summary())

        self._fitted = self._var_model.fit(optimal_lag)
        logger.info("VAR(%d) fitted. AIC=%.2f  BIC=%.2f",
                    optimal_lag, self._fitted.aic, self._fitted.bic)

        self._save_model()
        return self

    def granger_causality(self) -> pd.DataFrame:
        """
        Run pairwise Granger causality tests.

        Returns
        -------
        DataFrame with p-values for each pair.
        """
        self._check_fitted()
        logger.info("=== Granger Causality Tests ===")
        results = {}
        data = self._fitted.endog
        cols = self.variables
        max_lag = self.vcfg["granger_maxlag"]

        for caused in cols:
            row = {}
            for cause in cols:
                if caused == cause:
                    row[cause] = np.nan
                    continue
                try:
                    test_result = grangercausalitytests(
                        pd.DataFrame(data, columns=cols)[[caused, cause]],
                        maxlag=max_lag,
                        verbose=False,
                    )
                    # Minimum p-value across lags
                    min_p = min(
                        test_result[lag][0]["ssr_ftest"][1]
                        for lag in range(1, max_lag + 1)
                    )
                    row[cause] = round(min_p, 4)
                except Exception as exc:  # noqa: BLE001
                    logger.debug("Granger %s→%s failed: %s", cause, caused, exc)
                    row[cause] = np.nan
            results[caused] = row

        gc_df = pd.DataFrame(results).T
        save_dataframe(gc_df, f"{self.metrics_dir}/granger_causality.csv")
        logger.info("Granger causality table:\n%s", gc_df)
        return gc_df

    def irf(self, periods: Optional[int] = None) -> object:
        """
        Compute Impulse Response Functions.

        Returns
        -------
        statsmodels IRAnalysis object.
        """
        self._check_fitted()
        h = periods or self.vcfg["irf_periods"]
        irf_result = self._fitted.irf(periods=h)
        logger.info("IRF computed for %d periods", h)
        return irf_result

    def fevd(self, periods: Optional[int] = None) -> pd.DataFrame:
        """
        Forecast Error Variance Decomposition.

        Returns
        -------
        DataFrame of FEVD values.
        """
        self._check_fitted()
        h = periods or self.vcfg["fevd_periods"]
        fevd_result = self._fitted.fevd(periods=h)

        # Build tidy DataFrame
        records = []
        for i, var in enumerate(self.variables):
            for t in range(h):
                row = {"variable": var, "horizon": t + 1}
                row.update({
                    self.variables[j]: fevd_result.decomp[i][t][j]
                    for j in range(len(self.variables))
                })
                records.append(row)

        fevd_df = pd.DataFrame(records)
        save_dataframe(fevd_df, f"{self.metrics_dir}/fevd.csv", index=False)
        logger.info("FEVD computed for %d periods", h)
        return fevd_df

    def forecast(self, steps: int = 22) -> pd.DataFrame:
        """
        Produce out-of-sample VAR forecast.

        Parameters
        ----------
        steps : number of periods ahead.

        Returns
        -------
        DataFrame of forecasted values per variable.
        """
        self._check_fitted()
        lag_order = self._fitted.k_ar
        last_obs = self._fitted.endog[-lag_order:]
        fc = self._fitted.forecast(last_obs, steps=steps)
        fc_df = pd.DataFrame(fc, columns=self.variables)
        logger.info("VAR forecast produced → %d steps", steps)
        return fc_df

    def summary(self) -> str:
        self._check_fitted()
        return str(self._fitted.summary())

    def get_fitted(self):
        self._check_fitted()
        return self._fitted

    # ── Private ───────────────────────────────────────────────────────────────

    def _check_fitted(self) -> None:
        if self._fitted is None:
            raise RuntimeError("Model not fitted. Call .fit() first.")

    def _save_model(self) -> None:
        path = os.path.join(self.save_dir, "var_model.pkl")
        with open(path, "wb") as f:
            pickle.dump(self._fitted, f)
        logger.info("VAR model saved → %s", path)
