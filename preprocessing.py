"""
preprocessing.py
================
Cleans, aligns, and transforms raw financial data into a unified
daily DataFrame ready for modelling.
"""

from __future__ import annotations

from typing import Dict, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler, StandardScaler

from src.utils import (
    compute_log_returns,
    compute_rolling_volatility,
    detect_outliers,
    get_logger,
    save_dataframe,
    split_time_series,
    winsorise,
)

logger = get_logger(__name__)


# ─────────────────────────────────────────────────────────────────────────────
class Preprocessor:
    """
    Full preprocessing pipeline for financial time-series data.

    Steps
    -----
    1. Align all sources to a common business-day index.
    2. Compute log returns for the target ticker.
    3. Winsorise extreme returns.
    4. Interpolate / forward-fill missing macro values.
    5. Detect and flag outliers.
    6. Merge prices, VIX, and macro into one DataFrame.
    7. Export processed CSV.
    """

    def __init__(self, cfg: dict):
        self.cfg = cfg
        self.target = cfg["data"]["target_ticker"]
        self.out_dir = cfg["paths"]["processed_data"]
        self.outlier_thr = cfg["preprocessing"]["outlier_threshold"]
        self.interp = cfg["preprocessing"]["interpolation_method"]

        self.feature_scaler: Optional[MinMaxScaler] = None
        self.target_scaler: Optional[MinMaxScaler] = None

    # ── Main Entry ────────────────────────────────────────────────────────────

    def run(
        self,
        prices: pd.DataFrame,
        vix: pd.DataFrame,
        macro: pd.DataFrame,
    ) -> pd.DataFrame:
        """
        Execute full preprocessing pipeline.

        Parameters
        ----------
        prices : DataFrame of close prices (index = business dates)
        vix    : DataFrame with 'VIX' column
        macro  : DataFrame of macro variables

        Returns
        -------
        merged : unified daily DataFrame with all features
        """
        logger.info("=== Preprocessing started ===")

        # 1. Build common index (union of all business days)
        prices = self._clean_prices(prices)
        vix    = self._clean_vix(vix)
        macro  = self._clean_macro(macro)

        common_idx = prices.index
        vix   = vix.reindex(common_idx).interpolate(method=self.interp).ffill().bfill()
        macro = macro.reindex(common_idx).interpolate(method=self.interp).ffill().bfill()

        # 2. Log returns for all tickers
        returns = self._compute_returns(prices)

        # 3. Winsorise target returns
        target_col = f"{self.target}_log_return"
        if target_col in returns.columns:
            returns[target_col] = winsorise(returns[target_col])
        else:
            logger.warning("Target column %s not found in returns!", target_col)

        # 4. Rolling volatility
        rolling_vol = self._rolling_vols(returns)

        # 5. Outlier flag
        if target_col in returns.columns:
            outlier_mask = detect_outliers(returns[target_col], self.outlier_thr)
            returns["is_outlier"] = outlier_mask.astype(int)

        # 6. Merge everything
        merged = pd.concat([returns, rolling_vol, vix, macro], axis=1)
        merged.dropna(subset=[target_col], inplace=True)
        merged.ffill(inplace=True)
        merged.bfill(inplace=True)

        logger.info("Merged DataFrame shape: %s", merged.shape)
        logger.info("Columns: %s", merged.columns.tolist())

        # 7. Save
        save_dataframe(merged, f"{self.out_dir}/processed_data.csv")

        self._log_summary(merged)
        logger.info("=== Preprocessing complete ===")
        return merged

    # ── Scaling Helpers ───────────────────────────────────────────────────────

    def fit_scalers(
        self,
        X: np.ndarray,
        y: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Fit MinMaxScaler on features and target, return scaled arrays."""
        self.feature_scaler = MinMaxScaler(feature_range=(-1, 1))
        self.target_scaler  = MinMaxScaler(feature_range=(-1, 1))

        X_scaled = self.feature_scaler.fit_transform(X)
        y_scaled = self.target_scaler.fit_transform(y.reshape(-1, 1)).flatten()
        return X_scaled, y_scaled

    def transform_features(self, X: np.ndarray) -> np.ndarray:
        if self.feature_scaler is None:
            raise RuntimeError("Call fit_scalers first.")
        return self.feature_scaler.transform(X)

    def inverse_target(self, y_scaled: np.ndarray) -> np.ndarray:
        if self.target_scaler is None:
            raise RuntimeError("Call fit_scalers first.")
        return self.target_scaler.inverse_transform(
            y_scaled.reshape(-1, 1)
        ).flatten()

    # ── Private Methods ───────────────────────────────────────────────────────

    def _clean_prices(self, prices: pd.DataFrame) -> pd.DataFrame:
        """Ensure DatetimeIndex, sort, drop all-NaN rows."""
        prices.index = pd.to_datetime(prices.index)
        prices.sort_index(inplace=True)
        prices.dropna(how="all", inplace=True)
        # Keep only tickers that have data
        valid = [c for c in prices.columns if prices[c].notna().sum() > 50]
        prices = prices[valid]
        logger.info("Clean prices → shape %s", prices.shape)
        return prices

    def _clean_vix(self, vix: pd.DataFrame) -> pd.DataFrame:
        vix.index = pd.to_datetime(vix.index)
        vix.sort_index(inplace=True)
        vix.columns = [c.upper() for c in vix.columns]
        if "VIX" not in vix.columns:
            vix.columns = ["VIX"]
        return vix

    def _clean_macro(self, macro: pd.DataFrame) -> pd.DataFrame:
        macro.index = pd.to_datetime(macro.index)
        macro.sort_index(inplace=True)
        # Drop completely empty columns
        macro.dropna(how="all", axis=1, inplace=True)
        return macro

    def _compute_returns(self, prices: pd.DataFrame) -> pd.DataFrame:
        """Compute log returns for all price columns."""
        returns = pd.DataFrame(index=prices.index)
        for col in prices.columns:
            ret = np.log(prices[col] / prices[col].shift(1))
            returns[f"{col}_log_return"] = ret
        returns.dropna(how="all", inplace=True)
        return returns

    def _rolling_vols(self, returns: pd.DataFrame, window: int = 21) -> pd.DataFrame:
        """Compute 21-day rolling realised volatility (annualised)."""
        vol_df = pd.DataFrame(index=returns.index)
        for col in returns.columns:
            if col.endswith("_log_return"):
                ticker = col.replace("_log_return", "")
                vol_df[f"{ticker}_roll_vol"] = (
                    returns[col].rolling(window).std() * np.sqrt(252)
                )
        return vol_df

    def _log_summary(self, df: pd.DataFrame) -> None:
        target_col = f"{self.target}_log_return"
        if target_col in df.columns:
            s = df[target_col]
            logger.info(
                "Target [%s]: mean=%.4f  std=%.4f  min=%.4f  max=%.4f",
                target_col, s.mean(), s.std(), s.min(), s.max(),
            )
        logger.info("Date range: %s → %s", df.index.min(), df.index.max())
        logger.info("Missing values:\n%s", df.isnull().sum()[df.isnull().sum() > 0])
