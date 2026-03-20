"""
feature_engineering.py
======================
Generates technical indicators, macro lags, GARCH volatility features,
and calendar effects for use in LSTM and hybrid models.
"""

from __future__ import annotations

from typing import List, Optional

import numpy as np
import pandas as pd

from src.utils import get_logger, save_dataframe

logger = get_logger(__name__)


# ─────────────────────────────────────────────────────────────────────────────
class FeatureEngineer:
    """
    Constructs an enhanced feature matrix from the processed DataFrame.

    Features generated
    ------------------
    Technical Indicators:
        - Lagged returns (1, 2, 3, 5, 10, 21 days)
        - Simple & exponential moving average spreads
        - RSI (14-day)
        - Bollinger Band width
        - Rolling variance, skewness, kurtosis

    Macro / Exogenous:
        - First-differences of macro variables
        - Lagged macro (1, 5 days)

    GARCH-derived:
        - Conditional volatility (from GARCH model)

    Calendar:
        - Day of week (encoded)
        - Month
        - Quarter
        - Is quarter-end flag
    """

    def __init__(self, cfg: dict):
        self.cfg = cfg
        self.target = cfg["data"]["target_ticker"]
        self.out_dir = cfg["paths"]["processed_data"]

    # ── Main Entry ────────────────────────────────────────────────────────────

    def build(
        self,
        df: pd.DataFrame,
        cond_vol: Optional[pd.Series] = None,
    ) -> pd.DataFrame:
        """
        Build full feature matrix.

        Parameters
        ----------
        df       : processed DataFrame from Preprocessor
        cond_vol : conditional volatility series from GARCH model (optional)

        Returns
        -------
        features : DataFrame with all engineered features + target column
        """
        logger.info("=== Feature engineering started ===")
        target_col = f"{self.target}_log_return"
        features = df.copy()

        # Lagged returns
        features = self._add_lagged_returns(features, target_col)

        # Technical indicators
        features = self._add_technical(features, target_col)

        # Macro differences & lags
        macro_cols = [c for c in df.columns if c in
                      ["interest_rate", "gdp_growth", "healthcare_spending", "cpi"]]
        features = self._add_macro_features(features, macro_cols)

        # VIX lags
        if "VIX" in features.columns:
            features = self._add_lags(features, "VIX", [1, 5])

        # GARCH conditional volatility
        if cond_vol is not None:
            features = self._add_garch_vol(features, cond_vol)

        # Calendar features
        features = self._add_calendar(features)

        # Drop rows with NaNs caused by look-back windows
        n_before = len(features)
        features.dropna(inplace=True)
        logger.info("Dropped %d rows with NaN → %d remaining", n_before - len(features), len(features))

        save_dataframe(features, f"{self.out_dir}/features.csv")
        logger.info("Feature matrix shape: %s", features.shape)
        logger.info("=== Feature engineering complete ===")
        return features

    # ── Private Methods ───────────────────────────────────────────────────────

    def _add_lagged_returns(self, df: pd.DataFrame, col: str) -> pd.DataFrame:
        lags = [1, 2, 3, 5, 10, 21]
        for lag in lags:
            df[f"return_lag_{lag}"] = df[col].shift(lag)
        logger.info("  Added lagged returns: %s", lags)
        return df

    def _add_technical(self, df: pd.DataFrame, col: str) -> pd.DataFrame:
        # Cumulative price index from log returns
        price_idx = np.exp(df[col].cumsum())

        # SMA spreads
        for w in [5, 10, 21, 63]:
            sma = price_idx.rolling(w).mean()
            df[f"sma{w}_spread"] = (price_idx - sma) / sma

        # EMA spreads
        for w in [12, 26]:
            ema = price_idx.ewm(span=w, adjust=False).mean()
            df[f"ema{w}_spread"] = (price_idx - ema) / price_idx

        # RSI (14-day)
        df["rsi_14"] = self._rsi(df[col], 14)

        # Bollinger Band width
        sma20 = price_idx.rolling(20).mean()
        std20 = price_idx.rolling(20).std()
        df["bb_width"] = (2 * std20) / (sma20 + 1e-10)

        # Rolling moments of returns
        df["roll_var_21"]  = df[col].rolling(21).var()
        df["roll_skew_21"] = df[col].rolling(21).skew()
        df["roll_kurt_21"] = df[col].rolling(21).kurt()

        # Momentum
        df["momentum_5"]  = df[col].rolling(5).sum()
        df["momentum_21"] = df[col].rolling(21).sum()

        logger.info("  Added technical indicators")
        return df

    def _rsi(self, returns: pd.Series, window: int = 14) -> pd.Series:
        delta = returns.diff()
        gain  = delta.clip(lower=0).rolling(window).mean()
        loss  = (-delta.clip(upper=0)).rolling(window).mean()
        rs    = gain / (loss + 1e-10)
        return 100 - (100 / (1 + rs))

    def _add_macro_features(
        self, df: pd.DataFrame, macro_cols: List[str]
    ) -> pd.DataFrame:
        for col in macro_cols:
            if col not in df.columns:
                continue
            df[f"{col}_diff"] = df[col].diff()
            for lag in [1, 5]:
                df[f"{col}_lag{lag}"] = df[col].shift(lag)
        logger.info("  Added macro features for: %s", macro_cols)
        return df

    def _add_lags(
        self, df: pd.DataFrame, col: str, lags: List[int]
    ) -> pd.DataFrame:
        for lag in lags:
            df[f"{col}_lag{lag}"] = df[col].shift(lag)
        return df

    def _add_garch_vol(
        self, df: pd.DataFrame, cond_vol: pd.Series
    ) -> pd.DataFrame:
        cond_vol = cond_vol.reindex(df.index).ffill()
        df["garch_vol"] = cond_vol
        df["garch_vol_lag1"] = cond_vol.shift(1)
        df["garch_vol_diff"] = cond_vol.diff()
        logger.info("  Added GARCH conditional volatility features")
        return df

    def _add_calendar(self, df: pd.DataFrame) -> pd.DataFrame:
        idx = pd.DatetimeIndex(df.index)
        df["dow"]          = idx.dayofweek / 4.0          # normalise 0-1
        df["month"]        = idx.month / 12.0
        df["quarter"]      = idx.quarter / 4.0
        df["is_qtr_end"]   = (idx.is_quarter_end).astype(int)
        df["is_month_end"] = (idx.is_month_end).astype(int)
        logger.info("  Added calendar features")
        return df
