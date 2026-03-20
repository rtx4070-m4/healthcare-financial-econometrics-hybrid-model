"""
data_loader.py
==============
Downloads and caches financial data from yfinance and FRED.
Handles mixed-frequency alignment (daily / monthly / quarterly).
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
import yfinance as yf

from src.utils import get_logger, ensure_dirs, save_dataframe, load_dataframe

logger = get_logger(__name__)

# ── Optional FRED import ───────────────────────────────────────────────────────
try:
    from fredapi import Fred
    FRED_AVAILABLE = True
except ImportError:
    FRED_AVAILABLE = False
    logger.warning("fredapi not installed — FRED data will be simulated.")


# ─────────────────────────────────────────────────────────────────────────────
# Core Loader Class
# ─────────────────────────────────────────────────────────────────────────────

class DataLoader:
    """
    Downloads stock prices, macroeconomic indicators, and volatility data.

    Attributes
    ----------
    cfg : dict
        Full project configuration dictionary.
    raw_dir : str
        Path to the raw data directory.
    fred_api_key : str | None
        FRED API key (can be set via env var FRED_API_KEY).
    """

    def __init__(self, cfg: dict, fred_api_key: Optional[str] = None):
        self.cfg = cfg
        self.raw_dir = cfg["paths"]["raw_data"]
        ensure_dirs(self.raw_dir)

        self.start = cfg["data"]["start_date"]
        self.end   = cfg["data"]["end_date"]
        self.tickers = cfg["data"]["tickers"]
        self.vix_ticker = cfg["data"]["vix_ticker"]
        self.fred_series = cfg["data"]["fred_series"]

        # FRED key: explicit → env var → None
        self.fred_api_key = (
            fred_api_key
            or os.environ.get("FRED_API_KEY")
        )

    # ── Public API ────────────────────────────────────────────────────────────

    def load_all(self) -> Dict[str, pd.DataFrame]:
        """
        Download (or load cached) all data sources and return as dict.

        Returns
        -------
        {
            "prices"        : daily OHLCV per ticker,
            "vix"           : daily VIX close,
            "macro"         : daily-aligned macro variables,
        }
        """
        prices = self._load_prices()
        vix    = self._load_vix()
        macro  = self._load_macro()

        return {"prices": prices, "vix": vix, "macro": macro}

    # ── Private helpers ───────────────────────────────────────────────────────

    def _cache_path(self, name: str) -> str:
        return os.path.join(self.raw_dir, f"{name}.csv")

    def _load_prices(self) -> pd.DataFrame:
        cache = self._cache_path("prices")
        if Path(cache).exists():
            logger.info("Loading cached prices from %s", cache)
            return load_dataframe(cache)

        logger.info("Downloading prices for %s …", self.tickers)
        raw = yf.download(
            self.tickers,
            start=self.start,
            end=self.end,
            auto_adjust=True,
            progress=False,
        )

        if isinstance(raw.columns, pd.MultiIndex):
            close = raw["Close"].copy()
        else:
            close = raw[["Close"]].copy()
            close.columns = self.tickers

        close.index = pd.to_datetime(close.index)
        close.dropna(how="all", inplace=True)

        save_dataframe(close, cache)
        logger.info("Prices downloaded → shape %s", close.shape)
        return close

    def _load_vix(self) -> pd.DataFrame:
        cache = self._cache_path("vix")
        if Path(cache).exists():
            logger.info("Loading cached VIX from %s", cache)
            return load_dataframe(cache)

        logger.info("Downloading VIX …")
        vix_raw = yf.download(
            self.vix_ticker,
            start=self.start,
            end=self.end,
            auto_adjust=True,
            progress=False,
        )
        vix = vix_raw[["Close"]].copy()
        vix.columns = ["VIX"]
        vix.index = pd.to_datetime(vix.index)

        save_dataframe(vix, cache)
        logger.info("VIX downloaded → shape %s", vix.shape)
        return vix

    def _load_macro(self) -> pd.DataFrame:
        cache = self._cache_path("macro")
        if Path(cache).exists():
            logger.info("Loading cached macro from %s", cache)
            return load_dataframe(cache)

        if FRED_AVAILABLE and self.fred_api_key:
            df = self._fetch_fred()
        else:
            logger.warning(
                "FRED unavailable or no API key — generating synthetic macro data."
            )
            df = self._synthetic_macro()

        save_dataframe(df, cache)
        logger.info("Macro data ready → shape %s", df.shape)
        return df

    def _fetch_fred(self) -> pd.DataFrame:
        """Download macro series from FRED and align to business days."""
        fred = Fred(api_key=self.fred_api_key)
        frames = {}
        for name, series_id in self.fred_series.items():
            try:
                s = fred.get_series(series_id, self.start, self.end)
                s.name = name
                frames[name] = s
                logger.info("  FRED %s (%s) → %d obs", name, series_id, len(s))
            except Exception as exc:  # noqa: BLE001
                logger.warning("  FRED %s failed: %s", series_id, exc)

        if not frames:
            return self._synthetic_macro()

        df = pd.concat(frames.values(), axis=1)
        df.index = pd.to_datetime(df.index)
        df = df.resample("B").interpolate(method="linear")
        df.ffill(inplace=True)
        df.bfill(inplace=True)
        return df

    def _synthetic_macro(self) -> pd.DataFrame:
        """
        Generate realistic synthetic macro data when FRED is unavailable.
        All series track known long-run patterns approximately.
        """
        bdays = pd.bdate_range(self.start, self.end)
        n = len(bdays)
        rng = np.random.default_rng(42)

        # 10-year Treasury (mean-reverting around ~3.5%)
        rate = np.cumsum(rng.normal(0, 0.002, n)) + 3.5
        rate = np.clip(rate, 0.5, 8.0)

        # GDP growth (quarterly-like, interpolated)
        gdp_q = rng.normal(2.5, 1.0, n // 63 + 2)
        gdp = np.interp(np.arange(n), np.arange(0, n, 63)[: len(gdp_q)], gdp_q)

        # Healthcare spending index (slow uptrend)
        hc_spend = np.cumsum(rng.normal(0.0003, 0.001, n)) + 100

        # CPI (slow drift upward)
        cpi = np.cumsum(rng.normal(0.0001, 0.0005, n)) + 260

        df = pd.DataFrame(
            {
                "interest_rate":       rate,
                "gdp_growth":          gdp,
                "healthcare_spending": hc_spend,
                "cpi":                 cpi,
            },
            index=bdays,
        )
        logger.info("Generated synthetic macro data with shape %s", df.shape)
        return df
