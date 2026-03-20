"""
utils.py
========
Shared utilities: logging, config loading, path helpers, timing,
reproducibility, and common statistical helpers.
"""

from __future__ import annotations

import logging
import os
import random
import sys
import time
from functools import wraps
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import numpy as np
import pandas as pd
import yaml

# ── Logger Setup ──────────────────────────────────────────────────────────────

_FMT = "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s"
_DATE_FMT = "%Y-%m-%d %H:%M:%S"


def get_logger(name: str, level: str = "INFO", log_file: Optional[str] = None) -> logging.Logger:
    """Return a configured logger instance."""
    logger = logging.getLogger(name)
    if logger.handlers:
        return logger

    logger.setLevel(getattr(logging, level.upper(), logging.INFO))

    ch = logging.StreamHandler(sys.stdout)
    ch.setFormatter(logging.Formatter(_FMT, datefmt=_DATE_FMT))
    logger.addHandler(ch)

    if log_file:
        os.makedirs(os.path.dirname(log_file), exist_ok=True)
        fh = logging.FileHandler(log_file)
        fh.setFormatter(logging.Formatter(_FMT, datefmt=_DATE_FMT))
        logger.addHandler(fh)

    logger.propagate = False
    return logger


logger = get_logger(__name__)


# ── Config Loader ─────────────────────────────────────────────────────────────

def load_config(config_path: str = "config/config.yaml") -> Dict[str, Any]:
    """Load YAML configuration file and return as nested dict."""
    path = Path(config_path)
    if not path.exists():
        raise FileNotFoundError(f"Config not found: {path.resolve()}")
    with open(path, "r") as f:
        cfg = yaml.safe_load(f)
    logger.info("Loaded config from %s", path.resolve())
    return cfg


# ── Reproducibility ───────────────────────────────────────────────────────────

def set_seeds(seed: int = 42) -> None:
    """Set random seeds for reproducibility across numpy, random, TF."""
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import tensorflow as tf
        tf.random.set_seed(seed)
    except ImportError:
        pass
    logger.info("Random seeds set to %d", seed)


# ── Path Helpers ──────────────────────────────────────────────────────────────

def ensure_dirs(*paths: str) -> None:
    """Create directories if they don't exist."""
    for p in paths:
        Path(p).mkdir(parents=True, exist_ok=True)


def project_root() -> Path:
    """Return absolute path to the project root."""
    return Path(__file__).resolve().parent.parent


# ── Timing Decorator ──────────────────────────────────────────────────────────

def timer(func):
    """Decorator that logs the execution time of a function."""
    @wraps(func)
    def wrapper(*args, **kwargs):
        start = time.perf_counter()
        result = func(*args, **kwargs)
        elapsed = time.perf_counter() - start
        logger.info("⏱  %s completed in %.2fs", func.__name__, elapsed)
        return result
    return wrapper


# ── DataFrame Helpers ─────────────────────────────────────────────────────────

def safe_merge(
    left: pd.DataFrame,
    right: pd.DataFrame,
    how: str = "outer",
    **kwargs,
) -> pd.DataFrame:
    """Merge two DataFrames on index, fill with forward-fill then backward-fill."""
    merged = left.merge(right, left_index=True, right_index=True, how=how, **kwargs)
    merged.sort_index(inplace=True)
    merged.ffill(inplace=True)
    merged.bfill(inplace=True)
    return merged


def align_to_business_days(df: pd.DataFrame) -> pd.DataFrame:
    """Reindex DataFrame to business-day frequency."""
    if df.index.freq is None:
        bday_range = pd.bdate_range(df.index.min(), df.index.max())
        df = df.reindex(bday_range)
        df.ffill(inplace=True)
        df.bfill(inplace=True)
    return df


def compute_log_returns(prices: pd.Series) -> pd.Series:
    """Compute log returns from a price series."""
    return np.log(prices / prices.shift(1)).dropna()


def compute_rolling_volatility(returns: pd.Series, window: int = 21) -> pd.Series:
    """Annualised rolling volatility."""
    return returns.rolling(window).std() * np.sqrt(252)


def winsorise(series: pd.Series, quantile: float = 0.005) -> pd.Series:
    """Clip extreme values at given quantile tails."""
    lo = series.quantile(quantile)
    hi = series.quantile(1 - quantile)
    return series.clip(lo, hi)


# ── Statistical Helpers ───────────────────────────────────────────────────────

def z_score(series: pd.Series) -> pd.Series:
    """Return z-score of a series."""
    mu, sigma = series.mean(), series.std()
    return (series - mu) / (sigma + 1e-10)


def detect_outliers(series: pd.Series, threshold: float = 4.0) -> pd.Series:
    """Return boolean mask of outliers using z-score threshold."""
    return z_score(series).abs() > threshold


def split_time_series(
    df: pd.DataFrame,
    test_size: float = 0.2,
    val_size: float = 0.1,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Split time-series DataFrame preserving temporal order.

    Returns train, validation, test DataFrames.
    """
    n = len(df)
    test_n = int(n * test_size)
    val_n  = int(n * val_size)
    train_n = n - test_n - val_n

    train = df.iloc[:train_n]
    val   = df.iloc[train_n : train_n + val_n]
    test  = df.iloc[train_n + val_n :]

    logger.info(
        "Split → train=%d  val=%d  test=%d",
        len(train), len(val), len(test),
    )
    return train, val, test


def create_sequences(
    X: np.ndarray,
    y: np.ndarray,
    seq_len: int,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Create sliding-window sequences for LSTM input.

    Parameters
    ----------
    X : (T, F) feature array
    y : (T,) target array
    seq_len : look-back window length

    Returns
    -------
    X_seq : (T - seq_len, seq_len, F)
    y_seq : (T - seq_len,)
    """
    Xs, ys = [], []
    for i in range(len(X) - seq_len):
        Xs.append(X[i : i + seq_len])
        ys.append(y[i + seq_len])
    return np.array(Xs), np.array(ys)


# ── IO Helpers ────────────────────────────────────────────────────────────────

def save_dataframe(df: pd.DataFrame, path: str, index: bool = True) -> None:
    ensure_dirs(os.path.dirname(path))
    df.to_csv(path, index=index)
    logger.info("Saved DataFrame → %s  shape=%s", path, df.shape)


def load_dataframe(path: str, parse_dates: bool = True, **kwargs) -> pd.DataFrame:
    df = pd.read_csv(path, index_col=0, parse_dates=parse_dates, **kwargs)
    logger.info("Loaded DataFrame ← %s  shape=%s", path, df.shape)
    return df


def save_metrics(metrics: Dict[str, Any], path: str) -> None:
    ensure_dirs(os.path.dirname(path))
    pd.Series(metrics).to_csv(path, header=["value"])
    logger.info("Saved metrics → %s", path)
