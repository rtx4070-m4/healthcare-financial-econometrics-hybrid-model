"""
evaluation.py
=============
Comprehensive evaluation metrics and model comparison utilities.

Metrics
-------
- RMSE, MAE, MAPE
- Directional Accuracy (DA)
- R² Score
- Theil U Statistic
- Volatility Prediction Accuracy
"""

from __future__ import annotations

from typing import Dict, List, Optional

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from src.utils import ensure_dirs, get_logger, save_dataframe

logger = get_logger(__name__)


# ─────────────────────────────────────────────────────────────────────────────
def rmse(actual: np.ndarray, predicted: np.ndarray) -> float:
    return float(np.sqrt(mean_squared_error(actual, predicted)))


def mae(actual: np.ndarray, predicted: np.ndarray) -> float:
    return float(mean_absolute_error(actual, predicted))


def mape(actual: np.ndarray, predicted: np.ndarray, eps: float = 1e-10) -> float:
    mask = np.abs(actual) > eps
    return float(np.mean(np.abs((actual[mask] - predicted[mask]) / actual[mask])) * 100)


def directional_accuracy(actual: np.ndarray, predicted: np.ndarray) -> float:
    """Percentage of time the sign of the prediction matches actual."""
    correct = np.sign(actual) == np.sign(predicted)
    return float(correct.mean() * 100)


def r2(actual: np.ndarray, predicted: np.ndarray) -> float:
    return float(r2_score(actual, predicted))


def theil_u(actual: np.ndarray, predicted: np.ndarray) -> float:
    """
    Theil U statistic (U < 1 → better than naïve random walk).
    """
    naive = np.roll(actual, 1)[1:]
    a = actual[1:]
    p = predicted[1:]

    num = np.sqrt(np.mean((a - p) ** 2))
    den = np.sqrt(np.mean((a - naive) ** 2)) + 1e-10
    return float(num / den)


def volatility_accuracy(
    actual_vol: np.ndarray,
    predicted_vol: np.ndarray,
) -> Dict[str, float]:
    """
    Compute volatility-specific metrics.

    Returns
    -------
    dict with RMSE, MAE, and Ratio (predicted/actual mean).
    """
    return {
        "vol_rmse":  rmse(actual_vol, predicted_vol),
        "vol_mae":   mae(actual_vol, predicted_vol),
        "vol_ratio": float(np.mean(predicted_vol) / (np.mean(actual_vol) + 1e-10)),
    }


# ─────────────────────────────────────────────────────────────────────────────
class ModelEvaluator:
    """
    Aggregated evaluation and comparison across multiple models.

    Parameters
    ----------
    cfg : dict
        Project configuration.
    """

    def __init__(self, cfg: dict):
        self.cfg         = cfg
        self.metrics_dir = cfg["paths"]["metrics"]
        ensure_dirs(self.metrics_dir)
        self._results: Dict[str, Dict[str, float]] = {}

    # ── Public API ────────────────────────────────────────────────────────────

    def evaluate(
        self,
        model_name: str,
        actual: np.ndarray,
        predicted: np.ndarray,
        actual_vol: Optional[np.ndarray] = None,
        predicted_vol: Optional[np.ndarray] = None,
    ) -> Dict[str, float]:
        """
        Compute all metrics for a single model.

        Parameters
        ----------
        model_name    : identifier string for the model.
        actual        : ground-truth values.
        predicted     : model predictions (aligned to actual).
        actual_vol    : (optional) realised volatility.
        predicted_vol : (optional) model volatility forecast.

        Returns
        -------
        metrics dict
        """
        # Align lengths
        n = min(len(actual), len(predicted))
        a, p = np.asarray(actual[-n:], float), np.asarray(predicted[-n:], float)

        # Remove NaN pairs
        mask = ~(np.isnan(a) | np.isnan(p))
        a, p = a[mask], p[mask]

        if len(a) == 0:
            logger.warning("No valid predictions for %s!", model_name)
            return {}

        metrics = {
            "RMSE":                 rmse(a, p),
            "MAE":                  mae(a, p),
            "MAPE":                 mape(a, p),
            "DirectionalAccuracy":  directional_accuracy(a, p),
            "R2":                   r2(a, p),
            "TheilU":               theil_u(a, p),
        }

        if actual_vol is not None and predicted_vol is not None:
            nv = min(len(actual_vol), len(predicted_vol))
            av, pv = np.asarray(actual_vol[-nv:], float), np.asarray(predicted_vol[-nv:], float)
            vmask = ~(np.isnan(av) | np.isnan(pv))
            if vmask.sum() > 0:
                vol_metrics = volatility_accuracy(av[vmask], pv[vmask])
                metrics.update(vol_metrics)

        self._results[model_name] = metrics
        self._log_metrics(model_name, metrics)
        return metrics

    def comparison_table(self) -> pd.DataFrame:
        """
        Build a comparison DataFrame of all evaluated models.

        Returns
        -------
        DataFrame (models × metrics), sorted by RMSE ascending.
        """
        if not self._results:
            logger.warning("No evaluation results available.")
            return pd.DataFrame()

        df = pd.DataFrame(self._results).T
        df.index.name = "Model"
        df.sort_values("RMSE", inplace=True)

        save_dataframe(df, f"{self.metrics_dir}/model_comparison.csv")
        logger.info("Model comparison:\n%s", df.to_string())
        return df

    def rolling_metrics(
        self,
        model_name: str,
        actual: pd.Series,
        predicted: pd.Series,
        window: int = 22,
    ) -> pd.DataFrame:
        """
        Compute rolling RMSE and Directional Accuracy over a sliding window.

        Returns
        -------
        DataFrame with columns ['rolling_rmse', 'rolling_da'].
        """
        n = min(len(actual), len(predicted))
        a = actual.values[-n:]
        p = predicted.values[-n:]

        rolling_rmse = []
        rolling_da   = []

        for i in range(window, n + 1):
            slice_a = a[i - window : i]
            slice_p = p[i - window : i]
            rolling_rmse.append(rmse(slice_a, slice_p))
            rolling_da.append(directional_accuracy(slice_a, slice_p))

        idx = actual.index[-len(rolling_rmse):]
        df  = pd.DataFrame(
            {"rolling_rmse": rolling_rmse, "rolling_da": rolling_da},
            index=idx,
        )
        save_dataframe(df, f"{self.metrics_dir}/{model_name}_rolling_metrics.csv")
        logger.info("Rolling metrics computed for %s (%d windows)", model_name, len(df))
        return df

    def diebold_mariano_test(
        self,
        actual: np.ndarray,
        pred1: np.ndarray,
        pred2: np.ndarray,
        name1: str = "Model1",
        name2: str = "Model2",
        h: int = 1,
    ) -> Dict[str, float]:
        """
        Diebold-Mariano test for equal predictive accuracy.

        H0: Both models have equal MSE.
        H1: Model 1 is significantly better.

        Returns
        -------
        dict with DM statistic and p-value.
        """
        n = min(len(actual), len(pred1), len(pred2))
        a, p1, p2 = actual[-n:], pred1[-n:], pred2[-n:]

        e1 = (a - p1) ** 2
        e2 = (a - p2) ** 2
        d  = e1 - e2

        d_bar   = np.mean(d)
        d_var   = np.var(d, ddof=1) / n
        dm_stat = d_bar / np.sqrt(d_var + 1e-10)

        from scipy import stats
        p_value = 2 * (1 - stats.norm.cdf(abs(dm_stat)))

        result = {
            "DM_statistic": float(dm_stat),
            "p_value": float(p_value),
            "significant": bool(p_value < 0.05),
            "winner": name1 if dm_stat > 0 else name2,
        }
        logger.info(
            "Diebold-Mariano (%s vs %s): DM=%.4f  p=%.4f  winner=%s",
            name1, name2, dm_stat, p_value, result["winner"],
        )
        return result

    # ── Private ───────────────────────────────────────────────────────────────

    def _log_metrics(self, model_name: str, metrics: Dict[str, float]) -> None:
        lines = [f"  {k}: {v:.4f}" for k, v in metrics.items()]
        logger.info("Metrics [%s]:\n%s", model_name, "\n".join(lines))
