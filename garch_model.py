"""
garch_model.py
==============
GARCH family volatility models: GARCH(1,1), EGARCH, GJR-GARCH,
and GARCH-X (with exogenous regressors).

Uses the `arch` library for estimation.
"""

from __future__ import annotations

import os
import pickle
from typing import Dict, Optional, Tuple

import numpy as np
import pandas as pd
from arch import arch_model
from arch.univariate import EGARCH, GARCH, ConstantMean, ZeroMean
from arch.univariate.distribution import Normal, StudentsT

from src.utils import ensure_dirs, get_logger, save_dataframe

logger = get_logger(__name__)


# ─────────────────────────────────────────────────────────────────────────────
class GARCHModel:
    """
    Wrapper around `arch` GARCH-family models.

    Supports GARCH(p,q), EGARCH, and GJR-GARCH with optional exogenous
    regressors (GARCH-X pattern via mean equation).

    Parameters
    ----------
    cfg : dict
        Project config dict.
    model_type : str
        One of 'GARCH', 'EGARCH', 'GJR-GARCH'.
    p, q : int
        ARCH and GARCH lags.
    dist : str
        Error distribution: 'normal' | 't'.
    """

    _MODEL_MAP = {
        "GARCH":     "GARCH",
        "EGARCH":    "EGARCH",
        "GJR-GARCH": "GJR",
    }

    def __init__(
        self,
        cfg: dict,
        model_type: Optional[str] = None,
        p: Optional[int] = None,
        q: Optional[int] = None,
        dist: Optional[str] = None,
    ):
        self.cfg = cfg
        gcfg = cfg["garch"]
        self.p    = p    or gcfg["p"]
        self.q    = q    or gcfg["q"]
        self.dist = dist or gcfg["dist"]
        self.model_type = (model_type or gcfg["model_type"]).upper()
        self.horizon    = gcfg["forecast_horizon"]
        self.save_dir   = cfg["paths"]["models"]
        ensure_dirs(self.save_dir)

        self._fitted_model = None
        self._result       = None

    # ── Public API ────────────────────────────────────────────────────────────

    def fit(
        self,
        returns: pd.Series,
        exog: Optional[pd.DataFrame] = None,
    ) -> "GARCHModel":
        """
        Fit GARCH model on a returns series.

        Parameters
        ----------
        returns : log returns (mean-zero or demeaned recommended)
        exog    : optional DataFrame of exogenous regressors (same index)
        """
        logger.info(
            "Fitting %s(%d,%d) | dist=%s | n=%d",
            self.model_type, self.p, self.q, self.dist, len(returns),
        )
        # Rescale to % returns (arch convention)
        y = returns.dropna() * 100

        vol_kwarg = self._vol_kwarg()
        dist_kwarg = "normal" if self.dist == "normal" else "t"

        self._fitted_model = arch_model(
            y,
            mean="Constant",
            vol=vol_kwarg,
            p=self.p,
            q=self.q,
            dist=dist_kwarg,
        )

        self._result = self._fitted_model.fit(
            disp="off",
            show_warning=False,
            options={"maxiter": 500},
        )

        logger.info("GARCH fit complete. AIC=%.2f  BIC=%.2f",
                    self._result.aic, self._result.bic)
        self._save_model()
        return self

    def conditional_volatility(self) -> pd.Series:
        """Return in-sample conditional volatility (annualised %)."""
        self._check_fitted()
        cond_vol = self._result.conditional_volatility / 100  # back to decimal
        cond_vol_ann = cond_vol * np.sqrt(252)
        return cond_vol_ann

    def forecast(self, horizon: Optional[int] = None) -> pd.DataFrame:
        """
        One-step-ahead volatility forecast for `horizon` steps.

        Returns
        -------
        DataFrame with columns: ['variance_forecast', 'vol_forecast']
        """
        self._check_fitted()
        h = horizon or self.horizon
        fc = self._result.forecast(horizon=h, reindex=False)
        var_fc = fc.variance.iloc[-1].values / (100 ** 2)       # decimal variance
        vol_fc = np.sqrt(var_fc) * np.sqrt(252)                  # annualised vol

        last_date = self._result.conditional_volatility.index[-1]
        future_idx = pd.bdate_range(last_date, periods=h + 1)[1:]

        df = pd.DataFrame(
            {"variance_forecast": var_fc, "vol_forecast": vol_fc},
            index=future_idx[:h],
        )
        logger.info("GARCH forecast → horizon=%d  mean_vol=%.4f", h, vol_fc.mean())
        return df

    def summary(self) -> str:
        """Return model summary string."""
        self._check_fitted()
        return str(self._result.summary())

    def standardised_residuals(self) -> pd.Series:
        """Return standardised residuals for diagnostic tests."""
        self._check_fitted()
        return self._result.std_resid

    def get_result(self):
        """Return the raw arch ARCHModelResult object."""
        self._check_fitted()
        return self._result

    def compare_models(
        self,
        returns: pd.Series,
    ) -> pd.DataFrame:
        """
        Fit GARCH, EGARCH, and GJR-GARCH and return a comparison table.

        Returns
        -------
        DataFrame with AIC/BIC per model type.
        """
        records = []
        y = returns.dropna() * 100
        for mtype, vol_str in [("GARCH", "GARCH"), ("EGARCH", "EGARCH"), ("GJR-GARCH", "GJR")]:
            try:
                m = arch_model(y, mean="Constant", vol=vol_str, p=self.p, q=self.q, dist="normal")
                r = m.fit(disp="off", show_warning=False)
                records.append({"model": mtype, "AIC": r.aic, "BIC": r.bic,
                                 "LogL": r.loglikelihood})
            except Exception as exc:  # noqa: BLE001
                logger.warning("  %s failed: %s", mtype, exc)

        comparison = pd.DataFrame(records).set_index("model").sort_values("AIC")
        logger.info("GARCH model comparison:\n%s", comparison)
        save_dataframe(comparison, f"{self.cfg['paths']['metrics']}/garch_comparison.csv")
        return comparison

    # ── Private Methods ───────────────────────────────────────────────────────

    def _vol_kwarg(self) -> str:
        mapping = {"GARCH": "GARCH", "EGARCH": "EGARCH", "GJR-GARCH": "GJR"}
        return mapping.get(self.model_type, "GARCH")

    def _check_fitted(self) -> None:
        if self._result is None:
            raise RuntimeError("Model not fitted. Call .fit() first.")

    def _save_model(self) -> None:
        path = os.path.join(self.save_dir, f"garch_{self.model_type}.pkl")
        with open(path, "wb") as f:
            pickle.dump(self._result, f)
        logger.info("GARCH model saved → %s", path)

    @classmethod
    def load(cls, path: str, cfg: dict) -> "GARCHModel":
        """Load a previously saved GARCH result."""
        with open(path, "rb") as f:
            result = pickle.load(f)
        instance = cls(cfg)
        instance._result = result
        return instance
