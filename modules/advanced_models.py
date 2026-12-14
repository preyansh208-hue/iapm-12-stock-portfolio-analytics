"""Reusable statistical and econometric functions for the Advanced Models page."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from arch import arch_model
from statsmodels.tsa.stattools import adfuller, kpss
from statsmodels.tsa.api import VAR
from statsmodels.tsa.vector_ar.vecm import VECM, select_coint_rank


def _clean_series(series: pd.Series) -> pd.Series:
    """Return a finite numeric series with missing observations removed."""
    cleaned = (
        pd.to_numeric(pd.Series(series), errors="coerce")
        .replace([np.inf, -np.inf], np.nan)
        .dropna()
    )

    if len(cleaned) < 20:
        raise ValueError(
            "At least 20 valid observations are required for this test."
        )

    return cleaned.astype(float)


def stationarity_tests(series: pd.Series) -> dict[str, Any]:
    """Run Augmented Dickey-Fuller and KPSS tests on a numeric series."""
    values = _clean_series(series)

    # ADF null hypothesis: the series has a unit root (is non-stationary).
    adf_result = adfuller(
        values,
        regression="c",
        autolag="AIC"
    )

    adf = {
        "statistic": float(adf_result[0]),
        "p_value": float(adf_result[1]),
        "lags": int(adf_result[2]),
        "nobs": int(adf_result[3]),
        "critical_values": {
            k: float(v)
            for k, v in adf_result[4].items()
        },
    }

    # KPSS null hypothesis: the series is stationary around a level.
    with np.errstate(invalid="ignore"):
        kpss_result = kpss(
            values,
            regression="c",
            nlags="auto"
        )

    kpss_data = {
        "statistic": float(kpss_result[0]),
        "p_value": float(kpss_result[1]),
        "lags": int(kpss_result[2]),
        "critical_values": {
            k: float(v)
            for k, v in kpss_result[3].items()
        },
    }

    return {
        "adf": adf,
        "kpss": kpss_data,
        "observations": int(len(values)),
    }


def fit_garch_model(
    series: pd.Series,
    model_type: str = "GARCH",
    distribution: str = "t",
    horizon: int = 5,
):
    """
    Fit GARCH-family volatility model to returns stored as decimals.

    Returns:
        fitted_result,
        conditional_volatility_percent,
        forecast_percent
    """

    values = _clean_series(series)

    if len(values) < 40:
        raise ValueError(
            "At least 40 observations are recommended for GARCH estimation."
        )

    if model_type not in {"GARCH", "EGARCH", "GJR-GARCH"}:
        raise ValueError(
            "Choose GARCH, EGARCH, or GJR-GARCH."
        )

    if distribution not in {"normal", "t"}:
        raise ValueError(
            "Choose normal or t error distribution."
        )

    if not 1 <= int(horizon) <= 30:
        raise ValueError(
            "Forecast horizon must be between 1 and 30 periods."
        )

    # arch expects returns in percentage points for numerical stability.
    scaled = values * 100.0

    if model_type == "GARCH":
        volatility, p, o, q = "GARCH", 1, 0, 1

    elif model_type == "EGARCH":
        volatility, p, o, q = "EGARCH", 1, 0, 1

    else:
        volatility, p, o, q = "GARCH", 1, 1, 1

    model = arch_model(
        scaled,
        mean="Constant",
        vol=volatility,
        p=p,
        o=o,
        q=q,
        dist=distribution,
        rescale=False,
    )

    fitted = model.fit(
        disp="off",
        show_warning=False
    )

    conditional_volatility = pd.Series(
        fitted.conditional_volatility,
        index=values.index,
        name="Conditional volatility (%)",
    )

    forecast = fitted.forecast(
        horizon=int(horizon),
        reindex=False
    )

    variance = forecast.variance.iloc[-1]
    forecast_volatility = np.sqrt(
        variance.clip(lower=0.0)
    )

    forecast_frame = pd.DataFrame(
        {
            "Forecast period": [
                f"Period {i}"
                for i in range(1, int(horizon) + 1)
            ],
            "Forecast volatility (%)": (
                forecast_volatility.to_numpy(dtype=float)
            ),
        }
    )

    return (
        fitted,
        conditional_volatility,
        forecast_frame
    )


def fit_var_model(
    data: pd.DataFrame,
    max_lags: int = 4
):
    """
    Select VAR lag order by AIC and fit a VAR model.

    Returns:
        fitted_result,
        lag_selection_result,
        selected_lag
    """

    clean = (
        data.apply(pd.to_numeric, errors="coerce")
        .replace([np.inf, -np.inf], np.nan)
        .dropna()
    )

    if clean.shape[1] < 2:
        raise ValueError(
            "VAR requires at least two variables."
        )

    if clean.shape[0] < 25:
        raise ValueError(
            "VAR requires at least 25 complete observations."
        )

    if clean.shape[1] > 3:
        raise ValueError(
            "For this monthly dataset, select no more than three stocks."
        )

    # Keep lag count conservative relative to the small monthly sample.
    safe_max = min(
        int(max_lags),
        4,
        max(1, (len(clean) - 5) // (clean.shape[1] + 1))
    )

    model = VAR(clean)

    lag_selection = model.select_order(
        maxlags=safe_max
    )

    selected_lag = lag_selection.selected_orders.get("aic")

    if selected_lag is None or int(selected_lag) < 1:
        selected_lag = 1

    selected_lag = min(
        int(selected_lag),
        safe_max
    )

    fitted = model.fit(selected_lag)

    return (
        fitted,
        lag_selection,
        selected_lag
    )


def johansen_rank_test(
    levels: pd.DataFrame,
    k_ar_diff: int = 1,
    significance: str = "5%",
):
    """Perform Johansen trace cointegration-rank test."""

    clean = (
        levels.apply(pd.to_numeric, errors="coerce")
        .replace([np.inf, -np.inf], np.nan)
        .dropna()
    )

    if clean.shape[1] < 2:
        raise ValueError(
            "Johansen testing requires at least two variables."
        )

    if clean.shape[0] < 30:
        raise ValueError(
            "At least 30 complete observations are recommended."
        )

    if significance not in {"10%", "5%", "1%"}:
        raise ValueError(
            "Significance must be 10%, 5%, or 1%."
        )

    return select_coint_rank(
        clean,
        det_order=0,
        k_ar_diff=int(k_ar_diff),
        method="trace",
        signif=significance,
    )


def fit_vecm_model(
    levels: pd.DataFrame,
    cointegration_rank: int,
    k_ar_diff: int = 1,
):
    """
    Fit a VECM to level variables after the user checks
    I(1) suitability.
    """

    clean = (
        levels.apply(pd.to_numeric, errors="coerce")
        .replace([np.inf, -np.inf], np.nan)
        .dropna()
    )

    n_variables = clean.shape[1]

    if not 1 <= int(cointegration_rank) < n_variables:
        raise ValueError(
            "VECM rank must be at least 1 and less than "
            "the number of variables."
        )

    if clean.shape[0] < 30:
        raise ValueError(
            "At least 30 complete observations are recommended for VECM."
        )

    model = VECM(
        clean,
        k_ar_diff=int(k_ar_diff),
        coint_rank=int(cointegration_rank),
        deterministic="ci",
    )

    return model.fit()