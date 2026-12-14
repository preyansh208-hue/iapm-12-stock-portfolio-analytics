"""Advanced Financial Models: stationarity, GARCH, VAR, Granger and VECM."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
import yfinance as yf
from statsmodels.tsa.stattools import adfuller

from modules.advanced_models import (
    fit_garch_model,
    fit_var_model,
    fit_vecm_model,
    johansen_rank_test,
    stationarity_tests,
)


ROOT_DIR = Path(__file__).resolve().parents[1]
DATA_FILE = ROOT_DIR / "data" / "12 Stocks data.xlsx"

# These labels match the column names in the project's monthly-return workbook.
STOCK_TICKERS = {
    "TCS": "TCS.NS",
    "RIL": "RELIANCE.NS",
    "ITC": "ITC.NS",
    "L& T": "LT.NS",
    "Polycab": "POLYCAB.NS",
    "Indian Hotels": "INDHOTEL.NS",
    "Dixon Tech": "DIXON.NS",
    "Astral Ltd": "ASTRAL.NS",
    "Cera Sanitaryware": "CERA.NS",
    "TD Power": "TDPOWERSYS.NS",
    "BirlaSoft": "BSOFT.NS",
    "Greenlam": "GREENLAM.NS",
}


# ---------------------------------------------------------------------
# DATA LOADING
# ---------------------------------------------------------------------

@st.cache_data(show_spinner=False)
def load_monthly_returns() -> pd.DataFrame:
    """Load the project's 12-stock monthly-return workbook."""

    if not DATA_FILE.exists():
        raise FileNotFoundError(
            f"Could not find {DATA_FILE}. "
            "Check that '12 Stocks data.xlsx' is in the data folder."
        )

    raw = pd.read_excel(
        DATA_FILE,
        sheet_name=0
    )

    if raw.empty or raw.shape[1] < 3:
        raise ValueError(
            "The monthly stock workbook does not contain the expected data."
        )

    date_col = raw.columns[0]

    raw = raw.rename(
        columns={date_col: "Date"}
    )

    raw["Date"] = pd.to_datetime(
        raw["Date"],
        errors="coerce"
    )

    raw = (
        raw.dropna(subset=["Date"])
        .sort_values("Date")
        .set_index("Date")
    )

    raw = raw.apply(
        pd.to_numeric,
        errors="coerce"
    )

    raw = raw.replace(
        [np.inf, -np.inf],
        np.nan
    )

    raw = raw.dropna(
        axis=1,
        how="all"
    )

    raw = raw.loc[
        :,
        ~raw.columns.astype(str).str.contains(
            "unnamed",
            case=False
        )
    ]

    raw = raw[
        ~raw.index.duplicated(keep="first")
    ]

    raw = raw.dropna(
        how="all"
    )

    # Standardize whitespace in stock column labels.
    raw.columns = [
        str(column).strip()
        for column in raw.columns
    ]

    return raw


# ---------------------------------------------------------------------
# WEALTH INDEX
# ---------------------------------------------------------------------

def wealth_index(
    returns: pd.Series,
    base: float = 100.0
) -> pd.Series:
    """Reconstruct a base-100 wealth index from periodic simple returns."""

    values = pd.to_numeric(
        returns,
        errors="coerce"
    ).dropna()

    if values.empty:
        raise ValueError(
            "No valid returns are available to reconstruct the wealth index."
        )

    if (values <= -1).any():
        raise ValueError(
            "Returns at or below -100% cannot be compounded."
        )

    return (
        (1.0 + values).cumprod()
        * base
    )


# ---------------------------------------------------------------------
# STATIONARITY INTERPRETATION
# ---------------------------------------------------------------------

def interpretation_stationarity(
    adf_p: float,
    kpss_p: float
) -> str:
    """Explain joint ADF and KPSS evidence at 5% significance."""

    adf_stationary = adf_p < 0.05
    kpss_stationary = kpss_p >= 0.05

    if adf_stationary and kpss_stationary:
        return (
            "Both tests support stationarity at the 5% level."
        )

    if not adf_stationary and not kpss_stationary:
        return (
            "Both tests indicate non-stationarity at the 5% level. "
            "Consider differencing or transforming the series."
        )

    if adf_stationary and not kpss_stationary:
        return (
            "The tests disagree: ADF rejects a unit root, while KPSS "
            "rejects level stationarity. Check for breaks, trend, "
            "or model sensitivity."
        )

    return (
        "The tests disagree: ADF does not reject a unit root, while "
        "KPSS does not reject stationarity. More observations and "
        "alternative specifications may help."
    )


# ---------------------------------------------------------------------
# GENERAL CHART FUNCTION
# ---------------------------------------------------------------------

def plot_series(
    series: pd.Series,
    title: str,
    y_label: str
):
    fig, ax = plt.subplots(
        figsize=(11, 4)
    )

    ax.plot(
        series.index,
        series.values,
        linewidth=1.8
    )

    ax.set_title(title)
    ax.set_xlabel("Date")
    ax.set_ylabel(y_label)
    ax.grid(alpha=0.25)

    fig.tight_layout()

    st.pyplot(
        fig,
        use_container_width=True
    )

    plt.close(fig)


# ---------------------------------------------------------------------
# STATIONARITY RESULT DISPLAY
# ---------------------------------------------------------------------

def display_stationarity_result(
    series: pd.Series,
    label: str
):
    result = stationarity_tests(series)

    adf = result["adf"]
    kpss_result = result["kpss"]

    st.markdown(
        f"**{label} — test results**"
    )

    test_table = pd.DataFrame(
        [
            {
                "Test": "ADF",
                "Test statistic": adf["statistic"],
                "p-value": adf["p_value"],
                "Lags": adf["lags"],
                "Observations": adf["nobs"],
                "Null hypothesis": "Unit root / non-stationarity",
            },
            {
                "Test": "KPSS",
                "Test statistic": kpss_result["statistic"],
                "p-value": kpss_result["p_value"],
                "Lags": kpss_result["lags"],
                "Observations": result["observations"],
                "Null hypothesis": "Level stationarity",
            },
        ]
    )

    st.dataframe(
        test_table,
        use_container_width=True,
        hide_index=True
    )

    critical = pd.DataFrame(
        {
            "Significance": ["1%", "5%", "10%"],
            "ADF critical value": [
                adf["critical_values"].get("1%"),
                adf["critical_values"].get("5%"),
                adf["critical_values"].get("10%"),
            ],
            "KPSS critical value": [
                kpss_result["critical_values"].get("1%"),
                kpss_result["critical_values"].get("5%"),
                kpss_result["critical_values"].get("10%"),
            ],
        }
    )

    with st.expander("View critical values"):
        st.dataframe(
            critical,
            use_container_width=True,
            hide_index=True
        )

    message = interpretation_stationarity(
        adf["p_value"],
        kpss_result["p_value"]
    )

    st.info(message)

    return result


# ---------------------------------------------------------------------
# DOWNLOAD DAILY RETURNS FROM YAHOO FINANCE
# ---------------------------------------------------------------------

def download_daily_returns(
    stock_name: str,
    start_date,
    end_date
) -> pd.Series:

    ticker = STOCK_TICKERS.get(stock_name)

    if not ticker:
        raise ValueError(
            f"No Yahoo Finance ticker is mapped for {stock_name}."
        )

    # yfinance end date is exclusive, so add one day.
    end_exclusive = (
        pd.Timestamp(end_date)
        + pd.Timedelta(days=1)
    )

    data = yf.download(
        ticker,
        start=pd.Timestamp(start_date).strftime("%Y-%m-%d"),
        end=end_exclusive.strftime("%Y-%m-%d"),
        auto_adjust=True,
        progress=False,
        threads=False,
    )

    if data.empty:
        raise ValueError(
            "Yahoo Finance returned no prices for the selected dates."
        )

    close = data["Close"]

    if isinstance(close, pd.DataFrame):
        close = close.iloc[:, 0]

    returns = close.pct_change().dropna()

    returns.name = stock_name

    if len(returns) < 40:
        raise ValueError(
            "Fewer than 40 daily return observations were downloaded. "
            "Select a wider date range."
        )

    return returns


# ---------------------------------------------------------------------
# VAR DIAGNOSTIC CHARTS
# ---------------------------------------------------------------------

def create_var_diagnostics(
    var_result,
    variable_names
):
    """Create impulse-response and forecast-error variance charts."""

    figures = []

    try:
        irf = var_result.irf(10)

        fig = irf.plot(
            orth=False
        )

        fig.suptitle(
            "Impulse Response Functions (10 periods)",
            y=1.02
        )

        figures.append(
            ("irf", fig)
        )

    except Exception as exc:
        figures.append(
            ("irf_error", str(exc))
        )

    try:
        fevd = var_result.fevd(10)

        fig = fevd.plot()

        fig.suptitle(
            "Forecast Error Variance Decomposition (10 periods)",
            y=1.02
        )

        figures.append(
            ("fevd", fig)
        )

    except Exception as exc:
        figures.append(
            ("fevd_error", str(exc))
        )

    return figures


# ---------------------------------------------------------------------
# LOAD THE MONTHLY DATA
# ---------------------------------------------------------------------

try:
    monthly_returns = load_monthly_returns()

except Exception as exc:
    st.error(
        f"Unable to load monthly stock data: {exc}"
    )
    st.stop()


available_stocks = list(
    monthly_returns.columns
)

if len(available_stocks) < 2:
    st.error(
        "At least two stock columns are required in the monthly returns workbook."
    )
    st.stop()


# ---------------------------------------------------------------------
# PAGE HEADER
# ---------------------------------------------------------------------

st.title(
    "Advanced Financial Models"
)

st.caption(
    "Econometric tools for stationarity, volatility modelling, "
    "return dynamics, Granger causality and cointegration. "
    "Results are analytical estimates, not trading recommendations."
)


with st.expander(
    "Data and methodology notes",
    expanded=False
):

    st.markdown(
        "- Monthly returns are read from `data/12 Stocks data.xlsx` "
        "and are assumed to be stored as decimals (for example, 0.02 = 2%).\n"

        "- Wealth indices are reconstructed from those returns with a "
        "base value of 100; they are not vendor-provided historical share prices.\n"

        "- GARCH can use daily adjusted prices from Yahoo Finance or "
        "the project's monthly returns.\n"

        "- Monthly sample length is limited (approximately 59 observations "
        "in the supplied workbook), so VAR/VECM estimates should be "
        "treated as exploratory.\n"

        "- The app does not place real trades."
    )


# ---------------------------------------------------------------------
# CREATE FOUR DASHBOARD TABS
# ---------------------------------------------------------------------

(
    stationarity_tab,
    garch_tab,
    var_tab,
    vecm_tab
) = st.tabs(
    [
        "Stationarity Analysis",
        "GARCH Volatility",
        "VAR & Granger Causality",
        "Cointegration & VECM",
    ]
)


# =====================================================================
# TAB 1 — STATIONARITY ANALYSIS
# =====================================================================

with stationarity_tab:

    st.subheader(
        "Stationarity and Unit Root Analysis"
    )

    stock = st.selectbox(
        "Select stock",
        available_stocks,
        key="stationarity_stock"
    )

    returns = monthly_returns[stock].dropna()

    analysis_choice = st.radio(
        "Choose series to analyse",
        [
            "Monthly returns",
            "Reconstructed wealth index",
            "Log wealth index",
            "First difference of wealth index",
        ],
        horizontal=True,
        key="stationarity_series_choice"
    )

    try:

        wealth = wealth_index(returns)

        if analysis_choice == "Monthly returns":

            selected_series = returns
            y_label = "Return (decimal)"

        elif analysis_choice == "Reconstructed wealth index":

            selected_series = wealth
            y_label = "Index (base 100)"

        elif analysis_choice == "Log wealth index":

            selected_series = np.log(wealth)
            y_label = "Log wealth index"

        else:

            selected_series = wealth.diff().dropna()
            y_label = "Change in index points"

        plot_series(
            selected_series,
            f"{stock}: {analysis_choice}",
            y_label
        )

        display_stationarity_result(
            selected_series,
            analysis_choice
        )

    except Exception as exc:

        st.error(
            f"Stationarity analysis could not be completed: {exc}"
        )

    st.markdown(
        "**How to read the tests**"
    )

    st.write(
        "ADF has a unit-root null hypothesis, so a p-value below 0.05 "
        "is evidence against a unit root. KPSS has a stationarity null "
        "hypothesis, so a p-value above 0.05 means the test does not "
        "reject stationarity. Consider both tests together rather "
        "than relying on one result alone."
    )


# =====================================================================
# TAB 2 — GARCH VOLATILITY MODELLING
# =====================================================================

with garch_tab:

    st.subheader(
        "Conditional Volatility Modelling"
    )

    left, right = st.columns(2)

    with left:

        garch_stock = st.selectbox(
            "Select stock",
            available_stocks,
            key="garch_stock"
        )

        source = st.radio(
            "Return frequency / source",
            [
                "Daily Yahoo Finance data",
                "Monthly project data",
            ],
            key="garch_source"
        )

        if source == "Daily Yahoo Finance data":

            default_start = (
                pd.Timestamp.today().normalize()
                - pd.DateOffset(years=5)
            )

            start_date = st.date_input(
                "Start date",
                value=default_start.date(),
                key="garch_start"
            )

            end_date = st.date_input(
                "End date",
                value=pd.Timestamp.today().date(),
                key="garch_end"
            )

        else:

            start_date = None
            end_date = None

    with right:

        model_type = st.selectbox(
            "Volatility model",
            [
                "GARCH",
                "EGARCH",
                "GJR-GARCH",
            ],
            key="garch_model"
        )

        distribution = st.selectbox(
            "Error distribution",
            [
                "t",
                "normal",
            ],
            key="garch_distribution"
        )

        horizon = st.slider(
            "Forecast horizon (periods)",
            min_value=1,
            max_value=30,
            value=5,
            key="garch_horizon"
        )


    run_garch = st.button(
        "Estimate GARCH model",
        type="primary",
        key="run_garch"
    )


    if run_garch:

        try:

            with st.spinner(
                "Estimating volatility model..."
            ):

                if source == "Daily Yahoo Finance data":

                    if start_date >= end_date:
                        raise ValueError(
                            "Start date must be earlier than end date."
                        )

                    garch_returns = download_daily_returns(
                        garch_stock,
                        start_date,
                        end_date
                    )

                    frequency_label = "daily"

                else:

                    garch_returns = (
                        monthly_returns[garch_stock].dropna()
                    )

                    frequency_label = "monthly"


                fitted, conditional_volatility, forecast_frame = (
                    fit_garch_model(
                        garch_returns,
                        model_type=model_type,
                        distribution=distribution,
                        horizon=horizon,
                    )
                )


            st.success(
                f"{model_type} model estimated using "
                f"{len(garch_returns)} {frequency_label} observations."
            )


            metrics = st.columns(3)

            metrics[0].metric(
                "Observations",
                f"{len(garch_returns):,}"
            )

            metrics[1].metric(
                "AIC",
                f"{fitted.aic:,.2f}"
            )

            metrics[2].metric(
                "BIC",
                f"{fitted.bic:,.2f}"
            )


            # Conditional volatility chart.
            fig, ax = plt.subplots(
                figsize=(11, 4)
            )

            ax.plot(
                conditional_volatility.index,
                conditional_volatility.values,
                linewidth=1.6
            )

            ax.set_title(
                f"{garch_stock}: estimated conditional volatility"
            )

            ax.set_ylabel(
                "Volatility (% per period)"
            )

            ax.set_xlabel(
                "Date"
            )

            ax.grid(alpha=0.25)

            fig.tight_layout()

            st.pyplot(
                fig,
                use_container_width=True
            )

            plt.close(fig)


            # Volatility forecast table.
            st.markdown(
                "**Volatility forecast**"
            )

            st.dataframe(
                forecast_frame,
                use_container_width=True,
                hide_index=True
            )


            # Dynamic interpretation.
            average_forecast = (
                forecast_frame[
                    "Forecast volatility (%)"
                ].mean()
            )

            last_volatility = float(
                conditional_volatility.iloc[-1]
            )


            if average_forecast > last_volatility:

                st.info(
                    f"The model's average forecast volatility "
                    f"({average_forecast:.3f}%) is above the latest "
                    f"estimated volatility ({last_volatility:.3f}%). "
                    "This points to a higher model-implied risk "
                    "environment over the selected horizon."
                )

            else:

                st.info(
                    f"The model's average forecast volatility "
                    f"({average_forecast:.3f}%) is below or close to "
                    f"the latest estimated volatility "
                    f"({last_volatility:.3f}%). This points to stable "
                    "or easing model-implied volatility, subject to "
                    "estimation uncertainty."
                )


            # Model parameters.
            with st.expander(
                "Model parameters"
            ):

                parameter_table = pd.DataFrame(
                    {
                        "Parameter": fitted.params.index,
                        "Estimate": fitted.params.values,
                    }
                )

                st.dataframe(
                    parameter_table,
                    use_container_width=True,
                    hide_index=True
                )


            # Full model summary.
            with st.expander(
                "Full model summary"
            ):

                st.text(
                    str(fitted.summary())
                )


            # Sample-size warning.
            if (
                frequency_label == "monthly"
                and len(garch_returns) < 100
            ):

                st.warning(
                    "The monthly sample is short for reliable GARCH "
                    "inference. Use daily data for a more informative "
                    "volatility estimate where available."
                )

            elif (
                frequency_label == "daily"
                and len(garch_returns) < 500
            ):

                st.warning(
                    "The daily sample is relatively small; interpret "
                    "coefficients and forecasts cautiously."
                )


        except Exception as exc:

            st.error(
                f"GARCH estimation failed: {exc}"
            )

    else:

        st.info(
            "Choose the stock, data frequency and model settings, "
            "then click **Estimate GARCH model**."
        )


# =====================================================================
# TAB 3 — VAR AND GRANGER CAUSALITY
# =====================================================================

with var_tab:

    st.subheader(
        "Multivariate Return Dynamics"
    )

    selected_var_stocks = st.multiselect(
        "Select two or three stocks",
        options=available_stocks,
        default=available_stocks[
            :min(3, len(available_stocks))
        ],
        max_selections=3,
        key="var_stocks"
    )

    max_lags = st.slider(
        "Maximum lag considered",
        min_value=1,
        max_value=4,
        value=2,
        key="var_max_lags"
    )


    if len(selected_var_stocks) < 2:

        st.warning(
            "Select at least two stocks to run a VAR model."
        )

    else:

        var_data = (
            monthly_returns[selected_var_stocks]
            .dropna()
        )

        st.caption(
            "Complete monthly observations available for the "
            f"selected stocks: {len(var_data)}"
        )


        run_var = st.button(
            "Run VAR and Granger analysis",
            type="primary",
            key="run_var"
        )


        if run_var:

            try:

                with st.spinner(
                    "Selecting lag order and estimating VAR..."
                ):

                    (
                        var_result,
                        lag_selection,
                        selected_lag
                    ) = fit_var_model(
                        var_data,
                        max_lags=max_lags
                    )


                st.success(
                    f"VAR({selected_lag}) estimated using "
                    f"{len(var_data)} complete observations."
                )


                # Lag-order selection table.
                lag_table = pd.DataFrame(
                    {
                        "Information criterion": [
                            "AIC",
                            "BIC",
                            "FPE",
                            "HQIC",
                        ],

                        "Suggested lag": [
                            lag_selection.selected_orders.get("aic"),
                            lag_selection.selected_orders.get("bic"),
                            lag_selection.selected_orders.get("fpe"),
                            lag_selection.selected_orders.get("hqic"),
                        ],
                    }
                )

                st.markdown(
                    "**Lag-order selection**"
                )

                st.dataframe(
                    lag_table,
                    use_container_width=True,
                    hide_index=True
                )

                st.caption(
                    f"The model uses lag {selected_lag}, selected by "
                    "AIC (with a minimum of one lag for estimation)."
                )


                # IMPORTANT FIX:
                # VARSummary does not have an as_text() method.
                # Convert the summary object to a string instead.
                with st.expander(
                    "Full VAR model summary",
                    expanded=True
                ):

                    st.text(
                        str(var_result.summary())
                    )


                # VAR stability check.
                try:

                    stable = bool(
                        var_result.is_stable(
                            verbose=False
                        )
                    )

                    if stable:

                        st.success(
                            "VAR stability check passed: all "
                            "companion-matrix roots are inside "
                            "the unit circle."
                        )

                    else:

                        st.warning(
                            "VAR stability check did not pass. "
                            "Treat impulse responses and forecasts "
                            "with caution."
                        )

                except Exception as stability_exc:

                    st.warning(
                        "VAR stability check was unavailable: "
                        f"{stability_exc}"
                    )


                # Pairwise Granger causality tests.
                st.markdown(
                    "**Pairwise Granger causality tests**"
                )

                granger_rows = []

                for cause in selected_var_stocks:

                    for effect in selected_var_stocks:

                        if cause == effect:
                            continue

                        try:

                            test = var_result.test_causality(
                                caused=effect,
                                causing=[cause],
                                kind="f"
                            )

                            p_value = float(
                                test.pvalue
                            )

                            granger_rows.append(
                                {
                                    "Cause variable": cause,
                                    "Effect variable": effect,
                                    "F statistic": float(
                                        test.test_statistic
                                    ),
                                    "p-value": p_value,

                                    "Conclusion (5%)": (
                                        f"Evidence of Granger causality: "
                                        f"{cause} helps predict {effect}."
                                        if p_value < 0.05
                                        else (
                                            f"No significant Granger-causality "
                                            f"evidence from {cause} to {effect}."
                                        )
                                    ),
                                }
                            )

                        except Exception as test_exc:

                            granger_rows.append(
                                {
                                    "Cause variable": cause,
                                    "Effect variable": effect,
                                    "F statistic": np.nan,
                                    "p-value": np.nan,
                                    "Conclusion (5%)": (
                                        f"Test unavailable: {test_exc}"
                                    ),
                                }
                            )


                granger_table = pd.DataFrame(
                    granger_rows
                )

                st.dataframe(
                    granger_table,
                    use_container_width=True,
                    hide_index=True
                )


                # Interpretation of significant relationships.
                significant_pairs = granger_table.loc[
                    pd.to_numeric(
                        granger_table["p-value"],
                        errors="coerce"
                    ) < 0.05
                ]


                if significant_pairs.empty:

                    st.info(
                        "No tested direction has a p-value below 0.05. "
                        "This is not proof that predictive relationships "
                        "do not exist."
                    )

                else:

                    pairs = [
                        (
                            f"{r['Cause variable']} → "
                            f"{r['Effect variable']}"
                        )
                        for _, r in significant_pairs.iterrows()
                    ]

                    st.info(
                        "Significant predictive directions at 5%: "
                        + "; ".join(pairs)
                        + ". Granger causality is predictive, "
                        "not proof of economic causation."
                    )


                # Impulse responses and variance decomposition.
                with st.expander(
                    "Impulse responses and variance decomposition"
                ):

                    for kind, result in create_var_diagnostics(
                        var_result,
                        selected_var_stocks
                    ):

                        if kind in {"irf", "fevd"}:

                            st.pyplot(
                                result,
                                use_container_width=True
                            )

                            plt.close(result)

                        else:

                            st.warning(
                                f"{kind.upper()} chart could not be created: "
                                f"{result}"
                            )


                st.caption(
                    "Interpretation: VAR coefficients describe lagged "
                    "relationships among the selected returns. Granger "
                    "tests ask whether lags of one return series improve "
                    "prediction of another; they do not establish "
                    "structural causation."
                )


            except Exception as exc:

                st.error(
                    f"VAR analysis failed: {exc}"
                )


# =====================================================================
# TAB 4 — COINTEGRATION AND VECM
# =====================================================================

with vecm_tab:

    st.subheader(
        "Long-run Relationships: Johansen Test and VECM"
    )

    selected_vecm_stocks = st.multiselect(
        "Select two or three stocks",
        options=available_stocks,
        default=available_stocks[
            :min(2, len(available_stocks))
        ],
        max_selections=3,
        key="vecm_stocks"
    )


    col_a, col_b = st.columns(2)

    with col_a:

        k_ar_diff = st.selectbox(
            "Lagged differences",
            [1, 2, 3],
            index=0,
            key="vecm_lags"
        )

    with col_b:

        significance = st.selectbox(
            "Johansen significance level",
            ["10%", "5%", "1%"],
            index=1,
            key="vecm_significance"
        )


    exploratory_override = st.checkbox(
        "Allow exploratory Johansen/VECM analysis even when "
        "the I(1) pre-check is not satisfied",
        value=False,
        key="vecm_override"
    )


    st.warning(
        "VECM is generally appropriate when each level series is I(1) "
        "and the variables are cointegrated. The reconstructed wealth "
        "indices below are built from the supplied monthly returns, "
        "not actual historical market-price series."
    )


    if len(selected_vecm_stocks) < 2:

        st.warning(
            "Select at least two stocks to run cointegration analysis."
        )

    else:

        vecm_returns = (
            monthly_returns[selected_vecm_stocks]
            .dropna()
        )

        try:

            # Reconstruct wealth indices.
            wealth_levels = pd.DataFrame(
                {
                    stock_name: wealth_index(
                        vecm_returns[stock_name]
                    )
                    for stock_name in selected_vecm_stocks
                }
            ).dropna()


            log_levels = np.log(
                wealth_levels
            )

            st.caption(
                f"Complete monthly observations: {len(log_levels)}"
            )


            # Plot reconstructed log wealth indices.
            st.markdown(
                "**Reconstructed log wealth indices**"
            )

            fig, ax = plt.subplots(
                figsize=(11, 4)
            )

            for column in log_levels.columns:

                ax.plot(
                    log_levels.index,
                    log_levels[column],
                    label=column,
                    linewidth=1.6
                )

            ax.set_title(
                "Log wealth indices (base 100 before taking logs)"
            )

            ax.set_xlabel(
                "Date"
            )

            ax.set_ylabel(
                "Log index"
            )

            ax.legend(
                ncol=3
            )

            ax.grid(
                alpha=0.25
            )

            fig.tight_layout()

            st.pyplot(
                fig,
                use_container_width=True
            )

            plt.close(fig)


            # I(1) pre-check using ADF.
            st.markdown(
                "**I(1) pre-check using ADF**"
            )

            precheck_rows = []

            all_i1 = True

            for stock_name in selected_vecm_stocks:

                level_p = float(
                    adfuller(
                        log_levels[stock_name],
                        regression="c",
                        autolag="AIC"
                    )[1]
                )

                diff_p = float(
                    adfuller(
                        log_levels[stock_name].diff().dropna(),
                        regression="c",
                        autolag="AIC"
                    )[1]
                )

                is_i1 = (
                    level_p >= 0.05
                    and diff_p < 0.05
                )

                all_i1 = (
                    all_i1 and is_i1
                )

                precheck_rows.append(
                    {
                        "Stock": stock_name,
                        "ADF p-value: level": level_p,
                        "ADF p-value: first difference": diff_p,
                        "Indicative classification": (
                            "I(1)"
                            if is_i1
                            else "I(1) not established"
                        ),
                    }
                )


            precheck_table = pd.DataFrame(
                precheck_rows
            )

            st.dataframe(
                precheck_table,
                use_container_width=True,
                hide_index=True
            )


            if not all_i1 and not exploratory_override:

                st.warning(
                    "At least one series did not meet the simple I(1) "
                    "pre-check. Johansen/VECM estimation is paused. "
                    "You can inspect the test results or select the "
                    "exploratory override, but doing so does not make "
                    "the model specification valid."
                )

            else:

                if not all_i1 and exploratory_override:

                    st.warning(
                        "Exploratory override is enabled. Interpret "
                        "Johansen/VECM results with additional caution."
                    )


                run_johansen = st.button(
                    "Run Johansen cointegration test",
                    type="primary",
                    key="run_johansen"
                )


                if run_johansen:

                    with st.spinner(
                        "Running Johansen trace test..."
                    ):

                        johansen_result = johansen_rank_test(
                            log_levels,
                            k_ar_diff=k_ar_diff,
                            significance=significance
                        )


                    rank = int(
                        johansen_result.rank
                    )

                    st.metric(
                        "Estimated cointegration rank",
                        rank
                    )


                    trace_stats = np.asarray(
                        johansen_result.test_stats,
                        dtype=float
                    )

                    critical_values = np.asarray(
                        johansen_result.crit_vals,
                        dtype=float
                    )


                    rank_rows = []

                    for i, statistic in enumerate(trace_stats):

                        cv = critical_values[i]

                        rank_rows.append(
                            {
                                "Null hypothesis": (
                                    f"Cointegration rank ≤ {i}"
                                ),

                                "Trace statistic": float(
                                    statistic
                                ),

                                f"Critical value ({significance})": float(
                                    cv
                                ),

                                "Decision": (
                                    "Reject null"
                                    if statistic > cv
                                    else "Do not reject null"
                                ),
                            }
                        )


                    rank_table = pd.DataFrame(
                        rank_rows
                    )

                    st.dataframe(
                        rank_table,
                        use_container_width=True,
                        hide_index=True
                    )


                    if rank == 0:

                        st.info(
                            "The test does not identify a cointegrating "
                            "relationship at the selected significance "
                            "level. A standard error-correction VECM "
                            "is not estimated."
                        )


                    elif rank >= len(selected_vecm_stocks):

                        st.info(
                            "The estimated rank is full rank. A conventional "
                            "reduced-rank VECM is not estimated; re-check "
                            "integration properties and specification."
                        )


                    else:

                        st.success(
                            f"The estimated rank is {rank}. A VECM "
                            f"with cointegration rank {rank} can be estimated."
                        )


                        try:

                            vecm_result = fit_vecm_model(
                                log_levels,
                                cointegration_rank=rank,
                                k_ar_diff=k_ar_diff
                            )


                            # IMPORTANT:
                            # Display the VECM summary as a string.
                            with st.expander(
                                "VECM model summary",
                                expanded=True
                            ):

                                st.text(
                                    str(vecm_result.summary())
                                )


                            # Adjustment coefficients.
                            st.markdown(
                                "**Adjustment coefficients (alpha)**"
                            )

                            alpha_table = pd.DataFrame(
                                vecm_result.alpha,
                                index=selected_vecm_stocks,
                                columns=[
                                    f"Cointegrating relation {i+1}"
                                    for i in range(rank)
                                ]
                            )

                            st.dataframe(
                                alpha_table,
                                use_container_width=True
                            )


                            # Cointegrating vectors.
                            st.markdown(
                                "**Cointegrating vectors (beta)**"
                            )

                            beta_table = pd.DataFrame(
                                vecm_result.beta,
                                index=selected_vecm_stocks,
                                columns=[
                                    f"Cointegrating relation {i+1}"
                                    for i in range(rank)
                                ]
                            )

                            st.dataframe(
                                beta_table,
                                use_container_width=True
                            )


                            st.info(
                                "Alpha coefficients describe how each "
                                "variable adjusts to deviations from "
                                "the estimated long-run relationships. "
                                "Beta coefficients define the estimated "
                                "cointegrating combinations; their scale "
                                "and signs depend on normalization."
                            )


                        except Exception as vecm_exc:

                            st.error(
                                "VECM estimation failed after the rank test: "
                                f"{vecm_exc}"
                            )


        except Exception as exc:

            st.error(
                f"Cointegration analysis could not be completed: {exc}"
            )


# ---------------------------------------------------------------------
# FINAL PAGE NOTE
# ---------------------------------------------------------------------

st.divider()

st.caption(
    "Model outputs are sensitive to sample period, lag choices, "
    "data quality and model assumptions. Use them for academic "
    "analysis and validation rather than as stand-alone investment decisions."
)