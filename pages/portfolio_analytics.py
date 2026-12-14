
import io
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import seaborn as sns
import riskfolio as rp

from matplotlib.ticker import PercentFormatter
from scipy.stats import skew, kurtosis

from modules.portfolio_data import load_monthly_returns


# ============================================================
# 1. PAGE CONFIGURATION AND DATA LOADING
# ============================================================

sns.set_theme(style="whitegrid")

st.title("12-Stock Portfolio Analytics")

st.caption(
    "Portfolio Performance | Risk Measurement | "
    "Portfolio Optimisation"
)

st.markdown(
    "An integrated research dashboard for analysing "
    "the performance, risk and optimal allocation "
    "of your selected twelve stocks."
)


@st.cache_data(show_spinner="Loading portfolio dataset...")
def get_portfolio_data():
    return load_monthly_returns()


try:
    returns = get_portfolio_data()

except Exception as error:
    st.error(f"Unable to load portfolio data: {error}")
    st.stop()


if returns.empty:
    st.error("The portfolio dataset is empty.")
    st.stop()


# ============================================================
# 2. GENERAL PORTFOLIO INFORMATION
# ============================================================

num_stocks = returns.shape[1]
num_observations = returns.shape[0]

start_date = returns.index.min()
end_date = returns.index.max()

st.divider()

col1, col2, col3, col4 = st.columns(4)

with col1:
    st.metric("Stocks Analysed", num_stocks)

with col2:
    st.metric("Monthly Observations", num_observations)

with col3:
    st.metric("Start Date", start_date.strftime("%b %Y"))

with col4:
    st.metric("End Date", end_date.strftime("%b %Y"))

st.caption(
    "All return and risk calculations use monthly decimal returns. "
    "The source dataset has not been multiplied by 100. "
    "Portfolio return and risk estimates are monthly, not annualised."
)

# ============================================================
# 3. COMMON CALCULATIONS
# ============================================================

# Descriptive statistics

mean_returns = returns.mean()
std_returns = returns.std()
variance_returns = returns.var()

skewness = returns.apply(
    lambda x: skew(x, bias=False)
)

excess_kurtosis = returns.apply(
    lambda x: kurtosis(x, fisher=True, bias=False)
)

descriptive_stats = pd.DataFrame({
    "Mean Monthly Return (%)": mean_returns * 100,
    "Monthly Std Dev (%)": std_returns * 100,
    "Variance": variance_returns,
    "Skewness": skewness,
    "Excess Kurtosis": excess_kurtosis,
    "Best Month (%)": returns.max() * 100,
    "Worst Month (%)": returns.min() * 100
})

# Cumulative returns

cumulative_returns = (1 + returns).cumprod() - 1

final_cumulative_returns = (
    cumulative_returns.iloc[-1].sort_values(ascending=False)
)

# Drawdown

wealth_index = (1 + returns).cumprod()

previous_peaks = wealth_index.cummax()

drawdowns = (
    wealth_index - previous_peaks
) / previous_peaks

max_drawdown = drawdowns.min().sort_values()

max_drawdown_dates = drawdowns.idxmin()

latest_drawdown = drawdowns.iloc[-1]

# Downside risk: same calculations as the original Colab notebook

alpha = 0.05

semi_deviation = returns.clip(upper=0).std()

historical_var = returns.quantile(alpha)

historical_cvar = returns.apply(
    lambda x: x[x <= x.quantile(alpha)].mean()
)

downside_risk = pd.DataFrame({
    "Semi-deviation (%)": semi_deviation * 100,
    "Historical VaR (95%)": historical_var * 100,
    "Historical CVaR (95%)": historical_cvar * 100
})

# Correlation

correlation_matrix = returns.corr(method="pearson")

# ============================================================
# 4. NAVIGATION TABS
# ============================================================

tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "Data & Statistics",
    "Performance Analysis",
    "Risk Analysis",
    "Portfolio Optimisation",
    "Export Results"
])


# ============================================================
# TAB 1 - DATA AND DESCRIPTIVE STATISTICS
# ============================================================

with tab1:

    st.header("Dataset Overview")

    st.write(
        "Review the quality, completeness and structure "
        "of the monthly returns dataset."
    )

    quality_data = pd.DataFrame({
        "Observations": returns.count(),
        "Missing Values": returns.isna().sum()
    })

    st.subheader("Data Quality Report")

    st.dataframe(
        quality_data,
        use_container_width=True
    )

    total_missing = int(returns.isna().sum().sum())
    duplicate_dates = int(returns.index.duplicated().sum())

    st.markdown(
        f"**Interpretation:** The dataset contains "
        f"{num_stocks} stocks and {num_observations} monthly "
        f"observations. It has {total_missing} missing values "
        f"and {duplicate_dates} duplicate dates. "
        "A complete dataset supports consistent comparison "
        "across the twelve stocks."
    )

    st.divider()

    with st.expander("View Complete Monthly Returns Dataset"):

        st.dataframe(
            returns.style.format("{:.2%}"),
            use_container_width=True,
            height=350
        )

    st.divider()

    st.header("Descriptive Statistics")

    st.write(
        "Statistical measures describing the central tendency, "
        "dispersion and distribution of monthly stock returns."
    )

    st.dataframe(
        descriptive_stats.round(4),
        use_container_width=True
    )

    highest_mean_stock = mean_returns.idxmax()
    lowest_mean_stock = mean_returns.idxmin()
    highest_risk_stock = std_returns.idxmax()
    lowest_risk_stock = std_returns.idxmin()

    highest_skew_stock = skewness.idxmax()
    lowest_skew_stock = skewness.idxmin()

    st.markdown(
        f"**Interpretation:** {highest_mean_stock} has the "
        f"highest average monthly return at "
        f"{mean_returns[highest_mean_stock] * 100:.2f}%, "
        f"whereas {lowest_mean_stock} has the lowest average "
        f"monthly return at "
        f"{mean_returns[lowest_mean_stock] * 100:.2f}%. "
        f"{highest_risk_stock} has the highest monthly "
        f"volatility ({std_returns[highest_risk_stock] * 100:.2f}%), "
        f"while {lowest_risk_stock} has the lowest "
        f"({std_returns[lowest_risk_stock] * 100:.2f}%)."
    )

    st.markdown(
        f"**Distribution interpretation:** "
        f"{highest_skew_stock} has the highest skewness "
        f"({skewness[highest_skew_stock]:.2f}), indicating "
        "the strongest positive asymmetry among the stocks. "
        f"{lowest_skew_stock} has the lowest skewness "
        f"({skewness[lowest_skew_stock]:.2f}), indicating "
        "the strongest negative asymmetry. Positive excess "
        "kurtosis indicates heavier tails relative to a normal "
        "distribution; negative excess kurtosis indicates "
        "lighter tails."
    )

    st.caption(
        "Variance is expressed in squared decimal-return units. "
        "Kurtosis is reported as excess kurtosis."
    )

    st.divider()

    st.subheader("Monthly Return Range")

    return_range = pd.DataFrame({
        "Minimum Return (%)": returns.min() * 100,
        "Maximum Return (%)": returns.max() * 100,
        "Mean Return (%)": returns.mean() * 100
    })

    st.dataframe(
        return_range.round(2),
        use_container_width=True
    )

    stock_best_single_month = returns.max().idxmax()
    stock_worst_single_month = returns.min().idxmin()

    st.markdown(
        f"**Interpretation:** The highest single-month return "
        f"was recorded by {stock_best_single_month} "
        f"({returns.max().max() * 100:.2f}%), while the lowest "
        f"single-month return was recorded by "
        f"{stock_worst_single_month} "
        f"({returns.min().min() * 100:.2f}%). "
        "These observations identify extreme monthly outcomes "
        "within the historical sample."
    )


# ============================================================
# TAB 2 - PERFORMANCE ANALYSIS
# ============================================================

with tab2:

    st.header("Cumulative Returns Analysis")

    st.write(
        "Cumulative returns measure the compounded performance "
        "of each stock over the complete observation period."
    )

    selected_stocks = st.multiselect(
        "Select stocks to compare",
        options=list(returns.columns),
        default=list(returns.columns),
        key="cumulative_stock_selector"
    )

    if selected_stocks:

        fig, ax = plt.subplots(figsize=(14, 6))

        for stock in selected_stocks:

            ax.plot(
                cumulative_returns.index,
                cumulative_returns[stock],
                label=stock,
                linewidth=1.7
            )

        ax.set_title("Cumulative Returns - Selected Stocks")
        ax.set_xlabel("Date")
        ax.set_ylabel("Cumulative Return (%)")

        ax.yaxis.set_major_formatter(
            PercentFormatter(xmax=1)
        )

        ax.xaxis.set_major_locator(
            mdates.AutoDateLocator()
        )

        ax.xaxis.set_major_formatter(
            mdates.DateFormatter("%b %Y")
        )

        ax.legend(
            loc="upper left",
            bbox_to_anchor=(1.01, 1),
            fontsize=8
        )

        ax.grid(alpha=0.25)

        fig.autofmt_xdate()
        fig.tight_layout()

        st.pyplot(fig, use_container_width=True)
        plt.close(fig)

        selected_final = final_cumulative_returns[
            selected_stocks
        ]

        st.markdown(
            f"**Interpretation:** Among the selected stocks, "
            f"{selected_final.idxmax()} recorded the highest "
            f"cumulative return of "
            f"{selected_final.max() * 100:.2f}%, whereas "
            f"{selected_final.idxmin()} recorded the lowest "
            f"cumulative return of "
            f"{selected_final.min() * 100:.2f}%. "
            "The calculation incorporates compounding across "
            "the monthly return observations."
        )

    else:

        st.warning("Select at least one stock.")

    st.divider()

    st.subheader("Final Cumulative Return Ranking")

    cumulative_ranking = (
        final_cumulative_returns * 100
    ).rename("Cumulative Return (%)").to_frame()

    cumulative_ranking.index.name = "Stock"

    st.dataframe(
        cumulative_ranking.style.format("{:.2f}%"),
        use_container_width=True
    )

    positive_cumulative = int(
        (final_cumulative_returns > 0).sum()
    )

    st.markdown(
        f"**Interpretation:** Out of {num_stocks} stocks, "
        f"{positive_cumulative} generated a positive cumulative "
        f"return over the observation period. The ranking "
        "compares historical compounded performance, not "
        "future expected returns."
    )

    st.divider()

    # --------------------------------------------------------
    # DRAWDOWN ANALYSIS
    # --------------------------------------------------------

    st.header("Drawdown Analysis")

    st.write(
        "Drawdown measures the decline in investment value "
        "from its previous historical peak."
    )

    worst_five_stocks = list(
        max_drawdown.nsmallest(5).index
    )

    selected_drawdown_stocks = st.multiselect(
        "Select stocks for drawdown comparison",
        options=list(returns.columns),
        default=worst_five_stocks,
        key="drawdown_stock_selector"
    )

    if selected_drawdown_stocks:

        fig, ax = plt.subplots(figsize=(14, 6))

        for stock in selected_drawdown_stocks:

            ax.plot(
                drawdowns.index,
                drawdowns[stock],
                label=stock,
                linewidth=1.5
            )

        ax.set_title("Historical Drawdown Comparison")
        ax.set_xlabel("Date")
        ax.set_ylabel("Drawdown (%)")

        ax.yaxis.set_major_formatter(
            PercentFormatter(xmax=1)
        )

        ax.xaxis.set_major_formatter(
            mdates.DateFormatter("%b %Y")
        )

        ax.legend(
            loc="upper left",
            bbox_to_anchor=(1.01, 1),
            fontsize=8
        )

        ax.grid(alpha=0.25)

        fig.autofmt_xdate()
        fig.tight_layout()

        st.pyplot(fig, use_container_width=True)
        plt.close(fig)

        selected_worst_stock = (
            drawdowns[selected_drawdown_stocks]
            .min()
            .idxmin()
        )

        st.markdown(
            f"**Interpretation:** Within the selected stocks, "
            f"{selected_worst_stock} experienced the deepest "
            f"peak-to-trough decline of "
            f"{drawdowns[selected_worst_stock].min() * 100:.2f}%. "
            "Deeper negative drawdowns indicate greater historical "
            "capital deterioration from a previous peak."
        )

    st.divider()

    drawdown_table = pd.DataFrame({
        "Maximum Drawdown (%)": max_drawdown * 100,
        "Date of Maximum Drawdown": max_drawdown_dates,
        "Latest Drawdown (%)": latest_drawdown * 100
    })

    drawdown_table.index.name = "Stock"

    st.subheader("Maximum Drawdown by Stock")

    st.dataframe(
        drawdown_table,
        use_container_width=True
    )

    worst_drawdown_stock = max_drawdown.idxmin()
    least_severe_stock = max_drawdown.idxmax()

    st.markdown(
        f"**Interpretation:** {worst_drawdown_stock} recorded "
        f"the most severe historical drawdown "
        f"({max_drawdown[worst_drawdown_stock] * 100:.2f}%). "
        f"{least_severe_stock} recorded the least severe "
        f"maximum drawdown "
        f"({max_drawdown[least_severe_stock] * 100:.2f}%). "
        "Maximum drawdown measures the worst observed peak-to-trough "
        "decline; it does not indicate how frequently such a loss "
        "will occur."
    )


# ============================================================
# TAB 3 - RISK ANALYSIS
# ============================================================

with tab3:

    # --------------------------------------------------------
    # DOWNSIDE RISK
    # --------------------------------------------------------

    st.header("Downside Risk Analysis")

    st.write(
        "Downside risk focuses on negative return outcomes "
        "rather than overall return variability."
    )

    st.markdown("**Confidence Level: 95%**")

    st.dataframe(
        downside_risk.round(3),
        use_container_width=True
    )

    highest_semi_stock = semi_deviation.idxmax()
    worst_var_stock = historical_var.idxmin()
    worst_cvar_stock = historical_cvar.idxmin()

    st.markdown(
        f"**Interpretation:** {highest_semi_stock} has the "
        f"highest semi-deviation under the calculation used "
        f"in the original notebook "
        f"({semi_deviation[highest_semi_stock] * 100:.2f}%). "
        f"{worst_var_stock} has the most negative historical "
        f"95% VaR ({historical_var[worst_var_stock] * 100:.2f}%), "
        f"while {worst_cvar_stock} has the most negative "
        f"CVaR ({historical_cvar[worst_cvar_stock] * 100:.2f}%)."
    )

    st.caption(
        "Methodology note: Semi-deviation reproduces the original "
        "Colab calculation: returns.clip(upper=0).std(). "
        "Historical VaR is the 5th percentile. CVaR is the average "
        "of observations at or below that percentile. These are "
        "monthly historical estimates."
    )

    st.warning(
        "The sample contains 59 monthly observations. A 5% tail "
        "therefore represents approximately three observations. "
        "Historical VaR and CVaR should be interpreted cautiously "
        "because the tail estimates are based on a small sample."
    )

    st.divider()

    # --------------------------------------------------------
    # CORRELATION ANALYSIS
    # --------------------------------------------------------

    st.header("Pearson Correlation Analysis")

    st.write(
        "The correlation matrix measures the direction and "
        "strength of linear relationships between stock returns."
    )

    fig, ax = plt.subplots(figsize=(13, 9))

    sns.heatmap(
        correlation_matrix,
        annot=True,
        cmap="coolwarm",
        fmt=".2f",
        vmin=-1,
        vmax=1,
        square=True,
        linewidths=0.5,
        ax=ax
    )

    ax.set_title("Pearson Correlation Matrix - 12 Stocks")

    fig.tight_layout()

    st.pyplot(fig, use_container_width=True)
    plt.close(fig)

    upper_triangle = correlation_matrix.where(
        np.triu(
            np.ones(correlation_matrix.shape),
            k=1
        ).astype(bool)
    )

    correlation_pairs = upper_triangle.stack()

    strongest_pair = correlation_pairs.idxmax()
    weakest_pair = correlation_pairs.idxmin()

    strongest_value = correlation_pairs.max()
    weakest_value = correlation_pairs.min()

    st.markdown(
        f"**Interpretation:** The strongest positive relationship "
        f"is between {strongest_pair[0]} and {strongest_pair[1]}, "
        f"with a Pearson correlation of {strongest_value:.2f}. "
        f"The weakest relationship is between {weakest_pair[0]} "
        f"and {weakest_pair[1]}, with a correlation of "
        f"{weakest_value:.2f}."
    )

    st.caption(
        "Higher positive correlation indicates that two stocks "
        "have historically moved more closely together. Lower "
        "or negative correlation may provide diversification "
        "benefits, although correlation alone does not guarantee "
        "portfolio risk reduction."
    )

    st.divider()

    # --------------------------------------------------------
    # BOXPLOT ANALYSIS
    # --------------------------------------------------------

    st.header("Monthly Return Distribution - Boxplot")

    st.write(
        "Boxplots compare the distribution, median, spread "
        "and potential extreme observations of stock returns."
    )

    variance_order = returns.var().sort_values(
        ascending=False
    ).index

    fig, ax = plt.subplots(figsize=(14, 7))

    sns.boxplot(
        data=returns[variance_order] * 100,
        orient="h",
        ax=ax
    )

    ax.set_title(
        "Monthly Stock Returns - Sorted by Variance"
    )

    ax.set_xlabel("Monthly Return (%)")
    ax.set_ylabel("Stock")

    fig.tight_layout()

    st.pyplot(fig, use_container_width=True)
    plt.close(fig)

    st.markdown(
        f"**Interpretation:** {variance_order[0]} has the highest "
        f"sample variance, while {variance_order[-1]} has the "
        f"lowest. Wider boxes indicate a larger interquartile "
        "range, reflecting greater variation in the middle "
        "50% of monthly returns. Points beyond the whiskers "
        "represent potential extreme observations."
    )


# ============================================================
# TAB 4 - PORTFOLIO OPTIMISATION
# ============================================================

with tab4:

    # --------------------------------------------------------
    # RANDOM PORTFOLIO SIMULATION
    # --------------------------------------------------------

    st.header("Random Portfolio Simulation")

    st.write(
        "The model generates 2,000 randomly weighted portfolios "
        "using non-negative stock weights that sum to 100%."
    )

    @st.cache_data(show_spinner=False)
    def simulate_portfolios(data, num_portfolios=2000):

        rng = np.random.RandomState(42)

        num_assets = data.shape[1]

        weights = rng.random_sample(
            (num_portfolios, num_assets)
        )

        weights = weights / weights.sum(axis=1)[:, None]

        mean_vector = data.mean().to_numpy()
        covariance = data.cov().to_numpy()

        portfolio_returns = weights @ mean_vector

        portfolio_variances = np.einsum(
            "ij,jk,ik->i",
            weights,
            covariance,
            weights
        )

        portfolio_risks = np.sqrt(
            np.maximum(portfolio_variances, 0)
        )

        return_risk_ratio = np.divide(
            portfolio_returns,
            portfolio_risks,
            out=np.full(num_portfolios, np.nan),
            where=portfolio_risks > 0
        )

        results = pd.DataFrame({
            "Monthly Risk (Std Dev)": portfolio_risks,
            "Monthly Expected Return": portfolio_returns,
            "Return/Risk Ratio (Rf=0)": return_risk_ratio
        })

        weights_df = pd.DataFrame(
            weights,
            columns=data.columns
        )

        results.index = [
            f"Portfolio {i + 1}"
            for i in range(num_portfolios)
        ]

        weights_df.index = results.index

        return results, weights_df


    random_results, random_weights_df = (
        simulate_portfolios(returns, 2000)
    )

    best_random_index = int(
        np.nanargmax(
            random_results[
                "Return/Risk Ratio (Rf=0)"
            ].to_numpy()
        )
    )

    best_random_portfolio = random_results.iloc[
        best_random_index
    ]

    optimal_weights_random = random_weights_df.iloc[
        best_random_index
    ]

    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric(
            "Random Portfolios",
            "2,000"
        )

    with col2:
        st.metric(
            "Expected Monthly Return",
            f"{best_random_portfolio['Monthly Expected Return'] * 100:.2f}%"
        )

    with col3:
        st.metric(
            "Monthly Risk",
            f"{best_random_portfolio['Monthly Risk (Std Dev)'] * 100:.2f}%"
        )

    st.subheader("Top 10 Random Portfolios")

    st.dataframe(
        random_results.sort_values(
            "Return/Risk Ratio (Rf=0)",
            ascending=False
        ).head(10).style.format({
            "Monthly Risk (Std Dev)": "{:.4f}",
            "Monthly Expected Return": "{:.4f}",
            "Return/Risk Ratio (Rf=0)": "{:.4f}"
        }),
        use_container_width=True
    )

    st.markdown(
        f"**Interpretation:** Among the 2,000 randomly generated "
        f"portfolios, {random_results.index[best_random_index]} "
        f"has the highest return/risk ratio of "
        f"{best_random_portfolio['Return/Risk Ratio (Rf=0)']:.4f}. "
        f"Its estimated monthly return is "
        f"{best_random_portfolio['Monthly Expected Return'] * 100:.2f}% "
        f"and its monthly standard deviation is "
        f"{best_random_portfolio['Monthly Risk (Std Dev)'] * 100:.2f}%."
    )

    st.caption(
        "The return/risk ratio uses a zero risk-free rate, matching "
        "the original notebook. It is not calculated using a "
        "separately estimated risk-free return. The selected "
        "portfolio is the best among the 2,000 sampled portfolios, "
        "not a guaranteed global optimum."
    )

    st.divider()

    # --------------------------------------------------------
    # RISK-RETURN SCATTER
    # --------------------------------------------------------

    st.header("Risk-Return Profile")

    st.write(
        "This graph compares the risk and expected return "
        "of the 2,000 randomly generated portfolios "
        "and the twelve individual stocks."
    )

    fig, ax = plt.subplots(figsize=(13, 7))

    scatter = ax.scatter(
        random_results["Monthly Risk (Std Dev)"] * 100,
        random_results["Monthly Expected Return"] * 100,
        c=random_results["Return/Risk Ratio (Rf=0)"],
        cmap="viridis",
        s=18,
        alpha=0.55
    )

    fig.colorbar(
        scatter,
        ax=ax,
        label="Return/Risk Ratio"
    )

    # Best random portfolio

    ax.scatter(
        best_random_portfolio["Monthly Risk (Std Dev)"] * 100,
        best_random_portfolio["Monthly Expected Return"] * 100,
        color="red",
        marker="*",
        s=250,
        label="Best Random Portfolio"
    )

    # Individual stocks

    ax.scatter(
        returns.std() * 100,
        returns.mean() * 100,
        color="black",
        marker="D",
        s=65,
        label="Individual Stocks"
    )

    for stock in returns.columns:

        ax.annotate(
            stock,
            (
                returns[stock].std() * 100,
                returns[stock].mean() * 100
            ),
            xytext=(5, 5),
            textcoords="offset points",
            fontsize=8
        )

    ax.set_title(
        "Risk-Return Profile: Random Portfolios and Individual Stocks"
    )

    ax.set_xlabel("Monthly Risk / Standard Deviation (%)")
    ax.set_ylabel("Monthly Expected Return (%)")

    ax.legend()
    ax.grid(alpha=0.3)

    fig.tight_layout()

    st.pyplot(fig, use_container_width=True)
    plt.close(fig)

    st.markdown(
        "**Interpretation:** Each point represents a simulated "
        "portfolio. Moving towards the right indicates greater "
        "monthly volatility, while moving upwards indicates "
        "higher historical expected monthly returns. The red "
        "star identifies the portfolio with the highest "
        "return/risk ratio among the 2,000 simulations. The "
        "dispersion of points illustrates the trade-off between "
        "risk and return under different asset allocations."
    )

    st.divider()

    # --------------------------------------------------------
    # OPTIMAL RANDOM PORTFOLIO WEIGHTS
    # --------------------------------------------------------

    st.header("Optimal Portfolio Weights - Random Search")

    weights_display = (
        optimal_weights_random.sort_values(
            ascending=False
        ) * 100
    ).rename("Weight (%)").to_frame()

    weights_display.index.name = "Stock"

    st.dataframe(
        weights_display.style.format("{:.2f}%"),
        use_container_width=True
    )

    fig, ax = plt.subplots(figsize=(12, 6))

    weights_sorted = optimal_weights_random.sort_values(
        ascending=True
    ) * 100

    ax.barh(
        weights_sorted.index,
        weights_sorted.values
    )

    ax.set_title("Optimal Random Portfolio Allocation")
    ax.set_xlabel("Portfolio Weight (%)")
    ax.set_ylabel("Stock")

    fig.tight_layout()

    st.pyplot(fig, use_container_width=True)
    plt.close(fig)

    largest_weight_stock = optimal_weights_random.idxmax()

    st.markdown(
        f"**Interpretation:** The highest portfolio allocation "
        f"is assigned to {largest_weight_stock}, with a weight "
        f"of {optimal_weights_random.max() * 100:.2f}%. "
        f"The total allocation is "
        f"{optimal_weights_random.sum() * 100:.2f}%, confirming "
        "that the simulated portfolio is fully invested. "
        "The weights show the allocation associated with the "
        "best sampled return/risk ratio."
    )

    st.divider()

    # --------------------------------------------------------
    # MARKOWITZ EFFICIENT FRONTIER
    # --------------------------------------------------------

    st.header("Markowitz Efficient Frontier")

    st.write(
        "The Efficient Frontier identifies portfolios that "
        "offer the best estimated return for different levels "
        "of portfolio risk under the historical mean-variance model."
    )

    @st.cache_data(
        show_spinner="Calculating the 50-point Efficient Frontier..."
    )
    def calculate_efficient_frontier(data):

        portfolio = rp.Portfolio(returns=data)

        portfolio.assets_stats(
            method_mu="hist",
            method_cov="hist"
        )

        # Preserve the original notebook's settings
        portfolio.sht = False
        portfolio.allowTE = False

        frontier = portfolio.efficient_frontier(
            model="Classic",
            rm="MV",
            points=50,
            rf=0
        )

        mu = portfolio.mu.values.flatten()
        covariance = portfolio.cov.values

        frontier_records = []

        for column in frontier.columns:

            weights = frontier[column].to_numpy(
                dtype=float
            )

            expected_return = float(
                np.dot(weights, mu)
            )

            variance = float(
                np.dot(
                    weights.T,
                    np.dot(covariance, weights)
                )
            )

            portfolio_risk = np.sqrt(
                max(variance, 0)
            )

            ratio = (
                expected_return / portfolio_risk
                if portfolio_risk > 0
                else np.nan
            )

            frontier_records.append({
                "Monthly Expected Return": expected_return,
                "Monthly Risk (Std Dev)": portfolio_risk,
                "Return/Risk Ratio (Rf=0)": ratio
            })

        frontier_summary = pd.DataFrame(
            frontier_records,
            index=frontier.columns
        )

        return frontier, frontier_summary


    frontier = None
    frontier_summary = None
    frontier_error = None

    try:

        frontier, frontier_summary = (
            calculate_efficient_frontier(returns)
        )

    except Exception as error:

        frontier_error = str(error)

    if frontier is not None and frontier_summary is not None:

        # ----------------------------------------------------
        # FRONTIER CHART
        # ----------------------------------------------------

        fig, ax = plt.subplots(figsize=(13, 7))

        ordered_frontier = frontier_summary.sort_values(
            "Monthly Risk (Std Dev)"
        )

        ax.plot(
            ordered_frontier["Monthly Risk (Std Dev)"] * 100,
            ordered_frontier["Monthly Expected Return"] * 100,
            marker="o",
            markersize=4,
            linewidth=2,
            label="Efficient Frontier"
        )

        # Minimum risk portfolio

        min_risk_index = frontier_summary[
            "Monthly Risk (Std Dev)"
        ].idxmin()

        min_risk_point = frontier_summary.loc[
            min_risk_index
        ]

        ax.scatter(
            min_risk_point["Monthly Risk (Std Dev)"] * 100,
            min_risk_point["Monthly Expected Return"] * 100,
            color="green",
            marker="s",
            s=110,
            label="Minimum Risk Portfolio"
        )

        # Best return/risk point on sampled frontier

        best_frontier_index = frontier_summary[
            "Return/Risk Ratio (Rf=0)"
        ].idxmax()

        best_frontier_point = frontier_summary.loc[
            best_frontier_index
        ]

        ax.scatter(
            best_frontier_point["Monthly Risk (Std Dev)"] * 100,
            best_frontier_point["Monthly Expected Return"] * 100,
            color="red",
            marker="*",
            s=220,
            label="Highest Return/Risk on Frontier"
        )

        ax.set_title(
            "Markowitz Mean-Variance Efficient Frontier"
        )

        ax.set_xlabel("Monthly Risk (%)")
        ax.set_ylabel("Monthly Expected Return (%)")

        ax.legend()
        ax.grid(alpha=0.3)

        fig.tight_layout()

        st.pyplot(fig, use_container_width=True)
        plt.close(fig)

        st.markdown(
            f"**Interpretation:** The minimum-risk portfolio "
            f"among the frontier solutions has monthly risk of "
            f"{min_risk_point['Monthly Risk (Std Dev)'] * 100:.2f}% "
            f"and monthly expected return of "
            f"{min_risk_point['Monthly Expected Return'] * 100:.2f}%. "
            f"The highest return/risk ratio among the 50 frontier "
            f"portfolios is "
            f"{best_frontier_point['Return/Risk Ratio (Rf=0)']:.4f}. "
            "The curve illustrates how estimated return changes "
            "as the portfolio risk target changes."
        )

        st.caption(
            "The frontier is estimated using historical monthly "
            "means and covariance. It is distinct from the "
            "2,000-portfolio random search. The return/risk ratio "
            "uses rf = 0. The best point among the 50 frontier "
            "solutions is not necessarily an exact global maximum."
        )

        st.divider()

        # ----------------------------------------------------
        # FRONTIER SUMMARY TABLE
        # ----------------------------------------------------

        st.subheader("Efficient Frontier Summary")

        frontier_display = pd.DataFrame({
            "Expected Monthly Return (%)":
                frontier_summary["Monthly Expected Return"] * 100,

            "Monthly Risk (%)":
                frontier_summary["Monthly Risk (Std Dev)"] * 100,

            "Return/Risk Ratio (Rf=0)":
                frontier_summary["Return/Risk Ratio (Rf=0)"]
        })

        st.dataframe(
            frontier_display.round(4),
            use_container_width=True
        )

        st.markdown(
            "**Interpretation:** Each row represents one of "
            "the 50 efficient frontier portfolios. Comparing "
            "expected return with monthly standard deviation "
            "shows how the estimated risk-return trade-off "
            "changes across the frontier."
        )

        st.divider()

        # ----------------------------------------------------
        # FIRST FIVE FRONTIER PORTFOLIO WEIGHTS
        # ----------------------------------------------------

        st.subheader("Efficient Frontier Portfolio Weights")

        first_five_weights = (
            frontier.iloc[:, :5].T * 100
        )

        first_five_weights.index.name = (
            "Frontier Portfolio"
        )

        st.dataframe(
            first_five_weights.style.format("{:.2f}%"),
            use_container_width=True
        )

        weight_sums = frontier.sum(axis=0)

        st.markdown(
            f"**Interpretation:** The table shows the stock "
            f"allocations of the first five frontier portfolios. "
            f"Their portfolio weights range from "
            f"{weight_sums.min() * 100:.2f}% to "
            f"{weight_sums.max() * 100:.2f}% in total, "
            "which should be approximately 100% for fully "
            "invested solutions. The allocation changes across "
            "frontier portfolios according to the risk-return "
            "objective."
        )

        st.divider()

        # ----------------------------------------------------
        # FRONTIER WEIGHTS TRANSITION
        # ----------------------------------------------------

        st.subheader("Portfolio Weights Transition")

        fig, ax = plt.subplots(figsize=(14, 7))

        x_values = np.arange(len(frontier.columns))

        weight_series = [
            frontier.loc[stock].to_numpy() * 100
            for stock in frontier.index
        ]

        ax.stackplot(
            x_values,
            *weight_series,
            labels=frontier.index,
            alpha=0.85
        )

        ax.set_title(
            "Asset Allocation Across Efficient Frontier Portfolios"
        )

        ax.set_xlabel("Efficient Frontier Portfolio")
        ax.set_ylabel("Portfolio Weight (%)")
        ax.set_ylim(0, 100)

        ax.legend(
            loc="upper left",
            bbox_to_anchor=(1.01, 1),
            fontsize=8
        )

        ax.grid(alpha=0.2)

        fig.tight_layout()

        st.pyplot(fig, use_container_width=True)
        plt.close(fig)

        st.markdown(
            "**Interpretation:** The stacked area chart shows "
            "how the allocation of the twelve stocks changes "
            "across the efficient frontier. A wider band indicates "
            "a larger allocation to that stock in the corresponding "
            "portfolio. This helps identify which stocks receive "
            "greater weight as the risk-return target changes."
        )

    else:

        st.error(
            "The Efficient Frontier could not be calculated. "
            "The other portfolio analyses remain available."
        )

        st.code(frontier_error or "Unknown optimisation error.")

        st.markdown(
            "**Interpretation:** The efficient frontier requires "
            "a successful mean-variance optimisation. This error "
            "does not invalidate the descriptive statistics, "
            "risk calculations or random portfolio simulation."
        )


# ============================================================
# TAB 5 - EXPORT ALL RESULTS
# ============================================================

with tab5:

    st.header("Download Portfolio Analysis Results")

    st.write(
        "Export the calculated portfolio data, statistical "
        "measures, risk estimates and optimisation results."
    )

    output = io.BytesIO()

    with pd.ExcelWriter(
        output,
        engine="openpyxl"
    ) as writer:

        returns.to_excel(
            writer,
            sheet_name="Monthly Returns"
        )

        descriptive_stats.to_excel(
            writer,
            sheet_name="Descriptive Stats"
        )

        cumulative_returns.to_excel(
            writer,
            sheet_name="Cumulative Returns"
        )

        drawdowns.to_excel(
            writer,
            sheet_name="Drawdowns"
        )

        downside_risk.to_excel(
            writer,
            sheet_name="Downside Risk"
        )

        correlation_matrix.to_excel(
            writer,
            sheet_name="Correlation"
        )

        random_weights_df.to_excel(
            writer,
            sheet_name="Random Portfolio Weights"
        )

        random_results.to_excel(
            writer,
            sheet_name="Random Portfolio Results"
        )

        if frontier is not None:

            frontier.to_excel(
                writer,
                sheet_name="Frontier Weights"
            )

            frontier_summary.to_excel(
                writer,
                sheet_name="Frontier Summary"
            )

    output.seek(0)

    st.download_button(
        label="Download Complete Portfolio Analysis (Excel)",
        data=output.getvalue(),
        file_name="12_Stocks_Portfolio_Analytics_Results.xlsx",
        mime=(
            "application/vnd.openxmlformats-officedocument."
            "spreadsheetml.sheet"
        ),
        use_container_width=True
    )

    st.markdown(
        "**Interpretation:** The downloadable workbook contains "
        "the underlying monthly returns, descriptive statistics, "
        "performance calculations, drawdown measures, downside "
        "risk, correlations, random portfolio results and, when "
        "successfully calculated, efficient frontier weights "
        "and summaries."
    )

    st.caption(
        "All calculations are based on the supplied historical "
        "monthly return dataset. The workbook provides calculated "
        "results; the explanatory interpretations remain visible "
        "in the Streamlit application."
    )


# ============================================================
# END OF PORTFOLIO ANALYTICS APPLICATION
# ============================================================
