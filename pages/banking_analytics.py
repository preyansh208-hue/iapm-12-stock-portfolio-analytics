
import io
import numpy as np
import pandas as pd
import streamlit as st

from modules.banking_data import load_banking_data, PERCENT_COLUMNS


# ============================================================
# 1. LOAD AND VALIDATE BANKING DATA
# ============================================================

@st.cache_data(show_spinner="Loading banking dataset...")
def get_data():
    return load_banking_data()


st.title("Banking Sector Analytics")

st.caption(
    "12-Bank Comparative Analysis | Financial Performance | "
    "Asset Quality | Capital | Liquidity | Market & Conduct"
)

st.write(
    "Explore ten fiscal years of annual financial and operating "
    "indicators for the banks in your supplied workbook."
)

try:
    data = get_data()
except Exception as error:
    st.error(f"Unable to load banking data: {error}")
    st.stop()

if data.empty:
    st.error("No usable banking records were found.")
    st.stop()

# Derived conduct indicator
data["Fraud Amount / Gross Advances (%)"] = (
    data["Fraud Amount (₹ Cr)"]
    / data["Gross Advances (₹ Cr)"]
) * 100


# ============================================================
# 2. FILTERS
# ============================================================

banks = sorted(data["Bank"].dropna().unique().tolist())

years = (
    data[["Fiscal Year"]]
    .drop_duplicates()
    .assign(
        _sort=lambda x: x["Fiscal Year"]
        .str.extract(r"FY(\d{4})")[0].astype(int)
    )
    .sort_values("_sort")["Fiscal Year"]
    .tolist()
)

f1, f2 = st.columns([2, 1])

with f1:
    selected_banks = st.multiselect(
        "Select banks",
        banks,
        default=banks,
        help="All 12 banks are selected by default."
    )

with f2:
    selected_year = st.selectbox(
        "Fiscal year",
        years,
        index=len(years) - 1
    )

if not selected_banks:
    st.warning("Select at least one bank.")
    st.stop()

filtered = data[
    data["Bank"].isin(selected_banks)
].copy()

year_data = filtered[
    filtered["Fiscal Year"] == selected_year
].copy()

if year_data.empty:
    st.warning("No records are available for the selected filters.")
    st.stop()


# ============================================================
# 3. METRIC DEFINITIONS AND HELPER FUNCTIONS
# ============================================================

SIZE_METRICS = [
    "Total Assets (₹ Cr)",
    "Total Deposits (₹ Cr)",
    "Gross Advances (₹ Cr)",
    "Net Profit (₹ Cr)",
]

PROFITABILITY_METRICS = [
    "ROA (%)",
    "ROE (%)",
    "NIM (%)",
    "Cost-to-Income (%)",
]

RISK_METRICS = [
    "GNPA (%)",
    "NNPA (%)",
    "CRAR (%)",
    "CET1 (%)",
    "Loan-to-Deposit (%)",
    "LCR (%)",
]

MARKET_METRICS = [
    "Market Cap (₹ Cr)",
    "Annual Stock Return (%)",
    "Stock Volatility (%)",
    "P/B (x)",
]

CONDUCT_METRICS = [
    "Customer Complaints (No.)",
    "Fraud Cases (No.)",
    "Fraud Amount (₹ Cr)",
    "Fraud Amount / Gross Advances (%)",
]

DIRECTIONS = {
    "ROA (%)": "Higher value first",
    "ROE (%)": "Higher value first",
    "NIM (%)": "Higher value first",
    "Cost-to-Income (%)": "Lower value first",
    "GNPA (%)": "Lower value first",
    "NNPA (%)": "Lower value first",
    "CRAR (%)": "Higher value first",
    "CET1 (%)": "Higher value first",
    "LCR (%)": "Higher value first",
    "Annual Stock Return (%)": "Higher value first",
    "Stock Volatility (%)": "Lower value first",
}


def money(value):
    if pd.isna(value):
        return "NA"
    return f"₹{value:,.2f} Cr"


def percent(value):
    if pd.isna(value):
        return "NA"
    return f"{value * 100:.2f}%"


def extremes(frame, metric):
    values = frame[["Bank", metric]].dropna()

    if values.empty:
        return None, np.nan, None, np.nan

    high = values.loc[values[metric].idxmax()]
    low = values.loc[values[metric].idxmin()]

    return (
        high["Bank"],
        high[metric],
        low["Bank"],
        low[metric]
    )


def trend_table(frame, metric):
    chart = frame.pivot(
        index="Fiscal Year",
        columns="Bank",
        values=metric
    )

    return chart.reindex([
        y for y in years if y in chart.index
    ])


def display_table(frame, columns):
    result = frame[columns].copy()

    for col in result.columns:
        if col in PERCENT_COLUMNS:
            result[col] = result[col] * 100

    return result


# ============================================================
# 4. NAVIGATION TABS
# ============================================================

tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs([
    "Executive Overview",
    "Growth & Profitability",
    "Asset Quality & Liquidity",
    "Market & Conduct",
    "Peer Benchmarking",
    "Data Quality & Export",
])


# ============================================================
# TAB 1: EXECUTIVE OVERVIEW
# ==============================================================

with tab1:

    st.header(f"Banking Sector Snapshot — {selected_year}")

    total_assets = year_data[
        "Total Assets (₹ Cr)"
    ].sum(min_count=1)

    total_deposits = year_data[
        "Total Deposits (₹ Cr)"
    ].sum(min_count=1)

    total_advances = year_data[
        "Gross Advances (₹ Cr)"
    ].sum(min_count=1)

    total_profit = year_data[
        "Net Profit (₹ Cr)"
    ].sum(min_count=1)

    median_roa = year_data["ROA (%)"].median()
    median_gnpa = year_data["GNPA (%)"].median()

    a, b, c = st.columns(3)

    a.metric(
        "Banks Included",
        year_data["Bank"].nunique()
    )

    b.metric(
        "Combined Total Assets",
        money(total_assets)
    )

    c.metric(
        "Combined Net Profit",
        money(total_profit)
    )

    d, e, f = st.columns(3)

    d.metric(
        "Combined Deposits",
        money(total_deposits)
    )

    e.metric(
        "Combined Gross Advances",
        money(total_advances)
    )

    f.metric(
        "Median ROA",
        percent(median_roa)
    )

    st.markdown(
        f"**Interpretation:** For {selected_year}, the selected banks "
        f"report combined assets of {money(total_assets)}, deposits of "
        f"{money(total_deposits)}, gross advances of {money(total_advances)} "
        f"and net profit of {money(total_profit)}. Median ROA is "
        f"{percent(median_roa)} and median GNPA is {percent(median_gnpa)}. "
        "These totals cover only the banks selected above; they are not "
        "totals for the entire Indian banking system."
    )

    st.divider()

    st.subheader("Bank-Level Financial Snapshot")

    snapshot_cols = [
        "Bank",
        "Total Assets (₹ Cr)",
        "Total Deposits (₹ Cr)",
        "Gross Advances (₹ Cr)",
        "Net Profit (₹ Cr)",
        "ROA (%)",
        "ROE (%)",
        "GNPA (%)",
        "NNPA (%)"
    ]

    snapshot = display_table(
        year_data,
        snapshot_cols
    ).set_index("Bank")

    snapshot_format = {
        "Total Assets (₹ Cr)": "₹{:,.2f}",
        "Total Deposits (₹ Cr)": "₹{:,.2f}",
        "Gross Advances (₹ Cr)": "₹{:,.2f}",
        "Net Profit (₹ Cr)": "₹{:,.2f}",
        "ROA (%)": "{:.2f}%",
        "ROE (%)": "{:.2f}%",
        "GNPA (%)": "{:.2f}%",
        "NNPA (%)": "{:.2f}%",
    }

    st.dataframe(
        snapshot.style.format(
            snapshot_format,
            na_rep="NA"
        ),
        use_container_width=True,
        height=420
    )

    asset_high, asset_high_v, asset_low, asset_low_v = extremes(
        year_data,
        "Total Assets (₹ Cr)"
    )

    profit_high, profit_high_v, profit_low, profit_low_v = extremes(
        year_data,
        "Net Profit (₹ Cr)"
    )

    roa_high, roa_high_v, roa_low, roa_low_v = extremes(
        year_data,
        "ROA (%)"
    )

    st.markdown(
        f"**Interpretation:** {asset_high} has the largest asset base "
        f"({money(asset_high_v)}), while {asset_low} has the smallest "
        f"({money(asset_low_v)}). {profit_high} reports the highest net "
        f"profit ({money(profit_high_v)}), while {profit_low} reports "
        f"the lowest ({money(profit_low_v)}). The highest ROA is reported "
        f"by {roa_high} ({percent(roa_high_v)}); the lowest is reported "
        f"by {roa_low} ({percent(roa_low_v)})."
    )

    st.divider()

    st.subheader("Balance-Sheet Size Comparison")

    size_metric = st.selectbox(
        "Select size indicator",
        SIZE_METRICS,
        key="overview_size_metric"
    )

    size_chart = (
        year_data[["Bank", size_metric]]
        .dropna()
        .set_index("Bank")
        .sort_values(size_metric, ascending=False)
    )

    st.bar_chart(
        size_chart,
        height=360
    )

    size_high, size_high_v, size_low, size_low_v = extremes(
        year_data,
        size_metric
    )

    st.markdown(
        f"**Interpretation:** {size_high} has the highest reported "
        f"{size_metric.lower()} ({money(size_high_v)}), while {size_low} "
        f"has the lowest ({money(size_low_v)}). A larger balance sheet "
        "indicates greater scale, not necessarily better profitability "
        "or lower risk."
    )


# ============================================================
# TAB 2: GROWTH AND PROFITABILITY
# ==============================================================

with tab2:

    st.header("Balance-Sheet Growth")

    growth_metric = st.selectbox(
        "Select financial measure",
        SIZE_METRICS,
        key="growth_metric"
    )

    growth_chart = trend_table(
        filtered,
        growth_metric
    )

    st.line_chart(
        growth_chart,
        height=420
    )

    h_bank, h_value, l_bank, l_value = extremes(
        year_data,
        growth_metric
    )

    st.markdown(
        f"**Interpretation:** In {selected_year}, {h_bank} has the "
        f"highest {growth_metric.lower()} ({money(h_value)}), while "
        f"{l_bank} has the lowest ({money(l_value)}). The historical "
        "trend shows how the scale of the selected banks has changed "
        "over the ten fiscal years."
    )

    st.divider()

    st.subheader("Year-on-Year Growth")

    ordered = filtered.sort_values("Fiscal Year")

    previous = (
        ordered.groupby("Bank")[growth_metric]
        .shift(1)
    )

    current = ordered[growth_metric]

    # Percentage growth is not calculated from a zero or
    # negative previous-year base.
    yoy = np.where(
        previous > 0,
        (current / previous - 1) * 100,
        np.nan
    )

    growth_result = ordered[
        ["Bank", "Fiscal Year", growth_metric]
    ].copy()

    growth_result["YoY Growth (%)"] = yoy

    current_growth = growth_result[
        growth_result["Fiscal Year"] == selected_year
    ].sort_values(
        "YoY Growth (%)",
        ascending=False,
        na_position="last"
    )

    st.dataframe(
        current_growth.set_index("Bank").style.format({
            growth_metric: "₹{:,.2f}",
            "YoY Growth (%)": "{:.2f}%"
        }, na_rep="NA"),
        use_container_width=True
    )

    valid_yoy = current_growth.dropna(
        subset=["YoY Growth (%)"]
    )

    if not valid_yoy.empty:

        top = valid_yoy.iloc[0]
        bottom = valid_yoy.iloc[-1]

        st.markdown(
            f"**Interpretation:** Among banks with a positive prior-year "
            f"base and available data, {top['Bank']} has the highest "
            f"year-on-year change ({top['YoY Growth (%)']:.2f}%), while "
            f"{bottom['Bank']} has the lowest "
            f"({bottom['YoY Growth (%)']:.2f}%). Growth is left unavailable "
            "when the previous year's value is zero, negative or missing."
        )

    else:
        st.info(
            "No meaningful year-on-year growth values are available."
        )

    st.divider()

    st.header("Profitability and Operating Efficiency")

    profitability_metric = st.selectbox(
        "Select profitability / efficiency ratio",
        PROFITABILITY_METRICS,
        key="profitability_metric"
    )

    profitability_chart = (
        trend_table(filtered, profitability_metric) * 100
    )

    st.line_chart(
        profitability_chart,
        height=400
    )

    if year_data[profitability_metric].notna().any():

        p_high, p_high_v, p_low, p_low_v = extremes(
            year_data,
            profitability_metric
        )

        if profitability_metric == "Cost-to-Income (%)":

            st.markdown(
                f"**Interpretation:** {p_low} has the lowest cost-to-income "
                f"ratio ({percent(p_low_v)}), while {p_high} has the highest "
                f"({percent(p_high_v)}). A lower ratio generally means a "
                "smaller portion of operating income is consumed by operating "
                "costs; interpret it alongside the bank's business mix."
            )

        else:

            st.markdown(
                f"**Interpretation:** {p_high} has the highest reported "
                f"{profitability_metric} ({percent(p_high_v)}), while {p_low} "
                f"has the lowest ({percent(p_low_v)}). Higher profitability "
                "ratios indicate stronger reported profitability on this "
                "specific measure, not necessarily stronger performance on "
                "every other dimension."
            )

    else:

        st.info(
            f"No {profitability_metric} values are available for "
            "the selected fiscal year."
        )


# ============================================================
# TAB 3: ASSET QUALITY, CAPITAL AND LIQUIDITY
# ==============================================================

with tab3:

    st.header("Asset Quality")

    risk_metric = st.selectbox(
        "Select asset-quality, capital or liquidity measure",
        RISK_METRICS,
        key="risk_metric"
    )

    risk_chart = (
        trend_table(filtered, risk_metric) * 100
    )

    st.line_chart(
        risk_chart,
        height=420
    )

    if year_data[risk_metric].notna().any():

        r_high, r_high_v, r_low, r_low_v = extremes(
            year_data,
            risk_metric
        )

        if risk_metric in ["GNPA (%)", "NNPA (%)"]:

            st.markdown(
                f"**Interpretation:** {r_low} has the lowest "
                f"{risk_metric} ({percent(r_low_v)}), while {r_high} has "
                f"the highest ({percent(r_high_v)}). Lower GNPA and NNPA "
                "ratios generally indicate a smaller proportion of reported "
                "non-performing loans. Differences in write-offs and "
                "provisioning can also affect comparisons."
            )

        elif risk_metric in ["CRAR (%)", "CET1 (%)"]:

            st.markdown(
                f"**Interpretation:** {r_high} has the highest "
                f"{risk_metric} ({percent(r_high_v)}), while {r_low} has "
                f"the lowest ({percent(r_low_v)}). Higher capital ratios "
                "indicate larger reported capital buffers relative to "
                "risk-weighted assets. This chart is not a regulatory "
                "compliance test."
            )

        elif risk_metric == "LCR (%)":

            st.markdown(
                f"**Interpretation:** {r_high} has the highest reported "
                f"LCR ({percent(r_high_v)}), while {r_low} has the lowest "
                f"({percent(r_low_v)}). A higher LCR indicates a larger "
                "reported liquidity buffer relative to stressed net cash "
                "outflows. Do not infer regulatory compliance from this "
                "peer comparison alone."
            )

        else:

            st.markdown(
                f"**Interpretation:** {r_high} has the highest loan-to-deposit "
                f"ratio ({percent(r_high_v)}), while {r_low} has the lowest "
                f"({percent(r_low_v)}). This ratio compares advances with "
                "deposits; higher values are not automatically better or "
                "worse and should be read with liquidity and funding measures."
            )

    else:

        st.info(
            f"No {risk_metric} values are available for {selected_year}."
        )

    st.divider()

    risk_cols = [
        "Bank",
        "GNPA (%)",
        "NNPA (%)",
        "CRAR (%)",
        "CET1 (%)",
        "Loan-to-Deposit (%)",
        "LCR (%)"
    ]

    risk_snapshot = display_table(
        year_data,
        risk_cols
    ).set_index("Bank")

    st.subheader(
        f"Risk, Capital and Liquidity Snapshot — {selected_year}"
    )

    st.dataframe(
        risk_snapshot.style.format(
            "{:.2f}%",
            na_rep="NA"
        ),
        use_container_width=True
    )

    med_gnpa = year_data["GNPA (%)"].median()
    med_nnpa = year_data["NNPA (%)"].median()

    st.markdown(
        f"**Interpretation:** The selected banks have median GNPA of "
        f"{percent(med_gnpa)} and median NNPA of {percent(med_nnpa)}. "
        "The gross-to-net difference reflects the effect of provisions "
        "and other adjustments. The peer table lets you assess asset "
        "quality alongside capital and liquidity indicators."
    )

    st.caption(
        "No regulatory thresholds are hard-coded. Use these indicators "
        "for descriptive comparison and verify applicable regulatory "
        "requirements separately."
    )


# ============================================================
# TAB 4: MARKET AND CONDUCT
# ==============================================================

with tab4:

    st.header("Market Performance")

    market_metric = st.selectbox(
        "Select market indicator",
        MARKET_METRICS,
        key="market_metric"
    )

    market_chart = trend_table(
        filtered,
        market_metric
    )

    if market_metric in PERCENT_COLUMNS:
        market_chart = market_chart * 100

    st.line_chart(
        market_chart,
        height=400
    )

    if year_data[market_metric].notna().any():

        m_high, m_high_v, m_low, m_low_v = extremes(
            year_data,
            market_metric
        )

        if market_metric in PERCENT_COLUMNS:

            high_text = percent(m_high_v)
            low_text = percent(m_low_v)

        elif market_metric == "Market Cap (₹ Cr)":

            high_text = money(m_high_v)
            low_text = money(m_low_v)

        else:

            high_text = (
                f"{m_high_v:.2f}x"
                if pd.notna(m_high_v) else "NA"
            )

            low_text = (
                f"{m_low_v:.2f}x"
                if pd.notna(m_low_v) else "NA"
            )

        st.markdown(
            f"**Interpretation:** In {selected_year}, {m_high} has the "
            f"highest available {market_metric} ({high_text}), while "
            f"{m_low} has the lowest ({low_text}). Market data are not "
            "available for every bank and year; missing values are not "
            "treated as zero."
        )

    else:

        st.info(
            f"No {market_metric} values are available for the selected "
            "banks and fiscal year."
        )

    st.divider()

    st.header("Customer Complaints and Fraud")

    conduct_metric = st.selectbox(
        "Select conduct indicator",
        CONDUCT_METRICS,
        key="conduct_metric"
    )

    conduct_chart = trend_table(
        filtered,
        conduct_metric
    )

    st.line_chart(
        conduct_chart,
        height=400
    )

    if year_data[conduct_metric].notna().any():

        c_high, c_high_v, c_low, c_low_v = extremes(
            year_data,
            conduct_metric
        )

        if conduct_metric == "Fraud Amount (₹ Cr)":

            high_text = money(c_high_v)
            low_text = money(c_low_v)

        elif conduct_metric == "Fraud Amount / Gross Advances (%)":

            high_text = f"{c_high_v:.4f}%"
            low_text = f"{c_low_v:.4f}%"

        else:

            high_text = f"{c_high_v:,.0f}"
            low_text = f"{c_low_v:,.0f}"

        st.markdown(
            f"**Interpretation:** In {selected_year}, {c_high} has the "
            f"highest available {conduct_metric.lower()} ({high_text}), "
            f"while {c_low} has the lowest ({low_text}). Raw complaints "
            "and fraud counts can be affected by bank size, customer "
            "volume and reporting practices. The fraud-amount-to-advances "
            "ratio provides a simple size-adjusted view, but is not a "
            "fraud probability or expected-loss estimate."
        )

    else:

        st.info(
            f"No {conduct_metric} values are available for the selected "
            "banks and fiscal year."
        )

    st.divider()

    conduct_cols = [
        "Bank",
        "Customer Complaints (No.)",
        "Fraud Cases (No.)",
        "Fraud Amount (₹ Cr)",
        "Gross Advances (₹ Cr)",
        "Fraud Amount / Gross Advances (%)"
    ]

    conduct_snapshot = year_data[
        conduct_cols
    ].set_index("Bank")

    st.subheader("Conduct Snapshot")

    st.dataframe(
        conduct_snapshot.style.format({
            "Customer Complaints (No.)": "{:,.0f}",
            "Fraud Cases (No.)": "{:,.0f}",
            "Fraud Amount (₹ Cr)": "₹{:,.2f}",
            "Gross Advances (₹ Cr)": "₹{:,.2f}",
            "Fraud Amount / Gross Advances (%)": "{:.4f}%"
        }, na_rep="NA"),
        use_container_width=True
    )

    st.markdown(
        "**Interpretation:** The conduct table compares reported "
        "complaints, fraud cases and fraud amounts for the selected "
        "year. Blank values mean that the workbook does not provide "
        "the observation; they do not mean that the bank had zero "
        "complaints or fraud."
    )


# ============================================================
# TAB 5: PEER BENCHMARKING
# ==============================================================

with tab5:

    st.header(f"Peer Benchmarking — {selected_year}")

    benchmark_options = (
        PROFITABILITY_METRICS
        + [
            "GNPA (%)",
            "NNPA (%)",
            "CRAR (%)",
            "CET1 (%)",
            "LCR (%)",
            "Annual Stock Return (%)",
            "Stock Volatility (%)",
            "Total Assets (₹ Cr)",
            "Net Profit (₹ Cr)",
        ]
    )

    benchmark_metric = st.selectbox(
        "Select benchmarking measure",
        benchmark_options,
        key="benchmark_metric"
    )

    default_direction = DIRECTIONS.get(
        benchmark_metric,
        "Higher value first"
    )

    direction = st.selectbox(
        "Rank banks by",
        ["Higher value first", "Lower value first"],
        index=(
            0 if default_direction == "Higher value first" else 1
        ),
        key="benchmark_direction"
    )

    benchmark = year_data[
        ["Bank", benchmark_metric]
    ].dropna().copy()

    benchmark = benchmark.sort_values(
        benchmark_metric,
        ascending=(direction == "Lower value first")
    )

    chart_values = benchmark.set_index(
        "Bank"
    )[benchmark_metric].copy()

    if benchmark_metric in PERCENT_COLUMNS:
        chart_values = chart_values * 100

    st.bar_chart(
        chart_values,
        height=420
    )

    ranking = benchmark.reset_index(drop=True).copy()

    ranking.insert(
        0,
        "Rank",
        np.arange(1, len(ranking) + 1)
    )

    ranking = ranking.set_index("Rank")

    if benchmark_metric in PERCENT_COLUMNS:

        ranking[benchmark_metric] *= 100

        st.dataframe(
            ranking.style.format({
                benchmark_metric: "{:.2f}%"
            }),
            use_container_width=True
        )

    elif benchmark_metric in [
        "Total Assets (₹ Cr)",
        "Net Profit (₹ Cr)"
    ]:

        st.dataframe(
            ranking.style.format({
                benchmark_metric: "₹{:,.2f}"
            }),
            use_container_width=True
        )

    else:

        st.dataframe(
            ranking,
            use_container_width=True
        )

    if not benchmark.empty:

        first = benchmark.iloc[0]
        last = benchmark.iloc[-1]

        if benchmark_metric in PERCENT_COLUMNS:

            first_value = percent(first[benchmark_metric])
            last_value = percent(last[benchmark_metric])

        elif benchmark_metric in [
            "Total Assets (₹ Cr)",
            "Net Profit (₹ Cr)"
        ]:

            first_value = money(first[benchmark_metric])
            last_value = money(last[benchmark_metric])

        else:

            first_value = f"{first[benchmark_metric]:,.2f}"
            last_value = f"{last[benchmark_metric]:,.2f}"

        st.markdown(
            f"**Interpretation:** Under the selected ranking order, "
            f"{first['Bank']} ranks first for {benchmark_metric} "
            f"({first_value}), while {last['Bank']} ranks last "
            f"({last_value}) among banks with available values. "
            "This is a ranking on one indicator only, not a composite "
            "assessment of overall bank strength."
        )

    else:

        st.info(
            "No values are available for this benchmarking measure."
        )

    st.divider()

    st.subheader("Multi-Ratio Bank Scorecard")

    scorecard_cols = [
        "Bank",
        "ROA (%)",
        "ROE (%)",
        "NIM (%)",
        "Cost-to-Income (%)",
        "GNPA (%)",
        "NNPA (%)",
        "CRAR (%)",
        "CET1 (%)",
        "LCR (%)"
    ]

    scorecard = display_table(
        year_data,
        scorecard_cols
    ).set_index("Bank")

    st.dataframe(
        scorecard.style.format(
            "{:.2f}%",
            na_rep="NA"
        ),
        use_container_width=True
    )

    st.markdown(
        "**Interpretation:** The scorecard compares profitability, "
        "efficiency, asset quality, capital and liquidity together. "
        "A bank can rank strongly on one measure and less strongly "
        "on another; therefore, this dashboard does not label one "
        "bank as the overall winner based on a single ratio."
    )


# ============================================================
# TAB 6: DATA QUALITY AND EXPORT
# ==============================================================

with tab6:

    st.header("Data Quality and Completeness")

    numeric_cols = [
        col for col in data.select_dtypes(
            include="number"
        ).columns
        if col != "Group"
    ]

    missing_count = (
        data[numeric_cols]
        .isna()
        .sum()
        .sort_values(ascending=False)
    )

    missing_summary = pd.DataFrame({
        "Missing Values": missing_count,
        "Missing (%)": (
            missing_count / len(data) * 100
        )
    })

    st.subheader("Missing Values by Field")

    st.dataframe(
        missing_summary.style.format({
            "Missing Values": "{:,.0f}",
            "Missing (%)": "{:.1f}%"
        }),
        use_container_width=True
    )

    st.markdown(
        f"**Interpretation:** {int((missing_count > 0).sum())} numeric "
        f"fields contain missing values across {len(data)} bank-year "
        "records. Market and conduct fields have more gaps than several "
        "core financial fields. All peer comparisons exclude missing "
        "values instead of replacing them with zero."
    )

    st.divider()

    st.subheader("Missing Values by Bank")

    missing_by_bank = (
        data.groupby("Bank")[numeric_cols]
        .apply(lambda group: group.isna().sum())
    )

    st.dataframe(
        missing_by_bank,
        use_container_width=True
    )

    st.markdown(
        "**Interpretation:** This table shows where data gaps are "
        "concentrated by bank and metric. It is especially important "
        "when comparing fraud, complaints and market indicators, "
        "because some banks have incomplete reporting in those fields."
    )

    st.divider()

    st.subheader("Unit Standardisation and Source Notes")

    st.info(
        "Unit standardisation: most banks' percentage fields are stored "
        "as decimal fractions (for example, 0.02 means 2%). The Citi Bank "
        "and Karur Vyasa blocks are entered in percentage-point units "
        "(for example, 2.0 means 2%). The data loader divides those banks' "
        "percentage fields by 100 so the dashboard can compare like with "
        "like. Rupee amounts, counts and P/B multiples are not rescaled. "
        "This rule is inferred from the scale of the supplied workbook "
        "and should be checked against the original sources."
    )

    source_checked = (
        data["Source Checked?"].notna().sum()
        if "Source Checked?" in data.columns else 0
    )

    notes_filled = (
        data["Notes"].notna().sum()
        if "Notes" in data.columns else 0
    )

    st.warning(
        f"The workbook has {source_checked} completed entries in "
        f"'Source Checked?' and {notes_filled} completed entries in "
        f"'Notes', out of {len(data)} records. The application cleans "
        "and analyses the supplied values but does not independently "
        "verify them against bank annual reports or regulatory filings."
    )

    # Flag unusual values for manual review.
    # Do not automatically alter them.
    flags = []

    for metric, threshold, message in [
        (
            "Loan-to-Deposit (%)",
            2.0,
            "Above 200%; check the source and unit."
        ),
        (
            "LCR (%)",
            5.0,
            "Above 500%; check the source and unit."
        ),
    ]:

        flagged = data.loc[
            data[metric] > threshold,
            ["Bank", "Fiscal Year", metric]
        ]

        for _, row in flagged.iterrows():

            flags.append({
                "Bank": row["Bank"],
                "Fiscal Year": row["Fiscal Year"],
                "Field": metric,
                "Value (decimal fraction)": row[metric],
                "Review Note": message
            })

    if flags:

        flag_table = pd.DataFrame(flags)

        st.subheader("Unusual Scale Values — Manual Review")

        st.dataframe(
            flag_table,
            use_container_width=True
        )

        st.markdown(
            "**Interpretation:** The listed observations exceed the "
            "dashboard's review thresholds. They have not been changed "
            "automatically. Verify them against the source before using "
            "the affected ratios in conclusions or reports."
        )

    else:

        st.success(
            "No values exceeded the configured scale-review thresholds."
        )

        st.markdown(
            "**Interpretation:** No extreme scale values were flagged "
            "by these checks. This does not prove that every source value "
            "is correct."
        )

    st.divider()

    st.header("Download Banking Analysis")

    output = io.BytesIO()

    with pd.ExcelWriter(
        output,
        engine="openpyxl"
    ) as writer:

        data.to_excel(
            writer,
            sheet_name="Cleaned Bank Data",
            index=False
        )

        year_data.to_excel(
            writer,
            sheet_name="Selected Year Snapshot",
            index=False
        )

        missing_summary.to_excel(
            writer,
            sheet_name="Missing Data Summary"
        )

        missing_by_bank.to_excel(
            writer,
            sheet_name="Missing By Bank"
        )

        if flags:

            pd.DataFrame(flags).to_excel(
                writer,
                sheet_name="Scale Review",
                index=False
            )

    output.seek(0)

    st.download_button(
        "Download Banking Analytics Workbook",
        data=output.getvalue(),
        file_name="12_Bank_Analytics_Results.xlsx",
        mime=(
            "application/vnd.openxmlformats-officedocument."
            "spreadsheetml.sheet"
        ),
        use_container_width=True
    )

    st.markdown(
        "**Interpretation:** The workbook contains the cleaned annual "
        "bank panel, selected-year snapshot, missing-data summaries and "
        "any scale-review flags. Missing observations remain blank "
        "rather than being converted to zero."
    )


# ============================================================
# END OF BANKING ANALYTICS DASHBOARD
# ============================================================
