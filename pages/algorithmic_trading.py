
import io
from datetime import date

import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
import matplotlib.dates as mdates

from modules.trading_data import (
    STOCK_UNIVERSE,
    download_daily_prices,
    load_uploaded_prices
)

from modules.trading_engine import (
    STRATEGIES,
    calculate_indicators,
    run_backtest,
    build_trade_log,
    calculate_performance_metrics
)


# ============================================================
# 1. COLOUR CONSTANTS
# ============================================================

GREEN = "#16C784"
RED = "#EA3943"
BLUE = "#3861FB"
ORANGE = "#F5A623"
WHITE = "#F0F3F7"
GREY = "#8994A8"


# ============================================================
# 2. PAGE HEADING
# ============================================================

st.title("Algorithmic Trading Research")

st.caption(
    "Technical Analysis | Trading Signals | "
    "Backtesting | Strategy Performance"
)

st.write(
    "An interactive quantitative trading research platform "
    "for evaluating technical strategies on Indian equities."
)


# ============================================================
# 3. HELPER FUNCTIONS FOR BUY/SELL SIGNALS
# ============================================================

def get_signal_events(backtest):

    positions = backtest["Position"]

    changes = positions.diff()

    if len(changes) > 0:

        changes.iloc[0] = positions.iloc[0]

    buy_dates = changes[
        changes > 0
    ].index

    sell_dates = changes[
        changes < 0
    ].index

    return buy_dates, sell_dates


def add_price_signal_arrows(
    ax,
    backtest,
    max_labels=4
):
    """
    Displays green BUY arrows and red SELL arrows
    at the effective position-change dates.

    All entry/exit locations receive triangle markers.
    The latest signals also receive labelled arrows.
    """

    buy_dates, sell_dates = get_signal_events(
        backtest
    )

    close = backtest["Close"]

    # Green BUY markers

    if len(buy_dates) > 0:

        ax.scatter(
            buy_dates,
            close.loc[buy_dates],
            color=GREEN,
            marker="^",
            s=115,
            edgecolors="white",
            linewidths=0.7,
            zorder=8,
            label="BUY / Entry"
        )

    # Red SELL markers

    if len(sell_dates) > 0:

        ax.scatter(
            sell_dates,
            close.loc[sell_dates],
            color=RED,
            marker="v",
            s=115,
            edgecolors="white",
            linewidths=0.7,
            zorder=8,
            label="SELL / Exit"
        )

    # Label the most recent BUY signals

    for signal_date in buy_dates[-max_labels:]:

        price = close.loc[signal_date]

        ax.annotate(
            "BUY",
            xy=(signal_date, price),
            xytext=(0, -32),
            textcoords="offset points",
            ha="center",
            fontsize=8,
            fontweight="bold",
            color=GREEN,
            arrowprops={
                "arrowstyle": "-|>",
                "color": GREEN,
                "lw": 1.7
            },
            zorder=10
        )

    # Label the most recent SELL signals

    for signal_date in sell_dates[-max_labels:]:

        price = close.loc[signal_date]

        ax.annotate(
            "SELL",
            xy=(signal_date, price),
            xytext=(0, 32),
            textcoords="offset points",
            ha="center",
            fontsize=8,
            fontweight="bold",
            color=RED,
            arrowprops={
                "arrowstyle": "-|>",
                "color": RED,
                "lw": 1.7
            },
            zorder=10
        )


def add_indicator_signal_markers(
    ax,
    backtest,
    indicator_values
):

    buy_dates, sell_dates = get_signal_events(
        backtest
    )

    common_index = indicator_values.index.intersection(
        backtest.index
    )

    buy_dates = [
        d for d in buy_dates
        if d in common_index
        and pd.notna(indicator_values.loc[d])
    ]

    sell_dates = [
        d for d in sell_dates
        if d in common_index
        and pd.notna(indicator_values.loc[d])
    ]

    if buy_dates:

        ax.scatter(
            buy_dates,
            indicator_values.loc[buy_dates],
            color=GREEN,
            marker="^",
            s=85,
            edgecolors="white",
            linewidths=0.6,
            zorder=8,
            label="BUY Signal"
        )

    if sell_dates:

        ax.scatter(
            sell_dates,
            indicator_values.loc[sell_dates],
            color=RED,
            marker="v",
            s=85,
            edgecolors="white",
            linewidths=0.6,
            zorder=8,
            label="SELL Signal"
        )


def format_metric(value, suffix="", decimals=2):

    if pd.isna(value):
        return "N/A"

    if np.isinf(value):
        return "Infinite"

    return f"{value:.{decimals}f}{suffix}"


def style_time_axis(ax):

    ax.xaxis.set_major_locator(
        mdates.AutoDateLocator()
    )

    ax.xaxis.set_major_formatter(
        mdates.DateFormatter("%b %Y")
    )

    ax.grid(
        alpha=0.22,
        linestyle="--"
    )

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


# ============================================================
# 4. CACHED MARKET DATA DOWNLOAD
# ============================================================

@st.cache_data(
    ttl=21600,
    show_spinner=False
)
def cached_download(
    ticker,
    start_date,
    end_date
):

    return download_daily_prices(
        ticker,
        start_date,
        end_date
    )


# ============================================================
# 5. SIDEBAR CONTROLS
# ============================================================

with st.sidebar:

    st.divider()

    st.subheader("Trading Controls")

    selected_stock = st.selectbox(
        "Select Stock",
        list(STOCK_UNIVERSE.keys()),
        index=0
    )

    ticker = STOCK_UNIVERSE[selected_stock]

    data_source = st.radio(
        "Market Data Source",
        [
            "Yahoo Finance",
            "Upload CSV / Excel"
        ]
    )

    st.divider()

    st.subheader("Strategy Selection")

    selected_strategy = st.selectbox(
        "Trading Strategy",
        STRATEGIES
    )

    st.divider()

    st.subheader("Moving Average Settings")

    fast_window = st.number_input(
        "Fast Period",
        min_value=2,
        max_value=100,
        value=20,
        step=1
    )

    slow_window = st.number_input(
        "Slow Period",
        min_value=3,
        max_value=250,
        value=50,
        step=1
    )

    st.divider()

    st.subheader("RSI Settings")

    rsi_period = st.number_input(
        "RSI Period",
        min_value=2,
        max_value=50,
        value=14
    )

    oversold = st.number_input(
        "RSI Oversold Threshold",
        min_value=5,
        max_value=45,
        value=30
    )

    overbought = st.number_input(
        "RSI Overbought Threshold",
        min_value=55,
        max_value=95,
        value=70
    )

    st.divider()

    st.subheader("Backtesting Assumptions")

    transaction_cost_bps = st.number_input(
        "Transaction Cost (Basis Points per Side)",
        min_value=0.0,
        max_value=200.0,
        value=10.0,
        step=1.0
    )

    risk_free_rate = st.number_input(
        "Annual Risk-Free Rate (%)",
        min_value=0.0,
        max_value=20.0,
        value=0.0,
        step=0.1
    )

    if data_source == "Yahoo Finance":

        st.divider()

        st.subheader("Historical Data Period")

        start_date = st.date_input(
            "Start Date",
            value=date(2021, 1, 1),
            min_value=date(2000, 1, 1),
            max_value=date.today()
        )

        end_date = st.date_input(
            "End Date",
            value=date.today(),
            min_value=date(2000, 1, 1),
            max_value=date.today()
        )


# ============================================================
# 6. INPUT VALIDATION
# ============================================================

if fast_window >= slow_window:

    st.error(
        "Fast Period must be smaller than Slow Period."
    )

    st.stop()


if oversold >= overbought:

    st.error(
        "Oversold threshold must be below Overbought threshold."
    )

    st.stop()


if data_source == "Yahoo Finance":

    if start_date >= end_date:

        st.error(
            "Start date must be earlier than end date."
        )

        st.stop()


# ============================================================
# 7. LOAD PRICE DATA
# ============================================================

prices = None

if data_source == "Yahoo Finance":

    try:

        with st.spinner(
            f"Downloading daily prices for {selected_stock}..."
        ):

            prices = cached_download(
                ticker,
                start_date.isoformat(),
                end_date.isoformat()
            )

    except Exception as error:

        st.error(
            f"Unable to retrieve market data: {error}"
        )

        st.info(
            "Check your internet connection or use "
            "the CSV / Excel upload option."
        )

        st.stop()

else:

    uploaded_file = st.file_uploader(
        "Upload Daily Historical Prices",
        type=["csv", "xlsx", "xls"],
        help=(
            "Required: Date and Close. "
            "Adjusted Close is preferred. "
            "Open, High, Low and Volume are optional."
        )
    )

    if uploaded_file is None:

        st.info(
            "Upload a daily price file to continue."
        )

        st.stop()

    try:

        prices = load_uploaded_prices(
            uploaded_file
        )

    except Exception as error:

        st.error(
            f"Unable to read the uploaded file: {error}"
        )

        st.stop()


if prices is None or prices.empty:

    st.error(
        "No usable historical price observations were found."
    )

    st.stop()


if len(prices) < slow_window + 5:

    st.error(
        f"Only {len(prices)} observations are available. "
        f"Please provide at least {slow_window + 5} observations "
        "for a reliable initial moving-average calculation."
    )

    st.stop()


# ============================================================
# 8. CALCULATE INDICATORS
# ============================================================

indicators = calculate_indicators(
    prices,
    fast_window=fast_window,
    slow_window=slow_window,
    rsi_period=rsi_period
)


# ============================================================
# 9. BACKTEST ALL FOUR STRATEGIES
# ============================================================

all_results = {}

with st.spinner(
    "Calculating indicators and running all strategies..."
):

    for strategy_name in STRATEGIES:

        backtest = run_backtest(
            indicators=indicators,
            strategy=strategy_name,
            fast_window=fast_window,
            slow_window=slow_window,
            oversold=oversold,
            overbought=overbought,
            transaction_cost_bps=transaction_cost_bps
        )

        trades = build_trade_log(
            backtest
        )

        performance = calculate_performance_metrics(
            daily_returns=backtest["Strategy Return"],
            positions=backtest["Position"],
            trades=trades,
            risk_free_rate=risk_free_rate / 100
        )

        all_results[strategy_name] = {
            "backtest": backtest,
            "trades": trades,
            "performance": performance
        }


# Selected strategy

selected_result = all_results[
    selected_strategy
]

selected_backtest = selected_result["backtest"]

selected_trades = selected_result["trades"]

selected_performance = selected_result["performance"]


# ============================================================
# 10. BUY AND HOLD BENCHMARK
# ============================================================

buy_hold_returns = selected_backtest[
    "Buy & Hold Return"
]

buy_hold_positions = pd.Series(
    1.0,
    index=prices.index
)

buy_hold_performance = calculate_performance_metrics(
    daily_returns=buy_hold_returns,
    positions=buy_hold_positions,
    trades=pd.DataFrame(),
    risk_free_rate=risk_free_rate / 100
)


# ============================================================
# 11. STRATEGY COMPARISON
# ============================================================

comparison_records = []

for strategy_name, output in all_results.items():

    comparison_records.append({
        "Strategy": strategy_name,
        **output["performance"]
    })


comparison_records.append({
    "Strategy": "Buy & Hold",
    **buy_hold_performance
})


comparison_table = pd.DataFrame(
    comparison_records
).set_index("Strategy")


# ============================================================
# 12. EQUITY AND SIGNAL CALCULATIONS
# ============================================================

strategy_equity = (
    1 + selected_backtest["Strategy Return"]
).cumprod()

buy_hold_equity = (
    1 + buy_hold_returns
).cumprod()

strategy_drawdown = (
    strategy_equity / strategy_equity.cummax()
) - 1

buy_hold_drawdown = (
    buy_hold_equity / buy_hold_equity.cummax()
) - 1


position = selected_backtest["Position"]

position_changes = position.diff()

if len(position_changes) > 0:

    position_changes.iloc[0] = position.iloc[0]


buy_mask = position_changes > 0
sell_mask = position_changes < 0

buy_dates, sell_dates = get_signal_events(
    selected_backtest
)

latest_rsi = indicators["RSI"].iloc[-1]

latest_close = prices["Close"].iloc[-1]

price_change = (
    latest_close / prices["Close"].iloc[0] - 1
) * 100

latest_position = position.iloc[-1]


# ============================================================
# 13. TOP-LEVEL STOCK INFORMATION
# ============================================================

st.divider()

st.subheader(
    f"{selected_stock} ({ticker}) Trading Analysis"
)

col1, col2, col3, col4 = st.columns(4)

with col1:

    st.metric(
        "Daily Observations",
        f"{len(prices):,}"
    )

with col2:

    st.metric(
        "Latest Closing Price",
        f"₹{latest_close:,.2f}"
    )

with col3:

    st.metric(
        "Historical Price Change",
        f"{price_change:.2f}%"
    )

with col4:

    st.metric(
        "Current Strategy Position",
        "LONG" if latest_position == 1 else "CASH"
    )

st.caption(
    f"Data period: {prices.index.min().date()} "
    f"to {prices.index.max().date()} | "
    f"Price basis: {prices.attrs.get('price_basis', 'Uploaded daily prices')} | "
    f"Transaction cost: {transaction_cost_bps:.1f} basis points per side."
)

# Signal legend

st.markdown(
    f"""
    <div style="
        display:flex;
        gap:25px;
        padding:12px 0;
        flex-wrap:wrap;
        align-items:center;
    ">
        <span style="color:{GREEN};font-weight:700;">
            ▲ GREEN = BUY / ENTRY
        </span>
        <span style="color:{RED};font-weight:700;">
            ▼ RED = SELL / EXIT
        </span>
    </div>
    """,
    unsafe_allow_html=True
)

st.info(
    "Historical simulation only. Signals are shifted by one "
    "trading session before being applied to returns. "
    "No live orders are placed."
)


# ============================================================
# 14. MAIN DASHBOARD TABS
# ============================================================

tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "Market Overview",
    "Technical Indicators",
    "Strategy Backtesting",
    "Trading Signals & Log",
    "Export Results"
])


# ============================================================
# TAB 1: MARKET OVERVIEW
# ============================================================

with tab1:

    st.header("Daily Market Price & Trading Signals")

    st.write(
        "Green arrows mark simulated entries and red arrows "
        "mark simulated exits for the selected strategy."
    )

    fig, ax = plt.subplots(
        figsize=(15, 7)
    )

    ax.plot(
        prices.index,
        prices["Close"],
        color=BLUE,
        linewidth=1.8,
        label="Adjusted Close",
        zorder=3
    )

    # Add actual BUY / SELL arrows

    add_price_signal_arrows(
        ax,
        selected_backtest
    )

    ax.set_title(
        f"{selected_stock} - Daily Price with BUY / SELL Signals",
        fontsize=14,
        fontweight="bold"
    )

    ax.set_xlabel("Date")
    ax.set_ylabel("Price (₹)")

    style_time_axis(ax)

    ax.legend(
        loc="best",
        frameon=True
    )

    fig.autofmt_xdate()
    fig.tight_layout()

    st.pyplot(
        fig,
        use_container_width=True
    )

    plt.close(fig)

    st.markdown(
        f"**Interpretation:** The green upward markers identify "
        f"{selected_strategy} entry events, while red downward markers "
        f"identify exits. The current historical state is "
        f"{'LONG' if latest_position == 1 else 'CASH'}. "
        f"The stock's adjusted closing price changed by "
        f"{price_change:.2f}% over the selected period. "
        "The most recent labelled arrows help identify the latest "
        "strategy transitions; they are historical simulated signals, "
        "not broker-confirmed execution prices."
    )

    st.divider()

    # Volume

    st.subheader("Daily Trading Volume")

    if prices["Volume"].notna().any():

        volume = prices["Volume"].dropna()

        fig, ax = plt.subplots(
            figsize=(14, 4)
        )

        ax.bar(
            volume.index,
            volume.values,
            color=BLUE,
            alpha=0.7
        )

        ax.set_title(
            "Daily Trading Volume"
        )

        ax.set_xlabel("Date")
        ax.set_ylabel("Shares Traded")

        style_time_axis(ax)

        fig.autofmt_xdate()
        fig.tight_layout()

        st.pyplot(
            fig,
            use_container_width=True
        )

        plt.close(fig)

        avg_volume = volume.mean()

        max_volume = volume.max()

        max_volume_date = volume.idxmax()

        st.markdown(
            f"**Interpretation:** The average daily trading volume "
            f"is {avg_volume:,.0f} shares. The highest recorded volume "
            f"is {max_volume:,.0f} shares on "
            f"{max_volume_date.strftime('%d %b %Y')}. "
            "Volume indicates market participation, although it does "
            "not by itself confirm the validity of a trading signal."
        )

    else:

        st.warning(
            "Trading volume is unavailable."
        )

        st.markdown(
            "**Interpretation:** Volume analysis cannot be performed "
            "because usable trading-volume data are not available."
        )

    st.divider()

    st.subheader("Recent Market Data")

    st.dataframe(
        prices.tail(20).round(2),
        use_container_width=True
    )

    st.markdown(
        "**Interpretation:** The table shows the latest twenty "
        "available trading sessions, including OHLC prices and "
        "volume where available."
    )


# ============================================================
# TAB 2: TECHNICAL INDICATORS
# ============================================================

with tab2:

    st.header("Moving Average Analysis")

    if selected_strategy == "EMA Crossover":

        fast_line = "EMA_Fast"
        slow_line = "EMA_Slow"

        fast_label = f"EMA {fast_window}"
        slow_label = f"EMA {slow_window}"

    else:

        fast_line = "SMA_Fast"
        slow_line = "SMA_Slow"

        fast_label = f"SMA {fast_window}"
        slow_label = f"SMA {slow_window}"

    fig, ax = plt.subplots(
        figsize=(15, 7)
    )

    ax.plot(
        indicators.index,
        indicators["Close"],
        color=BLUE,
        label="Adjusted Close",
        linewidth=1.6
    )

    ax.plot(
        indicators.index,
        indicators[fast_line],
        color=ORANGE,
        label=fast_label,
        linewidth=1.5
    )

    ax.plot(
        indicators.index,
        indicators[slow_line],
        color=WHITE,
        label=slow_label,
        linewidth=1.5
    )

    # Green and red arrows

    add_price_signal_arrows(
        ax,
        selected_backtest
    )

    ax.set_title(
        f"{selected_stock} - Moving Averages and Trading Signals",
        fontsize=14,
        fontweight="bold"
    )

    ax.set_xlabel("Date")
    ax.set_ylabel("Price (₹)")

    style_time_axis(ax)

    ax.legend(loc="best")

    fig.autofmt_xdate()
    fig.tight_layout()

    st.pyplot(
        fig,
        use_container_width=True
    )

    plt.close(fig)

    latest_fast = indicators[fast_line].iloc[-1]
    latest_slow = indicators[slow_line].iloc[-1]

    if latest_fast > latest_slow:

        trend = "above"

    elif latest_fast < latest_slow:

        trend = "below"

    else:

        trend = "equal to"

    st.markdown(
        f"**Interpretation:** The latest {fast_label} is "
        f"₹{latest_fast:,.2f}, which is {trend} the "
        f"{slow_label} at ₹{latest_slow:,.2f}. "
        "The green and red arrows show actual strategy position "
        "transitions. A moving-average relationship alone does "
        "not guarantee a profitable entry or exit."
    )

    st.divider()

    # RSI

    st.header("Relative Strength Index (RSI)")

    fig, ax = plt.subplots(
        figsize=(15, 5)
    )

    ax.plot(
        indicators.index,
        indicators["RSI"],
        color=ORANGE,
        label=f"RSI ({rsi_period})",
        linewidth=1.7
    )

    ax.axhline(
        oversold,
        color=GREEN,
        linestyle="--",
        label=f"Oversold: {oversold}"
    )

    ax.axhline(
        overbought,
        color=RED,
        linestyle="--",
        label=f"Overbought: {overbought}"
    )

    ax.fill_between(
        indicators.index,
        0,
        oversold,
        color=GREEN,
        alpha=0.06
    )

    ax.fill_between(
        indicators.index,
        overbought,
        100,
        color=RED,
        alpha=0.06
    )

    # Signals displayed on RSI values

    add_indicator_signal_markers(
        ax,
        selected_backtest,
        indicators["RSI"]
    )

    ax.set_ylim(0, 100)

    ax.set_title(
        "RSI with Trading Entry and Exit Signals"
    )

    ax.set_ylabel("RSI")
    ax.set_xlabel("Date")

    ax.legend(loc="best")
    style_time_axis(ax)

    fig.autofmt_xdate()
    fig.tight_layout()

    st.pyplot(
        fig,
        use_container_width=True
    )

    plt.close(fig)

    if pd.notna(latest_rsi):

        if latest_rsi <= oversold:

            rsi_state = "at or below the oversold threshold"

        elif latest_rsi >= overbought:

            rsi_state = "at or above the overbought threshold"

        else:

            rsi_state = "between the selected thresholds"

        st.markdown(
            f"**Interpretation:** The latest RSI is {latest_rsi:.2f}, "
            f"which is {rsi_state}. Green and red markers show the "
            "selected trading strategy's entry and exit events "
            "at the corresponding RSI observations. RSI thresholds "
            "are analytical conditions, not guarantees of reversal."
        )

    else:

        st.info(
            "RSI cannot be calculated for the latest observation."
        )

    st.divider()

    # MACD

    st.header("Moving Average Convergence Divergence")

    fig, ax = plt.subplots(
        figsize=(15, 5)
    )

    ax.plot(
        indicators.index,
        indicators["MACD"],
        color=BLUE,
        linewidth=1.6,
        label="MACD"
    )

    ax.plot(
        indicators.index,
        indicators["MACD_Signal"],
        color=ORANGE,
        linewidth=1.6,
        label="Signal Line"
    )

    ax.bar(
        indicators.index,
        indicators["MACD_Histogram"],
        color=GREY,
        alpha=0.3,
        label="MACD Histogram"
    )

    add_indicator_signal_markers(
        ax,
        selected_backtest,
        indicators["MACD"]
    )

    ax.axhline(
        0,
        color=WHITE,
        linewidth=0.8,
        alpha=0.6
    )

    ax.set_title(
        "MACD with Strategy Signals (12, 26, 9)"
    )

    ax.set_ylabel("MACD")
    ax.set_xlabel("Date")

    ax.legend(loc="best")
    style_time_axis(ax)

    fig.autofmt_xdate()
    fig.tight_layout()

    st.pyplot(
        fig,
        use_container_width=True
    )

    plt.close(fig)

    latest_macd = indicators["MACD"].iloc[-1]

    latest_macd_signal = indicators[
        "MACD_Signal"
    ].iloc[-1]

    if (
        pd.notna(latest_macd)
        and pd.notna(latest_macd_signal)
    ):

        macd_state = (
            "above"
            if latest_macd > latest_macd_signal
            else "below"
        )

        st.markdown(
            f"**Interpretation:** The latest MACD is "
            f"{latest_macd:.2f} and its signal line is "
            f"{latest_macd_signal:.2f}. MACD is currently "
            f"{macd_state} its signal line. The green and red "
            "markers display the selected strategy's historical "
            "entry and exit events, not necessarily MACD crossover "
            "events unless MACD Crossover is selected."
        )


# ============================================================
# TAB 3: STRATEGY BACKTESTING
# ============================================================

with tab3:

    st.header("Trading Strategy Performance")

    st.caption(
        "Historical backtest with transaction costs "
        "and Buy & Hold benchmark."
    )

    # Performance cards

    col1, col2, col3, col4 = st.columns(4)

    with col1:

        st.metric(
            "Total Return",
            format_metric(
                selected_performance["Total Return (%)"],
                "%"
            )
        )

    with col2:

        st.metric(
            "CAGR",
            format_metric(
                selected_performance["CAGR (%)"],
                "%"
            )
        )

    with col3:

        st.metric(
            "Annualised Volatility",
            format_metric(
                selected_performance[
                    "Annualised Volatility (%)"
                ],
                "%"
            )
        )

    with col4:

        st.metric(
            "Sharpe Ratio",
            format_metric(
                selected_performance["Sharpe Ratio"],
                decimals=3
            )
        )

    col5, col6, col7, col8 = st.columns(4)

    with col5:

        st.metric(
            "Maximum Drawdown",
            format_metric(
                selected_performance[
                    "Maximum Drawdown (%)"
                ],
                "%"
            )
        )

    with col6:

        st.metric(
            "Completed Trades",
            int(selected_performance["Completed Trades"])
        )

    with col7:

        st.metric(
            "Win Rate",
            format_metric(
                selected_performance["Win Rate (%)"],
                "%"
            )
        )

    with col8:

        st.metric(
            "Profit Factor",
            format_metric(
                selected_performance["Profit Factor"]
            )
        )

    st.markdown(
        f"**Interpretation:** The selected {selected_strategy} strategy "
        f"generated a total historical return of "
        f"{selected_performance['Total Return (%)']:.2f}% and "
        f"a CAGR of {selected_performance['CAGR (%)']:.2f}%. "
        f"Maximum drawdown was "
        f"{selected_performance['Maximum Drawdown (%)']:.2f}%. "
        f"The backtest completed "
        f"{selected_performance['Completed Trades']} round-trip trades. "
        "These are simulated historical results, not expected future returns."
    )

    st.divider()

    # Strategy comparison

    st.subheader("Comparison of All Trading Strategies")

    comparison_display = comparison_table.sort_values(
        "Sharpe Ratio",
        ascending=False,
        na_position="last"
    )

    st.dataframe(
        comparison_display.style.format({
            "Total Return (%)": "{:.2f}%",
            "CAGR (%)": "{:.2f}%",
            "Annualised Volatility (%)": "{:.2f}%",
            "Sharpe Ratio": "{:.3f}",
            "Maximum Drawdown (%)": "{:.2f}%",
            "Market Exposure (%)": "{:.2f}%",
            "Completed Trades": "{:.0f}",
            "Win Rate (%)": "{:.2f}%",
            "Profit Factor": "{:.2f}"
        }, na_rep="NA"),
        use_container_width=True
    )

    valid_sharpe = comparison_table[
        "Sharpe Ratio"
    ].replace(
        [np.inf, -np.inf],
        np.nan
    ).dropna()

    if not valid_sharpe.empty:

        best_sharpe_strategy = valid_sharpe.idxmax()

        st.markdown(
            f"**Interpretation:** {best_sharpe_strategy} has the "
            f"highest historical Sharpe ratio of "
            f"{valid_sharpe.max():.3f} among the strategies and "
            "Buy & Hold. This indicates the strongest historical "
            "risk-adjusted performance under the selected assumptions."
        )

    else:

        st.markdown(
            "**Interpretation:** There are insufficient valid "
            "risk-adjusted performance estimates to identify "
            "a leading strategy."
        )

    st.divider()

    # Equity curves

    st.subheader("Cumulative Strategy Performance")

    fig, ax = plt.subplots(
        figsize=(15, 7)
    )

    for strategy_name in STRATEGIES:

        strategy_returns = all_results[
            strategy_name
        ]["backtest"]["Strategy Return"]

        equity = (
            1 + strategy_returns
        ).cumprod()

        ax.plot(
            equity.index,
            equity,
            linewidth=1.5,
            label=strategy_name
        )

    ax.plot(
        buy_hold_equity.index,
        buy_hold_equity,
        color=WHITE,
        linestyle="--",
        linewidth=2,
        label="Buy & Hold"
    )

    ax.set_title(
        "Strategy Equity Curve Comparison"
    )

    ax.set_xlabel("Date")
    ax.set_ylabel("Growth of Initial ₹1")

    ax.legend(loc="best")
    style_time_axis(ax)

    fig.autofmt_xdate()
    fig.tight_layout()

    st.pyplot(
        fig,
        use_container_width=True
    )

    plt.close(fig)

    return_difference = (
        selected_performance["Total Return (%)"]
        - buy_hold_performance["Total Return (%)"]
    )

    comparison_word = (
        "outperformed"
        if return_difference >= 0
        else "underperformed"
    )

    st.markdown(
        f"**Interpretation:** The selected strategy "
        f"{comparison_word} Buy & Hold by "
        f"{abs(return_difference):.2f} percentage points "
        "in total historical return. The equity curve shows "
        "the growth path of one unit of initial capital under "
        "each strategy after the modelled transaction costs."
    )

    st.divider()

    # Drawdown

    st.subheader("Strategy Drawdown Comparison")

    fig, ax = plt.subplots(
        figsize=(15, 5)
    )

    ax.plot(
        strategy_drawdown.index,
        strategy_drawdown * 100,
        color=GREEN,
        linewidth=1.5,
        label="Selected Strategy"
    )

    ax.plot(
        buy_hold_drawdown.index,
        buy_hold_drawdown * 100,
        color=RED,
        linewidth=1.5,
        label="Buy & Hold"
    )

    ax.set_title(
        "Historical Drawdown Comparison"
    )

    ax.set_ylabel("Drawdown (%)")
    ax.set_xlabel("Date")

    ax.legend()
    style_time_axis(ax)

    fig.autofmt_xdate()
    fig.tight_layout()

    st.pyplot(
        fig,
        use_container_width=True
    )

    plt.close(fig)

    st.markdown(
        f"**Interpretation:** The selected strategy's maximum "
        f"drawdown was "
        f"{selected_performance['Maximum Drawdown (%)']:.2f}%, "
        f"compared with "
        f"{buy_hold_performance['Maximum Drawdown (%)']:.2f}% "
        "for Buy & Hold. A smaller absolute drawdown represents "
        "a less severe historical decline from an equity peak."
    )


# ============================================================
# TAB 4: TRADING SIGNALS AND TRADE LOG
# ============================================================

with tab4:

    st.header("Trading Signals")

    st.caption(
        "All entries and exits are simulated using the "
        "selected technical strategy."
    )

    if latest_position == 1:

        st.success(
            "CURRENT HISTORICAL POSITION: LONG / INVESTED"
        )

    else:

        st.info(
            "CURRENT HISTORICAL POSITION: CASH / NO POSITION"
        )

    st.markdown(
        f"**Interpretation:** The selected {selected_strategy} rules "
        f"currently indicate a "
        f"{'long' if latest_position == 1 else 'cash'} position "
        "at the latest observation. This is a modelled historical "
        "position and not an instruction to place a trade."
    )

    st.divider()

    # Recent signals

    st.subheader("Recent BUY and SELL Events")

    signal_events = pd.DataFrame({
        "Date": selected_backtest.index,
        "Close Price (₹)": selected_backtest["Close"].values,
        "Position Change": position_changes.values
    })

    signal_events["Signal"] = np.select(
        [
            signal_events["Position Change"] > 0,
            signal_events["Position Change"] < 0
        ],
        [
            "BUY / ENTER LONG",
            "SELL / EXIT TO CASH"
        ],
        default="NO CHANGE"
    )

    signal_events = signal_events[
        signal_events["Signal"] != "NO CHANGE"
    ].tail(25)

    if not signal_events.empty:

        st.dataframe(
            signal_events.set_index("Date").style.format({
                "Close Price (₹)": "₹{:,.2f}",
                "Position Change": "{:.0f}"
            }),
            use_container_width=True
        )

        recent_buys = (
            signal_events["Signal"] == "BUY / ENTER LONG"
        ).sum()

        recent_sells = (
            signal_events["Signal"] == "SELL / EXIT TO CASH"
        ).sum()

        st.markdown(
            f"**Interpretation:** The latest displayed event history "
            f"contains {recent_buys} buy entries and {recent_sells} "
            "sell exits. Green entry markers and red exit markers "
            "on the charts correspond to these position transitions."
        )

    else:

        st.info(
            "No entry or exit signals were generated."
        )

        st.markdown(
            "**Interpretation:** The strategy did not change "
            "its market exposure in the available sample."
        )

    st.divider()

    # Trade log

    st.subheader("Complete Historical Trade Log")

    if not selected_trades.empty:

        st.dataframe(
            selected_trades.style.format({
                "Entry Close (₹)": "₹{:,.2f}",
                "Exit / Last Close (₹)": "₹{:,.2f}",
                "Net Trade Return (%)": "{:.2f}%"
            }, na_rep="NA"),
            use_container_width=True,
            height=400
        )

        closed_trades = selected_trades[
            selected_trades["Trade Status"] == "CLOSED"
        ]

        open_trades = selected_trades[
            selected_trades["Trade Status"] == "OPEN"
        ]

        if not closed_trades.empty:

            average_return = closed_trades[
                "Net Trade Return (%)"
            ].mean()

            winning_trades = (
                closed_trades["Net Trade Return (%)"] > 0
            ).sum()

            st.markdown(
                f"**Interpretation:** The strategy has "
                f"{len(closed_trades)} completed trades and "
                f"{len(open_trades)} open positions. Its average "
                f"net return per completed trade is "
                f"{average_return:.2f}%. "
                f"{winning_trades} completed trades were profitable."
            )

        else:

            st.markdown(
                f"**Interpretation:** There are no completed "
                f"round-trip trades in the available sample. "
                f"The strategy has {len(open_trades)} open positions."
            )

        st.caption(
            "Trade returns include the transaction costs applied "
            "at entry and exit. The last open position is not "
            "treated as a completed trade."
        )

    else:

        st.info(
            "No completed trading history is available."
        )

        st.markdown(
            "**Interpretation:** The selected strategy has not "
            "generated a completed trading cycle in this sample."
        )


# ============================================================
# TAB 5: EXPORT RESULTS
# ============================================================

with tab5:

    st.header("Export Trading Analysis")

    st.write(
        "Download your daily prices, technical indicators, "
        "strategy results, trading signals and methodology "
        "in one Excel workbook."
    )

    comparison_export = comparison_table.copy()

    comparison_export.index.name = "Strategy"

    signal_export = signal_events.copy()

    export_buffer = io.BytesIO()

    with pd.ExcelWriter(
        export_buffer,
        engine="openpyxl"
    ) as writer:

        prices.to_excel(
            writer,
            sheet_name="Daily Prices"
        )

        indicators.to_excel(
            writer,
            sheet_name="Technical Indicators"
        )

        selected_backtest.to_excel(
            writer,
            sheet_name="Selected Strategy"
        )

        comparison_export.to_excel(
            writer,
            sheet_name="Strategy Comparison"
        )

        selected_trades.to_excel(
            writer,
            sheet_name="Trade Log",
            index=False
        )

        signal_export.to_excel(
            writer,
            sheet_name="Trading Signals",
            index=False
        )

        pd.DataFrame({
            "Parameter": [
                "Stock",
                "Ticker",
                "Strategy",
                "Start Date",
                "End Date",
                "Fast Period",
                "Slow Period",
                "RSI Period",
                "RSI Oversold",
                "RSI Overbought",
                "Transaction Cost (bps per side)",
                "Annual Risk-Free Rate (%)",
                "Execution Convention"
            ],

            "Value": [
                selected_stock,
                ticker,
                selected_strategy,
                str(prices.index.min().date()),
                str(prices.index.max().date()),
                fast_window,
                slow_window,
                rsi_period,
                oversold,
                overbought,
                transaction_cost_bps,
                risk_free_rate,
                "Position shifted by one trading session"
            ]

        }).to_excel(
            writer,
            sheet_name="Methodology",
            index=False
        )

    export_buffer.seek(0)

    st.download_button(
        label="Download Complete Trading Analysis (Excel)",
        data=export_buffer.getvalue(),
        file_name=(
            f"Algorithmic_Trading_"
            f"{ticker.replace('.', '_')}.xlsx"
        ),
        mime=(
            "application/vnd.openxmlformats-officedocument."
            "spreadsheetml.sheet"
        ),
        use_container_width=True
    )

    st.markdown(
        "**Interpretation:** The exported workbook contains the "
        "historical price data, calculated indicators, trading "
        "positions, strategy returns, trade history and model "
        "assumptions. It allows the historical results to be "
        "reviewed outside the Streamlit application."
    )

    st.warning(
        "Backtest results are historical simulations, not "
        "predictions or guaranteed returns. Brokerage, statutory "
        "taxes, slippage, market impact and real-world execution "
        "constraints are not fully modelled."
    )


# ============================================================
# END OF ALGORITHMIC TRADING DASHBOARD
# ============================================================
