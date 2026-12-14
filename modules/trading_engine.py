
import numpy as np
import pandas as pd


STRATEGIES = [
    "SMA Crossover",
    "EMA Crossover",
    "RSI Mean Reversion",
    "MACD Crossover"
]


# ============================================================
# 1. TECHNICAL INDICATORS
# ============================================================

def calculate_indicators(
    prices,
    fast_window=20,
    slow_window=50,
    rsi_period=14
):

    result = prices.copy()

    close = result["Close"]

    # Simple Moving Averages

    result["SMA_Fast"] = close.rolling(
        window=fast_window
    ).mean()

    result["SMA_Slow"] = close.rolling(
        window=slow_window
    ).mean()

    # Exponential Moving Averages

    result["EMA_Fast"] = close.ewm(
        span=fast_window,
        adjust=False
    ).mean()

    result["EMA_Slow"] = close.ewm(
        span=slow_window,
        adjust=False
    ).mean()

    # RSI using Wilder-style exponential smoothing

    change = close.diff()

    gain = change.clip(lower=0)
    loss = -change.clip(upper=0)

    average_gain = gain.ewm(
        alpha=1 / rsi_period,
        min_periods=rsi_period,
        adjust=False
    ).mean()

    average_loss = loss.ewm(
        alpha=1 / rsi_period,
        min_periods=rsi_period,
        adjust=False
    ).mean()

    rs = average_gain / average_loss.replace(
        0,
        np.nan
    )

    rsi = 100 - (100 / (1 + rs))

    rsi = rsi.mask(
        (average_loss == 0) & (average_gain > 0),
        100
    )

    rsi = rsi.mask(
        (average_loss == 0) & (average_gain == 0),
        50
    )

    result["RSI"] = rsi

    # MACD: 12-period EMA - 26-period EMA

    ema_12 = close.ewm(
        span=12,
        min_periods=12,
        adjust=False
    ).mean()

    ema_26 = close.ewm(
        span=26,
        min_periods=26,
        adjust=False
    ).mean()

    result["MACD"] = ema_12 - ema_26

    result["MACD_Signal"] = result["MACD"].ewm(
        span=9,
        min_periods=9,
        adjust=False
    ).mean()

    result["MACD_Histogram"] = (
        result["MACD"] - result["MACD_Signal"]
    )

    return result


# ============================================================
# 2. GENERATE TRADING POSITIONS
# ============================================================

def generate_positions(
    indicators,
    strategy,
    fast_window=20,
    slow_window=50,
    oversold=30,
    overbought=70
):

    if strategy == "SMA Crossover":

        raw_position = (
            indicators["SMA_Fast"]
            > indicators["SMA_Slow"]
        ).astype(float)

    elif strategy == "EMA Crossover":

        raw_position = (
            indicators["EMA_Fast"]
            > indicators["EMA_Slow"]
        ).astype(float)

    elif strategy == "MACD Crossover":

        raw_position = (
            indicators["MACD"]
            > indicators["MACD_Signal"]
        ).astype(float)

    elif strategy == "RSI Mean Reversion":

        # Enter when RSI is at/below oversold.
        # Exit when RSI reaches/exceeds overbought.

        state = 0.0
        values = []

        for rsi_value in indicators["RSI"]:

            if pd.notna(rsi_value):

                if state == 0 and rsi_value <= oversold:

                    state = 1.0

                elif state == 1 and rsi_value >= overbought:

                    state = 0.0

            values.append(state)

        raw_position = pd.Series(
            values,
            index=indicators.index,
            dtype=float
        )

    else:

        raise ValueError(
            f"Unsupported strategy: {strategy}"
        )

    # IMPORTANT:
    # Shift the signal by one trading day.
    # A signal generated at today's close is used
    # to establish exposure on the next trading day.
    # This avoids using today's completed return
    # with a signal that was only known at today's close.

    actual_position = (
        raw_position
        .shift(1)
        .fillna(0)
        .astype(float)
    )

    return raw_position, actual_position


# ============================================================
# 3. BACKTEST A STRATEGY
# ============================================================

def run_backtest(
    indicators,
    strategy,
    fast_window=20,
    slow_window=50,
    oversold=30,
    overbought=70,
    transaction_cost_bps=10
):

    raw_signal, position = generate_positions(
        indicators,
        strategy,
        fast_window,
        slow_window,
        oversold,
        overbought
    )

    close = indicators["Close"]

    asset_returns = close.pct_change().fillna(0)

    # Turnover measures changes in market exposure.
    # Entry and exit transactions both generate costs.

    turnover = position.diff().abs().fillna(0)

    if len(turnover) > 0:

        turnover.iloc[0] = abs(
            position.iloc[0]
        )

    cost_rate = (
        transaction_cost_bps / 10000
    )

    transaction_cost = turnover * cost_rate

    strategy_returns = (
        position * asset_returns
        - transaction_cost
    )

    # Buy and Hold benchmark:
    # One initial purchase cost.
    # Position remains invested through the sample.

    buy_hold_turnover = pd.Series(
        0.0,
        index=indicators.index
    )

    if len(buy_hold_turnover) > 0:

        buy_hold_turnover.iloc[0] = 1.0

    buy_hold_returns = (
        asset_returns
        - buy_hold_turnover * cost_rate
    )

    output = pd.DataFrame({
        "Close": close,
        "Asset Return": asset_returns,
        "Raw Signal": raw_signal,
        "Position": position,
        "Turnover": turnover,
        "Transaction Cost": transaction_cost,
        "Strategy Return": strategy_returns,
        "Buy & Hold Return": buy_hold_returns
    })

    return output


# ============================================================
# 4. BUILD TRADE LOG
# ============================================================

def build_trade_log(backtest):

    position = backtest["Position"]

    strategy_returns = backtest["Strategy Return"]

    close = backtest["Close"]

    changes = position.diff()

    if len(changes) > 0:

        changes.iloc[0] = position.iloc[0]

    entry_dates = list(
        changes[changes > 0].index
    )

    exit_dates = list(
        changes[changes < 0].index
    )

    records = []

    used_exits = set()

    for entry in entry_dates:

        possible_exits = [
            exit_date
            for exit_date in exit_dates
            if exit_date > entry
            and exit_date not in used_exits
        ]

        if possible_exits:

            exit_date = possible_exits[0]

            used_exits.add(exit_date)

            status = "CLOSED"

        else:

            exit_date = close.index[-1]

            status = "OPEN"

        trade_returns = strategy_returns.loc[
            entry:exit_date
        ]

        trade_return = (
            (1 + trade_returns).prod() - 1
        ) * 100

        duration = int(
            (
                position.loc[entry:exit_date] == 1
            ).sum()
        )

        records.append({
            "Entry Date": entry,
            "Exit Date": (
                exit_date if status == "CLOSED"
                else pd.NaT
            ),
            "Last Observation": exit_date,
            "Trade Status": status,
            "Trading Days Held": duration,
            "Entry Close (₹)": close.loc[entry],
            "Exit / Last Close (₹)": close.loc[exit_date],
            "Net Trade Return (%)": trade_return
        })

    columns = [
        "Entry Date",
        "Exit Date",
        "Last Observation",
        "Trade Status",
        "Trading Days Held",
        "Entry Close (₹)",
        "Exit / Last Close (₹)",
        "Net Trade Return (%)"
    ]

    return pd.DataFrame(
        records,
        columns=columns
    )


# ============================================================
# 5. PERFORMANCE METRICS
# ============================================================

def calculate_performance_metrics(
    daily_returns,
    positions,
    trades,
    risk_free_rate=0
):

    daily_returns = daily_returns.dropna()

    if daily_returns.empty:

        raise ValueError(
            "No returns are available for performance analysis."
        )

    equity = (
        1 + daily_returns
    ).cumprod()

    total_return = equity.iloc[-1] - 1

    # Approximate trading-year convention: 252 sessions.

    annual_trading_days = 252

    years = len(daily_returns) / annual_trading_days

    if equity.iloc[-1] > 0 and years > 0:

        cagr = (
            equity.iloc[-1] ** (1 / years)
        ) - 1

    else:

        cagr = np.nan

    annual_volatility = (
        daily_returns.std(ddof=1)
        * np.sqrt(annual_trading_days)
    )

    if annual_volatility > 0:

        sharpe_ratio = (
            daily_returns.mean() * annual_trading_days
            - risk_free_rate
        ) / annual_volatility

    else:

        sharpe_ratio = np.nan

    drawdown = (
        equity / equity.cummax()
    ) - 1

    max_drawdown = drawdown.min()

    if not trades.empty:

        closed_trades = trades[
            trades["Trade Status"] == "CLOSED"
        ]

    else:

        closed_trades = pd.DataFrame()

    if not closed_trades.empty:

        trade_returns = closed_trades[
            "Net Trade Return (%)"
        ]

        win_rate = (
            trade_returns > 0
        ).mean() * 100

        gross_profit = trade_returns[
            trade_returns > 0
        ].sum()

        gross_loss = abs(
            trade_returns[trade_returns < 0].sum()
        )

        if gross_loss > 0:

            profit_factor = (
                gross_profit / gross_loss
            )

        elif gross_profit > 0:

            profit_factor = np.inf

        else:

            profit_factor = np.nan

    else:

        win_rate = np.nan
        profit_factor = np.nan

    exposure = positions.mean() * 100

    return {
        "Total Return (%)": total_return * 100,
        "CAGR (%)": cagr * 100,
        "Annualised Volatility (%)": annual_volatility * 100,
        "Sharpe Ratio": sharpe_ratio,
        "Maximum Drawdown (%)": max_drawdown * 100,
        "Market Exposure (%)": exposure,
        "Completed Trades": len(closed_trades),
        "Win Rate (%)": win_rate,
        "Profit Factor": profit_factor
    }
