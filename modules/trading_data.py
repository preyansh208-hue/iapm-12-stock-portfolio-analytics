
import pandas as pd
import numpy as np
import yfinance as yf


# ============================================================
# 1. OUR 12-STOCK TRADING UNIVERSE
# ============================================================

STOCK_UNIVERSE = {
    "TCS": "TCS.NS",
    "Reliance Industries": "RELIANCE.NS",
    "ITC": "ITC.NS",
    "Larsen & Toubro": "LT.NS",
    "Polycab": "POLYCAB.NS",
    "Indian Hotels": "INDHOTEL.NS",
    "Dixon Technologies": "DIXON.NS",
    "Astral": "ASTRAL.NS",
    "Cera Sanitaryware": "CERA.NS",
    "TD Power Systems": "TDPOWERSYS.NS",
    "Birlasoft": "BSOFT.NS",
    "Greenlam": "GREENLAM.NS",
}


# ============================================================
# 2. DOWNLOAD DAILY HISTORICAL PRICES
# ============================================================

def download_daily_prices(ticker, start_date, end_date):

    start = pd.Timestamp(start_date)
    end = pd.Timestamp(end_date)

    if start >= end:
        raise ValueError(
            "Start date must be earlier than end date."
        )

    # Yahoo Finance treats the end date as exclusive.
    # Add one day so the selected end date is included.

    end_exclusive = end + pd.Timedelta(days=1)

    prices = yf.download(
        tickers=ticker,
        start=start.strftime("%Y-%m-%d"),
        end=end_exclusive.strftime("%Y-%m-%d"),
        interval="1d",
        auto_adjust=True,
        actions=False,
        progress=False,
        threads=False,
        timeout=30,
        multi_level_index=False
    )

    if prices is None or prices.empty:
        raise ValueError(
            f"No daily market data received for {ticker}. "
            "Check the ticker, dates or Yahoo Finance availability."
        )

    # Handle MultiIndex columns if returned by the provider.

    if isinstance(prices.columns, pd.MultiIndex):

        for level in range(prices.columns.nlevels):

            values = prices.columns.get_level_values(level)

            if ticker in values:

                prices = prices.xs(
                    ticker,
                    axis=1,
                    level=level
                )

                break

        if isinstance(prices.columns, pd.MultiIndex):

            prices.columns = prices.columns.get_level_values(0)

    prices.columns = [
        str(column).strip().title()
        for column in prices.columns
    ]

    # Auto-adjusted Close is preferred.
    if "Close" not in prices.columns:

        if "Adj Close" in prices.columns:
            prices = prices.rename(
                columns={"Adj Close": "Close"}
            )

        else:
            raise ValueError(
                "Yahoo Finance did not return a Close price column."
            )

    prices.index = pd.to_datetime(prices.index)

    if prices.index.tz is not None:
        prices.index = prices.index.tz_localize(None)

    prices.index.name = "Date"

    prices = prices.sort_index()

    prices = prices[
        ~prices.index.duplicated(keep="last")
    ]

    # Convert price and volume fields into numeric values.

    for column in [
        "Open",
        "High",
        "Low",
        "Close",
        "Volume"
    ]:

        if column in prices.columns:

            prices[column] = pd.to_numeric(
                prices[column],
                errors="coerce"
            )

        else:

            prices[column] = np.nan

    prices = prices.dropna(
        subset=["Close"]
    )

    if prices.empty:
        raise ValueError(
            "No valid closing prices are available."
        )

    if (prices["Close"] <= 0).any():
        raise ValueError(
            "Invalid non-positive closing prices detected."
        )

    prices.attrs["price_basis"] = (
        "Yahoo Finance auto-adjusted OHLC prices"
    )

    return prices[
        ["Open", "High", "Low", "Close", "Volume"]
    ]


# ============================================================
# 3. LOAD AN UPLOADED DAILY PRICE FILE
# ============================================================

def load_uploaded_prices(uploaded_file):

    filename = uploaded_file.name.lower()

    if filename.endswith(".csv"):

        raw = pd.read_csv(uploaded_file)

    elif filename.endswith((".xlsx", ".xls")):

        raw = pd.read_excel(uploaded_file)

    else:

        raise ValueError(
            "Please upload a CSV or Excel file."
        )

    raw.columns = [
        str(col).strip()
        for col in raw.columns
    ]

    # Match columns without depending on capitalization.

    column_lookup = {
        str(col).strip().lower(): col
        for col in raw.columns
    }

    date_candidates = [
        "date",
        "datetime",
        "timestamp"
    ]

    date_col = next(
        (
            column_lookup[name]
            for name in date_candidates
            if name in column_lookup
        ),
        None
    )

    # Prefer adjusted close if supplied.

    close_candidates = [
        "adj close",
        "adjusted close",
        "close",
        "closing price"
    ]

    close_col = next(
        (
            column_lookup[name]
            for name in close_candidates
            if name in column_lookup
        ),
        None
    )

    if date_col is None or close_col is None:

        raise ValueError(
            "The file must contain a Date column and "
            "a Close or Adjusted Close column."
        )

    result = pd.DataFrame()

    result["Date"] = pd.to_datetime(
        raw[date_col],
        errors="coerce"
    )

    result["Close"] = pd.to_numeric(
        raw[close_col],
        errors="coerce"
    )

    # Optional OHLCV columns.

    for field in [
        "Open",
        "High",
        "Low",
        "Volume"
    ]:

        source_col = column_lookup.get(
            field.lower()
        )

        if source_col is not None:

            result[field] = pd.to_numeric(
                raw[source_col],
                errors="coerce"
            )

        else:

            result[field] = np.nan

    result = result.dropna(
        subset=["Date", "Close"]
    )

    result = result.sort_values("Date")

    result = result.drop_duplicates(
        subset=["Date"],
        keep="last"
    )

    result = result.set_index("Date")

    result.index.name = "Date"

    if result.empty:
        raise ValueError(
            "No valid daily price observations found."
        )

    if (result["Close"] <= 0).any():
        raise ValueError(
            "Non-positive closing prices found."
        )

    result.attrs["price_basis"] = (
        "Adjusted Close uploaded"
        if close_col.lower() in [
            "adj close",
            "adjusted close"
        ]
        else "Close uploaded; adjustment status not verified"
    )

    return result[
        ["Open", "High", "Low", "Close", "Volume"]
    ]
