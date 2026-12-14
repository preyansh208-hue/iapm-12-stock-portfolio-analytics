from pathlib import Path
import pandas as pd


# Locate the main project folder
PROJECT_ROOT = Path(__file__).resolve().parents[1]

# Locate the Excel dataset
DATA_FILE = PROJECT_ROOT / "data" / "12 Stocks data.xlsx"


def load_monthly_returns():

    # Check whether the Excel file exists
    if not DATA_FILE.exists():
        raise FileNotFoundError(
            f"Excel file not found: {DATA_FILE}"
        )

    # Read the first worksheet
    data = pd.read_excel(
        DATA_FILE,
        sheet_name=0
    )

    # Clean column names
    data.columns = data.columns.astype(str).str.strip()

    # Check the date column
    if "Stock" not in data.columns:
        raise ValueError(
            "Expected a date column named 'Stock'."
        )

    # Convert Stock column into Date column
    data = data.rename(
        columns={"Stock": "Date"}
    )

    # Convert dates into datetime format
    data["Date"] = pd.to_datetime(
        data["Date"],
        errors="coerce"
    )

    # Set Date as the index
    data = (
        data.dropna(subset=["Date"])
        .set_index("Date")
        .sort_index()
    )

    # Convert stock returns into numeric values
    data = data.apply(
        pd.to_numeric,
        errors="coerce"
    )

    # Validate the dataset
    if data.shape[1] != 12:
        raise ValueError(
            f"Expected 12 stocks, found {data.shape[1]}."
        )

    if data.empty or data.isna().any().any():
        raise ValueError(
            "The dataset contains missing or invalid values."
        )

    if data.index.duplicated().any():
        raise ValueError(
            "Duplicate dates found in the dataset."
        )

    return data