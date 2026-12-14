
from pathlib import Path
import pandas as pd


# Project location
PROJECT_ROOT = Path(__file__).resolve().parents[1]

# Banking Excel workbook
DATA_FILE = PROJECT_ROOT / "data" / "Combined Data.xlsx"


# Percentage fields in the banking dataset
PERCENT_COLUMNS = [
    "ROA (%)",
    "ROE (%)",
    "NIM (%)",
    "Cost-to-Income (%)",
    "GNPA (%)",
    "NNPA (%)",
    "CRAR (%)",
    "CET1 (%)",
    "Loan-to-Deposit (%)",
    "LCR (%)",
    "Annual Stock Return (%)",
    "Stock Volatility (%)",
]


def load_banking_data():

    # Check whether the workbook exists
    if not DATA_FILE.exists():
        raise FileNotFoundError(
            f"Banking workbook not found: {DATA_FILE}. "
            "Place Combined Data.xlsx inside the data folder."
        )

    # Read the Excel worksheet
    data = pd.read_excel(
        DATA_FILE,
        sheet_name="Sheet1",
        header=1
    )

    # Clean column names
    data.columns = data.columns.astype(str).str.strip()

    # Remove completely empty Excel columns
    data = data.loc[
        :,
        ~data.columns.str.match(r"^Unnamed", case=False)
    ]

    # Required fields
    required_columns = [
        "Bank",
        "Fiscal Year",
        "Total Assets (₹ Cr)",
        "Total Deposits (₹ Cr)",
        "Gross Advances (₹ Cr)",
        "Net Profit (₹ Cr)",
    ]

    missing_columns = [
        col for col in required_columns
        if col not in data.columns
    ]

    if missing_columns:
        raise ValueError(
            "Missing required columns: "
            + ", ".join(missing_columns)
        )

    # Clean bank and financial-year names
    data["Bank"] = (
        data["Bank"].astype("string").str.strip()
    )

    data["Fiscal Year"] = (
        data["Fiscal Year"].astype("string").str.strip()
    )

    # Remove blank separator rows and repeated headers
    valid_year = data["Fiscal Year"].str.contains(
        r"FY\s*\d{4}-\d{2}",
        case=False,
        na=False
    )

    valid_bank = (
        data["Bank"].notna()
        & data["Bank"].str.lower().ne("bank")
    )

    data = data.loc[
        valid_bank & valid_year
    ].copy()

    # Standardise fiscal-year labels
    data["Fiscal Year"] = (
        data["Fiscal Year"]
        .str.replace(r"\s+", "", regex=True)
        .str.upper()
    )

    # Convert financial measures into numeric values
    excluded_columns = {
        "Bank",
        "Fiscal Year",
        "Source Checked?",
        "Notes"
    }

    for col in data.columns:
        if col not in excluded_columns:
            data[col] = pd.to_numeric(
                data[col],
                errors="coerce"
            )

    # Standardise percentage units for Citi Bank
    # and Karur Vyasa.
    #
    # Their percentage fields are stored in percentage
    # points, whereas most other banks use decimal fractions.
    # Example:
    # 2.49 becomes 0.0249 internally, meaning 2.49%.

    percentage_point_banks = [
        "Citi Bank",
        "Karur Vyasa"
    ]

    scale_mask = data["Bank"].isin(
        percentage_point_banks
    )

    existing_percentage_columns = [
        col for col in PERCENT_COLUMNS
        if col in data.columns
    ]

    data.loc[
        scale_mask,
        existing_percentage_columns
    ] = (
        data.loc[
            scale_mask,
            existing_percentage_columns
        ] / 100
    )

    # Sort financial years chronologically
    data["_Year_Order"] = (
        data["Fiscal Year"]
        .str.extract(r"FY(\d{4})")[0]
        .astype(int)
    )

    data = data.sort_values(
        ["_Year_Order", "Bank"]
    ).reset_index(drop=True)

    # Check for duplicate bank-year records
    duplicates = data.duplicated(
        subset=["Bank", "Fiscal Year"],
        keep=False
    )

    if duplicates.any():
        duplicate_rows = data.loc[
            duplicates,
            ["Bank", "Fiscal Year"]
        ]

        raise ValueError(
            "Duplicate bank-year records found:\n"
            + duplicate_rows.to_string(index=False)
        )

    data = data.drop(
        columns=["_Year_Order"]
    )

    return data
