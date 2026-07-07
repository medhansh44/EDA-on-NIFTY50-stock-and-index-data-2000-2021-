"""NIFTY 50 EDA: aligned warm-up/common periods and revised Phase 2."""

from pathlib import Path
import math
import re
import shutil
import textwrap

import matplotlib

matplotlib.use("Agg")

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd

from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle


# =============================================================================
# PATH CONFIGURATION
# =============================================================================

# Keep this Python script and the three CSV files in the same folder.
# Change only the filenames below if your local names are different.
STOCK_DATA_PATH = Path(
    r"/Users/medh/Desktop/untitled folder/NIFTY50_all.csv"
)

SECTOR_DATA_PATH = Path(
    r"/Users/medh/Desktop/untitled folder/nifty50_sector_list.csv"
)

INDEX_DATA_PATH = Path(
    r"/Users/medh/Desktop/untitled folder/NIFTY 50 Index.csv"
)

PROCESSED_DATASET_PATH = Path(
    r"/Users/medh/Desktop/untitled folder/NIFTY50_output/NIFTY50_processed.csv"
)

PHASE1_TABLES_DIR = Path(
    r"/Users/medh/Desktop/untitled folder/NIFTY50_output/phase1_tables"
)

PHASE2_PLOTS_DIR = Path(
    r"/Users/medh/Desktop/untitled folder/NIFTY50_output/phase2_plots"
)

PHASE2_TABLES_DIR = Path(
    r"/Users/medh/Desktop/untitled folder/NIFTY50_output/phase2_tables"
)

# Phase 1 retains a warm-up period so rolling indicators are fully formed.
WARMUP_START = pd.Timestamp("2010-11-04")

# All reported Phase 2 performance, risk, trend and comparison results use
# this fully aligned common period.
ANALYSIS_START = pd.Timestamp("2011-08-22")
PROJECT_END = pd.Timestamp("2021-04-30")

ROLLING_WINDOW = 21
ROLLING_MIN_PERIODS = 15

PLOT_DPI = 130
MAX_LINE_POINTS = 800

# Consistent plot defaults improve readability across every analysis without
# changing any calculation, table, analytical period or execution order.
plt.rcParams.update(
    {
        "font.size": 9,
        "axes.titlesize": 12,
        "axes.labelsize": 10,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "legend.fontsize": 8,
        "figure.titlesize": 14,
        "axes.titlepad": 12,
        "axes.labelpad": 8,
        "savefig.facecolor": "white",
    }
)


# False:
# Save the core Phase 2 summary tables only.
#
# True:
# Also save weekly, monthly and annual return tables,
# plus stock and sector correlation matrices.
SAVE_DETAILED_TABLES = False


# =============================================================================
# PRICE-TREND SCOPE: BANKING AND AUTOMOBILE STOCKS
# =============================================================================

BANK_SYMBOLS = [
    "AXISBANK",
    "HDFCBANK",
    "ICICIBANK",
    "INDUSINDBK",
    "KOTAKBANK",
    "SBIN",
]

AUTOMOBILE_SYMBOLS = [
    "BAJAJ-AUTO",
    "EICHERMOT",
    "HEROMOTOCO",
    "M&M",
    "MARUTI",
    "TATAMOTORS",
]

DEMONETIZATION_EVENT_START = pd.Timestamp("2016-10-08")
DEMONETIZATION_EVENT_END = pd.Timestamp("2017-01-08")
DEMONETIZATION_ANNOUNCEMENT = pd.Timestamp("2016-11-08")
DEMONETIZATION_RESPONSE_DAY = pd.Timestamp("2016-11-09")

DEMONETIZATION_BASELINE_START = pd.Timestamp("2015-10-08")
DEMONETIZATION_BASELINE_END = pd.Timestamp("2016-10-07")


# =============================================================================
# COMPLETE TICKER-RENAME MAPPING
# =============================================================================

TICKER_RENAME_MAP = {
    "ZEETELE": "ZEEL",
    "HEROHONDA": "HEROMOTOCO",
    "HINDALC0": "HINDALCO",
    "HINDLEVER": "HINDUNILVR",
    "INFOSYSTCH": "INFY",
    "KOTAKMAH": "KOTAKBANK",
    "TELCO": "TATAMOTORS",
    "UTIBANK": "AXISBANK",
    "TISCO": "TATASTEEL",
    "BHARTI": "BHARTIARTL",
    "JSWSTL": "JSWSTEEL",
    "MUNDRAPORT": "ADANIPORTS",
    "SESAGOA": "VEDL",
    "SSLT": "VEDL",
    "UNIPHOS": "UPL",
    "BAJAUTOFIN": "BAJFINANCE",
}


# BAJAJ-AUTO and BAJAJFINSV are separate companies.
# They must not be included in the rename mapping.


MANUAL_COMPANY_NAMES = {
    "BPCL": "Bharat Petroleum Corporation Ltd.",
    "GAIL": "GAIL (India) Ltd.",
    "IOC": "Indian Oil Corporation Ltd.",
    "BRITANNIA": "Britannia Industries Ltd.",
    "HDFC": "Housing Development Finance Corporation Ltd.",
    "INDUSINDBK": "IndusInd Bank Ltd.",
    "HEROMOTOCO": "Hero MotoCorp Ltd.",
    "TATAMOTORS": "Tata Motors Ltd.",
    "SHREECEM": "Shree Cement Ltd.",
    "VEDL": "Vedanta Ltd.",
    "UPL": "UPL Ltd.",
    "ZEEL": "Zee Entertainment Enterprises Ltd.",
}


MANUAL_SECTORS = {
    "BPCL": "Oil Gas & Consumable Fuels",
    "GAIL": "Oil Gas & Consumable Fuels",
    "IOC": "Oil Gas & Consumable Fuels",
    "BRITANNIA": "Fast Moving Consumer Goods",
    "HDFC": "Financial Services",
    "INDUSINDBK": "Financial Services",
    "HEROMOTOCO": "Automobile and Auto Components",
    "TATAMOTORS": "Automobile and Auto Components",
    "SHREECEM": "Construction Materials",
    "VEDL": "Metals & Mining",
    "UPL": "Chemicals",
    "ZEEL": "Media",
}


STOCK_REQUIRED = {
    "Date",
    "Symbol",
    "Series",
    "Prev Close",
    "Open",
    "High",
    "Low",
    "Last",
    "Close",
    "VWAP",
    "Volume",
    "Turnover",
    "Trades",
    "Deliverable Volume",
    "%Deliverble",
}


FINAL_COLUMNS = [
    "Date",
    "Symbol",
    "Company_Name",
    "Sector",
    "Open",
    "High",
    "Low",
    "Close",
    "Prev Close",
    "Last",
    "VWAP",
    "Volume",
    "Turnover",
    "Trades",
    "Deliverable Volume",
    "%Deliverble",
    "Daily_Return",
    "MA_50",
    "MA_100",
    "MA_200",
    "Rolling_Vol_21d",
    "Index_Close",
    "Index_Return",
    "Index_Rolling_Vol",
    "Beta",
]


# =============================================================================
# GENERAL HELPER FUNCTIONS
# =============================================================================

def mkdir(path: Path) -> None:
    """Create a directory and its parent directories."""

    path.mkdir(
        parents=True,
        exist_ok=True,
    )


def save_csv(
    df: pd.DataFrame,
    path: Path,
    index: bool = False,
) -> None:
    """Save a dataframe after creating the output directory."""

    mkdir(path.parent)

    df.to_csv(
        path,
        index=index,
    )


def improve_plot_readability(fig: plt.Figure) -> None:
    """Apply consistent spacing and text sizing before any figure is saved."""

    try:
        fig.align_xlabels()
        fig.align_ylabels()
    except (AttributeError, ValueError):
        pass

    for axis in fig.axes:
        axis.tick_params(axis="both", which="major", labelsize=8, pad=4)
        axis.tick_params(axis="both", which="minor", labelsize=7, pad=3)
        axis.xaxis.get_offset_text().set_fontsize(8)
        axis.yaxis.get_offset_text().set_fontsize(8)

        for label in axis.get_xticklabels() + axis.get_yticklabels():
            label.set_clip_on(False)


def save_plot(
    fig: plt.Figure,
    path: Path,
) -> None:
    """Save a high-resolution figure with extra padding, then close it."""

    mkdir(path.parent)
    improve_plot_readability(fig)
    fig.canvas.draw()

    fig.savefig(
        path,
        dpi=PLOT_DPI,
        bbox_inches="tight",
        pad_inches=0.30,
        facecolor="white",
    )

    plt.close(fig)


def check_columns(
    df: pd.DataFrame,
    required: set[str],
    dataset_name: str,
) -> None:
    """Stop execution if required columns are missing."""

    missing = sorted(
        required - set(df.columns)
    )

    if missing:
        raise ValueError(
            f"{dataset_name} is missing columns: {missing}"
        )


def safe_filename(text: str) -> str:
    """Convert a sector name into a filesystem-safe filename."""

    cleaned = re.sub(
        r"[^A-Za-z0-9_.-]+",
        "_",
        str(text),
    ).strip("_")

    return cleaned or "unnamed"


def wrap_plot_label(text: str, width: int = 26) -> str:
    """Wrap long categorical labels so they remain readable in saved plots."""

    return textwrap.fill(
        str(text),
        width=width,
        break_long_words=False,
        break_on_hyphens=False,
    )


def downsample(
    df: pd.DataFrame,
) -> pd.DataFrame:
    """
    Reduce only the number of plotted observations.

    This does not change the analytical dataset.
    """

    if len(df) <= MAX_LINE_POINTS:
        return df

    step = max(
        1,
        math.ceil(
            len(df) / MAX_LINE_POINTS
        ),
    )

    return df.iloc[::step]


def compound_return(
    values: pd.Series,
) -> float:
    """Compound a series of daily returns."""

    values = values.dropna()

    if values.empty:
        return np.nan

    return float(
        (1 + values).prod() - 1
    )


def annualized_return(
    values: pd.Series,
) -> float:
    """Calculate annualized geometric return."""

    values = values.dropna()

    if values.empty:
        return np.nan

    wealth = float(
        (1 + values).prod()
    )

    if wealth <= 0:
        return np.nan

    return (
        wealth ** (252 / len(values))
        - 1
    )


def max_drawdown(
    values: pd.Series,
) -> float:
    """Calculate maximum drawdown from a daily-return series."""

    values = values.dropna()

    if values.empty:
        return np.nan

    wealth = (
        1 + values
    ).cumprod()

    drawdown = (
        wealth / wealth.cummax()
        - 1
    )

    return float(
        drawdown.min()
    )




# =============================================================================
# PHASE 1: TICKER-MAPPING AUDIT
# =============================================================================

def ticker_mapping_audit(
    raw: pd.DataFrame,
) -> pd.DataFrame:
    """
    Create a table showing every historical ticker,
    its canonical ticker and the coverage of both symbols.
    """

    rows = []

    for old_symbol, canonical_symbol in TICKER_RENAME_MAP.items():

        old_rows = raw.loc[
            raw["Symbol"] == old_symbol
        ]

        canonical_rows = raw.loc[
            raw["Symbol"] == canonical_symbol
        ]

        rows.append(
            {
                "Old_Symbol":
                    old_symbol,

                "Canonical_Symbol":
                    canonical_symbol,

                "Old_Symbol_Rows":
                    len(old_rows),

                "Old_First_Date":
                    old_rows["Date"].min(),

                "Old_Last_Date":
                    old_rows["Date"].max(),

                "Canonical_Rows_Already_Present":
                    len(canonical_rows),

                "Canonical_First_Date_Already_Present":
                    canonical_rows["Date"].min(),

                "Canonical_Last_Date_Already_Present":
                    canonical_rows["Date"].max(),
            }
        )

    return (
        pd.DataFrame(rows)
        .sort_values(
            [
                "Canonical_Symbol",
                "Old_Symbol",
            ]
        )
        .reset_index(drop=True)
    )


# =============================================================================
# PHASE 1: INDEX PREPARATION
# =============================================================================

def prepare_index() -> pd.DataFrame:
    """Load the NIFTY 50 index over the Phase 1 warm-up period."""

    index_df = pd.read_csv(INDEX_DATA_PATH)
    index_df.columns = index_df.columns.astype(str).str.strip()

    check_columns(index_df, {"Date", "Close"}, "Index dataset")

    index_df["Date"] = pd.to_datetime(index_df["Date"], errors="coerce")
    index_df["Close"] = pd.to_numeric(index_df["Close"], errors="coerce")

    if index_df["Date"].isna().any():
        raise ValueError("Index dataset contains invalid dates.")

    index_df = index_df.loc[
        index_df["Date"].between(WARMUP_START, PROJECT_END)
    ].copy()

    index_df = (
        index_df.sort_values("Date")
        .drop_duplicates("Date")
        .reset_index(drop=True)
    )

    if index_df.empty:
        raise ValueError("No index observations exist in the warm-up period.")

    if index_df["Date"].min() != WARMUP_START:
        raise ValueError(
            "The index warm-up period does not begin on 4 November 2010."
        )

    if index_df["Date"].max() != PROJECT_END:
        raise ValueError(
            "The index dataset does not extend through 30 April 2021."
        )

    index_df["Index_Return"] = index_df["Close"].pct_change(fill_method=None)
    index_df["Index_Rolling_Vol"] = (
        index_df["Index_Return"]
        .rolling(ROLLING_WINDOW, min_periods=ROLLING_MIN_PERIODS)
        .std()
    )

    return index_df[
        ["Date", "Close", "Index_Return", "Index_Rolling_Vol"]
    ].rename(columns={"Close": "Index_Close"})


# =============================================================================
# PHASE 1: DELIVERY-DATA CLEANING
# =============================================================================

def clean_delivery(
    df: pd.DataFrame,
) -> tuple[pd.DataFrame, dict[str, int]]:
    """Validate and repair delivery-volume information."""

    df = df.copy()

    valid_volume = (
        df["Volume"] > 0
    )

    both_present = (
        valid_volume
        & df["Deliverable Volume"].notna()
        & df["%Deliverble"].notna()
    )

    implied_percentage = (
        df["Deliverable Volume"]
        / df["Volume"]
    )

    inconsistent = (
        both_present
        & (
            (
                df["Deliverable Volume"]
                > df["Volume"]
            )
            | (
                (
                    implied_percentage
                    - df["%Deliverble"]
                ).abs()
                > 0.005
            )
        )
    )

    repairable = (
        inconsistent
        & df["%Deliverble"].between(
            0,
            1,
            inclusive="both",
        )
    )

    df.loc[
        repairable,
        "Deliverable Volume",
    ] = np.rint(
        df.loc[
            repairable,
            "Volume",
        ]
        * df.loc[
            repairable,
            "%Deliverble",
        ]
    )

    fill_deliverable_volume = (
        valid_volume
        & df["Deliverable Volume"].isna()
        & df["%Deliverble"].between(
            0,
            1,
            inclusive="both",
        )
    )

    df.loc[
        fill_deliverable_volume,
        "Deliverable Volume",
    ] = np.rint(
        df.loc[
            fill_deliverable_volume,
            "Volume",
        ]
        * df.loc[
            fill_deliverable_volume,
            "%Deliverble",
        ]
    )

    fill_deliverable_percentage = (
        valid_volume
        & df["%Deliverble"].isna()
        & df["Deliverable Volume"].notna()
        & (
            df["Deliverable Volume"]
            <= df["Volume"]
        )
    )

    df.loc[
        fill_deliverable_percentage,
        "%Deliverble",
    ] = (
        df.loc[
            fill_deliverable_percentage,
            "Deliverable Volume",
        ]
        / df.loc[
            fill_deliverable_percentage,
            "Volume",
        ]
    )

    invalid = (
        (
            df["Deliverable Volume"] < 0
        )
        | (
            df["Deliverable Volume"]
            > df["Volume"]
        )
        | (
            df["%Deliverble"].notna()
            & ~df["%Deliverble"].between(
                0,
                1,
            )
        )
    )

    df.loc[
        invalid,
        [
            "Deliverable Volume",
            "%Deliverble",
        ],
    ] = np.nan

    report = {
        "Delivery_inconsistent_rows":
            int(inconsistent.sum()),

        "Delivery_repaired_rows":
            int(repairable.sum()),

        "Deliverable_volume_filled_rows":
            int(fill_deliverable_volume.sum()),

        "Deliverable_percentage_filled_rows":
            int(fill_deliverable_percentage.sum()),

        "Delivery_invalid_rows_nulled":
            int(invalid.sum()),
    }

    return df, report


# =============================================================================
# PHASE 1: RETURN CLEANING
# =============================================================================

def clean_returns(
    df: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, int]]:
    """Calculate returns and remove invalid/corporate-action-like jumps."""

    df = df.copy()
    df["Raw_Return"] = df["Close"] / df["Prev Close"] - 1

    invalid_prev_close = df["Prev Close"].isna() | (df["Prev Close"] <= 0)

    # The first retained row for each stock is a warm-up boundary observation.
    # Its previous close lies outside the retained analytical file, so the
    # return is deliberately excluded rather than relying on unseen history.
    first_observation = df.groupby("Symbol").cumcount().eq(0)

    df.loc[
        invalid_prev_close | first_observation,
        "Raw_Return",
    ] = np.nan

    absolute_return = df["Raw_Return"].abs()
    certain_artifact = absolute_return > 0.50
    ambiguous_return = absolute_return.gt(0.30) & absolute_return.le(0.50)

    market_rule_keep = (
        ambiguous_return
        & df["Index_Return"].abs().ge(0.03)
        & (np.sign(df["Raw_Return"]) == np.sign(df["Index_Return"]))
    )

    df["Daily_Return"] = df["Raw_Return"]
    df.loc[
        certain_artifact | (ambiguous_return & ~market_rule_keep),
        "Daily_Return",
    ] = np.nan

    review_mask = (
        certain_artifact
        | ambiguous_return
        | invalid_prev_close
        | first_observation
    )

    review = df.loc[
        review_mask,
        [
            "Date",
            "Symbol",
            "Prev Close",
            "Close",
            "Raw_Return",
            "Index_Return",
            "Daily_Return",
        ],
    ].copy()

    review["Action"] = np.where(
        review["Daily_Return"].isna(),
        "Set to NaN",
        "Retain",
    )

    report = {
        "Invalid_prev_close_rows": int(invalid_prev_close.sum()),
        "Warmup_boundary_returns_excluded": int(first_observation.sum()),
        "Returns_above_50_percent_nulled": int(certain_artifact.sum()),
        "Returns_between_30_and_50_percent_reviewed": int(
            ambiguous_return.sum()
        ),
    }

    return df.drop(columns="Raw_Return"), review, report


def beta_by_symbol(
    df: pd.DataFrame,
) -> pd.Series:
    """Calculate full-history Beta separately for each stock."""

    output = {}

    for symbol, group in df.groupby("Symbol"):

        paired = group[
            [
                "Daily_Return",
                "Index_Return",
            ]
        ].dropna()

        variance = (
            paired["Index_Return"]
            .var(ddof=1)
        )

        if (
            len(paired) < 2
            or pd.isna(variance)
            or variance == 0
        ):
            output[symbol] = np.nan

        else:
            output[symbol] = (
                paired["Daily_Return"]
                .cov(
                    paired["Index_Return"]
                )
                / variance
            )

    return pd.Series(output)




def stock_index_alignment_audit(
    stock: pd.DataFrame,
    index_dates: pd.DatetimeIndex,
) -> pd.DataFrame:
    """Audit every stock separately against the expected index calendar."""

    expected_dates = pd.DatetimeIndex(index_dates).sort_values().unique()
    expected_positions = pd.Series(
        np.arange(len(expected_dates), dtype=int),
        index=expected_dates,
    )
    rows = []

    for symbol, group in stock.groupby("Symbol"):
        observed_all = pd.DatetimeIndex(
            group["Date"].dropna().drop_duplicates().sort_values()
        )
        observed_dates = expected_dates.intersection(observed_all)
        missing_dates = expected_dates.difference(observed_dates)

        if len(missing_dates):
            missing_positions = expected_positions.loc[missing_dates].to_numpy()
            breaks = np.where(np.diff(missing_positions) > 1)[0]
            starts = np.r_[0, breaks + 1]
            ends = np.r_[breaks, len(missing_positions) - 1]
            longest_missing_sequence = int(
                np.max(ends - starts + 1)
            )
            first_missing_date = missing_dates.min()
            last_missing_date = missing_dates.max()
        else:
            longest_missing_sequence = 0
            first_missing_date = pd.NaT
            last_missing_date = pd.NaT

        if len(observed_dates):
            observed_positions = expected_positions.loc[observed_dates].to_numpy()
            continuous_segments = int(
                1 + np.sum(np.diff(observed_positions) > 1)
            )
            first_observed_date = observed_dates.min()
            last_observed_date = observed_dates.max()
        else:
            continuous_segments = 0
            first_observed_date = pd.NaT
            last_observed_date = pd.NaT

        rows.append(
            {
                "Symbol": symbol,
                "First_Observed_Date": first_observed_date,
                "Last_Observed_Date": last_observed_date,
                "Expected_Index_Trading_Dates": len(expected_dates),
                "Observed_Stock_Dates": len(observed_dates),
                "Missing_Stock_Dates": len(missing_dates),
                "Coverage_Percentage": (
                    100 * len(observed_dates) / len(expected_dates)
                    if len(expected_dates)
                    else np.nan
                ),
                "Longest_Missing_Sequence": longest_missing_sequence,
                "First_Missing_Date": first_missing_date,
                "Last_Missing_Date": last_missing_date,
                "Number_of_Continuous_Segments": continuous_segments,
            }
        )

    return pd.DataFrame(rows).sort_values("Symbol").reset_index(drop=True)


def validate_stock_index_alignment(audit: pd.DataFrame) -> None:
    """Stop Phase 1 if any stock is not fully aligned to the index calendar."""

    incomplete = audit.loc[
        (audit["Missing_Stock_Dates"] > 0)
        | (audit["Coverage_Percentage"] < 100)
        | (audit["Number_of_Continuous_Segments"] != 1)
    ]

    if not incomplete.empty:
        details = ", ".join(
            f"{row.Symbol} ({int(row.Missing_Stock_Dates)} missing)"
            for row in incomplete.itertuples()
        )
        raise ValueError(
            "Individual stock/index calendar alignment failed: " + details
        )


def focus_stock_symbols(df: pd.DataFrame) -> list[str]:
    """Return the fixed six-bank and six-automobile comparison universe."""

    required = BANK_SYMBOLS + AUTOMOBILE_SYMBOLS
    available = set(df["Symbol"].dropna().unique())
    missing = [symbol for symbol in required if symbol not in available]

    if missing:
        raise ValueError(
            "Required banking/automobile stocks are missing: "
            f"{missing}"
        )

    return required


# =============================================================================
# PHASE 1 PIPELINE
# =============================================================================

def run_phase1() -> pd.DataFrame:
    """Execute Phase 1 with per-stock calendar validation and warm-up data."""

    stock = pd.read_csv(STOCK_DATA_PATH)
    stock.columns = stock.columns.astype(str).str.strip()
    check_columns(stock, STOCK_REQUIRED, "Stock dataset")

    stock["Date"] = pd.to_datetime(stock["Date"], errors="coerce")
    stock["Symbol"] = stock["Symbol"].astype(str).str.strip().str.upper()

    if stock["Date"].isna().any():
        raise ValueError("Stock dataset contains invalid dates.")

    stock = stock.loc[
        stock["Date"].between(WARMUP_START, PROJECT_END)
    ].copy()

    numeric_columns = STOCK_REQUIRED - {"Date", "Symbol", "Series"}
    for column in numeric_columns:
        stock[column] = pd.to_numeric(stock[column], errors="coerce")

    raw_rows = len(stock)
    raw_symbols = stock["Symbol"].nunique()

    rename_audit = ticker_mapping_audit(stock)
    save_csv(
        rename_audit,
        PHASE1_TABLES_DIR / "ticker_rename_mapping.csv",
    )

    stock["Symbol"] = stock["Symbol"].replace(TICKER_RENAME_MAP)
    stock = stock.sort_values(["Symbol", "Date"]).reset_index(drop=True)

    duplicate_count = int(stock.duplicated(["Symbol", "Date"]).sum())
    if duplicate_count:
        raise ValueError(
            "Ticker consolidation created "
            f"{duplicate_count} duplicate rows."
        )

    sector = pd.read_csv(SECTOR_DATA_PATH)
    sector.columns = sector.columns.astype(str).str.strip()
    check_columns(
        sector,
        {"Company Name", "Industry", "Symbol"},
        "Sector dataset",
    )

    sector["Symbol"] = sector["Symbol"].astype(str).str.strip().str.upper()
    sector_lookup = (
        sector[["Symbol", "Company Name", "Industry"]]
        .drop_duplicates("Symbol")
        .rename(
            columns={
                "Company Name": "Company_Name",
                "Industry": "Sector",
            }
        )
    )

    stock = stock.merge(sector_lookup, on="Symbol", how="left")
    stock["Company_Name"] = stock["Company_Name"].fillna(
        stock["Symbol"].map(MANUAL_COMPANY_NAMES)
    )
    stock["Sector"] = stock["Sector"].fillna(
        stock["Symbol"].map(MANUAL_SECTORS)
    )

    unresolved = stock.loc[
        stock["Company_Name"].isna() | stock["Sector"].isna(),
        "Symbol",
    ].unique()
    if len(unresolved):
        raise ValueError(
            "Unresolved company or sector mapping: "
            f"{sorted(unresolved)}"
        )

    # Master Turnover remains in INR.
    stock["Turnover"] = stock["Volume"] * stock["VWAP"]
    stock = stock.drop(columns="Series")
    stock, delivery_report = clean_delivery(stock)

    index_df = prepare_index()
    expected_index_dates = pd.DatetimeIndex(index_df["Date"])

    alignment_audit = stock_index_alignment_audit(
        stock,
        expected_index_dates,
    )
    save_csv(
        alignment_audit,
        PHASE1_TABLES_DIR / "stock_index_alignment_audit.csv",
    )
    validate_stock_index_alignment(alignment_audit)

    # A many-to-one date merge is now safe because each stock has separately
    # passed the complete index-calendar audit.
    stock = stock.merge(
        index_df,
        on="Date",
        how="inner",
        validate="many_to_one",
    )
    stock = stock.sort_values(["Symbol", "Date"]).reset_index(drop=True)

    stock, review, return_report = clean_returns(stock)

    for window in (50, 100, 200):
        stock[f"MA_{window}"] = (
            stock.groupby("Symbol")["Close"]
            .transform(
                lambda values, w=window: values.rolling(
                    w,
                    min_periods=w,
                ).mean()
            )
        )

    stock["Rolling_Vol_21d"] = (
        stock.groupby("Symbol")["Daily_Return"]
        .transform(
            lambda values: values.rolling(
                ROLLING_WINDOW,
                min_periods=ROLLING_MIN_PERIODS,
            ).std()
        )
    )

    # Beta is a reported risk statistic, so it uses only the fully MA-ready
    # common period even though it is mapped to all retained warm-up rows.
    beta_period = stock.loc[
        stock["Date"].between(ANALYSIS_START, PROJECT_END)
    ]
    beta_values = beta_by_symbol(beta_period)
    stock["Beta"] = stock["Symbol"].map(beta_values)

    stock = (
        stock[FINAL_COLUMNS]
        .sort_values(["Symbol", "Date"])
        .reset_index(drop=True)
    )

    analysis_first_row = stock.loc[
        stock["Date"] >= ANALYSIS_START,
        "Date",
    ].min()
    if analysis_first_row != ANALYSIS_START:
        raise ValueError(
            "The fully MA-ready analysis period does not begin on "
            "22 August 2011."
        )

    ma200_ready = stock.loc[
        stock["Date"] == ANALYSIS_START,
        "MA_200",
    ]
    if ma200_ready.isna().any():
        missing_symbols = stock.loc[
            (stock["Date"] == ANALYSIS_START) & stock["MA_200"].isna(),
            "Symbol",
        ].tolist()
        raise ValueError(
            "MA_200 is not ready on the analysis start date for: "
            f"{missing_symbols}"
        )

    save_csv(stock, PROCESSED_DATASET_PATH)
    save_csv(
        review,
        PHASE1_TABLES_DIR / "return_outlier_review.csv",
    )

    quality_report = {
        "Warmup_Start_Date": WARMUP_START.date(),
        "Analysis_Start_Date": ANALYSIS_START.date(),
        "Project_End_Date": PROJECT_END.date(),
        "Raw_rows_in_warmup_window": raw_rows,
        "Processed_rows": len(stock),
        "Raw_symbols": raw_symbols,
        "Canonical_symbols": stock["Symbol"].nunique(),
        "Expected_index_trading_dates": len(expected_index_dates),
        "Analysis_trading_dates": stock.loc[
            stock["Date"] >= ANALYSIS_START,
            "Date",
        ].nunique(),
        "Duplicate_symbol_date_rows": duplicate_count,
        "Stocks_with_full_index_coverage": int(
            (alignment_audit["Coverage_Percentage"] == 100).sum()
        ),
        **delivery_report,
        **return_report,
    }

    quality_table = pd.DataFrame(
        [{"Metric": key, "Value": value} for key, value in quality_report.items()]
    )
    save_csv(
        quality_table,
        PHASE1_TABLES_DIR / "phase1_data_quality_report.csv",
    )

    return stock


# =============================================================================
# PHASE 2: PERIODIC RETURNS
# =============================================================================

def periodic_returns(
    df: pd.DataFrame,
    frequency,
) -> pd.DataFrame:
    """Calculate compounded returns by stock and period."""

    work = df[
        [
            "Date",
            "Symbol",
            "Daily_Return",
        ]
    ].copy()

    work["Log_Growth"] = np.log1p(
        work["Daily_Return"]
    )

    grouped = (
        work.set_index("Date")
        .groupby(
            [
                "Symbol",
                pd.Grouper(
                    freq=frequency
                ),
            ]
        )["Log_Growth"]
        .sum(min_count=1)
        .dropna()
    )

    return (
        np.expm1(grouped)
        .rename("Compounded_Return")
        .reset_index()
    )


# =============================================================================
# PHASE 2: RISK-RETURN SUMMARY
# =============================================================================

def risk_summary(df: pd.DataFrame) -> pd.DataFrame:
    """Build stock-level risk-return metrics for the common report period."""

    rows = []
    for symbol, group in df.groupby("Symbol"):
        returns = group["Daily_Return"].dropna()
        annual_return = annualized_return(returns)
        annual_volatility = returns.std(ddof=1) * np.sqrt(252)

        sharpe_like = (
            annual_return / annual_volatility
            if pd.notna(annual_volatility) and annual_volatility > 0
            else np.nan
        )

        beta_values = group["Beta"].dropna()
        rows.append(
            {
                "Symbol": symbol,
                "Sector": group["Sector"].iloc[0],
                "Start_Date": group["Date"].min(),
                "End_Date": group["Date"].max(),
                "Return_Observations": len(returns),
                "Annualized_Return": annual_return,
                "Annualized_Volatility": annual_volatility,
                "Sharpe_Ratio_RF0": sharpe_like,
                "Maximum_Drawdown": max_drawdown(returns),
                "Historical_VaR_95_Loss": -returns.quantile(0.05),
                "Beta": beta_values.iloc[0] if not beta_values.empty else np.nan,
            }
        )

    summary = pd.DataFrame(rows)
    summary["Annualized_Return_Rank"] = (
        summary["Annualized_Return"]
        .rank(method="min", ascending=False)
        .astype("Int64")
    )
    summary["Lowest_Volatility_Rank"] = (
        summary["Annualized_Volatility"]
        .rank(method="min", ascending=True)
        .astype("Int64")
    )
    return summary.sort_values("Symbol").reset_index(drop=True)


def build_return_ranking_table(risk: pd.DataFrame) -> pd.DataFrame:
    """Create a complete annualized-return ranking table."""

    columns = [
        "Annualized_Return_Rank",
        "Symbol",
        "Sector",
        "Annualized_Return",
        "Annualized_Volatility",
        "Sharpe_Ratio_RF0",
        "Maximum_Drawdown",
        "Historical_VaR_95_Loss",
        "Beta",
        "Return_Observations",
        "Start_Date",
        "End_Date",
    ]
    return (
        risk[columns]
        .sort_values(["Annualized_Return_Rank", "Symbol"])
        .reset_index(drop=True)
    )



# =============================================================================
# PHASE 2: COMPARATIVE ANALYSIS
# =============================================================================

def comparison_summary(
    df: pd.DataFrame,
    risk: pd.DataFrame,
) -> pd.DataFrame:
    """Build stock-versus-index comparison statistics."""

    rows = []

    for symbol, group in df.groupby("Symbol"):

        paired = group[
            [
                "Daily_Return",
                "Index_Return",
            ]
        ].dropna()

        beta_values = (
            group["Beta"]
            .dropna()
        )

        rows.append(
            {
                "Symbol":
                    symbol,

                "Sector":
                    group["Sector"].iloc[0],

                "Stock_Index_Correlation":
                    paired["Daily_Return"]
                    .corr(
                        paired["Index_Return"]
                    ),

                "Beta":
                    (
                        beta_values.iloc[0]
                        if not beta_values.empty
                        else np.nan
                    ),

                "Paired_Observations":
                    len(paired),
            }
        )

    comparison = pd.DataFrame(rows)

    comparison = comparison.merge(
        risk[
            [
                "Symbol",
                "Annualized_Return",
                "Annualized_Volatility",
            ]
        ],
        on="Symbol",
        how="left",
    )

    return comparison


def sector_analysis(df: pd.DataFrame):
    """Build equal-weighted sector returns and fair sector rankings."""

    sector_daily = (
        df.groupby(["Date", "Sector"], as_index=False)["Daily_Return"]
        .mean()
        .rename(columns={"Daily_Return": "Sector_Return"})
    )

    company_counts = df.groupby("Sector")["Symbol"].nunique()
    rows = []

    for sector, group in sector_daily.groupby("Sector"):
        returns = group["Sector_Return"].dropna()
        annual_return = annualized_return(returns)
        annual_volatility = returns.std(ddof=1) * np.sqrt(252)
        risk_adjusted = (
            annual_return / annual_volatility
            if pd.notna(annual_volatility) and annual_volatility > 0
            else np.nan
        )

        rows.append(
            {
                "Sector": sector,
                "No_of_Companies": int(company_counts.get(sector, 0)),
                "Daily_Observations": len(returns),
                "Annualized_Return": annual_return,
                "Annualized_Volatility": annual_volatility,
                "Risk_Adjusted_Return_RF0": risk_adjusted,
                "Maximum_Drawdown": max_drawdown(returns),
                "Historical_VaR_95_Loss": -returns.quantile(0.05),
            }
        )

    sector_summary = pd.DataFrame(rows)
    eligible = sector_summary["No_of_Companies"] >= 2

    sector_summary["Ranking_Status"] = np.where(
        eligible,
        "Eligible: multi-company sector",
        "Reported separately: single-stock sector",
    )
    sector_summary["Sector_Return_Rank"] = pd.Series(
        pd.NA,
        index=sector_summary.index,
        dtype="Int64",
    )
    sector_summary["Sector_Risk_Adjusted_Rank"] = pd.Series(
        pd.NA,
        index=sector_summary.index,
        dtype="Int64",
    )

    sector_summary.loc[eligible, "Sector_Return_Rank"] = (
        sector_summary.loc[eligible, "Annualized_Return"]
        .rank(method="min", ascending=False)
        .astype("Int64")
    )
    sector_summary.loc[eligible, "Sector_Risk_Adjusted_Rank"] = (
        sector_summary.loc[eligible, "Risk_Adjusted_Return_RF0"]
        .rank(method="min", ascending=False)
        .astype("Int64")
    )

    sector_summary = sector_summary.sort_values(
        ["Ranking_Status", "Sector_Return_Rank", "Sector"],
        na_position="last",
    ).reset_index(drop=True)

    return sector_daily, sector_summary


# =============================================================================
# PHASE 2: DEMONETIZATION ANALYSIS
# =============================================================================

def demonetization_analysis(
    df: pd.DataFrame,
    sector_daily: pd.DataFrame,
):
    """Run consistent multi-window demonetization event analysis."""

    index_data = (
        df[["Date", "Index_Return", "Index_Rolling_Vol"]]
        .drop_duplicates("Date")
        .sort_values("Date")
        .reset_index(drop=True)
    )
    trading_dates = pd.DatetimeIndex(index_data["Date"])

    if DEMONETIZATION_ANNOUNCEMENT not in trading_dates:
        raise ValueError("8 November 2016 is absent from the index calendar.")
    if DEMONETIZATION_RESPONSE_DAY not in trading_dates:
        raise ValueError("9 November 2016 is absent from the index calendar.")

    response_position = trading_dates.get_loc(DEMONETIZATION_RESPONSE_DAY)
    if not isinstance(response_position, (int, np.integer)):
        raise ValueError("The market-response date is duplicated in the index calendar.")

    windows = {
        "[-5,+5]": trading_dates[
            response_position - 5: response_position + 6
        ],
        "[-20,+20]": trading_dates[
            response_position - 20: response_position + 21
        ],
        "Wide_2016-10-08_to_2017-01-08": trading_dates[
            (trading_dates >= DEMONETIZATION_EVENT_START)
            & (trading_dates <= DEMONETIZATION_EVENT_END)
        ],
    }

    event_day_lookup = {
        date: int(position - response_position)
        for position, date in enumerate(trading_dates)
    }

    baseline_stock = df.loc[
        df["Date"].between(
            DEMONETIZATION_BASELINE_START,
            DEMONETIZATION_BASELINE_END,
        )
    ]
    baseline_sector = sector_daily.loc[
        sector_daily["Date"].between(
            DEMONETIZATION_BASELINE_START,
            DEMONETIZATION_BASELINE_END,
        )
    ]
    baseline_index = index_data.loc[
        index_data["Date"].between(
            DEMONETIZATION_BASELINE_START,
            DEMONETIZATION_BASELINE_END,
        )
    ]

    def return_statistics(
        group: pd.DataFrame,
        return_column: str,
        market_column: str | None = None,
    ) -> dict[str, float]:
        returns = group[return_column].dropna()
        output = {
            "Observations": len(returns),
            "Cumulative_Return": compound_return(returns),
            "Mean_Daily_Return": returns.mean(),
            "Daily_Volatility": returns.std(ddof=1),
        }

        if market_column is None:
            output["Mean_Abnormal_Return"] = 0.0
            output["Cumulative_Abnormal_Return"] = 0.0
        else:
            paired = group[[return_column, market_column]].dropna()
            abnormal = paired[return_column] - paired[market_column]
            output["Mean_Abnormal_Return"] = abnormal.mean()
            # Standard market-model event-study CAR is the sum of daily AR.
            output["Cumulative_Abnormal_Return"] = abnormal.sum()

        return output

    stock_rows = []
    sector_rows = []
    index_rows = []
    abnormal_daily_rows = []

    index_returns = index_data[["Date", "Index_Return"]]

    for window_name, window_dates in windows.items():
        if len(window_dates) == 0:
            raise ValueError(f"No trading dates were found for {window_name}.")

        window_start = window_dates.min()
        window_end = window_dates.max()

        for symbol, group in df.groupby("Symbol"):
            event = group.loc[group["Date"].isin(window_dates)].copy()
            baseline = baseline_stock.loc[
                baseline_stock["Symbol"] == symbol
            ]

            event_stats = return_statistics(
                event,
                "Daily_Return",
                "Index_Return",
            )
            baseline_stats = return_statistics(
                baseline,
                "Daily_Return",
                "Index_Return",
            )

            stock_rows.append(
                {
                    "Window": window_name,
                    "Window_Start": window_start,
                    "Window_End": window_end,
                    "Policy_Announcement_Date": DEMONETIZATION_ANNOUNCEMENT,
                    "Market_Response_Day_Zero": DEMONETIZATION_RESPONSE_DAY,
                    "Analysis_Level": "Stock",
                    "Entity": symbol,
                    "Sector": group["Sector"].iloc[0],
                    **{f"Event_{key}": value for key, value in event_stats.items()},
                    **{
                        f"Baseline_{key}": value
                        for key, value in baseline_stats.items()
                    },
                    "Volatility_Change": (
                        event_stats["Daily_Volatility"]
                        - baseline_stats["Daily_Volatility"]
                    ),
                }
            )

            daily = (
                event[["Date", "Daily_Return", "Index_Return"]]
                .sort_values("Date")
                .copy()
            )
            daily["Abnormal_Return"] = (
                daily["Daily_Return"] - daily["Index_Return"]
            )
            daily["Cumulative_Abnormal_Return"] = (
                daily["Abnormal_Return"].fillna(0).cumsum()
            )
            daily.insert(0, "Sector", group["Sector"].iloc[0])
            daily.insert(0, "Entity", symbol)
            daily.insert(0, "Analysis_Level", "Stock")
            daily.insert(0, "Window", window_name)
            daily["Event_Day"] = daily["Date"].map(event_day_lookup)
            abnormal_daily_rows.append(daily)

        sector_event_all = sector_daily.loc[
            sector_daily["Date"].isin(window_dates)
        ].merge(index_returns, on="Date", how="left", validate="many_to_one")
        sector_baseline_all = baseline_sector.merge(
            index_returns,
            on="Date",
            how="left",
            validate="many_to_one",
        )

        for sector, group in sector_event_all.groupby("Sector"):
            baseline = sector_baseline_all.loc[
                sector_baseline_all["Sector"] == sector
            ]
            event_stats = return_statistics(
                group,
                "Sector_Return",
                "Index_Return",
            )
            baseline_stats = return_statistics(
                baseline,
                "Sector_Return",
                "Index_Return",
            )

            sector_rows.append(
                {
                    "Window": window_name,
                    "Window_Start": window_start,
                    "Window_End": window_end,
                    "Policy_Announcement_Date": DEMONETIZATION_ANNOUNCEMENT,
                    "Market_Response_Day_Zero": DEMONETIZATION_RESPONSE_DAY,
                    "Analysis_Level": "Sector",
                    "Entity": sector,
                    "Sector": sector,
                    **{f"Event_{key}": value for key, value in event_stats.items()},
                    **{
                        f"Baseline_{key}": value
                        for key, value in baseline_stats.items()
                    },
                    "Volatility_Change": (
                        event_stats["Daily_Volatility"]
                        - baseline_stats["Daily_Volatility"]
                    ),
                }
            )

            daily = (
                group[["Date", "Sector_Return", "Index_Return"]]
                .sort_values("Date")
                .rename(columns={"Sector_Return": "Daily_Return"})
                .copy()
            )
            daily["Abnormal_Return"] = (
                daily["Daily_Return"] - daily["Index_Return"]
            )
            daily["Cumulative_Abnormal_Return"] = (
                daily["Abnormal_Return"].fillna(0).cumsum()
            )
            daily.insert(0, "Sector", sector)
            daily.insert(0, "Entity", sector)
            daily.insert(0, "Analysis_Level", "Sector")
            daily.insert(0, "Window", window_name)
            daily["Event_Day"] = daily["Date"].map(event_day_lookup)
            abnormal_daily_rows.append(daily)

        index_event = index_data.loc[index_data["Date"].isin(window_dates)]
        index_event_stats = return_statistics(index_event, "Index_Return")
        index_baseline_stats = return_statistics(
            baseline_index,
            "Index_Return",
        )
        index_rows.append(
            {
                "Window": window_name,
                "Window_Start": window_start,
                "Window_End": window_end,
                "Policy_Announcement_Date": DEMONETIZATION_ANNOUNCEMENT,
                "Market_Response_Day_Zero": DEMONETIZATION_RESPONSE_DAY,
                "Analysis_Level": "Index",
                "Entity": "NIFTY 50",
                "Sector": np.nan,
                **{
                    f"Event_{key}": value
                    for key, value in index_event_stats.items()
                },
                **{
                    f"Baseline_{key}": value
                    for key, value in index_baseline_stats.items()
                },
                "Volatility_Change": (
                    index_event_stats["Daily_Volatility"]
                    - index_baseline_stats["Daily_Volatility"]
                ),
            }
        )

    stock_summary = pd.DataFrame(stock_rows)
    sector_summary = pd.DataFrame(sector_rows)
    index_summary = pd.DataFrame(index_rows)
    combined_summary = pd.concat(
        [stock_summary, sector_summary, index_summary],
        ignore_index=True,
        sort=False,
    )
    abnormal_daily = pd.concat(
        abnormal_daily_rows,
        ignore_index=True,
        sort=False,
    ).sort_values(["Window", "Analysis_Level", "Entity", "Date"])

    return stock_summary, sector_summary, combined_summary, abnormal_daily


# =============================================================================
# PHASE 2.1: PRICE-TREND ANALYSIS
# =============================================================================

def detect_ma_crossovers(group: pd.DataFrame) -> pd.DataFrame:
    """Detect MA-50/MA-200 golden-cross and death-cross events."""

    valid = (
        group[["Date", "MA_50", "MA_200", "Close"]]
        .dropna()
        .sort_values("Date")
        .reset_index(drop=True)
    )

    if len(valid) < 2:
        return pd.DataFrame(columns=["Date", "Close", "Event_Type"])

    difference = valid["MA_50"] - valid["MA_200"]
    current_sign = np.sign(difference).replace(0, np.nan).ffill().bfill()
    previous_sign = current_sign.shift(1)

    golden = valid.loc[
        (previous_sign < 0) & (current_sign > 0), ["Date", "Close"]
    ].copy()
    golden["Event_Type"] = "Golden Cross"

    death = valid.loc[
        (previous_sign > 0) & (current_sign < 0), ["Date", "Close"]
    ].copy()
    death["Event_Type"] = "Death Cross"

    return (
        pd.concat([golden, death], ignore_index=True)
        .sort_values("Date")
        .reset_index(drop=True)
    )


def plot_single_stock_trend(
    df: pd.DataFrame,
    symbol: str,
    crossovers: pd.DataFrame,
    folder: Path,
) -> None:
    """Plot one focus stock over the fully MA-ready common period."""

    stock_data = (
        df.loc[
            df["Symbol"] == symbol,
            ["Date", "Close", "MA_50", "MA_100", "MA_200"],
        ]
        .sort_values("Date")
    )
    plot_data = downsample(stock_data)

    figure, axis = plt.subplots(figsize=(13, 6.5))
    for column, label, width in [
        ("Close", "Close", 1.1),
        ("MA_50", "MA 50", 0.8),
        ("MA_100", "MA 100", 0.8),
        ("MA_200", "MA 200", 0.8),
    ]:
        axis.plot(
            plot_data["Date"],
            plot_data[column],
            label=label,
            linewidth=width,
        )

    if not crossovers.empty:
        golden = crossovers.loc[crossovers["Event_Type"] == "Golden Cross"]
        death = crossovers.loc[crossovers["Event_Type"] == "Death Cross"]
        axis.scatter(
            golden["Date"],
            golden["Close"],
            marker="^",
            color="green",
            s=55,
            zorder=5,
            label="Golden Cross",
        )
        axis.scatter(
            death["Date"],
            death["Close"],
            marker="v",
            color="red",
            s=55,
            zorder=5,
            label="Death Cross",
        )

    locator = mdates.AutoDateLocator(minticks=5, maxticks=10)
    axis.xaxis.set_major_locator(locator)
    axis.xaxis.set_major_formatter(mdates.ConciseDateFormatter(locator))
    axis.set_yscale("log")
    axis.set_title(
        f"{symbol}: Price Trend and MA Crossovers\n"
        "Common analysis period: 22 Aug 2011 to 30 Apr 2021",
        pad=12,
    )
    axis.set_xlabel("Date")
    axis.set_ylabel("Price (INR, log scale)")
    axis.grid(alpha=0.3)
    axis.legend(
        fontsize=8,
        ncol=3,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.12),
        frameon=False,
    )
    figure.tight_layout(rect=[0, 0.07, 1, 1])
    save_plot(
        figure,
        folder / f"{safe_filename(symbol)}_long_term_trend.png",
    )


def plot_crossover_timeline(
    all_crossovers: dict[str, pd.DataFrame],
    folder: Path,
) -> None:
    """Plot one consolidated crossover timeline for focus stocks."""

    symbols = list(all_crossovers.keys())
    if not symbols:
        return

    figure, axis = plt.subplots(figsize=(14, max(0.58 * len(symbols), 6)))
    for row_index, symbol in enumerate(symbols):
        events = all_crossovers[symbol]
        golden = events.loc[events["Event_Type"] == "Golden Cross"]
        death = events.loc[events["Event_Type"] == "Death Cross"]
        axis.scatter(golden["Date"], [row_index] * len(golden), marker="^", color="green", s=50)
        axis.scatter(death["Date"], [row_index] * len(death), marker="v", color="red", s=50)

    axis.set_yticks(range(len(symbols)))
    axis.set_yticklabels(symbols, fontsize=9)
    axis.set_ylim(-1, len(symbols))
    axis.set_xlabel("Date")
    axis.set_title(
        "Golden Cross / Death Cross Timeline\n"
        "12 focus stocks, common period: 22 Aug 2011 to 30 Apr 2021",
        pad=30,
    )
    axis.grid(alpha=0.3, axis="x")
    locator = mdates.AutoDateLocator(minticks=6, maxticks=12)
    axis.xaxis.set_major_locator(locator)
    axis.xaxis.set_major_formatter(mdates.ConciseDateFormatter(locator))

    handles = [
        Line2D([0], [0], marker="^", linestyle="None", color="green", markersize=8, label="Golden Cross"),
        Line2D([0], [0], marker="v", linestyle="None", color="red", markersize=8, label="Death Cross"),
    ]
    figure.legend(handles=handles, loc="upper center", ncol=2, fontsize=9,
                  bbox_to_anchor=(0.5, 0.98), frameon=False)
    figure.tight_layout(rect=[0, 0, 1, 0.92])
    save_plot(figure, folder / "golden_death_cross_timeline.png")


def plot_multi_stock_small_multiples(df: pd.DataFrame, folder: Path) -> None:
    """Plot normalized cleaned performance for every canonical stock."""

    symbols = sorted(df["Symbol"].dropna().unique())
    columns = 4
    rows = math.ceil(len(symbols) / columns)
    figure, axes = plt.subplots(
        rows, columns, figsize=(22, rows * 3.05), squeeze=False
    )
    axes = axes.reshape(-1)

    for axis, symbol in zip(axes, symbols):
        stock_data = (
            df.loc[df["Symbol"] == symbol, ["Date", "Daily_Return"]]
            .sort_values("Date")
            .copy()
        )
        stock_data["Indexed_Price"] = 100 * (1 + stock_data["Daily_Return"].fillna(0)).cumprod()
        stock_data = downsample(stock_data)
        axis.plot(stock_data["Date"], stock_data["Indexed_Price"], linewidth=0.8)
        axis.axhline(100, linestyle="--", linewidth=0.5, color="gray")
        axis.set_yscale("log")
        axis.set_title(symbol, fontsize=8, pad=4)
        axis.set_xticks([])
        axis.set_yticks([])
        axis.grid(alpha=0.15)

    for axis in axes[len(symbols):]:
        axis.axis("off")

    figure.suptitle(
        "All Stocks: Normalized Performance, 22 Aug 2011 to 30 Apr 2021 "
        "(Base = 100, log scale)",
        fontsize=15, y=0.995,
    )
    figure.subplots_adjust(
        left=0.035, right=0.985, bottom=0.025, top=0.965,
        hspace=0.38, wspace=0.22,
    )
    save_plot(figure, folder / "all_stocks_small_multiples.png")


def draw_candlestick(axis: plt.Axes, ohlc: pd.DataFrame, width: float = 0.6) -> None:
    """Draw OHLC candlesticks using Matplotlib only."""

    dates = mdates.date2num(ohlc["Date"])
    for x_value, row in zip(dates, ohlc.itertuples(index=False)):
        is_up = row.Close >= row.Open
        color = "#2ca02c" if is_up else "#d62728"
        axis.plot([x_value, x_value], [row.Low, row.High], color=color, linewidth=0.7, zorder=2)
        lower = min(row.Open, row.Close)
        height = abs(row.Close - row.Open)
        if height <= 0:
            height = max((row.High - row.Low) * 0.04, 0.01)
        axis.add_patch(
            Rectangle(
                (x_value - width / 2, lower), width, height,
                facecolor=color, edgecolor=color, linewidth=0.5, zorder=3,
            )
        )
    axis.xaxis_date()


def plot_demonetization_candlesticks(
    df: pd.DataFrame,
    symbols: list[str],
    folder: Path,
) -> None:
    """Save one clear demonetization candlestick figure per focus stock."""

    if not symbols:
        return

    window = df.loc[
        df["Date"].between(
            DEMONETIZATION_EVENT_START,
            DEMONETIZATION_EVENT_END,
        )
    ]

    for symbol in symbols:
        stock_window = (
            window.loc[
                window["Symbol"] == symbol,
                ["Date", "Open", "High", "Low", "Close"],
            ]
            .dropna()
            .sort_values("Date")
        )

        if stock_window.empty:
            continue

        figure, axis = plt.subplots(figsize=(13.5, 7.5))
        draw_candlestick(axis, stock_window, width=0.68)

        axis.axvline(
            mdates.date2num(DEMONETIZATION_ANNOUNCEMENT),
            color="black",
            linestyle=":",
            linewidth=1.1,
            label="Policy announcement: 8 Nov 2016",
        )
        axis.axvline(
            mdates.date2num(DEMONETIZATION_RESPONSE_DAY),
            color="black",
            linestyle="--",
            linewidth=1.2,
            label="First market-response session / day 0: 9 Nov 2016",
        )

        locator = mdates.AutoDateLocator(minticks=7, maxticks=11)
        axis.xaxis.set_major_locator(locator)
        axis.xaxis.set_major_formatter(mdates.ConciseDateFormatter(locator))
        axis.yaxis.set_major_formatter(mticker.StrMethodFormatter("{x:,.2f}"))
        axis.tick_params(axis="x", labelrotation=28)

        axis.set_xlim(
            mdates.date2num(DEMONETIZATION_EVENT_START) - 1,
            mdates.date2num(DEMONETIZATION_EVENT_END) + 1,
        )
        axis.set_xlabel("Trading date")
        axis.set_ylabel("Price (INR)")
        axis.set_title(
            f"{symbol}: Daily Price Action During Demonetization\n"
            "Wide window: 8 October 2016 to 8 January 2017",
            pad=14,
        )
        axis.grid(alpha=0.22)
        axis.legend(
            loc="upper center",
            bbox_to_anchor=(0.5, -0.14),
            ncol=2,
            fontsize=8.5,
            frameon=False,
        )

        figure.tight_layout(rect=[0.02, 0.08, 0.98, 0.98])
        save_plot(
            figure,
            folder / f"{safe_filename(symbol)}_demonetization_candlestick.png",
        )


def bull_bear_regime_summary(df: pd.DataFrame) -> pd.DataFrame:
    """Calculate valid-day bull/bear percentages for every stock."""

    rows = []
    for symbol, group in df.groupby("Symbol"):
        valid = group.dropna(subset=["Close", "MA_200"])
        if valid.empty:
            continue
        bull_days = int((valid["Close"] > valid["MA_200"]).sum())
        total_days = len(valid)
        rows.append({
            "Symbol": symbol,
            "Bull_Pct": 100 * bull_days / total_days,
            "Bear_Pct": 100 * (total_days - bull_days) / total_days,
            "Observations": total_days,
        })

    return (
        pd.DataFrame(rows)
        .sort_values("Bull_Pct", ascending=True)
        .reset_index(drop=True)
    )


def plot_bull_bear_regime(regime: pd.DataFrame, folder: Path) -> None:
    """Plot stacked bull-versus-bear bars for all stocks."""

    if regime.empty:
        return

    figure, axis = plt.subplots(figsize=(11, max(0.34 * len(regime), 9)))
    axis.barh(regime["Symbol"], regime["Bull_Pct"], color="#2ca02c", label="Bull (Close > MA 200)")
    axis.barh(
        regime["Symbol"], regime["Bear_Pct"], left=regime["Bull_Pct"],
        color="#d62728", label="Bear (Close < MA 200)",
    )
    axis.set_xlabel("Percentage of valid trading days")
    axis.set_title(
        "Bull vs Bear Regime, All Stocks\n"
        "Common period: 22 Aug 2011 to 30 Apr 2021",
        pad=12,
    )
    axis.tick_params(axis="y", labelsize=8)
    axis.set_xlim(0, 100)
    axis.legend(
        loc="upper center", bbox_to_anchor=(0.5, -0.035),
        ncol=2, fontsize=9, frameon=False,
    )
    axis.grid(axis="x", alpha=0.3)
    figure.tight_layout(rect=[0, 0.04, 1, 1])
    save_plot(figure, folder / "bull_bear_regime_all_stocks.png")


def plot_price_trends(df: pd.DataFrame) -> None:
    """Generate common-period price trends without crossover-count ranking."""

    root_folder = PHASE2_PLOTS_DIR / "01_price_trends"
    if root_folder.exists():
        shutil.rmtree(root_folder)

    trend_folder = root_folder / "01_banking_automobile_trends"
    cross_folder = root_folder / "02_golden_death_cross"
    multi_folder = root_folder / "03_multi_stock_small_multiples"
    regime_folder = root_folder / "04_bull_bear_regime"

    for folder in [trend_folder, cross_folder, multi_folder, regime_folder]:
        mkdir(folder)

    focus_symbols = focus_stock_symbols(df)
    all_crossovers: dict[str, pd.DataFrame] = {}
    crossover_tables = []

    for symbol in focus_symbols:
        group = df.loc[df["Symbol"] == symbol].sort_values("Date")
        crossovers = detect_ma_crossovers(group)
        all_crossovers[symbol] = crossovers

        if not crossovers.empty:
            export_table = crossovers.copy()
            export_table.insert(0, "Symbol", symbol)
            crossover_tables.append(export_table)

        plot_single_stock_trend(df, symbol, crossovers, trend_folder)

    # The timeline preserves the fixed analytical order (six banks followed
    # by six automobile stocks). It does not rank securities by event count.
    plot_crossover_timeline(all_crossovers, cross_folder)

    if crossover_tables:
        crossover_summary = (
            pd.concat(crossover_tables, ignore_index=True)
            .sort_values(["Date", "Symbol"])
            .reset_index(drop=True)
        )
    else:
        crossover_summary = pd.DataFrame(
            columns=["Symbol", "Date", "Close", "Event_Type"]
        )

    save_csv(
        crossover_summary,
        PHASE2_TABLES_DIR / "golden_death_cross_events.csv",
    )
    plot_multi_stock_small_multiples(df, multi_folder)

    regime = bull_bear_regime_summary(df)
    save_csv(
        regime,
        PHASE2_TABLES_DIR / "bull_bear_regime_summary.csv",
    )
    plot_bull_bear_regime(regime, regime_folder)


# =============================================================================
# SHARED PLOTTING HELPERS
# =============================================================================

def horizontal_top10(
    df: pd.DataFrame,
    column: str,
    title: str,
    xlabel: str,
    path: Path,
) -> None:
    valid = df.dropna(subset=[column, "Symbol"])
    top = valid.nlargest(10, column).sort_values(column)
    figure, axis = plt.subplots(figsize=(12.5, 7.2))
    axis.barh(top["Symbol"], top[column])
    axis.set_title(title, pad=12)
    axis.set_xlabel(xlabel)
    axis.grid(axis="x", alpha=0.3)
    axis.tick_params(axis="y", labelsize=9)
    figure.tight_layout()
    save_plot(figure, path)


def annotate_selected_scatter_points(
    axis: plt.Axes,
    data: pd.DataFrame,
    x_column: str,
    y_column: str,
    label_column: str,
    maximum_labels: int = 15,
) -> None:
    valid = data.dropna(subset=[x_column, y_column, label_column]).copy()
    if valid.empty:
        return

    tail_size = max(2, maximum_labels // 5)
    candidates = []
    for column in (x_column, y_column):
        candidates += valid.nlargest(tail_size, column).index.tolist()
        candidates += valid.nsmallest(tail_size, column).index.tolist()
    selected = valid.loc[list(dict.fromkeys(candidates))[:maximum_labels]]
    offsets = [(6, 6), (6, -10), (-8, 7), (-8, -11), (10, 0), (-12, 0)]

    for position, (_, row) in enumerate(selected.iterrows()):
        offset = offsets[position % len(offsets)]
        axis.annotate(
            str(row[label_column]),
            (row[x_column], row[y_column]),
            xytext=offset,
            textcoords="offset points",
            fontsize=7,
            ha="left" if offset[0] >= 0 else "right",
            va="bottom" if offset[1] >= 0 else "top",
            arrowprops={"arrowstyle": "-", "linewidth": 0.35, "alpha": 0.45},
        )


# =============================================================================
# PHASE 2.2: RISK-RETURN PLOTS
# =============================================================================

def plot_risk(df: pd.DataFrame, risk: pd.DataFrame) -> None:
    folder = PHASE2_PLOTS_DIR / "02_risk_return"

    figure, axis = plt.subplots(figsize=(12, 7.5))
    axis.scatter(risk["Annualized_Volatility"], risk["Annualized_Return"], alpha=0.8)
    annotate_selected_scatter_points(
        axis, risk, "Annualized_Volatility", "Annualized_Return", "Symbol", 15
    )
    axis.set_xlabel("Annualized volatility")
    axis.set_ylabel("Annualized return")
    axis.set_title(
        "Risk-Return Comparison\nLabels identify the most extreme observations",
        pad=12,
    )
    axis.grid(alpha=0.3)
    figure.tight_layout()
    save_plot(figure, folder / "risk_return_scatter.png")

    symbols = sorted(df["Symbol"].unique())
    columns = 4
    rows = math.ceil(len(symbols) / columns)
    figure, axes = plt.subplots(rows, columns, figsize=(22, rows * 3.25), squeeze=False)
    axes = axes.reshape(-1)

    for axis, symbol in zip(axes, symbols):
        returns = df.loc[df["Symbol"] == symbol, "Daily_Return"].dropna()
        axis.hist(returns, bins=45)
        axis.set_xlim(-0.15, 0.15)
        axis.set_title(symbol, fontsize=9, pad=4)
        axis.tick_params(axis="both", labelsize=7)
        axis.grid(alpha=0.2)

    for axis in axes[len(symbols):]:
        axis.axis("off")

    figure.suptitle("Cleaned Daily Return Distributions", fontsize=15, y=0.995)
    figure.subplots_adjust(
        left=0.045, right=0.985, bottom=0.035, top=0.965,
        hspace=0.48, wspace=0.30,
    )
    save_plot(figure, folder / "return_distribution_atlas.png")

    horizontal_top10(risk, "Annualized_Return", "Top 10 Annualized Returns", "Annualized return", folder / "top10_returns.png")
    horizontal_top10(risk, "Annualized_Volatility", "Top 10 Annualized Volatility", "Annualized volatility", folder / "top10_volatility.png")
    horizontal_top10(risk, "Historical_VaR_95_Loss", "Top 10 Historical 95% VaR", "Daily loss magnitude", folder / "top10_var.png")



# =============================================================================
# PHASE 2.4: COMPARATIVE PLOTS
# =============================================================================

def plot_comparative(
    df: pd.DataFrame,
    comparison: pd.DataFrame,
    sector_daily: pd.DataFrame,
    sector_summary: pd.DataFrame,
):
    folder = PHASE2_PLOTS_DIR / "04_comparative"

    figure, axis = plt.subplots(figsize=(12, 7.5))
    axis.scatter(comparison["Beta"], comparison["Stock_Index_Correlation"], alpha=0.8)
    annotate_selected_scatter_points(
        axis, comparison, "Beta", "Stock_Index_Correlation", "Symbol", 14
    )
    axis.set_xlabel("Beta")
    axis.set_ylabel("Index correlation")
    axis.set_title(
        "Beta vs NIFTY 50 Correlation\nLabels identify the most extreme observations",
        pad=12,
    )
    axis.grid(alpha=0.3)
    figure.tight_layout()
    save_plot(figure, folder / "beta_vs_correlation.png")

    stock_matrix = df.pivot(index="Date", columns="Symbol", values="Daily_Return")
    stock_correlation = stock_matrix.corr(min_periods=100)
    figure, axis = plt.subplots(figsize=(20, 18))
    image = axis.imshow(stock_correlation, vmin=-1, vmax=1, aspect="auto")
    axis.set_xticks(range(len(stock_correlation.columns)))
    axis.set_xticklabels(stock_correlation.columns, rotation=90, fontsize=7)
    axis.set_yticks(range(len(stock_correlation.index)))
    axis.set_yticklabels(stock_correlation.index, fontsize=7)
    axis.set_title("Stock Return Correlation Heatmap", pad=14)
    figure.colorbar(image, ax=axis, fraction=0.03, pad=0.02)
    figure.tight_layout()
    save_plot(figure, folder / "stock_correlation_heatmap.png")

    sector_matrix = sector_daily.pivot(index="Date", columns="Sector", values="Sector_Return")
    sector_correlation = sector_matrix.corr(min_periods=100)
    figure, axis = plt.subplots(figsize=(16, 13))
    image = axis.imshow(sector_correlation, vmin=-1, vmax=1, aspect="auto")
    axis.set_xticks(range(len(sector_correlation.columns)))
    axis.set_xticklabels(
        [wrap_plot_label(value, 18) for value in sector_correlation.columns],
        rotation=45, ha="right", fontsize=8,
    )
    axis.set_yticks(range(len(sector_correlation.index)))
    axis.set_yticklabels(
        [wrap_plot_label(value, 23) for value in sector_correlation.index],
        fontsize=8,
    )
    axis.set_title("Sector Return Correlation Heatmap", pad=14)
    figure.colorbar(image, ax=axis, fraction=0.035, pad=0.03)
    figure.tight_layout()
    save_plot(figure, folder / "sector_correlation_heatmap.png")

    figure, axis = plt.subplots(figsize=(16, 9.5))
    valid_sector = (
        sector_summary
        .dropna(subset=["Annualized_Volatility", "Annualized_Return", "Sector"])
        .sort_values("Sector")
        .reset_index(drop=True)
    )
    axis.scatter(
        valid_sector["Annualized_Volatility"],
        valid_sector["Annualized_Return"],
        alpha=0.85,
        s=52,
    )

    key_lines = []
    for position, row in valid_sector.iterrows():
        point_number = position + 1
        axis.annotate(
            str(point_number),
            (row["Annualized_Volatility"], row["Annualized_Return"]),
            xytext=(5, 5),
            textcoords="offset points",
            fontsize=8,
            fontweight="bold",
        )
        key_lines.append(
            f"{point_number}. {row['Sector']} "
            f"(n={int(row['No_of_Companies'])})"
        )

    axis.text(
        1.02,
        0.5,
        "\n".join(key_lines),
        transform=axis.transAxes,
        va="center",
        ha="left",
        fontsize=8,
        linespacing=1.35,
        bbox={"boxstyle": "round,pad=0.5", "facecolor": "white", "alpha": 0.9},
    )
    axis.set_xlabel("Annualized volatility")
    axis.set_ylabel("Annualized return")
    axis.set_title(
        "Sector Risk-Return\nNumbered key prevents overlapping sector names",
        pad=14,
    )
    axis.grid(alpha=0.3)
    figure.subplots_adjust(left=0.09, right=0.67, bottom=0.12, top=0.88)
    save_plot(figure, folder / "sector_risk_return.png")

    selected_symbols = list(comparison.nlargest(5, "Annualized_Return")["Symbol"])
    selected_symbols += list(comparison.nsmallest(5, "Annualized_Return")["Symbol"])
    selected_symbols = list(dict.fromkeys(selected_symbols))

    index_returns = (
        df[["Date", "Index_Return"]]
        .drop_duplicates("Date")
        .set_index("Date")
    )
    index_wealth = (1 + index_returns["Index_Return"].fillna(0)).cumprod()

    figure, axis = plt.subplots(figsize=(13, 7.5))
    for symbol in selected_symbols:
        stock_returns = df.loc[
            df["Symbol"] == symbol, ["Date", "Daily_Return"]
        ].set_index("Date")
        aligned = stock_returns.join(index_wealth.rename("Index_Wealth"), how="inner")
        if aligned.empty:
            continue
        stock_wealth = (1 + aligned["Daily_Return"].fillna(0)).cumprod()
        relative = stock_wealth / aligned["Index_Wealth"]
        if relative.empty or relative.iloc[0] == 0:
            continue
        relative = relative / relative.iloc[0]
        plot_data = downsample(relative.rename("Relative_Performance").reset_index())
        axis.plot(plot_data["Date"], plot_data["Relative_Performance"], label=symbol, linewidth=1.0)

    axis.axhline(1, linestyle="--", linewidth=0.8, color="gray")
    axis.set_title("Selected Stocks Relative to NIFTY 50", pad=12)
    axis.set_xlabel("Date")
    axis.set_ylabel("Relative performance")
    axis.grid(alpha=0.3)
    axis.legend(
        ncol=5, fontsize=8, loc="upper center",
        bbox_to_anchor=(0.5, -0.12), frameon=False,
    )
    figure.tight_layout(rect=[0, 0.07, 1, 1])
    save_plot(figure, folder / "relative_performance.png")

    figure, axis = plt.subplots(figsize=(13, 7.5))
    index_volatility = downsample(
        df[["Date", "Index_Rolling_Vol"]].drop_duplicates("Date")
    )
    axis.plot(index_volatility["Date"], index_volatility["Index_Rolling_Vol"], label="NIFTY 50", linewidth=2)
    high_volatility_symbols = comparison.nlargest(5, "Annualized_Volatility")["Symbol"]
    for symbol in high_volatility_symbols:
        group = downsample(
            df.loc[df["Symbol"] == symbol, ["Date", "Rolling_Vol_21d"]].copy()
        )
        axis.plot(group["Date"], group["Rolling_Vol_21d"], label=symbol, linewidth=1.0)
    axis.set_title("Rolling Volatility: Stocks vs NIFTY 50", pad=12)
    axis.set_xlabel("Date")
    axis.set_ylabel("21-day rolling volatility")
    axis.grid(alpha=0.3)
    axis.legend(
        ncol=3, fontsize=8, loc="upper center",
        bbox_to_anchor=(0.5, -0.12), frameon=False,
    )
    figure.tight_layout(rect=[0, 0.07, 1, 1])
    save_plot(figure, folder / "rolling_volatility_comparison.png")

    eligible_sector_ranking = sector_summary.dropna(
        subset=["Sector_Return_Rank", "Annualized_Return"]
    ).sort_values("Annualized_Return")
    if not eligible_sector_ranking.empty:
        figure, axis = plt.subplots(
            figsize=(15, max(0.62 * len(eligible_sector_ranking), 7.5))
        )
        labels = eligible_sector_ranking.apply(
            lambda row: wrap_plot_label(
                f"{row['Sector']} (n={int(row['No_of_Companies'])})", 30
            ),
            axis=1,
        )
        axis.barh(labels, eligible_sector_ranking["Annualized_Return"])
        axis.set_title(
            "Multi-Company Sector Return Ranking\n"
            "Single-stock sectors are reported in the table but not ranked "
            "against diversified sectors",
            pad=12,
        )
        axis.set_xlabel("Annualized return")
        axis.grid(axis="x", alpha=0.3)
        figure.tight_layout()
        save_plot(figure, folder / "sector_return_ranking.png")

    return stock_correlation, sector_correlation


# =============================================================================
# PHASE 2.5: DEMONETIZATION PLOTS
# =============================================================================

def plot_demonetization(
    df: pd.DataFrame,
    demo_stock: pd.DataFrame,
    demo_sector: pd.DataFrame,
    abnormal_daily: pd.DataFrame,
) -> None:
    """Create consistent event, volatility, CAR and price-action plots."""

    folder = PHASE2_PLOTS_DIR / "05_demonetization"
    if folder.exists():
        shutil.rmtree(folder)
    mkdir(folder)

    focus_symbols = focus_stock_symbols(df)
    candlestick_folder = folder / "01_demonetization_candlesticks"
    car_folder = folder / "02_abnormal_return_car"
    mkdir(candlestick_folder)
    mkdir(car_folder)

    plot_demonetization_candlesticks(
        df,
        focus_symbols,
        candlestick_folder,
    )

    index_data = (
        df.loc[
            df["Date"].between(
                DEMONETIZATION_EVENT_START,
                DEMONETIZATION_EVENT_END,
            ),
            ["Date", "Index_Return", "Index_Rolling_Vol"],
        ]
        .drop_duplicates("Date")
        .sort_values("Date")
    )
    index_data["Cumulative_Return"] = (
        1 + index_data["Index_Return"].fillna(0)
    ).cumprod() - 1

    figure, axes = plt.subplots(2, 1, figsize=(12, 9), sharex=True)
    axes[0].plot(index_data["Date"], index_data["Cumulative_Return"])
    axes[0].set_ylabel("Cumulative return")
    axes[1].plot(index_data["Date"], index_data["Index_Rolling_Vol"])
    axes[1].set_ylabel("21-day rolling volatility")
    axes[1].set_xlabel("Date")

    for axis in axes:
        axis.axvline(
            DEMONETIZATION_ANNOUNCEMENT,
            linestyle=":",
            linewidth=0.9,
            color="black",
            label="Announcement: 8 Nov",
        )
        axis.axvline(
            DEMONETIZATION_RESPONSE_DAY,
            linestyle="--",
            linewidth=1.0,
            color="black",
            label="Response day 0: 9 Nov",
        )
        axis.grid(alpha=0.3)

    axes[0].legend(fontsize=8, loc="best")
    locator = mdates.AutoDateLocator(minticks=5, maxticks=8)
    axes[1].xaxis.set_major_locator(locator)
    axes[1].xaxis.set_major_formatter(mdates.ConciseDateFormatter(locator))
    figure.suptitle(
        "NIFTY 50 Around Demonetization\n"
        "Wide window: 8 October 2016 to 8 January 2017",
        fontsize=14,
        y=0.985,
    )
    figure.tight_layout(rect=[0, 0, 1, 0.94])
    save_plot(figure, folder / "nifty_event_window.png")

    wide_name = "Wide_2016-10-08_to_2017-01-08"
    wide_stocks = demo_stock.loc[demo_stock["Window"] == wide_name]
    top_stocks = wide_stocks.nlargest(10, "Volatility_Change").sort_values(
        "Volatility_Change"
    )
    figure, axis = plt.subplots(figsize=(11, 6.5))
    axis.barh(top_stocks["Entity"], top_stocks["Volatility_Change"])
    axis.set_title(
        "Largest Stock Volatility Increases\n"
        "Event daily-return volatility minus baseline daily-return volatility",
        pad=12,
    )
    axis.set_xlabel("Change in daily-return standard deviation")
    axis.grid(axis="x", alpha=0.3)
    figure.tight_layout()
    save_plot(figure, folder / "stock_volatility_increase.png")

    wide_sectors = demo_sector.loc[
        demo_sector["Window"] == wide_name
    ].sort_values("Event_Cumulative_Return")
    figure, axis = plt.subplots(
        figsize=(15, max(0.62 * len(wide_sectors), 8))
    )
    axis.barh(
        [wrap_plot_label(value, 28) for value in wide_sectors["Entity"]],
        wide_sectors["Event_Cumulative_Return"],
    )
    axis.set_title(
        "Sector Returns During Demonetization Wide Window\n"
        "8 October 2016 to 8 January 2017",
        pad=12,
    )
    axis.set_xlabel("Compounded sector return")
    axis.tick_params(axis="y", labelsize=9)
    axis.grid(axis="x", alpha=0.3)
    figure.subplots_adjust(left=0.30, right=0.96, top=0.86, bottom=0.12)
    save_plot(figure, folder / "sector_event_returns.png")

    focus_daily = abnormal_daily.loc[
        (abnormal_daily["Analysis_Level"] == "Stock")
        & abnormal_daily["Entity"].isin(focus_symbols)
    ].copy()

    for window_name in [
        "[-5,+5]",
        "[-20,+20]",
        wide_name,
    ]:
        window_data = focus_daily.loc[
            focus_daily["Window"] == window_name
        ]
        figure, axes = plt.subplots(
            2,
            1,
            figsize=(15, 11),
            sharex=True,
        )

        for axis, symbols, title in [
            (axes[0], BANK_SYMBOLS, "Banking stocks"),
            (axes[1], AUTOMOBILE_SYMBOLS, "Automobile stocks"),
        ]:
            for symbol in symbols:
                series = window_data.loc[
                    window_data["Entity"] == symbol
                ].sort_values("Event_Day")
                axis.plot(
                    series["Event_Day"],
                    series["Cumulative_Abnormal_Return"],
                    label=symbol,
                    linewidth=1.1,
                )
            axis.axvline(-1, linestyle=":", linewidth=0.9, color="black")
            axis.axvline(0, linestyle="--", linewidth=1.0, color="black")
            axis.axhline(0, linewidth=0.7, color="gray")
            axis.set_ylabel("CAR = sum of market-adjusted AR")
            axis.set_title(title, pad=8)
            axis.grid(alpha=0.3)
            axis.legend(
                ncol=3,
                fontsize=8,
                loc="upper center",
                bbox_to_anchor=(0.5, -0.13),
                frameon=False,
            )

        axes[1].set_xlabel(
            "Trading event day (day 0 = 9 Nov 2016; day -1 = announcement session)"
        )
        figure.suptitle(
            "Market-Adjusted Cumulative Abnormal Returns\n"
            f"Event window: {window_name}",
            fontsize=14,
            y=0.995,
        )
        figure.tight_layout(rect=[0.02, 0.07, 0.98, 0.94])
        save_plot(
            figure,
            car_folder
            / f"focus_stock_car_{safe_filename(window_name)}.png",
        )


# =============================================================================
# PHASE 2 PIPELINE
# REQUIRED ORDER:
# PRICE TRENDS -> RISK-RETURN -> COMPARATIVE -> DEMONETIZATION
# =============================================================================

def run_phase2(df: pd.DataFrame) -> None:
    """Execute Phase 2 in order using only the common report period."""

    analysis_df = df.loc[
        df["Date"].between(ANALYSIS_START, PROJECT_END)
    ].copy()

    if analysis_df.empty:
        raise ValueError("The common Phase 2 analysis period is empty.")

    if analysis_df["Date"].min() != ANALYSIS_START:
        raise ValueError(
            "Phase 2 does not begin on the required common date."
        )

    # Clear generated Phase 2 outputs so an older run cannot leave stale
    # tables or plots beside the revised analysis.
    if PHASE2_PLOTS_DIR.exists():
        shutil.rmtree(PHASE2_PLOTS_DIR)
    mkdir(PHASE2_PLOTS_DIR)

    if PHASE2_TABLES_DIR.exists():
        for generated_csv in PHASE2_TABLES_DIR.glob("*.csv"):
            generated_csv.unlink()
    mkdir(PHASE2_TABLES_DIR)

    print("Phase 2.1: Running price trend analysis...", flush=True)
    plot_price_trends(analysis_df)
    print("Phase 2.1 complete.", flush=True)

    print("Phase 2.2: Running risk-return analysis...", flush=True)
    weekly_returns = periodic_returns(analysis_df, "W-FRI")
    monthly_returns = periodic_returns(analysis_df, pd.offsets.MonthEnd())
    annual_returns = periodic_returns(analysis_df, pd.offsets.YearEnd())
    risk = risk_summary(analysis_df)
    return_ranking = build_return_ranking_table(risk)
    save_csv(
        risk,
        PHASE2_TABLES_DIR / "risk_return_summary.csv",
    )
    save_csv(
        return_ranking,
        PHASE2_TABLES_DIR / "return_ranking_table.csv",
    )
    plot_risk(analysis_df, risk)
    print("Phase 2.2 complete.", flush=True)

    print("Phase 2.3: Running comparative analysis...", flush=True)
    comparison = comparison_summary(analysis_df, risk)
    sector_daily, sector_summary = sector_analysis(analysis_df)
    save_csv(
        comparison,
        PHASE2_TABLES_DIR / "stock_index_comparison.csv",
    )
    save_csv(
        sector_summary,
        PHASE2_TABLES_DIR / "sector_summary.csv",
    )
    stock_correlation, sector_correlation = plot_comparative(
        analysis_df,
        comparison,
        sector_daily,
        sector_summary,
    )
    print("Phase 2.3 complete.", flush=True)

    print("Phase 2.4: Running demonetization event analysis...", flush=True)
    demo_stock, demo_sector, demo_all, abnormal_daily = (
        demonetization_analysis(analysis_df, sector_daily)
    )
    save_csv(
        demo_all,
        PHASE2_TABLES_DIR / "demonetization_summary.csv",
    )
    save_csv(
        abnormal_daily,
        PHASE2_TABLES_DIR / "demonetization_abnormal_returns.csv",
    )
    plot_demonetization(
        analysis_df,
        demo_stock,
        demo_sector,
        abnormal_daily,
    )
    print("Phase 2.4 complete.", flush=True)

    if SAVE_DETAILED_TABLES:
        save_csv(
            weekly_returns,
            PHASE2_TABLES_DIR / "weekly_returns.csv",
        )
        save_csv(
            monthly_returns,
            PHASE2_TABLES_DIR / "monthly_returns.csv",
        )
        save_csv(
            annual_returns,
            PHASE2_TABLES_DIR / "annual_returns.csv",
        )
        save_csv(
            stock_correlation,
            PHASE2_TABLES_DIR / "stock_correlation_matrix.csv",
            index=True,
        )
        save_csv(
            sector_correlation,
            PHASE2_TABLES_DIR / "sector_correlation_matrix.csv",
            index=True,
        )

    print(
        "Phase 2 completed successfully in the required order: "
        "price trends, risk-return, comparative analysis, "
        "and demonetization analysis.",
        flush=True,
    )


# =============================================================================
# MAIN EXECUTION
# =============================================================================

def main() -> None:
    """Run Phase 1 followed by Phase 2."""

    print(
        "Running Phase 1..."
    )

    processed = run_phase1()

    print(
        "Phase 1 complete: "
        f"{len(processed):,} rows and "
        f"{processed['Symbol'].nunique()} "
        "canonical companies."
    )

    print(
        "Running Phase 2..."
    )

    run_phase2(
        processed
    )

    print(
        f"Processed dataset: "
        f"{PROCESSED_DATASET_PATH}"
    )

    print(
        f"Phase 1 tables: "
        f"{PHASE1_TABLES_DIR}"
    )

    print(
        f"Phase 2 plots: "
        f"{PHASE2_PLOTS_DIR}"
    )

    print(
        f"Phase 2 tables: "
        f"{PHASE2_TABLES_DIR}"
    )

    print(
        "Phase 1 and Phase 2 completed successfully."
    )


if __name__ == "__main__":
    main()
