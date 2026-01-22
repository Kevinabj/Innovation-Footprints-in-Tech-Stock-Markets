"""
Stock Data Preprocessing Pipeline
==================================

This module contains reusable functions for preprocessing stock market data
and computing features for innovation analysis.

Created as part of the ADA 2025 project: "Can the Market See the Future?"
"""

import pandas as pd
import numpy as np


from dataclasses import dataclass, asdict
from typing import Optional, Dict, Any, Tuple, List
import logging
from pathlib import Path
import os
import platform
import zipfile



def compute_returns(df):
    """
    Compute various return metrics for each ticker

    Args:
        df: DataFrame with columns [Ticker, Date, Close, Adj Close]

    Returns:
        DataFrame with added columns: Return, Log_Return, Adj_Return
    """
    df = df.copy()
    df = df.sort_values(['Ticker', 'Date']).reset_index(drop=True)

    # Initialize return columns
    df['Return'] = np.nan
    df['Log_Return'] = np.nan
    if 'Adj Close' in df.columns:
        df['Adj_Return'] = np.nan

    # Process each ticker separately to avoid groupby issues
    unique_tickers = df['Ticker'].unique()
    ticker_dfs = []

    for ticker in unique_tickers:
        ticker_mask = df['Ticker'] == ticker
        ticker_data = df[ticker_mask].copy()

        # Compute returns using simple shift
        ticker_data['Return'] = ticker_data['Close'].pct_change()
        ticker_data['Log_Return'] = np.log(ticker_data['Close'] / ticker_data['Close'].shift(1))

        if 'Adj Close' in ticker_data.columns:
            ticker_data['Adj_Return'] = ticker_data['Adj Close'].pct_change()

        ticker_dfs.append(ticker_data)

    # Combine all tickers back together
    df = pd.concat(ticker_dfs, ignore_index=True)

    return df


def compute_volatility(df, windows=[5, 20, 60]):
    """
    Compute rolling volatility (standard deviation of returns)

    Args:
        df: DataFrame with Return column
        windows: List of window sizes for rolling calculations

    Returns:
        DataFrame with added Volatility_Xd columns
    """
    df = df.copy()

    for window in windows:
        col_name = f'Volatility_{window}d'
        df[col_name] = df.groupby('Ticker')['Return'].transform(
            lambda x: x.rolling(window=window, min_periods=window//2).std()
        )

    return df


def add_technical_indicators(df):
    """
    Add moving averages and momentum indicators

    Args:
        df: DataFrame with Close and Volume columns

    Returns:
        DataFrame with technical indicator columns
    """
    df = df.copy()

    # Moving Averages
    for window in [5, 20, 50, 200]:
        col_name = f'MA_{window}d'
        df[col_name] = df.groupby('Ticker')['Close'].transform(
            lambda x: x.rolling(window=window, min_periods=1).mean()
        )

    # Price momentum
    for window in [5, 20]:
        col_name = f'Momentum_{window}d'
        df[col_name] = df.groupby('Ticker')['Close'].transform(
            lambda x: x.pct_change(periods=window)
        )

    # Volume moving average
    df['Volume_MA_20d'] = df.groupby('Ticker')['Volume'].transform(
        lambda x: x.rolling(window=20, min_periods=1).mean()
    )

    # Volume ratio
    df['Volume_Ratio'] = df['Volume'] / df['Volume_MA_20d']

    return df


def detect_volume_anomalies(df, threshold=2.0):
    """
    Flag days with unusual trading volume

    Args:
        df: DataFrame with Volume and Volume_Ratio columns
        threshold: Volume_Ratio above this is considered anomalous

    Returns:
        DataFrame with anomaly flag columns
    """
    df = df.copy()

    # Volume spike flag
    df['Volume_Spike'] = (df['Volume_Ratio'] > threshold).astype(int)

    # Volume z-score
    df['Volume_ZScore'] = df.groupby('Ticker')['Volume'].transform(
        lambda x: (x - x.mean()) / x.std()
    )

    # Extreme volume flag
    df['Extreme_Volume'] = (abs(df['Volume_ZScore']) > 3).astype(int)

    return df


def preprocess_pipeline(df, save_path=None):
    """
    Complete preprocessing pipeline

    Args:
        df: Raw DataFrame with OHLCV data
        save_path: Optional path to save processed data

    Returns:
        Fully processed DataFrame with all features
    """
    print("Running preprocessing pipeline...")

    # Compute features
    df = compute_returns(df)
    df = compute_volatility(df)
    df = add_technical_indicators(df)
    df = detect_volume_anomalies(df)

    # Save if path provided
    if save_path:
        df.to_csv(save_path, index=False)
        print(f"Saved to: {save_path}")

    print("Pipeline complete!")
    return df


















@dataclass(frozen=True)
class PreprocessConfig:
    core_cols: Tuple[str, ...] = ("Open", "High", "Low", "Close", "Adj Close", "Volume")

    # Cleaning choices
    normalize_dates: bool = True
    drop_missing_core: bool = True
    drop_high_lt_low: bool = True
    remove_complete_duplicates: bool = True
    enforce_unique_ticker_date: bool = True

    # Sanity checks (flag only; you choose if you want to drop)
    flag_negative_prices: bool = True
    flag_negative_volume: bool = True

    # Adj Close repair (optional)
    fix_adj_close: bool = True
    adjclose_z_thresh: float =200.0  # robust z on log(Adj/Close)

    # Memory / dtype
    ticker_as_category: bool = True
    cast_year_int16: bool = True

    # Noise control
    verbose: int = 1  # 0=silent, 1=summary, 2=more details


def _get_logger(logger: Optional[logging.Logger], verbose: int) -> logging.Logger:
    if logger is not None:
        return logger

    lg = logging.getLogger("preprocess")
    if not lg.handlers:
        handler = logging.StreamHandler()
        fmt = logging.Formatter("[%(levelname)s] %(message)s")
        handler.setFormatter(fmt)
        lg.addHandler(handler)
    lg.setLevel(logging.WARNING if verbose <= 0 else logging.INFO)
    return lg


# -----------------------------
# Helpers
# -----------------------------
def _mad(x: np.ndarray) -> float:
    x = np.asarray(x)
    med = np.median(x)
    return float(np.median(np.abs(x - med)))


def _missing_stats(df: pd.DataFrame) -> pd.DataFrame:
    m = df.isna().sum()
    return pd.DataFrame({
        "Column": m.index,
        "Missing_Count": m.values,
        "Missing_Percentage": (m.values / len(df) * 100.0),
    }).sort_values("Missing_Percentage", ascending=False)


# -----------------------------
# Main entrypoint
# -----------------------------
def preprocess_prices(
    df: pd.DataFrame,
    config: PreprocessConfig = PreprocessConfig(),
    *,
    abnormal_tickers: Optional[List[str]] = None,   # if you computed them elsewhere
    keep_high_price_tickers: Optional[List[str]] = None,  # if you insist on filtering by price
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """
    Clean OHLCV dataset. Returns (clean_df, report_dict).

    """
    lg = _get_logger(None, config.verbose)

    report: Dict[str, Any] = {"config": asdict(config)}
    df = df.copy()  # one controlled copy at entry (safe)

    # --- Step 1: Date dtype + normalization
    if "Date" in df.columns:
        if not pd.api.types.is_datetime64_any_dtype(df["Date"]):
            df["Date"] = pd.to_datetime(df["Date"], errors="coerce")

        report["null_dates"] = int(df["Date"].isna().sum())

        if config.normalize_dates:
            # normalize removes time component
            df["Date"] = df["Date"].dt.normalize()

            # quick check for time component (after normalization should be none)
            has_time = df["Date"].notna() & (df["Date"] != df["Date"].dt.normalize())
            report["dates_with_time_component"] = int(has_time.sum())
    else:
        report["null_dates"] = None
        report["dates_with_time_component"] = None

    # --- Step 2: Missingness stats (compute once, don’t print a novel)
    ms = _missing_stats(df)
    report["missing_by_column_top10"] = ms.head(10).to_dict(orient="records")
    report["overall_completeness_pct"] = float((1.0 - df.isna().sum().sum() / df.size) * 100.0)

    # --- Step 3: Drop rows missing core OHLCV
    core_cols = [c for c in config.core_cols if c in df.columns]
    report["core_cols_used"] = core_cols

    removed_missing_core = 0
    if config.drop_missing_core and core_cols:
        mask = df[core_cols].isna().any(axis=1)
        removed_missing_core = int(mask.sum())
        df = df.loc[~mask].reset_index(drop=True)
    report["removed_missing_core_rows"] = removed_missing_core

    # --- Step 4: Duplicates
    before = len(df)

    removed_complete = 0
    if config.remove_complete_duplicates:
        removed_complete = int(df.duplicated().sum())
        if removed_complete:
            df = df.drop_duplicates()
    report["removed_complete_duplicates"] = removed_complete

    removed_ticker_date = 0
    if config.enforce_unique_ticker_date and {"Ticker", "Date"}.issubset(df.columns):
        removed_ticker_date = int(df.duplicated(subset=["Ticker", "Date"]).sum())
        if removed_ticker_date:
            df = df.drop_duplicates(subset=["Ticker", "Date"], keep="first")
    report["removed_ticker_date_duplicates"] = removed_ticker_date
    report["rows_after_duplicates"] = len(df)
    report["rows_removed_duplicates_total"] = before - len(df)

    # --- Step 5: Integrity checks (High < Low)
    removed_high_lt_low = 0
    if config.drop_high_lt_low and {"High", "Low"}.issubset(df.columns):
        mask_bad = df["High"].notna() & df["Low"].notna() & (df["High"] < df["Low"])
        removed_high_lt_low = int(mask_bad.sum())
        if removed_high_lt_low:
            df = df.loc[~mask_bad].reset_index(drop=True)
    report["removed_high_lt_low_rows"] = removed_high_lt_low

    # --- Step 6: Negative prices / volume (flag only)
    neg_prices = 0
    if config.flag_negative_prices:
        price_cols = [c for c in ["Open", "High", "Low", "Close", "Adj Close"] if c in df.columns]
        if price_cols:
            neg_prices = int((df[price_cols] < 0).any(axis=1).sum())
    report["negative_price_rows_flagged"] = neg_prices

    neg_volume = 0
    if config.flag_negative_volume and "Volume" in df.columns:
        neg_volume = int((df["Volume"] < 0).sum())
    report["negative_volume_rows_flagged"] = neg_volume

    # --- Step 7: Optional “high price tickers” filtering (warning: risky logic)
    # Your notebook was removing many tickers based on Open/High > 3500.
    # That can be wrong for real markets (e.g., BRK.A). Keep this OFF unless required.
    if keep_high_price_tickers is not None and {"Ticker", "Open", "High"}.issubset(df.columns):
        keep_set = set(keep_high_price_tickers)
        high_price_mask = (df["Open"] > 3500) | (df["High"] > 3500)
        high_price_tickers = set(df.loc[high_price_mask, "Ticker"].astype(str).unique()) - keep_set
        report["filtered_high_price_tickers_removed"] = sorted(high_price_tickers)
        df = df.loc[~df["Ticker"].astype(str).isin(high_price_tickers)].reset_index(drop=True)
    else:
        report["filtered_high_price_tickers_removed"] = None

    # --- Step 8: Remove abnormal tickers if provided (your fn.get_abnormal_tickers)
    if abnormal_tickers is not None and "Ticker" in df.columns:
        abnormal_clean = {str(t).strip() for t in abnormal_tickers if pd.notna(t)}
        mask_remove = df["Ticker"].astype(str).str.strip().isin(abnormal_clean)
        report["abnormal_tickers_removed"] = sorted(df.loc[mask_remove, "Ticker"].astype(str).unique())
        report["abnormal_rows_removed"] = int(mask_remove.sum())
        df = df.loc[~mask_remove].reset_index(drop=True)
    else:
        report["abnormal_tickers_removed"] = None
        report["abnormal_rows_removed"] = 0

    # --- Step 9: Fix corrupted Adj Close (robust per-ticker scaling)
    fixed = 0
    if config.fix_adj_close and {"Ticker", "Close", "Adj Close"}.issubset(df.columns):
        # ensure numeric
        df["Close"] = pd.to_numeric(df["Close"], errors="coerce")
        df["Adj Close"] = pd.to_numeric(df["Adj Close"], errors="coerce")

        valid = df.loc[(df["Close"] > 0) & (df["Adj Close"] > 0), ["Ticker", "Close", "Adj Close"]].copy()
        valid["log_ratio"] = np.log(valid["Adj Close"] / valid["Close"])

        stats = valid.groupby("Ticker")["log_ratio"].agg(
            med="median",
            mad=lambda s: _mad(s.to_numpy()),
        ).reset_index()

        med_map = stats.set_index("Ticker")["med"]
        mad_map = stats.set_index("Ticker")["mad"]

        med = df["Ticker"].map(med_map)
        madv = df["Ticker"].map(mad_map)
        scale = 1.4826 * madv
        scale = scale.where(np.isfinite(scale) & (scale != 0), np.nan)

        with np.errstate(divide="ignore", invalid="ignore"):
            logr = np.log(df["Adj Close"] / df["Close"])

        z = (logr - med) / scale

        suspect = (
            (df["Close"] <= 0) |
            (df["Adj Close"] <= 0) |
            (~np.isfinite(logr)) |
            (z.abs() > config.adjclose_z_thresh)
        )

        df["AdjClose_Was_Fixed"] = False
        fixed = int(suspect.sum())

        median_ratio = np.exp(med).fillna(1.0)
        df.loc[suspect, "Adj Close"] = df.loc[suspect, "Close"] * median_ratio.loc[suspect]
        df.loc[suspect, "AdjClose_Was_Fixed"] = True

    report["adjclose_fixed_rows"] = fixed

    # --- Step 10: dtype optimizations
    mem_before = df.memory_usage(deep=True).sum()

    if config.ticker_as_category and "Ticker" in df.columns and df["Ticker"].dtype == "object":
        df["Ticker"] = df["Ticker"].astype("category")

    if config.cast_year_int16 and "Year" in df.columns:
        # be safe: only cast if numeric and within range
        try:
            df["Year"] = pd.to_numeric(df["Year"], errors="coerce").astype("Int16")
        except Exception:
            pass

    mem_after = df.memory_usage(deep=True).sum()
    report["memory_before_mb"] = float(mem_before / 1024**2)
    report["memory_after_mb"] = float(mem_after / 1024**2)

    # --- Final summary
    report["final_shape"] = tuple(df.shape)
    report["n_tickers"] = int(df["Ticker"].nunique()) if "Ticker" in df.columns else None
    report["date_min"] = str(df["Date"].min()) if "Date" in df.columns else None
    report["date_max"] = str(df["Date"].max()) if "Date" in df.columns else None

    if config.verbose >= 1:
        lg.info(
            "Preprocess done | rows=%s cols=%s | removed_missing_core=%s | removed_dupes=%s | removed_high<low=%s | adjclose_fixed=%s",
            df.shape[0], df.shape[1],
            report["removed_missing_core_rows"],
            report["rows_removed_duplicates_total"],
            report["removed_high_lt_low_rows"],
            report["adjclose_fixed_rows"],
        )

    return df, report


def format_preprocess_report(report: Dict[str, Any]) -> str:
    """Pretty single-block summary for notebook printing (no spam)."""
    lines = []
    lines.append("=" * 70)
    lines.append("PREPROCESSING SUMMARY")
    lines.append("=" * 70)
    lines.append(f"Final shape: {report.get('final_shape')}")
    lines.append(f"Tickers: {report.get('n_tickers')}")
    lines.append(f"Date range: {report.get('date_min')} → {report.get('date_max')}")
    lines.append("-" * 70)
    lines.append(f"Null dates: {report.get('null_dates')}")
    lines.append(f"Rows removed (missing core): {report.get('removed_missing_core_rows')}")
    lines.append(f"Rows removed (duplicates): {report.get('rows_removed_duplicates_total')}")
    lines.append(f"Rows removed (High < Low): {report.get('removed_high_lt_low_rows')}")
    lines.append(f"Adj Close fixed rows: {report.get('adjclose_fixed_rows')}")
    lines.append("-" * 70)
    lines.append(f"Completeness: {report.get('overall_completeness_pct'):.2f}%")
    lines.append(f"Memory: {report.get('memory_before_mb'):.2f}MB → {report.get('memory_after_mb'):.2f}MB")
    lines.append("=" * 70)
    return "\n".join(lines)








# Windows reserved device names (invalid even with extensions)
_WINDOWS_RESERVED = {
    "CON", "PRN", "AUX", "NUL",
    *(f"COM{i}" for i in range(1, 10)),
    *(f"LPT{i}" for i in range(1, 10)),
}


@dataclass(frozen=True)

class StockDatasetInfo:
    source: str
    dataset_path: Path
    stocks_dir: Path
    companies_loaded: int
    companies_failed: int
    records: int
    memory_gb: float

    def pretty(self) -> str:
        return (
            "StockDatasetInfo\n"
            f"  source:            {self.source}\n"
            f"  dataset_path:      {self.dataset_path}\n"
            f"  stocks_dir:        {self.stocks_dir}\n"
            f"  companies_loaded:  {self.companies_loaded:,}\n"
            f"  companies_failed:  {self.companies_failed:,}\n"
            f"  records:           {self.records:,}\n"
            f"  memory_gb:         {self.memory_gb:.2f} GB\n"
        )

    def __str__(self) -> str:
        # makes print(info) readable
        return self.pretty()


def _is_windows() -> bool:
    return platform.system() == "Windows"


def _default_cache_root() -> Path:
    return Path(r"C:\kaggledata") if _is_windows() else (Path.home() / ".kaggledata")


def _sanitize_windows_basename(name: str) -> str:
    """
    Make a filename safe for Windows extraction.
    - Fix reserved device names (PRN, CON, etc.), even if they have extensions.
    - Strip trailing spaces/dots (also invalid on Windows).
    """
    # Split extension, check device name on the stem
    if "." in name:
        stem, ext = name.split(".", 1)
        ext = "." + ext
    else:
        stem, ext = name, ""

    stem_clean = stem.rstrip(" .")
    if stem_clean.upper() in _WINDOWS_RESERVED:
        stem_clean = f"{stem_clean}__"  # e.g. PRN -> PRN__

    return (stem_clean + ext).rstrip(" .")


def _extract_zip_windows_safe(zip_path: Path, dest_dir: Path) -> Path:
    dest_dir.mkdir(parents=True, exist_ok=True)

    with zipfile.ZipFile(zip_path, "r") as zf:
        for member in zf.infolist():
            # Directories
            if member.is_dir():
                continue

            parts = Path(member.filename).parts
            safe_parts = []
            for p in parts[:-1]:
                safe_parts.append(p)  # directories are fine
            basename = parts[-1]
            if _is_windows():
                basename = _sanitize_windows_basename(basename)
            safe_rel = Path(*safe_parts) / basename

            target_path = dest_dir / safe_rel
            target_path.parent.mkdir(parents=True, exist_ok=True)

            with zf.open(member, "r") as src, open(target_path, "wb") as dst:
                dst.write(src.read())

    return dest_dir


def _find_existing_dataset(cache_root: Path, short_root: Path, min_csv_files: int) -> Path | None:
    possible_paths = [
        cache_root / "datasets" / "jacksoncrow" / "stock-market-dataset" / "versions" / "2",
        cache_root / "datasets" / "jacksoncrow" / "stock-market-dataset" / "versions" / "1",
        short_root / "datasets" / "jacksoncrow" / "stock-market-dataset" / "versions" / "2",
        short_root / "unzipped",
    ]

    for path in possible_paths:
        if path.exists():
            csv_files = list(path.rglob("*.csv"))
            if len(csv_files) >= min_csv_files:
                return path

    return None


def _locate_stocks_dir(dataset_path: Path) -> Path:
    stocks_dir = dataset_path / "stocks"
    if stocks_dir.exists():
        return stocks_dir

    candidates = list(dataset_path.rglob("stocks"))
    if candidates:
        return candidates[0]

    # fallback: maybe the root itself contains csv files
    return dataset_path


def load_stock_market_dataset(
    *,
    dataset_name: str = "jacksoncrow/stock-market-dataset",
    cache_root: Path | None = None,
    short_root: Path | None = None,
    downloads_zip: Path | None = None,
    use_kagglehub: bool = True,
    force_download: bool = False,
    min_csv_files: int = 100,
    tickers: list[str] | None = None,
    max_companies: int | None = None,
    verbose: bool = False,
) -> tuple[dict[str, pd.DataFrame], StockDatasetInfo]:
    """
    Loads the Kaggle 'jacksoncrow/stock-market-dataset' robustly across platforms:
    1) Use existing cache if present
    2) Otherwise try kagglehub download (optional)
    3) Otherwise fallback to manual archive.zip extraction (Windows-safe names)

    Returns:
        all_data: dict[ticker -> DataFrame]
        info: StockDatasetInfo with paths + load stats

    Notes:
        Loading *all* companies can take ~GBs of RAM. Use `tickers=[...]` if you only need a subset.
    """
    logger = logging.getLogger("stock_loader")
    if not logger.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(logging.Formatter("%(message)s"))
        logger.addHandler(handler)
    logger.setLevel(logging.INFO if verbose else logging.WARNING)

    cache_root = cache_root or _default_cache_root()
    short_root = short_root or (cache_root / "stock-market-dataset")
    downloads_zip = downloads_zip or (Path.home() / "Downloads" / "archive.zip")

    cache_root.mkdir(parents=True, exist_ok=True)
    short_root.mkdir(parents=True, exist_ok=True)

    # kagglehub respects this environment variable
    os.environ["KAGGLEHUB_CACHE"] = str(cache_root)

    source = ""
    dataset_path = _find_existing_dataset(cache_root, short_root, min_csv_files=min_csv_files)
    if dataset_path is not None:
        source = "cache"
        logger.info(f"[stock_loader] Using cached dataset at: {dataset_path}")
    else:
        logger.info("[stock_loader] No valid cache found.")

    # Try kagglehub
    if dataset_path is None and use_kagglehub:
        logger.info("[stock_loader] Trying kagglehub download...")
        try:
            import kagglehub  # optional dependency

            dataset_path_str = kagglehub.dataset_download(dataset_name, force_download=force_download)
            candidate = Path(dataset_path_str)
            csv_files = list(candidate.rglob("*.csv"))
            if len(csv_files) >= min_csv_files:
                dataset_path = candidate
                source = "kagglehub"
                logger.info(f"[stock_loader] kagglehub OK: {candidate} ({len(csv_files):,} csv)")
            else:
                logger.info(f"[stock_loader] kagglehub returned insufficient files ({len(csv_files):,}).")
        except ImportError as e:
            logger.info(f"[stock_loader] kagglehub not installed: {e}")
        except Exception as e:
            # Third-party library can throw many different exceptions; keep this contained here.
            logger.info(f"[stock_loader] kagglehub failed: {e}")

    # Fallback: manual zip
    if dataset_path is None:
        if not downloads_zip.exists():
            raise FileNotFoundError(
                "FAILED TO LOAD DATASET.\n"
                f"- No cache found in: {cache_root}\n"
                f"- kagglehub disabled/failed\n"
                f"- archive.zip not found at: {downloads_zip}\n\n"
                "Fix:\n"
                "1) Download the Kaggle dataset manually\n"
                "2) Save it as 'archive.zip' in your Downloads folder (or pass downloads_zip=...)\n"
                "3) Re-run."
            )

        logger.info(f"[stock_loader] Extracting ZIP: {downloads_zip}")
        extracted_dir = short_root / "unzipped"
        dataset_path = _extract_zip_windows_safe(downloads_zip, extracted_dir)
        source = "zip"
        logger.info(f"[stock_loader] Extraction OK: {dataset_path}")

    stocks_dir = _locate_stocks_dir(dataset_path)
    all_csv_files = sorted(stocks_dir.glob("*.csv"))
    if not all_csv_files:
        raise FileNotFoundError(
            f"No CSV files found in stocks_dir={stocks_dir}\n"
            f"dataset_path={dataset_path}"
        )

    # Filter tickers if requested
    if tickers is not None:
        wanted = {t.upper() for t in tickers}
        all_csv_files = [p for p in all_csv_files if p.stem.upper() in wanted]

    if max_companies is not None:
        all_csv_files = all_csv_files[:max_companies]

    all_data: dict[str, pd.DataFrame] = {}
    failed = 0

    # Keep error handling specific to parsing / IO
    for csv_file in all_csv_files:
        ticker = csv_file.stem
        try:
            all_data[ticker] = pd.read_csv(csv_file)
        except (FileNotFoundError, PermissionError, OSError, pd.errors.EmptyDataError, pd.errors.ParserError):
            failed += 1

    records = sum(len(df) for df in all_data.values())
    mem_gb = sum(df.memory_usage(deep=True).sum() for df in all_data.values()) / (1024**3)

    info = StockDatasetInfo(
        source=source,
        dataset_path=dataset_path,
        stocks_dir=stocks_dir,
        companies_loaded=len(all_data),
        companies_failed=failed,
        records=records,
        memory_gb=mem_gb,
    )
    return all_data, info




def combine_all(all_data):
    df = pd.concat(
        (d.assign(Ticker=t) for t, d in all_data.items()),
        ignore_index=True
    )
    df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
    df = df.sort_values(["Ticker", "Date"], kind="mergesort").reset_index(drop=True)
    return df


def show_3_random_points(df, seed=42):
    rng = np.random.default_rng(seed)

    tickers = df["Ticker"].dropna().unique()
    if len(tickers) == 0:
        print("No tickers found.")
        return

    k = min(3, len(tickers))
    chosen = rng.choice(tickers, size=k, replace=False)

    rows = []
    for t in chosen:
        sub = df[df["Ticker"] == t]
        rows.append(sub.sample(1, random_state=int(rng.integers(0, 1_000_000))))
    sample_df = pd.concat(rows, ignore_index=True)

    cols = [c for c in ["Date","Ticker","Open","High","Low","Close","Adj Close","Volume"] if c in df.columns]
    print("="*70)
    print("RANDOM SAMPLE (3 different tickers)")
    print("="*70)
    print(sample_df[cols].to_string(index=False))


def missing_summary(df, top=15):
    miss = df.isna().sum()
    miss = miss[miss > 0].sort_values(ascending=False)

    print("\n" + "="*70)
    print("MISSING VALUES (only columns with missing)")
    print("="*70)
    if len(miss) == 0:
        print("No missing values.")
        return

    out = pd.DataFrame({
        "missing_count": miss,
        "missing_%": (miss / len(df) * 100).round(3)
    })
    print(out.head(top).to_string())


def stats_table(df):
    # keep the usual OHLCV-ish columns if they exist; otherwise use all numeric cols
    preferred = ["Open","High","Low","Close","Adj Close","Volume"]
    cols = [c for c in preferred if c in df.columns]

    if not cols:
        cols = df.select_dtypes("number").columns.tolist()

    stats_order = ["count","mean","std","min","25%","50%","75%","max"]
    table = df[cols].describe().loc[stats_order]

    print("\n" + "="*70)
    print("DESCRIPTIVE STATS (rows=stats, columns=features)")
    print("="*70)
    print(table.to_string())


def dataset_overview(df):
    print("="*70)
    print("DATASET OVERVIEW")
    print("="*70)
    print(f"rows:       {len(df):,}")
    print(f"tickers:    {df['Ticker'].nunique():,}")
    print(f"columns:    {df.shape[1]}")
    if "Date" in df.columns:
        print(f"date range: {df['Date'].min()} -> {df['Date'].max()}")
    print(f"memory:     {df.memory_usage(deep=True).sum() / 1024**2:.2f} MB")






    
def read_tickers(csv_path: str | Path) -> list[str]:
    df = pd.read_csv(csv_path)

    # robust column detection
    candidates = ["Ticker", "ticker", "Symbol", "symbol", "NASDAQ Symbol", "Trading Symbol"]
    col = next((c for c in candidates if c in df.columns), None)
    if col is None:
        raise ValueError(f"No ticker column found in {csv_path}. Columns={list(df.columns)}")

    tickers = (
        df[col]
        .astype(str)
        .str.upper()
        .str.strip()
        .replace({"": pd.NA, "NAN": pd.NA})
        .dropna()
        .unique()
        .tolist()
    )
    return tickers




from dataclasses import dataclass
from pathlib import Path
import pandas as pd


# ---------- small helpers ----------
def _read_tickers_from_csv(csv_path: str | Path) -> list[str]:
    csv_path = Path(csv_path)
    df = pd.read_csv(csv_path)

    candidates = ["Ticker", "ticker", "Symbol", "symbol", "Trading Symbol", "NASDAQ Symbol"]
    col = next((c for c in candidates if c in df.columns), None)
    if col is None:
        # fallback: first column
        col = df.columns[0]

    tickers = (
        df[col]
        .astype(str)
        .str.upper()
        .str.strip()
        .replace({"": pd.NA, "NAN": pd.NA})
        .dropna()
        .drop_duplicates()
        .tolist()
    )
    return tickers



def _yf_download_one(ticker: str, start: pd.Timestamp | None, end: pd.Timestamp, debug: bool = False) -> pd.DataFrame:
    import yfinance as yf
    import pandas as pd

    def dbg(msg: str):
        if debug:
            print(msg)

    kwargs = dict(interval="1d", auto_adjust=False, progress=False, threads=True)

    if start is None:
        dbg(f"    [yf] {ticker}: period=max")
        out = yf.download(ticker, period="max", **kwargs)
    else:
        dbg(f"    [yf] {ticker}: start={start.date()} end={end.date()}")
        out = yf.download(
            ticker,
            start=start.strftime("%Y-%m-%d"),
            end=end.strftime("%Y-%m-%d"),
            **kwargs
        )

    if out is None or out.empty:
        dbg(f"    [yf] {ticker}: EMPTY")
        return pd.DataFrame()

    # Make index -> Date reliably
    out = out.copy()
    out.index = pd.to_datetime(out.index, errors="coerce")
    out = out[~out.index.isna()]
    out.index.name = "Date"
    out = out.reset_index()

    # ✅ Flatten MultiIndex columns: ('Open','AAPL') -> 'Open', ('Date','') -> 'Date'
    if isinstance(out.columns, pd.MultiIndex):
        out.columns = out.columns.get_level_values(0)
    else:
        out.columns = [c[0] if isinstance(c, tuple) else c for c in out.columns]

    # Keep only the expected schema
    cols = ["Date", "Open", "High", "Low", "Close", "Adj Close", "Volume"]
    out = out[[c for c in cols if c in out.columns]]

    if debug and "Date" in out.columns and len(out):
        dbg(f"    [yf] {ticker}: rows={len(out)} range={out['Date'].min()} -> {out['Date'].max()} cols={list(out.columns)}")

    return out


@dataclass(frozen=True)
class OurStockBuildReport:
    universe_size: int
    base_tickers_found: int
    base_tickers_missing: list[str]
    final_tickers: int
    final_rows: int
    max_date: str
    saved_csv: str

    def __str__(self) -> str:
        return (
            "OurStockBuildReport\n"
            f"  universe_size:        {self.universe_size}\n"
            f"  base_tickers_found:   {self.base_tickers_found}\n"
            f"  base_tickers_missing: {len(self.base_tickers_missing)} {self.base_tickers_missing}\n"
            f"  final_tickers:        {self.final_tickers}\n"
            f"  final_rows:           {self.final_rows:,}\n"
            f"  max_date:             {self.max_date}\n"
            f"  saved_csv:            {self.saved_csv}\n"
        )

def build_our_stock_dataset(
    *,
    all_data: dict[str, pd.DataFrame] | None = None,
    df: pd.DataFrame | None = None,
    innovation_csv: str | Path = "data/innovation_sector_exports/14_top25_innovation_companies.csv",
    healthcare_csv: str | Path = "data/healthcare_sector_exports/01_top25_healthcare_companies.csv",
    out_csv: str | Path = "data/our_stock.csv",
    extend_with_yfinance: bool = True,
    yfinance_ticker_map: dict[str, str] | None = None,  # e.g. {"META": "FB"} if needed
    verbose: bool = True,
    debug: bool = False,
) -> tuple[pd.DataFrame, OurStockBuildReport]:
    """
    1) Build universe tickers from the two CSVs (Top 25 + Top 25)
    2) Filter df to those tickers
    3) Optionally extend each ticker to today and fetch missing tickers using yfinance
       - NEW: validate overlap; if mismatch -> FULL refresh ticker from yfinance
    4) Merge, dedupe on (Ticker, Date), sort, save CSV
    """

    def log(msg: str):
        if verbose:
            print(msg)

    def dbg(msg: str):
        if debug:
            print(msg)

    if (all_data is None) == (df is None):
        raise ValueError("Pass exactly one of: all_data=... OR df=...")

    if df is None:
        df = combine_all(all_data)

    if "Ticker" not in df.columns or "Date" not in df.columns:
        raise ValueError("df must contain at least ['Date','Ticker'] columns")

    df = df.copy()
    df["Ticker"] = df["Ticker"].astype(str).str.upper().str.strip()
    df["Date"] = pd.to_datetime(df["Date"], errors="coerce")

    # ---- universe tickers ----
    t_inno = _read_tickers_from_csv(innovation_csv)
    t_health = _read_tickers_from_csv(healthcare_csv)
    universe = sorted(set(t_inno) | set(t_health)|set(["SPY", "QQQ"]))

    log("=" * 70)
    log(f"Universe tickers ({len(universe)}):")
    log(", ".join(universe))
    log("=" * 70)

    base_have = set(df["Ticker"].dropna().unique())
    missing = sorted(set(universe) - base_have)

    # ---- filter to universe ----
    df_our = df[df["Ticker"].isin(universe)].copy()
    df_our = df_our.dropna(subset=["Date"])

    # ---- yfinance extension ----
    if extend_with_yfinance:
        import numpy as np

        # ---- overlap validation config ----
        OVERLAP_DAYS = 60            # download this much overlap from yfinance when extending
        MISMATCH_TOL = 0.02          # 2% max rel error tolerated on overlap
        MIN_OVERLAP_POINTS = 5       # require at least this many matching dates
        EXTREME_RETURN = 2.0         # abs daily return > 200% => force refresh (split/mix symptom)

        def choose_price_col(old_cols, new_cols):
            for c in ["Adj Close", "Close"]:
                if c in old_cols and c in new_cols:
                    return c
            return None

        def overlap_mismatch(old_t, new_chunk, price_col):
            a = old_t[["Date", price_col]].dropna().copy()
            b = new_chunk[["Date", price_col]].dropna().copy()
            m = a.merge(b, on="Date", suffixes=("_old", "_new"))
            if len(m) < MIN_OVERLAP_POINTS:
                return False, {"reason": "not_enough_overlap", "n": len(m)}

            rel_err = (m[f"{price_col}_new"] / m[f"{price_col}_old"] - 1.0).replace([np.inf, -np.inf], np.nan).dropna()
            if len(rel_err) < MIN_OVERLAP_POINTS:
                return False, {"reason": "not_enough_valid_overlap", "n": int(len(rel_err))}

            max_err = float(rel_err.abs().max())
            return (max_err > MISMATCH_TOL), {"max_rel_err": max_err, "n": int(len(rel_err))}

        def has_extreme_return(series):
            s = series.replace([np.inf, -np.inf], np.nan).dropna()
            if len(s) < 2:
                return False
            return bool((s.abs() > EXTREME_RETURN).any())

        yfinance_ticker_map = yfinance_ticker_map or {}
        end = pd.Timestamp.today().normalize() + pd.Timedelta(days=1)  # exclusive end

        new_chunks: list[pd.DataFrame] = []
        per_ticker_stats = []
        refreshed = []

        # extend existing tickers
        for t in sorted(df_our["Ticker"].unique()):
            old_t = df_our[df_our["Ticker"] == t].sort_values("Date").copy()
            last = old_t["Date"].max()
            if pd.isna(last):
                per_ticker_stats.append((t, "skip_no_last", 0))
                continue

            start = last + pd.Timedelta(days=1)
            if start >= end:
                # no extension needed; keep as is
                per_ticker_stats.append((t, "up_to_date", 0))
                continue

            # IMPORTANT: fetch overlap (not just new tail)
            fetch_start = (last - pd.Timedelta(days=OVERLAP_DAYS)).normalize()
            yf_t = yfinance_ticker_map.get(t, t)
            dbg(f"[extend+validate] {t} using {yf_t}: fetch {fetch_start.date()} -> {end.date()}")
            chunk = _yf_download_one(yf_t, fetch_start, end, debug=debug)

            if chunk.empty:
                per_ticker_stats.append((t, "no_yf_data", 0))
                continue

            chunk = chunk.copy()
            chunk["Ticker"] = t
            chunk["Ticker"] = chunk["Ticker"].astype(str).str.upper().str.strip()
            chunk["Date"] = pd.to_datetime(chunk["Date"], errors="coerce")
            chunk = chunk.dropna(subset=["Date"]).sort_values("Date")

            # choose price column for validation
            price_col = choose_price_col(old_t.columns, chunk.columns)

            # if we can validate, do it
            refresh = False
            info = {}

            if price_col is not None:
                # overlap check on common dates
                bad, info = overlap_mismatch(old_t[old_t["Date"] >= fetch_start], chunk, price_col)
                if bad:
                    refresh = True

                # also extreme-return check on existing tail (catches split/mix even if overlap small)
                old_tail = old_t[old_t["Date"] >= fetch_start].copy()
                if price_col in old_tail.columns:
                    r_old = old_tail[price_col].pct_change()
                    if has_extreme_return(r_old):
                        refresh = True
                        info = {**info, "reason_extreme_return_old": True}

            # decide action
            if refresh:
                dbg(f"[refresh] {t}: mismatch detected {info} -> full history from yfinance")
                full = _yf_download_one(yf_t, None, end, debug=debug)
                if not full.empty:
                    full = full.copy()
                    full["Ticker"] = t
                    full["Ticker"] = full["Ticker"].astype(str).str.upper().str.strip()
                    full["Date"] = pd.to_datetime(full["Date"], errors="coerce")
                    full = full.dropna(subset=["Date"]).sort_values("Date")

                    # replace ticker completely
                    df_our = df_our[df_our["Ticker"] != t].copy()
                    df_our = pd.concat([df_our, full], ignore_index=True)
                    refreshed.append(t)
                    per_ticker_stats.append((t, "refreshed_full", len(full)))
                else:
                    # fallback: if full failed, append only new dates (better than nothing)
                    new_only = chunk[chunk["Date"] > last].copy()
                    if not new_only.empty:
                        new_chunks.append(new_only)
                    per_ticker_stats.append((t, "refresh_failed_appended_tail", len(new_only)))
            else:
                # safe append only new dates
                new_only = chunk[chunk["Date"] > last].copy()
                if not new_only.empty:
                    new_chunks.append(new_only)
                per_ticker_stats.append((t, "appended_tail", len(new_only)))

        # fetch missing tickers full history
        for t in missing:
            yf_t = yfinance_ticker_map.get(t, t)
            dbg(f"[missing] {t} using {yf_t}: fetch full history")
            chunk = _yf_download_one(yf_t, None, end, debug=debug)
            if not chunk.empty:
                chunk = chunk.copy()
                chunk["Ticker"] = t
                new_chunks.append(chunk)
                per_ticker_stats.append((t, "missing_fetched_full", len(chunk)))
            else:
                per_ticker_stats.append((t, "missing_no_data", 0))

        log(f"yfinance: missing tickers to fetch = {missing}")
        log(f"yfinance: downloaded chunks (append) = {len(new_chunks)}")
        if len(refreshed):
            log(f"yfinance: refreshed full history due to mismatch = {sorted(refreshed)}")

        # merge appended chunks (refreshed tickers were already replaced above)
        if new_chunks:
            before_merge_rows = len(df_our)
            before_max = df_our["Date"].max()

            df_new = pd.concat(new_chunks, ignore_index=True)
            df_new["Ticker"] = df_new["Ticker"].astype(str).str.upper().str.strip()
            df_new["Date"] = pd.to_datetime(df_new["Date"], errors="coerce")
            df_new = df_new.dropna(subset=["Date"])

            df_our = pd.concat([df_our, df_new], ignore_index=True)

            before_dedup = len(df_our)
            df_our = df_our.drop_duplicates(subset=["Ticker", "Date"], keep="last")
            after_dedup = len(df_our)

            after_max = df_our["Date"].max()

            log(f"merge: rows before={before_merge_rows:,} | after append={before_dedup:,} | after dedup={after_dedup:,}")
            log(f"dates: before_max={before_max} | after_max={after_max}")

    else:
        dbg("[extend] extend_with_yfinance=False -> skipped")

    # final sort
    df_our = df_our.sort_values(["Ticker", "Date"], kind="mergesort").reset_index(drop=True)

    # save
    out_csv = Path(out_csv)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    df_our.to_csv(out_csv, index=False)

    rep = OurStockBuildReport(
        universe_size=len(universe),
        base_tickers_found=len(set(universe) & base_have),
        base_tickers_missing=missing,
        final_tickers=int(df_our["Ticker"].nunique()),
        final_rows=int(len(df_our)),
        max_date=str(df_our["Date"].max()),
        saved_csv=str(out_csv),
    )

    log(rep)
    return df_our, rep



def add_normalized_volume(event_windows: dict, baseline="event_day") -> dict:
    """
    Adds Normalized_Volume (%) to each window.
    baseline:
      - "event_day": Volume / Volume(t=0) * 100
      - "pre_median": Volume / median(Volume for t<0) * 100  (more robust)
    """
    for name, w in event_windows.items():
        w = w.copy()

        if "Volume" not in w.columns:
            w["Normalized_Volume"] = np.nan
            event_windows[name] = w
            continue

        if baseline == "event_day":
            v0 = w.loc[w["t"] == 0, "Volume"]
            v0 = float(v0.iloc[0]) if len(v0) else np.nan
            base = v0
        else:  # pre_median
            pre = w.loc[w["t"] < 0, "Volume"].dropna()
            base = float(pre.median()) if len(pre) else np.nan

        w["Normalized_Volume"] = (w["Volume"] / base) * 100 if pd.notna(base) and base > 0 else np.nan
        event_windows[name] = w

    return event_windows



def diagnose_missing_tickers_per_event(stock_data_dict, events, window_days=30):
    rows = []
    for ev_name, ev in events.items():
        ev_date = pd.to_datetime(ev["date"])
        for tkr, dft in stock_data_dict.items():
            d = dft.copy()
            d["Date"] = pd.to_datetime(d["Date"], errors="coerce")
            d = d.dropna(subset=["Date"]).sort_values("Date")

            if d.empty:
                reason = "no_data"
            else:
                mn, mx = d["Date"].min(), d["Date"].max()
                need_start = ev_date - pd.Timedelta(days=window_days*2)  # loose bound
                need_end   = ev_date + pd.Timedelta(days=window_days*2)

                if ev_date > mx:
                    reason = "event_after_last_date"
                elif ev_date < mn:
                    reason = "event_before_first_date"
                elif mn > need_start:
                    reason = "not_enough_pre_history"
                elif mx < need_end:
                    reason = "not_enough_post_history"
                else:
                    reason = "should_exist_check_extractor"

            rows.append((ev_name, ev_date.date(), tkr, reason))

    diag = pd.DataFrame(rows, columns=["Event","EventDate","Ticker","Reason"])

    # Keep only tickers that are not "should_exist..."
    return diag
