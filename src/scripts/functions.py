import os
from pathlib import Path
from zipfile import ZipFile
import pandas as pd

import numpy as np
import pandas as pd

# --- CONFIG (tweak if needed) ---
PRICE_CAP = 10_000          # NASDAQ-safe cap; anything above is suspicious
ADJ_MIN, ADJ_MAX = 1e-6, 1e6 # kill absurd Adj Close magnitudes
BIG_JUMP = 0.50             # 50% day move => likely split/special dividend
ETN_OR_NOTES = {'TVIX','VIIX','UGAZ','DGAZ','USLV','DTP','DTW','PBC'}  # optional pre-exclude

def extract_zip_renaming_prn(zip_path: Path, out_dir: Path) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    with ZipFile(zip_path) as z:
        for m in z.infolist():
            # Ensure parent directories exist
            target = out_dir / m.filename
            if m.is_dir():
                target.mkdir(parents=True, exist_ok=True)
                continue

            target.parent.mkdir(parents=True, exist_ok=True)

            # Rename the notorious Windows-reserved PRN.csv (inside etfs/)
            if target.name.lower() == "prn.csv" and target.parent.name.lower() == "etfs":
                target = target.with_name("PRN_ticker.csv")

            with z.open(m) as src, open(target, "wb") as dst:
                dst.write(src.read())
    return out_dir

def has_csvs(root: Path) -> bool:
    return any(root.rglob("*.csv"))


def get_abnormal_tickers(df: pd.DataFrame) -> list[str]:
    x = df.copy()
    x["Date"] = pd.to_datetime(x["Date"], errors="coerce")
    x = x.dropna(subset=["Date","Ticker"]).sort_values(["Ticker","Date"])

    # Basic flags
    x["flag_price_cap"] = x["Close"] > PRICE_CAP

    # Adj Close sanity
    has_adj = "Adj Close" in x.columns
    if has_adj:
        adj = x["Adj Close"]
        x["flag_adj_nonfinite"] = ~np.isfinite(adj)
        x["flag_adj_nonpos"]    = np.where(np.isfinite(adj), adj <= 0, False)
        x["flag_adj_absurd"]    = np.where(np.isfinite(adj), (adj < ADJ_MIN) | (adj > ADJ_MAX), False)
        # Ratio vs Close (scale sanity)
        with np.errstate(divide="ignore", invalid="ignore"):
            ratio = adj / x["Close"]
            log_ratio = np.log(ratio)
        x["flag_adj_ratio_extreme"] = np.abs(log_ratio) > 5  # ~148x diff
    else:
        x["flag_adj_nonfinite"] = False
        x["flag_adj_nonpos"] = False
        x["flag_adj_absurd"] = False
        x["flag_adj_ratio_extreme"] = False


    # Combine
    cols = [
        "flag_price_cap",
        "flag_adj_nonfinite","flag_adj_nonpos","flag_adj_absurd","flag_adj_ratio_extreme"
    ]
    x["weird_row"] = x[cols].any(axis=1) | x["Ticker"].isin(ETN_OR_NOTES)

    # Tickers with ANY weird rows
    weird_tickers = sorted(x.loc[x["weird_row"], "Ticker"].unique().tolist())
    return weird_tickers
# Define outlier detection using IQR method
def detect_outliers_iqr(series, multiplier=1.5):
    Q1 = series.quantile(0.25)
    Q3 = series.quantile(0.75)
    IQR = Q3 - Q1
    lower_bound = Q1 - multiplier * IQR
    upper_bound = Q3 + multiplier * IQR
    outliers = (series < lower_bound) | (series > upper_bound)
    return outliers, lower_bound, upper_bound


def ticker_with_returns(df: pd.DataFrame, ticker: str) -> pd.DataFrame:
    """
    Return a new small DataFrame for the given ticker with a 'Return' column added.
    - Uses Adj Close if present, otherwise Close.
    - First row's Return is NaN (no previous day).
    - Original df is not modified.
    """
    if "Ticker" not in df.columns or "Date" not in df.columns:
        raise ValueError("df must contain 'Ticker' and 'Date' columns.")

    sub = df.loc[df["Ticker"] == ticker].copy()
    if sub.empty:
        raise ValueError(f"No rows found for ticker {ticker!r}.")

    # ensure chronological order
    if not pd.api.types.is_datetime64_any_dtype(sub["Date"]):
        sub["Date"] = pd.to_datetime(sub["Date"], errors="coerce")
    sub = sub.sort_values("Date").reset_index(drop=True)

    price_col = "Adj Close" if "Adj Close" in sub.columns else "Close"
    if price_col not in sub.columns:
        raise ValueError(f"Expected '{price_col}' column is missing for ticker {ticker!r}.")

    sub["Return"] = sub[price_col].pct_change()
    sub["Return"] = sub["Return"].replace([np.inf, -np.inf], np.nan)  # safety

    return sub


def compute_returns(df):
    """
    Compute various return metrics for each ticker
    Uses a robust vectorized approach without complex groupby operations
    """
    print("  Sorting data by Ticker and Date...")
    df = df.copy()
    # df = df.sort_values(['Ticker', 'Date']).reset_index(drop=True)
    
    print("  Computing returns (this may take a moment)...")
    
    # Initialize return columns
    df['Return'] = np.nan
    df['Log_Return'] = np.nan
    if 'Adj Close' in df.columns:
        df['Adj_Return'] = np.nan
    
    # Process each ticker separately to avoid groupby issues
    unique_tickers = df['Ticker'].unique()
    print(f"  Processing {len(unique_tickers):,} tickers...")
    
    ticker_dfs = []
    for i, ticker in enumerate(unique_tickers):
        if (i + 1) % 500 == 0:
            print(f"    Processed {i+1:,}/{len(unique_tickers):,} tickers...")
        
        # Get data for this ticker
        ticker_mask = df['Ticker'] == ticker
        ticker_data = df[ticker_mask].copy()
        
        # Compute returns using simple shift
        ticker_data['Return'] = ticker_data['Close'].pct_change()*100
        ticker_data['Log_Return'] = np.log(ticker_data['Close'] / ticker_data['Close'].shift(1))
        
        if 'Adj Close' in ticker_data.columns:
            ticker_data['Adj_Return'] = ticker_data['Adj Close'].pct_change()*100
        
        ticker_dfs.append(ticker_data)
    
    # Combine all tickers back together
    print("  Combining results...")
    df = pd.concat(ticker_dfs, ignore_index=True)
    
    print("  ✓ Returns computed successfully!")
    return df

def ticker_volatility(df, ticker, windows=(5,20,60)):
    sub = df[df["Ticker"] == ticker].copy().sort_values("Date")
    for w in windows:
        sub[f"Volatility_{w}d"] = sub["Return"].rolling(w, min_periods=w//2).std()
    return sub

def compute_volatility(df, windows=[5, 20, 60]):
    """
    Compute rolling volatility (standard deviation of returns)
    """
    df = df.copy()
    
    for window in windows:
        col_name = f'Volatility_{window}d'
        df[col_name] = df.groupby('Ticker')['Return'].transform(
            lambda x: x.rolling(window=window, min_periods=window//2).std()
        )
    
    return df




def technicals_for_ticker(df: pd.DataFrame, ticker: str) -> pd.DataFrame:
    """
    Build technical indicators for ONE ticker and return a new DataFrame.
    - Moving Averages: MA_5d, MA_20d, MA_50d, MA_200d (on Close)
    - Momentum: Momentum_5d, Momentum_20d  (pct change of Close over N days)
    - Volume_MA_20d and Volume_Ratio (Volume / Volume_MA_20d) if Volume exists
    """
    if "Ticker" not in df.columns or "Date" not in df.columns:
        raise ValueError("df must contain 'Ticker' and 'Date' columns.")

    sub = df.loc[df["Ticker"] == ticker].copy()
    if sub.empty:
        raise ValueError(f"No rows found for ticker {ticker!r}.")

    # Ensure chronological order
    if not pd.api.types.is_datetime64_any_dtype(sub["Date"]):
        sub["Date"] = pd.to_datetime(sub["Date"], errors="coerce")
    sub = sub.sort_values("Date").reset_index(drop=True)

    # --- Moving Averages (on Close) ---
    for window in (5, 20, 50, 200):
        sub[f"MA_{window}d"] = sub["Close"].rolling(window=window, min_periods=1).mean()

    # --- Momentum (rate of change of Close over N days) ---
    for window in (5, 20):
        sub[f"Momentum_{window}d"] = sub["Close"].pct_change(periods=window)

    # --- Volume MA and ratio (if Volume is present) ---
    if "Volume" in sub.columns:
        sub["Volume_MA_20d"] = sub["Volume"].rolling(window=20, min_periods=1).mean()
        sub["Volume_Ratio"]  = sub["Volume"] / sub["Volume_MA_20d"]
        sub["Volume_Ratio"].replace([np.inf, -np.inf], np.nan, inplace=True)

    return sub


def add_technical_indicators(df):
    """
    Add moving averages and momentum indicators
    """
    df = df.copy()
    
    # Moving Averages
    for window in [5, 20, 50, 200]:
        col_name = f'MA_{window}d'
        df[col_name] = df.groupby('Ticker')['Close'].transform(
            lambda x: x.rolling(window=window, min_periods=1).mean()
        )
    
    # Price momentum (rate of change over N days)
    for window in [5, 20]:
        col_name = f'Momentum_{window}d'
        df[col_name] = df.groupby('Ticker')['Close'].transform(
            lambda x: x.pct_change(periods=window)
        )
    
    # Volume moving average
    df['Volume_MA_20d'] = df.groupby('Ticker')['Volume'].transform(
        lambda x: x.rolling(window=20, min_periods=1).mean()
    )
    
    # Volume ratio (current volume vs 20-day average)
    df['Volume_Ratio'] = df['Volume'] / df['Volume_MA_20d']
    
    return df

def detect_volume_anomalies(df, threshold=2.0):
    """
    Flag days where volume is significantly higher than normal
    threshold: Volume_Ratio above this value is considered anomalous
    """
    df = df.copy()
    
    # Flag volume spikes
    df['Volume_Spike'] = (df['Volume_Ratio'] > threshold).astype(int)
    
    # Compute z-score for volume (within each ticker)
    df['Volume_ZScore'] = df.groupby('Ticker')['Volume'].transform(
        lambda x: (x - x.mean()) / x.std()
    )
    
    # Extreme volume flag (z-score > 3)
    df['Extreme_Volume'] = (abs(df['Volume_ZScore']) > 3).astype(int)
    
    return df
