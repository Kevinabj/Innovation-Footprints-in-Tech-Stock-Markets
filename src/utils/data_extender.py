"""
Utilities for extending the stock dataset with fresh Yahoo Finance data.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Mapping, Optional

import pandas as pd

try:
    import yfinance as yf
except ImportError as exc:  
    raise ImportError(
        "yfinance is required for src.utils.data_extender but is not installed."
    ) from exc


PRICE_COLUMNS: tuple[str, ...] = ("Open", "High", "Low", "Close", "Adj Close")
EXPECTED_COLUMNS: tuple[str, ...] = PRICE_COLUMNS + ("Volume",)


@dataclass(frozen=True)
class DownloadConfig:
    symbol: str
    start: pd.Timestamp
    end: Optional[pd.Timestamp]
    auto_adjust: bool = False
    include_actions: bool = True


def _ensure_naive_timestamp(value: Optional[str | pd.Timestamp]) -> Optional[pd.Timestamp]:
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return None
    ts = pd.Timestamp(value)
    if ts.tzinfo is not None and ts.tzinfo.utcoffset(ts) is not None:
        ts = ts.tz_localize(None)
    return ts


def _prepare_ohlcv_frame(config: DownloadConfig) -> pd.DataFrame:
    raw = yf.download(
        config.symbol,
        start=config.start,
        end=config.end,
        auto_adjust=True,     
        actions=False,        
        progress=False,
    )

    if raw.empty:
        return pd.DataFrame(columns=("Date", *EXPECTED_COLUMNS))

    if isinstance(raw.columns, pd.MultiIndex):
        if config.symbol in raw.columns.get_level_values(-1):
            raw = raw.xs(config.symbol, axis=1, level=-1)
        else:
            raw = raw.droplevel(-1, axis=1)

    if "Adj Close" not in raw.columns and "Close" in raw.columns:
        raw["Adj Close"] = raw["Close"]
    missing = set(EXPECTED_COLUMNS) - set(raw.columns)

    if missing:
        raise ValueError(
            f"{config.symbol}: expected columns missing from Yahoo response: {sorted(missing)}"
        )

    adjusted = raw.copy()
    adjusted["Volume"] = adjusted["Volume"].round()

    ohlcv = (
        adjusted.reset_index()
        .rename(columns={"index": "Date"})
        .loc[:, ["Date", *EXPECTED_COLUMNS]]
    )
    ohlcv["Date"] = pd.to_datetime(ohlcv["Date"]).dt.tz_localize(None)
    return ohlcv


def fetch_kaggle_style_history(
    symbol: str,
    *,
    start: Optional[str | pd.Timestamp] = None,
    end: Optional[str | pd.Timestamp] = None,
) -> pd.DataFrame:
    start_ts = (
        _ensure_naive_timestamp(start)
        if start is not None
        else pd.Timestamp("1900-01-01")
    )
    end_ts = _ensure_naive_timestamp(end)

    config = DownloadConfig(symbol=symbol, start=start_ts, end=end_ts)
    frame = _prepare_ohlcv_frame(config)
    frame["Ticker"] = symbol.upper()
    return frame


def extend_dataset_with_history(
    df: pd.DataFrame,
    symbol: str,
    *,
    source_symbol: Optional[str] = None,
    end: Optional[str | pd.Timestamp] = None,
) -> pd.DataFrame:
    """
    Reload the requested ticker from Yahoo Finance and merge it with the
    existing dataset, keeping all other tickers untouched.

    Args:
        df: Long-form dataframe that includes ``Ticker`` and ``Date`` columns.
        symbol: The ticker label used in ``df`` (e.g., ``AppleFinalData``).
        source_symbol: The Yahoo Finance symbol to download (defaults to ``symbol``).
        end: Optional end date for the download.
    """

    if "Ticker" not in df.columns or "Date" not in df.columns:
        missing = {"Ticker", "Date"} - set(df.columns)
        raise ValueError(
            f"extend_dataset_with_history expects columns {sorted(missing)} to exist in the incoming frame."
        )

    base = df[df["Ticker"] != symbol].copy()

    global_min = pd.to_datetime(df["Date"], errors="coerce").min()
    start_ts = (
        _ensure_naive_timestamp(global_min)
        if pd.notna(global_min)
        else pd.Timestamp("1900-01-01")
    )

    fetch_symbol = (source_symbol or symbol).upper()
    fetch_end = _ensure_naive_timestamp(end)
    fresh = fetch_kaggle_style_history(fetch_symbol, start=start_ts, end=fetch_end)
    if fresh.empty:
        return df.copy()

    fresh = fresh.copy()
    fresh["Ticker"] = symbol

    missing_cols = [col for col in df.columns if col not in fresh.columns]
    for col in missing_cols:
        fresh[col] = pd.NA
    fresh = fresh[df.columns]

    merged = (
        pd.concat([base, fresh], ignore_index=True)
        .drop_duplicates(subset=["Ticker", "Date"], keep="last")
        .sort_values(["Ticker", "Date"])
        .reset_index(drop=True)
    )
    return merged


def extend_multiple(
    df: pd.DataFrame,
    symbols: Iterable[str] | Mapping[str, str],
    *,
    end: Optional[str | pd.Timestamp] = None,
) -> pd.DataFrame:
    """
    Extend ``df`` with the latest data for each ticker in ``symbols``.

    ``symbols`` can be:
        - an iterable of labels already present in ``df`` 
        - or a mapping ``{existing_label: yahoo_symbol}``.
    """

    if isinstance(symbols, Mapping):
        iterator = symbols.items()
    else:
        iterator = ((symbol, None) for symbol in symbols)
    
    extended = df
    for target_symbol, source_symbol in iterator:
        extended = extend_dataset_with_history(
            extended,
            target_symbol,
            source_symbol=source_symbol,
            end=end,
        )
    return extended
