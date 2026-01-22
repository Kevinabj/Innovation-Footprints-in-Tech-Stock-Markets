"""
Convenience helpers for building Plotly candlestick figures without
copy/pasting the warm-up, windowing, and indicator wiring each time.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Sequence

import pandas as pd
import plotly.graph_objects as go

from utils.charting import load_monthly_stock, build_candlestick_figure


DISPLAY_PERIOD_BY_TIMEFRAME = {
    "D": 200,   # ~9 months of trading days
    "W": 120,   # ~2.5 years of weekly bars
    "M": 120,   # ~10 years of monthly bars
    "Q": 80,    # ~20 years of quarterly bars
}
BUFFER_FACTOR_DEFAULT = 1.5


@dataclass
class SliceConfig:
    dataset_label: str                 # label used inside your dataframe (e.g. "AppleFinalData")
    source_symbol: Optional[str] = None  # Yahoo symbol (e.g. "AAPL"); defaults to dataset_label.upper()
    start_date: Optional[str | pd.Timestamp] = None
    end_date: Optional[str | pd.Timestamp] = None
    timeframe: str = "D"
    display_period: Optional[int] = None
    buffer_factor: float = BUFFER_FACTOR_DEFAULT
    moving_average_windows: Sequence[int] = (20, 50, 200)
    show_volume: bool = True
    show_rsi: bool = True
    rsi_window: int = 14
    log_scale: bool = False


def build_slice_figure(df: pd.DataFrame, config: SliceConfig) -> go.Figure:
    """
    Given the full feature dataframe and a SliceConfig, return a candlestick figure.
    Handles:
        - extracting the ticker rows
        - fetching warm-up history via load_monthly_stock
        - trimming to the visible window
        - wiring build_candlestick_figure with sensible defaults
    """
    timeframe = config.timeframe.upper()
    default_display = DISPLAY_PERIOD_BY_TIMEFRAME.get(timeframe, 200)
    display_period_for_buffer = config.display_period if config.display_period is not None else default_display
    buffer_periods = int(display_period_for_buffer * config.buffer_factor)
    clamp_to_display = (
        config.display_period is not None or (config.start_date is None and config.end_date is None)
    )

    source_symbol = (config.source_symbol or config.dataset_label).upper()

    # Extract the per-ticker daily data we already have
    daily = (
        df[df["Ticker"] == config.dataset_label]
        [["Date", "Open", "High", "Low", "Close", "Volume"]]
        .dropna(subset=["Date"])
        .sort_values("Date")
        .copy()
    )
    if daily.empty:
        raise ValueError(f"No rows found for ticker label '{config.dataset_label}'.")

    daily["Ticker"] = source_symbol  # ensure load_monthly_stock sees the correct label

    # Pull a window + warm-up from the charting helper
    window = load_monthly_stock(
        ticker=source_symbol,
        all_data={source_symbol: daily},
        timeframe=timeframe,
        start_date=config.start_date,
        end_date=config.end_date,
        lookback=display_period_for_buffer,
        indicator_buffer=buffer_periods,
    )

    view_window = window.copy()
    if config.start_date is not None:
        start_ts = pd.to_datetime(config.start_date)
        view_window = view_window[view_window["Date"] >= start_ts]
    if config.end_date is not None:
        end_ts = pd.to_datetime(config.end_date)
        view_window = view_window[view_window["Date"] <= end_ts]

    if view_window.empty:
        raise ValueError("After applying the requested window there is no data to plot.")

    if clamp_to_display:
        limit = min(display_period_for_buffer, len(view_window))
        if config.start_date is not None:
            visible = view_window.head(limit)
        else:
            visible = view_window.tail(limit)
    else:
        visible = view_window

    figure = build_candlestick_figure(
        window,
        ticker=source_symbol,
        log_scale=config.log_scale,
        moving_average_windows=config.moving_average_windows,
        show_volume=config.show_volume,
        show_rsi=config.show_rsi,
        rsi_window=config.rsi_window,
        timeframe=timeframe,
        timeframe_label={"D": "Daily", "W": "Weekly", "M": "Monthly", "Q": "Quarterly"}.get(timeframe, timeframe),
        visible_window=visible,
    )

    # Clamp the x-axis to the requested slice
    figure.update_xaxes(range=[visible["Date"].iloc[0], visible["Date"].iloc[-1]], matches=None)

    return figure
