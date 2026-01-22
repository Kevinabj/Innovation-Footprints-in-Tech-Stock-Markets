"""
Event Analysis Utility
======================

Functions for extracting and analyzing event windows from stock data.

Usage:
    from src.utils.event_analysis import extract_event_window, fetch_stock_data

Example:
    df = fetch_stock_data('NVDA', '2023-01-01', '2023-12-31')
    window = extract_event_window(df, '2023-05-24', window_days=30)
"""

import pandas as pd
import numpy as np
from typing import Optional, Tuple
from datetime import datetime, timedelta


def fetch_stock_data(
    ticker: str,
    start_date: str,
    end_date: str
) -> Optional[pd.DataFrame]:
    """
    Fetch stock data from Yahoo Finance for a given ticker and date range.
    
    Parameters
    ----------
    ticker : str
        Stock ticker symbol (e.g., 'NVDA', 'AAPL')
    start_date : str
        Start date in YYYY-MM-DD format
    end_date : str
        End date in YYYY-MM-DD format
    
    Returns
    -------
    pd.DataFrame or None
        DataFrame with Date, Open, High, Low, Close, Volume columns
        Returns None if data fetch fails
    
    Examples
    --------
    >>> df = fetch_stock_data('NVDA', '2023-01-01', '2023-12-31')
    >>> print(df.columns)
    Index(['Date', 'Open', 'High', 'Low', 'Close', 'Volume'], dtype='object')
    """
    try:
        import yfinance as yf
        stock = yf.Ticker(ticker)
        df = stock.history(start=start_date, end=end_date)
        df = df.reset_index()
        df['Date'] = pd.to_datetime(df['Date']).dt.tz_localize(None)
        return df
    except Exception as e:
        print(f"Error fetching {ticker}: {e}")
        return None


def extract_event_window(
    df: pd.DataFrame,
    event_date: str,
    window_days: int = 30,
    verbose: bool = True
) -> Optional[pd.DataFrame]:
    """
    Extract event window around a specific date.
    
    Parameters
    ----------
    df : pd.DataFrame
        Stock data with Date column
    event_date : str
        Event date in YYYY-MM-DD format
    window_days : int, default=30
        Number of trading days before and after event
    verbose : bool, default=True
        Whether to print warnings for date adjustments
        
    Returns
    -------
    pd.DataFrame or None
        Event window data with columns:
        - Original stock data columns
        - t: Relative time index (t=0 at event)
        - Cumulative_Return_From_Event: Cumulative return from event day (%)
        Returns None if insufficient data
    
    Examples
    --------
    >>> df = fetch_stock_data('NVDA', '2023-01-01', '2023-12-31')
    >>> window = extract_event_window(df, '2023-05-24', window_days=30)
    >>> print(window[['Date', 't', 'Cumulative_Return_From_Event']].head())
    """
    if df is None or len(df) == 0:
        return None
    
    event_date = pd.to_datetime(event_date)
    
    # Ensure Date column is datetime
    df = df.copy()
    df['Date'] = pd.to_datetime(df['Date'])
    df = df.sort_values('Date').reset_index(drop=True)
    
    # Find the event date index (or nearest trading day)
    if event_date in df['Date'].values:
        event_idx = df[df['Date'] == event_date].index[0]
    else:
        # Find nearest trading day after event
        future_dates = df[df['Date'] > event_date]
        if len(future_dates) == 0:
            # Try finding nearest date before event
            past_dates = df[df['Date'] < event_date]
            if len(past_dates) == 0:
                return None
            event_idx = past_dates.index[-1]
            if verbose:
                print(f"   ⚠️ Event date {event_date.date()} not a trading day, using {df.loc[event_idx, 'Date'].date()}")
        else:
            event_idx = future_dates.index[0]
            if verbose:
                print(f"   ⚠️ Event date {event_date.date()} not a trading day, using {df.loc[event_idx, 'Date'].date()}")
    
    # Extract window
    start_idx = max(0, event_idx - window_days)
    end_idx = min(len(df) - 1, event_idx + window_days)
    
    # Check if we have enough data
    if end_idx - start_idx < 10:
        if verbose:
            print(f"   ⚠️ Insufficient data around {event_date.date()}")
        return None
    
    window_data = df.iloc[start_idx:end_idx + 1].copy()
    
    # Add relative time index (t=0 at event)
    event_position = event_idx - start_idx
    window_data['t'] = range(-event_position, len(window_data) - event_position)
    
    # Calculate cumulative return from t=0
    event_row = window_data[window_data['t'] == 0]
    if len(event_row) == 0:
        return None
    
    event_close = event_row['Close'].values[0]
    window_data['Cumulative_Return_From_Event'] = ((window_data['Close'] / event_close) - 1) * 100
    
    # Calculate daily returns
    window_data['Daily_Return'] = window_data['Close'].pct_change() * 100
    
    return window_data


def extract_event_metrics(window_data: pd.DataFrame) -> dict:
    """
    Extract key metrics from an event window.
    
    Parameters
    ----------
    window_data : pd.DataFrame
        Event window data from extract_event_window()
    
    Returns
    -------
    dict
        Dictionary with metrics:
        - event_day_return: Return on event day (%)
        - cumulative_return_30d: 30-day cumulative return (%)
        - pre_event_volatility: Pre-event daily return std (%)
        - post_event_volatility: Post-event daily return std (%)
        - volume_change_pct: Post/Pre volume change (%)
    """
    if window_data is None or len(window_data) == 0:
        return {}
    
    pre_event = window_data[window_data['t'] < 0]
    post_event = window_data[window_data['t'] > 0]
    event_day = window_data[window_data['t'] == 0]
    
    metrics = {}
    
    # Event day return
    if len(event_day) > 0 and 'Daily_Return' in event_day.columns:
        metrics['event_day_return'] = event_day['Daily_Return'].iloc[0]
    else:
        metrics['event_day_return'] = np.nan
    
    # 30-day cumulative return
    if len(post_event) > 0:
        metrics['cumulative_return_30d'] = post_event['Cumulative_Return_From_Event'].iloc[-1]
    else:
        metrics['cumulative_return_30d'] = np.nan
    
    # Volatility
    if len(pre_event) > 1 and 'Daily_Return' in pre_event.columns:
        metrics['pre_event_volatility'] = pre_event['Daily_Return'].std()
    else:
        metrics['pre_event_volatility'] = np.nan
    
    if len(post_event) > 1 and 'Daily_Return' in post_event.columns:
        metrics['post_event_volatility'] = post_event['Daily_Return'].std()
    else:
        metrics['post_event_volatility'] = np.nan
    
    # Volume change
    if 'Volume' in window_data.columns:
        pre_vol_avg = pre_event['Volume'].mean() if len(pre_event) > 0 else 1
        post_vol_avg = post_event['Volume'].mean() if len(post_event) > 0 else 1
        metrics['volume_change_pct'] = ((post_vol_avg / pre_vol_avg) - 1) * 100 if pre_vol_avg > 0 else 0
    else:
        metrics['volume_change_pct'] = np.nan
    
    return metrics


def analyze_event(
    ticker: str,
    event_date: str,
    event_name: str = None,
    window_days: int = 30
) -> Tuple[Optional[pd.DataFrame], dict]:
    """
    Complete event analysis: fetch data, extract window, calculate metrics.
    
    Parameters
    ----------
    ticker : str
        Stock ticker symbol
    event_date : str
        Event date in YYYY-MM-DD format
    event_name : str, optional
        Name of the event
    window_days : int, default=30
        Window size in trading days
    
    Returns
    -------
    tuple
        (window_data DataFrame, metrics dict)
    
    Examples
    --------
    >>> window, metrics = analyze_event('NVDA', '2023-05-24', 'AI Day')
    >>> print(f"30-day return: {metrics['cumulative_return_30d']:.2f}%")
    """
    # Calculate date range (buffer for window)
    event_dt = pd.to_datetime(event_date)
    start_date = (event_dt - timedelta(days=window_days * 2)).strftime('%Y-%m-%d')
    end_date = (event_dt + timedelta(days=window_days * 2)).strftime('%Y-%m-%d')
    
    # Fetch data
    df = fetch_stock_data(ticker, start_date, end_date)
    if df is None:
        return None, {}
    
    # Extract window
    window_data = extract_event_window(df, event_date, window_days)
    if window_data is None:
        return None, {}
    
    # Calculate metrics
    metrics = extract_event_metrics(window_data)
    metrics['ticker'] = ticker
    metrics['event_date'] = event_date
    if event_name:
        metrics['event_name'] = event_name
    
    return window_data, metrics
