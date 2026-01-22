"""
Data Utility Functions
======================

This module provides utility functions for cleaning, preprocessing, and
analyzing stock market data.

Author: Swiss Data Explorers 2025
"""

import pandas as pd
import numpy as np
from typing import Optional, Dict, List, Tuple


def clean_stock_data(df: pd.DataFrame, 
                     ticker: Optional[str] = None) -> pd.DataFrame:
    """
    Clean and preprocess stock market data.
    
    Args:
        df (pd.DataFrame): Raw stock data
        ticker (str, optional): Ticker symbol for adding to the dataframe
        
    Returns:
        pd.DataFrame: Cleaned stock data
    """
    df = df.copy()
    
    # Convert Date to datetime if not already
    if 'Date' in df.columns:
        df['Date'] = pd.to_datetime(df['Date'], errors='coerce')
    
    # Remove rows with invalid dates
    df = df.dropna(subset=['Date'])
    
    # Sort by date
    df = df.sort_values('Date').reset_index(drop=True)
    
    # Remove duplicate dates (keep first occurrence)
    df = df.drop_duplicates(subset=['Date'], keep='first')
    
    # Ensure numerical columns are float
    numeric_cols = ['Open', 'High', 'Low', 'Close', 'Adj Close', 'Volume']
    for col in numeric_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors='coerce')
    
    # Add ticker column if provided
    if ticker:
        df['Ticker'] = ticker
    
    return df


def handle_missing_values(df: pd.DataFrame, 
                         strategy: str = 'forward_fill') -> pd.DataFrame:
    """
    Handle missing values in stock data.
    
    Args:
        df (pd.DataFrame): Stock data with potential missing values
        strategy (str): Strategy for handling missing values
                       - 'forward_fill': Forward fill missing values
                       - 'backward_fill': Backward fill missing values
                       - 'interpolate': Linear interpolation
                       - 'drop': Drop rows with missing values
        
    Returns:
        pd.DataFrame: Data with handled missing values
    """
    df = df.copy()
    
    price_cols = ['Open', 'High', 'Low', 'Close', 'Adj Close']
    existing_price_cols = [col for col in price_cols if col in df.columns]
    
    if strategy == 'forward_fill':
        df[existing_price_cols] = df[existing_price_cols].fillna(method='ffill')
    elif strategy == 'backward_fill':
        df[existing_price_cols] = df[existing_price_cols].fillna(method='bfill')
    elif strategy == 'interpolate':
        df[existing_price_cols] = df[existing_price_cols].interpolate(method='linear')
    elif strategy == 'drop':
        df = df.dropna(subset=existing_price_cols)
    else:
        raise ValueError(f"Unknown strategy: {strategy}")
    
    # For Volume, use forward fill or set to 0
    if 'Volume' in df.columns:
        df['Volume'] = df['Volume'].fillna(0)
    
    return df


def compute_daily_returns(df: pd.DataFrame, 
                         price_col: str = 'Close') -> pd.DataFrame:
    """
    Compute daily returns from stock prices.
    
    Args:
        df (pd.DataFrame): Stock data with price column
        price_col (str): Name of the price column to use
        
    Returns:
        pd.DataFrame: Data with added 'Return' column
    """
    df = df.copy()
    
    if price_col not in df.columns:
        raise ValueError(f"Column {price_col} not found in dataframe")
    
    # Calculate percentage returns
    df['Return'] = df[price_col].pct_change()
    
    # Calculate log returns (more suitable for financial analysis)
    df['Log_Return'] = np.log(df[price_col] / df[price_col].shift(1))
    
    return df


def compute_moving_averages(df: pd.DataFrame, 
                           price_col: str = 'Close',
                           windows: List[int] = [20, 50, 200]) -> pd.DataFrame:
    """
    Compute moving averages for different time windows.
    
    Args:
        df (pd.DataFrame): Stock data
        price_col (str): Name of the price column
        windows (List[int]): List of window sizes for moving averages
        
    Returns:
        pd.DataFrame: Data with added moving average columns
    """
    df = df.copy()
    
    for window in windows:
        df[f'MA_{window}'] = df[price_col].rolling(window=window).mean()
    
    return df


def compute_volatility(df: pd.DataFrame, 
                      window: int = 20,
                      return_col: str = 'Return') -> pd.DataFrame:
    """
    Compute rolling volatility (standard deviation of returns).
    
    Args:
        df (pd.DataFrame): Stock data with returns
        window (int): Window size for rolling calculation
        return_col (str): Name of the return column
        
    Returns:
        pd.DataFrame: Data with added 'Volatility' column
    """
    df = df.copy()
    
    if return_col not in df.columns:
        df = compute_daily_returns(df)
        return_col = 'Return'
    
    df[f'Volatility_{window}d'] = df[return_col].rolling(window=window).std()
    
    # Annualized volatility
    df[f'Annualized_Volatility_{window}d'] = df[f'Volatility_{window}d'] * np.sqrt(252)
    
    return df


def detect_outliers(df: pd.DataFrame, 
                   col: str = 'Return',
                   method: str = 'iqr',
                   threshold: float = 3.0) -> pd.Series:
    """
    Detect outliers in a column.
    
    Args:
        df (pd.DataFrame): Data
        col (str): Column to check for outliers
        method (str): Method for outlier detection
                     - 'iqr': Interquartile range method
                     - 'zscore': Z-score method
        threshold (float): Threshold for outlier detection
        
    Returns:
        pd.Series: Boolean series indicating outliers
    """
    if col not in df.columns:
        raise ValueError(f"Column {col} not found")
    
    data = df[col].dropna()
    
    if method == 'iqr':
        Q1 = data.quantile(0.25)
        Q3 = data.quantile(0.75)
        IQR = Q3 - Q1
        lower_bound = Q1 - threshold * IQR
        upper_bound = Q3 + threshold * IQR
        outliers = (df[col] < lower_bound) | (df[col] > upper_bound)
        
    elif method == 'zscore':
        mean = data.mean()
        std = data.std()
        z_scores = np.abs((df[col] - mean) / std)
        outliers = z_scores > threshold
        
    else:
        raise ValueError(f"Unknown method: {method}")
    
    return outliers


def get_data_summary(df: pd.DataFrame, ticker: Optional[str] = None) -> Dict:
    """
    Get a comprehensive summary of the stock data.
    
    Args:
        df (pd.DataFrame): Stock data
        ticker (str, optional): Ticker symbol
        
    Returns:
        Dict: Summary statistics and information
    """
    summary = {
        'ticker': ticker,
        'num_records': len(df),
        'date_range': {
            'start': df['Date'].min() if 'Date' in df.columns else None,
            'end': df['Date'].max() if 'Date' in df.columns else None,
            'days': (df['Date'].max() - df['Date'].min()).days if 'Date' in df.columns else None
        },
        'missing_values': df.isnull().sum().to_dict(),
        'price_stats': {}
    }
    
    # Add price statistics
    if 'Close' in df.columns:
        summary['price_stats']['mean'] = df['Close'].mean()
        summary['price_stats']['median'] = df['Close'].median()
        summary['price_stats']['min'] = df['Close'].min()
        summary['price_stats']['max'] = df['Close'].max()
        summary['price_stats']['std'] = df['Close'].std()
    
    # Add return statistics if available
    if 'Return' in df.columns:
        summary['return_stats'] = {
            'mean': df['Return'].mean(),
            'median': df['Return'].median(),
            'std': df['Return'].std(),
            'min': df['Return'].min(),
            'max': df['Return'].max()
        }
    
    return summary


def create_unified_dataset(stock_data: Dict[str, pd.DataFrame],
                          format: str = 'long') -> pd.DataFrame:
    """
    Create a unified dataset from multiple stock dataframes.
    
    Args:
        stock_data (Dict[str, pd.DataFrame]): Dictionary mapping tickers to dataframes
        format (str): Output format
                     - 'long': Long format with one row per date-ticker combination
                     - 'wide': Wide format with one row per date, columns for each ticker
        
    Returns:
        pd.DataFrame: Unified dataset
    """
    if format == 'long':
        # Create long format (stacked)
        dfs = []
        for ticker, df in stock_data.items():
            df_copy = df.copy()
            df_copy['Ticker'] = ticker
            dfs.append(df_copy)
        
        unified = pd.concat(dfs, ignore_index=True)
        unified = unified.sort_values(['Date', 'Ticker']).reset_index(drop=True)
        
    elif format == 'wide':
        # Create wide format (one column per ticker)
        unified = None
        for ticker, df in stock_data.items():
            df_pivot = df[['Date', 'Close']].copy()
            df_pivot = df_pivot.rename(columns={'Close': ticker})
            
            if unified is None:
                unified = df_pivot
            else:
                unified = pd.merge(unified, df_pivot, on='Date', how='outer')
        
        unified = unified.sort_values('Date').reset_index(drop=True)
        
    else:
        raise ValueError(f"Unknown format: {format}")
    
    return unified


def filter_date_range(df: pd.DataFrame,
                     start_date: Optional[str] = None,
                     end_date: Optional[str] = None) -> pd.DataFrame:
    """
    Filter dataframe by date range.
    
    Args:
        df (pd.DataFrame): Data with Date column
        start_date (str, optional): Start date (YYYY-MM-DD)
        end_date (str, optional): End date (YYYY-MM-DD)
        
    Returns:
        pd.DataFrame: Filtered data
    """
    df = df.copy()
    
    if 'Date' not in df.columns:
        raise ValueError("Date column not found")
    
    if start_date:
        start_date = pd.to_datetime(start_date)
        df = df[df['Date'] >= start_date]
    
    if end_date:
        end_date = pd.to_datetime(end_date)
        df = df[df['Date'] <= end_date]
    
    return df.reset_index(drop=True)


