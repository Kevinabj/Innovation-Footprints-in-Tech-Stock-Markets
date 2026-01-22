"""
Stocks Data Loader from Kaggle
================================

Simple function-based interface for loading stock market data from Kaggle.
This module provides convenient functions for loading single or multiple stocks.

Author: Swiss Data Explorers 2025
Dataset: jacksoncrow/stock-market-dataset
"""

import pandas as pd
import numpy as np
from typing import List, Dict, Union, Optional
import kagglehub
from kagglehub import KaggleDatasetAdapter


# Dataset configuration
DATASET_NAME = "jacksoncrow/stock-market-dataset"


def load_stock_data(ticker: str, parse_dates: bool = True) -> pd.DataFrame:
    """
    Load data for a single stock ticker from Kaggle.
    
    Args:
        ticker (str): Stock ticker symbol (e.g., 'AAPL', 'MSFT')
        parse_dates (bool): If True, convert Date column to datetime and sort by date
        
    Returns:
        pd.DataFrame: Stock data with columns [Date, Open, High, Low, Close, Adj Close, Volume]
        
    Example:
        >>> df = load_stock_data('AAPL')
        >>> print(df.head())
    """
    ticker = ticker.upper()
    file_path = f"stocks/{ticker}.csv"
    
    try:
        # Load data using KaggleDatasetAdapter (on-demand, efficient)
        df = kagglehub.dataset_load(
            KaggleDatasetAdapter.PANDAS,
            DATASET_NAME,
            file_path
        )
        
        # Parse dates and sort if requested
        if parse_dates and 'Date' in df.columns:
            df['Date'] = pd.to_datetime(df['Date'], errors='coerce')
            df = df.sort_values('Date').reset_index(drop=True)
        
        print(f"[OK] Loaded {ticker}: {len(df):,} records from {df['Date'].min().date()} to {df['Date'].max().date()}")
        return df
        
    except Exception as e:
        print(f"[ERROR] Failed to load {ticker}: {str(e)}")
        raise


def load_multiple_stocks(tickers: List[str], 
                         parse_dates: bool = True,
                         verbose: bool = True) -> Dict[str, pd.DataFrame]:
    """
    Load data for multiple stock tickers from Kaggle.
    
    Args:
        tickers (List[str]): List of stock ticker symbols
        parse_dates (bool): If True, convert Date column to datetime
        verbose (bool): If True, print loading status for each ticker
        
    Returns:
        Dict[str, pd.DataFrame]: Dictionary mapping tickers to their dataframes
        
    Example:
        >>> stocks_data = load_multiple_stocks(['AAPL', 'MSFT', 'GOOGL'])
        >>> print(f"Loaded {len(stocks_data)} stocks")
    """
    data = {}
    failed = []
    
    for ticker in tickers:
        try:
            df = load_stock_data(ticker, parse_dates=parse_dates)
            data[ticker] = df
        except Exception as e:
            failed.append(ticker)
            if verbose:
                print(f"  Skipping {ticker} (error: {str(e)})")
    
    if verbose:
        print(f"\n[OK] Successfully loaded {len(data)}/{len(tickers)} stocks")
        if failed:
            print(f"[ERROR] Failed to load: {', '.join(failed)}")
    
    return data


def load_stocks_in_date_range(tickers: List[str],
                               start_date: Union[str, pd.Timestamp],
                               end_date: Union[str, pd.Timestamp],
                               verbose: bool = True) -> Dict[str, pd.DataFrame]:
    """
    Load stock data filtered by a specific date range.
    
    Args:
        tickers (List[str]): List of stock ticker symbols
        start_date (str or pd.Timestamp): Start date (e.g., '2020-01-01')
        end_date (str or pd.Timestamp): End date (e.g., '2023-12-31')
        verbose (bool): If True, print loading status
        
    Returns:
        Dict[str, pd.DataFrame]: Dictionary mapping tickers to filtered dataframes
        
    Example:
        >>> data = load_stocks_in_date_range(
        ...     ['AAPL', 'MSFT'], 
        ...     '2020-01-01', 
        ...     '2023-12-31'
        ... )
    """
    # Convert dates to timestamps
    start_date = pd.to_datetime(start_date)
    end_date = pd.to_datetime(end_date)
    
    if verbose:
        print(f"Loading stocks from {start_date.date()} to {end_date.date()}...\n")
    
    # Load all stock data
    data = load_multiple_stocks(tickers, parse_dates=True, verbose=False)
    
    # Filter by date range
    filtered_data = {}
    for ticker, df in data.items():
        mask = (df['Date'] >= start_date) & (df['Date'] <= end_date)
        filtered_df = df[mask].copy()
        filtered_data[ticker] = filtered_df
        
        if verbose:
            print(f"[OK] {ticker}: {len(filtered_df):,} records in date range")
    
    if verbose:
        print(f"\n[OK] Successfully filtered {len(filtered_data)} stocks")
    
    return filtered_data


def get_stock_summary(ticker: str) -> Dict:
    """
    Get a summary of statistics for a single stock.
    
    Args:
        ticker (str): Stock ticker symbol
        
    Returns:
        Dict: Summary statistics including date range, record count, price stats
        
    Example:
        >>> summary = get_stock_summary('AAPL')
        >>> print(summary)
    """
    df = load_stock_data(ticker, parse_dates=True)
    
    summary = {
        'ticker': ticker,
        'records': len(df),
        'date_range': f"{df['Date'].min().date()} to {df['Date'].max().date()}",
        'days_covered': (df['Date'].max() - df['Date'].min()).days,
        'price_stats': {
            'min_close': df['Close'].min(),
            'max_close': df['Close'].max(),
            'mean_close': df['Close'].mean(),
            'current_close': df['Close'].iloc[-1]
        },
        'volume_stats': {
            'mean_volume': df['Volume'].mean(),
            'max_volume': df['Volume'].max()
        }
    }
    
    return summary


def combine_stocks_to_wide_format(data: Dict[str, pd.DataFrame], 
                                   column: str = 'Close') -> pd.DataFrame:
    """
    Combine multiple stock dataframes into a single wide-format dataframe.
    
    Args:
        data (Dict[str, pd.DataFrame]): Dictionary of stock dataframes
        column (str): Column to extract (e.g., 'Close', 'Open', 'Volume')
        
    Returns:
        pd.DataFrame: Wide-format dataframe with Date index and ticker columns
        
    Example:
        >>> stocks = load_multiple_stocks(['AAPL', 'MSFT', 'GOOGL'])
        >>> prices_df = combine_stocks_to_wide_format(stocks, column='Close')
        >>> print(prices_df.head())
    """
    combined = pd.DataFrame()
    
    for ticker, df in data.items():
        if 'Date' in df.columns:
            temp = df[['Date', column]].copy()
            temp.columns = ['Date', ticker]
            
            if combined.empty:
                combined = temp
            else:
                combined = combined.merge(temp, on='Date', how='outer')
    
    # Set Date as index and sort
    if not combined.empty:
        combined = combined.set_index('Date').sort_index()
    
    return combined


def get_common_tickers() -> Dict[str, List[str]]:
    """
    Get a dictionary of common ticker symbols grouped by category.
    
    Returns:
        Dict[str, List[str]]: Dictionary mapping categories to ticker lists
        
    Example:
        >>> tickers = get_common_tickers()
        >>> print(tickers['tech'])
    """
    return {
        'tech': ['AAPL', 'MSFT', 'GOOGL', 'AMZN', 'META', 'NVDA', 'AMD', 'INTC'],
        'finance': ['JPM', 'BAC', 'WFC', 'GS', 'MS', 'C', 'BLK', 'AXP'],
        'healthcare': ['JNJ', 'PFE', 'UNH', 'CVS', 'ABBV', 'LLY', 'MRNA', 'BMY'],
        'retail': ['WMT', 'TGT', 'HD', 'COST', 'LOW', 'AMZN'],
        'energy': ['XOM', 'CVX', 'COP', 'SLB', 'OXY', 'MPC'],
        'automotive': ['TSLA', 'F', 'GM', 'TM'],
        'entertainment': ['DIS', 'NFLX', 'CMCSA', 'WBD'],
        'telecom': ['VZ', 'T', 'TMUS'],
        'industrial': ['BA', 'CAT', 'GE', 'MMM', 'HON', 'LMT']
    }


# Convenience function for quick loading
def quick_load(*tickers: str) -> Dict[str, pd.DataFrame]:
    """
    Quick load function with simplified syntax.
    
    Args:
        *tickers: Variable number of ticker symbols
        
    Returns:
        Dict[str, pd.DataFrame]: Dictionary of stock dataframes
        
    Example:
        >>> data = quick_load('AAPL', 'MSFT', 'GOOGL')
    """
    return load_multiple_stocks(list(tickers))


def get_all_available_tickers() -> List[str]:
    """
    Get all available ticker symbols from the dataset.
    
    Note: This requires downloading the symbols_valid_meta.csv file from the dataset.
    
    Returns:
        List[str]: List of all available ticker symbols
        
    Example:
        >>> all_tickers = get_all_available_tickers()
        >>> print(f"Total tickers: {len(all_tickers)}")
    """
    try:
        # Try to load the metadata file that contains all ticker symbols
        symbols_df = kagglehub.dataset_load(
            KaggleDatasetAdapter.PANDAS,
            DATASET_NAME,
            "symbols_valid_meta.csv"
        )
        return symbols_df['Symbol'].tolist() if 'Symbol' in symbols_df.columns else []
    except Exception as e:
        print(f"[ERROR] Could not load ticker list: {str(e)}")
        print("[INFO] Returning common tickers list instead")
        # Fallback to common tickers
        common = get_common_tickers()
        all_tickers = []
        for category in common.values():
            all_tickers.extend(category)
        return list(set(all_tickers))


def load_all_stocks_wide_format(column: str = 'Close', 
                                 tickers: Optional[List[str]] = None,
                                 start_date: Optional[Union[str, pd.Timestamp]] = None,
                                 end_date: Optional[Union[str, pd.Timestamp]] = None) -> pd.DataFrame:
    """
    Load all available stocks into a single wide-format dataframe.
    
    WARNING: This will load a large amount of data and may take several minutes
    and consume significant memory (potentially several GB).
    
    Args:
        column (str): Column to extract ('Close', 'Open', 'High', 'Low', 'Volume')
        tickers (List[str], optional): Specific tickers to load. If None, loads all available.
        start_date (str or pd.Timestamp, optional): Start date for filtering
        end_date (str or pd.Timestamp, optional): End date for filtering
        
    Returns:
        pd.DataFrame: Wide-format dataframe with Date index and one column per ticker
        
    Example:
        >>> # Load all stocks (WARNING: Large dataset!)
        >>> all_prices = load_all_stocks_wide_format(column='Close')
        >>> 
        >>> # Load specific tickers only
        >>> tech_prices = load_all_stocks_wide_format(
        ...     column='Close',
        ...     tickers=['AAPL', 'MSFT', 'GOOGL']
        ... )
    """
    if tickers is None:
        print("[WARNING] Loading ALL stocks from dataset. This may take several minutes...")
        print("[WARNING] and will consume significant memory (potentially several GB).")
        tickers = get_all_available_tickers()
        print(f"[INFO] Found {len(tickers)} tickers to load")
    
    # Load the stocks
    if start_date and end_date:
        data = load_stocks_in_date_range(tickers, start_date, end_date, verbose=True)
    else:
        data = load_multiple_stocks(tickers, verbose=True)
    
    # Combine into wide format
    print(f"\n[INFO] Combining {len(data)} stocks into wide format...")
    result = combine_stocks_to_wide_format(data, column=column)
    
    print(f"[OK] Combined dataframe shape: {result.shape}")
    print(f"[OK] Memory usage: {result.memory_usage(deep=True).sum() / 1024**2:.2f} MB")
    
    return result


def load_all_stocks_long_format(tickers: Optional[List[str]] = None,
                                start_date: Optional[Union[str, pd.Timestamp]] = None,
                                end_date: Optional[Union[str, pd.Timestamp]] = None) -> pd.DataFrame:
    """
    Load all available stocks into a single long-format dataframe.
    
    Long format has one row per date per ticker with columns:
    [Date, Ticker, Open, High, Low, Close, Adj Close, Volume]
    
    WARNING: This will load a large amount of data and may take several minutes
    and consume significant memory (potentially several GB).
    
    Args:
        tickers (List[str], optional): Specific tickers to load. If None, loads all available.
        start_date (str or pd.Timestamp, optional): Start date for filtering
        end_date (str or pd.Timestamp, optional): End date for filtering
        
    Returns:
        pd.DataFrame: Long-format dataframe with Ticker column
        
    Example:
        >>> # Load all stocks in long format
        >>> all_data = load_all_stocks_long_format()
        >>> 
        >>> # Filter for specific ticker
        >>> aapl_data = all_data[all_data['Ticker'] == 'AAPL']
    """
    if tickers is None:
        print("[WARNING] Loading ALL stocks from dataset. This may take several minutes...")
        print("[WARNING] and will consume significant memory (potentially several GB).")
        tickers = get_all_available_tickers()
        print(f"[INFO] Found {len(tickers)} tickers to load")
    
    # Load the stocks
    if start_date and end_date:
        data = load_stocks_in_date_range(tickers, start_date, end_date, verbose=True)
    else:
        data = load_multiple_stocks(tickers, verbose=True)
    
    # Combine into long format
    print(f"\n[INFO] Combining {len(data)} stocks into long format...")
    dfs = []
    for ticker, df in data.items():
        df_copy = df.copy()
        df_copy['Ticker'] = ticker
        dfs.append(df_copy)
    
    result = pd.concat(dfs, ignore_index=True)
    result = result.sort_values(['Date', 'Ticker']).reset_index(drop=True)
    
    print(f"[OK] Combined dataframe shape: {result.shape}")
    print(f"[OK] Total records: {len(result):,}")
    print(f"[OK] Memory usage: {result.memory_usage(deep=True).sum() / 1024**2:.2f} MB")
    
    return result


if __name__ == "__main__":
    # Example usage when script is run directly
    print("=" * 60)
    print("Stocks Data Loader - Example Usage")
    print("=" * 60)
    
    # Load a single stock
    print("\n1. Loading single stock (AAPL):")
    aapl = load_stock_data('AAPL')
    print(f"   Shape: {aapl.shape}")
    print(f"   Columns: {list(aapl.columns)}")
    
    # Load multiple stocks
    print("\n2. Loading multiple stocks:")
    tech_stocks = load_multiple_stocks(['AAPL', 'MSFT', 'GOOGL'])
    print(f"   Loaded {len(tech_stocks)} stocks")
    
    # Get summary
    print("\n3. Getting stock summary:")
    summary = get_stock_summary('AAPL')
    print(f"   Records: {summary['records']:,}")
    print(f"   Date range: {summary['date_range']}")
    print(f"   Price range: ${summary['price_stats']['min_close']:.2f} - ${summary['price_stats']['max_close']:.2f}")
    
    print("\n" + "=" * 60)

