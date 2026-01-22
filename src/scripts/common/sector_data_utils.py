"""
Sector Data Utilities

Functions for loading stock data for multiple companies (sector-wide analysis).
Used in innovation_sector_event_analysis.ipynb and healthcare_sector_event_analysis.ipynb.
"""

import pandas as pd
import numpy as np
from datetime import datetime
from typing import Dict, List, Optional
from concurrent.futures import ThreadPoolExecutor, as_completed

# Yahoo Finance import
try:
    import yfinance as yf
except ImportError:
    print("Warning: yfinance not installed. Install with: pip install yfinance")
    yf = None


def fetch_stock_data(
    ticker: str,
    start_date: str,
    end_date: str = None
) -> Optional[pd.DataFrame]:
    """
    Fetch stock data from Yahoo Finance for a single ticker.
    
    Parameters:
    -----------
    ticker : str
        Stock ticker symbol
    start_date : str
        Start date in YYYY-MM-DD format
    end_date : str, optional
        End date in YYYY-MM-DD format. Defaults to today.
        
    Returns:
    --------
    pd.DataFrame or None : Stock data with columns [Date, Open, High, Low, Close, Volume, Ticker]
    """
    if yf is None:
        raise ImportError("yfinance is required. Install with: pip install yfinance")
    
    try:
        if end_date is None:
            end_date = datetime.now().strftime('%Y-%m-%d')
        
        stock = yf.Ticker(ticker)
        hist = stock.history(start=start_date, end=end_date)
        
        if len(hist) == 0:
            return None
        
        # Prepare DataFrame
        df = hist.reset_index()
        df['Ticker'] = ticker
        df = df[['Date', 'Open', 'High', 'Low', 'Close', 'Volume', 'Ticker']]
        df['Date'] = pd.to_datetime(df['Date']).dt.tz_localize(None)
        
        return df
    except Exception as e:
        print(f"  ⚠️  Error fetching {ticker}: {e}")
        return None


def fetch_multiple_stocks(
    tickers: List[str],
    start_date: str,
    end_date: str = None,
    max_workers: int = 10,
    verbose: bool = True
) -> Dict[str, pd.DataFrame]:
    """
    Fetch stock data for multiple tickers in parallel.
    
    Parameters:
    -----------
    tickers : List[str]
        List of ticker symbols
    start_date : str
        Start date in YYYY-MM-DD format
    end_date : str, optional
        End date in YYYY-MM-DD format. Defaults to today.
    max_workers : int
        Number of parallel workers for fetching
    verbose : bool
        Whether to print progress
        
    Returns:
    --------
    Dict[str, pd.DataFrame] : Dictionary mapping tickers to their DataFrames
    """
    if end_date is None:
        end_date = datetime.now().strftime('%Y-%m-%d')
    
    if verbose:
        print("=" * 80)
        print("FETCHING STOCK DATA FROM YAHOO FINANCE")
        print("=" * 80)
        print(f"\n📥 Fetching data from {start_date} to {end_date}")
        print(f"   Companies: {len(tickers)}")
    
    all_stock_data = {}
    
    # Fetch in parallel for speed
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = {
            executor.submit(fetch_stock_data, ticker, start_date, end_date): ticker 
            for ticker in tickers
        }
        
        for future in as_completed(futures):
            ticker = futures[future]
            try:
                result = future.result()
                if result is not None:
                    all_stock_data[ticker] = result
                    if verbose:
                        print(f"   ✓ {ticker}: {len(result):,} records")
                elif verbose:
                    print(f"   ⚠️  {ticker}: No data")
            except Exception as e:
                if verbose:
                    print(f"   ⚠️  {ticker}: Error - {e}")
    
    if verbose:
        print(f"\n✓ Successfully fetched data for {len(all_stock_data)} companies")
        print("=" * 80)
    
    return all_stock_data


def compute_returns_for_all(
    stock_data_dict: Dict[str, pd.DataFrame],
    verbose: bool = True
) -> Dict[str, pd.DataFrame]:
    """
    Compute returns for all companies in the dictionary.
    
    Parameters:
    -----------
    stock_data_dict : Dict[str, pd.DataFrame]
        Dictionary mapping tickers to their DataFrames
    verbose : bool
        Whether to print summary
        
    Returns:
    --------
    Dict[str, pd.DataFrame] : Same dictionary with Return and Log_Return columns added
    """
    if verbose:
        print("=" * 80)
        print("COMPUTING RETURNS FOR ALL COMPANIES")
        print("=" * 80)
    
    for ticker, df in stock_data_dict.items():
        df['Return'] = df['Close'].pct_change() * 100
        df['Log_Return'] = np.log(df['Close'] / df['Close'].shift(1)) * 100
        stock_data_dict[ticker] = df
    
    if verbose:
        # Create combined stats
        total_records = sum(len(df) for df in stock_data_dict.values())
        min_date = min(df['Date'].min() for df in stock_data_dict.values())
        max_date = max(df['Date'].max() for df in stock_data_dict.values())
        
        print(f"\n✓ Computed returns for {len(stock_data_dict)} companies")
        print(f"   Total records: {total_records:,}")
        print(f"   Date range: {min_date.date()} to {max_date.date()}")
        print("=" * 80)
    
    return stock_data_dict


def create_combined_dataframe(
    stock_data_dict: Dict[str, pd.DataFrame]
) -> pd.DataFrame:
    """
    Combine all stock data into a single DataFrame.
    
    Parameters:
    -----------
    stock_data_dict : Dict[str, pd.DataFrame]
        Dictionary mapping tickers to their DataFrames
        
    Returns:
    --------
    pd.DataFrame : Combined DataFrame sorted by [Ticker, Date]
    """
    combined_df = pd.concat(stock_data_dict.values(), ignore_index=True)
    combined_df = combined_df.sort_values(['Ticker', 'Date']).reset_index(drop=True)
    return combined_df
