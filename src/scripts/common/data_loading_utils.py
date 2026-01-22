"""
Data Loading Utilities

Common functions for loading and preparing stock data for event analysis.
Used across Tesla, NVIDIA, Apple, and other event analysis notebooks.
"""

import os
import sys
from pathlib import Path
from importlib import reload

import pandas as pd
import numpy as np


def setup_environment():
    """
    Setup the environment for event analysis notebooks.
    
    This function:
    - Adds project paths to sys.path
    - Sets pandas display options
    - Sets matplotlib style
    - Returns commonly needed imports
    
    Returns:
    --------
    dict : Dictionary containing references to commonly needed modules
    """
    import matplotlib.pyplot as plt
    import seaborn as sns
    
    # Set visualization style
    plt.style.use('seaborn-v0_8-whitegrid')
    plt.rcParams['figure.figsize'] = (14, 8)
    plt.rcParams['font.size'] = 12
    plt.rcParams['axes.titlesize'] = 14
    plt.rcParams['axes.labelsize'] = 12
    
    # Add project paths
    project_root = Path(".").resolve()
    sys.path.append(str(project_root))
    sys.path.append(str(project_root / "src"))
    
    # Set display options
    pd.set_option('display.max_columns', None)
    pd.set_option('display.max_rows', 100)
    pd.set_option('display.float_format', lambda x: '%.4f' % x)
    
    print("✓ All libraries imported successfully!")
    print(f"  Working directory: {os.getcwd()}")
    
    return {
        'plt': plt,
        'sns': sns,
        'pd': pd,
        'np': np,
    }


def load_stock_data(
    ticker: str,
    start_date: str,
    end_date: pd.Timestamp = None,
    save_path: str = None,
    verbose: bool = True
) -> pd.DataFrame:
    """
    Load and extend stock data using yfinance.
    
    Parameters:
    -----------
    ticker : str
        Stock ticker symbol (e.g., 'TSLA', 'NVDA', 'AAPL')
    start_date : str
        Start date for data (e.g., '2010-06-29')
    end_date : pd.Timestamp, optional
        End date for data. Defaults to today.
    save_path : str, optional
        Path to save the extended data as CSV
    verbose : bool
        Whether to print progress
        
    Returns:
    --------
    pd.DataFrame : Stock data with columns: Date, Open, High, Low, Close, Adj Close, Volume, Ticker
    """
    # Import data extender
    import utils.data_extender as data_extender
    reload(data_extender)
    from utils.data_extender import fetch_kaggle_style_history
    
    if end_date is None:
        end_date = pd.Timestamp.utcnow().normalize()
    
    if verbose:
        print("=" * 80)
        print(f"LOADING AND EXTENDING {ticker} STOCK DATA")
        print("=" * 80)
        print(f"\nSnapshot end date: {end_date.date()}")
        print(f"\n📥 Fetching {ticker} data from {start_date} to {end_date.date()}...")
    
    # Fetch data
    stock_data = fetch_kaggle_style_history(ticker, start=start_date, end=end_date)
    
    # Convert Date to datetime
    stock_data['Date'] = pd.to_datetime(stock_data['Date'])
    
    # Sort by date
    stock_data = stock_data.sort_values('Date').reset_index(drop=True)
    
    if verbose:
        print(f"\n✓ Extended {ticker} stock data")
        print(f"  Records: {len(stock_data):,}")
        print(f"  Date range: {stock_data['Date'].min().date()} to {stock_data['Date'].max().date()}")
        print(f"  Columns: {list(stock_data.columns)}")
        print(f"\n📊 Latest data (last 10 rows):")
        print(stock_data.tail(10))
        print("\n" + "=" * 80)
    
    # Save if path provided
    if save_path:
        stock_data.to_csv(save_path, index=False)
        if verbose:
            print(f"✓ Saved extended {ticker} data to: {save_path}")
    
    return stock_data


def compute_returns(
    stock_data: pd.DataFrame,
    verbose: bool = True
) -> pd.DataFrame:
    """
    Compute daily returns and log returns for stock data.
    
    Parameters:
    -----------
    stock_data : pd.DataFrame
        Stock data with 'Close' column
    verbose : bool
        Whether to print summary statistics
        
    Returns:
    --------
    pd.DataFrame : Stock data with added 'Return' and 'Log_Return' columns
    
    Formulas used:
    - Daily Return: R_t = (P_t / P_{t-1} - 1) * 100
    - Log Return: r_t = ln(P_t / P_{t-1}) * 100
    """
    if verbose:
        print("=" * 80)
        print("COMPUTING RETURNS")
        print("=" * 80)
    
    # Calculate daily percentage return
    stock_data['Return'] = stock_data['Close'].pct_change() * 100
    
    # Calculate log returns
    stock_data['Log_Return'] = np.log(stock_data['Close'] / stock_data['Close'].shift(1)) * 100
    
    if verbose:
        print(f"\n✓ Computed returns")
        print(f"  Daily returns calculated: {stock_data['Return'].notna().sum():,}")
        print(f"  Mean daily return: {stock_data['Return'].mean():.4f}%")
        print(f"  Std dev of returns: {stock_data['Return'].std():.4f}%")
        print(f"  Min return: {stock_data['Return'].min():.2f}%")
        print(f"  Max return: {stock_data['Return'].max():.2f}%")
        print("\n" + "=" * 80)
    
    return stock_data


# Common IPO dates for frequently analyzed stocks
STOCK_IPO_DATES = {
    'TSLA': '2010-06-29',  # Tesla IPO date
    'NVDA': '1999-01-22',  # NVIDIA IPO date
    'AAPL': '1980-12-12',  # Apple IPO date
    'MSFT': '1986-03-13',  # Microsoft IPO date
    'GOOGL': '2004-08-19', # Google IPO date
    'AMZN': '1997-05-15',  # Amazon IPO date
    'META': '2012-05-18',  # Meta (Facebook) IPO date
}


def get_stock_start_date(ticker: str) -> str:
    """
    Get the IPO or appropriate start date for a given ticker.
    
    Parameters:
    -----------
    ticker : str
        Stock ticker symbol
        
    Returns:
    --------
    str : Start date in YYYY-MM-DD format
    """
    return STOCK_IPO_DATES.get(ticker.upper(), '2000-01-01')
