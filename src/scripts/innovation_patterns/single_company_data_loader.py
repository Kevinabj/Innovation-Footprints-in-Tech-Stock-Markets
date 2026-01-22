"""
Single Company Event Data Loader

Dynamically computes event statistics for single-company analysis
(NVIDIA, Tesla, Apple) using the events catalog and common utilities.

Usage:
    from src.scripts.innovation_patterns.single_company_data_loader import (
        load_single_company_events,
        SINGLE_COMPANY_CONFIGS,
    )
    
    single_company_events = load_single_company_events(verbose=False)
"""

import pandas as pd
import numpy as np

# Import required utilities
from src.scripts.common.sector_data_utils import fetch_stock_data
from src.scripts.common.event_analysis_utils import extract_all_event_windows
from src.scripts.common.event_stats_utils import compute_all_event_statistics

from src.data.events_catalog import (
    NVIDIA_EVENTS,
    TESLA_EVENTS,
    APPLE_EVENTS,
)


# =============================================================================
# CONFIGURATION
# =============================================================================

SINGLE_COMPANY_CONFIGS = {
    'NVIDIA': {'events': NVIDIA_EVENTS, 'ticker': 'NVDA', 'start_date': '1999-01-22'},
    'Tesla': {'events': TESLA_EVENTS, 'ticker': 'TSLA', 'start_date': '2010-06-29'},
    'Apple': {'events': APPLE_EVENTS, 'ticker': 'AAPL', 'start_date': '1980-12-12'},
}


# =============================================================================
# FUNCTIONS
# =============================================================================

def compute_single_company_events(config_name: str, config: dict, verbose: bool = False) -> pd.DataFrame:
    """
    Compute event statistics for a single company.
    
    Parameters:
    -----------
    config_name : str
        Name of the company (e.g., 'NVIDIA', 'Tesla', 'Apple')
    config : dict
        Configuration dictionary with keys: 'events', 'ticker', 'start_date'
    verbose : bool
        Whether to print detailed progress
        
    Returns:
    --------
    pd.DataFrame : DataFrame with event statistics
    """
    ticker = config['ticker']
    events = config['events']
    start_date = config['start_date']
    
    print(f"\n📊 Processing {config_name} ({ticker})...")
    
    # Load stock data using yfinance directly
    stock_data = fetch_stock_data(ticker, start_date)
    
    if stock_data is None or len(stock_data) == 0:
        print(f"   ⚠️ No data available for {ticker}")
        return pd.DataFrame()
    
    # Compute returns
    stock_data['Return'] = stock_data['Close'].pct_change() * 100
    stock_data['Log_Return'] = np.log(stock_data['Close'] / stock_data['Close'].shift(1)) * 100
    
    if verbose:
        print(f"   ✓ Loaded {len(stock_data):,} records")
        print(f"   Date range: {stock_data['Date'].min().date()} to {stock_data['Date'].max().date()}")
    
    # Extract event windows
    event_windows = extract_all_event_windows(
        stock_data, events, window_days=30, verbose=verbose
    )
    
    # Compute statistics
    stats_df = compute_all_event_statistics(event_windows, verbose=False)
    
    # Build result DataFrame with catalog metadata
    results = []
    for event_name, event_info in events.items():
        # Find the computed stats for this event
        event_stats = stats_df[stats_df['Event'] == event_name]
        
        if len(event_stats) > 0:
            row = event_stats.iloc[0]
            results.append({
                'Event': event_name,
                'Date': event_info['date'],
                'Company': ticker,
                'Event_Day_Return': row['Event Day Return (%)'],
                'Cumulative_Return_30d': row['30-Day Cumulative Return (%)'],
                'Pre_Event_Volatility': row['Pre-Event Volatility (%)'],
                'Post_Event_Volatility': row['Post-Event Volatility (%)'],
                'Volume_Change_Pct': row['Volume Change (%)'],
                'Domain': event_info.get('domain', ''),
                'Event_Type': event_info.get('event_type', ''),
                'Source': config_name,
            })
        else:
            # Event couldn't be computed (e.g., no data available)
            results.append({
                'Event': event_name,
                'Date': event_info['date'],
                'Company': ticker,
                'Event_Day_Return': np.nan,
                'Cumulative_Return_30d': np.nan,
                'Pre_Event_Volatility': np.nan,
                'Post_Event_Volatility': np.nan,
                'Volume_Change_Pct': np.nan,
                'Domain': event_info.get('domain', ''),
                'Event_Type': event_info.get('event_type', ''),
                'Source': config_name,
            })
    
    return pd.DataFrame(results)


def load_single_company_events(
    configs: dict = None,
    verbose: bool = False
) -> pd.DataFrame:
    """
    Load and compute event statistics for all single-company events.
    
    Parameters:
    -----------
    configs : dict, optional
        Custom configuration dictionary. If None, uses default SINGLE_COMPANY_CONFIGS
    verbose : bool
        Whether to print detailed progress
        
    Returns:
    --------
    pd.DataFrame : Combined DataFrame with all single-company event statistics
    
    Columns:
    - Event: Event name
    - Date: Event date
    - Company: Stock ticker
    - Event_Day_Return: Return on event day (%)
    - Cumulative_Return_30d: 30-day cumulative return (%)
    - Pre_Event_Volatility: Pre-event volatility (%)
    - Post_Event_Volatility: Post-event volatility (%)
    - Volume_Change_Pct: Volume change (%)
    - Domain: Event domain/category
    - Event_Type: Type of event
    - Source: Company name (NVIDIA, Tesla, Apple)
    - Analysis_Type: 'Single Company'
    """
    if configs is None:
        configs = SINGLE_COMPANY_CONFIGS
    
    print("=" * 80)
    print("COMPUTING SINGLE-COMPANY EVENT STATISTICS")
    print("=" * 80)
    
    single_company_dfs = []
    for name, config in configs.items():
        df = compute_single_company_events(name, config, verbose=verbose)
        if len(df) > 0:
            single_company_dfs.append(df)
    
    if len(single_company_dfs) == 0:
        print("⚠️ No single-company events could be computed")
        return pd.DataFrame()
    
    # Combine single-company events
    single_company_events = pd.concat(single_company_dfs, ignore_index=True)
    single_company_events['Date'] = pd.to_datetime(single_company_events['Date'])
    single_company_events['Analysis_Type'] = 'Single Company'
    
    print(f"\n✅ Single-company events computed: {len(single_company_events)} events")
    print(f"   Companies: {single_company_events['Source'].unique().tolist()}")
    
    return single_company_events


# =============================================================================
# MAIN (for testing)
# =============================================================================

if __name__ == "__main__":
    # Test the loader
    df = load_single_company_events(verbose=True)
    print("\n" + "=" * 80)
    print("SAMPLE OUTPUT:")
    print("=" * 80)
    print(df.head(10))


