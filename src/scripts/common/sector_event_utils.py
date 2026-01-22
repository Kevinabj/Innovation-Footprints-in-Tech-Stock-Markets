"""
Sector Event Utilities

Functions for extracting event windows and computing statistics
for sector-wide analysis (multiple companies per event).
Used in innovation_sector_event_analysis.ipynb and healthcare_sector_event_analysis.ipynb.
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Any, Optional


def extract_event_window_single(
    df: pd.DataFrame,
    event_date: str,
    window_days: int = 30
) -> Optional[pd.DataFrame]:
    """
    Extract event window around a specific date for a single company.
    
    Parameters:
    -----------
    df : pd.DataFrame
        Stock data with Date and Close columns
    event_date : str
        Event date in YYYY-MM-DD format
    window_days : int
        Number of trading days before and after event
        
    Returns:
    --------
    pd.DataFrame or None : Event window data with returns calculated
    """
    event_date = pd.to_datetime(event_date)
    
    # IMPORTANT: Check if company has data BEFORE the event date
    # This ensures we skip companies that IPO'd after the event
    earliest_data_date = df['Date'].min()
    if earliest_data_date > event_date - pd.Timedelta(days=45):
        # Company doesn't have enough pre-event data (likely IPO'd after event)
        return None
    
    # Find closest trading day to event date
    if event_date in df['Date'].values:
        event_idx = df[df['Date'] == event_date].index[0]
    else:
        future_dates = df[df['Date'] >= event_date]
        if len(future_dates) == 0:
            return None
        event_idx = future_dates.index[0]
    
    # Extract window
    start_idx = max(0, event_idx - window_days)
    end_idx = min(len(df) - 1, event_idx + window_days)
    
    window_data = df.iloc[start_idx:end_idx + 1].copy()
    
    if len(window_data) < 10:  # Skip if too little data
        return None
    
    # Verify we have data before the event (at least some pre-event days)
    actual_event_date = df.loc[event_idx, 'Date']
    pre_event_data = window_data[window_data['Date'] < actual_event_date]
    if len(pre_event_data) < 5:  # Need at least 5 days of pre-event data
        return None
    
    # Add relative time index (t=0 is event day)
    window_data['t'] = range(
        -len(window_data[window_data['Date'] <= actual_event_date]) + 1,
        len(window_data[window_data['Date'] > actual_event_date]) + 1
    )
    
    # Calculate returns relative to event day
    event_close = window_data[window_data['t'] == 0]['Close'].values[0]
    window_data['Cumulative_Return'] = ((window_data['Close'] / event_close) - 1) * 100
    window_data['Normalized_Price'] = (window_data['Close'] / event_close) * 100
    
    # Ensure Return column exists
    if 'Return' not in window_data.columns:
        window_data['Return'] = window_data['Close'].pct_change() * 100
    
    return window_data


def extract_event_windows_multi(
    stock_data_dict: Dict[str, pd.DataFrame],
    event_date: str,
    window_days: int = 30
) -> Dict[str, pd.DataFrame]:
    """
    Extract event windows for multiple companies around a specific date.
    
    Parameters:
    -----------
    stock_data_dict : Dict[str, pd.DataFrame]
        Dictionary of ticker -> DataFrame
    event_date : str
        Event date string in YYYY-MM-DD format
    window_days : int
        Number of trading days before and after event
        
    Returns:
    --------
    Dict[str, pd.DataFrame] : ticker -> DataFrame with event window data
    """
    event_windows = {}
    
    for ticker, df in stock_data_dict.items():
        window = extract_event_window_single(df, event_date, window_days)
        if window is not None:
            event_windows[ticker] = window
    
    return event_windows


def extract_all_event_windows_sector(
    stock_data_dict: Dict[str, pd.DataFrame],
    events: Dict[str, Dict[str, Any]],
    window_days: int = 30,
    verbose: bool = True
) -> Dict[str, Dict[str, pd.DataFrame]]:
    """
    Extract event windows for all events for all companies.
    
    Parameters:
    -----------
    stock_data_dict : Dict[str, pd.DataFrame]
        Dictionary of ticker -> DataFrame with stock data
    events : Dict[str, Dict]
        Dictionary of events with 'date' and optionally 'icon' keys
    window_days : int
        Number of trading days before and after each event
    verbose : bool
        Whether to print progress
        
    Returns:
    --------
    Dict[str, Dict[str, pd.DataFrame]] : event_name -> {ticker -> DataFrame}
    """
    if verbose:
        print("=" * 80)
        print("EXTRACTING EVENT WINDOWS FOR ALL EVENTS")
        print("=" * 80)
    
    all_event_windows = {}
    
    for event_name, event_info in events.items():
        icon = event_info.get('icon', '📊')
        if verbose:
            print(f"\n{icon} {event_name} ({event_info['date']})")
        
        windows = extract_event_windows_multi(
            stock_data_dict, 
            event_info['date'], 
            window_days=window_days
        )
        all_event_windows[event_name] = windows
        
        if verbose:
            print(f"   ✓ Extracted windows for {len(windows)} companies")
    
    if verbose:
        print("\n" + "=" * 80)
        print(f"✓ Event windows extracted for {len(all_event_windows)} events")
        print("=" * 80)
    
    return all_event_windows


def compute_sector_event_statistics(
    all_event_windows: Dict[str, Dict[str, pd.DataFrame]],
    events: Dict[str, Dict[str, Any]],
    companies_df: pd.DataFrame = None,
    verbose: bool = True
) -> tuple:
    """
    Compute sector-wide statistics for all events.
    
    Parameters:
    -----------
    all_event_windows : Dict[str, Dict[str, pd.DataFrame]]
        event_name -> {ticker -> DataFrame}
    events : Dict[str, Dict]
        Events dictionary with metadata
    companies_df : pd.DataFrame, optional
        DataFrame with company info (Ticker, Company_Name columns)
    verbose : bool
        Whether to print results
        
    Returns:
    --------
    tuple : (event_stats_df, company_stats_df)
        - event_stats_df: Sector-wide summary per event
        - company_stats_df: Per-company statistics for each event
    """
    if verbose:
        print("=" * 80)
        print("COMPUTING SECTOR-WIDE EVENT STATISTICS")
        print("=" * 80)
    
    event_statistics = []
    company_event_stats = []
    
    for event_name, event_info in events.items():
        windows = all_event_windows.get(event_name, {})
        
        if len(windows) == 0:
            continue
        
        # Collect all returns
        returns_30d = []
        event_day_returns = []
        
        for ticker, window_data in windows.items():
            pre_event = window_data[window_data['t'] < 0]
            post_event = window_data[window_data['t'] > 0]
            event_day = window_data[window_data['t'] == 0]
            
            if len(post_event) > 0 and len(event_day) > 0:
                cum_ret = post_event['Cumulative_Return'].iloc[-1] if len(post_event) > 0 else np.nan
                event_ret = event_day['Return'].iloc[0] if len(event_day) > 0 and 'Return' in event_day.columns else np.nan
                
                returns_30d.append(cum_ret)
                if not np.isnan(event_ret):
                    event_day_returns.append(event_ret)
                
                # Per-company stats
                company_name = ticker
                if companies_df is not None and 'Ticker' in companies_df.columns:
                    matches = companies_df[companies_df['Ticker'] == ticker]
                    if len(matches) > 0 and 'Company_Name' in matches.columns:
                        company_name = matches['Company_Name'].values[0]
                
                primary_beneficiaries = event_info.get('primary_beneficiaries', [])
                
                company_event_stats.append({
                    'Event': event_name,
                    'Event_Date': event_info['date'],
                    'Domain': event_info.get('domain', ''),
                    'Ticker': ticker,
                    'Company_Name': company_name,
                    'Event_Day_Return_Pct': event_ret,
                    'Cumulative_Return_30d_Pct': cum_ret,
                    'Pre_Event_Volatility': pre_event['Return'].std() if len(pre_event) > 0 and 'Return' in pre_event.columns else np.nan,
                    'Post_Event_Volatility': post_event['Return'].std() if len(post_event) > 0 and 'Return' in post_event.columns else np.nan,
                    'Is_Primary_Beneficiary': ticker in primary_beneficiaries
                })
        
        # Sector-wide stats for this event
        event_statistics.append({
            'Event': event_name,
            'Date': event_info['date'],
            'Domain': event_info.get('domain', ''),
            'Event_Type': event_info.get('event_type', event_info.get('innovation_type', '')),
            'Companies_Analyzed': len(windows),
            'Avg_Event_Day_Return_Pct': np.nanmean(event_day_returns) if event_day_returns else np.nan,
            'Avg_30d_Cumulative_Return_Pct': np.nanmean(returns_30d) if returns_30d else np.nan,
            'Median_30d_Return_Pct': np.nanmedian(returns_30d) if returns_30d else np.nan,
            'Best_30d_Return_Pct': np.nanmax(returns_30d) if returns_30d else np.nan,
            'Worst_30d_Return_Pct': np.nanmin(returns_30d) if returns_30d else np.nan,
            'Companies_Positive': sum(1 for r in returns_30d if r > 0),
            'Companies_Negative': sum(1 for r in returns_30d if r <= 0),
            'Cross_Sectional_Dispersion': np.nanstd(returns_30d) if returns_30d else np.nan
        })
    
    # Create DataFrames
    event_stats_df = pd.DataFrame(event_statistics)
    company_stats_df = pd.DataFrame(company_event_stats)
    
    if verbose:
        print("\n📊 SECTOR-WIDE EVENT IMPACT SUMMARY:")
        print("=" * 80)
        display_cols = ['Event', 'Date', 'Avg_Event_Day_Return_Pct', 
                        'Avg_30d_Cumulative_Return_Pct', 'Companies_Positive', 'Companies_Negative']
        print(event_stats_df[display_cols].to_string(index=False))
        print("=" * 80)
    
    return event_stats_df, company_stats_df


def print_sector_statistics_summary(
    event_stats_df: pd.DataFrame,
    sector_name: str = "Sector"
) -> None:
    """
    Print key insights from sector-wide event statistics.
    
    Parameters:
    -----------
    event_stats_df : pd.DataFrame
        DataFrame with sector event statistics
    sector_name : str
        Name of the sector for display
    """
    print("\n" + "=" * 80)
    print(f"🎯 KEY INSIGHTS: {sector_name}")
    print("=" * 80)
    
    avg_event_day = event_stats_df['Avg_Event_Day_Return_Pct'].mean()
    avg_30d = event_stats_df['Avg_30d_Cumulative_Return_Pct'].mean()
    total_positive = event_stats_df['Companies_Positive'].sum()
    total_negative = event_stats_df['Companies_Negative'].sum()
    
    print(f"  Events analyzed: {len(event_stats_df)}")
    print(f"  Avg sector event-day return: {avg_event_day:.4f}%")
    print(f"  Avg sector 30-day cumulative return: {avg_30d:.2f}%")
    print(f"  Total positive company-events: {total_positive}")
    print(f"  Total negative company-events: {total_negative}")
    
    # Best and worst events
    if len(event_stats_df) > 0:
        best_event = event_stats_df.loc[event_stats_df['Avg_30d_Cumulative_Return_Pct'].idxmax()]
        worst_event = event_stats_df.loc[event_stats_df['Avg_30d_Cumulative_Return_Pct'].idxmin()]
        print(f"\n  Best sector event: {best_event['Event']} ({best_event['Avg_30d_Cumulative_Return_Pct']:.2f}%)")
        print(f"  Worst sector event: {worst_event['Event']} ({worst_event['Avg_30d_Cumulative_Return_Pct']:.2f}%)")
    
    print("=" * 80)


def get_top_performers_by_event(
    company_stats_df: pd.DataFrame,
    event_name: str,
    n: int = 5,
    metric: str = 'Cumulative_Return_30d_Pct'
) -> pd.DataFrame:
    """
    Get top performing companies for a specific event.
    
    Parameters:
    -----------
    company_stats_df : pd.DataFrame
        Per-company statistics DataFrame
    event_name : str
        Name of the event
    n : int
        Number of top performers to return
    metric : str
        Column to sort by
        
    Returns:
    --------
    pd.DataFrame : Top n performers
    """
    event_data = company_stats_df[company_stats_df['Event'] == event_name]
    return event_data.nlargest(n, metric)[['Ticker', 'Company_Name', metric, 'Is_Primary_Beneficiary']]


def get_worst_performers_by_event(
    company_stats_df: pd.DataFrame,
    event_name: str,
    n: int = 5,
    metric: str = 'Cumulative_Return_30d_Pct'
) -> pd.DataFrame:
    """
    Get worst performing companies for a specific event.
    
    Parameters:
    -----------
    company_stats_df : pd.DataFrame
        Per-company statistics DataFrame
    event_name : str
        Name of the event
    n : int
        Number of worst performers to return
    metric : str
        Column to sort by
        
    Returns:
    --------
    pd.DataFrame : Worst n performers
    """
    event_data = company_stats_df[company_stats_df['Event'] == event_name]
    return event_data.nsmallest(n, metric)[['Ticker', 'Company_Name', metric, 'Is_Primary_Beneficiary']]
