"""
Event Statistics Utilities

Common functions for computing pre/post event statistics.
Used across Tesla, NVIDIA, Apple, and other event analysis notebooks.
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Any


def compute_event_statistics(
    window_data: pd.DataFrame,
    event_name: str
) -> Dict[str, Any]:
    """
    Compute statistics for a single event window.
    
    Parameters:
    -----------
    window_data : pd.DataFrame
        Event window data with 't' column indicating relative time (t=0 is event day)
    event_name : str
        Name of the event
        
    Returns:
    --------
    Dict[str, Any] : Dictionary containing:
        - Event: event name
        - Event Date: date string
        - Pre-Event Mean Return (%): mean return before event
        - Post-Event Mean Return (%): mean return after event
        - Event Day Return (%): return on event day
        - 30-Day Cumulative Return (%): cumulative return 30 days after event
        - Pre-Event Volatility (%): std dev of returns before event
        - Post-Event Volatility (%): std dev of returns after event
        - Pre-Event Avg Volume: average volume before event
        - Post-Event Avg Volume: average volume after event
        - Volume Change (%): percentage change in volume post vs pre event
    """
    # Separate pre and post event data
    pre_event = window_data[window_data['t'] < 0]
    post_event = window_data[window_data['t'] > 0]
    event_day = window_data[window_data['t'] == 0]
    
    stats = {
        'Event': event_name,
        'Event Date': event_day['Date'].iloc[0].strftime('%Y-%m-%d') if len(event_day) > 0 else 'N/A',
        'Pre-Event Mean Return (%)': pre_event['Return'].mean() if len(pre_event) > 0 else np.nan,
        'Post-Event Mean Return (%)': post_event['Return'].mean() if len(post_event) > 0 else np.nan,
        'Event Day Return (%)': event_day['Return'].iloc[0] if len(event_day) > 0 else np.nan,
        '30-Day Cumulative Return (%)': post_event['Cumulative_Return_From_Event'].iloc[-1] if len(post_event) > 0 else np.nan,
        'Pre-Event Volatility (%)': pre_event['Return'].std() if len(pre_event) > 0 else np.nan,
        'Post-Event Volatility (%)': post_event['Return'].std() if len(post_event) > 0 else np.nan,
        'Pre-Event Avg Volume': pre_event['Volume'].mean() if len(pre_event) > 0 else np.nan,
        'Post-Event Avg Volume': post_event['Volume'].mean() if len(post_event) > 0 else np.nan,
        'Volume Change (%)': ((post_event['Volume'].mean() / pre_event['Volume'].mean()) - 1) * 100 
                             if len(pre_event) > 0 and len(post_event) > 0 and pre_event['Volume'].mean() > 0 
                             else np.nan
    }
    
    return stats


def compute_all_event_statistics(
    event_windows: Dict[str, pd.DataFrame],
    verbose: bool = True
) -> pd.DataFrame:
    """
    Compute statistics for all event windows.
    
    Parameters:
    -----------
    event_windows : Dict[str, pd.DataFrame]
        Dictionary mapping event names to their window DataFrames
    verbose : bool
        Whether to print the results
        
    Returns:
    --------
    pd.DataFrame : DataFrame containing statistics for all events
    """
    if verbose:
        print("=" * 80)
        print("PRE/POST EVENT STATISTICS")
        print("=" * 80)
    
    event_stats = []
    
    for event_name, window_data in event_windows.items():
        stats = compute_event_statistics(window_data, event_name)
        event_stats.append(stats)
    
    # Create DataFrame
    stats_df = pd.DataFrame(event_stats)
    
    if verbose:
        print("\n📊 EVENT STATISTICS SUMMARY:\n")
        print(stats_df.to_string(index=False))
    
    return stats_df


def print_event_statistics_summary(
    stats_df: pd.DataFrame,
    ticker: str = None
) -> None:
    """
    Print key insights from event statistics.
    
    Parameters:
    -----------
    stats_df : pd.DataFrame
        DataFrame containing event statistics
    ticker : str, optional
        Stock ticker for context
    """
    print("\n" + "=" * 80)
    print("🎯 KEY INSIGHTS:" + (f" ({ticker})" if ticker else ""))
    print("=" * 80)
    print(f"  Average pre-event return: {stats_df['Pre-Event Mean Return (%)'].mean():.4f}%")
    print(f"  Average post-event return: {stats_df['Post-Event Mean Return (%)'].mean():.4f}%")
    print(f"  Average event day return: {stats_df['Event Day Return (%)'].mean():.4f}%")
    print(f"  Average 30-day cumulative return: {stats_df['30-Day Cumulative Return (%)'].mean():.2f}%")
    print(f"  Average volume change: {stats_df['Volume Change (%)'].mean():.2f}%")
    print(f"  Events with positive post-event returns: {(stats_df['Post-Event Mean Return (%)'] > 0).sum()}/{len(stats_df)}")
    print("=" * 80)


def get_top_performing_events(
    stats_df: pd.DataFrame,
    metric: str = '30-Day Cumulative Return (%)',
    n: int = 3
) -> pd.DataFrame:
    """
    Get the top performing events by a given metric.
    
    Parameters:
    -----------
    stats_df : pd.DataFrame
        DataFrame containing event statistics
    metric : str
        Column name to sort by
    n : int
        Number of top events to return
        
    Returns:
    --------
    pd.DataFrame : Top n events sorted by metric
    """
    return stats_df.nlargest(n, metric)[['Event', 'Event Date', metric]]


def get_worst_performing_events(
    stats_df: pd.DataFrame,
    metric: str = '30-Day Cumulative Return (%)',
    n: int = 3
) -> pd.DataFrame:
    """
    Get the worst performing events by a given metric.
    
    Parameters:
    -----------
    stats_df : pd.DataFrame
        DataFrame containing event statistics
    metric : str
        Column name to sort by
    n : int
        Number of bottom events to return
        
    Returns:
    --------
    pd.DataFrame : Bottom n events sorted by metric
    """
    return stats_df.nsmallest(n, metric)[['Event', 'Event Date', metric]]


def compare_pre_post_returns(stats_df: pd.DataFrame) -> Dict[str, Any]:
    """
    Compare pre and post event returns across all events.
    
    Parameters:
    -----------
    stats_df : pd.DataFrame
        DataFrame containing event statistics
        
    Returns:
    --------
    Dict[str, Any] : Dictionary with comparison results
    """
    pre_mean = stats_df['Pre-Event Mean Return (%)'].mean()
    post_mean = stats_df['Post-Event Mean Return (%)'].mean()
    
    return {
        'pre_event_mean': pre_mean,
        'post_event_mean': post_mean,
        'difference': post_mean - pre_mean,
        'post_better_count': (stats_df['Post-Event Mean Return (%)'] > stats_df['Pre-Event Mean Return (%)']).sum(),
        'total_events': len(stats_df),
        'post_better_ratio': (stats_df['Post-Event Mean Return (%)'] > stats_df['Pre-Event Mean Return (%)']).sum() / len(stats_df)
    }
