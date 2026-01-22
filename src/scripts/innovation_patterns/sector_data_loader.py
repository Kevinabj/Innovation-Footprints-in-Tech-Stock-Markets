"""
Sector Event Data Loader

Dynamically computes event statistics for sector-wide analysis
(Innovation Sector, Healthcare Sector) using the events catalog and common utilities.

Usage:
    from src.scripts.innovation_patterns.sector_data_loader import (
        load_sector_events,
        load_innovation_sector_events,
        load_healthcare_sector_events,
        INNOVATION_TICKERS,
        HEALTHCARE_TICKERS,
    )
    
    # Load both sectors
    innovation_df, healthcare_df = load_sector_events(verbose=False)
    
    # Or load individually
    innovation_df, event_stats, company_stats = load_innovation_sector_events(verbose=False)
"""

import pandas as pd
import numpy as np

# Import required utilities
from src.scripts.common import (
    fetch_multiple_stocks,
    compute_returns_for_all,
    extract_all_event_windows_sector,
    compute_sector_event_statistics,
)
from src.data.events_catalog import (
    TECH_SECTOR_EVENTS,
    HEALTHCARE_DRUG_EVENTS,
    HEALTHCARE_TECH_EVENTS,
    get_all_healthcare_events,
)


# =============================================================================
# SECTOR TICKER CONFIGURATIONS
# =============================================================================

# Innovation Sector - Top 25 Innovation Companies
INNOVATION_TICKERS = [
    'NVDA', 'AAPL', 'GOOGL', 'MSFT', 'AMZN', 'AVGO', 'META', 'TSM', 'TSLA', 'ORCL',
    'PLTR', 'ASML', 'NFLX', 'AMD', 'IBM', 'MU', 'CRM', 'AMAT', 'SHOP', 'QCOM',
    'INTC', 'UBER', 'NOW', 'ARM', 'ADBE'
]

# Healthcare Sector - Top 25 Healthcare Companies
HEALTHCARE_TICKERS = [
    'UNH', 'LLY', 'JNJ', 'ABBV', 'MRK', 'TMO', 'ABT', 'DHR', 'PFE', 'AMGN',
    'ISRG', 'VRTX', 'SYK', 'BSX', 'GILD', 'MDT', 'REGN', 'CI', 'CVS', 'ELV',
    'BMY', 'ZTS', 'HCA', 'MCK', 'HUM'
]


# =============================================================================
# FUNCTIONS
# =============================================================================

def compute_sector_events(
    sector_name: str,
    tickers: list,
    events: dict,
    start_date: str = '2005-01-01',
    verbose: bool = False
) -> tuple:
    """
    Compute event statistics for a sector (multiple companies).
    
    Parameters:
    -----------
    sector_name : str
        Name of the sector (e.g., 'Innovation Sector', 'Healthcare Sector')
    tickers : list
        List of stock ticker symbols
    events : dict
        Events dictionary from events_catalog
    start_date : str
        Start date for historical data
    verbose : bool
        Whether to print detailed progress
        
    Returns:
    --------
    tuple : (results_df, event_stats_df, company_stats_df)
        - results_df: Formatted DataFrame for pattern analysis
        - event_stats_df: Raw sector-wide event statistics
        - company_stats_df: Per-company statistics for each event
    """
    print(f"\n📊 Processing {sector_name}...")
    print(f"   Events: {len(events)}, Companies: {len(tickers)}")
    
    # Fetch stock data for all companies
    all_stock_data = fetch_multiple_stocks(
        tickers=tickers,
        start_date=start_date,
        max_workers=10,
        verbose=verbose
    )
    
    # Compute returns
    all_stock_data = compute_returns_for_all(all_stock_data, verbose=False)
    
    # Extract event windows for all events
    all_event_windows = extract_all_event_windows_sector(
        stock_data_dict=all_stock_data,
        events=events,
        window_days=30,
        verbose=verbose
    )
    
    # Compute sector-wide statistics
    event_stats_df, company_stats_df = compute_sector_event_statistics(
        all_event_windows=all_event_windows,
        events=events,
        verbose=False
    )
    
    # Build result DataFrame with catalog metadata
    results = []
    for event_name, event_info in events.items():
        event_row = event_stats_df[event_stats_df['Event'] == event_name]
        
        if len(event_row) > 0:
            row = event_row.iloc[0]
            companies_positive = int(row['Companies_Positive']) if pd.notna(row['Companies_Positive']) else 0
            companies_negative = int(row['Companies_Negative']) if pd.notna(row['Companies_Negative']) else 0
            total_companies = companies_positive + companies_negative
            
            results.append({
                'Event': event_name,
                'Date': event_info['date'],
                'Company': f'Sector ({total_companies} companies)',
                'Event_Day_Return': row['Avg_Event_Day_Return_Pct'],
                'Cumulative_Return_30d': row['Avg_30d_Cumulative_Return_Pct'],
                'Median_Return_30d': row['Median_30d_Return_Pct'],
                'Best_Return_30d': row['Best_30d_Return_Pct'],
                'Worst_Return_30d': row['Worst_30d_Return_Pct'],
                'Companies_Positive': companies_positive,
                'Companies_Negative': companies_negative,
                'Companies_Analyzed': int(row['Companies_Analyzed']),
                'Cross_Sectional_Dispersion': row['Cross_Sectional_Dispersion'],
                'Domain': event_info.get('domain', ''),
                'Event_Type': event_info.get('event_type', event_info.get('innovation_type', '')),
                'Source': sector_name,
            })
    
    return pd.DataFrame(results), event_stats_df, company_stats_df


def load_innovation_sector_events(
    tickers: list = None,
    events: dict = None,
    start_date: str = '2005-01-01',
    verbose: bool = False
) -> tuple:
    """
    Load and compute event statistics for the Innovation Sector.
    
    Parameters:
    -----------
    tickers : list, optional
        Custom list of tickers. If None, uses default INNOVATION_TICKERS
    events : dict, optional
        Custom events dictionary. If None, uses INNOVATION_SECTOR_EVENTS
    start_date : str
        Start date for historical data
    verbose : bool
        Whether to print detailed progress
        
    Returns:
    --------
    tuple : (innovation_sector_events, event_stats_df, company_stats_df)
    """
    if tickers is None:
        tickers = INNOVATION_TICKERS
    if events is None:
        events = TECH_SECTOR_EVENTS
    
    innovation_sector_events, event_stats_df, company_stats_df = compute_sector_events(
        sector_name='Innovation Sector',
        tickers=tickers,
        events=events,
        start_date=start_date,
        verbose=verbose
    )
    
    # Calculate Winner Ratio
    total_companies = innovation_sector_events['Companies_Positive'] + innovation_sector_events['Companies_Negative']
    innovation_sector_events['Winner_Ratio'] = (
        innovation_sector_events['Companies_Positive'] / total_companies.replace(0, np.nan)
    )
    
    # Add Analysis Type
    innovation_sector_events['Date'] = pd.to_datetime(innovation_sector_events['Date'])
    innovation_sector_events['Analysis_Type'] = 'Sector Wide'
    
    print(f"\n✅ Innovation Sector events computed: {len(innovation_sector_events)} events")
    
    return innovation_sector_events, event_stats_df, company_stats_df


def load_healthcare_sector_events(
    tickers: list = None,
    events: dict = None,
    start_date: str = '2005-01-01',
    verbose: bool = False
) -> tuple:
    """
    Load and compute event statistics for the Healthcare Sector.
    
    Parameters:
    -----------
    tickers : list, optional
        Custom list of tickers. If None, uses default HEALTHCARE_TICKERS
    events : dict, optional
        Custom events dictionary. If None, uses all healthcare events
    start_date : str
        Start date for historical data
    verbose : bool
        Whether to print detailed progress
        
    Returns:
    --------
    tuple : (healthcare_sector_events, event_stats_df, company_stats_df)
    """
    if tickers is None:
        tickers = HEALTHCARE_TICKERS
    if events is None:
        events = get_all_healthcare_events()
    
    healthcare_sector_events, event_stats_df, company_stats_df = compute_sector_events(
        sector_name='Healthcare Sector',
        tickers=tickers,
        events=events,
        start_date=start_date,
        verbose=verbose
    )
    
    # Add Innovation_Category from catalog
    for idx, row in healthcare_sector_events.iterrows():
        event_name = row['Event']
        if event_name in HEALTHCARE_DRUG_EVENTS:
            healthcare_sector_events.loc[idx, 'Innovation_Category'] = 'Drug/Treatment'
        elif event_name in HEALTHCARE_TECH_EVENTS:
            healthcare_sector_events.loc[idx, 'Innovation_Category'] = 'Tech/AI'
    
    # Add Analysis Type
    healthcare_sector_events['Date'] = pd.to_datetime(healthcare_sector_events['Date'])
    healthcare_sector_events['Analysis_Type'] = 'Sector Wide'
    
    print(f"✅ Healthcare Sector events computed: {len(healthcare_sector_events)} events")
    
    return healthcare_sector_events, event_stats_df, company_stats_df


def load_sector_events(verbose: bool = False) -> tuple:
    """
    Load and compute event statistics for both sectors.
    
    Parameters:
    -----------
    verbose : bool
        Whether to print detailed progress
        
    Returns:
    --------
    tuple : (innovation_sector_events, healthcare_sector_events)
        Both DataFrames ready for pattern analysis
    """
    print("=" * 80)
    print("COMPUTING SECTOR-WIDE EVENT STATISTICS")
    print("=" * 80)
    
    # Load Innovation Sector
    innovation_sector_events, _, _ = load_innovation_sector_events(verbose=verbose)
    
    # Load Healthcare Sector
    healthcare_sector_events, _, _ = load_healthcare_sector_events(verbose=verbose)
    
    print(f"\n" + "=" * 80)
    print(f"✅ Sector events loaded:")
    print(f"   Innovation Sector: {len(innovation_sector_events)} events")
    print(f"   Healthcare Sector: {len(healthcare_sector_events)} events")
    print("=" * 80)
    
    return innovation_sector_events, healthcare_sector_events


# =============================================================================
# MAIN (for testing)
# =============================================================================

if __name__ == "__main__":
    # Test the loader
    innovation_df, healthcare_df = load_sector_events(verbose=True)
    
    print("\n" + "=" * 80)
    print("INNOVATION SECTOR SAMPLE:")
    print("=" * 80)
    print(innovation_df[['Event', 'Date', 'Cumulative_Return_30d', 'Companies_Positive', 'Companies_Negative']].head())
    
    print("\n" + "=" * 80)
    print("HEALTHCARE SECTOR SAMPLE:")
    print("=" * 80)
    print(healthcare_df[['Event', 'Date', 'Cumulative_Return_30d', 'Innovation_Category']].head())


