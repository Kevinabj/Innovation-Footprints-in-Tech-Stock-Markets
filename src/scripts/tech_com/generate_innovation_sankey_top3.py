"""
Generate Sankey Diagram CSV - Innovation Sector Top 3 Companies per Event
=========================================================================

This standalone script generates a Flourish-ready CSV for a Sankey diagram
showing the impact of each innovation event on the TOP 3 companies by 
cumulative return (not predefined beneficiaries).

Output Format:
    Source,Target,Value,Color
    Event Name,TICKER,cumulative_return,Positive Impact (+)/Negative Impact (-)

Usage:
    python src/scripts/tech_com/generate_innovation_sankey_top3.py

Output:
    data/innovation_sector_exports/flourish_advanced/sankey_top3_returns.csv

Author: Swiss Data Explorers 2025
"""

import os
import pandas as pd
import numpy as np
import yfinance as yf
from datetime import datetime
from concurrent.futures import ThreadPoolExecutor, as_completed

# =============================================================================
# CONFIGURATION
# =============================================================================
OUTPUT_DIR = 'data/innovation_sector_exports/flourish_advanced'
COMPANIES_FILE = 'data/innovation_sector_exports/14_top25_innovation_companies.csv'
START_DATE = '2005-06-01'  # Before earliest event
WINDOW_DAYS = 30
TOP_N = 3  # Top 3 companies per event

# =============================================================================
# INNOVATION EVENTS (12 Major Events)
# =============================================================================
INNOVATION_EVENTS = {
    'Amazon S3 Launch': {
        'date': '2006-03-14',
        'icon': '☁️'
    },
    'ASML First EUV Tools': {
        'date': '2006-08-29',
        'icon': '🔬'
    },
    'iPhone Launch': {
        'date': '2007-06-29',
        'icon': '📱'
    },
    'Google Chrome Beta Launch': {
        'date': '2008-09-02',
        'icon': '🌐'
    },
    'Microsoft Azure Launch': {
        'date': '2010-02-01',
        'icon': '☁️'
    },
    'iPhone 5S Touch ID': {
        'date': '2013-09-20',
        'icon': '👆'
    },
    'TensorFlow Open-Sourced': {
        'date': '2015-11-09',
        'icon': '🧠'
    },
    'Armv9 Architecture Introduced': {
        'date': '2021-03-30',
        'icon': '⚙️'
    },
    'Meta LLaMA Release': {
        'date': '2023-02-24',
        'icon': '🦙'
    },
    'GPT-4 Release': {
        'date': '2023-03-14',
        'icon': '🤖'
    },
    'Microsoft Copilot Announcement': {
        'date': '2023-03-16',
        'icon': '💼'
    },
    'Vision Pro Announcement': {
        'date': '2023-06-05',
        'icon': '🥽'
    }
}


def fetch_stock_data(ticker: str, start_date: str, end_date: str = None) -> pd.DataFrame:
    """Fetch stock data from Yahoo Finance."""
    try:
        if end_date is None:
            end_date = datetime.now().strftime('%Y-%m-%d')
        
        stock = yf.Ticker(ticker)
        hist = stock.history(start=start_date, end=end_date)
        
        if len(hist) == 0:
            return None
        
        df = hist.reset_index()
        df['Ticker'] = ticker
        df = df[['Date', 'Open', 'High', 'Low', 'Close', 'Volume', 'Ticker']]
        df['Date'] = pd.to_datetime(df['Date']).dt.tz_localize(None)
        
        return df
    except Exception as e:
        print(f"  ⚠️  Error fetching {ticker}: {e}")
        return None


def extract_event_window(df: pd.DataFrame, event_date: str, window_days: int = 30) -> pd.DataFrame:
    """Extract event window around a specific date and calculate cumulative return."""
    event_date = pd.to_datetime(event_date)
    
    # Find the event date or next trading day
    if event_date in df['Date'].values:
        event_idx = df[df['Date'] == event_date].index[0]
    else:
        future_dates = df[df['Date'] >= event_date]
        if len(future_dates) == 0:
            return None
        event_idx = future_dates.index[0]
    
    # Get window
    start_idx = max(0, event_idx - window_days)
    end_idx = min(len(df) - 1, event_idx + window_days)
    
    window_data = df.iloc[start_idx:end_idx + 1].copy()
    
    if len(window_data) < 10:
        return None
    
    # Add relative time index
    actual_event_date = df.loc[event_idx, 'Date']
    window_data['t'] = range(
        -len(window_data[window_data['Date'] <= actual_event_date]) + 1,
        len(window_data[window_data['Date'] > actual_event_date]) + 1
    )
    
    # Calculate cumulative returns from event day
    event_close = window_data[window_data['t'] == 0]['Close'].values[0]
    window_data['Cumulative_Return'] = ((window_data['Close'] / event_close) - 1) * 100
    
    return window_data


def fetch_all_stocks(tickers: list, start_date: str) -> dict:
    """Fetch stock data for all tickers in parallel."""
    all_data = {}
    
    print(f"\n📊 Fetching stock data for {len(tickers)} companies...")
    
    with ThreadPoolExecutor(max_workers=10) as executor:
        futures = {executor.submit(fetch_stock_data, ticker, start_date): ticker for ticker in tickers}
        for future in as_completed(futures):
            ticker = futures[future]
            try:
                data = future.result()
                if data is not None:
                    all_data[ticker] = data
                    print(f"   ✓ {ticker}: {len(data)} records")
            except Exception as e:
                print(f"   ✗ {ticker}: {e}")
    
    return all_data


def get_top_n_companies_for_event(all_stock_data: dict, event_date: str, window_days: int, top_n: int = 3) -> list:
    """
    Get top N companies by cumulative return at end of event window.
    Returns list of tuples: (ticker, cumulative_return)
    """
    returns_at_window_end = []
    
    for ticker, df in all_stock_data.items():
        window = extract_event_window(df, event_date, window_days)
        if window is not None and len(window) > 0:
            # Get return at t=30 (or last available)
            t30_data = window[window['t'] == window_days]
            if len(t30_data) > 0:
                cumulative_return = t30_data['Cumulative_Return'].values[0]
                returns_at_window_end.append((ticker, cumulative_return))
            else:
                # Use last available data point
                last_return = window['Cumulative_Return'].iloc[-1]
                returns_at_window_end.append((ticker, last_return))
    
    # Sort by absolute return (to get most impacted companies)
    returns_at_window_end.sort(key=lambda x: abs(x[1]), reverse=True)
    
    return returns_at_window_end[:top_n]


def main():
    print("=" * 80)
    print("INNOVATION SECTOR SANKEY - TOP 3 COMPANIES BY RETURN")
    print("=" * 80)
    
    # Load companies
    if not os.path.exists(COMPANIES_FILE):
        # Try alternative path
        alt_path = 'data/nvidia_event_exports/14_top25_innovation_companies.csv'
        if os.path.exists(alt_path):
            companies_df = pd.read_csv(alt_path)
        else:
            print(f"❌ Companies file not found: {COMPANIES_FILE}")
            return
    else:
        companies_df = pd.read_csv(COMPANIES_FILE)
    
    tickers = companies_df['Ticker'].tolist()
    print(f"\n📋 Loaded {len(tickers)} companies: {', '.join(tickers)}")
    
    # Fetch all stock data
    all_stock_data = fetch_all_stocks(tickers, START_DATE)
    print(f"\n✓ Successfully fetched data for {len(all_stock_data)} companies")
    
    # Process each event
    print("\n" + "=" * 80)
    print("CALCULATING TOP 3 COMPANIES PER EVENT")
    print("=" * 80)
    
    sankey_rows = []
    
    for event_name, event_info in INNOVATION_EVENTS.items():
        event_date = event_info['date']
        icon = event_info['icon']
        
        print(f"\n{icon} {event_name} ({event_date})")
        
        # Get top 3 companies
        top_companies = get_top_n_companies_for_event(
            all_stock_data, event_date, WINDOW_DAYS, TOP_N
        )
        
        if not top_companies:
            print(f"   ⚠️  No valid data for this event")
            continue
        
        for ticker, cumulative_return in top_companies:
            # Determine color based on return direction
            color = 'Positive Impact (+)' if cumulative_return > 0 else 'Negative Impact (-)'
            
            # Use absolute value for Sankey width (min 2 for visibility)
            value = max(abs(cumulative_return), 2)
            
            sankey_rows.append({
                'Source': event_name,
                'Target': ticker,
                'Value': value,
                'Color': color
            })
            
            sign = '+' if cumulative_return > 0 else ''
            print(f"   {ticker}: {sign}{cumulative_return:.2f}% ({color})")
    
    # Create output directory
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    
    # Save CSV
    sankey_df = pd.DataFrame(sankey_rows)
    output_file = f'{OUTPUT_DIR}/sankey_top3_returns.csv'
    sankey_df.to_csv(output_file, index=False)
    
    print("\n" + "=" * 80)
    print("✅ SANKEY CSV GENERATED SUCCESSFULLY!")
    print("=" * 80)
    print(f"\n📁 Output: {output_file}")
    print(f"📊 Total flows: {len(sankey_rows)}")
    print(f"📈 Events: {len(INNOVATION_EVENTS)}")
    print(f"🏢 Top {TOP_N} companies per event")
    
    print("\n" + "=" * 80)
    print("📋 FLOURISH USAGE:")
    print("=" * 80)
    print("""
1. Go to Flourish and create a new Sankey diagram
2. Upload: sankey_top3_returns.csv
3. Map columns:
   - Source: Source
   - Target: Target  
   - Value: Value
   - Link color: Color
4. Customize colors for 'Positive Impact (+)' and 'Negative Impact (-)'
""")
    
    # Print preview
    print("\n📋 CSV Preview:")
    print(sankey_df.to_string(index=False))


if __name__ == '__main__':
    main()
