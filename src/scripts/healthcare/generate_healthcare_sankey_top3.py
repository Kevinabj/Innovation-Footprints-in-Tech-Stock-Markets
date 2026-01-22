"""
Generate Sankey Diagram CSV - Healthcare Sector Top 3 Companies per Event
=========================================================================

This standalone script generates a Flourish-ready CSV for a Sankey diagram
showing the impact of each healthcare innovation event on the TOP 3 companies 
by cumulative return (not predefined beneficiaries).

Output Format:
    Source,Target,Value,Color
    Event Name,TICKER,cumulative_return,Positive Impact (+)/Negative Impact (-)

Usage:
    python src/scripts/healthcare/generate_healthcare_sankey_top3.py

Output:
    data/healthcare_sector_exports/flourish_advanced/sankey_top3_returns.csv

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
OUTPUT_DIR = 'data/healthcare_sector_exports/flourish_advanced'
COMPANIES_FILE = 'data/healthcare_sector_exports/01_top25_healthcare_companies.csv'
START_DATE = '2019-01-01'  # Before earliest event (AlphaFold Nov 2020)
WINDOW_DAYS = 30
TOP_N = 3  # Top 3 companies per event

# =============================================================================
# HEALTHCARE INNOVATION EVENTS (10 Events)
# =============================================================================
HEALTHCARE_EVENTS = {
    # Drug & Treatment Innovations (7)
    'First mRNA Vaccine (Comirnaty)': {
        'date': '2020-12-11',
        'icon': '💉',
        'domain': 'Vaccine Technology'
    },
    'Wegovy GLP-1 Weight Loss Launch': {
        'date': '2021-06-04',
        'icon': '💊',
        'domain': 'Obesity Treatment'
    },
    'Paxlovid Oral Antiviral Launch': {
        'date': '2021-12-22',
        'icon': '💊',
        'domain': 'Antiviral Treatment'
    },
    'Mounjaro (Tirzepatide) Launch': {
        'date': '2022-05-13',
        'icon': '💊',
        'domain': 'Diabetes/Obesity'
    },
    'Leqembi Alzheimer Approval': {
        'date': '2023-01-06',
        'icon': '🧠',
        'domain': 'Neurology'
    },
    'Zepbound Obesity Drug Launch': {
        'date': '2023-11-08',
        'icon': '💊',
        'domain': 'Obesity Treatment'
    },
    'Casgevy CRISPR Therapy Approval': {
        'date': '2023-12-08',
        'icon': '🧬',
        'domain': 'Gene Therapy'
    },
    # Technology & AI Innovations (3)
    'AlphaFold 2 Breakthrough': {
        'date': '2020-11-30',
        'icon': '🔬',
        'domain': 'AI Drug Discovery'
    },
    'GPT-4 Medical AI Release': {
        'date': '2023-03-14',
        'icon': '🤖',
        'domain': 'Medical AI'
    },
    'Da Vinci 5 Surgical Robot Launch': {
        'date': '2024-03-14',
        'icon': '🦾',
        'domain': 'Surgical Robotics'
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
    print("HEALTHCARE SECTOR SANKEY - TOP 3 COMPANIES BY RETURN")
    print("=" * 80)
    
    # Load companies
    if not os.path.exists(COMPANIES_FILE):
        print(f"❌ Companies file not found: {COMPANIES_FILE}")
        return
    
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
    
    for event_name, event_info in HEALTHCARE_EVENTS.items():
        event_date = event_info['date']
        icon = event_info['icon']
        domain = event_info['domain']
        
        print(f"\n{icon} {event_name} ({event_date}) - {domain}")
        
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
    print(f"📈 Events: {len(HEALTHCARE_EVENTS)}")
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
