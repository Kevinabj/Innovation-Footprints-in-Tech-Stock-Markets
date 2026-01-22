"""
Generate Flourish-Ready Data for PRIMARY BENEFICIARIES Only
============================================================

This script generates CSV files focusing ONLY on the primary beneficiaries
from each innovation event - the companies expected to benefit most.

Primary Beneficiaries by Event:
- NVIDIA H100 Launch: NVDA, TSM, MU, AVGO
- ChatGPT Launch: MSFT, NVDA, GOOGL
- Meta LLaMA Release: META, NVDA, AMD
- GPT-4 Release: MSFT, NVDA, PLTR
- Microsoft Copilot: MSFT, NVDA, CRM
- Google Bard Launch: GOOGL, NVDA, TSM
- Apple Vision Pro: AAPL, TSM, QCOM
- NVIDIA Blackwell: NVDA, TSM, AVGO, MU

Output Directory: data/innovation_sector_exports/primary_beneficiaries/

Usage:
    python src/scripts/tech_com/generate_primary_beneficiaries_data.py
"""

import os
import sys
from datetime import datetime
from concurrent.futures import ThreadPoolExecutor, as_completed

import pandas as pd
import numpy as np
import yfinance as yf

# =============================================================================
# CONFIGURATION
# =============================================================================
OUTPUT_DIR = 'data/innovation_sector_exports/primary_beneficiaries'
COMPANIES_FILE = 'data/nvidia_event_exports/14_top25_innovation_companies.csv'
START_DATE = '2021-01-01'
WINDOW_DAYS = 30

# =============================================================================
# INNOVATION EVENTS WITH PRIMARY BENEFICIARIES
# =============================================================================
INNOVATION_EVENTS = {
    'NVIDIA H100 Launch': {
        'date': '2022-03-22',
        'domain': 'AI Hardware',
        'primary_beneficiaries': ['NVDA', 'TSM', 'MU', 'AVGO'],
        'icon': '🖥️'
    },
    'ChatGPT Launch': {
        'date': '2022-11-30',
        'domain': 'Generative AI',
        'primary_beneficiaries': ['MSFT', 'NVDA', 'GOOGL'],
        'icon': '🤖'
    },
    'Meta LLaMA Release': {
        'date': '2023-02-24',
        'domain': 'Open Source AI',
        'primary_beneficiaries': ['META', 'NVDA', 'AMD'],
        'icon': '🦙'
    },
    'GPT-4 Release': {
        'date': '2023-03-14',
        'domain': 'Generative AI',
        'primary_beneficiaries': ['MSFT', 'NVDA', 'PLTR'],
        'icon': '🧠'
    },
    'Microsoft Copilot Announcement': {
        'date': '2023-03-16',
        'domain': 'Enterprise AI',
        'primary_beneficiaries': ['MSFT', 'NVDA', 'CRM'],
        'icon': '💼'
    },
    'Google Bard Launch': {
        'date': '2023-03-21',
        'domain': 'AI Assistants',
        'primary_beneficiaries': ['GOOGL', 'NVDA', 'TSM'],
        'icon': '🎭'
    },
    'Apple Vision Pro Announcement': {
        'date': '2023-06-05',
        'domain': 'Spatial Computing',
        'primary_beneficiaries': ['AAPL', 'TSM', 'QCOM'],
        'icon': '🥽'
    },
    'NVIDIA Blackwell B200': {
        'date': '2024-03-18',
        'domain': 'AI Hardware',
        'primary_beneficiaries': ['NVDA', 'TSM', 'AVGO', 'MU'],
        'icon': '⚡'
    }
}

# Get all unique primary beneficiaries
ALL_PRIMARY_BENEFICIARIES = list(set(
    ticker 
    for event_info in INNOVATION_EVENTS.values() 
    for ticker in event_info['primary_beneficiaries']
))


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
    """Extract event window around a specific date."""
    event_date = pd.to_datetime(event_date)
    
    if event_date in df['Date'].values:
        event_idx = df[df['Date'] == event_date].index[0]
    else:
        future_dates = df[df['Date'] >= event_date]
        if len(future_dates) == 0:
            return None
        event_idx = future_dates.index[0]
    
    start_idx = max(0, event_idx - window_days)
    end_idx = min(len(df) - 1, event_idx + window_days)
    
    window_data = df.iloc[start_idx:end_idx + 1].copy()
    
    if len(window_data) < 10:
        return None
    
    actual_event_date = df.loc[event_idx, 'Date']
    window_data['t'] = range(
        -len(window_data[window_data['Date'] <= actual_event_date]) + 1,
        len(window_data[window_data['Date'] > actual_event_date]) + 1
    )
    
    event_close = window_data[window_data['t'] == 0]['Close'].values[0]
    window_data['Cumulative_Return'] = ((window_data['Close'] / event_close) - 1) * 100
    window_data['Normalized_Price'] = (window_data['Close'] / event_close) * 100
    window_data['Return'] = window_data['Close'].pct_change() * 100
    
    return window_data


def main():
    """Main function to generate primary beneficiaries CSV files."""
    
    print("=" * 80)
    print("GENERATING FLOURISH DATA - PRIMARY BENEFICIARIES ONLY")
    print("=" * 80)
    
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    
    # Load company info
    print("\n📋 Loading company information...")
    if os.path.exists(COMPANIES_FILE):
        companies_df = pd.read_csv(COMPANIES_FILE)
    else:
        companies_df = pd.DataFrame()
    
    # List unique primary beneficiaries
    print(f"\n🎯 Primary Beneficiaries to analyze: {len(ALL_PRIMARY_BENEFICIARIES)}")
    print(f"   {', '.join(sorted(ALL_PRIMARY_BENEFICIARIES))}")
    
    # Fetch stock data for primary beneficiaries only
    print("\n📥 Fetching stock data...")
    
    end_date = datetime.now().strftime('%Y-%m-%d')
    all_stock_data = {}
    
    with ThreadPoolExecutor(max_workers=10) as executor:
        futures = {
            executor.submit(fetch_stock_data, ticker, START_DATE, end_date): ticker 
            for ticker in ALL_PRIMARY_BENEFICIARIES
        }
        
        for future in as_completed(futures):
            ticker = futures[future]
            result = future.result()
            if result is not None:
                all_stock_data[ticker] = result
                print(f"   ✓ {ticker}: {len(result):,} records")
    
    # Extract event windows and create data
    print("\n📊 Processing events...")
    
    all_data = []
    
    for event_name, event_info in INNOVATION_EVENTS.items():
        print(f"\n   {event_info['icon']} {event_name}")
        primary_tickers = event_info['primary_beneficiaries']
        
        for ticker in primary_tickers:
            if ticker not in all_stock_data:
                continue
            
            df = all_stock_data[ticker]
            window = extract_event_window(df, event_info['date'], WINDOW_DAYS)
            
            if window is None:
                continue
            
            # Get company info
            company_row = companies_df[companies_df['Ticker'] == ticker] if len(companies_df) > 0 else pd.DataFrame()
            company_name = company_row['Company_Name'].values[0] if len(company_row) > 0 else ticker
            sector = company_row['Sector'].values[0] if len(company_row) > 0 else 'Technology'
            
            for _, row in window.iterrows():
                all_data.append({
                    'Event': event_name,
                    'Event_Date': event_info['date'],
                    'Domain': event_info['domain'],
                    'Day_Relative': int(row['t']),
                    'Date': row['Date'].strftime('%Y-%m-%d'),
                    'Ticker': ticker,
                    'Company_Name': company_name,
                    'Sector': sector,
                    'Close_Price': row['Close'],
                    'Daily_Return_Pct': row['Return'],
                    'Cumulative_Return_Pct': row['Cumulative_Return'],
                    'Normalized_Price': row['Normalized_Price'],
                    'Volume': row['Volume']
                })
        
        print(f"      ✓ {len(primary_tickers)} beneficiaries processed")
    
    # Create DataFrame
    all_df = pd.DataFrame(all_data)
    all_df = all_df.sort_values(['Event', 'Ticker', 'Day_Relative']).reset_index(drop=True)
    
    print(f"\n📊 Total records: {len(all_df):,}")
    
    # ==========================================================================
    # EXPORT FILES
    # ==========================================================================
    print("\n💾 Exporting CSV files...")
    
    # 1. Master file - all primary beneficiaries, all events
    master_file = f'{OUTPUT_DIR}/01_all_primary_beneficiaries_long.csv'
    all_df.to_csv(master_file, index=False)
    print(f"   ✓ {master_file}")
    
    # 2. Per-event files (primary beneficiaries only)
    for event_name, event_info in INNOVATION_EVENTS.items():
        event_data = all_df[all_df['Event'] == event_name].copy()
        clean_name = event_name.replace(' ', '_').replace('/', '_').replace('-', '_').lower()
        event_file = f'{OUTPUT_DIR}/02_{clean_name}_beneficiaries.csv'
        event_data.to_csv(event_file, index=False)
        print(f"   ✓ {event_file}")
    
    # 3. 30-day summary for Bar/Pie charts
    summary_data = []
    for event_name, event_info in INNOVATION_EVENTS.items():
        event_data = all_df[all_df['Event'] == event_name]
        
        for ticker in event_data['Ticker'].unique():
            ticker_data = event_data[event_data['Ticker'] == ticker]
            max_day = ticker_data['Day_Relative'].max()
            final_row = ticker_data[ticker_data['Day_Relative'] == max_day].iloc[0]
            
            day0_row = ticker_data[ticker_data['Day_Relative'] == 0]
            event_day_return = day0_row['Daily_Return_Pct'].iloc[0] if len(day0_row) > 0 else 0
            
            summary_data.append({
                'Event': event_name,
                'Event_Date': event_info['date'],
                'Domain': event_info['domain'],
                'Ticker': ticker,
                'Company_Name': final_row['Company_Name'],
                'Sector': final_row['Sector'],
                'Event_Day_Return_Pct': event_day_return,
                '30_Day_Cumulative_Return_Pct': final_row['Cumulative_Return_Pct']
            })
    
    summary_df = pd.DataFrame(summary_data)
    summary_file = f'{OUTPUT_DIR}/03_beneficiaries_30day_summary.csv'
    summary_df.to_csv(summary_file, index=False)
    print(f"   ✓ {summary_file}")
    
    # 4. Company performance across all events (pivot)
    company_pivot = summary_df.pivot(
        index='Ticker', 
        columns='Event', 
        values='30_Day_Cumulative_Return_Pct'
    ).reset_index()
    
    # Add company name
    company_pivot = company_pivot.merge(
        summary_df[['Ticker', 'Company_Name']].drop_duplicates(),
        on='Ticker'
    )
    
    # Reorder columns
    cols = ['Ticker', 'Company_Name'] + [e for e in INNOVATION_EVENTS.keys() if e in company_pivot.columns]
    company_pivot = company_pivot[cols]
    
    pivot_file = f'{OUTPUT_DIR}/04_beneficiaries_by_event_pivot.csv'
    company_pivot.to_csv(pivot_file, index=False)
    print(f"   ✓ {pivot_file}")
    
    # 5. NVDA-focused file (NVDA is beneficiary in ALL events)
    nvda_data = all_df[all_df['Ticker'] == 'NVDA'].copy()
    nvda_file = f'{OUTPUT_DIR}/05_nvda_all_events.csv'
    nvda_data.to_csv(nvda_file, index=False)
    print(f"   ✓ {nvda_file}")
    
    # 6. Primary beneficiaries list with event count
    beneficiary_counts = []
    for ticker in ALL_PRIMARY_BENEFICIARIES:
        events_as_beneficiary = [
            event_name for event_name, info in INNOVATION_EVENTS.items()
            if ticker in info['primary_beneficiaries']
        ]
        company_row = companies_df[companies_df['Ticker'] == ticker] if len(companies_df) > 0 else pd.DataFrame()
        company_name = company_row['Company_Name'].values[0] if len(company_row) > 0 else ticker
        
        beneficiary_counts.append({
            'Ticker': ticker,
            'Company_Name': company_name,
            'Events_As_Beneficiary': len(events_as_beneficiary),
            'Events_List': ', '.join(events_as_beneficiary)
        })
    
    beneficiary_df = pd.DataFrame(beneficiary_counts).sort_values('Events_As_Beneficiary', ascending=False)
    beneficiary_file = f'{OUTPUT_DIR}/06_beneficiary_event_counts.csv'
    beneficiary_df.to_csv(beneficiary_file, index=False)
    print(f"   ✓ {beneficiary_file}")
    
    # ==========================================================================
    # SUMMARY
    # ==========================================================================
    print("\n" + "=" * 80)
    print("✅ PRIMARY BENEFICIARIES EXPORTS COMPLETE!")
    print("=" * 80)
    print(f"\n📁 Output Directory: {OUTPUT_DIR}/")
    print("\nFiles created:")
    print("  1. 01_all_primary_beneficiaries_long.csv   - All beneficiaries, all events (Line)")
    print("  2. 02_[event]_beneficiaries.csv            - Per-event beneficiaries (Line)")
    print("  3. 03_beneficiaries_30day_summary.csv      - 30-day returns (Bar/Pie)")
    print("  4. 04_beneficiaries_by_event_pivot.csv     - Company × Event matrix")
    print("  5. 05_nvda_all_events.csv                  - NVDA across all events")
    print("  6. 06_beneficiary_event_counts.csv         - Which companies benefit most")
    
    print("\n" + "=" * 80)
    print("🎯 PRIMARY BENEFICIARIES BY EVENT:")
    print("=" * 80)
    for event_name, event_info in INNOVATION_EVENTS.items():
        print(f"  {event_info['icon']} {event_name}: {', '.join(event_info['primary_beneficiaries'])}")
    
    print("\n" + "=" * 80)
    print("📋 FLOURISH USAGE:")
    print("=" * 80)
    print("""
LINE CHART (Beneficiaries over time):
  File: 01_all_primary_beneficiaries_long.csv
  X-axis: Day_Relative
  Y-axis: Cumulative_Return_Pct
  Color: Ticker
  Filter: Event

BAR CHART (Compare beneficiaries):
  File: 03_beneficiaries_30day_summary.csv
  Category: Ticker
  Value: 30_Day_Cumulative_Return_Pct
  Filter: Event

PIE CHART (Beneficiary distribution):
  File: 03_beneficiaries_30day_summary.csv
  Category: Ticker
  Value: 30_Day_Cumulative_Return_Pct
  Filter: Event
""")
    print("=" * 80)


if __name__ == '__main__':
    main()




