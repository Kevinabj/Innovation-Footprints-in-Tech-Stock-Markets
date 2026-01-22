"""
Generate Flourish Line Chart Race Data for Innovation Sector Events
====================================================================

This script generates CSV files in wide format compatible with Flourish
Line Chart Race visualizations for each of the 8 major AI/tech events.

Format: Rows = Companies, Columns = Day -30 to Day 30

Events Analyzed:
1. NVIDIA H100 Launch (2022-03-22)
2. ChatGPT Launch (2022-11-30)
3. Meta LLaMA Release (2023-02-24)
4. GPT-4 Release (2023-03-14)
5. Microsoft Copilot Announcement (2023-03-16)
6. Google Bard Launch (2023-03-21)
7. Apple Vision Pro Announcement (2023-06-05)
8. NVIDIA Blackwell B200 (2024-03-18)

Output Directory: data/innovation_sector_exports/flourish_events/

Usage:
    python src/scripts/tech_com/generate_flourish_line_race_data.py

Requirements:
    - pandas, numpy, yfinance

Author: Swiss Data Explorers 2025
"""

import os
import sys
from pathlib import Path
from datetime import datetime
from concurrent.futures import ThreadPoolExecutor, as_completed

import pandas as pd
import numpy as np
import yfinance as yf

# =============================================================================
# CONFIGURATION
# =============================================================================
OUTPUT_DIR = 'data/innovation_sector_exports/flourish_events'
COMPANIES_FILE = 'data/nvidia_event_exports/14_top25_innovation_companies.csv'
START_DATE = '2021-01-01'
WINDOW_DAYS = 30

# =============================================================================
# INNOVATION EVENTS DEFINITION
# =============================================================================
INNOVATION_EVENTS = {
    'NVIDIA H100 Launch': {
        'date': '2022-03-22',
        'description': 'NVIDIA announced the H100 Tensor Core GPU based on Hopper architecture.',
        'domain': 'AI Hardware',
        'primary_beneficiaries': ['NVDA', 'TSM', 'MU', 'AVGO'],
        'icon': '🖥️'
    },
    'ChatGPT Launch': {
        'date': '2022-11-30',
        'description': 'OpenAI launched ChatGPT, sparking the generative AI revolution.',
        'domain': 'Generative AI',
        'primary_beneficiaries': ['MSFT', 'NVDA', 'GOOGL'],
        'icon': '🤖'
    },
    'Meta LLaMA Release': {
        'date': '2023-02-24',
        'description': 'Meta released LLaMA, democratizing AI development.',
        'domain': 'Open Source AI',
        'primary_beneficiaries': ['META', 'NVDA', 'AMD'],
        'icon': '🦙'
    },
    'GPT-4 Release': {
        'date': '2023-03-14',
        'description': 'OpenAI released GPT-4 with improved reasoning capabilities.',
        'domain': 'Generative AI',
        'primary_beneficiaries': ['MSFT', 'NVDA', 'PLTR'],
        'icon': '🧠'
    },
    'Microsoft Copilot Announcement': {
        'date': '2023-03-16',
        'description': 'Microsoft announced Microsoft 365 Copilot with GPT-4 integration.',
        'domain': 'Enterprise AI',
        'primary_beneficiaries': ['MSFT', 'NVDA', 'CRM'],
        'icon': '💼'
    },
    'Google Bard Launch': {
        'date': '2023-03-21',
        'description': 'Google launched Bard AI chatbot powered by LaMDA.',
        'domain': 'AI Assistants',
        'primary_beneficiaries': ['GOOGL', 'NVDA', 'TSM'],
        'icon': '🎭'
    },
    'Apple Vision Pro Announcement': {
        'date': '2023-06-05',
        'description': 'Apple unveiled Vision Pro spatial computer at WWDC 2023.',
        'domain': 'Spatial Computing',
        'primary_beneficiaries': ['AAPL', 'TSM', 'QCOM'],
        'icon': '🥽'
    },
    'NVIDIA Blackwell B200': {
        'date': '2024-03-18',
        'description': 'NVIDIA unveiled Blackwell B200 GPU at GTC 2024.',
        'domain': 'AI Hardware',
        'primary_beneficiaries': ['NVDA', 'TSM', 'AVGO', 'MU'],
        'icon': '⚡'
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
    
    # Add relative time index
    actual_event_date = df.loc[event_idx, 'Date']
    window_data['t'] = range(
        -len(window_data[window_data['Date'] <= actual_event_date]) + 1,
        len(window_data[window_data['Date'] > actual_event_date]) + 1
    )
    
    # Calculate returns
    event_close = window_data[window_data['t'] == 0]['Close'].values[0]
    window_data['Cumulative_Return'] = ((window_data['Close'] / event_close) - 1) * 100
    window_data['Normalized_Price'] = (window_data['Close'] / event_close) * 100
    
    return window_data


def main():
    """Main function to generate Flourish Line Chart Race data."""
    
    print("=" * 80)
    print("GENERATING FLOURISH LINE CHART RACE DATA")
    print("Innovation Sector - All 8 AI Events")
    print("=" * 80)
    
    # Create output directory
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    
    # =========================================================================
    # STEP 1: Load companies
    # =========================================================================
    print("\n📋 Loading innovation companies...")
    
    if not os.path.exists(COMPANIES_FILE):
        print(f"❌ Companies file not found: {COMPANIES_FILE}")
        print("   Run generate_innovation_companies.py first")
        sys.exit(1)
    
    companies_df = pd.read_csv(COMPANIES_FILE)
    tickers = companies_df['Ticker'].tolist()
    print(f"   ✓ Loaded {len(tickers)} companies")
    
    # =========================================================================
    # STEP 2: Fetch stock data
    # =========================================================================
    print("\n📥 Fetching stock data from Yahoo Finance...")
    
    end_date = datetime.now().strftime('%Y-%m-%d')
    all_stock_data = {}
    
    with ThreadPoolExecutor(max_workers=10) as executor:
        futures = {
            executor.submit(fetch_stock_data, ticker, START_DATE, end_date): ticker 
            for ticker in tickers
        }
        
        for future in as_completed(futures):
            ticker = futures[future]
            result = future.result()
            if result is not None:
                all_stock_data[ticker] = result
                print(f"   ✓ {ticker}: {len(result):,} records")
    
    print(f"\n   ✓ Fetched data for {len(all_stock_data)} companies")
    
    # =========================================================================
    # STEP 3: Extract event windows
    # =========================================================================
    print("\n📊 Extracting event windows...")
    
    all_event_windows = {}
    
    for event_name, event_info in INNOVATION_EVENTS.items():
        print(f"\n   {event_info['icon']} {event_name} ({event_info['date']})")
        
        windows = {}
        for ticker, df in all_stock_data.items():
            window = extract_event_window(df, event_info['date'], WINDOW_DAYS)
            if window is not None:
                windows[ticker] = window
        
        all_event_windows[event_name] = windows
        print(f"      ✓ {len(windows)} companies")
    
    # =========================================================================
    # STEP 4: Generate Flourish Line Chart Race CSV for each event
    # =========================================================================
    print("\n" + "=" * 80)
    print("EXPORTING FLOURISH LINE CHART RACE DATA")
    print("=" * 80)
    
    for event_name, event_info in INNOVATION_EVENTS.items():
        windows = all_event_windows.get(event_name, {})
        
        if len(windows) < 5:
            print(f"   ⚠️ Skipping {event_name} - insufficient data")
            continue
        
        # Create wide format: Companies as rows, Days as columns
        flourish_data = {}
        days = list(range(-30, 31))
        
        for ticker, window_data in windows.items():
            company_name = companies_df[companies_df['Ticker'] == ticker]['Company_Name'].values
            company_name = company_name[0] if len(company_name) > 0 else ticker
            
            for _, row in window_data.iterrows():
                day = int(row['t'])
                if ticker not in flourish_data:
                    flourish_data[ticker] = {
                        'Label': ticker,
                        'Company_Name': company_name,
                        'Is_Primary_Beneficiary': ticker in event_info['primary_beneficiaries']
                    }
                flourish_data[ticker][f'Day {day}'] = round(row['Cumulative_Return'], 2)
        
        # Create DataFrame
        flourish_df = pd.DataFrame(flourish_data.values())
        
        # Reorder columns: Label, Company_Name, Is_Primary_Beneficiary, then Day columns
        day_cols = [f'Day {d}' for d in days]
        existing_day_cols = [c for c in day_cols if c in flourish_df.columns]
        flourish_df = flourish_df[['Label', 'Company_Name', 'Is_Primary_Beneficiary'] + existing_day_cols]
        
        # Save to CSV
        clean_name = event_name.replace(' ', '_').replace('/', '_').lower()
        filename = f'{OUTPUT_DIR}/cumulative_returns_{clean_name}.csv'
        flourish_df.to_csv(filename, index=False)
        print(f"   ✓ {event_info['icon']} {event_name}: {filename}")
    
    # =========================================================================
    # STEP 5: Create master summary file
    # =========================================================================
    print("\n📋 Creating master summary file...")
    
    master_data = []
    for event_name, event_info in INNOVATION_EVENTS.items():
        windows = all_event_windows.get(event_name, {})
        
        for ticker, window_data in windows.items():
            company_name = companies_df[companies_df['Ticker'] == ticker]['Company_Name'].values
            company_name = company_name[0] if len(company_name) > 0 else ticker
            
            # Get day 0 and day 30 data
            day0 = window_data[window_data['t'] == 0]
            day30 = window_data[window_data['t'] == 30]
            
            event_day_return = 0
            cumulative_30d = 0
            
            if len(day0) > 0 and len(window_data) > 1:
                # Calculate event day return
                prev_close = window_data[window_data['t'] == -1]['Close'].values
                if len(prev_close) > 0:
                    event_day_return = ((day0['Close'].values[0] / prev_close[0]) - 1) * 100
            
            if len(day30) > 0:
                cumulative_30d = day30['Cumulative_Return'].values[0]
            elif len(window_data) > 0:
                cumulative_30d = window_data['Cumulative_Return'].iloc[-1]
            
            master_data.append({
                'Event': event_name,
                'Event_Date': event_info['date'],
                'Domain': event_info['domain'],
                'Icon': event_info['icon'],
                'Ticker': ticker,
                'Company_Name': company_name,
                'Event_Day_Return_Pct': round(event_day_return, 2),
                'Cumulative_Return_30d_Pct': round(cumulative_30d, 2),
                'Is_Primary_Beneficiary': ticker in event_info['primary_beneficiaries']
            })
    
    master_df = pd.DataFrame(master_data)
    master_file = f'{OUTPUT_DIR}/all_events_all_companies_summary.csv'
    master_df.to_csv(master_file, index=False)
    print(f"   ✓ Master file: {master_file}")
    
    # =========================================================================
    # SUMMARY
    # =========================================================================
    print("\n" + "=" * 80)
    print("✅ FLOURISH LINE CHART RACE EXPORTS COMPLETE!")
    print("=" * 80)
    print(f"\n📁 Output Directory: {OUTPUT_DIR}/")
    print("\nFiles created:")
    for event_name, event_info in INNOVATION_EVENTS.items():
        clean_name = event_name.replace(' ', '_').replace('/', '_').lower()
        print(f"  {event_info['icon']} cumulative_returns_{clean_name}.csv")
    print(f"  📊 all_events_all_companies_summary.csv")
    
    print("\n" + "=" * 80)
    print("📋 FLOURISH LINE CHART RACE INSTRUCTIONS:")
    print("=" * 80)
    print("""
1. Go to Flourish → Create New → Line Chart Race
2. Upload one of the cumulative_returns_*.csv files
3. Data mapping:
   • Label → 'Label' column
   • Values → Select ALL 'Day -30' to 'Day 30' columns
   • Categories (optional) → 'Is_Primary_Beneficiary'
4. Customize colors, speed, and annotations
""")
    print("=" * 80)


if __name__ == '__main__':
    main()
