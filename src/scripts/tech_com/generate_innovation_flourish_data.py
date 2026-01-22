"""
Generate Flourish-Ready Data for Innovation Sector Event Analysis
=================================================================

This script generates CSV files in long format compatible with Flourish
Line Charts, Bar Charts, and Pie Charts for analyzing how the top 25
innovation companies responded to major AI/tech events.

Events Analyzed:
1. NVIDIA H100 Launch (2022-03-22)
2. ChatGPT Launch (2022-11-30)
3. Meta LLaMA Release (2023-02-24)
4. GPT-4 Release (2023-03-14)
5. Microsoft Copilot Announcement (2023-03-16)
6. Google Bard Launch (2023-03-21)
7. Apple Vision Pro Announcement (2023-06-05)
8. NVIDIA Blackwell B200 (2024-03-18)

Output Directory: data/innovation_sector_exports/flourish_long_format/

Usage:
    python src/scripts/tech_com/generate_innovation_flourish_data.py

Requirements:
    - pandas
    - numpy
    - yfinance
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
OUTPUT_DIR = 'data/innovation_sector_exports/flourish_long_format'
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
        'source': 'https://nvidianews.nvidia.com/news/nvidia-announces-hopper-architecture',
        'domain': 'AI Hardware',
        'event_type': 'Product Launch',
        'primary_beneficiaries': ['NVDA', 'TSM', 'MU', 'AVGO'],
        'icon': '🖥️'
    },
    'ChatGPT Launch': {
        'date': '2022-11-30',
        'description': 'OpenAI launched ChatGPT, sparking the generative AI revolution.',
        'source': 'https://openai.com/blog/chatgpt',
        'domain': 'Generative AI',
        'event_type': 'Product Launch',
        'primary_beneficiaries': ['MSFT', 'NVDA', 'GOOGL'],
        'icon': '🤖'
    },
    'Meta LLaMA Release': {
        'date': '2023-02-24',
        'description': 'Meta released LLaMA, democratizing AI development.',
        'source': 'https://ai.meta.com/blog/large-language-model-llama-meta-ai/',
        'domain': 'Open Source AI',
        'event_type': 'Model Release',
        'primary_beneficiaries': ['META', 'NVDA', 'AMD'],
        'icon': '🦙'
    },
    'GPT-4 Release': {
        'date': '2023-03-14',
        'description': 'OpenAI released GPT-4 with improved reasoning capabilities.',
        'source': 'https://openai.com/research/gpt-4',
        'domain': 'Generative AI',
        'event_type': 'Model Release',
        'primary_beneficiaries': ['MSFT', 'NVDA', 'PLTR'],
        'icon': '🧠'
    },
    'Microsoft Copilot Announcement': {
        'date': '2023-03-16',
        'description': 'Microsoft announced Microsoft 365 Copilot with GPT-4 integration.',
        'source': 'https://blogs.microsoft.com/blog/2023/03/16/introducing-microsoft-365-copilot/',
        'domain': 'Enterprise AI',
        'event_type': 'Product Announcement',
        'primary_beneficiaries': ['MSFT', 'NVDA', 'CRM'],
        'icon': '💼'
    },
    'Google Bard Launch': {
        'date': '2023-03-21',
        'description': 'Google launched Bard AI chatbot powered by LaMDA.',
        'source': 'https://blog.google/technology/ai/bard-google-ai-search-updates/',
        'domain': 'AI Assistants',
        'event_type': 'Product Launch',
        'primary_beneficiaries': ['GOOGL', 'NVDA', 'TSM'],
        'icon': '🎭'
    },
    'Apple Vision Pro Announcement': {
        'date': '2023-06-05',
        'description': 'Apple unveiled Vision Pro spatial computer at WWDC 2023.',
        'source': 'https://www.apple.com/newsroom/2023/06/introducing-apple-vision-pro/',
        'domain': 'Spatial Computing',
        'event_type': 'Product Announcement',
        'primary_beneficiaries': ['AAPL', 'TSM', 'QCOM'],
        'icon': '🥽'
    },
    'NVIDIA Blackwell B200': {
        'date': '2024-03-18',
        'description': 'NVIDIA unveiled Blackwell B200 GPU at GTC 2024.',
        'source': 'https://nvidianews.nvidia.com/news/nvidia-blackwell-platform',
        'domain': 'AI Hardware',
        'event_type': 'Product Launch',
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
    window_data['Return'] = window_data['Close'].pct_change() * 100
    
    return window_data


def main():
    """Main function to generate Flourish-ready CSV files."""
    
    print("=" * 80)
    print("GENERATING FLOURISH DATA - INNOVATION SECTOR EVENT ANALYSIS")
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
    # STEP 4: Create long-format data
    # =========================================================================
    print("\n📝 Creating long-format data...")
    
    all_events_long_data = []
    
    for event_name, event_info in INNOVATION_EVENTS.items():
        windows = all_event_windows.get(event_name, {})
        
        for ticker, window_data in windows.items():
            company_row = companies_df[companies_df['Ticker'] == ticker]
            company_name = company_row['Company_Name'].values[0] if len(company_row) > 0 else ticker
            sector = company_row['Sector'].values[0] if len(company_row) > 0 else 'Unknown'
            
            for _, row in window_data.iterrows():
                all_events_long_data.append({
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
                    'Volume': row['Volume'],
                    'Is_Primary_Beneficiary': ticker in event_info['primary_beneficiaries']
                })
    
    all_events_long_df = pd.DataFrame(all_events_long_data)
    all_events_long_df = all_events_long_df.sort_values(
        ['Event', 'Ticker', 'Day_Relative']
    ).reset_index(drop=True)
    
    print(f"   ✓ Total records: {len(all_events_long_df):,}")
    
    # =========================================================================
    # STEP 5: Export CSV files
    # =========================================================================
    print("\n💾 Exporting CSV files...")
    
    # 1. Master file - all events, all companies
    master_file = f'{OUTPUT_DIR}/01_all_events_all_companies_long.csv'
    all_events_long_df.to_csv(master_file, index=False)
    print(f"   ✓ {master_file}")
    
    # 2. Per-event files
    for event_name in INNOVATION_EVENTS.keys():
        event_data = all_events_long_df[all_events_long_df['Event'] == event_name].copy()
        clean_name = event_name.replace(' ', '_').replace('/', '_').replace('-', '_').lower()
        event_file = f'{OUTPUT_DIR}/02_{clean_name}_long.csv'
        event_data.to_csv(event_file, index=False)
        print(f"   ✓ {event_file}")
    
    # 3. 30-day summary for Bar/Pie charts
    summary_data = []
    for event_name, event_info in INNOVATION_EVENTS.items():
        event_data = all_events_long_df[all_events_long_df['Event'] == event_name]
        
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
                '30_Day_Cumulative_Return_Pct': final_row['Cumulative_Return_Pct'],
                'Is_Primary_Beneficiary': final_row['Is_Primary_Beneficiary']
            })
    
    summary_df = pd.DataFrame(summary_data)
    summary_file = f'{OUTPUT_DIR}/03_30day_summary_bar_pie.csv'
    summary_df.to_csv(summary_file, index=False)
    print(f"   ✓ {summary_file}")
    
    # 4. Sector aggregated for Pie charts
    sector_summary = summary_df.groupby(['Event', 'Event_Date', 'Domain', 'Sector']).agg({
        '30_Day_Cumulative_Return_Pct': 'mean',
        'Event_Day_Return_Pct': 'mean',
        'Ticker': 'count'
    }).reset_index()
    sector_summary = sector_summary.rename(columns={'Ticker': 'Company_Count'})
    sector_file = f'{OUTPUT_DIR}/04_sector_aggregated_pie.csv'
    sector_summary.to_csv(sector_file, index=False)
    print(f"   ✓ {sector_file}")
    
    # 5. Event comparison
    event_comparison = summary_df.groupby(['Event', 'Event_Date', 'Domain']).agg({
        '30_Day_Cumulative_Return_Pct': ['mean', 'median', 'std', 'min', 'max'],
        'Event_Day_Return_Pct': 'mean',
        'Ticker': 'count'
    }).reset_index()
    event_comparison.columns = [
        'Event', 'Event_Date', 'Domain',
        'Avg_30d_Return', 'Median_30d_Return', 'Std_30d_Return',
        'Min_30d_Return', 'Max_30d_Return',
        'Avg_Event_Day_Return', 'Company_Count'
    ]
    event_comparison_file = f'{OUTPUT_DIR}/05_event_comparison.csv'
    event_comparison.to_csv(event_comparison_file, index=False)
    print(f"   ✓ {event_comparison_file}")
    
    # 6. Events metadata
    events_meta = []
    for event_name, event_info in INNOVATION_EVENTS.items():
        events_meta.append({
            'Event': event_name,
            'Date': event_info['date'],
            'Domain': event_info['domain'],
            'Event_Type': event_info['event_type'],
            'Description': event_info['description'],
            'Source_URL': event_info['source'],
            'Primary_Beneficiaries': ', '.join(event_info['primary_beneficiaries']),
            'Icon': event_info['icon']
        })
    events_meta_df = pd.DataFrame(events_meta)
    meta_file = f'{OUTPUT_DIR}/06_events_metadata.csv'
    events_meta_df.to_csv(meta_file, index=False)
    print(f"   ✓ {meta_file}")
    
    # =========================================================================
    # SUMMARY
    # =========================================================================
    print("\n" + "=" * 80)
    print("✅ ALL EXPORTS COMPLETE!")
    print("=" * 80)
    print(f"\n📁 Output Directory: {OUTPUT_DIR}/")
    print("\nFiles created:")
    print("  1. 01_all_events_all_companies_long.csv - Master file (Line Charts)")
    print("  2. 02_[event_name]_long.csv             - Per-event files (Line Charts)")
    print("  3. 03_30day_summary_bar_pie.csv         - 30-day returns (Bar/Pie)")
    print("  4. 04_sector_aggregated_pie.csv         - Sector averages (Pie)")
    print("  5. 05_event_comparison.csv              - Event comparison (Bar)")
    print("  6. 06_events_metadata.csv               - Event details")
    
    print("\n" + "=" * 80)
    print("📋 FLOURISH USAGE GUIDE:")
    print("=" * 80)
    print("""
LINE CHART (Time Series):
  File: 01_all_events_all_companies_long.csv or 02_[event]_long.csv
  X-axis: Day_Relative
  Y-axis: Cumulative_Return_Pct
  Color: Ticker or Sector
  Filter: Event (if using master file)

BAR CHART (Company Comparison):
  File: 03_30day_summary_bar_pie.csv
  Category: Ticker or Company_Name
  Value: 30_Day_Cumulative_Return_Pct
  Color: Sector or Is_Primary_Beneficiary
  Filter: Event

PIE CHART (Sector Distribution):
  File: 04_sector_aggregated_pie.csv
  Category: Sector
  Value: 30_Day_Cumulative_Return_Pct (or Company_Count)
  Filter: Event

BAR CHART (Event Comparison):
  File: 05_event_comparison.csv
  Category: Event
  Value: Avg_30d_Return
  Color: Domain
""")
    print("=" * 80)


if __name__ == '__main__':
    main()




