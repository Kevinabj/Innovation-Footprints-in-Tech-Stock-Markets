"""
Generate Flourish Race/Animation Data for Healthcare Sector
============================================================

This script generates CSV files ready for Flourish Bar Chart Race and
Line Chart Race animations for healthcare events.

Output Directory: data/healthcare_sector_exports/flourish_events/

Usage:
    python src/scripts/healthcare/generate_healthcare_race_data.py

Requirements:
    - pandas
    - numpy
    - yfinance
"""

import os
import sys
from datetime import datetime
from concurrent.futures import ThreadPoolExecutor, as_completed

import pandas as pd
import numpy as np
import yfinance as yf

# Fix encoding for Windows
if sys.platform == 'win32':
    sys.stdout.reconfigure(encoding='utf-8')

# =============================================================================
# CONFIGURATION
# =============================================================================
OUTPUT_DIR = 'data/healthcare_sector_exports/flourish_events'
COMPANIES_FILE = 'data/healthcare_sector_exports/01_top25_healthcare_companies.csv'
START_DATE = '2019-01-01'
WINDOW_DAYS = 60  # Extended window for race animations

# =============================================================================
# HEALTHCARE EVENTS
# =============================================================================
HEALTHCARE_EVENTS = {
    'COVID-19 Pandemic Declaration': {
        'date': '2020-03-11',
        'domain': 'Public Health Crisis',
        'icon': '🦠'
    },
    'Pfizer-BioNTech Vaccine FDA Approval': {
        'date': '2020-12-11',
        'domain': 'Vaccine Development',
        'icon': '💉'
    },
    'Moderna Vaccine FDA Approval': {
        'date': '2020-12-18',
        'domain': 'Vaccine Development',
        'icon': '💉'
    },
    'J&J Vaccine Pause Blood Clots': {
        'date': '2021-04-13',
        'domain': 'Vaccine Safety',
        'icon': '⚠️'
    },
    'Wegovy GLP-1 Obesity Approval': {
        'date': '2021-06-04',
        'domain': 'Obesity Treatment',
        'icon': '⚖️'
    },
    'Paxlovid COVID Antiviral Approval': {
        'date': '2021-12-22',
        'domain': 'Antiviral Treatment',
        'icon': '💊'
    },
    'Inflation Reduction Act Drug Pricing': {
        'date': '2022-08-16',
        'domain': 'Healthcare Policy',
        'icon': '📜'
    },
    'First CRISPR Therapy FDA Approval': {
        'date': '2023-12-08',
        'domain': 'Gene Therapy',
        'icon': '🧬'
    }
}

AI_ERA_EVENTS = {
    'AlphaFold Protein Structure Breakthrough': {
        'date': '2020-11-30',
        'domain': 'AI Drug Discovery',
        'icon': '🔬'
    },
    'ChatGPT Launch': {
        'date': '2022-11-30',
        'domain': 'Generative AI',
        'icon': '🤖'
    },
    'GPT-4 Multimodal AI Release': {
        'date': '2023-03-14',
        'domain': 'Medical AI',
        'icon': '🧠'
    }
}

ALL_EVENTS = {**HEALTHCARE_EVENTS, **AI_ERA_EVENTS}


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


def extract_event_window(df: pd.DataFrame, event_date: str, window_days: int = 60) -> pd.DataFrame:
    """Extract event window around a specific date."""
    event_date = pd.to_datetime(event_date)
    
    if event_date in df['Date'].values:
        event_idx = df[df['Date'] == event_date].index[0]
    else:
        future_dates = df[df['Date'] >= event_date]
        if len(future_dates) == 0:
            return None
        event_idx = future_dates.index[0]
    
    start_idx = max(0, event_idx - 5)  # 5 days before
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
    
    return window_data


def main():
    """Main function to generate Flourish race/animation CSV files."""
    
    print("=" * 80)
    print("GENERATING FLOURISH RACE DATA - HEALTHCARE SECTOR")
    print("=" * 80)
    
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    
    # Load companies
    print("\n📋 Loading healthcare companies...")
    
    if not os.path.exists(COMPANIES_FILE):
        print(f"❌ Companies file not found: {COMPANIES_FILE}")
        print("   Run generate_healthcare_companies.py first")
        sys.exit(1)
    
    companies_df = pd.read_csv(COMPANIES_FILE)
    tickers = companies_df['Ticker'].tolist()
    print(f"   ✓ Loaded {len(tickers)} companies")
    
    # Fetch stock data
    print("\n📥 Fetching stock data...")
    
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
    
    # ==========================================================================
    # Generate per-event race data
    # ==========================================================================
    print("\n📊 Generating race data for each event...")
    
    for event_name, event_info in ALL_EVENTS.items():
        print(f"\n   {event_info['icon']} {event_name}")
        
        # Collect data for this event
        event_data = []
        
        for ticker, df in all_stock_data.items():
            window = extract_event_window(df, event_info['date'], WINDOW_DAYS)
            if window is None:
                continue
            
            company_row = companies_df[companies_df['Ticker'] == ticker]
            company_name = company_row['Company_Name'].values[0] if len(company_row) > 0 else ticker
            industry = company_row['Industry'].values[0] if len(company_row) > 0 else 'Healthcare'
            
            for _, row in window.iterrows():
                event_data.append({
                    'Date': row['Date'].strftime('%Y-%m-%d'),
                    'Day_Relative': int(row['t']),
                    'Ticker': ticker,
                    'Company_Name': company_name,
                    'Industry': industry,
                    'Cumulative_Return_Pct': row['Cumulative_Return']
                })
        
        if not event_data:
            continue
        
        event_df = pd.DataFrame(event_data)
        
        # Save long format (for line chart race)
        clean_name = event_name.replace(' ', '_').replace('/', '_').replace('-', '_').replace('&', 'and').lower()
        long_file = f'{OUTPUT_DIR}/01_{clean_name}_line_race.csv'
        event_df.to_csv(long_file, index=False)
        print(f"      ✓ {long_file}")
        
        # Create wide format for Flourish Bar Chart Race
        # Flourish expects: Date as rows, companies as columns
        wide_df = event_df.pivot(
            index='Date',
            columns='Ticker',
            values='Cumulative_Return_Pct'
        ).reset_index()
        
        wide_file = f'{OUTPUT_DIR}/02_{clean_name}_bar_race.csv'
        wide_df.to_csv(wide_file, index=False)
        print(f"      ✓ {wide_file}")
    
    # ==========================================================================
    # Generate summary file
    # ==========================================================================
    print("\n📊 Generating summary statistics...")
    
    summary_data = []
    
    for event_name, event_info in ALL_EVENTS.items():
        is_ai_event = event_name in AI_ERA_EVENTS
        
        for ticker, df in all_stock_data.items():
            window = extract_event_window(df, event_info['date'], 30)
            if window is None:
                continue
            
            company_row = companies_df[companies_df['Ticker'] == ticker]
            company_name = company_row['Company_Name'].values[0] if len(company_row) > 0 else ticker
            industry = company_row['Industry'].values[0] if len(company_row) > 0 else 'Healthcare'
            
            # Get 30-day return
            final_return = window['Cumulative_Return'].iloc[-1]
            
            summary_data.append({
                'Event': event_name,
                'Event_Date': event_info['date'],
                'Domain': event_info['domain'],
                'Event_Category': 'AI Era' if is_ai_event else 'Healthcare',
                'Ticker': ticker,
                'Company_Name': company_name,
                'Industry': industry,
                '30_Day_Return_Pct': final_return
            })
    
    summary_df = pd.DataFrame(summary_data)
    summary_file = f'{OUTPUT_DIR}/03_all_events_summary.csv'
    summary_df.to_csv(summary_file, index=False)
    print(f"   ✓ {summary_file}")
    
    # ==========================================================================
    # Generate AI Era comparison
    # ==========================================================================
    print("\n📊 Generating AI Era comparison data...")
    
    ai_era_data = []
    
    # Start from Jan 2020 to capture pre-AI baseline
    ai_era_start = '2020-01-01'
    
    for ticker, df in all_stock_data.items():
        df_filtered = df[df['Date'] >= ai_era_start].copy()
        if len(df_filtered) < 100:
            continue
        
        company_row = companies_df[companies_df['Ticker'] == ticker]
        company_name = company_row['Company_Name'].values[0] if len(company_row) > 0 else ticker
        industry = company_row['Industry'].values[0] if len(company_row) > 0 else 'Healthcare'
        
        # Normalize to first price
        first_price = df_filtered['Close'].iloc[0]
        df_filtered['Normalized'] = (df_filtered['Close'] / first_price) * 100
        df_filtered['Cumulative_Return'] = ((df_filtered['Close'] / first_price) - 1) * 100
        
        for _, row in df_filtered.iterrows():
            ai_era_data.append({
                'Date': row['Date'].strftime('%Y-%m-%d'),
                'Ticker': ticker,
                'Company_Name': company_name,
                'Industry': industry,
                'Close_Price': row['Close'],
                'Normalized_Price': row['Normalized'],
                'Cumulative_Return_Pct': row['Cumulative_Return']
            })
    
    ai_era_df = pd.DataFrame(ai_era_data)
    ai_era_file = f'{OUTPUT_DIR}/04_ai_era_healthcare_full_history.csv'
    ai_era_df.to_csv(ai_era_file, index=False)
    print(f"   ✓ {ai_era_file}")
    
    # Wide format for bar chart race
    ai_era_wide = ai_era_df.pivot(
        index='Date',
        columns='Ticker',
        values='Cumulative_Return_Pct'
    ).reset_index()
    
    ai_era_wide_file = f'{OUTPUT_DIR}/05_ai_era_healthcare_bar_race.csv'
    ai_era_wide.to_csv(ai_era_wide_file, index=False)
    print(f"   ✓ {ai_era_wide_file}")
    
    # ==========================================================================
    # Generate industry comparison
    # ==========================================================================
    print("\n📊 Generating industry comparison...")
    
    industry_summary = summary_df.groupby(['Event', 'Industry']).agg({
        '30_Day_Return_Pct': ['mean', 'count']
    }).reset_index()
    industry_summary.columns = ['Event', 'Industry', 'Avg_30d_Return', 'Company_Count']
    
    industry_file = f'{OUTPUT_DIR}/06_industry_event_comparison.csv'
    industry_summary.to_csv(industry_file, index=False)
    print(f"   ✓ {industry_file}")
    
    # ==========================================================================
    # Events metadata
    # ==========================================================================
    events_meta = []
    for event_name, event_info in ALL_EVENTS.items():
        is_ai_event = event_name in AI_ERA_EVENTS
        events_meta.append({
            'Event': event_name,
            'Date': event_info['date'],
            'Domain': event_info['domain'],
            'Event_Category': 'AI Era' if is_ai_event else 'Healthcare',
            'Icon': event_info['icon']
        })
    
    events_meta_df = pd.DataFrame(events_meta)
    meta_file = f'{OUTPUT_DIR}/07_events_metadata.csv'
    events_meta_df.to_csv(meta_file, index=False)
    print(f"   ✓ {meta_file}")
    
    # ==========================================================================
    # SUMMARY
    # ==========================================================================
    print("\n" + "=" * 80)
    print("✅ HEALTHCARE RACE DATA EXPORTS COMPLETE!")
    print("=" * 80)
    print(f"\n📁 Output Directory: {OUTPUT_DIR}/")
    print("\nFiles created:")
    print("  Per-event files:")
    print("    01_[event]_line_race.csv  - Line chart race data (long format)")
    print("    02_[event]_bar_race.csv   - Bar chart race data (wide format)")
    print("\n  Summary files:")
    print("    03_all_events_summary.csv              - 30-day returns all events")
    print("    04_ai_era_healthcare_full_history.csv  - Full AI era history (line)")
    print("    05_ai_era_healthcare_bar_race.csv      - AI era bar race (wide)")
    print("    06_industry_event_comparison.csv       - Industry aggregates")
    print("    07_events_metadata.csv                 - Event details")
    
    print("\n" + "=" * 80)
    print("📋 FLOURISH USAGE:")
    print("=" * 80)
    print("""
BAR CHART RACE (Top performers racing):
  File: 02_[event]_bar_race.csv
  Values: Each column is a company's cumulative return
  Time: Date column
  
LINE CHART RACE (Stock performance over time):
  File: 01_[event]_line_race.csv  
  X-axis: Day_Relative or Date
  Y-axis: Cumulative_Return_Pct
  Color: Ticker or Industry

AI ERA ANALYSIS (Full healthcare sector during AI boom):
  File: 04_ai_era_healthcare_full_history.csv
  See how healthcare companies performed since 2020
  Identify AI winners and losers in healthcare
""")
    print("=" * 80)


if __name__ == '__main__':
    main()

