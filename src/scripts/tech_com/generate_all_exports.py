"""
Generate All Export Data for Innovation Sector Event Analysis
=============================================================

This script exports comprehensive CSV files for Flourish and Plotly
visualizations from the Innovation Sector Event Analysis.

Output Files:
1. Sector-wide event statistics
2. Per-company event statistics
3. AI era performance ranking
4. Flourish Line Chart Race (per event)
5. Flourish Line Chart Race (ChatGPT - all companies)
6. Plotly animation data (long format)
7. Events metadata
8. Flourish Bar Chart Race (AI era monthly)

Output Directory: data/innovation_sector_exports/

Usage:
    python src/scripts/tech_com/generate_all_exports.py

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
OUTPUT_DIR = 'data/innovation_sector_exports'
COMPANIES_FILE = 'data/nvidia_event_exports/14_top25_innovation_companies.csv'
START_DATE = '2021-01-01'
WINDOW_DAYS = 30
AI_ERA_START = '2022-01-01'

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
    """Main function to generate all export data."""
    
    print("=" * 80)
    print("GENERATING ALL EXPORT DATA FOR VISUALIZATION TOOLS")
    print("Innovation Sector Event Analysis")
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
    # STEP 4: Calculate statistics
    # =========================================================================
    print("\n📊 Calculating statistics...")
    
    # Sector-wide event statistics
    event_stats = []
    for event_name, event_info in INNOVATION_EVENTS.items():
        windows = all_event_windows.get(event_name, {})
        if not windows:
            continue
        
        returns_30d = []
        event_day_returns = []
        
        for ticker, w in windows.items():
            t30 = w[w['t'] == 30]
            t0 = w[w['t'] == 0]
            t_minus1 = w[w['t'] == -1]
            
            if len(t30) > 0:
                returns_30d.append(t30['Cumulative_Return'].values[0])
            
            if len(t0) > 0 and len(t_minus1) > 0:
                event_return = ((t0['Close'].values[0] / t_minus1['Close'].values[0]) - 1) * 100
                event_day_returns.append(event_return)
        
        event_stats.append({
            'Event': event_name,
            'Event_Date': event_info['date'],
            'Domain': event_info['domain'],
            'Companies_Analyzed': len(windows),
            'Avg_30d_Return': np.mean(returns_30d) if returns_30d else 0,
            'Median_30d_Return': np.median(returns_30d) if returns_30d else 0,
            'Std_30d_Return': np.std(returns_30d) if returns_30d else 0,
            'Min_30d_Return': np.min(returns_30d) if returns_30d else 0,
            'Max_30d_Return': np.max(returns_30d) if returns_30d else 0,
            'Avg_Event_Day_Return': np.mean(event_day_returns) if event_day_returns else 0,
            'Winners_30d': sum(1 for r in returns_30d if r > 0),
            'Losers_30d': sum(1 for r in returns_30d if r < 0)
        })
    
    event_stats_df = pd.DataFrame(event_stats)
    
    # Per-company event statistics
    company_stats = []
    for event_name, event_info in INNOVATION_EVENTS.items():
        windows = all_event_windows.get(event_name, {})
        
        for ticker, w in windows.items():
            company_name = companies_df[companies_df['Ticker'] == ticker]['Company_Name'].values
            company_name = company_name[0] if len(company_name) > 0 else ticker
            
            sector = companies_df[companies_df['Ticker'] == ticker]['Sector'].values
            sector = sector[0] if len(sector) > 0 else 'Unknown'
            
            t30 = w[w['t'] == 30]
            t0 = w[w['t'] == 0]
            t_minus1 = w[w['t'] == -1]
            
            cumulative_30d = t30['Cumulative_Return'].values[0] if len(t30) > 0 else w['Cumulative_Return'].iloc[-1]
            
            event_day_return = 0
            if len(t0) > 0 and len(t_minus1) > 0:
                event_day_return = ((t0['Close'].values[0] / t_minus1['Close'].values[0]) - 1) * 100
            
            company_stats.append({
                'Event': event_name,
                'Event_Date': event_info['date'],
                'Domain': event_info['domain'],
                'Ticker': ticker,
                'Company_Name': company_name,
                'Sector': sector,
                'Event_Day_Return_Pct': round(event_day_return, 2),
                'Cumulative_Return_30d_Pct': round(cumulative_30d, 2),
                'Is_Primary_Beneficiary': ticker in event_info['primary_beneficiaries']
            })
    
    company_stats_df = pd.DataFrame(company_stats)
    
    # AI Era performance ranking
    ai_era_returns = []
    ai_era_start_dt = pd.to_datetime(AI_ERA_START)
    
    for ticker, df in all_stock_data.items():
        era_data = df[df['Date'] >= ai_era_start_dt].copy()
        if len(era_data) > 0:
            start_price = era_data['Close'].iloc[0]
            end_price = era_data['Close'].iloc[-1]
            total_return = ((end_price / start_price) - 1) * 100
            
            company_name = companies_df[companies_df['Ticker'] == ticker]['Company_Name'].values
            company_name = company_name[0] if len(company_name) > 0 else ticker
            
            ai_era_returns.append({
                'Ticker': ticker,
                'Company_Name': company_name,
                'Start_Price': round(start_price, 2),
                'End_Price': round(end_price, 2),
                'Total_Return_Pct': round(total_return, 2)
            })
    
    ai_era_df = pd.DataFrame(ai_era_returns).sort_values('Total_Return_Pct', ascending=False)
    
    print("   ✓ Statistics calculated")
    
    # =========================================================================
    # STEP 5: Export all files
    # =========================================================================
    print("\n" + "=" * 80)
    print("EXPORTING DATA FOR VISUALIZATION TOOLS")
    print("=" * 80)
    
    # 1. SECTOR-WIDE EVENT STATISTICS
    print("\n📊 1. Exporting Sector-Wide Event Statistics...")
    event_stats_df.to_csv(f'{OUTPUT_DIR}/01_sector_event_statistics.csv', index=False)
    print(f"   ✓ Saved: {OUTPUT_DIR}/01_sector_event_statistics.csv")
    
    # 2. PER-COMPANY EVENT STATISTICS
    print("\n📊 2. Exporting Per-Company Event Statistics...")
    company_stats_df.to_csv(f'{OUTPUT_DIR}/02_company_event_statistics.csv', index=False)
    print(f"   ✓ Saved: {OUTPUT_DIR}/02_company_event_statistics.csv")
    
    # 3. AI ERA PERFORMANCE RANKING
    print("\n📊 3. Exporting AI Era Performance Ranking...")
    ai_era_df.to_csv(f'{OUTPUT_DIR}/03_ai_era_performance_ranking.csv', index=False)
    print(f"   ✓ Saved: {OUTPUT_DIR}/03_ai_era_performance_ranking.csv")
    
    # 4. FLOURISH LINE CHART RACE - PER EVENT (Normalized Prices)
    print("\n🏁 4. Exporting Flourish Line Chart Race Data (per event)...")
    
    for event_name, event_info in INNOVATION_EVENTS.items():
        windows = all_event_windows.get(event_name, {})
        if len(windows) < 5:
            continue
        
        # Create wide format for Flourish
        flourish_data = {}
        days = list(range(-30, 31))
        
        for ticker, window_data in windows.items():
            for _, row in window_data.iterrows():
                day = int(row['t'])
                if ticker not in flourish_data:
                    flourish_data[ticker] = {}
                flourish_data[ticker][day] = round(row['Normalized_Price'], 2)
        
        # Create DataFrame
        flourish_df = pd.DataFrame(index=list(flourish_data.keys()), 
                                    columns=['Label'] + [f'Day {d}' for d in days])
        
        for ticker, day_values in flourish_data.items():
            flourish_df.loc[ticker, 'Label'] = ticker
            for day in days:
                flourish_df.loc[ticker, f'Day {day}'] = day_values.get(day, None)
        
        # Clean filename
        clean_name = event_name.replace(' ', '_').replace('/', '_').lower()
        flourish_file = f'{OUTPUT_DIR}/04_flourish_race_{clean_name}.csv'
        flourish_df.to_csv(flourish_file, index=False)
        print(f"   ✓ Saved: {flourish_file}")
    
    # 5. COMBINED FLOURISH LINE RACE - CHATGPT EVENT
    print("\n🏁 5. Exporting Combined Flourish Line Chart Race...")
    
    chatgpt_windows = all_event_windows.get('ChatGPT Launch', {})
    if chatgpt_windows:
        flourish_combined = {}
        days = list(range(-30, 31))
        
        for ticker, window_data in chatgpt_windows.items():
            for _, row in window_data.iterrows():
                day = int(row['t'])
                if ticker not in flourish_combined:
                    flourish_combined[ticker] = {}
                flourish_combined[ticker][day] = round(row['Normalized_Price'], 2)
        
        flourish_main = pd.DataFrame(index=list(flourish_combined.keys()), 
                                      columns=['Label', 'Sector'] + [f'Day {d}' for d in days])
        
        for ticker, day_values in flourish_combined.items():
            sector = companies_df[companies_df['Ticker'] == ticker]['Sector'].values
            flourish_main.loc[ticker, 'Label'] = ticker
            flourish_main.loc[ticker, 'Sector'] = sector[0] if len(sector) > 0 else 'Unknown'
            for day in days:
                flourish_main.loc[ticker, f'Day {day}'] = day_values.get(day, None)
        
        flourish_main.to_csv(f'{OUTPUT_DIR}/05_flourish_race_chatgpt_all_companies.csv', index=False)
        print(f"   ✓ Saved: {OUTPUT_DIR}/05_flourish_race_chatgpt_all_companies.csv")
    
    # 6. LONG FORMAT FOR PLOTLY ANIMATIONS
    print("\n📈 6. Exporting Long Format for Plotly Animations...")
    
    plotly_long = []
    
    for event_name, event_info in INNOVATION_EVENTS.items():
        windows = all_event_windows.get(event_name, {})
        
        for ticker, window_data in windows.items():
            company_name = companies_df[companies_df['Ticker'] == ticker]['Company_Name'].values
            sector = companies_df[companies_df['Ticker'] == ticker]['Sector'].values
            
            for _, row in window_data.iterrows():
                plotly_long.append({
                    'Event': event_name,
                    'Event_Date': event_info['date'],
                    'Domain': event_info['domain'],
                    'Ticker': ticker,
                    'Company_Name': company_name[0] if len(company_name) > 0 else ticker,
                    'Sector': sector[0] if len(sector) > 0 else 'Unknown',
                    'Day_Relative': int(row['t']),
                    'Date': row['Date'].strftime('%Y-%m-%d'),
                    'Close_Price': row['Close'],
                    'Daily_Return_Pct': row['Return'] if pd.notna(row['Return']) else 0,
                    'Cumulative_Return_Pct': row['Cumulative_Return'],
                    'Normalized_Price': row['Normalized_Price'],
                    'Is_Primary_Beneficiary': ticker in event_info['primary_beneficiaries']
                })
    
    plotly_long_df = pd.DataFrame(plotly_long)
    plotly_long_df.to_csv(f'{OUTPUT_DIR}/06_plotly_animation_data.csv', index=False)
    print(f"   ✓ Saved: {OUTPUT_DIR}/06_plotly_animation_data.csv")
    
    # 7. EVENTS METADATA
    print("\n📋 7. Exporting Events Metadata...")
    
    events_meta = []
    for event_name, event_info in INNOVATION_EVENTS.items():
        events_meta.append({
            'Event': event_name,
            'Date': event_info['date'],
            'Year': event_info['date'][:4],
            'Domain': event_info['domain'],
            'Event_Type': event_info['event_type'],
            'Description': event_info['description'],
            'Source_URL': event_info['source'],
            'Primary_Beneficiaries': ', '.join(event_info['primary_beneficiaries']),
            'Icon': event_info['icon']
        })
    
    events_meta_df = pd.DataFrame(events_meta)
    events_meta_df.to_csv(f'{OUTPUT_DIR}/07_events_metadata.csv', index=False)
    print(f"   ✓ Saved: {OUTPUT_DIR}/07_events_metadata.csv")
    
    # 8. AI ERA MONTHLY DATA FOR TIME SERIES RACE
    print("\n📅 8. Exporting AI Era Monthly Data...")
    
    ai_era_monthly = []
    
    for ticker, df in all_stock_data.items():
        era_data = df[df['Date'] >= ai_era_start_dt].copy()
        if len(era_data) == 0:
            continue
        
        # Resample to monthly (last trading day of month)
        era_data = era_data.set_index('Date')
        monthly = era_data.resample('M').last().reset_index()
        
        # Normalize to start = 100
        start_price = era_data['Close'].iloc[0]
        
        for _, row in monthly.iterrows():
            ai_era_monthly.append({
                'Ticker': ticker,
                'Date': row['Date'].strftime('%Y-%m'),
                'Close': row['Close'],
                'Normalized_Price': (row['Close'] / start_price) * 100
            })
    
    ai_era_monthly_df = pd.DataFrame(ai_era_monthly)
    
    # Pivot for Flourish bar chart race
    ai_era_pivot = ai_era_monthly_df.pivot(index='Ticker', columns='Date', values='Normalized_Price')
    ai_era_pivot = ai_era_pivot.reset_index()
    ai_era_pivot = ai_era_pivot.rename(columns={'Ticker': 'Label'})
    
    ai_era_pivot.to_csv(f'{OUTPUT_DIR}/08_flourish_bar_race_ai_era.csv', index=False)
    print(f"   ✓ Saved: {OUTPUT_DIR}/08_flourish_bar_race_ai_era.csv")
    
    # =========================================================================
    # SUMMARY
    # =========================================================================
    print("\n" + "=" * 80)
    print("✅ ALL EXPORTS COMPLETE!")
    print("=" * 80)
    print(f"\n📁 Output Directory: {OUTPUT_DIR}/")
    print("\nFiles created:")
    print("  1. 01_sector_event_statistics.csv        - Sector-wide stats per event")
    print("  2. 02_company_event_statistics.csv       - Per-company stats per event")
    print("  3. 03_ai_era_performance_ranking.csv     - AI era total returns ranking")
    print("  4. 04_flourish_race_[event].csv          - Per-event line chart race data")
    print("  5. 05_flourish_race_chatgpt_all.csv      - ChatGPT event with all companies")
    print("  6. 06_plotly_animation_data.csv          - Long format for Plotly animations")
    print("  7. 07_events_metadata.csv                - Event details and sources")
    print("  8. 08_flourish_bar_race_ai_era.csv       - Monthly bar chart race (AI era)")
    
    print("\n" + "=" * 80)
    print("🎨 RECOMMENDED VISUALIZATIONS:")
    print("=" * 80)
    print("""
FLOURISH:
  • Line Chart Race (04/05): Compare companies during events
  • Bar Chart Race (08): AI era monthly performance race
  • Story template: Use events metadata for annotations

PLOTLY:
  • Animated scatter (06): Day-by-day animation per event
  • Grouped bar charts (01/02): Event impact comparison
  • Heatmap: Cross-company correlation during events
""")
    print("=" * 80)


if __name__ == '__main__':
    main()
