"""
Generate Flourish-Ready Data for Healthcare Sector Event Analysis
=================================================================

This script generates CSV files in long format compatible with Flourish
Line Charts, Bar Charts, and Pie Charts for analyzing how the top 25
healthcare companies responded to major healthcare/medical events.

Events Analyzed (8 History-Changing Healthcare Events):
1. COVID-19 Pandemic Declaration (2020-03-11) - WHO declares pandemic
2. Pfizer-BioNTech Vaccine Approval (2020-12-11) - First COVID vaccine FDA approval
3. Moderna Vaccine Approval (2020-12-18) - Second mRNA vaccine FDA approval
4. J&J Vaccine Pause (2021-04-13) - Blood clot concerns pause J&J vaccine
5. Pfizer COVID Pill Approval (2021-12-22) - Paxlovid antiviral approval
6. Inflation Reduction Act (2022-08-16) - Medicare drug price negotiation
7. Novo Nordisk Wegovy Obesity Approval (2021-06-04) - GLP-1 for obesity
8. First CRISPR Therapy Approval (2023-12-08) - Casgevy for sickle cell

AI ERA Section Events (AI Impact on Healthcare):
- ChatGPT Launch (2022-11-30) - AI revolution begins
- GPT-4 Release (2023-03-14) - Multimodal AI capabilities
- AlphaFold Protein Structure (2020-11-30) - DeepMind protein folding breakthrough

Output Directory: data/healthcare_sector_exports/flourish_long_format/

Usage:
    python src/scripts/healthcare/generate_healthcare_flourish_data.py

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

# Fix encoding for Windows
if sys.platform == 'win32':
    sys.stdout.reconfigure(encoding='utf-8')

# =============================================================================
# CONFIGURATION
# =============================================================================
OUTPUT_DIR = 'data/healthcare_sector_exports/flourish_long_format'
COMPANIES_FILE = 'data/healthcare_sector_exports/01_top25_healthcare_companies.csv'
START_DATE = '2019-01-01'  # Before COVID for full pandemic analysis
WINDOW_DAYS = 30

# =============================================================================
# HEALTHCARE EVENTS DEFINITION (8 History-Changing Events)
# =============================================================================
HEALTHCARE_EVENTS = {
    'COVID-19 Pandemic Declaration': {
        'date': '2020-03-11',
        'description': 'WHO officially declares COVID-19 a global pandemic, triggering unprecedented healthcare crisis.',
        'source': 'https://www.who.int/director-general/speeches/detail/who-director-general-s-opening-remarks-at-the-media-briefing-on-covid-19---11-march-2020',
        'domain': 'Public Health Crisis',
        'event_type': 'Regulatory/Policy',
        'primary_beneficiaries': ['MRNA', 'PFE', 'JNJ', 'GILD', 'REGN'],
        'icon': '🦠'
    },
    'Pfizer-BioNTech Vaccine FDA Approval': {
        'date': '2020-12-11',
        'description': 'FDA grants Emergency Use Authorization to Pfizer-BioNTech COVID-19 vaccine (Comirnaty), first mRNA vaccine approved.',
        'source': 'https://www.fda.gov/news-events/press-announcements/fda-takes-key-action-fight-against-covid-19-issuing-emergency-use-authorization-first-covid-19',
        'domain': 'Vaccine Development',
        'event_type': 'FDA Approval',
        'primary_beneficiaries': ['PFE', 'BNTX', 'MRNA', 'JNJ'],
        'icon': '💉'
    },
    'Moderna Vaccine FDA Approval': {
        'date': '2020-12-18',
        'description': 'FDA grants Emergency Use Authorization to Moderna COVID-19 vaccine, second mRNA vaccine approved.',
        'source': 'https://www.fda.gov/news-events/press-announcements/fda-takes-additional-action-fight-against-covid-19-issuing-emergency-use-authorization-second-covid',
        'domain': 'Vaccine Development',
        'event_type': 'FDA Approval',
        'primary_beneficiaries': ['MRNA', 'PFE', 'BNTX'],
        'icon': '💉'
    },
    'J&J Vaccine Pause Blood Clots': {
        'date': '2021-04-13',
        'description': 'CDC and FDA recommend pausing J&J COVID vaccine due to rare blood clot concerns.',
        'source': 'https://www.fda.gov/news-events/press-announcements/joint-cdc-and-fda-statement-johnson-johnson-covid-19-vaccine',
        'domain': 'Vaccine Safety',
        'event_type': 'Safety Concern',
        'primary_beneficiaries': ['MRNA', 'PFE', 'BNTX'],
        'icon': '⚠️'
    },
    'Wegovy GLP-1 Obesity Approval': {
        'date': '2021-06-04',
        'description': 'FDA approves Novo Nordisk Wegovy (semaglutide) for chronic weight management, sparking GLP-1 revolution.',
        'source': 'https://www.fda.gov/news-events/press-announcements/fda-approves-new-drug-treatment-chronic-weight-management-first-2014',
        'domain': 'Obesity Treatment',
        'event_type': 'FDA Approval',
        'primary_beneficiaries': ['NVO', 'LLY', 'AMGN'],
        'icon': '⚖️'
    },
    'Paxlovid COVID Antiviral Approval': {
        'date': '2021-12-22',
        'description': 'FDA grants EUA to Pfizer Paxlovid, first oral antiviral for COVID-19 treatment.',
        'source': 'https://www.fda.gov/news-events/press-announcements/coronavirus-covid-19-update-fda-authorizes-first-oral-antiviral-treatment-covid-19',
        'domain': 'Antiviral Treatment',
        'event_type': 'FDA Approval',
        'primary_beneficiaries': ['PFE', 'MRK', 'GILD'],
        'icon': '💊'
    },
    'Inflation Reduction Act Drug Pricing': {
        'date': '2022-08-16',
        'description': 'Biden signs IRA allowing Medicare to negotiate drug prices, historic change for pharma industry.',
        'source': 'https://www.whitehouse.gov/briefing-room/statements-releases/2022/08/16/fact-sheet-the-inflation-reduction-act-supports-workers-and-families/',
        'domain': 'Healthcare Policy',
        'event_type': 'Legislation',
        'primary_beneficiaries': ['UNH', 'CVS', 'CI', 'HUM'],
        'icon': '📜'
    },
    'First CRISPR Therapy FDA Approval': {
        'date': '2023-12-08',
        'description': 'FDA approves Casgevy (exagamglogene autotemcel), first CRISPR gene-editing therapy for sickle cell disease.',
        'source': 'https://www.fda.gov/news-events/press-announcements/fda-approves-first-gene-therapies-treat-patients-sickle-cell-disease',
        'domain': 'Gene Therapy',
        'event_type': 'FDA Approval',
        'primary_beneficiaries': ['CRSP', 'VRTX', 'EDIT', 'NTLA'],
        'icon': '🧬'
    }
}

# =============================================================================
# AI ERA EVENTS (Impact on Healthcare Sector)
# =============================================================================
AI_ERA_EVENTS = {
    'AlphaFold Protein Structure Breakthrough': {
        'date': '2020-11-30',
        'description': 'DeepMind AlphaFold solves 50-year protein folding problem, revolutionizing drug discovery.',
        'source': 'https://www.nature.com/articles/s41586-021-03819-2',
        'domain': 'AI Drug Discovery',
        'event_type': 'Scientific Breakthrough',
        'primary_beneficiaries': ['RXRX', 'ILMN', 'TMO', 'DHR'],
        'icon': '🔬'
    },
    'ChatGPT Launch': {
        'date': '2022-11-30',
        'description': 'OpenAI launches ChatGPT, accelerating AI adoption in healthcare research and clinical applications.',
        'source': 'https://openai.com/blog/chatgpt',
        'domain': 'Generative AI',
        'event_type': 'Product Launch',
        'primary_beneficiaries': ['VEEV', 'IQV', 'TMO', 'A'],
        'icon': '🤖'
    },
    'GPT-4 Multimodal AI Release': {
        'date': '2023-03-14',
        'description': 'OpenAI releases GPT-4 with medical image analysis capabilities, advancing AI diagnostics potential.',
        'source': 'https://openai.com/research/gpt-4',
        'domain': 'Medical AI',
        'event_type': 'Model Release',
        'primary_beneficiaries': ['VEEV', 'DOCS', 'TDOC', 'IQV'],
        'icon': '🧠'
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
    print("GENERATING FLOURISH DATA - HEALTHCARE SECTOR EVENT ANALYSIS")
    print("=" * 80)
    
    # Create output directory
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    
    # =========================================================================
    # STEP 1: Load companies
    # =========================================================================
    print("\n📋 Loading healthcare companies...")
    
    if not os.path.exists(COMPANIES_FILE):
        print(f"❌ Companies file not found: {COMPANIES_FILE}")
        print("   Run generate_healthcare_companies.py first")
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
    
    # Combine all events
    ALL_EVENTS = {**HEALTHCARE_EVENTS, **AI_ERA_EVENTS}
    
    # =========================================================================
    # STEP 3: Extract event windows
    # =========================================================================
    print("\n📊 Extracting event windows...")
    
    all_event_windows = {}
    
    for event_name, event_info in ALL_EVENTS.items():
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
    
    for event_name, event_info in ALL_EVENTS.items():
        windows = all_event_windows.get(event_name, {})
        is_ai_event = event_name in AI_ERA_EVENTS
        
        for ticker, window_data in windows.items():
            company_row = companies_df[companies_df['Ticker'] == ticker]
            company_name = company_row['Company_Name'].values[0] if len(company_row) > 0 else ticker
            industry = company_row['Industry'].values[0] if len(company_row) > 0 else 'Unknown'
            
            for _, row in window_data.iterrows():
                all_events_long_data.append({
                    'Event': event_name,
                    'Event_Date': event_info['date'],
                    'Domain': event_info['domain'],
                    'Event_Category': 'AI Era' if is_ai_event else 'Healthcare',
                    'Day_Relative': int(row['t']),
                    'Date': row['Date'].strftime('%Y-%m-%d'),
                    'Ticker': ticker,
                    'Company_Name': company_name,
                    'Industry': industry,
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
    
    # 2. Healthcare events only
    healthcare_only_df = all_events_long_df[all_events_long_df['Event_Category'] == 'Healthcare']
    healthcare_file = f'{OUTPUT_DIR}/02_healthcare_events_only.csv'
    healthcare_only_df.to_csv(healthcare_file, index=False)
    print(f"   ✓ {healthcare_file}")
    
    # 3. AI era events only
    ai_era_df = all_events_long_df[all_events_long_df['Event_Category'] == 'AI Era']
    ai_era_file = f'{OUTPUT_DIR}/03_ai_era_events_healthcare.csv'
    ai_era_df.to_csv(ai_era_file, index=False)
    print(f"   ✓ {ai_era_file}")
    
    # 4. Per-event files
    for event_name in ALL_EVENTS.keys():
        event_data = all_events_long_df[all_events_long_df['Event'] == event_name].copy()
        clean_name = event_name.replace(' ', '_').replace('/', '_').replace('-', '_').replace('&', 'and').lower()
        event_file = f'{OUTPUT_DIR}/04_{clean_name}_long.csv'
        event_data.to_csv(event_file, index=False)
        print(f"   ✓ {event_file}")
    
    # 5. 30-day summary for Bar/Pie charts
    summary_data = []
    for event_name, event_info in ALL_EVENTS.items():
        event_data = all_events_long_df[all_events_long_df['Event'] == event_name]
        is_ai_event = event_name in AI_ERA_EVENTS
        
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
                'Event_Category': 'AI Era' if is_ai_event else 'Healthcare',
                'Ticker': ticker,
                'Company_Name': final_row['Company_Name'],
                'Industry': final_row['Industry'],
                'Event_Day_Return_Pct': event_day_return,
                '30_Day_Cumulative_Return_Pct': final_row['Cumulative_Return_Pct'],
                'Is_Primary_Beneficiary': final_row['Is_Primary_Beneficiary']
            })
    
    summary_df = pd.DataFrame(summary_data)
    summary_file = f'{OUTPUT_DIR}/05_30day_summary_bar_pie.csv'
    summary_df.to_csv(summary_file, index=False)
    print(f"   ✓ {summary_file}")
    
    # 6. Industry aggregated for Pie charts
    industry_summary = summary_df.groupby(['Event', 'Event_Date', 'Domain', 'Industry']).agg({
        '30_Day_Cumulative_Return_Pct': 'mean',
        'Event_Day_Return_Pct': 'mean',
        'Ticker': 'count'
    }).reset_index()
    industry_summary = industry_summary.rename(columns={'Ticker': 'Company_Count'})
    industry_file = f'{OUTPUT_DIR}/06_industry_aggregated_pie.csv'
    industry_summary.to_csv(industry_file, index=False)
    print(f"   ✓ {industry_file}")
    
    # 7. Event comparison
    event_comparison = summary_df.groupby(['Event', 'Event_Date', 'Domain', 'Event_Category']).agg({
        '30_Day_Cumulative_Return_Pct': ['mean', 'median', 'std', 'min', 'max'],
        'Event_Day_Return_Pct': 'mean',
        'Ticker': 'count'
    }).reset_index()
    event_comparison.columns = [
        'Event', 'Event_Date', 'Domain', 'Event_Category',
        'Avg_30d_Return', 'Median_30d_Return', 'Std_30d_Return',
        'Min_30d_Return', 'Max_30d_Return',
        'Avg_Event_Day_Return', 'Company_Count'
    ]
    event_comparison_file = f'{OUTPUT_DIR}/07_event_comparison.csv'
    event_comparison.to_csv(event_comparison_file, index=False)
    print(f"   ✓ {event_comparison_file}")
    
    # 8. Events metadata
    events_meta = []
    for event_name, event_info in ALL_EVENTS.items():
        is_ai_event = event_name in AI_ERA_EVENTS
        events_meta.append({
            'Event': event_name,
            'Date': event_info['date'],
            'Domain': event_info['domain'],
            'Event_Type': event_info['event_type'],
            'Event_Category': 'AI Era' if is_ai_event else 'Healthcare',
            'Description': event_info['description'],
            'Source_URL': event_info['source'],
            'Primary_Beneficiaries': ', '.join(event_info['primary_beneficiaries']),
            'Icon': event_info['icon']
        })
    events_meta_df = pd.DataFrame(events_meta)
    meta_file = f'{OUTPUT_DIR}/08_events_metadata.csv'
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
    print("  2. 02_healthcare_events_only.csv        - Healthcare events (Line Charts)")
    print("  3. 03_ai_era_events_healthcare.csv      - AI impact on healthcare (Line)")
    print("  4. 04_[event_name]_long.csv             - Per-event files (Line Charts)")
    print("  5. 05_30day_summary_bar_pie.csv         - 30-day returns (Bar/Pie)")
    print("  6. 06_industry_aggregated_pie.csv       - Industry averages (Pie)")
    print("  7. 07_event_comparison.csv              - Event comparison (Bar)")
    print("  8. 08_events_metadata.csv               - Event details")
    
    print("\n" + "=" * 80)
    print("📋 HEALTHCARE EVENTS ANALYZED:")
    print("=" * 80)
    for event_name, event_info in HEALTHCARE_EVENTS.items():
        print(f"  {event_info['icon']} {event_name} ({event_info['date']})")
    
    print("\n" + "=" * 80)
    print("🤖 AI ERA EVENTS (Healthcare Impact):")
    print("=" * 80)
    for event_name, event_info in AI_ERA_EVENTS.items():
        print(f"  {event_info['icon']} {event_name} ({event_info['date']})")
    
    print("\n" + "=" * 80)
    print("📋 FLOURISH USAGE GUIDE:")
    print("=" * 80)
    print("""
LINE CHART (Time Series):
  File: 01_all_events_all_companies_long.csv or 04_[event]_long.csv
  X-axis: Day_Relative
  Y-axis: Cumulative_Return_Pct
  Color: Ticker or Industry
  Filter: Event (if using master file)

BAR CHART (Company Comparison):
  File: 05_30day_summary_bar_pie.csv
  Category: Ticker or Company_Name
  Value: 30_Day_Cumulative_Return_Pct
  Color: Industry or Is_Primary_Beneficiary
  Filter: Event

PIE CHART (Industry Distribution):
  File: 06_industry_aggregated_pie.csv
  Category: Industry
  Value: 30_Day_Cumulative_Return_Pct (or Company_Count)
  Filter: Event

BAR CHART (Event Comparison):
  File: 07_event_comparison.csv
  Category: Event
  Value: Avg_30d_Return
  Color: Event_Category (Healthcare vs AI Era)

AI ERA ANALYSIS:
  File: 03_ai_era_events_healthcare.csv
  Compare healthcare companies' response to AI events
  Identify which healthcare subsectors benefit most from AI
""")
    print("=" * 80)


if __name__ == '__main__':
    main()

