"""
Generate Flourish-Ready Data for HEALTHCARE PRIMARY BENEFICIARIES Only
======================================================================

This script generates CSV files focusing ONLY on the primary beneficiaries
from each healthcare event - the companies expected to benefit most.

Primary Beneficiaries by Event:
Healthcare Events:
- COVID-19 Pandemic Declaration: MRNA, PFE, JNJ, GILD, REGN
- Pfizer-BioNTech Vaccine Approval: PFE, BNTX, MRNA, JNJ
- Moderna Vaccine Approval: MRNA, PFE, BNTX
- J&J Vaccine Pause: MRNA, PFE, BNTX
- Wegovy GLP-1 Obesity Approval: NVO, LLY, AMGN
- Paxlovid COVID Antiviral Approval: PFE, MRK, GILD
- Inflation Reduction Act: UNH, CVS, CI, HUM
- First CRISPR Therapy Approval: CRSP, VRTX, EDIT, NTLA

AI Era Events:
- AlphaFold Protein Breakthrough: RXRX, ILMN, TMO, DHR
- ChatGPT Launch: VEEV, IQV, TMO, A
- GPT-4 Release: VEEV, DOCS, TDOC, IQV

Output Directory: data/healthcare_sector_exports/primary_beneficiaries/

Usage:
    python src/scripts/healthcare/generate_healthcare_beneficiaries_data.py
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
OUTPUT_DIR = 'data/healthcare_sector_exports/primary_beneficiaries'
COMPANIES_FILE = 'data/healthcare_sector_exports/01_top25_healthcare_companies.csv'
START_DATE = '2019-01-01'
WINDOW_DAYS = 30

# =============================================================================
# HEALTHCARE EVENTS WITH PRIMARY BENEFICIARIES
# =============================================================================
HEALTHCARE_EVENTS = {
    'COVID-19 Pandemic Declaration': {
        'date': '2020-03-11',
        'domain': 'Public Health Crisis',
        'primary_beneficiaries': ['MRNA', 'PFE', 'JNJ', 'GILD', 'REGN'],
        'icon': '🦠'
    },
    'Pfizer-BioNTech Vaccine FDA Approval': {
        'date': '2020-12-11',
        'domain': 'Vaccine Development',
        'primary_beneficiaries': ['PFE', 'BNTX', 'MRNA', 'JNJ'],
        'icon': '💉'
    },
    'Moderna Vaccine FDA Approval': {
        'date': '2020-12-18',
        'domain': 'Vaccine Development',
        'primary_beneficiaries': ['MRNA', 'PFE', 'BNTX'],
        'icon': '💉'
    },
    'J&J Vaccine Pause Blood Clots': {
        'date': '2021-04-13',
        'domain': 'Vaccine Safety',
        'primary_beneficiaries': ['MRNA', 'PFE', 'BNTX'],
        'icon': '⚠️'
    },
    'Wegovy GLP-1 Obesity Approval': {
        'date': '2021-06-04',
        'domain': 'Obesity Treatment',
        'primary_beneficiaries': ['NVO', 'LLY', 'AMGN'],
        'icon': '⚖️'
    },
    'Paxlovid COVID Antiviral Approval': {
        'date': '2021-12-22',
        'domain': 'Antiviral Treatment',
        'primary_beneficiaries': ['PFE', 'MRK', 'GILD'],
        'icon': '💊'
    },
    'Inflation Reduction Act Drug Pricing': {
        'date': '2022-08-16',
        'domain': 'Healthcare Policy',
        'primary_beneficiaries': ['UNH', 'CVS', 'CI', 'HUM'],
        'icon': '📜'
    },
    'First CRISPR Therapy FDA Approval': {
        'date': '2023-12-08',
        'domain': 'Gene Therapy',
        'primary_beneficiaries': ['CRSP', 'VRTX', 'EDIT', 'NTLA'],
        'icon': '🧬'
    }
}

AI_ERA_EVENTS = {
    'AlphaFold Protein Structure Breakthrough': {
        'date': '2020-11-30',
        'domain': 'AI Drug Discovery',
        'primary_beneficiaries': ['RXRX', 'ILMN', 'TMO', 'DHR'],
        'icon': '🔬'
    },
    'ChatGPT Launch': {
        'date': '2022-11-30',
        'domain': 'Generative AI',
        'primary_beneficiaries': ['VEEV', 'IQV', 'TMO', 'A'],
        'icon': '🤖'
    },
    'GPT-4 Multimodal AI Release': {
        'date': '2023-03-14',
        'domain': 'Medical AI',
        'primary_beneficiaries': ['VEEV', 'DOCS', 'TDOC', 'IQV'],
        'icon': '🧠'
    }
}

ALL_EVENTS = {**HEALTHCARE_EVENTS, **AI_ERA_EVENTS}

# Get all unique primary beneficiaries
ALL_PRIMARY_BENEFICIARIES = list(set(
    ticker 
    for event_info in ALL_EVENTS.values() 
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


def get_company_info(ticker: str) -> dict:
    """Fetch company information from Yahoo Finance."""
    try:
        stock = yf.Ticker(ticker)
        info = stock.info
        return {
            'Ticker': ticker,
            'Company_Name': info.get('shortName', info.get('longName', ticker)),
            'Industry': info.get('industry', 'Healthcare')
        }
    except Exception:
        return {
            'Ticker': ticker,
            'Company_Name': ticker,
            'Industry': 'Healthcare'
        }


def main():
    """Main function to generate primary beneficiaries CSV files."""
    
    print("=" * 80)
    print("GENERATING FLOURISH DATA - HEALTHCARE PRIMARY BENEFICIARIES ONLY")
    print("=" * 80)
    
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    
    # Load company info from file if available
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
    company_info = {}
    
    with ThreadPoolExecutor(max_workers=10) as executor:
        # Fetch stock data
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
    
    # Get company info for beneficiaries not in companies file
    print("\n📋 Fetching company info for beneficiaries...")
    for ticker in ALL_PRIMARY_BENEFICIARIES:
        if len(companies_df) > 0 and ticker in companies_df['Ticker'].values:
            row = companies_df[companies_df['Ticker'] == ticker].iloc[0]
            company_info[ticker] = {
                'Company_Name': row['Company_Name'],
                'Industry': row['Industry']
            }
        else:
            info = get_company_info(ticker)
            company_info[ticker] = {
                'Company_Name': info['Company_Name'],
                'Industry': info['Industry']
            }
            print(f"   ✓ {ticker}: {info['Company_Name']}")
    
    # Extract event windows and create data
    print("\n📊 Processing events...")
    
    all_data = []
    
    for event_name, event_info in ALL_EVENTS.items():
        is_ai_event = event_name in AI_ERA_EVENTS
        print(f"\n   {event_info['icon']} {event_name}")
        primary_tickers = event_info['primary_beneficiaries']
        
        for ticker in primary_tickers:
            if ticker not in all_stock_data:
                continue
            
            df = all_stock_data[ticker]
            window = extract_event_window(df, event_info['date'], WINDOW_DAYS)
            
            if window is None:
                continue
            
            ticker_info = company_info.get(ticker, {'Company_Name': ticker, 'Industry': 'Healthcare'})
            
            for _, row in window.iterrows():
                all_data.append({
                    'Event': event_name,
                    'Event_Date': event_info['date'],
                    'Domain': event_info['domain'],
                    'Event_Category': 'AI Era' if is_ai_event else 'Healthcare',
                    'Day_Relative': int(row['t']),
                    'Date': row['Date'].strftime('%Y-%m-%d'),
                    'Ticker': ticker,
                    'Company_Name': ticker_info['Company_Name'],
                    'Industry': ticker_info['Industry'],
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
    
    # 2. Healthcare events beneficiaries only
    healthcare_df = all_df[all_df['Event_Category'] == 'Healthcare']
    healthcare_file = f'{OUTPUT_DIR}/02_healthcare_beneficiaries_long.csv'
    healthcare_df.to_csv(healthcare_file, index=False)
    print(f"   ✓ {healthcare_file}")
    
    # 3. AI era events beneficiaries only
    ai_df = all_df[all_df['Event_Category'] == 'AI Era']
    ai_file = f'{OUTPUT_DIR}/03_ai_era_beneficiaries_long.csv'
    ai_df.to_csv(ai_file, index=False)
    print(f"   ✓ {ai_file}")
    
    # 4. Per-event files (primary beneficiaries only)
    for event_name, event_info in ALL_EVENTS.items():
        event_data = all_df[all_df['Event'] == event_name].copy()
        clean_name = event_name.replace(' ', '_').replace('/', '_').replace('-', '_').replace('&', 'and').lower()
        event_file = f'{OUTPUT_DIR}/04_{clean_name}_beneficiaries.csv'
        event_data.to_csv(event_file, index=False)
        print(f"   ✓ {event_file}")
    
    # 5. 30-day summary for Bar/Pie charts
    summary_data = []
    for event_name, event_info in ALL_EVENTS.items():
        event_data = all_df[all_df['Event'] == event_name]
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
                '30_Day_Cumulative_Return_Pct': final_row['Cumulative_Return_Pct']
            })
    
    summary_df = pd.DataFrame(summary_data)
    summary_file = f'{OUTPUT_DIR}/05_beneficiaries_30day_summary.csv'
    summary_df.to_csv(summary_file, index=False)
    print(f"   ✓ {summary_file}")
    
    # 6. Company performance across all events (pivot)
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
    cols = ['Ticker', 'Company_Name'] + [e for e in ALL_EVENTS.keys() if e in company_pivot.columns]
    company_pivot = company_pivot[[c for c in cols if c in company_pivot.columns]]
    
    pivot_file = f'{OUTPUT_DIR}/06_beneficiaries_by_event_pivot.csv'
    company_pivot.to_csv(pivot_file, index=False)
    print(f"   ✓ {pivot_file}")
    
    # 7. COVID vaccine comparison (Pfizer vs Moderna vs BioNTech)
    covid_vaccine_tickers = ['PFE', 'MRNA', 'BNTX', 'JNJ']
    covid_events = ['Pfizer-BioNTech Vaccine FDA Approval', 'Moderna Vaccine FDA Approval', 
                    'J&J Vaccine Pause Blood Clots', 'Paxlovid COVID Antiviral Approval']
    covid_data = all_df[(all_df['Ticker'].isin(covid_vaccine_tickers)) & (all_df['Event'].isin(covid_events))]
    covid_file = f'{OUTPUT_DIR}/07_covid_vaccine_comparison.csv'
    covid_data.to_csv(covid_file, index=False)
    print(f"   ✓ {covid_file}")
    
    # 8. GLP-1/Obesity comparison
    glp1_tickers = ['NVO', 'LLY', 'AMGN']
    glp1_data = all_df[(all_df['Ticker'].isin(glp1_tickers)) & (all_df['Event'] == 'Wegovy GLP-1 Obesity Approval')]
    glp1_file = f'{OUTPUT_DIR}/08_glp1_obesity_comparison.csv'
    glp1_data.to_csv(glp1_file, index=False)
    print(f"   ✓ {glp1_file}")
    
    # 9. CRISPR comparison
    crispr_tickers = ['CRSP', 'VRTX', 'EDIT', 'NTLA']
    crispr_data = all_df[(all_df['Ticker'].isin(crispr_tickers)) & (all_df['Event'] == 'First CRISPR Therapy FDA Approval')]
    crispr_file = f'{OUTPUT_DIR}/09_crispr_therapy_comparison.csv'
    crispr_data.to_csv(crispr_file, index=False)
    print(f"   ✓ {crispr_file}")
    
    # 10. Primary beneficiaries list with event count
    beneficiary_counts = []
    for ticker in ALL_PRIMARY_BENEFICIARIES:
        events_as_beneficiary = [
            event_name for event_name, info in ALL_EVENTS.items()
            if ticker in info['primary_beneficiaries']
        ]
        ticker_info = company_info.get(ticker, {'Company_Name': ticker, 'Industry': 'Healthcare'})
        
        beneficiary_counts.append({
            'Ticker': ticker,
            'Company_Name': ticker_info['Company_Name'],
            'Industry': ticker_info['Industry'],
            'Events_As_Beneficiary': len(events_as_beneficiary),
            'Healthcare_Events': len([e for e in events_as_beneficiary if e in HEALTHCARE_EVENTS]),
            'AI_Era_Events': len([e for e in events_as_beneficiary if e in AI_ERA_EVENTS]),
            'Events_List': ', '.join(events_as_beneficiary)
        })
    
    beneficiary_df = pd.DataFrame(beneficiary_counts).sort_values('Events_As_Beneficiary', ascending=False)
    beneficiary_file = f'{OUTPUT_DIR}/10_beneficiary_event_counts.csv'
    beneficiary_df.to_csv(beneficiary_file, index=False)
    print(f"   ✓ {beneficiary_file}")
    
    # ==========================================================================
    # SUMMARY
    # ==========================================================================
    print("\n" + "=" * 80)
    print("✅ HEALTHCARE PRIMARY BENEFICIARIES EXPORTS COMPLETE!")
    print("=" * 80)
    print(f"\n📁 Output Directory: {OUTPUT_DIR}/")
    print("\nFiles created:")
    print("  1.  01_all_primary_beneficiaries_long.csv    - All beneficiaries, all events (Line)")
    print("  2.  02_healthcare_beneficiaries_long.csv     - Healthcare events only (Line)")
    print("  3.  03_ai_era_beneficiaries_long.csv         - AI era events only (Line)")
    print("  4.  04_[event]_beneficiaries.csv             - Per-event beneficiaries (Line)")
    print("  5.  05_beneficiaries_30day_summary.csv       - 30-day returns (Bar/Pie)")
    print("  6.  06_beneficiaries_by_event_pivot.csv      - Company × Event matrix")
    print("  7.  07_covid_vaccine_comparison.csv          - COVID vaccine makers comparison")
    print("  8.  08_glp1_obesity_comparison.csv           - GLP-1/Obesity drug makers")
    print("  9.  09_crispr_therapy_comparison.csv         - CRISPR gene therapy players")
    print("  10. 10_beneficiary_event_counts.csv          - Which companies benefit most")
    
    print("\n" + "=" * 80)
    print("🏥 HEALTHCARE PRIMARY BENEFICIARIES BY EVENT:")
    print("=" * 80)
    for event_name, event_info in HEALTHCARE_EVENTS.items():
        print(f"  {event_info['icon']} {event_name}: {', '.join(event_info['primary_beneficiaries'])}")
    
    print("\n" + "=" * 80)
    print("🤖 AI ERA PRIMARY BENEFICIARIES (Healthcare):")
    print("=" * 80)
    for event_name, event_info in AI_ERA_EVENTS.items():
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

COVID VACCINE COMPARISON:
  File: 07_covid_vaccine_comparison.csv
  Compare PFE, MRNA, BNTX, JNJ across vaccine events

GLP-1 OBESITY DRUGS:
  File: 08_glp1_obesity_comparison.csv
  Compare NVO, LLY, AMGN on Wegovy approval

CRISPR GENE THERAPY:
  File: 09_crispr_therapy_comparison.csv
  Compare CRSP, VRTX, EDIT, NTLA on first approval

AI ERA IMPACT:
  File: 03_ai_era_beneficiaries_long.csv
  See how healthcare tech companies respond to AI events
""")
    print("=" * 80)


if __name__ == '__main__':
    main()

