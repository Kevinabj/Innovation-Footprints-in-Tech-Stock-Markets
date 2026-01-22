"""
Generate Flourish-Ready Data for Healthcare Sector Innovation Analysis
======================================================================

This script generates CSV files in long format compatible with Flourish
for analyzing how the top 25 healthcare companies responded to major
healthcare innovations and product launches.

Innovations Analyzed:

DRUG & TREATMENT INNOVATIONS (7):
1. First mRNA Vaccine (Comirnaty) - 2020-12-11
2. Wegovy GLP-1 Weight Loss Launch - 2021-06-04
3. Paxlovid Oral Antiviral Launch - 2021-12-22
4. Mounjaro (Tirzepatide) Launch - 2022-05-13
5. Leqembi Alzheimer Approval - 2023-01-06
6. Zepbound Obesity Drug Launch - 2023-11-08
7. Casgevy CRISPR Therapy Approval - 2023-12-08

TECHNOLOGY & AI INNOVATIONS (3):
1. AlphaFold 2 Breakthrough - 2020-11-30
2. GPT-4 Medical AI Release - 2023-03-14
3. Da Vinci 5 Surgical Robot Launch - 2024-03-14

Output Directory: data/healthcare_sector_exports/

Usage:
    python src/scripts/healthcare/generate_healthcare_innovation_exports.py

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
OUTPUT_DIR = 'data/healthcare_sector_exports'
COMPANIES_FILE = 'data/healthcare_sector_exports/01_top25_healthcare_companies.csv'
START_DATE = '2019-01-01'
WINDOW_DAYS = 30

# =============================================================================
# DRUG & TREATMENT INNOVATIONS
# =============================================================================
DRUG_INNOVATIONS = {
    'First mRNA Vaccine (Comirnaty)': {
        'date': '2020-12-11',
        'description': 'FDA approves Pfizer-BioNTech Comirnaty, first-ever mRNA vaccine. Revolutionary platform technology that changed medicine.',
        'source': 'https://www.fda.gov/news-events/press-announcements/fda-takes-key-action-fight-against-covid-19-issuing-emergency-use-authorization-first-covid-19',
        'domain': 'Vaccine Technology',
        'innovation_type': 'Platform Technology',
        'primary_beneficiaries': ['PFE', 'JNJ', 'MRK', 'GSK'],
        'icon': '💉'
    },
    'Wegovy GLP-1 Weight Loss Launch': {
        'date': '2021-06-04',
        'description': 'FDA approves Novo Nordisk Wegovy (semaglutide 2.4mg), first GLP-1 for chronic weight management. Sparked $100B+ obesity drug market.',
        'source': 'https://www.fda.gov/news-events/press-announcements/fda-approves-new-drug-treatment-chronic-weight-management-first-2014',
        'domain': 'Obesity Treatment',
        'innovation_type': 'Drug Launch',
        'primary_beneficiaries': ['NVO', 'LLY', 'AMGN'],
        'icon': '💊'
    },
    'Paxlovid Oral Antiviral Launch': {
        'date': '2021-12-22',
        'description': 'FDA authorizes Pfizer Paxlovid, first oral at-home COVID treatment. Game-changer for pandemic management.',
        'source': 'https://www.fda.gov/news-events/press-announcements/coronavirus-covid-19-update-fda-authorizes-first-oral-antiviral-treatment-covid-19',
        'domain': 'Antiviral Treatment',
        'innovation_type': 'Drug Launch',
        'primary_beneficiaries': ['PFE', 'MRK', 'GILD'],
        'icon': '💊'
    },
    'Mounjaro (Tirzepatide) Launch': {
        'date': '2022-05-13',
        'description': 'FDA approves Eli Lilly Mounjaro, first dual GIP/GLP-1 receptor agonist. Superior efficacy sparked intense competition.',
        'source': 'https://investor.lilly.com/news-releases/news-release-details/fda-approves-lillys-mounjarotm-tirzepatide-injection-treatment',
        'domain': 'Diabetes/Obesity',
        'innovation_type': 'Drug Launch',
        'primary_beneficiaries': ['LLY', 'NVO', 'AMGN'],
        'icon': '💊'
    },
    'Leqembi Alzheimer Approval': {
        'date': '2023-01-06',
        'description': 'FDA grants accelerated approval to Eisai/Biogen Leqembi (lecanemab), first drug proven to slow Alzheimer progression.',
        'source': 'https://www.fda.gov/news-events/press-announcements/fda-grants-accelerated-approval-alzheimers-disease-treatment',
        'domain': 'Neurology',
        'innovation_type': 'Drug Launch',
        'primary_beneficiaries': ['LLY', 'ABBV', 'REGN', 'BMY'],
        'icon': '🧠'
    },
    'Zepbound Obesity Drug Launch': {
        'date': '2023-11-08',
        'description': 'FDA approves Eli Lilly Zepbound (tirzepatide) for obesity. Showed up to 22% weight loss in trials.',
        'source': 'https://investor.lilly.com/news-releases/news-release-details/fda-approves-lillys-zepboundtm-tirzepatide-chronic-weight',
        'domain': 'Obesity Treatment',
        'innovation_type': 'Drug Launch',
        'primary_beneficiaries': ['LLY', 'NVO', 'AMGN', 'VRTX'],
        'icon': '💊'
    },
    'Casgevy CRISPR Therapy Approval': {
        'date': '2023-12-08',
        'description': 'FDA approves Vertex/CRISPR Casgevy, first CRISPR gene-editing therapy. Cures sickle cell disease with single treatment.',
        'source': 'https://www.fda.gov/news-events/press-announcements/fda-approves-first-gene-therapies-treat-patients-sickle-cell-disease',
        'domain': 'Gene Therapy',
        'innovation_type': 'Platform Technology',
        'primary_beneficiaries': ['VRTX', 'REGN', 'ABBV', 'BMY'],
        'icon': '🧬'
    }
}

# =============================================================================
# TECHNOLOGY & AI INNOVATIONS
# =============================================================================
TECH_INNOVATIONS = {
    'AlphaFold 2 Breakthrough': {
        'date': '2020-11-30',
        'description': 'DeepMind AlphaFold 2 solves 50-year protein folding problem with atomic accuracy. Transforms drug discovery timeline from years to days.',
        'source': 'https://www.nature.com/articles/s41586-021-03819-2',
        'domain': 'AI Drug Discovery',
        'innovation_type': 'AI Breakthrough',
        'primary_beneficiaries': ['TMO', 'DHR', 'ILMN', 'A'],
        'icon': '🔬'
    },
    'GPT-4 Medical AI Release': {
        'date': '2023-03-14',
        'description': 'OpenAI GPT-4 passes medical licensing exams and enables advanced medical image analysis. Catalyst for AI diagnostics adoption.',
        'source': 'https://openai.com/research/gpt-4',
        'domain': 'Medical AI',
        'innovation_type': 'AI Breakthrough',
        'primary_beneficiaries': ['UNH', 'TMO', 'DHR', 'ABT'],
        'icon': '🤖'
    },
    'Da Vinci 5 Surgical Robot Launch': {
        'date': '2024-03-14',
        'description': 'Intuitive Surgical launches Da Vinci 5, next-generation robotic surgery system with force feedback and AI-powered insights.',
        'source': 'https://isrg.intuitive.com/news-releases/news-release-details/intuitive-introduces-da-vinci-5-surgical-system',
        'domain': 'Surgical Robotics',
        'innovation_type': 'Device Launch',
        'primary_beneficiaries': ['ISRG', 'SYK', 'MDT', 'BSX'],
        'icon': '🦾'
    }
}

# Combine all innovations
ALL_INNOVATIONS = {**DRUG_INNOVATIONS, **TECH_INNOVATIONS}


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
    print("GENERATING FLOURISH DATA - HEALTHCARE INNOVATION ANALYSIS")
    print("=" * 80)
    
    # Create output directories
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    os.makedirs(f'{OUTPUT_DIR}/flourish_long_format', exist_ok=True)
    os.makedirs(f'{OUTPUT_DIR}/flourish_innovations', exist_ok=True)
    os.makedirs(f'{OUTPUT_DIR}/primary_beneficiaries', exist_ok=True)
    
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
    
    # =========================================================================
    # STEP 3: Extract innovation windows
    # =========================================================================
    print("\n📊 Extracting innovation windows...")
    
    all_innovation_windows = {}
    
    for innovation_name, innovation_info in ALL_INNOVATIONS.items():
        print(f"\n   {innovation_info['icon']} {innovation_name} ({innovation_info['date']})")
        
        windows = {}
        for ticker, df in all_stock_data.items():
            window = extract_event_window(df, innovation_info['date'], WINDOW_DAYS)
            if window is not None:
                windows[ticker] = window
        
        all_innovation_windows[innovation_name] = windows
        print(f"      ✓ {len(windows)} companies")
    
    # =========================================================================
    # STEP 4: Create long-format data for all innovations
    # =========================================================================
    print("\n📝 Creating long-format data...")
    
    all_innovations_long_data = []
    
    for innovation_name, windows in all_innovation_windows.items():
        innovation_info = ALL_INNOVATIONS[innovation_name]
        is_tech_innovation = innovation_name in TECH_INNOVATIONS
        
        for ticker, window_data in windows.items():
            company_row = companies_df[companies_df['Ticker'] == ticker]
            company_name = company_row['Company_Name'].values[0] if len(company_row) > 0 else ticker
            industry = company_row['Industry'].values[0] if len(company_row) > 0 else 'Unknown'
            
            for _, row in window_data.iterrows():
                all_innovations_long_data.append({
                    'Innovation': innovation_name,
                    'Launch_Date': innovation_info['date'],
                    'Domain': innovation_info['domain'],
                    'Innovation_Type': innovation_info['innovation_type'],
                    'Category': 'Tech/AI' if is_tech_innovation else 'Drug/Treatment',
                    'Day_Relative': int(row['t']),
                    'Date': row['Date'].strftime('%Y-%m-%d'),
                    'Ticker': ticker,
                    'Company_Name': company_name,
                    'Industry': industry,
                    'Close_Price': row['Close'],
                    'Daily_Return_Pct': row['Return'] if pd.notna(row['Return']) else 0,
                    'Cumulative_Return_Pct': row['Cumulative_Return'],
                    'Normalized_Price': row['Normalized_Price'],
                    'Volume': row['Volume'],
                    'Is_Primary_Beneficiary': ticker in innovation_info['primary_beneficiaries']
                })
    
    all_innovations_long_df = pd.DataFrame(all_innovations_long_data)
    all_innovations_long_df = all_innovations_long_df.sort_values(
        ['Innovation', 'Ticker', 'Day_Relative']
    ).reset_index(drop=True)
    
    print(f"   ✓ Total records: {len(all_innovations_long_df):,}")
    
    # =========================================================================
    # STEP 5: Export CSV files
    # =========================================================================
    print("\n💾 Exporting CSV files...")
    
    # 1. Master file - all innovations, all companies
    master_file = f'{OUTPUT_DIR}/flourish_long_format/01_all_innovations_all_companies_long.csv'
    all_innovations_long_df.to_csv(master_file, index=False)
    print(f"   ✓ {master_file}")
    
    # 2. Drug/treatment innovations only
    drug_only = all_innovations_long_df[all_innovations_long_df['Category'] == 'Drug/Treatment']
    drug_file = f'{OUTPUT_DIR}/flourish_long_format/02_drug_innovations_only.csv'
    drug_only.to_csv(drug_file, index=False)
    print(f"   ✓ {drug_file}")
    
    # 3. Tech/AI innovations only
    tech_only = all_innovations_long_df[all_innovations_long_df['Category'] == 'Tech/AI']
    tech_file = f'{OUTPUT_DIR}/flourish_long_format/03_tech_ai_innovations.csv'
    tech_only.to_csv(tech_file, index=False)
    print(f"   ✓ {tech_file}")
    
    # 4. Per-innovation files
    for innovation_name in ALL_INNOVATIONS.keys():
        innovation_data = all_innovations_long_df[all_innovations_long_df['Innovation'] == innovation_name].copy()
        clean_name = innovation_name.replace(' ', '_').replace('/', '_').replace('-', '_').replace('(', '').replace(')', '').replace("'", "").lower()
        innovation_file = f'{OUTPUT_DIR}/flourish_innovations/04_{clean_name}_long.csv'
        innovation_data.to_csv(innovation_file, index=False)
        print(f"   ✓ {innovation_file}")
    
    # 5. 30-day summary for Bar/Pie charts
    summary_data = []
    for innovation_name, innovation_info in ALL_INNOVATIONS.items():
        innovation_data = all_innovations_long_df[all_innovations_long_df['Innovation'] == innovation_name]
        is_tech = innovation_name in TECH_INNOVATIONS
        
        for ticker in innovation_data['Ticker'].unique():
            ticker_data = innovation_data[innovation_data['Ticker'] == ticker]
            max_day = ticker_data['Day_Relative'].max()
            final_row = ticker_data[ticker_data['Day_Relative'] == max_day].iloc[0]
            
            day0_row = ticker_data[ticker_data['Day_Relative'] == 0]
            event_day_return = day0_row['Daily_Return_Pct'].iloc[0] if len(day0_row) > 0 else 0
            
            summary_data.append({
                'Innovation': innovation_name,
                'Launch_Date': innovation_info['date'],
                'Domain': innovation_info['domain'],
                'Innovation_Type': innovation_info['innovation_type'],
                'Category': 'Tech/AI' if is_tech else 'Drug/Treatment',
                'Ticker': ticker,
                'Company_Name': final_row['Company_Name'],
                'Industry': final_row['Industry'],
                'Event_Day_Return_Pct': event_day_return,
                '30_Day_Cumulative_Return_Pct': final_row['Cumulative_Return_Pct'],
                'Is_Primary_Beneficiary': final_row['Is_Primary_Beneficiary']
            })
    
    summary_df = pd.DataFrame(summary_data)
    summary_file = f'{OUTPUT_DIR}/flourish_long_format/05_30day_summary_bar_pie.csv'
    summary_df.to_csv(summary_file, index=False)
    print(f"   ✓ {summary_file}")
    
    # 6. Industry aggregated for Pie charts
    industry_summary = summary_df.groupby(['Innovation', 'Launch_Date', 'Domain', 'Industry']).agg({
        '30_Day_Cumulative_Return_Pct': 'mean',
        'Event_Day_Return_Pct': 'mean',
        'Ticker': 'count'
    }).reset_index()
    industry_summary = industry_summary.rename(columns={'Ticker': 'Company_Count'})
    industry_file = f'{OUTPUT_DIR}/flourish_long_format/06_industry_aggregated_pie.csv'
    industry_summary.to_csv(industry_file, index=False)
    print(f"   ✓ {industry_file}")
    
    # 7. Innovation comparison summary
    innovation_comparison = summary_df.groupby(['Innovation', 'Launch_Date', 'Domain', 'Innovation_Type', 'Category']).agg({
        '30_Day_Cumulative_Return_Pct': ['mean', 'median', 'std', 'min', 'max'],
        'Event_Day_Return_Pct': 'mean',
        'Ticker': 'count'
    }).reset_index()
    innovation_comparison.columns = [
        'Innovation', 'Launch_Date', 'Domain', 'Innovation_Type', 'Category',
        'Avg_30d_Return', 'Median_30d_Return', 'Std_30d_Return',
        'Min_30d_Return', 'Max_30d_Return',
        'Avg_Event_Day_Return', 'Company_Count'
    ]
    comparison_file = f'{OUTPUT_DIR}/flourish_long_format/07_innovation_comparison.csv'
    innovation_comparison.to_csv(comparison_file, index=False)
    print(f"   ✓ {comparison_file}")
    
    # 8. Innovations metadata
    innovations_meta = []
    for innovation_name, innovation_info in ALL_INNOVATIONS.items():
        is_tech = innovation_name in TECH_INNOVATIONS
        innovations_meta.append({
            'Innovation': innovation_name,
            'Date': innovation_info['date'],
            'Domain': innovation_info['domain'],
            'Innovation_Type': innovation_info['innovation_type'],
            'Category': 'Tech/AI' if is_tech else 'Drug/Treatment',
            'Description': innovation_info['description'],
            'Source_URL': innovation_info['source'],
            'Primary_Beneficiaries': ', '.join(innovation_info['primary_beneficiaries']),
            'Icon': innovation_info['icon']
        })
    
    innovations_meta_df = pd.DataFrame(innovations_meta)
    meta_file = f'{OUTPUT_DIR}/flourish_long_format/08_innovations_metadata.csv'
    innovations_meta_df.to_csv(meta_file, index=False)
    print(f"   ✓ {meta_file}")
    
    # 9. Primary beneficiaries data
    for innovation_name, innovation_info in ALL_INNOVATIONS.items():
        beneficiaries = innovation_info['primary_beneficiaries']
        beneficiary_data = all_innovations_long_df[
            (all_innovations_long_df['Innovation'] == innovation_name) & 
            (all_innovations_long_df['Is_Primary_Beneficiary'] == True)
        ]
        if len(beneficiary_data) > 0:
            clean_name = innovation_name.replace(' ', '_').replace('/', '_').replace('-', '_').replace('(', '').replace(')', '').replace("'", "").lower()
            beneficiary_file = f'{OUTPUT_DIR}/primary_beneficiaries/09_{clean_name}_beneficiaries.csv'
            beneficiary_data.to_csv(beneficiary_file, index=False)
            print(f"   ✓ {beneficiary_file}")
    
    # =========================================================================
    # SUMMARY
    # =========================================================================
    print("\n" + "=" * 80)
    print("✅ ALL EXPORTS COMPLETE!")
    print("=" * 80)
    print(f"\n📁 Output Directory: {OUTPUT_DIR}/")
    
    print("\n📋 Files created:")
    print("  flourish_long_format/")
    print("    01_all_innovations_all_companies_long.csv - Master file (Line Charts)")
    print("    02_drug_innovations_only.csv              - Drug innovations (Line)")
    print("    03_tech_ai_innovations.csv                - Tech/AI innovations (Line)")
    print("    05_30day_summary_bar_pie.csv              - 30-day returns (Bar/Pie)")
    print("    06_industry_aggregated_pie.csv            - Industry averages (Pie)")
    print("    07_innovation_comparison.csv              - Innovation comparison (Bar)")
    print("    08_innovations_metadata.csv               - Innovation details")
    print("  flourish_innovations/")
    print("    04_[innovation_name]_long.csv             - Per-innovation files")
    print("  primary_beneficiaries/")
    print("    09_[innovation_name]_beneficiaries.csv    - Primary beneficiary data")
    
    print("\n" + "=" * 80)
    print("💊 DRUG & TREATMENT INNOVATIONS (7):")
    print("=" * 80)
    for innovation_name, innovation_info in DRUG_INNOVATIONS.items():
        print(f"  {innovation_info['icon']} {innovation_name} ({innovation_info['date']})")
    
    print("\n" + "=" * 80)
    print("🔬 TECHNOLOGY & AI INNOVATIONS (3):")
    print("=" * 80)
    for innovation_name, innovation_info in TECH_INNOVATIONS.items():
        print(f"  {innovation_info['icon']} {innovation_name} ({innovation_info['date']})")
    
    print("\n" + "=" * 80)
    print("📋 FLOURISH USAGE GUIDE:")
    print("=" * 80)
    print("""
LINE CHART (Time Series):
  File: 01_all_innovations_all_companies_long.csv
  X-axis: Day_Relative
  Y-axis: Cumulative_Return_Pct
  Color: Ticker or Industry
  Filter: Innovation

BAR CHART (Company Comparison):
  File: 05_30day_summary_bar_pie.csv
  Category: Ticker or Company_Name
  Value: 30_Day_Cumulative_Return_Pct
  Color: Industry or Is_Primary_Beneficiary
  Filter: Innovation

PIE CHART (Industry Distribution):
  File: 06_industry_aggregated_pie.csv
  Category: Industry
  Value: 30_Day_Cumulative_Return_Pct
  Filter: Innovation

BAR CHART (Innovation Comparison):
  File: 07_innovation_comparison.csv
  Category: Innovation
  Value: Avg_30d_Return
  Color: Category (Drug/Treatment vs Tech/AI)

PRIMARY BENEFICIARIES:
  File: primary_beneficiaries/09_[innovation]_beneficiaries.csv
  Shows only the primary beneficiaries for each innovation
""")
    print("=" * 80)


if __name__ == '__main__':
    main()


