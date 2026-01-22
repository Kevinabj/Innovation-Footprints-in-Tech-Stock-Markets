"""
Generate Top 25 Healthcare Companies by Market Cap
===================================================

This script fetches data for major healthcare companies across sectors
(pharmaceuticals, biotech, medical devices, healthcare providers, etc.)
and ranks them by market cap.

Output: data/healthcare_sector_exports/01_top25_healthcare_companies.csv

Usage:
    python src/scripts/healthcare/generate_healthcare_companies.py

Requirements:
    - pandas
    - yfinance
"""

import pandas as pd
import yfinance as yf
from concurrent.futures import ThreadPoolExecutor, as_completed
import os
import sys

# Fix encoding for Windows
if sys.platform == 'win32':
    sys.stdout.reconfigure(encoding='utf-8')

# =============================================================================
# CONFIGURATION
# =============================================================================
OUTPUT_DIR = 'data/healthcare_sector_exports'
OUTPUT_FILE = f'{OUTPUT_DIR}/01_top25_healthcare_companies.csv'
TOP_N = 25
MAX_WORKERS = 20

# List of major healthcare companies across subsectors
# These represent the largest and most influential healthcare companies
HEALTHCARE_TICKERS = [
    # Big Pharma
    'JNJ',    # Johnson & Johnson - Diversified healthcare
    'UNH',    # UnitedHealth Group - Health insurance
    'LLY',    # Eli Lilly - Pharmaceuticals
    'PFE',    # Pfizer - Pharmaceuticals
    'ABBV',   # AbbVie - Pharmaceuticals
    'MRK',    # Merck & Co - Pharmaceuticals
    'TMO',    # Thermo Fisher Scientific - Life sciences
    'ABT',    # Abbott Laboratories - Medical devices/diagnostics
    'DHR',    # Danaher - Life sciences/diagnostics
    'BMY',    # Bristol-Myers Squibb - Pharmaceuticals
    'AMGN',   # Amgen - Biotechnology
    'MDT',    # Medtronic - Medical devices
    'GILD',   # Gilead Sciences - Biotechnology
    'CVS',    # CVS Health - Pharmacy/healthcare
    'ISRG',   # Intuitive Surgical - Robotic surgery
    'VRTX',   # Vertex Pharmaceuticals - Biotechnology
    'SYK',    # Stryker - Medical devices
    'REGN',   # Regeneron - Biotechnology
    'BSX',    # Boston Scientific - Medical devices
    'ZTS',    # Zoetis - Animal health
    'CI',     # Cigna - Health insurance
    'ELV',    # Elevance Health - Health insurance
    'HUM',    # Humana - Health insurance
    'BIIB',   # Biogen - Biotechnology
    'A',      # Agilent Technologies - Life sciences
    
    # mRNA / COVID Vaccine Leaders
    'MRNA',   # Moderna - mRNA therapeutics
    'BNTX',   # BioNTech - mRNA therapeutics
    
    # Major Biotech
    'ALNY',   # Alnylam Pharmaceuticals - RNAi therapeutics
    'SGEN',   # Seagen - Oncology (acquired by Pfizer, may not trade)
    'ILMN',   # Illumina - Genomics
    'DXCM',   # DexCom - Diabetes monitoring
    'IQV',    # IQVIA - Healthcare analytics
    'IDXX',   # IDEXX Laboratories - Veterinary diagnostics
    'MTD',    # Mettler-Toledo - Lab equipment
    'WST',    # West Pharmaceutical - Drug delivery
    'ALGN',   # Align Technology - Dental/orthodontics
    
    # Healthcare IT / Digital Health
    'VEEV',   # Veeva Systems - Healthcare cloud
    'DOCS',   # Doximity - Healthcare digital platform
    'TDOC',   # Teladoc Health - Telehealth
    'HIMS',   # Hims & Hers - Digital health
    
    # Medical Devices / Diagnostics
    'EW',     # Edwards Lifesciences - Heart valves
    'BAX',    # Baxter International - Medical products
    'BDX',    # Becton Dickinson - Medical devices
    'ZBH',    # Zimmer Biomet - Orthopedics
    'HOLX',   # Hologic - Women's health diagnostics
    
    # Healthcare Providers
    'HCA',    # HCA Healthcare - Hospital operator
    'UHS',    # Universal Health Services - Hospitals
    'THC',    # Tenet Healthcare - Hospitals
    'CNC',    # Centene - Managed care
    'MOH',    # Molina Healthcare - Managed care
    
    # Specialty Pharma / Generic
    'TAK',    # Takeda - Pharmaceuticals
    'SNY',    # Sanofi - Pharmaceuticals
    'AZN',    # AstraZeneca - Pharmaceuticals
    'NVS',    # Novartis - Pharmaceuticals
    'GSK',    # GSK - Pharmaceuticals
    'NVO',    # Novo Nordisk - Diabetes/obesity (GLP-1)
    
    # CRISPR / Gene Therapy
    'CRSP',   # CRISPR Therapeutics - Gene editing
    'EDIT',   # Editas Medicine - Gene editing
    'NTLA',   # Intellia Therapeutics - Gene editing
    'BEAM',   # Beam Therapeutics - Base editing
    
    # AI in Healthcare
    'RXRX',   # Recursion Pharmaceuticals - AI drug discovery
]


def get_company_info(ticker: str) -> dict:
    """
    Fetch company information from Yahoo Finance.
    
    Parameters:
    -----------
    ticker : str
        Stock ticker symbol
        
    Returns:
    --------
    dict : Company information including name, sector, industry, market cap, country
    """
    try:
        stock = yf.Ticker(ticker)
        info = stock.info
        return {
            'Ticker': ticker,
            'Company_Name': info.get('shortName', info.get('longName', 'Unknown')),
            'Sector': info.get('sector', 'Unknown'),
            'Industry': info.get('industry', 'Unknown'),
            'Market_Cap': info.get('marketCap', 0),
            'Country': info.get('country', 'Unknown')
        }
    except Exception as e:
        print(f"  ⚠️  Error fetching {ticker}: {e}")
        return {
            'Ticker': ticker,
            'Company_Name': 'Unknown',
            'Sector': 'Unknown',
            'Industry': 'Unknown',
            'Market_Cap': 0,
            'Country': 'Unknown'
        }


def format_market_cap(mc: float) -> str:
    """
    Format market cap into human-readable string.
    
    Parameters:
    -----------
    mc : float
        Market cap in dollars
        
    Returns:
    --------
    str : Formatted string (e.g., "$4.50T", "$250.00B")
    """
    if mc >= 1e12:
        return f'${mc/1e12:.2f}T'
    elif mc >= 1e9:
        return f'${mc/1e9:.2f}B'
    elif mc >= 1e6:
        return f'${mc/1e6:.2f}M'
    else:
        return f'${mc:.0f}'


def main():
    """Main function to generate the top healthcare companies CSV."""
    
    print("=" * 80)
    print("GENERATING TOP 25 HEALTHCARE COMPANIES BY MARKET CAP")
    print("=" * 80)
    
    # Ensure output directory exists
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    
    print(f"\n📋 Healthcare companies to analyze: {len(HEALTHCARE_TICKERS)}")
    print(f"   Categories: Big Pharma, Biotech, Medical Devices, Healthcare Providers, etc.")
    
    # Fetch data in parallel
    print(f"\n🌐 Fetching data from Yahoo Finance...")
    
    results = []
    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
        futures = {executor.submit(get_company_info, ticker): ticker for ticker in HEALTHCARE_TICKERS}
        for future in as_completed(futures):
            result = future.result()
            results.append(result)
            print(f"   ✓ {result['Ticker']}: {result['Company_Name']}")
    
    # Create DataFrame
    df = pd.DataFrame(results)
    
    # Remove companies with no market cap data
    df = df[df['Market_Cap'] > 0]
    print(f"\n   Companies with valid data: {len(df)}")
    
    # Sort by market cap and get top N
    df = df.sort_values('Market_Cap', ascending=False).head(TOP_N).reset_index(drop=True)
    df['Position'] = range(1, len(df) + 1)
    
    # Format market cap
    df['Market_Cap_Formatted'] = df['Market_Cap'].apply(format_market_cap)
    
    # Reorder columns
    output = df[[
        'Position', 
        'Ticker', 
        'Company_Name', 
        'Sector', 
        'Industry', 
        'Market_Cap', 
        'Market_Cap_Formatted', 
        'Country'
    ]]
    
    # Save to CSV
    output.to_csv(OUTPUT_FILE, index=False)
    print(f"\n💾 Saved: {OUTPUT_FILE}")
    
    # Display results
    print("\n" + "=" * 80)
    print(f"TOP {TOP_N} HEALTHCARE COMPANIES BY MARKET CAP:")
    print("=" * 80)
    print(output[['Position', 'Ticker', 'Company_Name', 'Industry', 'Market_Cap_Formatted']].to_string(index=False))
    print("=" * 80)


if __name__ == '__main__':
    main()

