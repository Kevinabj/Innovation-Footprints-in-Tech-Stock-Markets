"""
Generate Technology Companies Ranked by Market Cap
===================================================

This script reads the ticker_sectors.csv file, filters for Technology sector companies,
fetches their market cap and company names from Yahoo Finance, and creates a ranked CSV.

Output: data/13_technology_companies_ranked.csv

Usage:
    python src/scripts/tech_com/generate_tech_companies_ranked.py

Requirements:
    - pandas
    - yfinance
"""

import pandas as pd
import yfinance as yf
from concurrent.futures import ThreadPoolExecutor, as_completed
import os
from pathlib import Path

# =============================================================================
# CONFIGURATION
# =============================================================================
INPUT_FILE = 'data/ticker_sectors.csv'
OUTPUT_DIR = 'data'
OUTPUT_FILE = f'{OUTPUT_DIR}/13_technology_companies_ranked.csv'
SECTOR_FILTER = 'Technology'
MAX_WORKERS = 20  # Parallel threads for API calls


def get_company_info(ticker: str) -> dict:
    """
    Fetch company information from Yahoo Finance.
    
    Parameters:
    -----------
    ticker : str
        Stock ticker symbol
        
    Returns:
    --------
    dict : Company information including name, market cap, etc.
    """
    try:
        stock = yf.Ticker(ticker)
        info = stock.info
        return {
            'Ticker': ticker,
            'Company_Name': info.get('shortName', info.get('longName', 'Unknown')),
            'Market_Cap': info.get('marketCap', 0)
        }
    except Exception as e:
        print(f"  ⚠️  Error fetching {ticker}: {e}")
        return {
            'Ticker': ticker,
            'Company_Name': 'Unknown',
            'Market_Cap': 0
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
    str : Formatted string (e.g., "$4.50T", "$250.00B", "$50.00M")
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
    """Main function to generate the ranked technology companies CSV."""
    
    print("=" * 80)
    print("GENERATING TECHNOLOGY COMPANIES RANKED BY MARKET CAP")
    print("=" * 80)
    
    # Ensure output directory exists
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    
    # Step 1: Read ticker sectors data
    print(f"\n📂 Reading: {INPUT_FILE}")
    df = pd.read_csv(INPUT_FILE)
    print(f"   Total tickers in file: {len(df):,}")
    
    # Step 2: Filter for Technology sector
    tech = df[df['Sector'] == SECTOR_FILTER].copy()
    print(f"   Technology companies found: {len(tech)}")
    
    # Step 3: Fetch market cap data from Yahoo Finance
    print(f"\n🌐 Fetching market cap data from Yahoo Finance...")
    print(f"   Using {MAX_WORKERS} parallel workers")
    
    results = []
    tickers = tech['Ticker'].tolist()
    
    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
        futures = {executor.submit(get_company_info, ticker): ticker for ticker in tickers}
        completed = 0
        for future in as_completed(futures):
            result = future.result()
            results.append(result)
            completed += 1
            if completed % 50 == 0:
                print(f"   Progress: {completed}/{len(tickers)} ({100*completed/len(tickers):.0f}%)")
    
    print(f"   ✓ Fetched data for {len(results)} companies")
    
    # Step 4: Merge with original data
    info_df = pd.DataFrame(results)
    tech_merged = tech.merge(info_df, on='Ticker', how='left')
    
    # Step 5: Sort by market cap (descending) and add position
    tech_merged = tech_merged.sort_values('Market_Cap', ascending=False).reset_index(drop=True)
    tech_merged['Position'] = range(1, len(tech_merged) + 1)
    
    # Step 6: Format market cap
    tech_merged['Market_Cap_Formatted'] = tech_merged['Market_Cap'].apply(format_market_cap)
    
    # Step 7: Select and reorder columns
    output = tech_merged[[
        'Position', 
        'Ticker', 
        'Company_Name', 
        'Industry', 
        'Market_Cap', 
        'Market_Cap_Formatted'
    ]].copy()
    
    # Step 8: Save to CSV
    output.to_csv(OUTPUT_FILE, index=False)
    print(f"\n💾 Saved: {OUTPUT_FILE}")
    print(f"   Total companies: {len(output)}")
    
    # Display top 20
    print("\n" + "=" * 80)
    print("TOP 20 TECHNOLOGY COMPANIES BY MARKET CAP:")
    print("=" * 80)
    print(output.head(20)[['Position', 'Ticker', 'Company_Name', 'Industry', 'Market_Cap_Formatted']].to_string(index=False))
    print("=" * 80)


if __name__ == '__main__':
    main()




