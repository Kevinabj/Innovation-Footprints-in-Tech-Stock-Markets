"""
Generate Top 25 Innovation Companies by Market Cap
===================================================

This script fetches data for major innovation-focused companies across sectors
(AI, semiconductors, cloud, EV, fintech, etc.) and ranks them by market cap.

Output: data/nvidia_event_exports/14_top25_innovation_companies.csv

Usage:
    python src/scripts/tech_com/generate_innovation_companies.py

Requirements:
    - pandas
    - yfinance
"""

import pandas as pd
import yfinance as yf
from concurrent.futures import ThreadPoolExecutor, as_completed
import os

# =============================================================================
# CONFIGURATION
# =============================================================================
OUTPUT_DIR = 'data'
OUTPUT_FILE = f'{OUTPUT_DIR}/innovation_sector_exports/14_top25_innovation_companies.csv'
TOP_N = 25
MAX_WORKERS = 20

# List of major innovation companies across sectors
# These are companies known for technological innovation and disruption
INNOVATION_TICKERS = [
    # AI & Semiconductors
    'NVDA',   # NVIDIA - AI GPUs
    'AMD',    # AMD - CPUs/GPUs
    'AVGO',   # Broadcom - Semiconductors
    'INTC',   # Intel - Semiconductors
    'MU',     # Micron - Memory
    'QCOM',   # Qualcomm - Mobile chips
    'ARM',    # ARM Holdings - Chip architecture
    'ASML',   # ASML - Lithography
    'TSM',    # TSMC - Chip manufacturing
    'SMCI',   # Super Micro - AI servers
    'AMAT',   # Applied Materials - Semiconductor equipment
    
    # Big Tech / AI Leaders
    'AAPL',   # Apple
    'MSFT',   # Microsoft
    'GOOGL',  # Google/Alphabet
    'AMZN',   # Amazon
    'META',   # Meta
    'ORCL',   # Oracle
    'IBM',    # IBM
    'CRM',    # Salesforce
    'ADBE',   # Adobe
    
    # Cloud & Enterprise Software
    'SNOW',   # Snowflake
    'PLTR',   # Palantir
    'DDOG',   # Datadog
    'NET',    # Cloudflare
    'MDB',    # MongoDB
    'SHOP',   # Shopify
    'NOW',    # ServiceNow
    'PANW',   # Palo Alto Networks
    'CRWD',   # CrowdStrike
    'ZS',     # Zscaler
    
    # Electric Vehicles
    'TSLA',   # Tesla
    'RIVN',   # Rivian
    'LCID',   # Lucid
    'NIO',    # NIO
    'XPEV',   # XPeng
    'LI',     # Li Auto
    
    # Fintech & Payments
    'SQ',     # Block (Square)
    'PYPL',   # PayPal
    'COIN',   # Coinbase
    'AFRM',   # Affirm
    'SOFI',   # SoFi
    
    # Streaming & Entertainment
    'NFLX',   # Netflix
    'SPOT',   # Spotify
    'RBLX',   # Roblox
    'U',      # Unity
    
    # Mobility & Travel Tech
    'UBER',   # Uber
    'LYFT',   # Lyft
    'ABNB',   # Airbnb
    
    # Biotech / Health Innovation
    'MRNA',   # Moderna
    'CRSP',   # CRISPR Therapeutics
    
    # Space & Advanced Tech
    'RKLB',   # Rocket Lab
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
    """Main function to generate the top innovation companies CSV."""
    
    print("=" * 80)
    print("GENERATING TOP 25 INNOVATION COMPANIES BY MARKET CAP")
    print("=" * 80)
    
    # Ensure output directory exists
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    
    print(f"\n📋 Innovation companies to analyze: {len(INNOVATION_TICKERS)}")
    print(f"   Categories: AI, Semiconductors, Big Tech, Cloud, EV, Fintech, etc.")
    
    # Fetch data in parallel
    print(f"\n🌐 Fetching data from Yahoo Finance...")
    
    results = []
    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
        futures = {executor.submit(get_company_info, ticker): ticker for ticker in INNOVATION_TICKERS}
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
    print(f"TOP {TOP_N} INNOVATION COMPANIES BY MARKET CAP:")
    print("=" * 80)
    print(output[['Position', 'Ticker', 'Company_Name', 'Industry', 'Market_Cap_Formatted']].to_string(index=False))
    print("=" * 80)


if __name__ == '__main__':
    main()




