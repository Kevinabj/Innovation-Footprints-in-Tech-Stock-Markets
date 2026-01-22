"""
Generate Top 25 Innovation Companies Relationships Network
==========================================================

This script creates a CSV of business relationships ONLY between the top 25
innovation companies (by market cap). This focused network shows how the
biggest tech innovators are interconnected.

Output: data/nvidia_event_exports/16_innovation_companies_relationships.csv

Usage:
    python src/scripts/tech_com/generate_innovation_relationships.py

Requirements:
    - pandas
"""

import pandas as pd
import os

# =============================================================================
# CONFIGURATION
# =============================================================================
OUTPUT_DIR = 'data'
OUTPUT_FILE = f'{OUTPUT_DIR}/16_innovation_companies_relationships.csv'

# Top 25 Innovation Companies (by market cap)
# These are the companies we want to show relationships between
TOP_25_TICKERS = [
    'NVDA',   # 1. NVIDIA
    'AAPL',   # 2. Apple
    'GOOGL',  # 3. Google/Alphabet
    'MSFT',   # 4. Microsoft
    'AMZN',   # 5. Amazon
    'AVGO',   # 6. Broadcom
    'META',   # 7. Meta
    'TSM',    # 8. Taiwan Semiconductor
    'TSLA',   # 9. Tesla
    'ORCL',   # 10. Oracle
    'PLTR',   # 11. Palantir
    'ASML',   # 12. ASML
    'NFLX',   # 13. Netflix
    'AMD',    # 14. AMD
    'IBM',    # 15. IBM
    'MU',     # 16. Micron
    'CRM',    # 17. Salesforce
    'AMAT',   # 18. Applied Materials
    'SHOP',   # 19. Shopify
    'QCOM',   # 20. Qualcomm
    'INTC',   # 21. Intel
    'UBER',   # 22. Uber
    'NOW',    # 23. ServiceNow
    'ARM',    # 24. ARM Holdings
    'ADBE',   # 25. Adobe
]

# Company name mapping for display
COMPANY_NAMES = {
    'NVDA': 'NVIDIA',
    'AAPL': 'Apple',
    'GOOGL': 'Google',
    'MSFT': 'Microsoft',
    'AMZN': 'Amazon',
    'AVGO': 'Broadcom',
    'META': 'Meta',
    'TSM': 'Taiwan Semiconductor',
    'TSLA': 'Tesla',
    'ORCL': 'Oracle',
    'PLTR': 'Palantir',
    'ASML': 'ASML',
    'NFLX': 'Netflix',
    'AMD': 'AMD',
    'IBM': 'IBM',
    'MU': 'Micron',
    'CRM': 'Salesforce',
    'AMAT': 'Applied Materials',
    'SHOP': 'Shopify',
    'QCOM': 'Qualcomm',
    'INTC': 'Intel',
    'UBER': 'Uber',
    'NOW': 'ServiceNow',
    'ARM': 'ARM Holdings',
    'ADBE': 'Adobe',
}

# =============================================================================
# RELATIONSHIPS BETWEEN TOP 25 INNOVATION COMPANIES
# =============================================================================
# Each relationship is defined as:
# (Company_1, Ticker_1, Company_2, Ticker_2, Relationship_Type, Direction, Description)

RELATIONSHIPS = [
    # -------------------------------------------------------------------------
    # NVIDIA Relationships with Top 25
    # -------------------------------------------------------------------------
    ('NVIDIA', 'NVDA', 'Microsoft', 'MSFT', 'Supplier', 'NVDA → MSFT', 
     'NVIDIA supplies GPUs for Azure AI and cloud services'),
    ('NVIDIA', 'NVDA', 'Google', 'GOOGL', 'Supplier', 'NVDA → GOOGL', 
     'NVIDIA supplies GPUs for Google Cloud and AI research'),
    ('NVIDIA', 'NVDA', 'Amazon', 'AMZN', 'Supplier', 'NVDA → AMZN', 
     'NVIDIA supplies GPUs for AWS cloud infrastructure'),
    ('NVIDIA', 'NVDA', 'Meta', 'META', 'Supplier', 'NVDA → META', 
     'NVIDIA supplies GPUs for Meta AI and metaverse projects'),
    ('NVIDIA', 'NVDA', 'Tesla', 'TSLA', 'Supplier', 'NVDA → TSLA', 
     'NVIDIA supplies chips for Tesla AI training'),
    ('NVIDIA', 'NVDA', 'Taiwan Semiconductor', 'TSM', 'Customer', 'TSM → NVDA', 
     'TSMC manufactures NVIDIA GPU chips'),
    ('NVIDIA', 'NVDA', 'Oracle', 'ORCL', 'Supplier', 'NVDA → ORCL', 
     'NVIDIA supplies GPUs for Oracle Cloud Infrastructure'),
    ('NVIDIA', 'NVDA', 'Palantir', 'PLTR', 'Partner', 'NVDA ↔ PLTR', 
     'Partnership for AI-powered defense and enterprise solutions'),
    ('NVIDIA', 'NVDA', 'ServiceNow', 'NOW', 'Partner', 'NVDA ↔ NOW', 
     'Partnership for AI-powered enterprise automation'),
    ('NVIDIA', 'NVDA', 'ARM Holdings', 'ARM', 'Licensing', 'ARM → NVDA', 
     'NVIDIA licenses ARM architecture for some chips'),
    ('NVIDIA', 'NVDA', 'Micron', 'MU', 'Customer', 'MU → NVDA', 
     'Micron supplies HBM memory for NVIDIA GPUs'),
    
    # -------------------------------------------------------------------------
    # Apple Relationships with Top 25
    # -------------------------------------------------------------------------
    ('Apple', 'AAPL', 'Taiwan Semiconductor', 'TSM', 'Customer', 'TSM → AAPL', 
     'TSMC manufactures Apple M-series and A-series chips'),
    ('Apple', 'AAPL', 'Qualcomm', 'QCOM', 'Supplier', 'QCOM → AAPL', 
     'Qualcomm supplies 5G modems for iPhones'),
    ('Apple', 'AAPL', 'Broadcom', 'AVGO', 'Supplier', 'AVGO → AAPL', 
     'Broadcom supplies wireless chips for Apple devices'),
    ('Apple', 'AAPL', 'Intel', 'INTC', 'Former Supplier', 'INTC → AAPL (ended)', 
     'Apple transitioned from Intel to own M-series chips'),
    ('Apple', 'AAPL', 'ARM Holdings', 'ARM', 'Licensing', 'ARM → AAPL', 
     'Apple licenses ARM architecture for M-series chips'),
    ('Apple', 'AAPL', 'Micron', 'MU', 'Supplier', 'MU → AAPL', 
     'Micron supplies memory chips for Apple devices'),
    
    # -------------------------------------------------------------------------
    # Microsoft Relationships with Top 25
    # -------------------------------------------------------------------------
    ('Microsoft', 'MSFT', 'Salesforce', 'CRM', 'Competitor/Partner', 'MSFT ↔ CRM', 
     'Compete in CRM; integrate products'),
    ('Microsoft', 'MSFT', 'Adobe', 'ADBE', 'Partner', 'MSFT ↔ ADBE', 
     'Integration between Microsoft 365 and Adobe products'),
    ('Microsoft', 'MSFT', 'Oracle', 'ORCL', 'Competitor/Partner', 'MSFT ↔ ORCL', 
     'Compete in cloud; some interoperability'),
    ('Microsoft', 'MSFT', 'ServiceNow', 'NOW', 'Partner', 'MSFT ↔ NOW', 
     'Integration with Microsoft Teams and Azure'),
    ('Microsoft', 'MSFT', 'Palantir', 'PLTR', 'Customer', 'MSFT → PLTR', 
     'Palantir runs on Azure cloud'),
    
    # -------------------------------------------------------------------------
    # Google Relationships with Top 25
    # -------------------------------------------------------------------------
    ('Google', 'GOOGL', 'Taiwan Semiconductor', 'TSM', 'Customer', 'TSM → GOOGL', 
     'TSMC manufactures Google TPU AI chips'),
    ('Google', 'GOOGL', 'Salesforce', 'CRM', 'Competitor/Partner', 'GOOGL ↔ CRM', 
     'Cloud integration partnerships'),
    ('Google', 'GOOGL', 'Shopify', 'SHOP', 'Partner', 'GOOGL ↔ SHOP', 
     'Google Cloud partnership; Shopping integration'),
    ('Google', 'GOOGL', 'Uber', 'UBER', 'Customer/Investor', 'GOOGL → UBER', 
     'Uber uses Google Maps; Google invested in Uber'),
    
    # -------------------------------------------------------------------------
    # Amazon Relationships with Top 25
    # -------------------------------------------------------------------------
    ('Amazon', 'AMZN', 'Intel', 'INTC', 'Supplier', 'INTC → AMZN', 
     'Intel supplies Xeon processors for AWS'),
    ('Amazon', 'AMZN', 'AMD', 'AMD', 'Supplier', 'AMD → AMZN', 
     'AMD supplies EPYC processors for AWS'),
    ('Amazon', 'AMZN', 'Netflix', 'NFLX', 'Supplier', 'AMZN → NFLX', 
     'Netflix runs on AWS cloud infrastructure'),
    ('Amazon', 'AMZN', 'Uber', 'UBER', 'Supplier', 'AMZN → UBER', 
     'Uber runs on AWS cloud'),
    ('Amazon', 'AMZN', 'Palantir', 'PLTR', 'Supplier', 'AMZN → PLTR', 
     'Palantir runs on AWS'),
    
    # -------------------------------------------------------------------------
    # Tesla Relationships with Top 25
    # -------------------------------------------------------------------------
    ('Tesla', 'TSLA', 'Taiwan Semiconductor', 'TSM', 'Customer', 'TSM → TSLA', 
     'TSMC manufactures Tesla FSD chips'),
    
    # -------------------------------------------------------------------------
    # AMD Relationships with Top 25
    # -------------------------------------------------------------------------
    ('AMD', 'AMD', 'Taiwan Semiconductor', 'TSM', 'Customer', 'TSM → AMD', 
     'TSMC manufactures AMD CPU and GPU chips'),
    ('AMD', 'AMD', 'Microsoft', 'MSFT', 'Supplier', 'AMD → MSFT', 
     'AMD supplies CPUs for Xbox consoles'),
    ('AMD', 'AMD', 'Meta', 'META', 'Supplier', 'AMD → META', 
     'AMD supplies chips for Meta data centers'),
    
    # -------------------------------------------------------------------------
    # Qualcomm Relationships with Top 25
    # -------------------------------------------------------------------------
    ('Qualcomm', 'QCOM', 'ARM Holdings', 'ARM', 'Licensing', 'ARM → QCOM', 
     'Qualcomm licenses ARM for Snapdragon chips'),
    ('Qualcomm', 'QCOM', 'Meta', 'META', 'Partner', 'QCOM ↔ META', 
     'Partnership for VR/AR chip development'),
    
    # -------------------------------------------------------------------------
    # Semiconductor Equipment Relationships
    # -------------------------------------------------------------------------
    ('ASML', 'ASML', 'Taiwan Semiconductor', 'TSM', 'Supplier', 'ASML → TSM', 
     'ASML supplies EUV lithography machines to TSMC'),
    ('ASML', 'ASML', 'Intel', 'INTC', 'Supplier', 'ASML → INTC', 
     'ASML supplies lithography machines to Intel'),
    ('Applied Materials', 'AMAT', 'Taiwan Semiconductor', 'TSM', 'Supplier', 'AMAT → TSM', 
     'AMAT supplies semiconductor equipment to TSMC'),
    ('Applied Materials', 'AMAT', 'Intel', 'INTC', 'Supplier', 'AMAT → INTC', 
     'AMAT supplies semiconductor equipment to Intel'),
    
    # -------------------------------------------------------------------------
    # Cloud/Software Relationships
    # -------------------------------------------------------------------------
    ('Shopify', 'SHOP', 'Meta', 'META', 'Partner', 'SHOP ↔ META', 
     'Facebook/Instagram shopping integration'),
    ('Salesforce', 'CRM', 'Amazon', 'AMZN', 'Partner', 'CRM ↔ AMZN', 
     'Salesforce runs on AWS; compete in some areas'),
    ('ServiceNow', 'NOW', 'IBM', 'IBM', 'Partner', 'NOW ↔ IBM', 
     'Integration for enterprise IT management'),
    
    # -------------------------------------------------------------------------
    # Broadcom Relationships
    # -------------------------------------------------------------------------
    ('Broadcom', 'AVGO', 'Google', 'GOOGL', 'Supplier', 'AVGO → GOOGL', 
     'Broadcom supplies chips for Google data centers'),
    ('Broadcom', 'AVGO', 'Meta', 'META', 'Supplier', 'AVGO → META', 
     'Broadcom supplies networking chips to Meta'),
    
    # -------------------------------------------------------------------------
    # Intel Relationships
    # -------------------------------------------------------------------------
    ('Intel', 'INTC', 'IBM', 'IBM', 'Partner', 'INTC ↔ IBM', 
     'Enterprise server partnerships'),
    ('Intel', 'INTC', 'Oracle', 'ORCL', 'Partner', 'INTC ↔ ORCL', 
     'Intel processors in Oracle systems'),
    
    # -------------------------------------------------------------------------
    # Micron Relationships
    # -------------------------------------------------------------------------
    ('Micron', 'MU', 'AMD', 'AMD', 'Supplier', 'MU → AMD', 
     'Micron supplies memory for AMD systems'),
    ('Micron', 'MU', 'Intel', 'INTC', 'Supplier/Partner', 'MU ↔ INTC', 
     'Memory partnerships and supply'),
]


def main():
    """Main function to generate the innovation companies relationships CSV."""
    
    print("=" * 80)
    print("GENERATING TOP 25 INNOVATION COMPANIES RELATIONSHIPS")
    print("=" * 80)
    
    # Ensure output directory exists
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    
    # Show the top 25 companies
    print("\n📋 TOP 25 INNOVATION COMPANIES:")
    print("-" * 40)
    for i, ticker in enumerate(TOP_25_TICKERS, 1):
        print(f"   {i:2}. {ticker:6} - {COMPANY_NAMES[ticker]}")
    
    # Create DataFrame from relationships
    columns = [
        'Company_1', 'Ticker_1', 'Company_2', 'Ticker_2', 
        'Relationship_Type', 'Direction', 'Description'
    ]
    df = pd.DataFrame(RELATIONSHIPS, columns=columns)
    
    # Save to CSV
    df.to_csv(OUTPUT_FILE, index=False)
    
    print(f"\n💾 Saved: {OUTPUT_FILE}")
    print(f"   Total relationships: {len(df)}")
    
    # Statistics
    print("\n📊 RELATIONSHIP STATISTICS:")
    print("-" * 40)
    print("\nBy Relationship Type:")
    print(df['Relationship_Type'].value_counts().to_string())
    
    print("\n\nCompanies with Most Connections:")
    all_companies = pd.concat([df['Company_1'], df['Company_2']])
    print(all_companies.value_counts().head(10).to_string())
    
    # Show NVIDIA's connections
    print("\n\n🟢 NVIDIA's Direct Connections:")
    nvidia_rels = df[(df['Ticker_1'] == 'NVDA') | (df['Ticker_2'] == 'NVDA')]
    for _, row in nvidia_rels.iterrows():
        other = row['Company_2'] if row['Ticker_1'] == 'NVDA' else row['Company_1']
        print(f"   • {other}: {row['Relationship_Type']} - {row['Description'][:50]}...")
    
    print("\n" + "=" * 80)
    print("SAMPLE RELATIONSHIPS:")
    print("=" * 80)
    print(df[['Company_1', 'Company_2', 'Relationship_Type', 'Description']].head(15).to_string(index=False))
    print("=" * 80)


if __name__ == '__main__':
    main()




