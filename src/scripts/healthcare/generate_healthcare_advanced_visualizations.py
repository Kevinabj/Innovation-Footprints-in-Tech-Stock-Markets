"""
Generate Advanced Visualizations for Healthcare Sector Event Analysis
======================================================================

This script generates:
1. Bubble Chart: Event response vs long-term performance
2. Heatmap: Events × Companies return matrix
3. Sankey Diagram: Events → Primary Beneficiaries flow

Output:
- Plotly HTML files (interactive, dark theme)
- Flourish-ready CSV files

Usage:
    python src/scripts/healthcare/generate_healthcare_advanced_visualizations.py

Requirements:
    - pandas, numpy, yfinance
    - plotly
    - src/utils/plot_colors.py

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

# Add project root to path for imports
PROJECT_ROOT = Path(__file__).parent.parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import plotly.graph_objects as go
from plotly.subplots import make_subplots

# Import color palette
from src.utils.plot_colors import (
    COLORS, COLORS_EXTENDED, DARK_BG, DARK_PANEL, DARK_TEXT, DARK_MUTED, 
    DARK_GRID, DARK_ZEROLINE, get_dark_layout
)

# =============================================================================
# CONFIGURATION
# =============================================================================
OUTPUT_DIR = 'data/healthcare_sector_exports/advanced_visualizations'
FLOURISH_DIR = 'data/healthcare_sector_exports/flourish_advanced'
COMPANIES_FILE = 'data/healthcare_sector_exports/01_top25_healthcare_companies.csv'
START_DATE = '2019-01-01'
WINDOW_DAYS_30 = 30
WINDOW_DAYS_90 = 90
HEALTHCARE_ERA_START = '2020-01-01'

# =============================================================================
# HEALTHCARE INNOVATIONS DEFINITION
# =============================================================================
DRUG_INNOVATIONS = {
    'First mRNA Vaccine (Comirnaty)': {
        'date': '2020-12-11',
        'description': 'FDA approves Pfizer-BioNTech Comirnaty, first-ever mRNA vaccine.',
        'domain': 'Vaccine Technology',
        'innovation_type': 'Platform Technology',
        'primary_beneficiaries': ['PFE', 'JNJ', 'MRK', 'GSK'],
        'icon': '💉'
    },
    'Wegovy GLP-1 Weight Loss Launch': {
        'date': '2021-06-04',
        'description': 'FDA approves Novo Nordisk Wegovy, first GLP-1 for chronic weight management.',
        'domain': 'Obesity Treatment',
        'innovation_type': 'Drug Launch',
        'primary_beneficiaries': ['NVO', 'LLY', 'AMGN'],
        'icon': '💊'
    },
    'Paxlovid Oral Antiviral Launch': {
        'date': '2021-12-22',
        'description': 'FDA authorizes Pfizer Paxlovid, first oral at-home COVID treatment.',
        'domain': 'Antiviral Treatment',
        'innovation_type': 'Drug Launch',
        'primary_beneficiaries': ['PFE', 'MRK', 'GILD'],
        'icon': '💊'
    },
    'Mounjaro (Tirzepatide) Launch': {
        'date': '2022-05-13',
        'description': 'FDA approves Eli Lilly Mounjaro, first dual GIP/GLP-1 receptor agonist.',
        'domain': 'Diabetes/Obesity',
        'innovation_type': 'Drug Launch',
        'primary_beneficiaries': ['LLY', 'NVO', 'AMGN'],
        'icon': '💊'
    },
    'Leqembi Alzheimer Approval': {
        'date': '2023-01-06',
        'description': 'FDA grants accelerated approval to Leqembi, first drug to slow Alzheimer progression.',
        'domain': 'Neurology',
        'innovation_type': 'Drug Launch',
        'primary_beneficiaries': ['LLY', 'ABBV', 'REGN', 'BMY'],
        'icon': '🧠'
    },
    'Zepbound Obesity Drug Launch': {
        'date': '2023-11-08',
        'description': 'FDA approves Eli Lilly Zepbound (tirzepatide) for obesity.',
        'domain': 'Obesity Treatment',
        'innovation_type': 'Drug Launch',
        'primary_beneficiaries': ['LLY', 'NVO', 'AMGN', 'VRTX'],
        'icon': '💊'
    },
    'Casgevy CRISPR Therapy Approval': {
        'date': '2023-12-08',
        'description': 'FDA approves first CRISPR gene-editing therapy for sickle cell disease.',
        'domain': 'Gene Therapy',
        'innovation_type': 'Platform Technology',
        'primary_beneficiaries': ['VRTX', 'REGN', 'ABBV', 'BMY'],
        'icon': '🧬'
    }
}

TECH_INNOVATIONS = {
    'AlphaFold 2 Breakthrough': {
        'date': '2020-11-30',
        'description': 'DeepMind AlphaFold 2 solves protein folding problem with atomic accuracy.',
        'domain': 'AI Drug Discovery',
        'innovation_type': 'AI Breakthrough',
        'primary_beneficiaries': ['TMO', 'DHR', 'ABT'],
        'icon': '🔬'
    },
    'GPT-4 Medical AI Release': {
        'date': '2023-03-14',
        'description': 'GPT-4 passes medical licensing exams, enables advanced medical image analysis.',
        'domain': 'Medical AI',
        'innovation_type': 'AI Breakthrough',
        'primary_beneficiaries': ['UNH', 'TMO', 'DHR', 'ABT'],
        'icon': '🤖'
    },
    'Da Vinci 5 Surgical Robot Launch': {
        'date': '2024-03-14',
        'description': 'Intuitive Surgical launches Da Vinci 5, next-gen robotic surgery system.',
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
    
    actual_event_date = df.loc[event_idx, 'Date']
    window_data['t'] = range(
        -len(window_data[window_data['Date'] <= actual_event_date]) + 1,
        len(window_data[window_data['Date'] > actual_event_date]) + 1
    )
    
    event_close = window_data[window_data['t'] == 0]['Close'].values[0]
    window_data['Cumulative_Return'] = ((window_data['Close'] / event_close) - 1) * 100
    window_data['Normalized_Price'] = (window_data['Close'] / event_close) * 100
    
    return window_data


def create_bubble_chart(bubble_df: pd.DataFrame, output_dir: str) -> None:
    """Create bubble chart: Event response vs long-term performance."""
    print("\n📊 Creating Bubble Chart...")
    
    fig = go.Figure()
    
    consistency_colors = {
        'Consistent Winner': COLORS[3],
        'Consistent Loser': COLORS[2],
        'Mixed Performance': COLORS[1]
    }
    
    for consistency in ['Consistent Winner', 'Mixed Performance', 'Consistent Loser']:
        df_subset = bubble_df[bubble_df['Consistency'] == consistency]
        if len(df_subset) > 0:
            fig.add_trace(
                go.Scatter(
                    x=df_subset['Avg_30d_Return'],
                    y=df_subset['Total_Return'],
                    mode='markers+text',
                    name=consistency,
                    text=df_subset['Ticker'],
                    textposition='top center',
                    textfont=dict(color=DARK_TEXT, size=9),
                    marker=dict(
                        size=df_subset['Bubble_Size'] / 4,
                        color=consistency_colors[consistency],
                        opacity=0.7,
                        line=dict(color='white', width=1)
                    ),
                    customdata=df_subset[['Company_Name', 'Industry']].values,
                    hovertemplate=(
                        "<b>%{text}</b><br>%{customdata[0]}<br>" +
                        "Industry: %{customdata[1]}<br>" +
                        "Avg 30-Day Return: %{x:.1f}%<br>" +
                        "Total Return: %{y:.1f}%<br><extra></extra>"
                    ),
                )
            )
    
    fig.add_hline(y=0, line_dash="dot", line_color="rgba(255,255,255,0.4)")
    fig.add_vline(x=0, line_dash="dot", line_color="rgba(255,255,255,0.4)")
    
    fig.update_layout(**get_dark_layout())
    fig.update_layout(
        title=dict(
            text=f"Healthcare Companies: Event Response vs Long-term Performance<br><sup style='color:{DARK_MUTED}'>Bubble size = Total Return magnitude | X = Avg 30-day event return</sup>",
            font=dict(size=18)
        ),
        xaxis_title="Average 30-Day Event Return (%)",
        yaxis_title="Total Return Since 2020 (%)",
        height=700,
        width=1000,
        legend=dict(
            title=dict(text="Performance Category", font=dict(color=DARK_TEXT)),
            x=0.02, y=0.98,
            bgcolor='rgba(13,16,36,0.9)', bordercolor='rgba(255,255,255,0.08)',
        ),
    )
    
    output_file = f'{output_dir}/plotly_bubble_chart.html'
    fig.write_html(output_file, include_plotlyjs='cdn')
    print(f"   ✓ Saved: {output_file}")


def create_heatmap(heatmap_df: pd.DataFrame, output_dir: str) -> None:
    """Create heatmap: Events × Companies return matrix."""
    print("\n📊 Creating Heatmap...")
    
    colorscale = [
        [0.0, '#ff6b6b'],
        [0.3, '#c0392b'],
        [0.5, '#0d1024'],
        [0.7, '#27ae60'],
        [1.0, '#55efc4'],
    ]
    
    fig = go.Figure(data=go.Heatmap(
        z=heatmap_df.values,
        x=heatmap_df.columns.tolist(),
        y=heatmap_df.index.tolist(),
        colorscale=colorscale,
        zmid=0,
        text=np.round(heatmap_df.values, 1),
        texttemplate="%{text:.1f}",
        textfont=dict(size=8, color='white'),
        hovertemplate="<b>%{y}</b><br>Company: %{x}<br>30-Day Return: %{z:.2f}%<extra></extra>",
        colorbar=dict(
            title=dict(text="30-Day Return (%)", font=dict(color=DARK_TEXT)),
            tickfont=dict(color=DARK_MUTED),
        )
    ))
    
    fig.update_layout(**get_dark_layout())
    fig.update_layout(
        title=dict(
            text=f"Healthcare Event Impact Matrix<br><sup style='color:{DARK_MUTED}'>30-Day Returns by Event and Company | Green = Positive | Red = Negative</sup>",
            font=dict(size=18)
        ),
        xaxis_title="Company",
        yaxis_title="Event",
        height=650,
        width=1400,
        margin=dict(l=300, r=80, t=100, b=100),
        xaxis=dict(tickangle=45, tickfont=dict(color=DARK_MUTED, size=10)),
        yaxis=dict(tickfont=dict(color=DARK_MUTED, size=9)),
    )
    
    output_file = f'{output_dir}/plotly_event_heatmap.html'
    fig.write_html(output_file, include_plotlyjs='cdn')
    print(f"   ✓ Saved: {output_file}")


def create_sankey_diagram(sankey_data: dict, output_dir: str) -> None:
    """Create sankey diagram: Events → Primary Beneficiaries flow."""
    print("\n📊 Creating Sankey Diagram...")
    
    fig = go.Figure(data=[go.Sankey(
        node=dict(
            pad=20,
            thickness=25,
            line=dict(color=DARK_BG, width=1),
            label=sankey_data['all_nodes'],
            color=sankey_data['node_colors'],
            hovertemplate='%{label}<extra></extra>',
        ),
        link=dict(
            source=sankey_data['sources'],
            target=sankey_data['targets'],
            value=sankey_data['values'],
            color=sankey_data['link_colors'],
            hovertemplate='%{source.label} → %{target.label}<br>Return magnitude: %{value:.1f}%<extra></extra>',
        )
    )])
    
    fig.update_layout(**get_dark_layout())
    fig.update_layout(
        title=dict(
            text=f"Healthcare Event Benefits Flow<br><sup style='color:{DARK_MUTED}'>Innovation Events → Primary Beneficiaries | Green = Positive | Red = Negative</sup>",
            font=dict(size=18)
        ),
        height=700,
        width=1200,
        margin=dict(l=20, r=20, t=100, b=20),
    )
    
    output_file = f'{output_dir}/plotly_sankey_beneficiaries.html'
    fig.write_html(output_file, include_plotlyjs='cdn')
    print(f"   ✓ Saved: {output_file}")


def main():
    """Main function to generate advanced visualizations."""
    
    print("=" * 80)
    print("GENERATING ADVANCED VISUALIZATIONS - HEALTHCARE SECTOR")
    print("Bubble Chart | Heatmap | Sankey Diagram")
    print("=" * 80)
    
    # Create output directories
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    os.makedirs(FLOURISH_DIR, exist_ok=True)
    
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
    # STEP 3: Extract event windows (30-day)
    # =========================================================================
    print("\n📊 Extracting event windows...")
    
    all_event_windows = {}
    
    for event_name, event_info in ALL_INNOVATIONS.items():
        print(f"\n   {event_info['icon']} {event_name}")
        
        windows = {}
        for ticker, df in all_stock_data.items():
            w = extract_event_window(df, event_info['date'], WINDOW_DAYS_30)
            if w is not None:
                windows[ticker] = w
        
        all_event_windows[event_name] = windows
        print(f"      ✓ {len(windows)} companies")
    
    # =========================================================================
    # STEP 4: Calculate era returns
    # =========================================================================
    print("\n📈 Calculating healthcare era returns...")
    
    era_returns = []
    for ticker, df in all_stock_data.items():
        era_data = df[df['Date'] >= HEALTHCARE_ERA_START].copy()
        if len(era_data) > 0:
            start_price = era_data['Close'].iloc[0]
            end_price = era_data['Close'].iloc[-1]
            total_return = ((end_price / start_price) - 1) * 100
            
            company_name = companies_df[companies_df['Ticker'] == ticker]['Company_Name'].values
            company_name = company_name[0] if len(company_name) > 0 else ticker
            
            industry = companies_df[companies_df['Ticker'] == ticker]['Industry'].values
            industry = industry[0] if len(industry) > 0 else 'Unknown'
            
            era_returns.append({
                'Ticker': ticker,
                'Company_Name': company_name,
                'Industry': industry,
                'Total_Return_Pct': total_return
            })
    
    era_df = pd.DataFrame(era_returns)
    print(f"   ✓ Calculated returns for {len(era_df)} companies")
    
    # =========================================================================
    # STEP 5: Prepare Bubble Chart Data
    # =========================================================================
    print("\n📊 Preparing Bubble Chart data...")
    
    bubble_data = []
    
    for ticker in tickers:
        if ticker not in all_stock_data:
            continue
        
        company_row = era_df[era_df['Ticker'] == ticker]
        if len(company_row) == 0:
            continue
        
        company_name = company_row['Company_Name'].values[0]
        industry = company_row['Industry'].values[0]
        total_return = company_row['Total_Return_Pct'].values[0]
        
        # Calculate average 30-day returns across all events
        returns_30d = []
        for event_name in ALL_INNOVATIONS.keys():
            windows = all_event_windows.get(event_name, {})
            if ticker in windows:
                w = windows[ticker]
                t30 = w[w['t'] == 30]
                if len(t30) > 0:
                    returns_30d.append(t30['Cumulative_Return'].values[0])
        
        if returns_30d:
            avg_30 = np.mean(returns_30d)
            
            # Classify performance
            if avg_30 > 2 and total_return > 50:
                consistency = 'Consistent Winner'
            elif avg_30 < -2 and total_return < 0:
                consistency = 'Consistent Loser'
            else:
                consistency = 'Mixed Performance'
            
            bubble_data.append({
                'Ticker': ticker,
                'Company_Name': company_name,
                'Industry': industry,
                'Avg_30d_Return': avg_30,
                'Total_Return': total_return,
                'Bubble_Size': abs(total_return) + 20,
                'Consistency': consistency
            })
    
    bubble_df = pd.DataFrame(bubble_data)
    print(f"   ✓ Bubble data for {len(bubble_df)} companies")
    
    # =========================================================================
    # STEP 6: Prepare Heatmap Data
    # =========================================================================
    print("\n📊 Preparing Heatmap data...")
    
    heatmap_data = []
    for event_name in ALL_INNOVATIONS.keys():
        windows = all_event_windows.get(event_name, {})
        row = {'Event': event_name}
        for ticker in tickers:
            if ticker in windows:
                w = windows[ticker]
                t30 = w[w['t'] == 30]
                if len(t30) > 0:
                    row[ticker] = t30['Cumulative_Return'].values[0]
                else:
                    row[ticker] = np.nan
            else:
                row[ticker] = np.nan
        heatmap_data.append(row)
    
    heatmap_df = pd.DataFrame(heatmap_data).set_index('Event')
    
    # Sort columns by average return
    col_order = heatmap_df.mean().sort_values(ascending=False).index.tolist()
    heatmap_df = heatmap_df[col_order]
    
    # Sort rows by average impact
    row_order = heatmap_df.mean(axis=1).sort_values(ascending=False).index.tolist()
    heatmap_df = heatmap_df.loc[row_order]
    
    print(f"   ✓ Heatmap: {len(heatmap_df)} events × {len(heatmap_df.columns)} companies")
    
    # =========================================================================
    # STEP 7: Prepare Sankey Data
    # =========================================================================
    print("\n📊 Preparing Sankey data...")
    
    event_names = list(ALL_INNOVATIONS.keys())
    beneficiary_tickers = list(set(
        ticker for info in ALL_INNOVATIONS.values() 
        for ticker in info['primary_beneficiaries']
    ))
    all_nodes = event_names + beneficiary_tickers
    
    node_colors = [COLORS[i % len(COLORS)] for i in range(len(event_names))] + \
                  [COLORS_EXTENDED[i % len(COLORS_EXTENDED)] for i in range(len(beneficiary_tickers))]
    
    sankey_sources = []
    sankey_targets = []
    sankey_values = []
    sankey_colors = []
    
    for event_idx, (event_name, event_info) in enumerate(ALL_INNOVATIONS.items()):
        windows = all_event_windows.get(event_name, {})
        
        for ticker in event_info['primary_beneficiaries']:
            if ticker in windows:
                w = windows[ticker]
                t30 = w[w['t'] == 30]
                if len(t30) > 0:
                    return_val = t30['Cumulative_Return'].values[0]
                    sankey_sources.append(event_idx)
                    sankey_targets.append(len(event_names) + beneficiary_tickers.index(ticker))
                    sankey_values.append(max(abs(return_val), 2))
                    
                    if return_val > 0:
                        sankey_colors.append('rgba(78, 205, 196, 0.6)')
                    else:
                        sankey_colors.append('rgba(255, 107, 107, 0.6)')
    
    sankey_data = {
        'all_nodes': all_nodes,
        'node_colors': node_colors,
        'sources': sankey_sources,
        'targets': sankey_targets,
        'values': sankey_values,
        'link_colors': sankey_colors,
        'event_names': event_names,
        'beneficiary_tickers': beneficiary_tickers
    }
    
    print(f"   ✓ Sankey: {len(sankey_sources)} flows")
    
    # =========================================================================
    # STEP 8: Create Visualizations
    # =========================================================================
    print("\n" + "=" * 80)
    print("CREATING PLOTLY VISUALIZATIONS")
    print("=" * 80)
    
    create_bubble_chart(bubble_df, OUTPUT_DIR)
    create_heatmap(heatmap_df, OUTPUT_DIR)
    create_sankey_diagram(sankey_data, OUTPUT_DIR)
    
    # =========================================================================
    # STEP 9: Export Flourish CSVs
    # =========================================================================
    print("\n" + "=" * 80)
    print("EXPORTING FLOURISH-READY CSVs")
    print("=" * 80)
    
    # Bubble chart data
    bubble_df.to_csv(f'{FLOURISH_DIR}/bubble_chart_data.csv', index=False)
    print(f"   ✓ {FLOURISH_DIR}/bubble_chart_data.csv")
    
    # Heatmap data
    heatmap_export = heatmap_df.reset_index()
    heatmap_export.to_csv(f'{FLOURISH_DIR}/heatmap_event_company.csv', index=False)
    print(f"   ✓ {FLOURISH_DIR}/heatmap_event_company.csv")
    
    # Sankey data
    sankey_export = pd.DataFrame({
        'Source': [event_names[s] for s in sankey_sources],
        'Target': [beneficiary_tickers[t - len(event_names)] for t in sankey_targets],
        'Value': sankey_values,
        'Color': ['Positive' if c.startswith('rgba(78') else 'Negative' for c in sankey_colors]
    })
    sankey_export.to_csv(f'{FLOURISH_DIR}/sankey_event_beneficiaries.csv', index=False)
    print(f"   ✓ {FLOURISH_DIR}/sankey_event_beneficiaries.csv")
    
    # Event summary data
    event_summary = []
    for event_name, event_info in ALL_INNOVATIONS.items():
        windows = all_event_windows.get(event_name, {})
        returns = [w[w['t'] == 30]['Cumulative_Return'].values[0] for w in windows.values() if len(w[w['t'] == 30]) > 0]
        
        event_summary.append({
            'Event': event_name,
            'Date': event_info['date'],
            'Domain': event_info['domain'],
            'Type': event_info['innovation_type'],
            'Icon': event_info['icon'],
            'Avg_30d_Return': np.mean(returns) if returns else 0,
            'Median_30d_Return': np.median(returns) if returns else 0,
            'Best_Return': np.max(returns) if returns else 0,
            'Worst_Return': np.min(returns) if returns else 0,
            'Primary_Beneficiaries': ', '.join(event_info['primary_beneficiaries'])
        })
    
    event_summary_df = pd.DataFrame(event_summary)
    event_summary_df.to_csv(f'{FLOURISH_DIR}/event_summary.csv', index=False)
    print(f"   ✓ {FLOURISH_DIR}/event_summary.csv")
    
    # Era returns by company
    era_df.to_csv(f'{FLOURISH_DIR}/company_era_returns.csv', index=False)
    print(f"   ✓ {FLOURISH_DIR}/company_era_returns.csv")
    
    # =========================================================================
    # SUMMARY
    # =========================================================================
    print("\n" + "=" * 80)
    print("✅ ALL VISUALIZATIONS COMPLETE!")
    print("=" * 80)
    
    print(f"\n📁 Plotly HTML files: {OUTPUT_DIR}/")
    print("   • plotly_bubble_chart.html")
    print("   • plotly_event_heatmap.html")
    print("   • plotly_sankey_beneficiaries.html")
    
    print(f"\n📁 Flourish CSV files: {FLOURISH_DIR}/")
    print("   • bubble_chart_data.csv       - For Scatter/Bubble chart")
    print("   • heatmap_event_company.csv   - For Heatmap")
    print("   • sankey_event_beneficiaries.csv - For Sankey diagram")
    print("   • event_summary.csv           - Event statistics")
    print("   • company_era_returns.csv     - Company performance since 2020")
    
    print("\n" + "=" * 80)
    print("📋 FLOURISH USAGE GUIDE:")
    print("=" * 80)
    print("""
BUBBLE CHART (Flourish Scatter):
  File: bubble_chart_data.csv
  X: Avg_30d_Return
  Y: Total_Return
  Size: Bubble_Size
  Color: Consistency or Industry
  Name: Ticker

HEATMAP (Flourish Heatmap):
  File: heatmap_event_company.csv
  First column (Event) = Row labels
  Other columns = Matrix values
  
SANKEY (Flourish Sankey):
  File: sankey_event_beneficiaries.csv
  Source: Source
  Target: Target
  Value: Value
  Link color: Color

BAR CHART (Event Comparison):
  File: event_summary.csv
  Category: Event
  Value: Avg_30d_Return
  Color: Domain
""")
    print("=" * 80)


if __name__ == '__main__':
    main()
