"""
Generate Advanced Visualizations for Innovation Sector Event Analysis
======================================================================

This script generates three advanced visualizations:
1. Bubble Chart: 30-day vs 90-day returns (identifies consistent performers)
2. Heatmap: Events × Companies return matrix
3. Sankey Diagram: Events → Primary Beneficiaries flow

Output:
- Plotly HTML files (interactive, dark theme)
- Flourish-ready CSV files

Usage:
    python src/scripts/tech_com/generate_advanced_visualizations.py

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
# Path: src/scripts/tech_com/generate_advanced_visualizations.py -> need 4 parents to reach project root
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent.parent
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
OUTPUT_DIR = 'data/innovation_sector_exports/advanced_visualizations'
FLOURISH_DIR = 'data/innovation_sector_exports/flourish_advanced'
COMPANIES_FILE = 'data/nvidia_event_exports/14_top25_innovation_companies.csv'
START_DATE = '2005-06-01'  # Before earliest event (Amazon S3 Launch March 2006)
WINDOW_DAYS_30 = 30
WINDOW_DAYS_90 = 90
AI_ERA_START = '2022-01-01'

# =============================================================================
# INNOVATION EVENTS DEFINITION (12 Major Innovation Events)
# =============================================================================
INNOVATION_EVENTS = {
    'Amazon S3 Launch': {
        'date': '2006-03-14',
        'description': 'Amazon Web Services launched S3 (Simple Storage Service), the first major AWS service that pioneered cloud storage infrastructure.',
        'domain': 'Cloud Computing',
        'primary_beneficiaries': ['AMZN', 'MSFT', 'GOOGL', 'ORCL'],
        'icon': '☁️'
    },
    'ASML First EUV Tools': {
        'date': '2006-08-29',
        'description': 'ASML shipped the first Extreme Ultraviolet (EUV) lithography tools to research labs, enabling the next-gen semiconductor manufacturing.',
        'domain': 'Semiconductor Equipment',
        'primary_beneficiaries': ['ASML', 'TSM', 'INTC', 'NVDA'],
        'icon': '🔬'
    },
    'iPhone Launch': {
        'date': '2007-06-29',
        'description': 'Apple released the first iPhone, combining a phone, widescreen iPod, and internet device into one revolutionary product.',
        'domain': 'Mobile/Smartphone',
        'primary_beneficiaries': ['AAPL', 'QCOM', 'TSM', 'AVGO'],
        'icon': '📱'
    },
    'Google Chrome Beta Launch': {
        'date': '2008-09-02',
        'description': 'Google released Chrome browser beta, introducing V8 JavaScript engine and multi-process architecture that revolutionized web browsing.',
        'domain': 'Web Platform',
        'primary_beneficiaries': ['GOOGL', 'MSFT', 'AAPL', 'META'],
        'icon': '🌐'
    },
    'Microsoft Azure Launch': {
        'date': '2010-02-01',
        'description': 'Microsoft launched Windows Azure (now Microsoft Azure), entering the cloud computing market and establishing enterprise cloud presence.',
        'domain': 'Cloud Computing',
        'primary_beneficiaries': ['MSFT', 'AMZN', 'GOOGL', 'ORCL'],
        'icon': '☁️'
    },
    'iPhone 5S Touch ID': {
        'date': '2013-09-20',
        'description': 'Apple released iPhone 5S featuring Touch ID, the first fingerprint sensor integrated into a smartphone home button.',
        'domain': 'Mobile Security',
        'primary_beneficiaries': ['AAPL', 'QCOM', 'TSM', 'AVGO'],
        'icon': '👆'
    },
    'TensorFlow Open-Sourced': {
        'date': '2015-11-09',
        'description': 'Google open-sourced TensorFlow, its machine learning framework, democratizing AI development and becoming the industry standard.',
        'domain': 'AI/Machine Learning',
        'primary_beneficiaries': ['GOOGL', 'NVDA', 'AMD', 'MSFT'],
        'icon': '🧠'
    },
    'Armv9 Architecture Introduced': {
        'date': '2021-03-30',
        'description': 'ARM introduced the Armv9 architecture, the next-generation CPU instruction set architecture featuring enhanced AI and security capabilities.',
        'domain': 'Semiconductor Architecture',
        'primary_beneficiaries': ['ARM', 'AAPL', 'QCOM', 'TSM'],
        'icon': '⚙️'
    },
    'Meta LLaMA Release': {
        'date': '2023-02-24',
        'description': 'Meta released LLaMA, democratizing AI development with open-source large language models.',
        'domain': 'Open Source AI',
        'primary_beneficiaries': ['META', 'NVDA', 'AMD'],
        'icon': '🦙'
    },
    'GPT-4 Release': {
        'date': '2023-03-14',
        'description': 'OpenAI released GPT-4 with improved reasoning capabilities, marking a major leap in AI.',
        'domain': 'Generative AI',
        'primary_beneficiaries': ['MSFT', 'NVDA', 'PLTR'],
        'icon': '🤖'
    },
    'Microsoft Copilot Announcement': {
        'date': '2023-03-16',
        'description': 'Microsoft announced Microsoft 365 Copilot with GPT-4 integration into Office suite.',
        'domain': 'Enterprise AI',
        'primary_beneficiaries': ['MSFT', 'NVDA', 'CRM'],
        'icon': '💼'
    },
    'Vision Pro Announcement': {
        'date': '2023-06-05',
        'description': 'Apple unveiled Vision Pro spatial computer at WWDC 2023, entering spatial computing.',
        'domain': 'Spatial Computing',
        'primary_beneficiaries': ['AAPL', 'TSM', 'QCOM'],
        'icon': '🥽'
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
    
    return window_data


def create_bubble_chart(bubble_df: pd.DataFrame, output_dir: str) -> None:
    """Create bubble chart: 30-day vs 90-day returns."""
    print("\n📊 Creating Bubble Chart: 30-Day vs 90-Day Returns...")
    
    fig_bubble = go.Figure()
    
    # Color mapping for consistency categories
    consistency_colors = {
        'Consistent Winner': COLORS[3],      # Teal
        'Consistent Loser': COLORS[2],       # Red
        'Mixed Performance': COLORS[1]       # Blue
    }
    
    for consistency in ['Consistent Winner', 'Mixed Performance', 'Consistent Loser']:
        df_subset = bubble_df[bubble_df['Consistency'] == consistency]
        if len(df_subset) > 0:
            fig_bubble.add_trace(
                go.Scatter(
                    x=df_subset['Avg_30d_Return'],
                    y=df_subset['Avg_90d_Return'],
                    mode='markers+text',
                    name=consistency,
                    text=df_subset['Ticker'],
                    textposition='top center',
                    textfont=dict(color=DARK_TEXT, size=9),
                    marker=dict(
                        size=df_subset['Bubble_Size'] / 3,
                        color=consistency_colors[consistency],
                        opacity=0.7,
                        line=dict(color='white', width=1)
                    ),
                    customdata=df_subset[['Company_Name', 'Total_AI_Era_Return']].values,
                    hovertemplate=(
                        "<b>%{text}</b> (%{customdata[0]})<br>" +
                        "Avg 30-Day Return: %{x:.1f}%<br>" +
                        "Avg 90-Day Return: %{y:.1f}%<br>" +
                        "Total AI Era Return: %{customdata[1]:.1f}%<br>" +
                        "<extra></extra>"
                    ),
                )
            )
    
    # Add quadrant lines
    fig_bubble.add_hline(y=0, line_dash="dot", line_color="rgba(255,255,255,0.4)")
    fig_bubble.add_vline(x=0, line_dash="dot", line_color="rgba(255,255,255,0.4)")
    
    # Add quadrant labels
    x_max = bubble_df['Avg_30d_Return'].max()
    x_min = bubble_df['Avg_30d_Return'].min()
    y_max = bubble_df['Avg_90d_Return'].max()
    y_min = bubble_df['Avg_90d_Return'].min()
    
    fig_bubble.add_annotation(x=x_max*0.7, y=y_max*0.9,
                             text="🚀 Consistent Winners", showarrow=False, 
                             font=dict(color=COLORS[3], size=12))
    fig_bubble.add_annotation(x=x_min*0.7, y=y_min*0.9,
                             text="📉 Consistent Losers", showarrow=False, 
                             font=dict(color=COLORS[2], size=12))
    fig_bubble.add_annotation(x=x_max*0.7, y=y_min*0.5,
                             text="⚡ Short-term Gainers", showarrow=False, 
                             font=dict(color=COLORS[0], size=11))
    fig_bubble.add_annotation(x=x_min*0.7, y=y_max*0.5,
                             text="🐢 Slow Burners", showarrow=False, 
                             font=dict(color=COLORS[4], size=11))
    
    fig_bubble.update_layout(**get_dark_layout())
    fig_bubble.update_layout(
        title=dict(
            text=f"Innovation Companies: Short-Term vs Long-Term Event Response<br><sup style='color:{DARK_MUTED}'>Bubble size = Total AI Era Return | Avg returns across all events</sup>",
            font=dict(size=18)
        ),
        xaxis_title="Average 30-Day Return (%)",
        yaxis_title="Average 90-Day Return (%)",
        height=700,
        width=1000,
        legend=dict(
            title=dict(text="Performance Category", font=dict(color=DARK_TEXT)),
            x=0.02, y=0.98,
            bgcolor='rgba(13,16,36,0.9)',
            bordercolor='rgba(255,255,255,0.08)',
        ),
    )
    
    output_file = f'{output_dir}/plotly_bubble_chart.html'
    fig_bubble.write_html(output_file, include_plotlyjs='cdn')
    print(f"   ✓ Saved: {output_file}")


def create_heatmap(heatmap_df: pd.DataFrame, output_dir: str) -> None:
    """Create heatmap: Events × Companies return matrix."""
    print("\n📊 Creating Heatmap: Event Impact Matrix...")
    
    # Custom diverging colorscale
    colorscale = [
        [0.0, '#ff6b6b'],
        [0.3, '#c0392b'],
        [0.5, '#0d1024'],
        [0.7, '#27ae60'],
        [1.0, '#55efc4'],
    ]
    
    fig_heatmap = go.Figure(data=go.Heatmap(
        z=heatmap_df.values,
        x=heatmap_df.columns.tolist(),
        y=heatmap_df.index.tolist(),
        colorscale=colorscale,
        zmid=0,
        text=np.round(heatmap_df.values, 1),
        texttemplate="%{text:.1f}",
        textfont=dict(size=9, color='white'),
        hovertemplate="<b>%{y}</b><br>Company: %{x}<br>30-Day Return: %{z:.2f}%<extra></extra>",
        colorbar=dict(
            title=dict(text="30-Day Return (%)", font=dict(color=DARK_TEXT)),
            tickfont=dict(color=DARK_MUTED),
            bgcolor='rgba(0,0,0,0)',
        )
    ))
    
    fig_heatmap.update_layout(**get_dark_layout())
    fig_heatmap.update_layout(
        title=dict(
            text=f"Event Impact Matrix: 30-Day Returns by Event and Company<br><sup style='color:{DARK_MUTED}'>Green = Positive Return | Red = Negative Return | Sorted by average performance</sup>",
            font=dict(size=18)
        ),
        xaxis_title="Company",
        yaxis_title="Event",
        height=600,
        width=1400,
        margin=dict(l=250, r=80, t=100, b=100),
        xaxis=dict(tickangle=45, tickfont=dict(color=DARK_MUTED, size=10)),
        yaxis=dict(tickfont=dict(color=DARK_MUTED, size=10)),
    )
    
    output_file = f'{output_dir}/plotly_event_heatmap.html'
    fig_heatmap.write_html(output_file, include_plotlyjs='cdn')
    print(f"   ✓ Saved: {output_file}")


def create_sankey_diagram(sankey_data: dict, output_dir: str) -> None:
    """Create sankey diagram: Events → Primary Beneficiaries flow."""
    print("\n📊 Creating Sankey Diagram: Event Benefits Flow...")
    
    fig_sankey = go.Figure(data=[go.Sankey(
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
    
    fig_sankey.update_layout(**get_dark_layout())
    fig_sankey.update_layout(
        title=dict(
            text=f"Event Benefits Flow: AI Events → Primary Beneficiaries<br><sup style='color:{DARK_MUTED}'>Flow width = Return magnitude | Green = Positive | Red = Negative</sup>",
            font=dict(size=18)
        ),
        height=700,
        width=1200,
        margin=dict(l=20, r=20, t=100, b=20),
    )
    
    output_file = f'{output_dir}/plotly_sankey_beneficiaries.html'
    fig_sankey.write_html(output_file, include_plotlyjs='cdn')
    print(f"   ✓ Saved: {output_file}")


def main():
    """Main function to generate advanced visualizations."""
    
    print("=" * 80)
    print("GENERATING ADVANCED VISUALIZATIONS")
    print("Bubble Chart | Heatmap | Sankey Diagram")
    print("=" * 80)
    
    # Create output directories
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    os.makedirs(FLOURISH_DIR, exist_ok=True)
    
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
    # STEP 3: Extract event windows (30-day and 90-day)
    # =========================================================================
    print("\n📊 Extracting event windows...")
    
    all_event_windows_30 = {}
    all_event_windows_90 = {}
    
    for event_name, event_info in INNOVATION_EVENTS.items():
        print(f"\n   {event_info['icon']} {event_name}")
        
        windows_30 = {}
        windows_90 = {}
        
        for ticker, df in all_stock_data.items():
            w30 = extract_event_window(df, event_info['date'], WINDOW_DAYS_30)
            w90 = extract_event_window(df, event_info['date'], WINDOW_DAYS_90)
            
            if w30 is not None:
                windows_30[ticker] = w30
            if w90 is not None:
                windows_90[ticker] = w90
        
        all_event_windows_30[event_name] = windows_30
        all_event_windows_90[event_name] = windows_90
        print(f"      30-day: {len(windows_30)} | 90-day: {len(windows_90)} companies")
    
    # =========================================================================
    # STEP 4: Calculate AI Era Returns
    # =========================================================================
    print("\n📈 Calculating AI Era returns...")
    
    ai_era_returns = []
    for ticker, df in all_stock_data.items():
        era_data = df[df['Date'] >= AI_ERA_START].copy()
        if len(era_data) > 0:
            start_price = era_data['Close'].iloc[0]
            end_price = era_data['Close'].iloc[-1]
            total_return = ((end_price / start_price) - 1) * 100
            
            company_name = companies_df[companies_df['Ticker'] == ticker]['Company_Name'].values
            company_name = company_name[0] if len(company_name) > 0 else ticker
            
            ai_era_returns.append({
                'Ticker': ticker,
                'Company_Name': company_name,
                'Total_Return_Pct': total_return
            })
    
    ai_era_df = pd.DataFrame(ai_era_returns)
    print(f"   ✓ Calculated returns for {len(ai_era_df)} companies")
    
    # =========================================================================
    # STEP 5: Prepare Bubble Chart Data
    # =========================================================================
    print("\n📊 Preparing Bubble Chart data...")
    
    bubble_data = []
    
    for ticker in tickers:
        if ticker not in all_stock_data:
            continue
            
        company_name = companies_df[companies_df['Ticker'] == ticker]['Company_Name'].values
        company_name = company_name[0] if len(company_name) > 0 else ticker
        
        returns_30d = []
        returns_90d = []
        
        for event_name in INNOVATION_EVENTS.keys():
            # 30-day returns
            windows_30 = all_event_windows_30.get(event_name, {})
            if ticker in windows_30:
                w = windows_30[ticker]
                t30 = w[w['t'] == 30]
                if len(t30) > 0:
                    returns_30d.append(t30['Cumulative_Return'].values[0])
            
            # 90-day returns
            windows_90 = all_event_windows_90.get(event_name, {})
            if ticker in windows_90:
                w = windows_90[ticker]
                t90 = w[w['t'] >= 85]
                if len(t90) > 0:
                    returns_90d.append(t90['Cumulative_Return'].iloc[-1])
        
        # Get AI era total return
        ai_era_return = ai_era_df[ai_era_df['Ticker'] == ticker]['Total_Return_Pct'].values
        total_return = ai_era_return[0] if len(ai_era_return) > 0 else 0
        
        if returns_30d and returns_90d:
            avg_30 = np.mean(returns_30d)
            avg_90 = np.mean(returns_90d)
            
            # Classify performance
            if avg_30 > 5 and avg_90 > 10:
                consistency = 'Consistent Winner'
            elif avg_30 < -5 and avg_90 < -10:
                consistency = 'Consistent Loser'
            else:
                consistency = 'Mixed Performance'
            
            bubble_data.append({
                'Ticker': ticker,
                'Company_Name': company_name,
                'Avg_30d_Return': avg_30,
                'Avg_90d_Return': avg_90,
                'Total_AI_Era_Return': total_return,
                'Bubble_Size': abs(total_return) + 10,
                'Consistency': consistency
            })
    
    bubble_df = pd.DataFrame(bubble_data)
    print(f"   ✓ Bubble data for {len(bubble_df)} companies")
    
    # =========================================================================
    # STEP 6: Prepare Heatmap Data
    # =========================================================================
    print("\n📊 Preparing Heatmap data...")
    
    heatmap_data = []
    for event_name in INNOVATION_EVENTS.keys():
        windows = all_event_windows_30.get(event_name, {})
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
    
    event_names = list(INNOVATION_EVENTS.keys())
    beneficiary_tickers = list(set(
        ticker for info in INNOVATION_EVENTS.values() 
        for ticker in info['primary_beneficiaries']
    ))
    all_nodes = event_names + beneficiary_tickers
    
    node_colors = [COLORS[i % len(COLORS)] for i in range(len(event_names))] + \
                  [COLORS_EXTENDED[i % len(COLORS_EXTENDED)] for i in range(len(beneficiary_tickers))]
    
    sankey_sources = []
    sankey_targets = []
    sankey_values = []
    sankey_colors = []
    
    for event_idx, (event_name, event_info) in enumerate(INNOVATION_EVENTS.items()):
        windows = all_event_windows_30.get(event_name, {})
        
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
                        sankey_colors.append('rgba(78, 205, 196, 0.6)')  # Teal
                    else:
                        sankey_colors.append('rgba(255, 107, 107, 0.6)')  # Red
    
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
        'Color': ['Positive Impact (+)' if c.startswith('rgba(78') else 'Negative Impact (-)' for c in sankey_colors]
    })
    sankey_export.to_csv(f'{FLOURISH_DIR}/sankey_event_beneficiaries.csv', index=False)
    print(f"   ✓ {FLOURISH_DIR}/sankey_event_beneficiaries.csv")
    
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
    print("   • bubble_chart_data.csv")
    print("   • heatmap_event_company.csv")
    print("   • sankey_event_beneficiaries.csv")
    
    print("\n" + "=" * 80)
    print("📋 FLOURISH USAGE GUIDE:")
    print("=" * 80)
    print("""
BUBBLE CHART (Flourish Scatter):
  File: bubble_chart_data.csv
  X: Avg_30d_Return
  Y: Avg_90d_Return
  Size: Bubble_Size
  Color: Consistency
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
""")
    print("=" * 80)


if __name__ == '__main__':
    main()
