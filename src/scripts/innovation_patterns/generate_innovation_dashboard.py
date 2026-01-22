"""
Generate Innovation Score Dashboard HTML
=========================================

This script generates a standalone HTML dashboard for analyzing innovation events.
The dashboard uses a dark theme matching the Jekyll website design.

Usage:
    python src/scripts/innovation_patterns/generate_innovation_dashboard.py
    python src/scripts/innovation_patterns/generate_innovation_dashboard.py --ticker AAPL --date 2023-06-05
    python src/scripts/innovation_patterns/generate_innovation_dashboard.py --ticker TSLA --date 2023-11-30 --output my_dashboard.html

Requirements:
    - pandas
    - numpy
    - plotly
    - yfinance
"""

import argparse
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.io as pio
import yfinance as yf
from datetime import datetime, timedelta
import os
import sys

# Fix encoding for Windows
if sys.platform == 'win32':
    sys.stdout.reconfigure(encoding='utf-8')

# =============================================================================
# DARK THEME COLOR PALETTE
# =============================================================================
COLORS = {
    'bg': '#050814',
    'panel': '#0d1024',
    'panel_alt': '#0f1530',
    'border': 'rgba(255, 255, 255, 0.08)',
    'accent': '#ffc46a',
    'muted': '#9fb0ff',
    'text': '#e8edff',
    'positive': '#4ade80',
    'negative': '#f87171',
}

# =============================================================================
# HELPER FUNCTIONS
# =============================================================================

def fetch_stock_data(ticker: str, start_date: str, end_date: str) -> pd.DataFrame:
    """Fetch stock data from Yahoo Finance."""
    try:
        stock = yf.Ticker(ticker)
        df = stock.history(start=start_date, end=end_date)
        df = df.reset_index()
        df['Date'] = pd.to_datetime(df['Date']).dt.tz_localize(None)
        return df
    except Exception as e:
        print(f"Error fetching {ticker}: {e}")
        return None


def extract_event_window(df: pd.DataFrame, event_date: datetime, window_days: int = 30):
    """Extract event window around a specific date."""
    if df is None or len(df) == 0:
        return None, "No data available"
    
    event_date = pd.to_datetime(event_date)
    df = df.sort_values('Date').reset_index(drop=True)
    
    # Find the event date index (or nearest trading day)
    df['date_diff'] = abs((df['Date'] - event_date).dt.days)
    event_idx = df['date_diff'].idxmin()
    actual_event_date = df.loc[event_idx, 'Date']
    
    status = ""
    if actual_event_date.date() != event_date.date():
        status = f"Note: Using nearest trading day {actual_event_date.date()} (original: {event_date.date()})"
    
    # Extract window
    start_idx = max(0, event_idx - window_days)
    end_idx = min(len(df) - 1, event_idx + window_days)
    
    if end_idx - start_idx < 10:
        return None, "Insufficient data around this date"
    
    window_data = df.iloc[start_idx:end_idx + 1].copy()
    
    # Add relative time index (t=0 at event)
    window_data['t'] = range(-(event_idx - start_idx), (end_idx - event_idx) + 1)
    
    # Calculate cumulative return from t=0
    event_close = window_data[window_data['t'] == 0]['Close'].values[0]
    window_data['Cumulative_Return_From_Event'] = ((window_data['Close'] / event_close) - 1) * 100
    
    # Calculate daily return
    window_data['Return'] = window_data['Close'].pct_change() * 100
    
    return window_data, status


def calculate_innovation_score(window_data: pd.DataFrame) -> dict:
    """Calculate innovation score for an event window."""
    if window_data is None or len(window_data) == 0:
        return {
            'score': 0,
            'category': 'No Data',
            'color': '#95a5a6',
            'metrics': {}
        }
    
    pre_event = window_data[window_data['t'] < 0]
    post_event = window_data[window_data['t'] > 0]
    event_day = window_data[window_data['t'] == 0]
    
    # Calculate metrics
    return_30d = post_event['Cumulative_Return_From_Event'].iloc[-1] if len(post_event) > 0 else 0
    event_day_return = event_day['Return'].iloc[0] if len(event_day) > 0 and not pd.isna(event_day['Return'].iloc[0]) else 0
    pre_vol = pre_event['Return'].std() if len(pre_event) > 1 else 0
    post_vol = post_event['Return'].std() if len(post_event) > 1 else 0
    
    # Volume change
    pre_vol_avg = pre_event['Volume'].mean() if 'Volume' in pre_event.columns and len(pre_event) > 0 else 1
    post_vol_avg = post_event['Volume'].mean() if 'Volume' in post_event.columns and len(post_event) > 0 else 1
    vol_change_pct = ((post_vol_avg / pre_vol_avg) - 1) * 100 if pre_vol_avg > 0 else 0
    
    # Calculate score
    score = 0
    
    # Component 1: Return magnitude (scale 0-30 points)
    score += np.clip(return_30d, -15, 30)
    
    # Component 2: Positive return bonus (20 points)
    if return_30d > 0:
        score += 20
    
    # Component 3: Momentum - did 30d return exceed event day? (15 points)
    if return_30d > event_day_return:
        score += 15
    
    # Component 4: Volatility stabilization (10 points if vol decreased)
    vol_change = post_vol - pre_vol if pre_vol > 0 else 0
    if vol_change < 0:
        score += 10
    elif vol_change < 0.5:
        score += 5
    
    # Component 5: Volume conviction (10 points for volume increase > 20%)
    if vol_change_pct > 20:
        score += 10
    elif vol_change_pct > 0:
        score += 5
    
    # Categorize with dark theme colors
    if score >= 60:
        category, color = 'Transformative', '#4ade80'
    elif score >= 40:
        category, color = 'Strong Innovation', '#60a5fa'
    elif score >= 20:
        category, color = 'Moderate', '#fbbf24'
    else:
        category, color = 'Weak/Negative', '#f87171'
    
    return {
        'score': score,
        'category': category,
        'color': color,
        'metrics': {
            'return_30d': return_30d,
            'event_day_return': event_day_return,
            'pre_volatility': pre_vol,
            'post_volatility': post_vol,
            'volume_change_pct': vol_change_pct
        }
    }


def generate_dashboard_html(ticker: str, event_date_str: str) -> str:
    """
    Generate a standalone HTML file with the dark-themed Innovation Score dashboard.
    
    Parameters:
    -----------
    ticker : str
        Stock ticker symbol (e.g., 'NVDA', 'AAPL')
    event_date_str : str
        Event date in YYYY-MM-DD format
        
    Returns:
    --------
    str : Complete HTML content
    """
    print(f"📊 Fetching data for {ticker}...")
    
    # Fetch data
    event_date = pd.to_datetime(event_date_str)
    start_date = event_date - timedelta(days=90)
    end_date = event_date + timedelta(days=90)
    
    df = fetch_stock_data(ticker, start_date.strftime('%Y-%m-%d'), end_date.strftime('%Y-%m-%d'))
    
    if df is None or len(df) == 0:
        raise ValueError(f"Could not fetch data for {ticker}")
    
    print(f"   ✓ Loaded {len(df)} records")
    
    # Extract window and calculate score
    window_data, status = extract_event_window(df, event_date, window_days=30)
    
    if window_data is None:
        raise ValueError(status)
    
    if status:
        print(f"   ⚠️ {status}")
    
    score_data = calculate_innovation_score(window_data)
    print(f"   ✓ Innovation Score: {score_data['score']:.0f} ({score_data['category']})")
    
    # Create the chart
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=window_data['t'],
        y=window_data['Cumulative_Return_From_Event'],
        mode='lines',
        name='Cumulative Return',
        line=dict(width=3, color=score_data['color']),
        fill='tozeroy',
        fillcolor=f"rgba({int(score_data['color'][1:3], 16)}, {int(score_data['color'][3:5], 16)}, {int(score_data['color'][5:7], 16)}, 0.15)",
        hovertemplate="Day: %{x}<br>Return: %{y:.2f}%<extra></extra>"
    ))
    
    # Add event day marker
    event_return = window_data[window_data['t'] == 0]['Cumulative_Return_From_Event'].values[0]
    fig.add_trace(go.Scatter(
        x=[0], y=[event_return],
        mode='markers',
        name='Event Day',
        marker=dict(size=12, color='#ffc46a', symbol='star'),
    ))
    
    fig.update_layout(
        title=dict(text=f"<b>{ticker}</b> - Innovation Score: {score_data['score']:.0f}", 
                   x=0.5, font=dict(size=20, color='#ffc46a')),
        xaxis=dict(
            title=dict(text='Days Relative to Event', font=dict(color='#9fb0ff')),
            gridcolor='rgba(255,255,255,0.05)', 
            tickfont=dict(color='#e8edff')
        ),
        yaxis=dict(
            title=dict(text='Cumulative Return (%)', font=dict(color='#9fb0ff')),
            gridcolor='rgba(255,255,255,0.05)',
            tickfont=dict(color='#e8edff')
        ),
        paper_bgcolor='#0d1024',
        plot_bgcolor='#0d1024',
        font=dict(color='#e8edff', family='"Source Sans 3", Arial, sans-serif'),
        showlegend=False,
        height=500
    )
    fig.add_vline(x=0, line_width=2, line_dash='dash', line_color='#ffc46a')
    
    # Generate the chart HTML
    chart_html = pio.to_html(fig, include_plotlyjs='cdn', full_html=False)
    
    # Determine CSS classes for metrics
    return_class = 'positive' if score_data['metrics']['return_30d'] > 0 else 'negative'
    event_return_class = 'positive' if score_data['metrics']['event_day_return'] > 0 else 'negative'
    volume_class = 'positive' if score_data['metrics']['volume_change_pct'] > 0 else 'negative'
    
    # Generate complete HTML
    html_template = f'''<!DOCTYPE html>
<html>
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Innovation Score Explorer - {ticker}</title>
    <link href="https://fonts.googleapis.com/css2?family=Source+Sans+3:wght@300;400;600;700&display=swap" rel="stylesheet">
    <style>
        :root {{
            --bg: #050814;
            --panel: #0d1024;
            --panel-alt: #0f1530;
            --border: rgba(255, 255, 255, 0.08);
            --accent: #ffc46a;
            --muted: #9fb0ff;
            --text: #e8edff;
        }}
        html {{ background: var(--bg); }}
        body {{
            background: radial-gradient(circle at 20% 20%, #0f1a3d 0, transparent 30%),
                        radial-gradient(circle at 80% 10%, #0c3650 0, transparent 24%),
                        radial-gradient(circle at 40% 70%, #1b1645 0, transparent 24%),
                        #050814;
            color: var(--text);
            font-family: "Source Sans 3", "Helvetica Neue", Arial, sans-serif;
            margin: 0;
            padding: 20px;
            min-height: 100vh;
        }}
        .dashboard-container {{ max-width: 1200px; margin: 0 auto; }}
        .header {{ text-align: center; padding: 20px 0 30px; }}
        .header h1 {{ color: var(--accent); font-size: 2.2rem; margin: 0 0 8px; }}
        .header p {{ color: var(--muted); margin: 0; }}
        .content {{ display: flex; gap: 20px; flex-wrap: wrap; }}
        .chart-panel {{ flex: 2; min-width: 600px; background: var(--panel); border-radius: 12px; padding: 20px; border: 1px solid var(--border); }}
        .score-panel {{ flex: 1; min-width: 280px; background: var(--panel); border-radius: 12px; padding: 25px; border: 1px solid var(--border); }}
        .score-number {{ font-size: 72px; font-weight: 700; color: {score_data['color']}; text-align: center; margin: 0; text-shadow: 0 0 30px {score_data['color']}40; }}
        .score-label {{ text-align: center; color: var(--muted); font-size: 14px; margin: 0 0 15px; }}
        .category-badge {{ text-align: center; margin-bottom: 20px; }}
        .category-badge span {{ background: {score_data['color']}; color: #050814; padding: 8px 24px; border-radius: 20px; font-weight: 700; font-size: 13px; }}
        .divider {{ border: none; border-top: 1px solid var(--border); margin: 15px 0; }}
        .metric {{ margin: 10px 0; }}
        .metric-label {{ color: var(--muted); }}
        .metric-value {{ color: var(--text); }}
        .positive {{ color: #4ade80; font-weight: 600; }}
        .negative {{ color: #f87171; font-weight: 600; }}
        .score-breakdown {{ margin-top: 15px; }}
        .score-breakdown h4 {{ color: var(--muted); margin: 0 0 10px; font-size: 14px; }}
        .score-breakdown ul {{ list-style: none; padding: 0; margin: 0; }}
        .score-breakdown li {{ font-size: 12px; margin: 5px 0; }}
        @media (max-width: 900px) {{ .content {{ flex-direction: column; }} .chart-panel {{ min-width: 100%; }} }}
    </style>
</head>
<body>
    <div class="dashboard-container">
        <div class="header">
            <h1>🔬 Innovation Score Explorer</h1>
            <p>Analyzing {ticker} around {event_date_str}</p>
        </div>
        <div class="content">
            <div class="chart-panel">
                {chart_html}
            </div>
            <div class="score-panel">
                <p class="score-number">{score_data['score']:.0f}</p>
                <p class="score-label">Innovation Score</p>
                <div class="category-badge"><span>{score_data['category']}</span></div>
                <hr class="divider">
                <div class="metric"><span class="metric-label">Company: </span><span style="color: var(--accent);">{ticker}</span></div>
                <div class="metric"><span class="metric-label">Event Date: </span><span class="metric-value">{event_date_str}</span></div>
                <hr class="divider">
                <div class="metric"><span class="metric-label">30-Day Return: </span><span class="{return_class}">{score_data['metrics']['return_30d']:+.2f}%</span></div>
                <div class="metric"><span class="metric-label">Event Day Return: </span><span class="{event_return_class}">{score_data['metrics']['event_day_return']:+.2f}%</span></div>
                <div class="metric"><span class="metric-label">Pre-Event Vol: </span><span class="metric-value">{score_data['metrics']['pre_volatility']:.2f}%</span></div>
                <div class="metric"><span class="metric-label">Post-Event Vol: </span><span class="metric-value">{score_data['metrics']['post_volatility']:.2f}%</span></div>
                <div class="metric"><span class="metric-label">Volume Change: </span><span class="{volume_class}">{score_data['metrics']['volume_change_pct']:+.1f}%</span></div>
                <hr class="divider">
                <div class="score-breakdown">
                    <h4>Score Breakdown:</h4>
                    <ul>
                        <li style="color: #4ade80;">60+ = Transformative</li>
                        <li style="color: #60a5fa;">40-59 = Strong Innovation</li>
                        <li style="color: #fbbf24;">20-39 = Moderate</li>
                        <li style="color: #f87171;">&lt;20 = Weak/Negative</li>
                    </ul>
                </div>
            </div>
        </div>
    </div>
</body>
</html>'''
    
    return html_template


def main():
    """Main function to generate the dashboard."""
    parser = argparse.ArgumentParser(
        description='Generate Innovation Score Dashboard HTML',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog='''
Examples:
  python src/scripts/generate_innovation_dashboard.py
  python src/scripts/generate_innovation_dashboard.py --ticker AAPL --date 2023-06-05
  python src/scripts/generate_innovation_dashboard.py --ticker TSLA --date 2023-11-30 --output tesla_cybertruck.html

Suggested Events:
  NVDA  2023-05-24  AI Day
  AAPL  2023-06-05  Vision Pro announcement
  TSLA  2023-11-30  Cybertruck deliveries
  MRNA  2020-11-16  mRNA vaccine efficacy
  LLY   2023-11-08  Zepbound approval
  GOOGL 2023-12-06  Gemini launch
        '''
    )
    parser.add_argument('--ticker', '-t', type=str, default='NVDA',
                        help='Stock ticker symbol (default: NVDA)')
    parser.add_argument('--date', '-d', type=str, default='2023-05-24',
                        help='Event date in YYYY-MM-DD format (default: 2023-05-24)')
    parser.add_argument('--output', '-o', type=str, default=None,
                        help='Output file path (default: data/innovation_score_explorer.html)')
    
    args = parser.parse_args()
    
    # Set default output path
    if args.output is None:
        output_path = 'data/innovation_score_explorer.html'
    else:
        output_path = args.output
    
    print("=" * 70)
    print("🔬 INNOVATION SCORE DASHBOARD GENERATOR")
    print("=" * 70)
    print(f"\n📋 Configuration:")
    print(f"   Ticker: {args.ticker}")
    print(f"   Event Date: {args.date}")
    print(f"   Output: {output_path}")
    print()
    
    try:
        # Generate HTML
        html_content = generate_dashboard_html(ticker=args.ticker, event_date_str=args.date)
        
        # Ensure output directory exists
        os.makedirs(os.path.dirname(output_path) if os.path.dirname(output_path) else '.', exist_ok=True)
        
        # Save to file
        with open(output_path, 'w', encoding='utf-8') as f:
            f.write(html_content)
        
        print()
        print("=" * 70)
        print(f"✅ Dashboard exported to: {output_path}")
        print("=" * 70)
        print()
        print("📋 To use in Jekyll:")
        print("   Option 1: Copy to _includes/ and use: {% include innovation_score_explorer.html %}")
        print("   Option 2: Copy to assets/ and use: <iframe src='/assets/innovation_score_explorer.html' ...>")
        print()
        
    except Exception as e:
        print(f"\n❌ Error: {e}")
        sys.exit(1)


if __name__ == '__main__':
    main()
