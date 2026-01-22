"""
Generate Conclusion Visualizations for Innovation Pattern Analysis
===================================================================

This script generates two visualizations for the data story conclusion:
1. Footprint Types Donut Chart - Distribution of market recognition patterns
2. Top 10 Innovation Leaderboard - Highest scoring innovations

Output:
- Flourish CSVs for external visualization
- Plotly HTML for interactive embedding

Usage:
    # From notebook:
    from src.scripts.innovation_patterns.generate_conclusion_visualizations import (
        generate_footprint_donut,
        generate_top10_leaderboard,
        generate_all_conclusion_visuals
    )
    generate_all_conclusion_visuals(single_company_events)
    
    # Or run as standalone:
    python src/scripts/innovation_patterns/generate_conclusion_visualizations.py

Author: Swiss Data Explorers 2025
"""

import os
import pandas as pd
import plotly.graph_objects as go

# =============================================================================
# CONFIGURATION
# =============================================================================
OUTPUT_DIR = 'data/innovation_patterns'
FLOURISH_DIR = 'data/innovation_patterns/flourish'

# Colors matching the project theme
COLORS = {
    'teal': '#4ecdc4',
    'gold': '#ffc46a', 
    'red': '#ff6b6b',
    'gray': '#95a5a6',
    'nvidia_green': '#76b900',
    'bg_dark': '#1a1a2e',
    'panel_dark': '#2d2d44',
    'text_light': '#ffffff',
    'text_muted': '#9fb0ff'
}

SOURCE_COLORS = {
    'Apple': COLORS['teal'],
    'NVIDIA': COLORS['nvidia_green'],
    'Tesla': COLORS['red']
}


def ensure_directories():
    """Create output directories if they don't exist."""
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    os.makedirs(FLOURISH_DIR, exist_ok=True)


def calculate_quadrants(df: pd.DataFrame) -> dict:
    """
    Calculate quadrant distribution from event data.
    
    Returns dict with quadrant counts and percentages.
    """
    q1 = df[(df['Event_Day_Return'] > 0) & (df['Cumulative_Return_30d'] > 0)]  # Instant Winners
    q2 = df[(df['Event_Day_Return'] < 0) & (df['Cumulative_Return_30d'] > 0)]  # Slow Burns
    q3 = df[(df['Event_Day_Return'] < 0) & (df['Cumulative_Return_30d'] < 0)]  # Double Losers
    q4 = df[(df['Event_Day_Return'] > 0) & (df['Cumulative_Return_30d'] < 0)]  # False Starts
    
    total = len(df)
    
    return {
        'Instant Winners': {'count': len(q1), 'pct': len(q1)/total*100},
        'Slow Burns': {'count': len(q2), 'pct': len(q2)/total*100},
        'False Starts': {'count': len(q4), 'pct': len(q4)/total*100},
        'Double Losers': {'count': len(q3), 'pct': len(q3)/total*100},
        'total': total
    }


def generate_footprint_donut(df: pd.DataFrame, save_csv: bool = True, save_html: bool = True) -> go.Figure:
    """
    Generate Footprint Types Donut Chart.
    
    Args:
        df: DataFrame with single_company_events
        save_csv: Whether to save Flourish CSV
        save_html: Whether to save Plotly HTML
        
    Returns:
        Plotly Figure object
    """
    ensure_directories()
    
    # Calculate quadrants
    quadrants = calculate_quadrants(df)
    total = quadrants['total']
    
    # Prepare data
    quadrant_data = pd.DataFrame({
        'Footprint_Type': ['Instant Winners', 'Slow Burns', 'False Starts', 'Double Losers'],
        'Count': [
            quadrants['Instant Winners']['count'],
            quadrants['Slow Burns']['count'],
            quadrants['False Starts']['count'],
            quadrants['Double Losers']['count']
        ],
        'Percentage': [
            quadrants['Instant Winners']['pct'],
            quadrants['Slow Burns']['pct'],
            quadrants['False Starts']['pct'],
            quadrants['Double Losers']['pct']
        ],
        'Description': [
            '+Day, +30d: Market gets it right away',
            '-Day, +30d: Initial doubt, then recognition',
            '+Day, -30d: Early hype fades',
            '-Day, -30d: Market rejection'
        ]
    })
    
    # Save Flourish CSV
    if save_csv:
        csv_path = f'{FLOURISH_DIR}/footprint_types_donut.csv'
        quadrant_data.to_csv(csv_path, index=False)
        print(f"✓ Saved: {csv_path}")
    
    # Create Plotly Donut
    colors = [COLORS['teal'], COLORS['gold'], COLORS['red'], COLORS['gray']]
    
    fig = go.Figure(data=[go.Pie(
        labels=quadrant_data['Footprint_Type'],
        values=quadrant_data['Count'],
        hole=0.5,
        marker=dict(colors=colors, line=dict(color=COLORS['bg_dark'], width=2)),
        textinfo='label+percent',
        textfont=dict(size=14, color='white'),
        hovertemplate='<b>%{label}</b><br>Count: %{value}<br>%{percent}<extra></extra>'
    )])
    
    fig.update_layout(
        title=dict(
            text=f'The Four Footprint Types<br><sup style="color:{COLORS["text_muted"]}">How Markets Recognize Innovation</sup>',
            font=dict(size=24, color=COLORS['gold']),
            x=0.5
        ),
        paper_bgcolor=COLORS['bg_dark'],
        plot_bgcolor=COLORS['bg_dark'],
        font=dict(color='white'),
        showlegend=True,
        legend=dict(
            orientation='h',
            yanchor='bottom',
            y=-0.15,
            xanchor='center',
            x=0.5,
            font=dict(size=12)
        ),
        annotations=[dict(
            text=f'<b>{total}</b><br>Events',
            x=0.5, y=0.5,
            font=dict(size=20, color='white'),
            showarrow=False
        )],
        width=700,
        height=600
    )
    
    # Save HTML
    if save_html:
        html_path = f'{OUTPUT_DIR}/plotly_footprint_types_donut.html'
        fig.write_html(html_path)
        print(f"✓ Saved: {html_path}")
    
    return fig


def generate_top10_leaderboard(df: pd.DataFrame, save_csv: bool = True, save_html: bool = True) -> go.Figure:
    """
    Generate Top 10 Innovation Score Leaderboard.
    
    Args:
        df: DataFrame with single_company_events (must have Innovation_Score column)
        save_csv: Whether to save Flourish CSV
        save_html: Whether to save Plotly HTML
        
    Returns:
        Plotly Figure object
    """
    ensure_directories()
    
    # Check for required column
    if 'Innovation_Score' not in df.columns:
        raise ValueError("DataFrame must have 'Innovation_Score' column. Run scoring first.")
    
    # Get top 10
    top10 = df.nlargest(10, 'Innovation_Score')[
        ['Event', 'Source', 'Innovation_Score', 'Cumulative_Return_30d', 'Event_Day_Return']
    ].copy()
    
    # Add rank and category
    top10['Rank'] = range(1, 11)
    top10['Innovation_Category'] = top10['Innovation_Score'].apply(
        lambda x: '🌟 Transformative' if x >= 60 else '✅ Strong' if x >= 40 else '🔶 Moderate'
    )
    
    # Reorder columns
    top10 = top10[['Rank', 'Event', 'Source', 'Innovation_Score', 'Cumulative_Return_30d', 'Event_Day_Return', 'Innovation_Category']]
    
    # Save Flourish CSV
    if save_csv:
        csv_path = f'{FLOURISH_DIR}/top10_innovation_scores.csv'
        top10.to_csv(csv_path, index=False)
        print(f"✓ Saved: {csv_path}")
    
    # Create Plotly Bar Chart
    bar_colors = [SOURCE_COLORS.get(src, COLORS['gold']) for src in top10['Source']]
    
    fig = go.Figure()
    
    fig.add_trace(go.Bar(
        y=top10['Event'],
        x=top10['Innovation_Score'],
        orientation='h',
        marker=dict(color=bar_colors, line=dict(color='white', width=1)),
        text=[f"{score:.0f}" for score in top10['Innovation_Score']],
        textposition='outside',
        textfont=dict(size=14, color='white'),
        hovertemplate='<b>%{y}</b><br>Score: %{x:.1f}<br>30-Day Return: %{customdata[0]:+.1f}%<extra></extra>',
        customdata=top10[['Cumulative_Return_30d']].values
    ))
    
    fig.update_layout(
        title=dict(
            text=f'Top 10 Innovations by Market Recognition<br><sup style="color:{COLORS["text_muted"]}">Innovation Signature Score (0-100)</sup>',
            font=dict(size=22, color=COLORS['gold']),
            x=0.5
        ),
        xaxis=dict(
            title=dict(text='Innovation Score', font=dict(color=COLORS['text_muted'])),
            tickfont=dict(color='white'),
            gridcolor=COLORS['panel_dark'],
            range=[0, 100]
        ),
        yaxis=dict(
            tickfont=dict(color='white', size=11),
            autorange='reversed'
        ),
        paper_bgcolor=COLORS['bg_dark'],
        plot_bgcolor=COLORS['bg_dark'],
        font=dict(color='white'),
        height=500,
        width=900,
        margin=dict(l=200, r=80, t=100, b=60),
        showlegend=False
    )
    
    # Add legend annotation
    fig.add_annotation(
        x=0.98, y=-0.12,
        xref='paper', yref='paper',
        text=f'<span style="color:{COLORS["teal"]}">● Apple</span>  <span style="color:{COLORS["nvidia_green"]}">● NVIDIA</span>  <span style="color:{COLORS["red"]}">● Tesla</span>',
        showarrow=False,
        font=dict(size=12),
        xanchor='right'
    )
    
    # Save HTML
    if save_html:
        html_path = f'{OUTPUT_DIR}/plotly_top10_leaderboard.html'
        fig.write_html(html_path)
        print(f"✓ Saved: {html_path}")
    
    return fig


def generate_all_conclusion_visuals(df: pd.DataFrame, show_plots: bool = True) -> dict:
    """
    Generate all conclusion visualizations at once.
    
    Args:
        df: DataFrame with single_company_events
        show_plots: Whether to display plots in notebook
        
    Returns:
        dict with both figure objects
    """
    print("=" * 70)
    print("GENERATING CONCLUSION VISUALIZATIONS")
    print("=" * 70)
    
    # Generate donut
    print("\n📊 Footprint Types Donut Chart:")
    fig_donut = generate_footprint_donut(df)
    
    # Generate leaderboard
    print("\n🏆 Top 10 Innovation Leaderboard:")
    fig_leaderboard = generate_top10_leaderboard(df)
    
    # Print summary
    print("\n" + "=" * 70)
    print("✅ ALL CONCLUSION VISUALIZATIONS GENERATED")
    print("=" * 70)
    
    print(f"\n📁 Flourish CSVs:")
    print(f"   • {FLOURISH_DIR}/footprint_types_donut.csv")
    print(f"   • {FLOURISH_DIR}/top10_innovation_scores.csv")
    
    print(f"\n📁 Plotly HTML:")
    print(f"   • {OUTPUT_DIR}/plotly_footprint_types_donut.html")
    print(f"   • {OUTPUT_DIR}/plotly_top10_leaderboard.html")
    
    # Print quadrant summary
    quadrants = calculate_quadrants(df)
    print(f"\n📊 Footprint Distribution ({quadrants['total']} events):")
    print(f"   • Instant Winners: {quadrants['Instant Winners']['count']} ({quadrants['Instant Winners']['pct']:.1f}%)")
    print(f"   • Slow Burns: {quadrants['Slow Burns']['count']} ({quadrants['Slow Burns']['pct']:.1f}%)")
    print(f"   • False Starts: {quadrants['False Starts']['count']} ({quadrants['False Starts']['pct']:.1f}%)")
    print(f"   • Double Losers: {quadrants['Double Losers']['count']} ({quadrants['Double Losers']['pct']:.1f}%)")
    
    # Show plots if requested
    if show_plots:
        fig_donut.show()
        fig_leaderboard.show()
    
    return {
        'donut': fig_donut,
        'leaderboard': fig_leaderboard
    }


# =============================================================================
# STANDALONE EXECUTION
# =============================================================================
if __name__ == '__main__':
    # When run as standalone, load data and generate visuals
    import sys
    from pathlib import Path
    
    # Add project root to path
    PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent.parent
    sys.path.insert(0, str(PROJECT_ROOT))
    
    from src.scripts.innovation_patterns.single_company_data_loader import load_single_company_events
    from src.utils.innovation_scorer import calculate_innovation_score
    
    print("Loading single company events...")
    single_company_events = load_single_company_events(verbose=False)
    
    # Calculate Innovation Score if not present
    if 'Innovation_Score' not in single_company_events.columns:
        print("Calculating Innovation Scores...")
        single_company_events['Innovation_Score'] = single_company_events.apply(
            calculate_innovation_score, axis=1
        )
    
    # Generate all visuals
    generate_all_conclusion_visuals(single_company_events, show_plots=False)

