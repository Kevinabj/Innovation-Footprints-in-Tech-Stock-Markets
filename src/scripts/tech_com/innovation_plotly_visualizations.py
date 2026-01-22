"""
Innovation Sector Plotly Visualizations
=======================================

This module provides all Plotly visualization functions for the Innovation Sector Event Analysis.
It externalizes the plotting code from innovation_sector_event_analysis.ipynb for cleaner notebooks.

Usage:
    from src.scripts.tech_com.innovation_plotly_visualizations import (
        create_event_sector_plots,
        create_cross_event_comparison_plots,
        create_ai_era_performance_plot,
        create_volume_analysis_plot,
        create_extended_window_plot,
        create_bubble_chart_plot,
        create_website_plots,
        generate_all_innovation_plotly_plots
    )
"""

import os
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from typing import Dict, List, Optional, Tuple, Any

# Import color palette
from src.utils.plot_colors import (
    COLORS, COLORS_EXTENDED, DARK_BG, DARK_PANEL, DARK_TEXT, DARK_MUTED,
    DARK_GRID, DARK_ZEROLINE, get_dark_layout
)
# Import bubble chart function from plotting_help
from src.utils.plotting_help import plot_bubble_event_vs_longterm

# =============================================================================
# CONSTANTS
# =============================================================================

FONT_FAMILY = 'Inter, -apple-system, BlinkMacSystemFont, sans-serif'

DEFAULT_OUTPUT_DIR = 'data/innovation_sector_exports/plotly'


# =============================================================================
# HELPER FUNCTIONS
# =============================================================================

def ensure_output_dir(output_dir: str) -> None:
    """Create output directory if it doesn't exist."""
    os.makedirs(output_dir, exist_ok=True)


def get_safe_filename(name: str) -> str:
    """Convert event name to safe filename."""
    return name.replace(' ', '_').replace('-', '_').replace('/', '_')


def get_color_for_value(value: float, positive: str = COLORS[3], negative: str = COLORS[2]) -> str:
    """Return color based on positive/negative value."""
    return positive if value > 0 else negative


# =============================================================================
# 1. PER-EVENT SECTOR VISUALIZATIONS
# =============================================================================

def create_single_event_plot(
    event_name: str,
    event_info: Dict,
    windows: Dict[str, pd.DataFrame],
    output_dir: str = DEFAULT_OUTPUT_DIR,
    show: bool = True
) -> go.Figure:
    """
    Create a detailed sector visualization for a single event.
    Shows 2 plots: Sector Average with Confidence Band and Event Day vs 30-Day Return.
    
    Parameters:
    -----------
    event_name : str
        Name of the event
    event_info : dict
        Event metadata (icon, date, domain, etc.)
    windows : dict
        Dictionary of ticker -> DataFrame with event window data
    output_dir : str
        Output directory for HTML files
    show : bool
        Whether to display the plot
        
    Returns:
    --------
    go.Figure : The created figure
    """
    ensure_output_dir(output_dir)
    
    fig = make_subplots(
        rows=1, cols=2,
        subplot_titles=[
            'Sector Average with Confidence Band',
            'Event Day vs 30-Day Return'
        ],
        specs=[
            [{"type": "scatter"}, {"type": "scatter"}]
        ],
        horizontal_spacing=0.10
    )
    
    if len(windows) == 0:
        return fig
    
    # Collect data for plots
    event_day_returns = []
    final_returns = []
    
    # Collect stats from all windows
    for idx, (ticker, window_data) in enumerate(windows.items()):
        # Collect event day returns
        event_day = window_data[window_data['t'] == 0]
        if len(event_day) > 0 and 'Return' in event_day.columns:
            event_day_returns.append({
                'ticker': ticker,
                'event_return': event_day['Return'].values[0]
            })
        
        # Collect final returns (30-day)
        post_event = window_data[window_data['t'] > 0]
        if len(post_event) > 0:
            final_return = post_event['Cumulative_Return'].iloc[-1]
            final_returns.append({'ticker': ticker, 'final_return': final_return})
    
    # Calculate sector average
    days = sorted(set(t for w in windows.values() for t in w['t']))
    avg_returns = []
    
    for day in days:
        day_returns = [
            w[w['t'] == day]['Cumulative_Return'].values[0]
            for w in windows.values()
            if day in w['t'].values and len(w[w['t'] == day]) > 0
        ]
        if day_returns:
            avg_returns.append({
                'day': day,
                'avg_return': np.mean(day_returns),
                'std_return': np.std(day_returns)
            })
    
    if avg_returns:
        returns_df = pd.DataFrame(avg_returns)
        
        # Plot 1: Sector average with confidence band (row=1, col=1)
        fig.add_trace(
            go.Scatter(
                x=returns_df['day'],
                y=returns_df['avg_return'] + returns_df['std_return'],
                mode='lines',
                line=dict(width=0),
                showlegend=False,
                hoverinfo='skip'
            ),
            row=1, col=1
        )
        
        fig.add_trace(
            go.Scatter(
                x=returns_df['day'],
                y=returns_df['avg_return'] - returns_df['std_return'],
                mode='lines',
                line=dict(width=0),
                fill='tonexty',
                fillcolor='rgba(159, 176, 255, 0.3)',
                showlegend=False,
                hoverinfo='skip'
            ),
            row=1, col=1
        )
        
        fig.add_trace(
            go.Scatter(
                x=returns_df['day'],
                y=returns_df['avg_return'],
                mode='lines',
                name='Sector Average',
                line=dict(color=COLORS[1], width=3),
                showlegend=False,
                hovertemplate="Day: %{x}<br>Avg Return: %{y:.2f}%<extra></extra>"
            ),
            row=1, col=1
        )
    
    # Plot 2: Event day vs 30-day return scatter (row=1, col=2)
    if event_day_returns and final_returns:
        event_df = pd.DataFrame(event_day_returns)
        final_df = pd.DataFrame(final_returns)
        merged = event_df.merge(final_df, on='ticker')
        
        colors_scatter = [
            get_color_for_value(r) for r in merged['final_return']
        ]
        
        fig.add_trace(
            go.Scatter(
                x=merged['event_return'],
                y=merged['final_return'],
                mode='markers+text',
                text=merged['ticker'],
                textposition='top center',
                textfont=dict(size=8, color=DARK_MUTED),
                marker=dict(size=10, color=colors_scatter, opacity=0.7),
                showlegend=False,
                hovertemplate="<b>%{text}</b><br>Event Day: %{x:.2f}%<br>30-Day: %{y:.2f}%<extra></extra>"
            ),
            row=1, col=2
        )
    
    # Add event markers to both plots
    fig.add_vline(x=0, line_dash="dash", line_color=COLORS[2], line_width=2, row=1, col=1)
    fig.add_hline(y=0, line_dash="dot", line_color="rgba(255,255,255,0.3)", row=1, col=1)
    fig.add_vline(x=0, line_dash="dash", line_color=COLORS[2], line_width=2, row=1, col=2)
    fig.add_hline(y=0, line_dash="dot", line_color="rgba(255,255,255,0.3)", row=1, col=2)
    
    # Update layout
    fig.update_layout(**get_dark_layout())
    fig.update_layout(
        title=dict(
            text=f"{event_info.get('icon', '📊')} {event_name}: Sector-Wide Impact Analysis<br>"
                 f"<sup style='color:{DARK_MUTED}'>{event_info.get('date', '')} | {event_info.get('domain', '')} | "
                 f"{len(windows)} companies analyzed</sup>",
            font=dict(size=18)
        ),
        height=500,
        width=1400,
        showlegend=False,
        margin=dict(l=60, r=40, t=120, b=60)
    )
    
    # Update axes labels
    fig.update_xaxes(title_text="Days Relative to Event", gridcolor=DARK_GRID, row=1, col=1)
    fig.update_yaxes(title_text="Sector Avg Return (%)", gridcolor=DARK_GRID, row=1, col=1)
    fig.update_xaxes(title_text="Event Day Return (%)", gridcolor=DARK_GRID, row=1, col=2)
    fig.update_yaxes(title_text="30-Day Return (%)", gridcolor=DARK_GRID, row=1, col=2)
    
    # Update subplot titles
    for annotation in fig.layout.annotations:
        annotation.font = dict(color=DARK_TEXT, size=12)
    
    if show:
        fig.show()
    
    # Save with new naming convention
    safe_name = get_safe_filename(event_name)
    filepath = f'{output_dir}/plotly_event_{safe_name}_sector_average_and_event_day_30d.html'
    fig.write_html(filepath, include_plotlyjs='cdn')
    print(f"   ✓ Saved: {filepath}")
    
    return fig


def create_event_sector_plots(
    all_event_windows: Dict[str, Dict[str, pd.DataFrame]],
    events: Dict[str, Dict],
    output_dir: str = DEFAULT_OUTPUT_DIR,
    show: bool = True
) -> Dict[str, go.Figure]:
    """
    Create sector visualizations for all events.
    
    Parameters:
    -----------
    all_event_windows : dict
        event_name -> {ticker -> DataFrame}
    events : dict
        Events dictionary with metadata
    output_dir : str
        Output directory
    show : bool
        Whether to display plots
        
    Returns:
    --------
    dict : event_name -> Figure
    """
    print("=" * 80)
    print("CREATING SECTOR-WIDE PLOTLY VISUALIZATIONS")
    print("=" * 80)
    
    figures = {}
    
    for event_name, event_info in events.items():
        print(f"\n{event_info.get('icon', '📊')} Creating Plotly visualization for: {event_name}")
        windows = all_event_windows.get(event_name, {})
        fig = create_single_event_plot(event_name, event_info, windows, output_dir, show)
        figures[event_name] = fig
    
    print("\n" + "=" * 80)
    print("✓ All sector-wide Plotly visualizations complete!")
    print("=" * 80)
    
    return figures


# =============================================================================
# 2. CROSS-EVENT COMPARISON CHARTS
# =============================================================================

def create_cross_event_comparison_plots(
    event_stats_df: pd.DataFrame,
    output_dir: str = DEFAULT_OUTPUT_DIR,
    show: bool = True
) -> Tuple[go.Figure, go.Figure, go.Figure, go.Figure]:
    """
    Create 4 cross-event comparison plots.
    
    Parameters:
    -----------
    event_stats_df : pd.DataFrame
        DataFrame with event statistics
    output_dir : str
        Output directory
    show : bool
        Whether to display plots
        
    Returns:
    --------
    tuple : (fig1, fig2, fig3, fig4)
    """
    ensure_output_dir(output_dir)
    
    def save_and_show(fig, filename):
        if show:
            fig.show()
        filepath = f'{output_dir}/{filename}'
        fig.write_html(filepath)
        print(f"✓ Saved: {filepath}")
    
    def get_base_layout(title, subtitle, height=550):
        return dict(
            font=dict(family=FONT_FAMILY, color=DARK_TEXT),
            title=dict(
                text=f"{title}<br><sup style='color:{DARK_MUTED}'>{subtitle}</sup>",
                font=dict(size=18, color=DARK_TEXT)
            ),
            paper_bgcolor=DARK_BG,
            plot_bgcolor=DARK_PANEL,
            hoverlabel=dict(bgcolor=DARK_PANEL, font=dict(size=12, family=FONT_FAMILY)),
            legend=dict(
                font=dict(color=DARK_TEXT, size=10),
                bgcolor='rgba(13,16,36,0.9)',
                bordercolor='rgba(255,255,255,0.08)',
                borderwidth=1
            ),
            height=height
        )
    
    def style_axis(title=''):
        return dict(
            title=dict(text=title),
            tickfont=dict(color=DARK_MUTED),
            gridcolor=DARK_GRID,
            zerolinecolor=DARK_ZEROLINE
        )
    
    # Plot 1: Average 30-Day Return by Event
    event_stats_sorted = event_stats_df.sort_values('Avg_30d_Cumulative_Return_Pct', ascending=True)
    colors_1 = [COLORS[3] if x > 0 else COLORS[2] for x in event_stats_sorted['Avg_30d_Cumulative_Return_Pct']]
    
    fig1 = go.Figure()
    fig1.add_trace(go.Bar(
        y=event_stats_sorted['Event'],
        x=event_stats_sorted['Avg_30d_Cumulative_Return_Pct'],
        orientation='h',
        marker=dict(color=colors_1, opacity=0.85),
        text=[f"{x:.1f}%" for x in event_stats_sorted['Avg_30d_Cumulative_Return_Pct']],
        textposition='outside',
        textfont=dict(color=DARK_TEXT, size=11),
        hovertemplate='<b>%{y}</b><br>Avg 30-Day Return: %{x:.2f}%<extra></extra>'
    ))
    
    fig1.update_layout(
        **get_base_layout('Average Sector 30-Day Return by Event', 'Cross-event comparison of innovation sector impact'),
        xaxis=style_axis('Average Cumulative Return (%)'),
        yaxis=style_axis(''),
        margin=dict(l=220, r=80, t=100, b=60),
        shapes=[dict(type='line', x0=0, x1=0, y0=0, y1=1, xref='x', yref='y domain',
                    line=dict(color=DARK_ZEROLINE, dash='solid', width=1))]
    )
    save_and_show(fig1, 'plotly_03_avg_30d_return_by_event.html')
    
    # Plot 2: Cross-Sectional Dispersion
    fig2 = go.Figure()
    fig2.add_trace(go.Bar(
        y=event_stats_df['Event'],
        x=event_stats_df['Cross_Sectional_Dispersion'],
        orientation='h',
        marker=dict(color=COLORS[4], opacity=0.85),
        text=[f"{x:.1f}%" for x in event_stats_df['Cross_Sectional_Dispersion']],
        textposition='outside',
        textfont=dict(color=DARK_TEXT, size=11),
        hovertemplate='<b>%{y}</b><br>Dispersion: %{x:.2f}%<extra></extra>'
    ))
    
    fig2.update_layout(
        **get_base_layout('Cross-Sectional Dispersion (Winner/Loser Spread)',
                         'Standard deviation of 30-day returns across companies'),
        xaxis=style_axis('Standard Deviation of 30-Day Returns (%)'),
        yaxis=style_axis(''),
        margin=dict(l=220, r=80, t=100, b=60)
    )
    save_and_show(fig2, 'plotly_04_cross_sectional_dispersion.html')
    
    # Plot 3: Winners vs Losers
    fig3 = go.Figure()
    fig3.add_trace(go.Bar(
        name='Positive Returns',
        x=event_stats_df['Event'],
        y=event_stats_df['Companies_Positive'],
        marker=dict(color=COLORS[3], opacity=0.85),
        hovertemplate='<b>%{x}</b><br>Positive: %{y} companies<extra></extra>'
    ))
    fig3.add_trace(go.Bar(
        name='Negative Returns',
        x=event_stats_df['Event'],
        y=event_stats_df['Companies_Negative'],
        marker=dict(color=COLORS[2], opacity=0.85),
        hovertemplate='<b>%{x}</b><br>Negative: %{y} companies<extra></extra>'
    ))
    
    fig3.update_layout(
        **get_base_layout('Companies with Positive vs Negative 30-Day Returns',
                         'Number of companies by return direction after each event'),
        xaxis=style_axis(''),
        yaxis=style_axis('Number of Companies'),
        barmode='group',
        margin=dict(l=60, r=40, t=100, b=120)
    )
    fig3.update_layout(
        legend=dict(orientation='h', yanchor='bottom', y=1.02, xanchor='center', x=0.5,
                   font=dict(color=DARK_TEXT, size=11), bgcolor='rgba(13,16,36,0.9)')
    )
    fig3.update_xaxes(tickangle=45)
    save_and_show(fig3, 'plotly_05_winners_vs_losers.html')
    
    # Plot 4: Return Range Dumbbell
    fig4 = go.Figure()
    
    for i, row in event_stats_df.iterrows():
        fig4.add_trace(go.Scatter(
            x=[row['Worst_30d_Return_Pct'], row['Best_30d_Return_Pct']],
            y=[row['Event'], row['Event']],
            mode='lines',
            line=dict(color=DARK_MUTED, width=2),
            showlegend=False,
            hoverinfo='skip'
        ))
        fig4.add_trace(go.Scatter(
            x=[row['Worst_30d_Return_Pct']],
            y=[row['Event']],
            mode='markers',
            marker=dict(color=COLORS[2], size=12, symbol='circle'),
            name='Worst' if i == 0 else None,
            showlegend=(i == 0),
            hovertemplate=f"<b>{row['Event']}</b><br>Worst: {row['Worst_30d_Return_Pct']:.1f}%<extra></extra>"
        ))
        fig4.add_trace(go.Scatter(
            x=[row['Best_30d_Return_Pct']],
            y=[row['Event']],
            mode='markers',
            marker=dict(color=COLORS[3], size=12, symbol='circle'),
            name='Best' if i == 0 else None,
            showlegend=(i == 0),
            hovertemplate=f"<b>{row['Event']}</b><br>Best: {row['Best_30d_Return_Pct']:.1f}%<extra></extra>"
        ))
        fig4.add_trace(go.Scatter(
            x=[row['Avg_30d_Cumulative_Return_Pct']],
            y=[row['Event']],
            mode='markers',
            marker=dict(color=COLORS[0], size=10, symbol='square'),
            name='Average' if i == 0 else None,
            showlegend=(i == 0),
            hovertemplate=f"<b>{row['Event']}</b><br>Average: {row['Avg_30d_Cumulative_Return_Pct']:.1f}%<extra></extra>"
        ))
    
    fig4.update_layout(
        **get_base_layout('30-Day Return Range by Event', 'Best (○) ─ Worst (○) range with Average (■)'),
        xaxis=style_axis('Cumulative Return (%)'),
        yaxis=style_axis(''),
        margin=dict(l=220, r=80, t=100, b=60),
        shapes=[dict(type='line', x0=0, x1=0, y0=0, y1=1, xref='x', yref='y domain',
                    line=dict(color=DARK_ZEROLINE, dash='dash', width=1))]
    )
    fig4.update_layout(
        legend=dict(orientation='h', yanchor='bottom', y=1.02, xanchor='center', x=0.5,
                   font=dict(color=DARK_TEXT, size=11), bgcolor='rgba(13,16,36,0.9)')
    )
    save_and_show(fig4, 'plotly_06_return_range_dumbbell.html')
    
    print("\n" + "=" * 80)
    print("✓ All 4 Plotly cross-event comparison charts exported!")
    print("=" * 80)
    
    return fig1, fig2, fig3, fig4


# =============================================================================
# 3. AI ERA PERFORMANCE PLOT
# =============================================================================

def create_ai_era_performance_plot(
    all_stock_data: Dict[str, pd.DataFrame],
    companies_df: pd.DataFrame,
    output_dir: str = DEFAULT_OUTPUT_DIR,
    show: bool = True,
    start_date: str = '2022-11-30'
) -> go.Figure:
    """
    Create AI Era performance visualization (from ChatGPT launch to present).
    
    Parameters:
    -----------
    all_stock_data : dict
        ticker -> DataFrame with stock data
    companies_df : pd.DataFrame
        Company information
    output_dir : str
        Output directory
    show : bool
        Whether to display
    start_date : str
        Start date for AI era analysis
        
    Returns:
    --------
    go.Figure
    """
    ensure_output_dir(output_dir)
    
    print("=" * 80)
    print("LONG-TERM AI ERA PERFORMANCE (2022-Present) - PLOTLY")
    print("=" * 80)
    
    # Calculate AI era performance
    ai_start = pd.to_datetime(start_date)
    ai_era_data = []
    
    for ticker, df in all_stock_data.items():
        df_ai = df[df['Date'] >= ai_start].copy()
        if len(df_ai) > 0:
            start_price = df_ai['Close'].iloc[0]
            end_price = df_ai['Close'].iloc[-1]
            total_return = ((end_price / start_price) - 1) * 100
            ai_era_data.append({'Ticker': ticker, 'AI_Era_Return': total_return})
    
    ai_era_df = pd.DataFrame(ai_era_data).sort_values('AI_Era_Return', ascending=True)
    
    # Create figure
    fig = make_subplots(
        rows=1, cols=2,
        subplot_titles=['Performance Ranking', 'Cumulative Returns Over Time'],
        column_widths=[0.4, 0.6],
        horizontal_spacing=0.08
    )
    
    # Bar chart
    colors = [COLORS[3] if x > 0 else COLORS[2] for x in ai_era_df['AI_Era_Return']]
    fig.add_trace(
        go.Bar(
            y=ai_era_df['Ticker'],
            x=ai_era_df['AI_Era_Return'],
            orientation='h',
            marker=dict(color=colors, opacity=0.85),
            text=[f"{x:.0f}%" for x in ai_era_df['AI_Era_Return']],
            textposition='outside',
            textfont=dict(color=DARK_TEXT, size=9),
            hovertemplate='<b>%{y}</b><br>Return: %{x:.1f}%<extra></extra>',
            showlegend=False
        ),
        row=1, col=1
    )
    
    # Line chart for top performers
    top_performers = ai_era_df.nlargest(8, 'AI_Era_Return')['Ticker'].tolist()
    
    for idx, ticker in enumerate(top_performers):
        df = all_stock_data.get(ticker)
        if df is None:
            continue
        
        df_ai = df[df['Date'] >= ai_start].copy()
        if len(df_ai) == 0:
            continue
        
        start_price = df_ai['Close'].iloc[0]
        df_ai['Cumulative_Return'] = ((df_ai['Close'] / start_price) - 1) * 100
        
        fig.add_trace(
            go.Scatter(
                x=df_ai['Date'],
                y=df_ai['Cumulative_Return'],
                mode='lines',
                name=ticker,
                line=dict(color=COLORS_EXTENDED[idx % len(COLORS_EXTENDED)], width=2),
                hovertemplate=f"<b>{ticker}</b><br>Date: %{{x}}<br>Return: %{{y:.1f}}%<extra></extra>"
            ),
            row=1, col=2
        )
    
    # Update layout
    fig.update_layout(**get_dark_layout())
    fig.update_layout(
        title=dict(
            text=f"Innovation Sector: AI Era Performance (Since ChatGPT Launch)<br>"
                 f"<sup style='color:{DARK_MUTED}'>November 2022 to Present</sup>",
            font=dict(size=18)
        ),
        height=700,
        width=1500,
        margin=dict(l=80, r=40, t=100, b=60),
        legend=dict(
            x=1.02, y=0.98, xanchor='left', yanchor='top',
            bgcolor='rgba(13,16,36,0.9)', bordercolor='rgba(255,255,255,0.08)',
            font=dict(size=10, color=DARK_TEXT)
        )
    )
    
    # Update axes
    fig.update_xaxes(title_text="Total Return (%)", gridcolor=DARK_GRID, row=1, col=1)
    fig.update_yaxes(tickfont=dict(size=9, color=DARK_MUTED), gridcolor=DARK_GRID, row=1, col=1)
    fig.update_xaxes(title_text="Date", gridcolor=DARK_GRID, row=1, col=2)
    fig.update_yaxes(title_text="Cumulative Return (%)", gridcolor=DARK_GRID, row=1, col=2)
    
    # Update subplot titles
    for annotation in fig.layout.annotations:
        annotation.font = dict(color=DARK_TEXT, size=12)
    
    if show:
        fig.show()
    
    filepath = f'{output_dir}/plotly_ai_era_performance.html'
    fig.write_html(filepath, include_plotlyjs='cdn')
    print(f"   ✓ Saved: {filepath}")
    
    return fig


# =============================================================================
# 4. VOLUME ANALYSIS PLOT
# =============================================================================

def create_volume_analysis_plot(
    all_event_windows: Dict[str, Dict[str, pd.DataFrame]],
    events: Dict[str, Dict],
    output_dir: str = DEFAULT_OUTPUT_DIR,
    show: bool = True
) -> go.Figure:
    """
    Create combined volume analysis subplot for all events.
    
    Parameters:
    -----------
    all_event_windows : dict
        event_name -> {ticker -> DataFrame}
    events : dict
        Events dictionary
    output_dir : str
        Output directory
    show : bool
        Whether to display
        
    Returns:
    --------
    go.Figure
    """
    ensure_output_dir(output_dir)
    
    print("=" * 80)
    print("VOLUME ANALYSIS AROUND INNOVATION EVENTS (PLOTLY)")
    print("=" * 80)
    
    # Calculate normalized volume for each event window
    for event_name in all_event_windows.keys():
        for ticker, window_data in all_event_windows[event_name].items():
            event_day_data = window_data[window_data['t'] == 0]
            if len(event_day_data) > 0 and 'Volume' in window_data.columns:
                event_day_volume = event_day_data['Volume'].values[0]
                if event_day_volume > 0:
                    window_data['Normalized_Volume'] = (window_data['Volume'] / event_day_volume) * 100
                else:
                    window_data['Normalized_Volume'] = 0
            else:
                window_data['Normalized_Volume'] = 0
            all_event_windows[event_name][ticker] = window_data
    
    # Calculate volume data for each event
    volume_analysis_data = {}
    
    for event_name, event_info in events.items():
        windows = all_event_windows.get(event_name, {})
        if len(windows) == 0:
            continue
        
        days = sorted(set(t for w in windows.values() for t in w['t']))
        avg_volumes = []
        
        for day in days:
            day_volumes = []
            for w in windows.values():
                day_data = w[w['t'] == day]
                if len(day_data) > 0 and 'Normalized_Volume' in day_data.columns:
                    day_volumes.append(day_data['Normalized_Volume'].values[0])
            
            if day_volumes:
                avg_volumes.append({'day': day, 'avg_vol': np.mean(day_volumes)})
        
        if avg_volumes:
            volume_analysis_data[event_name] = pd.DataFrame(avg_volumes)
    
    # Create subplots
    n_events = len(volume_analysis_data)
    n_cols = 4
    n_rows = (n_events + n_cols - 1) // n_cols
    
    fig = make_subplots(
        rows=n_rows, cols=n_cols,
        subplot_titles=list(volume_analysis_data.keys()),
        horizontal_spacing=0.06,
        vertical_spacing=0.12
    )
    
    vol_changes = []
    
    for idx, (event_name, vol_df) in enumerate(volume_analysis_data.items()):
        row = idx // n_cols + 1
        col = idx % n_cols + 1
        
        # Calculate volume change
        pre_vol = vol_df[vol_df['day'] < 0]['avg_vol'].mean() if len(vol_df[vol_df['day'] < 0]) > 0 else 0
        post_vol = vol_df[vol_df['day'] > 0]['avg_vol'].mean() if len(vol_df[vol_df['day'] > 0]) > 0 else 0
        vol_change = ((post_vol / pre_vol) - 1) * 100 if pre_vol > 0 else 0
        
        vol_changes.append({'idx': idx, 'row': row, 'col': col, 'vol_change': vol_change, 'max_y': vol_df['avg_vol'].max()})
        
        bar_colors = [COLORS[3] if v > 100 else COLORS[6] for v in vol_df['avg_vol']]
        
        fig.add_trace(
            go.Bar(
                x=vol_df['day'],
                y=vol_df['avg_vol'],
                marker=dict(color=bar_colors, opacity=0.85),
                hovertemplate=f'<b>{event_name}</b><br>Day %{{x}}<br>Avg Volume: %{{y:.1f}}%<extra></extra>',
                showlegend=False
            ),
            row=row, col=col
        )
        
        fig.add_vline(x=0, line=dict(color=COLORS[2], dash='dash', width=1.5), row=row, col=col)
        fig.add_hline(y=100, line=dict(color=DARK_MUTED, dash='dot', width=1), row=row, col=col)
    
    # Update axes
    fig.update_xaxes(tickfont=dict(color=DARK_MUTED, size=9), gridcolor=DARK_GRID)
    fig.update_yaxes(tickfont=dict(color=DARK_MUTED, size=9), gridcolor=DARK_GRID)
    
    # Update subplot titles and add annotations
    existing_annotations = list(fig.layout.annotations)
    for annotation in existing_annotations:
        annotation.font = dict(color=DARK_TEXT, size=11, family=FONT_FAMILY)
    
    # Add vol change annotations
    for vc in vol_changes:
        vol_change_color = COLORS[3] if vc['vol_change'] > 0 else COLORS[2]
        axis_suffix = '' if vc['idx'] == 0 else str(vc['idx'] + 1)
        
        existing_annotations.append(dict(
            x=25, y=vc['max_y'] * 0.95,
            xref=f'x{axis_suffix}', yref=f'y{axis_suffix}',
            text=f"<b>{vc['vol_change']:+.1f}%</b>",
            showarrow=False,
            font=dict(size=10, color=vol_change_color, family=FONT_FAMILY),
            bgcolor=DARK_PANEL,
            bordercolor=vol_change_color,
            borderwidth=1, borderpad=3,
            xanchor='right', yanchor='top'
        ))
    
    fig.update_layout(
        annotations=existing_annotations,
        font=dict(family=FONT_FAMILY, color=DARK_TEXT),
        title=dict(
            text=f"Innovation Events: Sector-Wide Trading Volume Analysis<br>"
                 f"<sup style='color:{DARK_MUTED}'>Normalized to Event Day = 100% | Vol Change shown per event</sup>",
            font=dict(size=20, color=DARK_TEXT), x=0.5
        ),
        paper_bgcolor=DARK_BG,
        plot_bgcolor=DARK_PANEL,
        hoverlabel=dict(bgcolor=DARK_PANEL, font=dict(size=11, family=FONT_FAMILY)),
        height=300 * n_rows,
        width=1400,
        margin=dict(l=50, r=50, t=100, b=50)
    )
    
    if show:
        fig.show()
    
    filepath = f'{output_dir}/plotly_07_volume_analysis_combined.html'
    fig.write_html(filepath)
    print(f"✓ Saved: {filepath}")
    
    return fig


# =============================================================================
# 5. EXTENDED WINDOW ANALYSIS (±90 DAYS)
# =============================================================================

def create_extended_window_plot(
    all_stock_data: Dict[str, pd.DataFrame],
    events: Dict[str, Dict],
    output_dir: str = DEFAULT_OUTPUT_DIR,
    show: bool = True,
    window_days: int = 90
) -> go.Figure:
    """
    Create extended window analysis grid (±90 days).
    
    Parameters:
    -----------
    all_stock_data : dict
        ticker -> DataFrame
    events : dict
        Events dictionary
    output_dir : str
        Output directory
    show : bool
        Whether to display
    window_days : int
        Window size in days
        
    Returns:
    --------
    go.Figure
    """
    from src.scripts.common.sector_event_utils import extract_event_windows_multi
    
    ensure_output_dir(output_dir)
    
    print("=" * 80)
    print(f"EXTENDED EVENT WINDOW ANALYSIS (±{window_days} DAYS) - PLOTLY")
    print("=" * 80)
    
    # Extract extended windows
    extended_event_windows = {}
    
    for event_name, event_info in events.items():
        print(f"\n🚀 {event_info.get('icon', '📊')} {event_name} ({event_info['date']})")
        windows = extract_event_windows_multi(all_stock_data, event_info['date'], window_days=window_days)
        extended_event_windows[event_name] = windows
        print(f"   ✓ Extracted {window_days}-day windows for {len(windows)} companies")
    
    # Create subplot grid
    n_events = len(events)
    n_cols = 4
    n_rows = (n_events + n_cols - 1) // n_cols
    
    subplot_titles = [f"{info.get('icon', '📊')} {name}" for name, info in events.items()]
    
    fig = make_subplots(
        rows=n_rows, cols=n_cols,
        subplot_titles=subplot_titles,
        horizontal_spacing=0.05,
        vertical_spacing=0.12
    )
    
    return_annotations = []
    
    for idx, (event_name, event_info) in enumerate(events.items()):
        row = idx // n_cols + 1
        col = idx % n_cols + 1
        
        windows = extended_event_windows.get(event_name, {})
        if len(windows) == 0:
            continue
        
        # Calculate sector average
        days = sorted(set(t for w in windows.values() for t in w['t']))
        avg_returns = []
        
        for day in days:
            day_returns = []
            for w in windows.values():
                day_data = w[w['t'] == day]
                if len(day_data) > 0:
                    day_returns.append(day_data['Cumulative_Return'].values[0])
            if day_returns:
                avg_returns.append({'day': day, 'avg_return': np.mean(day_returns), 'std_return': np.std(day_returns)})
        
        if not avg_returns:
            continue
        
        returns_df = pd.DataFrame(avg_returns)
        
        # Confidence bands
        fig.add_trace(go.Scatter(x=returns_df['day'], y=returns_df['avg_return'] + returns_df['std_return'],
                                 mode='lines', line=dict(width=0), showlegend=False, hoverinfo='skip'), row=row, col=col)
        fig.add_trace(go.Scatter(x=returns_df['day'], y=returns_df['avg_return'] - returns_df['std_return'],
                                 mode='lines', line=dict(width=0), fill='tonexty', fillcolor='rgba(159, 176, 255, 0.2)',
                                 showlegend=False, hoverinfo='skip'), row=row, col=col)
        
        # Main line
        fig.add_trace(go.Scatter(
            x=returns_df['day'], y=returns_df['avg_return'], mode='lines',
            line=dict(color=COLORS[1], width=2.5), showlegend=False,
            hovertemplate=f"<b>{event_name}</b><br>Day: %{{x}}<br>Avg Return: %{{y:.2f}}%<extra></extra>"
        ), row=row, col=col)
        
        # Markers
        fig.add_vline(x=0, line_dash="dash", line_color=COLORS[2], line_width=2, row=row, col=col)
        fig.add_hline(y=0, line_dash="dot", line_color="rgba(255,255,255,0.3)", row=row, col=col)
        fig.add_vrect(x0=-window_days, x1=0, fillcolor="rgba(255,196,106,0.05)", line_width=0, row=row, col=col)
        fig.add_vrect(x0=0, x1=window_days, fillcolor="rgba(78,205,196,0.05)", line_width=0, row=row, col=col)
        
        # Final return annotation
        post_event_data = returns_df[returns_df['day'] > 0]
        final_return = post_event_data['avg_return'].iloc[-1] if len(post_event_data) > 0 else 0
        return_color = COLORS[3] if final_return > 0 else COLORS[2]
        
        axis_suffix = '' if idx == 0 else str(idx + 1)
        return_annotations.append(dict(
            x=window_days - 20, y=returns_df['avg_return'].max() * 0.85,
            xref=f'x{axis_suffix}', yref=f'y{axis_suffix}',
            text=f"<b>{window_days}-Day: {final_return:+.1f}%</b>",
            showarrow=False, font=dict(size=10, color=DARK_TEXT),
            bgcolor=return_color, bordercolor='rgba(255,255,255,0.3)',
            borderwidth=1, borderpad=4, opacity=0.9
        ))
    
    # Update layout
    fig.update_layout(**get_dark_layout())
    
    existing_annotations = list(fig.layout.annotations)
    for annotation in existing_annotations:
        annotation.font = dict(color=DARK_TEXT, size=11)
    
    fig.update_layout(
        annotations=existing_annotations + return_annotations,
        title=dict(
            text=f"Innovation Events: Sector-Wide Cumulative Return Analysis<br>"
                 f"<sup style='color:{DARK_MUTED}'>±{window_days} Trading Days Window (Shaded = 1 Std Dev)</sup>",
            font=dict(size=18)
        ),
        height=350 * n_rows,
        width=1600,
        margin=dict(l=60, r=40, t=100, b=60),
        showlegend=False
    )
    
    # Update axes
    for i in range(1, n_rows + 1):
        for j in range(1, n_cols + 1):
            fig.update_xaxes(title_text="Days" if i == n_rows else "", gridcolor=DARK_GRID,
                           tickfont=dict(color=DARK_MUTED, size=9), range=[-window_days-5, window_days+5], row=i, col=j)
            fig.update_yaxes(title_text="Avg Return (%)" if j == 1 else "", gridcolor=DARK_GRID,
                           tickfont=dict(color=DARK_MUTED, size=9), row=i, col=j)
    
    if show:
        fig.show()
    
    filepath = f'{output_dir}/plotly_extended_window_grid.html'
    fig.write_html(filepath, include_plotlyjs='cdn')
    print(f"✓ Saved: {filepath}")
    
    return fig


# =============================================================================
# 6. BUBBLE CHART - Event Response vs Long-term Performance
# =============================================================================

def create_bubble_chart_plot(
    tickers: List[str],
    all_event_windows: Dict[str, Dict[str, pd.DataFrame]],
    events: Dict[str, Dict],
    all_stock_data: Dict[str, pd.DataFrame],
    companies_df: pd.DataFrame = None,
    output_dir: str = DEFAULT_OUTPUT_DIR,
    show: bool = True,
    t_target: int = 30,
    ai_start_date: str = '2022-11-30'
) -> Tuple[go.Figure, pd.DataFrame]:
    """
    Create bubble chart: Event Response vs Long-term Performance.
    
    Parameters:
    -----------
    tickers : list
        List of ticker symbols
    all_event_windows : dict
        Event windows data
    events : dict
        Events dictionary
    all_stock_data : dict
        Stock data
    companies_df : pd.DataFrame, optional
        Company metadata
    output_dir : str
        Output directory
    show : bool
        Whether to display
    t_target : int
        Target day for event returns (default 30)
    ai_start_date : str
        Start date for long-term returns
        
    Returns:
    --------
    tuple : (fig, bubble_df)
    """
    ensure_output_dir(output_dir)
    
    print("Creating bubble chart: Event Response vs Long-term Performance...")
    
    # Calculate long-term returns (AI era)
    ai_start = pd.to_datetime(ai_start_date)
    longterm_data = []
    
    for ticker, df in all_stock_data.items():
        df_ai = df[df['Date'] >= ai_start].copy()
        if len(df_ai) > 0:
            start_price = df_ai['Close'].iloc[0]
            end_price = df_ai['Close'].iloc[-1]
            total_return = ((end_price / start_price) - 1) * 100
            longterm_data.append({'Ticker': ticker, 'Total_Return_Pct': total_return})
    
    longterm_df = pd.DataFrame(longterm_data)
    lt_map = longterm_df.set_index('Ticker')['Total_Return_Pct'].to_dict()
    
    # Metadata lookup
    name_map = {}
    industry_map = {}
    if companies_df is not None:
        if 'Ticker' in companies_df.columns and 'Company_Name' in companies_df.columns:
            name_map = companies_df.set_index('Ticker')['Company_Name'].to_dict()
        if 'Ticker' in companies_df.columns and 'Industry' in companies_df.columns:
            industry_map = companies_df.set_index('Ticker')['Industry'].to_dict()
    
    # Build bubble data
    bubble_data = []
    event_names = list(events.keys())
    
    for ticker in tickers:
        ticker = str(ticker)
        
        # Collect t_target values across events
        vals = []
        for ev in event_names:
            windows = all_event_windows.get(ev, {})
            w = windows.get(ticker)
            if w is None or len(w) == 0:
                continue
            
            trow = w[w['t'] == t_target]
            if len(trow) > 0:
                vals.append(float(trow['Cumulative_Return'].iloc[0]))
        
        if len(vals) < 1:
            continue
        
        avg_30 = float(np.mean(vals))
        total_return = float(lt_map.get(ticker, 0.0))
        
        # Classify consistency
        if avg_30 > 2 and total_return > 50:
            consistency = "Consistent Winner"
        elif avg_30 < -2 and total_return < 0:
            consistency = "Consistent Loser"
        else:
            consistency = "Mixed Performance"
        
        company_name = name_map.get(ticker, ticker)
        industry = industry_map.get(ticker, "Unknown")
        
        bubble_data.append({
            'Ticker': ticker,
            'Company_Name': company_name,
            'Industry': industry,
            'Avg_30d_Return': avg_30,
            'Total_Return': total_return,
            'Bubble_Size': abs(total_return) + 20,
            'Consistency': consistency,
            'N_events_used': len(vals)
        })
    
    bubble_df = pd.DataFrame(bubble_data)
    
    # Create figure
    fig = go.Figure()
    
    consistency_colors = {
        "Consistent Winner": COLORS[3],  # Teal
        "Consistent Loser": COLORS[2],   # Red
        "Mixed Performance": COLORS[0],  # Gold
    }
    
    for consistency in ["Consistent Winner", "Mixed Performance", "Consistent Loser"]:
        df_subset = bubble_df[bubble_df['Consistency'] == consistency]
        if df_subset.empty:
            continue
        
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
                customdata=df_subset[['Company_Name', 'Industry', 'N_events_used']].values,
                hovertemplate=(
                    "<b>%{text}</b><br>"
                    "%{customdata[0]}<br>"
                    "Industry: %{customdata[1]}<br>"
                    "Events used: %{customdata[2]}<br>"
                    f"Avg {t_target}-Day Return: %{{x:.1f}}%<br>"
                    "Total Return Since 2022: %{y:.1f}%<br>"
                    "<extra></extra>"
                )
            )
        )
    
    # Add reference lines
    fig.add_hline(y=0, line_dash="dot", line_color="rgba(255,255,255,0.4)")
    fig.add_vline(x=0, line_dash="dot", line_color="rgba(255,255,255,0.4)")
    
    # Add quadrant labels
    fig.add_annotation(x=0.95, y=0.95, xref='paper', yref='paper',
                      text="Strong Event + Long-term", showarrow=False,
                      font=dict(color=COLORS[3], size=10), xanchor='right')
    fig.add_annotation(x=0.05, y=0.05, xref='paper', yref='paper',
                      text="Weak Event + Long-term", showarrow=False,
                      font=dict(color=COLORS[2], size=10), xanchor='left')
    
    fig.update_layout(**get_dark_layout())
    fig.update_layout(
        title=dict(
            text=f"Innovation Companies: Event Response vs Long-term Performance<br>"
                 f"<sup style='color:{DARK_MUTED}'>Bubble size = Total Return magnitude | X = Avg {t_target}-day event return</sup>",
            font=dict(size=18)
        ),
        xaxis=dict(title=f"Average {t_target}-Day Event Return (%)", gridcolor=DARK_GRID),
        yaxis=dict(title="Total Return Since Nov 2022 (%)", gridcolor=DARK_GRID),
        legend=dict(
            x=0.02, y=0.98, xanchor='left', yanchor='top',
            bgcolor='rgba(13,16,36,0.9)', font=dict(size=11, color=DARK_TEXT)
        ),
        width=1000,
        height=700
    )
    
    if show:
        fig.show()
    
    filepath = f'{output_dir}/plotly_06_bubble_chart.html'
    fig.write_html(filepath, include_plotlyjs='cdn')
    print(f"   ✓ Saved: {filepath}")
    
    return fig, bubble_df


# =============================================================================
# 7. WEBSITE PLOTS (Main visualizations)
# =============================================================================

def create_website_plots(
    event_stats_df: pd.DataFrame,
    all_event_windows: Dict[str, Dict[str, pd.DataFrame]],
    events: Dict[str, Dict],
    all_stock_data: Dict[str, pd.DataFrame],
    tickers: List[str] = None,
    companies_df: pd.DataFrame = None,
    output_dir: str = DEFAULT_OUTPUT_DIR,
    show: bool = True,
    include_bubble: bool = True
) -> Tuple[go.Figure, go.Figure, go.Figure, go.Figure, Optional[go.Figure]]:
    """
    Create main website visualizations (5 plots including bubble chart).
    
    Parameters:
    -----------
    event_stats_df : pd.DataFrame
        Event statistics
    all_event_windows : dict
        Event windows data
    events : dict
        Events dictionary
    all_stock_data : dict
        Stock data
    tickers : list, optional
        List of tickers for bubble chart (if None, extracted from all_stock_data)
    companies_df : pd.DataFrame, optional
        Company metadata for bubble chart
    output_dir : str
        Output directory
    show : bool
        Whether to display
    include_bubble : bool
        Whether to include the bubble chart (default True)
        
    Returns:
    --------
    tuple : (fig1, fig2, fig3, fig4, fig5) where fig5 is the bubble chart (or None if include_bubble=False)
    """
    ensure_output_dir(output_dir)
    
    print("=" * 80)
    print("CREATING INTERACTIVE PLOTLY VISUALIZATIONS (Dark Theme)")
    print("=" * 80)
    print(f"✓ Output directory: {output_dir}")
    
    # Plot 1: Event Returns Bar Chart
    event_df = event_stats_df.sort_values('Avg_30d_Cumulative_Return_Pct', ascending=True)
    colors_bar = [COLORS[3] if x > 0 else COLORS[2] for x in event_df['Avg_30d_Cumulative_Return_Pct']]
    
    fig1 = go.Figure()
    fig1.add_trace(go.Bar(
        y=event_df['Event'],
        x=event_df['Avg_30d_Cumulative_Return_Pct'],
        orientation='h',
        marker=dict(color=colors_bar),
        text=[f"{x:.1f}%" for x in event_df['Avg_30d_Cumulative_Return_Pct']],
        textposition='outside',
        textfont=dict(color=DARK_TEXT, size=11),
        hovertemplate="<b>%{y}</b><br>Mean Return: %{x:.2f}%<extra></extra>"
    ))
    
    fig1.add_vline(x=0, line=dict(color='rgba(255,255,255,0.3)', dash='solid', width=1))
    
    fig1.update_layout(**get_dark_layout())
    fig1.update_layout(
        title=dict(
            text=f"Innovation Sector Response to Major AI Events<br>"
                 f"<sup style='color:{DARK_MUTED}'>Average 30-day return across 25 innovation companies</sup>",
            font=dict(size=18)
        ),
        xaxis=dict(title="Mean 30-Day Return (%)", gridcolor=DARK_GRID),
        yaxis=dict(title="", gridcolor=DARK_GRID),
        margin=dict(l=220, r=80, t=100, b=60),
        height=500
    )
    
    if show:
        fig1.show()
    
    fig1.write_html(f'{output_dir}/plotly_01_event_returns.html', include_plotlyjs='cdn')
    print(f"   ✓ Saved: {output_dir}/plotly_01_event_returns.html")
    
    # Plot 2: Sector Returns Overlay
    fig2 = go.Figure()
    
    for idx, (event_name, event_info) in enumerate(events.items()):
        windows = all_event_windows.get(event_name, {})
        if len(windows) == 0:
            continue
        
        days = sorted(set(t for w in windows.values() for t in w['t']))
        avg_returns = []
        
        for day in days:
            day_returns = [
                w[w['t'] == day]['Cumulative_Return'].values[0]
                for w in windows.values()
                if day in w['t'].values and len(w[w['t'] == day]) > 0
            ]
            if day_returns:
                avg_returns.append({'day': day, 'avg_return': np.mean(day_returns)})
        
        if avg_returns:
            returns_df = pd.DataFrame(avg_returns)
            fig2.add_trace(go.Scatter(
                x=returns_df['day'],
                y=returns_df['avg_return'],
                mode='lines',
                name=f"{event_info.get('icon', '📊')} {event_name}",
                line=dict(color=COLORS_EXTENDED[idx % len(COLORS_EXTENDED)], width=2.5),
                opacity=0.85,
                hovertemplate=f"<b>{event_name}</b><br>Day: %{{x}}<br>Avg Return: %{{y:.2f}}%<extra></extra>"
            ))
    
    fig2.add_vline(x=0, line_dash="dash", line_color=COLORS[2], annotation_text="Event Day",
                  annotation_font_color=DARK_TEXT)
    fig2.add_hline(y=0, line_dash="solid", line_color="rgba(255,255,255,0.4)", line_width=1.5)
    
    fig2.update_layout(**get_dark_layout())
    fig2.update_layout(
        title=dict(
            text=f"Innovation Sector: Average Returns by AI Event<br>"
                 f"<sup style='color:{DARK_MUTED}'>Mean cumulative return across 25 companies (±30 days)</sup>",
            font=dict(size=18)
        ),
        xaxis=dict(title="Days Relative to Event", gridcolor=DARK_GRID),
        yaxis=dict(title="Average Cumulative Return (%)", gridcolor=DARK_GRID),
        legend=dict(
            title=dict(text="Events", font=dict(color=DARK_TEXT)),
            x=1.02, y=0.98, xanchor='left', yanchor='top',
            bgcolor='rgba(13,16,36,0.9)', font=dict(size=10, color=DARK_TEXT)
        ),
        height=550,
        hovermode='x unified'
    )
    
    if show:
        fig2.show()
    
    fig2.write_html(f'{output_dir}/plotly_02_sector_returns_overlay.html', include_plotlyjs='cdn')
    print(f"   ✓ Saved: {output_dir}/plotly_02_sector_returns_overlay.html")
    
    # Plot 3: AI Era Performance
    ai_start = pd.to_datetime('2022-11-30')
    ai_era_data = []
    
    for ticker, df in all_stock_data.items():
        df_ai = df[df['Date'] >= ai_start].copy()
        if len(df_ai) > 0:
            start_price = df_ai['Close'].iloc[0]
            end_price = df_ai['Close'].iloc[-1]
            total_return = ((end_price / start_price) - 1) * 100
            ai_era_data.append({'Ticker': ticker, 'AI_Era_Return': total_return})
    
    ai_era_df = pd.DataFrame(ai_era_data).sort_values('AI_Era_Return', ascending=True)
    colors_ai = [COLORS[3] if x > 0 else COLORS[2] for x in ai_era_df['AI_Era_Return']]
    
    fig3 = go.Figure()
    fig3.add_trace(go.Bar(
        y=ai_era_df['Ticker'],
        x=ai_era_df['AI_Era_Return'],
        orientation='h',
        marker=dict(color=colors_ai),
        text=[f"{x:.0f}%" for x in ai_era_df['AI_Era_Return']],
        textposition='outside',
        textfont=dict(color=DARK_TEXT, size=9),
        hovertemplate="<b>%{y}</b><br>Return: %{x:.1f}%<extra></extra>"
    ))
    
    fig3.update_layout(**get_dark_layout())
    fig3.update_layout(
        title=dict(
            text=f"Innovation Companies: Performance Since ChatGPT Launch (Nov 2022)<br>"
                 f"<sup style='color:{DARK_MUTED}'>Total return from November 2022 to present</sup>",
            font=dict(size=18)
        ),
        xaxis=dict(title="Total Return (%)", gridcolor=DARK_GRID),
        yaxis=dict(title="", tickfont=dict(size=9), gridcolor=DARK_GRID),
        margin=dict(l=80, r=80, t=100, b=60),
        height=700
    )
    
    if show:
        fig3.show()
    
    fig3.write_html(f'{output_dir}/plotly_03_ai_era_performance.html', include_plotlyjs='cdn')
    print(f"   ✓ Saved: {output_dir}/plotly_03_ai_era_performance.html")
    
    # Plot 4: Individual Event Windows Grid
    n_events = len(events)
    n_cols = 4
    n_rows = (n_events + n_cols - 1) // n_cols
    
    subplot_titles = [f"{info.get('icon', '📊')} {name}" for name, info in events.items()]
    
    fig4 = make_subplots(
        rows=n_rows, cols=n_cols,
        subplot_titles=subplot_titles,
        horizontal_spacing=0.05,
        vertical_spacing=0.12
    )
    
    for idx, (event_name, event_info) in enumerate(events.items()):
        row = idx // n_cols + 1
        col = idx % n_cols + 1
        
        windows = all_event_windows.get(event_name, {})
        if len(windows) == 0:
            continue
        
        days = sorted(set(t for w in windows.values() for t in w['t']))
        avg_returns = []
        
        for day in days:
            day_returns = [
                w[w['t'] == day]['Cumulative_Return'].values[0]
                for w in windows.values()
                if day in w['t'].values and len(w[w['t'] == day]) > 0
            ]
            if day_returns:
                avg_returns.append({'day': day, 'avg_return': np.mean(day_returns), 'std_return': np.std(day_returns)})
        
        if not avg_returns:
            continue
        
        returns_df = pd.DataFrame(avg_returns)
        
        # Confidence band
        fig4.add_trace(go.Scatter(x=returns_df['day'], y=returns_df['avg_return'] + returns_df['std_return'],
                                  mode='lines', line=dict(width=0), showlegend=False, hoverinfo='skip'), row=row, col=col)
        fig4.add_trace(go.Scatter(x=returns_df['day'], y=returns_df['avg_return'] - returns_df['std_return'],
                                  mode='lines', line=dict(width=0), fill='tonexty', fillcolor='rgba(159, 176, 255, 0.2)',
                                  showlegend=False, hoverinfo='skip'), row=row, col=col)
        
        # Main line
        fig4.add_trace(go.Scatter(
            x=returns_df['day'], y=returns_df['avg_return'], mode='lines',
            line=dict(color=COLORS[1], width=2.5), showlegend=False,
            hovertemplate=f"<b>{event_name}</b><br>Day: %{{x}}<br>Return: %{{y:.2f}}%<extra></extra>"
        ), row=row, col=col)
        
        fig4.add_vline(x=0, line_dash="dash", line_color=COLORS[2], line_width=1.5, row=row, col=col)
        fig4.add_hline(y=0, line_dash="dot", line_color="rgba(255,255,255,0.3)", row=row, col=col)
    
    fig4.update_layout(**get_dark_layout())
    fig4.update_layout(
        title=dict(
            text=f"Innovation Events: Individual Event Windows<br>"
                 f"<sup style='color:{DARK_MUTED}'>Sector average cumulative returns (±30 days)</sup>",
            font=dict(size=18)
        ),
        height=300 * n_rows,
        width=1500,
        margin=dict(l=60, r=40, t=100, b=60),
        showlegend=False
    )
    
    for annotation in fig4.layout.annotations:
        annotation.font = dict(color=DARK_TEXT, size=11)
    
    fig4.update_xaxes(gridcolor=DARK_GRID, tickfont=dict(color=DARK_MUTED, size=9))
    fig4.update_yaxes(gridcolor=DARK_GRID, tickfont=dict(color=DARK_MUTED, size=9))
    
    if show:
        fig4.show()
    
    fig4.write_html(f'{output_dir}/plotly_04_individual_windows.html', include_plotlyjs='cdn')
    print(f"   ✓ Saved: {output_dir}/plotly_04_individual_windows.html")
    
    # Plot 5: Bubble Chart (Event Response vs Long-term Performance)
    fig5 = None
    if include_bubble:
        # Get tickers if not provided
        if tickers is None:
            tickers = list(all_stock_data.keys())
        
        # Calculate long-term returns (AI era) for bubble chart
        ai_start = pd.to_datetime('2022-11-30')
        longterm_data = []
        for ticker, df in all_stock_data.items():
            df_ai = df[df['Date'] >= ai_start].copy()
            if len(df_ai) > 0:
                start_price = df_ai['Close'].iloc[0]
                end_price = df_ai['Close'].iloc[-1]
                total_return = ((end_price / start_price) - 1) * 100
                longterm_data.append({'Ticker': ticker, 'Total_Return_Pct': total_return})
        longterm_df = pd.DataFrame(longterm_data)
        
        # Use the working bubble chart function from plotting_help
        fig5, _ = plot_bubble_event_vs_longterm(
            tickers=tickers,
            events=events,
            windows_by_event=all_event_windows,
            longterm_df=longterm_df,
            companies_df=companies_df,
            t_target=30,
            longterm_col="Total_Return_Pct",
            longterm_label="Total Return Since Nov 2022 (%)",
            output_dir=output_dir,
            output_name="plotly_06_bubble_chart.html",
            title="Innovation Companies: Event Response vs Long-term Performance",
            subtitle="Bubble size = Total Return magnitude | X = Avg 30-day event return",
            colors=COLORS,
            dark_text=DARK_TEXT,
            dark_muted=DARK_MUTED,
            get_dark_layout_fn=get_dark_layout,
        )
        # Note: plot_bubble_event_vs_longterm already shows and saves the figure
    
    print("\n✅ All Plotly visualizations created and exported!")
    
    return fig1, fig2, fig3, fig4, fig5


# =============================================================================
# MAIN FUNCTION - Generate All Plots
# =============================================================================

def generate_all_innovation_plotly_plots(
    all_event_windows: Dict[str, Dict[str, pd.DataFrame]],
    events: Dict[str, Dict],
    event_stats_df: pd.DataFrame,
    all_stock_data: Dict[str, pd.DataFrame],
    companies_df: pd.DataFrame = None,
    output_dir: str = DEFAULT_OUTPUT_DIR,
    show: bool = False
) -> Dict[str, Any]:
    """
    Generate all Plotly visualizations for innovation sector analysis.
    
    Parameters:
    -----------
    all_event_windows : dict
        Event windows data
    events : dict
        Events dictionary
    event_stats_df : pd.DataFrame
        Event statistics
    all_stock_data : dict
        Stock data
    companies_df : pd.DataFrame, optional
        Company information
    output_dir : str
        Output directory
    show : bool
        Whether to display plots
        
    Returns:
    --------
    dict : Dictionary of all created figures
    """
    results = {}
    
    # 1. Per-event sector plots
    results['event_plots'] = create_event_sector_plots(
        all_event_windows, events, output_dir, show
    )
    
    # 2. Cross-event comparison plots
    results['comparison_plots'] = create_cross_event_comparison_plots(
        event_stats_df, output_dir, show
    )
    
    # 3. AI Era performance
    results['ai_era_plot'] = create_ai_era_performance_plot(
        all_stock_data, companies_df, output_dir, show
    )
    
    # 4. Volume analysis
    results['volume_plot'] = create_volume_analysis_plot(
        all_event_windows, events, output_dir, show
    )
    
    # 5. Extended window analysis
    results['extended_window_plot'] = create_extended_window_plot(
        all_stock_data, events, output_dir, show
    )
    
    # 6. Website plots (includes bubble chart)
    tickers = list(all_stock_data.keys())
    results['website_plots'] = create_website_plots(
        event_stats_df=event_stats_df,
        all_event_windows=all_event_windows,
        events=events,
        all_stock_data=all_stock_data,
        tickers=tickers,
        companies_df=companies_df,
        output_dir=output_dir,
        show=show,
        include_bubble=True
    )
    
    print("\n" + "=" * 80)
    print("✅ ALL INNOVATION SECTOR PLOTLY VISUALIZATIONS COMPLETE!")
    print("=" * 80)
    
    return results
