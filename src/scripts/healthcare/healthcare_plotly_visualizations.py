"""
Healthcare Sector Plotly Visualizations
========================================

This module provides all Plotly visualization functions for the Healthcare Sector Event Analysis.
It externalizes the plotting code from healthcare_sector_event_analysis.ipynb for cleaner notebooks.

Usage:
    from src.scripts.healthcare.healthcare_plotly_visualizations import (
        create_event_sector_plots,
        create_cross_event_comparison_plots,
        create_ai_era_performance_plots,
        create_volume_analysis_plots,
        create_extended_window_plots,
        create_website_plots,
        generate_all_healthcare_plotly_plots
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
from src.utils.plotting_help import plot_bubble_event_vs_longterm, plot_event_windows_grid

# =============================================================================
# CONSTANTS
# =============================================================================

FONT_FAMILY = 'Inter, -apple-system, BlinkMacSystemFont, sans-serif'

DEFAULT_OUTPUT_DIR = 'data/healthcare_sector_exports/plotly'


# =============================================================================
# HELPER FUNCTIONS
# =============================================================================

def ensure_output_dir(output_dir: str) -> None:
    """Create output directory if it doesn't exist."""
    os.makedirs(output_dir, exist_ok=True)


def get_safe_filename(name: str) -> str:
    """Convert event name to safe filename."""
    return name.replace(' ', '_').replace('-', '_').replace('/', '_').replace('(', '').replace(')', '')


def get_color_for_value(value: float, positive: str = COLORS[3], negative: str = COLORS[2]) -> str:
    """Return color based on positive/negative value."""
    return positive if value > 0 else negative


def get_base_layout(title: str, subtitle: str, height: int = 550) -> dict:
    """Get base layout for plots."""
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


def style_axis(title: str = '') -> dict:
    """Style axis with dark theme."""
    return dict(
        title=dict(text=title),
        tickfont=dict(color=DARK_MUTED),
        gridcolor=DARK_GRID,
        zerolinecolor=DARK_ZEROLINE
    )


# =============================================================================
# 1. PER-EVENT SECTOR VISUALIZATIONS (2x2 subplot for each event)
# =============================================================================

def create_single_event_plot(
    event_name: str,
    event_info: Dict,
    windows: Dict[str, pd.DataFrame],
    companies_df: pd.DataFrame,
    tickers: List[str],
    output_dir: str = DEFAULT_OUTPUT_DIR,
    show: bool = True
) -> go.Figure:
    """
    Create a detailed sector visualization for a single healthcare event.
    Shows 2 plots: Sector Average Return with Volatility Band and 30-Day Cumulative Return by Company.
    
    Parameters:
    -----------
    event_name : str
        Name of the event
    event_info : dict
        Event metadata (icon, date, domain, primary_beneficiaries, etc.)
    windows : dict
        Dictionary of ticker -> DataFrame with event window data
    companies_df : pd.DataFrame
        Company metadata with Ticker and Industry columns
    tickers : list
        List of all tickers
    output_dir : str
        Output directory for HTML files
    show : bool
        Whether to display the plot
        
    Returns:
    --------
    go.Figure : The created figure
    """
    ensure_output_dir(output_dir)
    
    if len(windows) < 5:
        print(f"   ⚠️ Skipping {event_name}: insufficient data ({len(windows)} companies)")
        return None
    
    # Get beneficiaries for highlighting in bar chart
    beneficiaries = event_info.get('primary_beneficiaries', [])
    
    # Calculate final returns for bar chart
    final_returns = []
    for ticker, window in windows.items():
        final_return = window[window['t'] == window['t'].max()]['Cumulative_Return'].values[0]
        company_info = companies_df[companies_df['Ticker'] == ticker]
        final_returns.append({
            'Ticker': ticker,
            'Return': final_return,
            'Is_Beneficiary': ticker in beneficiaries
        })
    returns_df = pd.DataFrame(final_returns).sort_values('Return', ascending=True)
    
    # Create 1x2 subplot figure with 2 plots
    fig = make_subplots(
        rows=1, cols=2,
        subplot_titles=[
            "Sector Average Return with Volatility Band",
            "30-Day Cumulative Return by Company"
        ],
        horizontal_spacing=0.10,
        column_widths=[0.5, 0.5]
    )
    
    # =========================================================================
    # PLOT 1: Sector Average with Confidence Band (left)
    # =========================================================================
    all_t = sorted(set(t for window in windows.values() for t in window['t']))
    sector_stats = []
    for t in all_t:
        returns_at_t = [window[window['t'] == t]['Cumulative_Return'].values[0] 
                       for window in windows.values() if t in window['t'].values]
        if returns_at_t:
            sector_stats.append({
                't': t,
                'mean': np.mean(returns_at_t),
                'std': np.std(returns_at_t),
                'median': np.median(returns_at_t)
            })
    
    stats_df = pd.DataFrame(sector_stats)
    
    # Upper bound
    fig.add_trace(
        go.Scatter(
            x=stats_df['t'],
            y=stats_df['mean'] + stats_df['std'],
            mode='lines',
            line=dict(width=0),
            showlegend=False,
            hoverinfo='skip',
        ),
        row=1, col=1
    )
    
    # Lower bound with fill
    fig.add_trace(
        go.Scatter(
            x=stats_df['t'],
            y=stats_df['mean'] - stats_df['std'],
            mode='lines',
            line=dict(width=0),
            fill='tonexty',
            fillcolor='rgba(159, 176, 255, 0.25)',
            name='±1 Std Dev',
            showlegend=True,
            hoverinfo='skip',
        ),
        row=1, col=1
    )
    
    # Average line
    fig.add_trace(
        go.Scatter(
            x=stats_df['t'],
            y=stats_df['mean'],
            mode='lines',
            name='Sector Mean',
            line=dict(color=COLORS[1], width=3),
            showlegend=True,
            hovertemplate="Day: %{x}<br>Mean Return: %{y:.2f}%<extra></extra>",
        ),
        row=1, col=1
    )
    
    # Median line
    fig.add_trace(
        go.Scatter(
            x=stats_df['t'],
            y=stats_df['median'],
            mode='lines',
            name='Sector Median',
            line=dict(color=COLORS[0], width=2, dash='dash'),
            showlegend=True,
            hovertemplate="Day: %{x}<br>Median Return: %{y:.2f}%<extra></extra>",
        ),
        row=1, col=1
    )
    
    fig.add_vline(x=0, line_dash="dash", line_color=COLORS[2], line_width=2, row=1, col=1)
    fig.add_hline(y=0, line_dash="dot", line_color="rgba(255,255,255,0.3)", row=1, col=1)
    
    # =========================================================================
    # PLOT 2: 30-Day Returns Bar Chart (right)
    # =========================================================================
    bar_colors = [COLORS[3] if x > 0 else COLORS[2] for x in returns_df['Return']]
    marker_line_colors = [COLORS[0] if is_benef else 'rgba(0,0,0,0)' 
                          for is_benef in returns_df['Is_Beneficiary']]
    marker_line_widths = [3 if is_benef else 0 for is_benef in returns_df['Is_Beneficiary']]
    
    fig.add_trace(
        go.Bar(
            y=returns_df['Ticker'],
            x=returns_df['Return'],
            orientation='h',
            marker=dict(
                color=bar_colors,
                line=dict(color=marker_line_colors, width=marker_line_widths)
            ),
            text=[f"{x:.1f}%" for x in returns_df['Return']],
            textposition='outside',
            textfont=dict(color=DARK_TEXT, size=9),
            showlegend=False,
            hovertemplate="<b>%{y}</b><br>30-Day Return: %{x:.2f}%<extra></extra>",
        ),
        row=1, col=2
    )
    
    fig.add_vline(x=0, line_dash="solid", line_color="rgba(255,255,255,0.3)", line_width=1, row=1, col=2)
    
    # =========================================================================
    # Apply dark theme and final layout
    # =========================================================================
    fig.update_layout(**get_dark_layout())
    fig.update_layout(
        title=dict(
            text=f"{event_info['icon']} {event_name} ({event_info['date']})<br><sup style='color:{DARK_MUTED}'>{event_info['domain']} | {len(windows)} companies analyzed</sup>",
            font=dict(size=18)
        ),
        height=550,
        width=1400,
        margin=dict(l=100, r=80, t=120, b=60),
        
        # Single legend for sector stats
        legend=dict(
            title=dict(text="Sector Stats", font=dict(color=DARK_TEXT, size=11)),
            x=0.01, y=0.98, xanchor='left', yanchor='top',
            bgcolor='rgba(13,16,36,0.9)', bordercolor='rgba(255,255,255,0.08)',
            borderwidth=1, font=dict(color=DARK_TEXT, size=10),
        ),
    )
    
    # Update axes labels
    fig.update_xaxes(title_text="Days Relative to Launch", row=1, col=1)
    fig.update_yaxes(title_text="Cumulative Return (%)", row=1, col=1)
    fig.update_xaxes(title_text="30-Day Cumulative Return (%)", row=1, col=2)
    fig.update_yaxes(title_text="", row=1, col=2)
    
    # Update all axes with dark theme
    for j in range(1, 3):
        fig.update_xaxes(gridcolor=DARK_GRID, zerolinecolor=DARK_ZEROLINE, 
                       tickfont=dict(color=DARK_MUTED), row=1, col=j)
        fig.update_yaxes(gridcolor=DARK_GRID, zerolinecolor=DARK_ZEROLINE, 
                       tickfont=dict(color=DARK_MUTED), row=1, col=j)
    
    # Update subplot titles color
    for annotation in fig['layout']['annotations']:
        annotation['font'] = dict(color=DARK_TEXT, size=13)
    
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
    companies_df: pd.DataFrame,
    tickers: List[str],
    output_dir: str = DEFAULT_OUTPUT_DIR,
    show: bool = True
) -> Dict[str, go.Figure]:
    """
    Create sector visualizations for all healthcare events.
    
    Parameters:
    -----------
    all_event_windows : dict
        event_name -> {ticker -> DataFrame}
    events : dict
        Events dictionary with metadata
    companies_df : pd.DataFrame
        Company metadata
    tickers : list
        List of tickers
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
        fig = create_single_event_plot(
            event_name, event_info, windows, companies_df, tickers, output_dir, show
        )
        if fig is not None:
            figures[event_name] = fig
    
    print("\n" + "=" * 80)
    print("✓ All sector-wide Plotly visualizations complete!")
    print("=" * 80)
    
    return figures


# =============================================================================
# 2. CROSS-EVENT COMPARISON CHARTS (4 plots)
# =============================================================================

def create_cross_event_comparison_plots(
    event_stats_df: pd.DataFrame,
    output_dir: str = DEFAULT_OUTPUT_DIR,
    show: bool = True
) -> Tuple[go.Figure, go.Figure, go.Figure, go.Figure]:
    """
    Create 4 cross-event comparison plots for healthcare sector.
    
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
        fig.write_html(filepath, include_plotlyjs='cdn')
        print(f"✓ Saved: {filepath}")
    
    print("=" * 80)
    print("CREATING CROSS-EVENT COMPARISON PLOTS")
    print("=" * 80)
    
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
        **get_base_layout('Average Healthcare Sector 30-Day Return by Innovation', 
                         'Cross-event comparison of healthcare sector impact'),
        xaxis=style_axis('Average Cumulative Return (%)'),
        yaxis=style_axis(''),
        margin=dict(l=280, r=80, t=100, b=60),
        shapes=[dict(type='line', x0=0, x1=0, y0=0, y1=1, xref='x', yref='y domain',
                    line=dict(color=DARK_ZEROLINE, dash='solid', width=1))]
    )
    save_and_show(fig1, 'plotly_07_avg_30d_return_by_event.html')
    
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
                         'Standard deviation of 30-day returns across healthcare companies'),
        xaxis=style_axis('Standard Deviation of 30-Day Returns (%)'),
        yaxis=style_axis(''),
        margin=dict(l=280, r=80, t=100, b=60)
    )
    save_and_show(fig2, 'plotly_08_cross_sectional_dispersion.html')
    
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
        **get_base_layout('Healthcare Companies with Positive vs Negative 30-Day Returns',
                         'Number of companies by return direction after each innovation'),
        xaxis=style_axis(''),
        yaxis=style_axis('Number of Companies'),
        barmode='group',
        margin=dict(l=60, r=40, t=100, b=200)
    )
    fig3.update_layout(
        legend=dict(orientation='h', yanchor='bottom', y=1.02, xanchor='center', x=0.5,
                   font=dict(color=DARK_TEXT, size=11), bgcolor='rgba(13,16,36,0.9)')
    )
    fig3.update_xaxes(tickangle=45)
    save_and_show(fig3, 'plotly_09_winners_vs_losers.html')
    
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
            name='Worst' if i == event_stats_df.index[0] else None,
            showlegend=(i == event_stats_df.index[0]),
            hovertemplate=f"<b>{row['Event']}</b><br>Worst: {row['Worst_30d_Return_Pct']:.1f}%<extra></extra>"
        ))
        fig4.add_trace(go.Scatter(
            x=[row['Best_30d_Return_Pct']],
            y=[row['Event']],
            mode='markers',
            marker=dict(color=COLORS[3], size=12, symbol='circle'),
            name='Best' if i == event_stats_df.index[0] else None,
            showlegend=(i == event_stats_df.index[0]),
            hovertemplate=f"<b>{row['Event']}</b><br>Best: {row['Best_30d_Return_Pct']:.1f}%<extra></extra>"
        ))
        fig4.add_trace(go.Scatter(
            x=[row['Avg_30d_Cumulative_Return_Pct']],
            y=[row['Event']],
            mode='markers',
            marker=dict(color=COLORS[0], size=10, symbol='square'),
            name='Average' if i == event_stats_df.index[0] else None,
            showlegend=(i == event_stats_df.index[0]),
            hovertemplate=f"<b>{row['Event']}</b><br>Average: {row['Avg_30d_Cumulative_Return_Pct']:.1f}%<extra></extra>"
        ))
    
    fig4.update_layout(
        **get_base_layout('Healthcare Sector: 30-Day Return Range by Innovation', 
                         'Best (○) ─ Worst (○) range with Average (■)'),
        xaxis=style_axis('Cumulative Return (%)'),
        yaxis=style_axis(''),
        margin=dict(l=280, r=80, t=100, b=60),
        shapes=[dict(type='line', x0=0, x1=0, y0=0, y1=1, xref='x', yref='y domain',
                    line=dict(color=DARK_ZEROLINE, dash='dash', width=1))]
    )
    fig4.update_layout(
        legend=dict(orientation='h', yanchor='bottom', y=1.02, xanchor='center', x=0.5,
                   font=dict(color=DARK_TEXT, size=11), bgcolor='rgba(13,16,36,0.9)')
    )
    save_and_show(fig4, 'plotly_10_return_range_dumbbell.html')
    
    print("\n" + "=" * 80)
    print("✓ All 4 Plotly cross-event comparison charts exported!")
    print("=" * 80)
    
    return fig1, fig2, fig3, fig4


# =============================================================================
# 3. AI ERA PERFORMANCE PLOTS
# =============================================================================

def create_ai_era_performance_plots(
    all_stock_data: Dict[str, pd.DataFrame],
    companies_df: pd.DataFrame,
    output_dir: str = DEFAULT_OUTPUT_DIR,
    show: bool = True,
    start_date: str = '2022-11-30'
) -> Tuple[go.Figure, go.Figure, go.Figure, go.Figure]:
    """
    Create AI Era performance visualizations (from ChatGPT launch to present).
    
    Returns:
    --------
    tuple : (fig_main, fig_industry_avg, fig_industry_dist, fig_combined)
    """
    ensure_output_dir(output_dir)
    
    print("=" * 80)
    print("LONG-TERM AI ERA HEALTHCARE PERFORMANCE (2022-Present)")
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
            company_info = companies_df[companies_df['Ticker'] == ticker]
            industry = company_info['Industry'].values[0] if len(company_info) > 0 else 'Other'
            ai_era_data.append({'Ticker': ticker, 'AI_Era_Return': total_return, 'Industry': industry})
    
    ai_era_df = pd.DataFrame(ai_era_data).sort_values('AI_Era_Return', ascending=True)
    
    # Main performance bar chart
    colors_ai = [COLORS[3] if x > 0 else COLORS[2] for x in ai_era_df['AI_Era_Return']]
    
    fig_main = go.Figure()
    fig_main.add_trace(go.Bar(
        y=ai_era_df['Ticker'],
        x=ai_era_df['AI_Era_Return'],
        orientation='h',
        marker=dict(color=colors_ai, opacity=0.85),
        text=[f"{x:.0f}%" for x in ai_era_df['AI_Era_Return']],
        textposition='outside',
        textfont=dict(color=DARK_TEXT, size=9),
        hovertemplate="<b>%{y}</b><br>Total Return: %{x:.2f}%<extra></extra>"
    ))
    
    fig_main.add_vline(x=0, line=dict(color=DARK_ZEROLINE, dash='solid', width=1))
    
    fig_main.update_layout(
        **get_base_layout('Healthcare Companies: Performance Since ChatGPT Launch (Nov 2022)',
                         'Total return from November 2022 to present', height=700),
        xaxis=style_axis('Total Return (%)'),
        yaxis=style_axis(''),
        margin=dict(l=80, r=80, t=100, b=60)
    )
    
    if show:
        fig_main.show()
    
    fig_main.write_html(f'{output_dir}/plotly_ai_era_performance.html', include_plotlyjs='cdn')
    print(f"✓ Saved: {output_dir}/plotly_ai_era_performance.html")
    
    # Industry Average Returns
    industry_avg = ai_era_df.groupby('Industry')['AI_Era_Return'].mean().sort_values()
    colors_ind = [COLORS[3] if x > 0 else COLORS[2] for x in industry_avg]
    
    fig_industry_avg = go.Figure()
    fig_industry_avg.add_trace(go.Bar(
        y=industry_avg.index,
        x=industry_avg.values,
        orientation='h',
        marker=dict(color=colors_ind, opacity=0.85),
        text=[f"{x:.1f}%" for x in industry_avg.values],
        textposition='outside',
        textfont=dict(color=DARK_TEXT, size=10),
        hovertemplate="<b>%{y}</b><br>Avg Return: %{x:.2f}%<extra></extra>"
    ))
    
    fig_industry_avg.add_vline(x=0, line=dict(color=DARK_ZEROLINE, dash='solid', width=1))
    
    fig_industry_avg.update_layout(
        **get_base_layout('AI Era: Average Return by Healthcare Industry',
                         'Industry average total return since November 2022'),
        xaxis=style_axis('Average Total Return (%)'),
        yaxis=style_axis(''),
        margin=dict(l=280, r=80, t=100, b=60)
    )
    
    if show:
        fig_industry_avg.show()
    
    fig_industry_avg.write_html(f'{output_dir}/plotly_ai_era_industry_avg_returns.html', include_plotlyjs='cdn')
    print(f"✓ Saved: {output_dir}/plotly_ai_era_industry_avg_returns.html")
    
    # Industry Distribution Box Plot
    fig_industry_dist = go.Figure()
    
    industries = ai_era_df['Industry'].unique()
    for idx, industry in enumerate(industries):
        industry_data = ai_era_df[ai_era_df['Industry'] == industry]['AI_Era_Return']
        fig_industry_dist.add_trace(go.Box(
            y=industry_data,
            name=industry[:25] + '...' if len(industry) > 25 else industry,
            marker_color=COLORS_EXTENDED[idx % len(COLORS_EXTENDED)],
            boxmean=True
        ))
    
    fig_industry_dist.add_hline(y=0, line=dict(color=DARK_ZEROLINE, dash='dash', width=1))
    
    fig_industry_dist.update_layout(
        **get_base_layout('AI Era: Return Distribution by Healthcare Industry',
                         'Box plot showing return spread within each industry', height=550),
        xaxis=style_axis(''),
        yaxis=style_axis('Total Return (%)'),
        showlegend=False,
        margin=dict(l=60, r=40, t=100, b=120)
    )
    fig_industry_dist.update_xaxes(tickangle=45)
    
    if show:
        fig_industry_dist.show()
    
    fig_industry_dist.write_html(f'{output_dir}/plotly_ai_era_industry_distribution.html', include_plotlyjs='cdn')
    print(f"✓ Saved: {output_dir}/plotly_ai_era_industry_distribution.html")
    
    # Combined figure
    fig_combined = make_subplots(
        rows=1, cols=2,
        subplot_titles=['Performance Ranking', 'Industry Average Returns'],
        column_widths=[0.6, 0.4],
        horizontal_spacing=0.08
    )
    
    fig_combined.add_trace(go.Bar(
        y=ai_era_df['Ticker'],
        x=ai_era_df['AI_Era_Return'],
        orientation='h',
        marker=dict(color=colors_ai, opacity=0.85),
        text=[f"{x:.0f}%" for x in ai_era_df['AI_Era_Return']],
        textposition='outside',
        textfont=dict(color=DARK_TEXT, size=8),
        hovertemplate="<b>%{y}</b><br>Return: %{x:.1f}%<extra></extra>",
        showlegend=False
    ), row=1, col=1)
    
    fig_combined.add_trace(go.Bar(
        y=industry_avg.index,
        x=industry_avg.values,
        orientation='h',
        marker=dict(color=colors_ind, opacity=0.85),
        text=[f"{x:.1f}%" for x in industry_avg.values],
        textposition='outside',
        textfont=dict(color=DARK_TEXT, size=9),
        hovertemplate="<b>%{y}</b><br>Avg Return: %{x:.1f}%<extra></extra>",
        showlegend=False
    ), row=1, col=2)
    
    fig_combined.add_vline(x=0, line=dict(color=DARK_ZEROLINE, dash='solid', width=1), row=1, col=1)
    fig_combined.add_vline(x=0, line=dict(color=DARK_ZEROLINE, dash='solid', width=1), row=1, col=2)
    
    fig_combined.update_layout(**get_dark_layout())
    fig_combined.update_layout(
        title=dict(
            text=f"Healthcare Sector: AI Era Performance (Since ChatGPT Launch)<br>"
                 f"<sup style='color:{DARK_MUTED}'>November 2022 to Present</sup>",
            font=dict(size=18)
        ),
        height=700,
        width=1500,
        margin=dict(l=80, r=80, t=100, b=60)
    )
    
    for annotation in fig_combined.layout.annotations:
        annotation.font = dict(color=DARK_TEXT, size=12)
    
    fig_combined.update_xaxes(gridcolor=DARK_GRID, tickfont=dict(color=DARK_MUTED))
    fig_combined.update_yaxes(gridcolor=DARK_GRID, tickfont=dict(color=DARK_MUTED, size=8))
    
    if show:
        fig_combined.show()
    
    fig_combined.write_html(f'{output_dir}/plotly_ai_era_industry_combined.html', include_plotlyjs='cdn')
    print(f"✓ Saved: {output_dir}/plotly_ai_era_industry_combined.html")
    
    return fig_main, fig_industry_avg, fig_industry_dist, fig_combined


# =============================================================================
# 4. VOLUME ANALYSIS PLOTS
# =============================================================================

def create_volume_analysis_plots(
    all_event_windows: Dict[str, Dict[str, pd.DataFrame]],
    events: Dict[str, Dict],
    output_dir: str = DEFAULT_OUTPUT_DIR,
    show: bool = True
) -> Tuple[go.Figure, go.Figure]:
    """
    Create volume analysis visualizations around healthcare events.
    
    Returns:
    --------
    tuple : (fig_combined, fig_summary)
    """
    ensure_output_dir(output_dir)
    
    print("=" * 80)
    print("VOLUME ANALYSIS AROUND HEALTHCARE INNOVATIONS")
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
    
    # Create Plotly subplots
    n_events = len(volume_analysis_data)
    n_cols = 4
    n_rows = (n_events + n_cols - 1) // n_cols
    
    subplot_titles = [name[:35] + '...' if len(name) > 35 else name for name in volume_analysis_data.keys()]
    
    fig = make_subplots(
        rows=n_rows, cols=n_cols,
        subplot_titles=subplot_titles,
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
        
        vol_changes.append({
            'idx': idx, 'row': row, 'col': col, 
            'vol_change': vol_change, 'max_y': vol_df['avg_vol'].max(),
            'event_name': event_name
        })
        
        bar_colors = [COLORS[3] if v > 100 else COLORS[6] for v in vol_df['avg_vol']]
        
        fig.add_trace(
            go.Bar(
                x=vol_df['day'],
                y=vol_df['avg_vol'],
                marker=dict(color=bar_colors, opacity=0.85),
                hovertemplate=f'<b>{event_name[:25]}</b><br>Day %{{x}}<br>Avg Volume: %{{y:.1f}}%<extra></extra>',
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
        annotation.font = dict(color=DARK_TEXT, size=10, family=FONT_FAMILY)
    
    for vc in vol_changes:
        vol_change_color = COLORS[3] if vc['vol_change'] > 0 else COLORS[2]
        axis_suffix = '' if vc['idx'] == 0 else str(vc['idx'] + 1)
        
        existing_annotations.append(dict(
            x=25, y=vc['max_y'] * 0.95,
            xref=f'x{axis_suffix}', yref=f'y{axis_suffix}',
            text=f"<b>{vc['vol_change']:+.1f}%</b>",
            showarrow=False,
            font=dict(size=9, color=vol_change_color, family=FONT_FAMILY),
            bgcolor=DARK_PANEL,
            bordercolor=vol_change_color,
            borderwidth=1, borderpad=3,
            xanchor='right', yanchor='top'
        ))
    
    fig.update_layout(
        annotations=existing_annotations,
        font=dict(family=FONT_FAMILY, color=DARK_TEXT),
        title=dict(
            text=f"Healthcare Innovations: Sector-Wide Trading Volume Analysis<br>"
                 f"<sup style='color:{DARK_MUTED}'>Normalized to Event Day = 100% | Vol Change shown per innovation</sup>",
            font=dict(size=18, color=DARK_TEXT), x=0.5
        ),
        paper_bgcolor=DARK_BG,
        plot_bgcolor=DARK_PANEL,
        hoverlabel=dict(bgcolor=DARK_PANEL, font=dict(size=11, family=FONT_FAMILY)),
        height=300 * n_rows,
        width=1500,
        margin=dict(l=50, r=50, t=100, b=50)
    )
    
    if show:
        fig.show()
    
    filepath = f'{output_dir}/plotly_volume_analysis_combined.html'
    fig.write_html(filepath, include_plotlyjs='cdn')
    print(f"✓ Saved: {filepath}")
    
    # Volume Summary Bar Chart
    vol_summary_df = pd.DataFrame([
        {'Innovation': vc['event_name'][:30] + '...' if len(vc['event_name']) > 30 else vc['event_name'], 
         'Vol_Change': vc['vol_change']}
        for vc in vol_changes
    ]).sort_values('Vol_Change', ascending=True)
    
    colors_vol = [COLORS[3] if x > 0 else COLORS[2] for x in vol_summary_df['Vol_Change']]
    
    fig_summary = go.Figure()
    fig_summary.add_trace(go.Bar(
        y=vol_summary_df['Innovation'],
        x=vol_summary_df['Vol_Change'],
        orientation='h',
        marker=dict(color=colors_vol, opacity=0.85),
        text=[f"{x:+.1f}%" for x in vol_summary_df['Vol_Change']],
        textposition='outside',
        textfont=dict(color=DARK_TEXT, size=10),
        hovertemplate='<b>%{y}</b><br>Volume Change: %{x:+.2f}%<extra></extra>'
    ))
    
    fig_summary.add_vline(x=0, line=dict(color=DARK_ZEROLINE, dash='solid', width=1))
    
    fig_summary.update_layout(
        **get_base_layout('Healthcare Innovations: Post-Event Volume Change',
                         '% change in average trading volume (post vs pre-event)'),
        xaxis=style_axis('Volume Change (%)'),
        yaxis=style_axis(''),
        margin=dict(l=280, r=80, t=100, b=60)
    )
    
    if show:
        fig_summary.show()
    
    fig_summary.write_html(f'{output_dir}/plotly_volume_change_summary.html', include_plotlyjs='cdn')
    print(f"✓ Saved: {output_dir}/plotly_volume_change_summary.html")
    
    return fig, fig_summary


# =============================================================================
# 5. EXTENDED WINDOW ANALYSIS (±90 DAYS)
# =============================================================================

def create_extended_window_plots(
    all_stock_data: Dict[str, pd.DataFrame],
    events: Dict[str, Dict],
    output_dir: str = DEFAULT_OUTPUT_DIR,
    show: bool = True,
    window_days: int = 90
) -> Tuple[go.Figure, go.Figure]:
    """
    Create extended window analysis grid (±90 days).
    
    Returns:
    --------
    tuple : (fig_grid, fig_overlay)
    """
    from src.scripts.common.sector_event_utils import extract_event_windows_multi
    
    ensure_output_dir(output_dir)
    
    print("=" * 80)
    print(f"EXTENDED EVENT WINDOW ANALYSIS (±{window_days} DAYS)")
    print("=" * 80)
    
    # Extract extended windows
    extended_event_windows = {}
    
    for event_name, event_info in events.items():
        print(f"\n{event_info.get('icon', '📊')} {event_name[:50]}...")
        windows = extract_event_windows_multi(all_stock_data, event_info['date'], window_days=window_days)
        extended_event_windows[event_name] = windows
        print(f"   ✓ Extracted {window_days}-day windows for {len(windows)} companies")
    
    print(f"\n✓ Extended windows extracted for {len(extended_event_windows)} events")
    
    # Create subplot grid
    n_events = len(events)
    n_cols = 5
    n_rows = (n_events + n_cols - 1) // n_cols
    
    subplot_titles = [f"{name[:35]}..." if len(name) > 35 else name for name in events.keys()]
    
    fig_grid = make_subplots(
        rows=n_rows, cols=n_cols,
        subplot_titles=subplot_titles,
        horizontal_spacing=0.05,
        vertical_spacing=0.10,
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
            day_returns = [w[w['t'] == day]['Cumulative_Return'].values[0] 
                          for w in windows.values() if day in w['t'].values and len(w[w['t'] == day]) > 0]
            if day_returns:
                avg_returns.append({'day': day, 'avg_return': np.mean(day_returns), 'std_return': np.std(day_returns)})
        
        if not avg_returns:
            continue
        
        returns_df = pd.DataFrame(avg_returns)
        
        # Determine color based on event type
        is_drug = any(keyword in event_name.lower() for keyword in 
                     ['vaccine', 'drug', 'wegovy', 'paxlovid', 'mounjaro', 'leqembi', 
                      'zepbound', 'casgevy', 'crispr', 'mrna'])
        color = COLORS[1] if is_drug else COLORS[0]
        
        # Confidence bands
        fig_grid.add_trace(go.Scatter(x=returns_df['day'], y=returns_df['avg_return'] + returns_df['std_return'],
                                 mode='lines', line=dict(width=0), showlegend=False, hoverinfo='skip'), row=row, col=col)
        fig_grid.add_trace(go.Scatter(x=returns_df['day'], y=returns_df['avg_return'] - returns_df['std_return'],
                                 mode='lines', line=dict(width=0), fill='tonexty', fillcolor='rgba(159, 176, 255, 0.2)',
                                 showlegend=False, hoverinfo='skip'), row=row, col=col)
        
        # Main line
        fig_grid.add_trace(go.Scatter(
            x=returns_df['day'], y=returns_df['avg_return'], mode='lines',
            line=dict(color=color, width=2.5), showlegend=False,
            hovertemplate=f"<b>{event_name[:25]}</b><br>Day: %{{x}}<br>Avg Return: %{{y:.2f}}%<extra></extra>"
        ), row=row, col=col)
        
        # Markers
        fig_grid.add_vline(x=0, line_dash="dash", line_color=COLORS[2], line_width=1.5, row=row, col=col)
        fig_grid.add_hline(y=0, line_dash="dot", line_color="rgba(255,255,255,0.3)", row=row, col=col)
        fig_grid.add_vrect(x0=-window_days, x1=0, fillcolor="rgba(255,196,106,0.05)", line_width=0, row=row, col=col)
        fig_grid.add_vrect(x0=0, x1=window_days, fillcolor="rgba(78,205,196,0.05)", line_width=0, row=row, col=col)
        
        # Final return annotation
        post_event_data = returns_df[returns_df['day'] > 0]
        final_return = post_event_data['avg_return'].iloc[-1] if len(post_event_data) > 0 else 0
        return_color = COLORS[3] if final_return > 0 else COLORS[2]
        
        axis_suffix = '' if idx == 0 else str(idx + 1)
        return_annotations.append(dict(
            x=window_days - 15, 
            y=returns_df['avg_return'].max() * 0.85 if returns_df['avg_return'].max() > 0 else returns_df['avg_return'].min() * 0.85,
            xref=f'x{axis_suffix}', yref=f'y{axis_suffix}',
            text=f"<b>{window_days}d: {final_return:+.1f}%</b>",
            showarrow=False, font=dict(size=9, color=DARK_TEXT),
            bgcolor=return_color, bordercolor='rgba(255,255,255,0.3)',
            borderwidth=1, borderpad=3, opacity=0.9
        ))
    
    # Update layout
    existing_annotations = list(fig_grid.layout.annotations)
    for annotation in existing_annotations:
        annotation.font = dict(color=DARK_TEXT, size=9, family=FONT_FAMILY)
    
    fig_grid.update_layout(
        annotations=existing_annotations + return_annotations,
        paper_bgcolor=DARK_BG,
        plot_bgcolor=DARK_PANEL,
        font=dict(family=FONT_FAMILY, color=DARK_TEXT),
        title=dict(
            text=f"Healthcare Innovations: Sector-Wide Cumulative Return Analysis<br>"
                 f"<sup style='color:{DARK_MUTED}'>±{window_days} Trading Days Window (Blue=Drug/Treatment, Gold=Tech/AI)</sup>",
            font=dict(size=16, color=DARK_TEXT)
        ),
        height=280 * n_rows,
        width=1600,
        margin=dict(l=60, r=40, t=100, b=60),
        showlegend=False,
        hoverlabel=dict(bgcolor=DARK_PANEL, font=dict(size=11, family=FONT_FAMILY))
    )
    
    # Update axes
    for i in range(1, n_rows + 1):
        for j in range(1, n_cols + 1):
            fig_grid.update_xaxes(title_text="Days" if i == n_rows else "", gridcolor=DARK_GRID,
                               tickfont=dict(color=DARK_MUTED, size=8), range=[-window_days-5, window_days+5], row=i, col=j)
            fig_grid.update_yaxes(title_text="Avg Return (%)" if j == 1 else "", gridcolor=DARK_GRID,
                               tickfont=dict(color=DARK_MUTED, size=8), row=i, col=j)
    
    if show:
        fig_grid.show()
    
    fig_grid.write_html(f'{output_dir}/plotly_extended_window_grid.html', include_plotlyjs='cdn')
    print(f"✓ Saved: {output_dir}/plotly_extended_window_grid.html")
    
    # Combined Overlay Chart
    fig_overlay = go.Figure()
    
    for idx, (event_name, event_info) in enumerate(events.items()):
        windows = extended_event_windows.get(event_name, {})
        if len(windows) == 0:
            continue
        
        days = sorted(set(t for w in windows.values() for t in w['t']))
        avg_returns = []
        
        for day in days:
            day_returns = [w[w['t'] == day]['Cumulative_Return'].values[0] 
                          for w in windows.values() if day in w['t'].values and len(w[w['t'] == day]) > 0]
            if day_returns:
                avg_returns.append({'day': day, 'avg_return': np.mean(day_returns)})
        
        if avg_returns:
            returns_df = pd.DataFrame(avg_returns)
            fig_overlay.add_trace(go.Scatter(
                x=returns_df['day'], y=returns_df['avg_return'], mode='lines',
                name=f"{event_info.get('icon', '📊')} {event_name[:30]}..." if len(event_name) > 30 else f"{event_info.get('icon', '📊')} {event_name}",
                line=dict(color=COLORS_EXTENDED[idx % len(COLORS_EXTENDED)], width=2.5),
                opacity=0.85,
                hovertemplate=f"<b>{event_name[:30]}</b><br>Day: %{{x}}<br>Avg Return: %{{y:.2f}}%<extra></extra>",
            ))
    
    fig_overlay.add_vline(x=0, line_dash="dash", line_color=COLORS[2], line_width=2.5,
                          annotation_text="Launch Day", annotation_font_color=DARK_TEXT)
    fig_overlay.add_hline(y=0, line_dash="solid", line_color="rgba(255,255,255,0.4)", line_width=1.5)
    fig_overlay.add_vrect(x0=-90, x1=0, fillcolor="rgba(255,196,106,0.08)", layer="below", line_width=0)
    fig_overlay.add_vrect(x0=0, x1=90, fillcolor="rgba(78,205,196,0.08)", layer="below", line_width=0)
    
    fig_overlay.update_layout(**get_dark_layout())
    fig_overlay.update_layout(
        title=dict(
            text=f"Healthcare Innovations: Sector Average Cumulative Returns Comparison<br>"
                 f"<sup style='color:{DARK_MUTED}'>±{window_days} Trading Days Window</sup>",
            font=dict(size=18, color=DARK_TEXT)
        ),
        height=700, width=1400,
        margin=dict(l=80, r=60, t=100, b=60),
        xaxis=dict(title="Days Relative to Innovation Launch (t=0 is Launch Day)", range=[-90, 90], 
                  gridcolor=DARK_GRID, zerolinecolor=DARK_ZEROLINE, tickfont=dict(color=DARK_MUTED)),
        yaxis=dict(title="Sector Average Cumulative Return (%)",
                  gridcolor=DARK_GRID, zerolinecolor=DARK_ZEROLINE, tickfont=dict(color=DARK_MUTED)),
        legend=dict(title=dict(text="Innovations", font=dict(color=DARK_TEXT, size=11)),
                   x=0.01, y=0.99, xanchor='left', yanchor='top',
                   bgcolor='rgba(13,16,36,0.9)', bordercolor='rgba(255,255,255,0.08)',
                   borderwidth=1, font=dict(color=DARK_TEXT, size=9)),
        hovermode='x unified',
        hoverlabel=dict(bgcolor=DARK_PANEL, font=dict(size=11, family=FONT_FAMILY))
    )
    
    if show:
        fig_overlay.show()
    
    fig_overlay.write_html(f'{output_dir}/plotly_extended_window_overlay.html', include_plotlyjs='cdn')
    print(f"✓ Saved: {output_dir}/plotly_extended_window_overlay.html")
    
    return fig_grid, fig_overlay


# =============================================================================
# 6. WEBSITE/SUMMARY PLOTS
# =============================================================================

def create_website_plots(
    event_stats_df: pd.DataFrame,
    all_event_windows: Dict[str, Dict[str, pd.DataFrame]],
    events: Dict[str, Dict],
    all_stock_data: Dict[str, pd.DataFrame],
    companies_df: pd.DataFrame,
    tickers: List[str] = None,
    output_dir: str = DEFAULT_OUTPUT_DIR,
    show: bool = True
) -> Dict[str, go.Figure]:
    """
    Create main website visualizations for healthcare sector.
    
    Returns:
    --------
    dict : Dictionary of figures
    """
    ensure_output_dir(output_dir)
    
    print("=" * 80)
    print("CREATING INTERACTIVE PLOTLY VISUALIZATIONS (Dark Theme)")
    print("=" * 80)
    print(f"✓ Output directory: {output_dir}")
    
    results = {}
    
    if tickers is None:
        tickers = list(all_stock_data.keys())
    
    # Plot 1: Innovation Summary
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
            text=f"Healthcare Sector Response to Major Innovations<br>"
                 f"<sup style='color:{DARK_MUTED}'>Average 30-day return across 25 healthcare companies</sup>",
            font=dict(size=18)
        ),
        xaxis=dict(title="Mean 30-Day Return (%)", gridcolor=DARK_GRID),
        yaxis=dict(title="", gridcolor=DARK_GRID),
        margin=dict(l=280, r=80, t=100, b=60),
        height=500
    )
    
    if show:
        fig1.show()
    
    fig1.write_html(f'{output_dir}/plotly_01_innovation_summary.html', include_plotlyjs='cdn')
    print(f"   ✓ Saved: {output_dir}/plotly_01_innovation_summary.html")
    results['innovation_summary'] = fig1
    
    # Plot 2: Sector Returns Comparison (Overlay)
    fig2 = go.Figure()
    
    for idx, (event_name, event_info) in enumerate(events.items()):
        windows = all_event_windows.get(event_name, {})
        if len(windows) == 0:
            continue
        
        days = sorted(set(t for w in windows.values() for t in w['t']))
        avg_returns = []
        
        for day in days:
            day_returns = [w[w['t'] == day]['Cumulative_Return'].values[0]
                          for w in windows.values() if day in w['t'].values and len(w[w['t'] == day]) > 0]
            if day_returns:
                avg_returns.append({'day': day, 'avg_return': np.mean(day_returns)})
        
        if avg_returns:
            returns_df = pd.DataFrame(avg_returns)
            fig2.add_trace(go.Scatter(
                x=returns_df['day'], y=returns_df['avg_return'], mode='lines',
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
            text=f"Healthcare Sector: Average Returns by Innovation<br>"
                 f"<sup style='color:{DARK_MUTED}'>Mean cumulative return across 25 companies (±30 days)</sup>",
            font=dict(size=18)
        ),
        xaxis=dict(title="Days Relative to Event", gridcolor=DARK_GRID),
        yaxis=dict(title="Average Cumulative Return (%)", gridcolor=DARK_GRID),
        legend=dict(title=dict(text="Events", font=dict(color=DARK_TEXT)),
                   x=1.02, y=0.98, xanchor='left', yanchor='top',
                   bgcolor='rgba(13,16,36,0.9)', font=dict(size=10, color=DARK_TEXT)),
        height=550, hovermode='x unified'
    )
    
    if show:
        fig2.show()
    
    fig2.write_html(f'{output_dir}/plotly_04_sector_returns_comparison.html', include_plotlyjs='cdn')
    print(f"   ✓ Saved: {output_dir}/plotly_04_sector_returns_comparison.html")
    results['sector_returns_comparison'] = fig2
    
    # Plot 3: Individual Windows Grid
    fig3 = plot_event_windows_grid(
        events=events,
        windows_by_event=all_event_windows,
        colors=COLORS_EXTENDED,
        get_dark_layout_fn=get_dark_layout,
        output_dir=output_dir,
        output_name="plotly_05_individual_windows.html",
        title="Healthcare Innovations: Individual Event Windows",
        subtitle="Sector average cumulative returns (±30 days)"
    )
    print(f"   ✓ Saved: {output_dir}/plotly_05_individual_windows.html")
    results['individual_windows'] = fig3
    
    # Plot 4: Bubble Chart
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
    
    fig4, _ = plot_bubble_event_vs_longterm(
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
        title="Healthcare Companies: Event Response vs Long-term Performance",
        subtitle="Bubble size = Total Return magnitude | X = Avg 30-day event return",
        colors=COLORS,
        dark_text=DARK_TEXT,
        dark_muted=DARK_MUTED,
        get_dark_layout_fn=get_dark_layout,
    )
    print(f"   ✓ Saved: {output_dir}/plotly_06_bubble_chart.html")
    results['bubble_chart'] = fig4
    
    print("\n✅ All Plotly visualizations created and exported!")
    
    return results


# =============================================================================
# MAIN FUNCTION - Generate All Plots
# =============================================================================

def generate_all_healthcare_plotly_plots(
    all_event_windows: Dict[str, Dict[str, pd.DataFrame]],
    events: Dict[str, Dict],
    event_stats_df: pd.DataFrame,
    all_stock_data: Dict[str, pd.DataFrame],
    companies_df: pd.DataFrame,
    tickers: List[str],
    output_dir: str = DEFAULT_OUTPUT_DIR,
    show: bool = False
) -> Dict[str, Any]:
    """
    Generate all Plotly visualizations for healthcare sector analysis.
    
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
    companies_df : pd.DataFrame
        Company information
    tickers : list
        List of tickers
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
        all_event_windows, events, companies_df, tickers, output_dir, show
    )
    
    # 2. Cross-event comparison plots
    results['comparison_plots'] = create_cross_event_comparison_plots(
        event_stats_df, output_dir, show
    )
    
    # 3. AI Era performance
    results['ai_era_plots'] = create_ai_era_performance_plots(
        all_stock_data, companies_df, output_dir, show
    )
    
    # 4. Volume analysis
    results['volume_plots'] = create_volume_analysis_plots(
        all_event_windows, events, output_dir, show
    )
    
    # 5. Extended window analysis
    results['extended_window_plots'] = create_extended_window_plots(
        all_stock_data, events, output_dir, show
    )
    
    # 6. Website plots
    results['website_plots'] = create_website_plots(
        event_stats_df=event_stats_df,
        all_event_windows=all_event_windows,
        events=events,
        all_stock_data=all_stock_data,
        companies_df=companies_df,
        tickers=tickers,
        output_dir=output_dir,
        show=show
    )
    
    print("\n" + "=" * 80)
    print("✅ ALL HEALTHCARE SECTOR PLOTLY VISUALIZATIONS COMPLETE!")
    print("=" * 80)
    
    return results
