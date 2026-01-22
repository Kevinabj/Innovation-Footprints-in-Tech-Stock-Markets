"""
Innovation Pattern Plotting Module
==================================

This module provides all Plotly plotting functions for the innovation pattern
identification analysis. All functions use a consistent dark theme and can be
imported into Jupyter notebooks to reduce code duplication.

Usage in notebook:
    from src.scripts.innovation_patterns.innovation_pattern_plotting import (
        plot_correlation_heatmap,
        plot_event_day_vs_30d_scatter,
        ...
    )
"""

import plotly.graph_objects as go
from plotly.subplots import make_subplots
import numpy as np
import pandas as pd
from scipy import stats

# =============================================================================
# DARK THEME COLOR PALETTE
# =============================================================================

COLORS = {
    'bg': '#050814',
    'panel': '#0d1024',
    'text': '#e8edff',
    'accent': '#ffc46a',
    'muted': '#9fb0ff',
    'positive': '#4ade80',
    'negative': '#f87171',
}

SOURCE_COLORS = {
    'Apple': '#A2AAAD',
    'NVIDIA': '#76B900',
    'Tesla': '#E82127',
    'Healthcare': '#4ecdc4',
    'Innovation': '#9fb0ff',
}

SCORE_COLORS = {
    'transformative': '#4ade80',
    'strong': '#60a5fa',
    'moderate': '#fbbf24',
    'weak': '#f87171'
}

CATEGORY_COLORS = {
    '🌟 Transformative': '#4ade80',
    '✅ Strong Innovation': '#60a5fa',
    '🔶 Moderate': '#fbbf24',
    '❌ Weak/Negative': '#f87171'
}

# Extended color palette for charts
CHART_COLORS = ['#ffc46a', '#9fb0ff', '#ff6b6b', '#4ecdc4', '#a29bfe', '#fd79a8', '#74b9ff', '#55efc4']


def _get_base_layout(title: str, subtitle: str = '', height: int = 600, width: int = 900) -> dict:
    """Get base layout configuration for all plots."""
    title_text = title
    if subtitle:
        title_text = f"{title}<br><sup>{subtitle}</sup>"
    
    return dict(
        title=dict(
            text=title_text,
            font=dict(size=18, color=COLORS['accent']),
            x=0.5
        ),
        paper_bgcolor=COLORS['bg'],
        plot_bgcolor=COLORS['panel'],
        font=dict(color=COLORS['text'], family='"Source Sans 3", Arial, sans-serif'),
        height=height,
        width=width,
        margin=dict(t=80, b=60, l=60, r=60)
    )


def _get_axis_config(title: str = '', tickfont_size: int = 11) -> dict:
    """Get standard axis configuration."""
    config = dict(
        gridcolor='rgba(255,255,255,0.05)',
        tickfont=dict(color=COLORS['text'], size=tickfont_size),
        zeroline=True,
        zerolinecolor='rgba(255,255,255,0.2)'
    )
    if title:
        config['title'] = dict(text=title, font=dict(color=COLORS['muted']))
    return config


def _get_legend_config(x: float = 0.02, y: float = 0.98, orientation: str = 'v') -> dict:
    """Get standard legend configuration."""
    return dict(
        bgcolor='rgba(13,16,36,0.8)',
        bordercolor=COLORS['muted'],
        borderwidth=1,
        font=dict(color=COLORS['text']),
        x=x,
        y=y,
        orientation=orientation
    )


# =============================================================================
# PATTERN 1: CORRELATION HEATMAP
# =============================================================================

def plot_correlation_heatmap(corr_matrix: pd.DataFrame, labels: list, 
                              output_path: str = None, show: bool = True) -> go.Figure:
    """
    Create correlation heatmap with annotations.
    
    Parameters:
    -----------
    corr_matrix : pd.DataFrame
        Correlation matrix
    labels : list
        Feature labels for display
    output_path : str, optional
        Path to save HTML file
    show : bool
        Whether to display the figure
        
    Returns:
    --------
    go.Figure
    """
    fig = go.Figure(data=go.Heatmap(
        z=corr_matrix.values,
        x=labels,
        y=labels,
        colorscale=[
            [0, '#f87171'],      # Strong negative correlation (red)
            [0.3, '#1e1e3f'],    # Weak negative
            [0.5, '#0d1024'],    # No correlation (dark)
            [0.7, '#1e3f1e'],    # Weak positive
            [1, '#4ade80']       # Strong positive correlation (green)
        ],
        zmin=-1, zmax=1,
        hovertemplate='<b>%{x}</b> vs <b>%{y}</b><br>Correlation: %{z:.3f}<extra></extra>',
        colorbar=dict(
            title=dict(text='Correlation', font=dict(color=COLORS['text'])),
            tickfont=dict(color=COLORS['text']),
            tickvals=[-1, -0.5, 0, 0.5, 1],
            ticktext=['-1.0', '-0.5', '0', '+0.5', '+1.0'],
            bgcolor=COLORS['panel']
        )
    ))
    
    # Add correlation value annotations
    annotations = []
    for i, row in enumerate(corr_matrix.values):
        for j, val in enumerate(row):
            color = COLORS['text'] if abs(val) < 0.5 else '#050814'
            annotations.append(dict(
                x=labels[j], y=labels[i],
                text=f'{val:.2f}',
                font=dict(color=color, size=10),
                showarrow=False
            ))
    
    fig.update_layout(
        **_get_base_layout('Feature Correlation Matrix', height=550, width=700),
        xaxis=dict(tickfont=dict(color=COLORS['text'], size=11), tickangle=45, gridcolor='rgba(255,255,255,0.05)'),
        yaxis=dict(tickfont=dict(color=COLORS['text'], size=11), gridcolor='rgba(255,255,255,0.05)'),
        annotations=annotations
    )
    
    if show:
        fig.show()
    if output_path:
        fig.write_html(output_path, include_plotlyjs='cdn')
        print(f"✓ Saved correlation matrix to {output_path}")
    
    return fig


# =============================================================================
# PATTERN 2: EVENT DAY VS 30-DAY RETURN
# =============================================================================

def plot_event_day_vs_30d_scatter(df: pd.DataFrame, output_path: str = None, 
                                   show: bool = True) -> tuple:
    """
    Create scatter plot of Event Day Return vs 30-Day Cumulative Return.
    
    Parameters:
    -----------
    df : pd.DataFrame
        DataFrame with 'Event_Day_Return', 'Cumulative_Return_30d', 'Source', 'Event' columns
    output_path : str, optional
        Path to save HTML file
    show : bool
        Whether to display the figure
        
    Returns:
    --------
    tuple: (go.Figure, dict with r_value, p_value)
    """
    # Calculate regression
    x = df['Event_Day_Return'].dropna()
    y = df.loc[x.index, 'Cumulative_Return_30d']
    slope, intercept, r_value, p_value, std_err = stats.linregress(x, y)
    
    fig = go.Figure()
    
    # Add scatter points by source
    for source in df['Source'].unique():
        data = df[df['Source'] == source]
        fig.add_trace(go.Scatter(
            x=data['Event_Day_Return'],
            y=data['Cumulative_Return_30d'],
            mode='markers+text',
            name=source,
            marker=dict(
                size=14,
                color=SOURCE_COLORS.get(source, COLORS['muted']),
                line=dict(color='rgba(255,255,255,0.3)', width=1)
            ),
            text=data['Event'].str[:15],
            textposition='top right',
            textfont=dict(size=8, color=COLORS['text']),
            hovertemplate=f'<b>{source}</b><br>' + '%{customdata}<br>Event Day: %{x:.2f}%<br>30-Day: %{y:.2f}%<extra></extra>',
            customdata=data['Event']
        ))
    
    # Add regression line
    x_range = np.linspace(x.min(), x.max(), 100)
    fig.add_trace(go.Scatter(
        x=x_range,
        y=slope * x_range + intercept,
        mode='lines',
        name=f'Trend (R²={r_value**2:.3f})',
        line=dict(color=COLORS['negative'], dash='dash', width=2)
    ))
    
    # Add reference lines
    fig.add_hline(y=0, line_dash='dash', line_color='rgba(255,255,255,0.3)', line_width=1)
    fig.add_vline(x=0, line_dash='dash', line_color='rgba(255,255,255,0.3)', line_width=1)
    
    # Add quadrant labels
    fig.add_annotation(x=x.max()*0.7, y=y.max()*0.8, text="Q1: Instant Winner", showarrow=False, 
                       font=dict(color=COLORS['positive'], size=11))
    fig.add_annotation(x=x.min()*0.7, y=y.max()*0.8, text="Q2: Delayed Winner", showarrow=False,
                       font=dict(color=COLORS['accent'], size=11))
    fig.add_annotation(x=x.min()*0.7, y=y.min()*0.8, text="Q3: Double Loser", showarrow=False,
                       font=dict(color=COLORS['negative'], size=11))
    fig.add_annotation(x=x.max()*0.7, y=y.min()*0.8, text="Q4: False Start", showarrow=False,
                       font=dict(color='#fbbf24', size=11))
    
    fig.update_layout(
        **_get_base_layout('Pattern 1: Event Day vs Sustained Returns',
                          'Single Company Events - Does event day predict 30-day performance?'),
        xaxis=_get_axis_config('Event Day Return (%)'),
        yaxis=_get_axis_config('30-Day Cumulative Return (%)'),
        legend=_get_legend_config()
    )
    
    if show:
        fig.show()
    if output_path:
        fig.write_html(output_path, include_plotlyjs='cdn')
        print(f"✓ Saved scatter plot to {output_path}")
    
    return fig, {'r_value': r_value, 'p_value': p_value, 'r_squared': r_value**2}


def plot_quadrant_analysis_bar(df: pd.DataFrame, output_path: str = None, 
                                show: bool = True) -> go.Figure:
    """
    Create bar chart showing event classification by return quadrants.
    
    Parameters:
    -----------
    df : pd.DataFrame
        DataFrame with 'Event_Day_Return', 'Cumulative_Return_30d' columns
    output_path : str, optional
        Path to save HTML file
    show : bool
        Whether to display the figure
        
    Returns:
    --------
    go.Figure
    """
    # Create quadrants
    q1 = df[(df['Event_Day_Return'] > 0) & (df['Cumulative_Return_30d'] > 0)]
    q2 = df[(df['Event_Day_Return'] < 0) & (df['Cumulative_Return_30d'] > 0)]
    q3 = df[(df['Event_Day_Return'] < 0) & (df['Cumulative_Return_30d'] < 0)]
    q4 = df[(df['Event_Day_Return'] > 0) & (df['Cumulative_Return_30d'] < 0)]
    
    quadrant_labels = ['Q1: Instant Winner<br>(+Day, +30d)', 'Q2: Delayed Winner<br>(-Day, +30d)', 
                       'Q3: Double Loser<br>(-Day, -30d)', 'Q4: False Start<br>(+Day, -30d)']
    quadrant_counts = [len(q1), len(q2), len(q3), len(q4)]
    quadrant_colors = [COLORS['positive'], '#60a5fa', COLORS['negative'], '#fbbf24']
    
    total_events = len(df)
    quadrant_pcts = [c/total_events*100 for c in quadrant_counts]
    
    fig = go.Figure()
    
    fig.add_trace(go.Bar(
        x=quadrant_labels,
        y=quadrant_counts,
        marker=dict(
            color=quadrant_colors,
            line=dict(color='rgba(255,255,255,0.2)', width=1)
        ),
        text=[f'{c}<br>({p:.1f}%)' for c, p in zip(quadrant_counts, quadrant_pcts)],
        textposition='outside',
        textfont=dict(color=COLORS['text'], size=14),
        hovertemplate='<b>%{x}</b><br>Events: %{y}<extra></extra>'
    ))
    
    fig.update_layout(
        **_get_base_layout('Event Classification by Return Pattern',
                          'How many events fall into each quadrant?', height=500, width=800),
        xaxis=dict(tickfont=dict(color=COLORS['text'], size=11), gridcolor='rgba(255,255,255,0.05)'),
        yaxis=_get_axis_config('Number of Events'),
        showlegend=False
    )
    
    if show:
        fig.show()
    if output_path:
        fig.write_html(output_path, include_plotlyjs='cdn')
        print(f"✓ Saved bar chart to {output_path}")
    
    return fig


def plot_event_day_vs_30d_combined(df: pd.DataFrame, output_path: str = None,
                                    show: bool = True) -> tuple:
    """
    Create combined subplot with scatter plot (left) and quadrant bar chart (right).
    
    Parameters:
    -----------
    df : pd.DataFrame
        DataFrame with 'Event_Day_Return', 'Cumulative_Return_30d', 'Source', 'Event' columns
    output_path : str, optional
        Path to save HTML file
    show : bool
        Whether to display the figure
        
    Returns:
    --------
    tuple: (go.Figure, dict with r_value, p_value, r_squared)
    """
    # Calculate regression
    x = df['Event_Day_Return'].dropna()
    y = df.loc[x.index, 'Cumulative_Return_30d']
    slope, intercept, r_value, p_value, std_err = stats.linregress(x, y)
    
    # Create quadrants
    q1 = df[(df['Event_Day_Return'] > 0) & (df['Cumulative_Return_30d'] > 0)]
    q2 = df[(df['Event_Day_Return'] < 0) & (df['Cumulative_Return_30d'] > 0)]
    q3 = df[(df['Event_Day_Return'] < 0) & (df['Cumulative_Return_30d'] < 0)]
    q4 = df[(df['Event_Day_Return'] > 0) & (df['Cumulative_Return_30d'] < 0)]
    
    total_events = len(df)
    quadrant_labels = ['Instant Winner<br>(+Day, +30d)', 'Slow Burn 🔥<br>(-Day, +30d)', 
                       'Double Loser<br>(-Day, -30d)', 'False Start<br>(+Day, -30d)']
    quadrant_counts = [len(q1), len(q2), len(q3), len(q4)]
    quadrant_colors = [COLORS['positive'], '#60a5fa', COLORS['negative'], '#fbbf24']
    quadrant_pcts = [c/total_events*100 for c in quadrant_counts]
    
    # Create subplots
    fig = make_subplots(
        rows=1, cols=2,
        subplot_titles=('Event Day vs 30-Day Returns', 'Quadrant Distribution'),
        column_widths=[0.6, 0.4],
        horizontal_spacing=0.12
    )
    
    # LEFT: Scatter plot
    for source in df['Source'].unique():
        data = df[df['Source'] == source]
        fig.add_trace(go.Scatter(
            x=data['Event_Day_Return'],
            y=data['Cumulative_Return_30d'],
            mode='markers',
            name=source,
            marker=dict(
                size=12,
                color=SOURCE_COLORS.get(source, COLORS['muted']),
                line=dict(color='rgba(255,255,255,0.3)', width=1)
            ),
            hovertemplate=f'<b>{source}</b><br>' + '%{customdata}<br>Event Day: %{x:.2f}%<br>30-Day: %{y:.2f}%<extra></extra>',
            customdata=data['Event'],
            legendgroup=source
        ), row=1, col=1)
    
    # Add regression line
    x_range = np.linspace(x.min(), x.max(), 100)
    fig.add_trace(go.Scatter(
        x=x_range,
        y=slope * x_range + intercept,
        mode='lines',
        name=f'Trend (R²={r_value**2:.2f})',
        line=dict(color=COLORS['negative'], dash='dash', width=2),
        showlegend=True
    ), row=1, col=1)
    
    # Add reference lines
    fig.add_hline(y=0, line_dash='dash', line_color='rgba(255,255,255,0.3)', line_width=1, row=1, col=1)
    fig.add_vline(x=0, line_dash='dash', line_color='rgba(255,255,255,0.3)', line_width=1, row=1, col=1)
    
    # Add quadrant labels on scatter
    fig.add_annotation(x=x.max()*0.6, y=y.max()*0.85, text="Q1", showarrow=False, 
                       font=dict(color=COLORS['positive'], size=14, family='Arial Black'), row=1, col=1)
    fig.add_annotation(x=x.min()*0.6, y=y.max()*0.85, text="Q2", showarrow=False,
                       font=dict(color='#60a5fa', size=14, family='Arial Black'), row=1, col=1)
    fig.add_annotation(x=x.min()*0.6, y=y.min()*0.85, text="Q3", showarrow=False,
                       font=dict(color=COLORS['negative'], size=14, family='Arial Black'), row=1, col=1)
    fig.add_annotation(x=x.max()*0.6, y=y.min()*0.85, text="Q4", showarrow=False,
                       font=dict(color='#fbbf24', size=14, family='Arial Black'), row=1, col=1)
    
    # RIGHT: Bar chart
    fig.add_trace(go.Bar(
        x=quadrant_labels,
        y=quadrant_counts,
        marker=dict(
            color=quadrant_colors,
            line=dict(color='rgba(255,255,255,0.2)', width=1)
        ),
        text=[f'{c}<br>({p:.0f}%)' for c, p in zip(quadrant_counts, quadrant_pcts)],
        textposition='outside',
        textfont=dict(color=COLORS['text'], size=12),
        hovertemplate='<b>%{x}</b><br>Events: %{y}<extra></extra>',
        showlegend=False
    ), row=1, col=2)
    
    # Update layout
    fig.update_layout(
        title=dict(
            text='The Four Archetypes of Market Recognition<br><sup style="color:#9fb0ff">Event Day Return vs 30-Day Cumulative Return | R² = {:.2f}</sup>'.format(r_value**2),
            font=dict(size=18, color=COLORS['accent']),
            x=0.5
        ),
        paper_bgcolor=COLORS['bg'],
        plot_bgcolor=COLORS['panel'],
        font=dict(color=COLORS['text'], family='"Source Sans 3", Arial, sans-serif'),
        height=500,
        width=1100,
        margin=dict(t=100, b=60, l=60, r=40),
        legend=dict(
            bgcolor='rgba(13,16,36,0.8)',
            bordercolor='rgba(255,255,255,0.1)',
            borderwidth=1,
            font=dict(size=10),
            x=0.01,
            y=0.99,
            orientation='v'
        )
    )
    
    # Update axes
    fig.update_xaxes(title_text='Event Day Return (%)', gridcolor='rgba(255,255,255,0.05)', 
                     tickfont=dict(color=COLORS['text']), row=1, col=1)
    fig.update_yaxes(title_text='30-Day Cumulative Return (%)', gridcolor='rgba(255,255,255,0.05)',
                     tickfont=dict(color=COLORS['text']), row=1, col=1)
    fig.update_xaxes(tickfont=dict(color=COLORS['text'], size=9), gridcolor='rgba(255,255,255,0.05)', row=1, col=2)
    fig.update_yaxes(title_text='Events', gridcolor='rgba(255,255,255,0.05)',
                     tickfont=dict(color=COLORS['text']), row=1, col=2)
    
    # Style subplot titles
    for annotation in fig['layout']['annotations']:
        if annotation['text'] in ['Event Day vs 30-Day Returns', 'Quadrant Distribution']:
            annotation['font'] = dict(size=13, color=COLORS['muted'])
    
    if show:
        fig.show()
    if output_path:
        fig.write_html(output_path, include_plotlyjs='cdn')
        print(f"✓ Saved combined plot to {output_path}")
    
    return fig, {'r_value': r_value, 'p_value': p_value, 'r_squared': r_value**2}


# =============================================================================
# PATTERN 3: VOLATILITY ANALYSIS
# =============================================================================

def plot_volatility_vs_returns_scatter(df: pd.DataFrame, output_path: str = None,
                                        show: bool = True) -> go.Figure:
    """
    Create scatter plot of Volatility Change vs Returns.
    
    Parameters:
    -----------
    df : pd.DataFrame
        DataFrame with 'Volatility_Change', 'Cumulative_Return_30d', 'Source', 'Event' columns
    output_path : str, optional
        Path to save HTML file
    show : bool
        Whether to display the figure
        
    Returns:
    --------
    go.Figure
    """
    fig = go.Figure()
    
    for source in df['Source'].unique():
        data = df[df['Source'] == source]
        fig.add_trace(go.Scatter(
            x=data['Volatility_Change'],
            y=data['Cumulative_Return_30d'],
            mode='markers',
            name=source,
            marker=dict(
                size=14,
                color=SOURCE_COLORS.get(source, COLORS['muted']),
                line=dict(color='rgba(255,255,255,0.3)', width=1)
            ),
            hovertemplate=f'<b>{source}</b><br>' + '%{customdata}<br>Vol Change: %{x:.2f}%<br>30-Day Return: %{y:.2f}%<extra></extra>',
            customdata=data['Event']
        ))
    
    # Add reference lines
    fig.add_hline(y=0, line_dash='dash', line_color='rgba(255,255,255,0.3)', line_width=1)
    fig.add_vline(x=0, line_dash='dash', line_color='rgba(255,255,255,0.3)', line_width=1)
    
    # Add quadrant annotations (positioned to avoid legend overlap)
    fig.add_annotation(x=0.02, y=0.75, xref='paper', yref='paper',
                       text='Lower Vol<br>Positive Return', showarrow=False,
                       font=dict(color=COLORS['positive'], size=11),
                       bgcolor='rgba(74,222,128,0.15)', bordercolor=COLORS['positive'], borderwidth=1)
    fig.add_annotation(x=0.98, y=0.75, xref='paper', yref='paper',
                       text='Higher Vol<br>Positive Return', showarrow=False,
                       font=dict(color='#fbbf24', size=11), xanchor='right',
                       bgcolor='rgba(251,191,36,0.15)', bordercolor='#fbbf24', borderwidth=1)
    fig.add_annotation(x=0.02, y=0.02, xref='paper', yref='paper',
                       text='Lower Vol<br>Negative Return', showarrow=False,
                       font=dict(color='#60a5fa', size=11), yanchor='bottom',
                       bgcolor='rgba(96,165,250,0.15)', bordercolor='#60a5fa', borderwidth=1)
    fig.add_annotation(x=0.98, y=0.02, xref='paper', yref='paper',
                       text='Higher Vol<br>Negative Return', showarrow=False,
                       font=dict(color=COLORS['negative'], size=11), xanchor='right', yanchor='bottom',
                       bgcolor='rgba(248,113,113,0.15)', bordercolor=COLORS['negative'], borderwidth=1)
    
    fig.update_layout(
        **_get_base_layout('Pattern 2: Volatility Change vs Returns',
                          'Do true innovations reduce or increase volatility?'),
        xaxis=_get_axis_config('Volatility Change (Post - Pre Event) (%)'),
        yaxis=_get_axis_config('30-Day Cumulative Return (%)'),
        legend=_get_legend_config()
    )
    
    if show:
        fig.show()
    if output_path:
        fig.write_html(output_path, include_plotlyjs='cdn')
        print(f"✓ Saved scatter plot to {output_path}")
    
    return fig


def plot_volatility_comparison_bar(df: pd.DataFrame, output_path: str = None,
                                    show: bool = True) -> go.Figure:
    """
    Create grouped bar chart comparing pre vs post volatility for positive/negative events.
    
    Parameters:
    -----------
    df : pd.DataFrame
        DataFrame with 'Cumulative_Return_30d', 'Pre_Event_Volatility', 'Post_Event_Volatility' columns
    output_path : str, optional
        Path to save HTML file
    show : bool
        Whether to display the figure
        
    Returns:
    --------
    go.Figure
    """
    positive_events = df[df['Cumulative_Return_30d'] > 0]
    negative_events = df[df['Cumulative_Return_30d'] <= 0]
    
    pos_pre = positive_events['Pre_Event_Volatility'].mean()
    pos_post = positive_events['Post_Event_Volatility'].mean()
    neg_pre = negative_events['Pre_Event_Volatility'].mean()
    neg_post = negative_events['Post_Event_Volatility'].mean()
    
    categories = ['Positive 30d Return Events', 'Negative 30d Return Events']
    
    fig = go.Figure()
    
    # Pre-Event bars
    fig.add_trace(go.Bar(
        name='Pre-Event',
        x=categories,
        y=[pos_pre, neg_pre],
        marker=dict(color='#60a5fa', line=dict(color='rgba(255,255,255,0.2)', width=1)),
        text=[f'{pos_pre:.2f}%', f'{neg_pre:.2f}%'],
        textposition='outside',
        textfont=dict(color=COLORS['text']),
        hovertemplate='<b>Pre-Event Volatility</b><br>%{x}<br>%{y:.2f}%<extra></extra>'
    ))
    
    # Post-Event bars
    fig.add_trace(go.Bar(
        name='Post-Event',
        x=categories,
        y=[pos_post, neg_post],
        marker=dict(color='#f87171', line=dict(color='rgba(255,255,255,0.2)', width=1)),
        text=[f'{pos_post:.2f}%', f'{neg_post:.2f}%'],
        textposition='outside',
        textfont=dict(color=COLORS['text']),
        hovertemplate='<b>Post-Event Volatility</b><br>%{x}<br>%{y:.2f}%<extra></extra>'
    ))
    
    base_layout = _get_base_layout('Volatility: Positive vs Negative Return Events',
                                    'How does volatility change after innovation events?', height=550, width=800)
    base_layout['margin'] = dict(t=140, b=60, l=60, r=60)  # Override margin with more top space
    
    fig.update_layout(
        **base_layout,
        xaxis=dict(tickfont=dict(color=COLORS['text'], size=12), gridcolor='rgba(255,255,255,0.05)'),
        yaxis=_get_axis_config('Average Volatility (%)'),
        barmode='group',
        legend=dict(
            **_get_legend_config(x=0.5, y=1.02, orientation='h'),
            xanchor='center',
            yanchor='bottom'
        )
    )
    
    if show:
        fig.show()
    if output_path:
        fig.write_html(output_path, include_plotlyjs='cdn')
        print(f"✓ Saved bar chart to {output_path}")
    
    return fig


# =============================================================================
# PATTERN 4: WINNER RATIO ANALYSIS
# =============================================================================

def plot_winner_ratio_vs_return_scatter(df: pd.DataFrame, output_path: str = None,
                                         show: bool = True) -> tuple:
    """
    Create scatter plot of Winner Ratio vs Sector Return.
    
    Parameters:
    -----------
    df : pd.DataFrame
        DataFrame with 'Winner_Ratio', 'Cumulative_Return_30d', 'Event' columns
    output_path : str, optional
        Path to save HTML file
    show : bool
        Whether to display the figure
        
    Returns:
    --------
    tuple: (go.Figure, dict with statistics)
    """
    # Calculate regression
    x = df['Winner_Ratio'] * 100
    y = df['Cumulative_Return_30d']
    slope, intercept, r_value, p_value, _ = stats.linregress(x, y)
    
    fig = go.Figure()
    
    # Scatter points
    fig.add_trace(go.Scatter(
        x=df['Winner_Ratio'] * 100,
        y=df['Cumulative_Return_30d'],
        mode='markers+text',
        marker=dict(size=16, color='#a855f7', line=dict(color='rgba(255,255,255,0.3)', width=1)),
        text=df['Event'].str[:20],
        textposition='top right',
        textfont=dict(size=9, color=COLORS['text']),
        hovertemplate='<b>%{customdata}</b><br>Winner Ratio: %{x:.1f}%<br>30-Day Return: %{y:.2f}%<extra></extra>',
        customdata=df['Event'],
        showlegend=False
    ))
    
    # Regression line
    x_range = np.linspace(x.min(), x.max(), 100)
    fig.add_trace(go.Scatter(
        x=x_range,
        y=slope * x_range + intercept,
        mode='lines',
        name=f'Trend (R²={r_value**2:.3f})',
        line=dict(color=COLORS['negative'], dash='dash', width=2)
    ))
    
    # Strong innovation zone
    fig.add_vrect(x0=70, x1=100, fillcolor='rgba(74,222,128,0.15)', line_width=0,
                  annotation_text='Strong Innovation Zone', annotation_position='top left',
                  annotation_font_color=COLORS['positive'])
    
    # Reference lines
    fig.add_hline(y=0, line_dash='dash', line_color='rgba(255,255,255,0.3)', line_width=1)
    fig.add_vline(x=50, line_dash='dash', line_color='rgba(255,255,255,0.3)', line_width=1)
    
    fig.update_layout(
        **_get_base_layout(f'Pattern 3: Winner Ratio vs Sector Return',
                          f'R²={r_value**2:.3f}', height=550, width=850),
        xaxis=dict(**_get_axis_config('Winner Ratio (% of companies with positive returns)'), range=[20, 105]),
        yaxis=_get_axis_config('Sector Average 30-Day Return (%)'),
        legend=_get_legend_config()
    )
    
    if show:
        fig.show()
    if output_path:
        fig.write_html(output_path, include_plotlyjs='cdn')
        print(f"✓ Saved to {output_path}")
    
    return fig, {'r_value': r_value, 'p_value': p_value, 'r_squared': r_value**2}


def plot_winner_ratio_boxplot(df: pd.DataFrame, output_path: str = None,
                               show: bool = True) -> go.Figure:
    """
    Create box plot showing Winner Ratio distribution by outcome.
    
    Parameters:
    -----------
    df : pd.DataFrame
        DataFrame with 'Winner_Ratio', 'Cumulative_Return_30d' columns
    output_path : str, optional
        Path to save HTML file
    show : bool
        Whether to display the figure
        
    Returns:
    --------
    go.Figure
    """
    positive_sector = df[df['Cumulative_Return_30d'] > 0]
    negative_sector = df[df['Cumulative_Return_30d'] <= 0]
    
    fig = go.Figure()
    
    fig.add_trace(go.Box(
        y=positive_sector['Winner_Ratio'] * 100,
        name='Positive Sector Return',
        marker_color=COLORS['positive'],
        boxmean=True,
        hovertemplate='Winner Ratio: %{y:.1f}%<extra></extra>'
    ))
    
    fig.add_trace(go.Box(
        y=negative_sector['Winner_Ratio'] * 100,
        name='Negative Sector Return',
        marker_color=COLORS['negative'],
        boxmean=True,
        hovertemplate='Winner Ratio: %{y:.1f}%<extra></extra>'
    ))
    
    # Threshold lines
    fig.add_hline(y=50, line_dash='dash', line_color='rgba(255,255,255,0.4)', line_width=1,
                  annotation_text='50% threshold', annotation_position='right',
                  annotation_font_color=COLORS['muted'])
    fig.add_hline(y=70, line_dash='dash', line_color=COLORS['positive'], line_width=1,
                  annotation_text='70% threshold', annotation_position='right',
                  annotation_font_color=COLORS['positive'])
    
    base_layout = _get_base_layout('Winner Ratio by Sector Outcome',
                                    'Distribution comparison for positive vs negative returns', height=500, width=600)
    base_layout['margin'] = dict(t=80, b=60, l=60, r=100)  # Override margin
    
    fig.update_layout(
        **base_layout,
        yaxis=_get_axis_config('Winner Ratio (%)'),
        xaxis=dict(tickfont=dict(color=COLORS['text'])),
        showlegend=False
    )
    
    if show:
        fig.show()
    if output_path:
        fig.write_html(output_path, include_plotlyjs='cdn')
        print(f"✓ Saved to {output_path}")
    
    return fig


def plot_innovation_score_ranking(df: pd.DataFrame, score_column: str = 'Innovation_Score',
                                   output_path: str = None, show: bool = True) -> go.Figure:
    """
    Create horizontal bar chart of events ranked by innovation score.
    
    Parameters:
    -----------
    df : pd.DataFrame
        DataFrame with score_column and 'Event' columns
    score_column : str
        Name of the score column
    output_path : str, optional
        Path to save HTML file
    show : bool
        Whether to display the figure
        
    Returns:
    --------
    go.Figure
    """
    sorted_events = df.sort_values(score_column, ascending=True)
    
    def get_score_color(score):
        if score > 50: return COLORS['positive']
        elif score > 30: return '#fbbf24'
        else: return COLORS['negative']
    
    bar_colors = [get_score_color(s) for s in sorted_events[score_column]]
    
    fig = go.Figure()
    
    fig.add_trace(go.Bar(
        y=sorted_events['Event'],
        x=sorted_events[score_column],
        orientation='h',
        marker=dict(color=bar_colors, line=dict(color='rgba(255,255,255,0.2)', width=1)),
        hovertemplate='<b>%{y}</b><br>Innovation Score: %{x:.1f}<extra></extra>'
    ))
    
    # Threshold lines
    fig.add_vline(x=50, line_dash='dash', line_color=COLORS['positive'], line_width=2,
                  annotation_text='High Innovation', annotation_position='top',
                  annotation_font_color=COLORS['positive'])
    fig.add_vline(x=30, line_dash='dash', line_color='#fbbf24', line_width=2,
                  annotation_text='Moderate', annotation_position='bottom left',
                  annotation_font_color='#fbbf24')
    
    base_layout = _get_base_layout('Events Ranked by Innovation Score',
                                    'Sector-wide events scored by winner ratio and return', height=500, width=800)
    base_layout['margin'] = dict(t=80, b=60, l=200, r=60)
    
    fig.update_layout(
        **base_layout,
        xaxis=_get_axis_config('Innovation Score'),
        yaxis=dict(tickfont=dict(color=COLORS['text'], size=10), gridcolor='rgba(255,255,255,0.05)'),
        showlegend=False
    )
    
    if show:
        fig.show()
    if output_path:
        fig.write_html(output_path, include_plotlyjs='cdn')
        print(f"✓ Saved to {output_path}")
    
    return fig


# =============================================================================
# PATTERN 5: RETURNS BY EVENT TYPE AND DOMAIN
# =============================================================================

def plot_returns_by_event_type(df: pd.DataFrame, output_path: str = None,
                                show: bool = True) -> go.Figure:
    """
    Create bar chart showing returns by event type with error bars.
    
    Parameters:
    -----------
    df : pd.DataFrame
        DataFrame with 'Event_Type', 'Cumulative_Return_30d' columns
    output_path : str, optional
        Path to save HTML file
    show : bool
        Whether to display the figure
        
    Returns:
    --------
    go.Figure
    """
    event_type_stats = df.groupby('Event_Type').agg({
        'Cumulative_Return_30d': ['mean', 'std', 'count']
    }).round(2)
    event_type_stats.columns = ['Mean_Return', 'Std_Return', 'Count']
    event_type_stats = event_type_stats.sort_values('Mean_Return', ascending=True)
    
    bar_colors = [COLORS['positive'] if x > 0 else COLORS['negative'] for x in event_type_stats['Mean_Return']]
    
    fig = go.Figure()
    
    fig.add_trace(go.Bar(
        y=event_type_stats.index,
        x=event_type_stats['Mean_Return'],
        orientation='h',
        marker=dict(color=bar_colors, line=dict(color='rgba(255,255,255,0.2)', width=1)),
        error_x=dict(
            type='data',
            array=event_type_stats['Std_Return'],
            color=COLORS['muted'],
            thickness=1.5,
            width=4
        ),
        text=[f"n={int(c)}" for c in event_type_stats['Count']],
        textposition='outside',
        textfont=dict(color=COLORS['text'], size=10),
        hovertemplate='<b>%{y}</b><br>Mean Return: %{x:.2f}%<br>Std Dev: %{error_x.array:.2f}%<extra></extra>'
    ))
    
    fig.add_vline(x=0, line_color='rgba(255,255,255,0.4)', line_width=1)
    
    base_layout = _get_base_layout('Pattern 4a: Returns by Event Type',
                                    'Error bars = 1 Standard Deviation', height=500, width=800)
    base_layout['margin'] = dict(t=80, b=60, l=180, r=80)
    
    fig.update_layout(
        **base_layout,
        xaxis=_get_axis_config('Average 30-Day Cumulative Return (%)'),
        yaxis=dict(tickfont=dict(color=COLORS['text'], size=11), gridcolor='rgba(255,255,255,0.05)'),
        showlegend=False
    )
    
    if show:
        fig.show()
    if output_path:
        fig.write_html(output_path, include_plotlyjs='cdn')
        print(f"✓ Saved to {output_path}")
    
    return fig


def plot_returns_by_domain(df: pd.DataFrame, output_path: str = None,
                            show: bool = True) -> go.Figure:
    """
    Create bar chart showing returns by innovation domain.
    
    Parameters:
    -----------
    df : pd.DataFrame
        DataFrame with 'Domain', 'Cumulative_Return_30d' columns
    output_path : str, optional
        Path to save HTML file
    show : bool
        Whether to display the figure
        
    Returns:
    --------
    go.Figure
    """
    domain_stats = df.groupby('Domain').agg({
        'Cumulative_Return_30d': 'mean'
    }).round(2).sort_values('Cumulative_Return_30d', ascending=True)
    
    def get_domain_color(ret):
        if ret > 5: return COLORS['positive']
        elif ret > 0: return '#60a5fa'
        else: return COLORS['negative']
    
    domain_colors = [get_domain_color(r) for r in domain_stats['Cumulative_Return_30d']]
    
    fig = go.Figure()
    
    fig.add_trace(go.Bar(
        y=domain_stats.index,
        x=domain_stats['Cumulative_Return_30d'],
        orientation='h',
        marker=dict(color=domain_colors, line=dict(color='rgba(255,255,255,0.2)', width=1)),
        text=[f"{r:+.1f}%" for r in domain_stats['Cumulative_Return_30d']],
        textposition='outside',
        textfont=dict(color=COLORS['text'], size=10),
        hovertemplate='<b>%{y}</b><br>Average Return: %{x:.2f}%<extra></extra>'
    ))
    
    fig.add_vline(x=0, line_color='rgba(255,255,255,0.4)', line_width=1)
    fig.add_vline(x=5, line_dash='dash', line_color=COLORS['positive'], line_width=2,
                  annotation_text='High return threshold', annotation_position='top',
                  annotation_font_color=COLORS['positive'])
    
    base_layout = _get_base_layout('Pattern 4b: Returns by Innovation Domain',
                                    'Which domains show strongest innovation returns?', height=500, width=800)
    base_layout['margin'] = dict(t=80, b=60, l=180, r=80)
    
    fig.update_layout(
        **base_layout,
        xaxis=_get_axis_config('Average 30-Day Cumulative Return (%)'),
        yaxis=dict(tickfont=dict(color=COLORS['text'], size=11), gridcolor='rgba(255,255,255,0.05)'),
        showlegend=False
    )
    
    if show:
        fig.show()
    if output_path:
        fig.write_html(output_path, include_plotlyjs='cdn')
        print(f"✓ Saved to {output_path}")
    
    return fig


# =============================================================================
# PATTERN 6: ANNOUNCEMENT VS DELIVERY
# =============================================================================

def plot_reveal_vs_delivery_boxplot(df: pd.DataFrame, output_path: str = None,
                                     show: bool = True) -> tuple:
    """
    Create box plot comparing announcement vs delivery returns.
    
    Parameters:
    -----------
    df : pd.DataFrame
        DataFrame with 'Event_Type', 'Cumulative_Return_30d' columns
    output_path : str, optional
        Path to save HTML file
    show : bool
        Whether to display the figure
        
    Returns:
    --------
    tuple: (go.Figure, dict with t_stat and p_value)
    """
    # Categorize events
    df = df.copy()
    df['Event_Stage'] = df['Event_Type'].apply(
        lambda x: 'Announcement/Reveal' if any(word in str(x).lower() for word in ['announcement', 'reveal']) 
        else 'Launch/Delivery'
    )
    
    announcement_returns = df[df['Event_Stage'] == 'Announcement/Reveal']['Cumulative_Return_30d']
    delivery_returns = df[df['Event_Stage'] == 'Launch/Delivery']['Cumulative_Return_30d']
    
    fig = go.Figure()
    
    # Box plot for Announcements/Reveals
    fig.add_trace(go.Box(
        y=announcement_returns,
        name='Announcements/Reveals',
        marker_color='#fbbf24',
        boxmean=True,
        boxpoints='all',
        jitter=0.3,
        pointpos=-1.5,
        marker=dict(size=8, color='#fbbf24', opacity=0.6),
        hovertemplate='Return: %{y:.2f}%<extra></extra>'
    ))
    
    # Box plot for Launches/Deliveries
    fig.add_trace(go.Box(
        y=delivery_returns,
        name='Launches/Deliveries',
        marker_color='#60a5fa',
        boxmean=True,
        boxpoints='all',
        jitter=0.3,
        pointpos=-1.5,
        marker=dict(size=8, color='#60a5fa', opacity=0.6),
        hovertemplate='Return: %{y:.2f}%<extra></extra>'
    ))
    
    # Reference line
    fig.add_hline(y=0, line_dash='dash', line_color='rgba(255,255,255,0.3)', line_width=1)
    
    # Statistical test
    t_stat, p_value = stats.ttest_ind(announcement_returns.dropna(), delivery_returns.dropna())
    
    fig.update_layout(
        **_get_base_layout(f'Pattern 5: Announcement vs Delivery Returns',
                          f'T-test p-value: {p_value:.4f} ({"Significant" if p_value < 0.05 else "Not significant"})',
                          height=550, width=700),
        yaxis=_get_axis_config('30-Day Cumulative Return (%)'),
        xaxis=dict(tickfont=dict(color=COLORS['text'], size=12)),
        showlegend=False
    )
    
    # Add annotations for mean values
    fig.add_annotation(
        x=0, y=announcement_returns.mean(),
        text=f"Mean: {announcement_returns.mean():.1f}%",
        showarrow=True, arrowhead=2, arrowcolor=COLORS['text'],
        ax=50, ay=0, font=dict(color=COLORS['text'], size=10)
    )
    fig.add_annotation(
        x=1, y=delivery_returns.mean(),
        text=f"Mean: {delivery_returns.mean():.1f}%",
        showarrow=True, arrowhead=2, arrowcolor=COLORS['text'],
        ax=50, ay=0, font=dict(color=COLORS['text'], size=10)
    )
    
    if show:
        fig.show()
    if output_path:
        fig.write_html(output_path, include_plotlyjs='cdn')
        print(f"✓ Saved to {output_path}")
    
    return fig, {'t_stat': t_stat, 'p_value': p_value}


def plot_paired_comparison(products: list, reveal_returns: list, delivery_returns: list,
                            output_path: str = None, show: bool = True) -> go.Figure:
    """
    Create grouped bar chart for paired reveal vs delivery comparison.
    
    Parameters:
    -----------
    products : list
        List of product names
    reveal_returns : list
        List of reveal/announcement returns
    delivery_returns : list
        List of delivery/launch returns
    output_path : str, optional
        Path to save HTML file
    show : bool
        Whether to display the figure
        
    Returns:
    --------
    go.Figure
    """
    fig = go.Figure()
    
    # Reveal/Announcement bars
    fig.add_trace(go.Bar(
        name='Reveal/Announcement',
        x=products,
        y=reveal_returns,
        marker=dict(color='#fbbf24', line=dict(color='rgba(255,255,255,0.2)', width=1)),
        text=[f"{r:+.1f}%" for r in reveal_returns],
        textposition='outside',
        textfont=dict(color=COLORS['text'], size=14),
        hovertemplate='<b>Reveal</b><br>%{x}<br>Return: %{y:.2f}%<extra></extra>'
    ))
    
    # Delivery/Launch bars
    fig.add_trace(go.Bar(
        name='Delivery/Launch',
        x=products,
        y=delivery_returns,
        marker=dict(color='#60a5fa', line=dict(color='rgba(255,255,255,0.2)', width=1)),
        text=[f"{r:+.1f}%" for r in delivery_returns],
        textposition='outside',
        textfont=dict(color=COLORS['text'], size=14),
        hovertemplate='<b>Delivery</b><br>%{x}<br>Return: %{y:.2f}%<extra></extra>'
    ))
    
    # Reference line
    fig.add_hline(y=0, line_color='rgba(255,255,255,0.4)', line_width=1)
    
    # Calculate max range for y axis
    all_returns = reveal_returns + delivery_returns
    y_max = max(all_returns) * 1.3 if max(all_returns) > 0 else 10
    y_min = min(all_returns) * 1.3 if min(all_returns) < 0 else -10
    
    fig.update_layout(
        **_get_base_layout('Paired Comparison: Same Product, Different Stage',
                          'Reveal vs Delivery', height=550, width=600),
        yaxis=dict(**_get_axis_config('30-Day Cumulative Return (%)'), range=[y_min, y_max]),
        xaxis=dict(tickfont=dict(color=COLORS['text'], size=14)),
        barmode='group',
        legend=dict(
            **_get_legend_config(x=0.5, y=1.12, orientation='h'),
            xanchor='center',
            yanchor='bottom'
        )
    )
    fig.update_layout(margin=dict(t=120, b=60, l=60, r=60))
    
    if show:
        fig.show()
    if output_path:
        fig.write_html(output_path, include_plotlyjs='cdn')
        print(f"✓ Saved to {output_path}")
    
    return fig


# =============================================================================
# PATTERN 7: INNOVATION SIGNATURE SCORES
# =============================================================================

def plot_innovation_scores_ranking_full(df: pd.DataFrame, output_path: str = None,
                                         show: bool = True) -> go.Figure:
    """
    Create horizontal bar chart of all events ranked by innovation score with categories.
    
    Parameters:
    -----------
    df : pd.DataFrame
        DataFrame with 'Innovation_Score', 'Innovation_Category', 'Event', 'Source' columns
    output_path : str, optional
        Path to save HTML file
    show : bool
        Whether to display the figure
        
    Returns:
    --------
    go.Figure
    """
    sorted_events = df.sort_values('Innovation_Score', ascending=True)
    
    bar_colors = [CATEGORY_COLORS.get(cat, COLORS['muted']) for cat in sorted_events['Innovation_Category']]
    
    fig = go.Figure()
    
    fig.add_trace(go.Bar(
        y=[f"{row['Event']} ({row['Source']})" for _, row in sorted_events.iterrows()],
        x=sorted_events['Innovation_Score'],
        orientation='h',
        marker=dict(color=bar_colors, line=dict(color='rgba(255,255,255,0.2)', width=1)),
        hovertemplate='<b>%{y}</b><br>Score: %{x:.1f}<br>Category: %{customdata}<extra></extra>',
        customdata=sorted_events['Innovation_Category']
    ))
    
    # Add threshold lines
    fig.add_vline(x=60, line_dash='dash', line_color='#4ade80', line_width=2,
                  annotation_text='Transformative (60+)', annotation_position='top',
                  annotation_font_color='#4ade80', annotation_font_size=10)
    fig.add_vline(x=40, line_dash='dash', line_color='#60a5fa', line_width=2,
                  annotation_text='Strong (40+)', annotation_position='bottom right',
                  annotation_font_color='#60a5fa', annotation_font_size=10)
    fig.add_vline(x=20, line_dash='dash', line_color='#fbbf24', line_width=2,
                  annotation_text='Moderate (20+)', annotation_position='bottom left',
                  annotation_font_color='#fbbf24', annotation_font_size=10)
    
    base_layout = _get_base_layout('Innovation Signature Scores',
                                    'All Single-Company Events', height=700, width=900)
    base_layout['margin'] = dict(t=80, b=60, l=250, r=60)
    
    fig.update_layout(
        **base_layout,
        xaxis=_get_axis_config('Innovation Score'),
        yaxis=dict(tickfont=dict(color=COLORS['text'], size=9), gridcolor='rgba(255,255,255,0.05)'),
        showlegend=False
    )
    
    if show:
        fig.show()
    if output_path:
        fig.write_html(output_path, include_plotlyjs='cdn')
        print(f"✓ Saved to {output_path}")
    
    return fig


def plot_innovation_scores_by_company(df: pd.DataFrame, output_path: str = None,
                                       show: bool = True) -> go.Figure:
    """
    Create bar chart showing average innovation score by company with error bars.
    
    Parameters:
    -----------
    df : pd.DataFrame
        DataFrame with 'Innovation_Score', 'Source' columns
    output_path : str, optional
        Path to save HTML file
    show : bool
        Whether to display the figure
        
    Returns:
    --------
    go.Figure
    """
    company_stats = df.groupby('Source').agg({
        'Innovation_Score': ['mean', 'std', 'min', 'max']
    }).round(2)
    company_stats.columns = ['Mean', 'Std', 'Min', 'Max']
    company_stats = company_stats.reset_index()
    
    fig = go.Figure()
    
    # Main bars with error bars
    fig.add_trace(go.Bar(
        x=company_stats['Source'],
        y=company_stats['Mean'],
        marker=dict(
            color=[SOURCE_COLORS.get(c, COLORS['muted']) for c in company_stats['Source']],
            line=dict(color='rgba(255,255,255,0.2)', width=1)
        ),
        error_y=dict(
            type='data',
            array=company_stats['Std'],
            color=COLORS['muted'],
            thickness=1.5,
            width=6
        ),
        text=[f"{m:.1f}" for m in company_stats['Mean']],
        textposition='outside',
        textfont=dict(color=COLORS['text'], size=14),
        hovertemplate='<b>%{x}</b><br>Mean: %{y:.1f}<br>Std: %{error_y.array:.1f}<extra></extra>'
    ))
    
    # Add min/max range markers
    for i, row in company_stats.iterrows():
        fig.add_trace(go.Scatter(
            x=[row['Source']],
            y=[row['Min']],
            mode='markers',
            marker=dict(symbol='line-ew', size=12, color=COLORS['text'], line_width=3),
            showlegend=False,
            hovertemplate=f"Min: {row['Min']:.1f}<extra></extra>"
        ))
        fig.add_trace(go.Scatter(
            x=[row['Source']],
            y=[row['Max']],
            mode='markers',
            marker=dict(symbol='line-ew', size=12, color=COLORS['text'], line_width=3),
            showlegend=False,
            hovertemplate=f"Max: {row['Max']:.1f}<extra></extra>"
        ))
        fig.add_trace(go.Scatter(
            x=[row['Source'], row['Source']],
            y=[row['Min'], row['Max']],
            mode='lines',
            line=dict(color=COLORS['text'], width=2, dash='dot'),
            opacity=0.5,
            showlegend=False,
            hoverinfo='skip'
        ))
    
    # Threshold line
    fig.add_hline(y=40, line_dash='dash', line_color='#60a5fa', line_width=2,
                  annotation_text='Strong Innovation Threshold', annotation_position='right',
                  annotation_font_color='#60a5fa')
    
    fig.update_layout(
        **_get_base_layout('Average Innovation Score by Company',
                          'With standard deviation and min/max range', height=550, width=700),
        xaxis=dict(tickfont=dict(color=COLORS['text'], size=14), gridcolor='rgba(255,255,255,0.05)'),
        yaxis=_get_axis_config('Innovation Score'),
        showlegend=False
    )
    
    if show:
        fig.show()
    if output_path:
        fig.write_html(output_path, include_plotlyjs='cdn')
        print(f"✓ Saved to {output_path}")
    
    return fig


# =============================================================================
# COMBINED FRAMEWORK PLOTS
# =============================================================================

def plot_framework_sector_ranking(df: pd.DataFrame, score_column: str, title: str,
                                   subtitle: str, x_label: str, output_path: str = None,
                                   show: bool = True) -> go.Figure:
    """
    Create horizontal bar chart for sector ranking (innovation or healthcare).
    
    Parameters:
    -----------
    df : pd.DataFrame
        DataFrame with score_column and 'Event' columns
    score_column : str
        Name of the score/return column
    title : str
        Chart title
    subtitle : str
        Chart subtitle
    x_label : str
        X-axis label
    output_path : str, optional
        Path to save HTML file
    show : bool
        Whether to display the figure
        
    Returns:
    --------
    go.Figure
    """
    sorted_df = df.sort_values(score_column, ascending=True)
    
    def get_color(value, is_score=True):
        if is_score:
            if value > 60: return SCORE_COLORS['transformative']
            elif value > 40: return SCORE_COLORS['strong']
            elif value > 20: return SCORE_COLORS['moderate']
            else: return SCORE_COLORS['weak']
        else:
            if value > 5: return SCORE_COLORS['transformative']
            elif value > 0: return SCORE_COLORS['strong']
            else: return SCORE_COLORS['weak']
    
    is_score = 'Score' in score_column
    colors = [get_color(x, is_score) for x in sorted_df[score_column]]
    
    fig = go.Figure()
    
    fig.add_trace(go.Bar(
        y=sorted_df['Event'],
        x=sorted_df[score_column],
        orientation='h',
        marker=dict(color=colors, line=dict(color='rgba(255,255,255,0.2)', width=1)),
        hovertemplate='<b>%{y}</b><br>Value: %{x:.1f}<extra></extra>'
    ))
    
    if is_score:
        fig.add_vline(x=60, line_dash='dash', line_color=SCORE_COLORS['transformative'], line_width=2,
                      annotation_text='Transformative', annotation_position='top', 
                      annotation_font_color=SCORE_COLORS['transformative'])
        fig.add_vline(x=40, line_dash='dash', line_color=SCORE_COLORS['strong'], line_width=2,
                      annotation_text='Strong', annotation_position='bottom right', 
                      annotation_font_color=SCORE_COLORS['strong'])
    else:
        fig.add_vline(x=0, line_color='rgba(255,255,255,0.4)', line_width=1)
        fig.add_vline(x=5, line_dash='dash', line_color=SCORE_COLORS['transformative'], line_width=2,
                      annotation_text='High Return', annotation_position='top', 
                      annotation_font_color=SCORE_COLORS['transformative'])
    
    base_layout = _get_base_layout(title, subtitle, height=500, width=800)
    base_layout['margin'] = dict(t=80, b=60, l=200, r=60)
    
    fig.update_layout(
        **base_layout,
        xaxis=_get_axis_config(x_label),
        yaxis=dict(tickfont=dict(color=COLORS['text'], size=10), gridcolor='rgba(255,255,255,0.05)')
    )
    
    if show:
        fig.show()
    if output_path:
        fig.write_html(output_path, include_plotlyjs='cdn')
        print(f"✓ Saved to {output_path}")
    
    return fig


def plot_framework_top15_events(df: pd.DataFrame, output_path: str = None,
                                 show: bool = True) -> go.Figure:
    """
    Create horizontal bar chart of top 15 innovation events.
    
    Parameters:
    -----------
    df : pd.DataFrame
        DataFrame with 'Normalized_Score', 'Event', 'Source' columns
    output_path : str, optional
        Path to save HTML file
    show : bool
        Whether to display the figure
        
    Returns:
    --------
    go.Figure
    """
    top_events = df.nlargest(15, 'Normalized_Score').sort_values('Normalized_Score', ascending=True)
    top_colors = [SOURCE_COLORS.get(src, COLORS['muted']) for src in top_events['Source']]
    
    fig = go.Figure()
    
    fig.add_trace(go.Bar(
        y=top_events['Event'],
        x=top_events['Normalized_Score'],
        orientation='h',
        marker=dict(color=top_colors, line=dict(color='rgba(255,255,255,0.2)', width=1)),
        hovertemplate='<b>%{y}</b><br>Source: %{customdata}<br>Score: %{x:.1f}<extra></extra>',
        customdata=top_events['Source']
    ))
    
    base_layout = _get_base_layout('TOP 15 Innovation Events (All Analyses)',
                                    'Highest scoring events across all sectors and companies', height=550, width=850)
    base_layout['margin'] = dict(t=80, b=60, l=220, r=60)
    
    fig.update_layout(
        **base_layout,
        xaxis=_get_axis_config('Normalized Score (0-100)'),
        yaxis=dict(tickfont=dict(color=COLORS['text'], size=10), gridcolor='rgba(255,255,255,0.05)')
    )
    
    if show:
        fig.show()
    if output_path:
        fig.write_html(output_path, include_plotlyjs='cdn')
        print(f"✓ Saved to {output_path}")
    
    return fig


def plot_framework_score_vs_returns(df: pd.DataFrame, output_path: str = None,
                                     show: bool = True) -> go.Figure:
    """
    Create scatter plot of innovation score vs actual returns across all sectors.
    
    Parameters:
    -----------
    df : pd.DataFrame
        DataFrame with 'Normalized_Score', 'Return', 'Source', 'Event' columns
    output_path : str, optional
        Path to save HTML file
    show : bool
        Whether to display the figure
        
    Returns:
    --------
    go.Figure
    """
    fig = go.Figure()
    
    for source in df['Source'].unique():
        data = df[df['Source'] == source]
        fig.add_trace(go.Scatter(
            x=data['Normalized_Score'],
            y=data['Return'],
            mode='markers',
            name=source,
            marker=dict(
                size=14,
                color=SOURCE_COLORS.get(source, COLORS['muted']),
                line=dict(color='rgba(255,255,255,0.3)', width=1)
            ),
            hovertemplate=f'<b>{source}</b><br>' + '%{text}<br>Score: %{x:.1f}<br>Return: %{y:.2f}%<extra></extra>',
            text=data['Event']
        ))
    
    fig.add_hline(y=0, line_dash='dash', line_color='rgba(255,255,255,0.3)', line_width=1)
    fig.add_vline(x=50, line_dash='dash', line_color='rgba(255,255,255,0.3)', line_width=1)
    
    # Add quadrant labels
    max_return = df['Return'].max()
    min_return = df['Return'].min()
    fig.add_annotation(x=75, y=max_return*0.85, text="High Score<br>High Return", 
                       showarrow=False, font=dict(color=COLORS['positive'], size=11))
    fig.add_annotation(x=25, y=max_return*0.85, text="Low Score<br>High Return", 
                       showarrow=False, font=dict(color='#fbbf24', size=11))
    fig.add_annotation(x=25, y=min_return*0.85, text="Low Score<br>Low Return", 
                       showarrow=False, font=dict(color=COLORS['negative'], size=11))
    fig.add_annotation(x=75, y=min_return*0.85, text="High Score<br>Low Return", 
                       showarrow=False, font=dict(color=COLORS['muted'], size=11))
    
    legend_config = _get_legend_config()
    legend_config['bgcolor'] = 'rgba(13,16,36,0.9)'
    legend_config['font'] = dict(color=COLORS['text'], size=11)
    
    fig.update_layout(
        **_get_base_layout('Innovation Score vs Actual Returns',
                          'All sectors: Does the innovation score predict returns?'),
        xaxis=_get_axis_config('Normalized Innovation Score'),
        yaxis=_get_axis_config('30-Day Return (%)'),
        legend=legend_config
    )
    
    if show:
        fig.show()
    if output_path:
        fig.write_html(output_path, include_plotlyjs='cdn')
        print(f"✓ Saved to {output_path}")
    
    return fig


# =============================================================================
# OUT-OF-SAMPLE VALIDATION
# =============================================================================

def plot_out_of_sample_validation(df: pd.DataFrame, high_score_df: pd.DataFrame,
                                   low_score_df: pd.DataFrame, output_path: str = None,
                                   show: bool = True) -> go.Figure:
    """
    Create subplots for out-of-sample validation showing innovation scores and returns.
    
    Parameters:
    -----------
    df : pd.DataFrame
        DataFrame with 'Event', 'Score' columns
    high_score_df : pd.DataFrame
        DataFrame with high score events (score >= 40), must have 'Return_30d' column
    low_score_df : pd.DataFrame
        DataFrame with low score events (score < 40), must have 'Return_30d' column
    output_path : str, optional
        Path to save HTML file
    show : bool
        Whether to display the figure
        
    Returns:
    --------
    go.Figure
    """
    sorted_data = df.sort_values('Score', ascending=True)
    
    def get_score_color(score):
        if score >= 60: return SCORE_COLORS['transformative']
        elif score >= 40: return SCORE_COLORS['strong']
        elif score >= 20: return SCORE_COLORS['moderate']
        else: return SCORE_COLORS['weak']
    
    bar_colors = [get_score_color(x) for x in sorted_data['Score']]
    
    high_avg = high_score_df['Return_30d'].mean()
    low_avg = low_score_df['Return_30d'].mean() if len(low_score_df) > 0 else 0
    
    fig = make_subplots(
        rows=1, cols=2,
        subplot_titles=('Out-of-Sample: Innovation Scores', 'Returns by Score Category'),
        horizontal_spacing=0.15
    )
    
    # Plot 1: Innovation Scores
    fig.add_trace(go.Bar(
        y=sorted_data['Event'],
        x=sorted_data['Score'],
        orientation='h',
        marker=dict(color=bar_colors, line=dict(color='rgba(255,255,255,0.2)', width=1)),
        hovertemplate='<b>%{y}</b><br>Score: %{x:.1f}<extra></extra>',
        showlegend=False
    ), row=1, col=1)
    
    fig.add_vline(x=40, line_dash='dash', line_color=SCORE_COLORS['strong'], line_width=2, row=1, col=1)
    
    # Plot 2: Average Returns by Category
    categories = ['High Score (≥40)', 'Low Score (<40)']
    returns = [high_avg, low_avg]
    
    fig.add_trace(go.Bar(
        x=categories,
        y=returns,
        marker=dict(
            color=[SCORE_COLORS['transformative'], SCORE_COLORS['weak']],
            line=dict(color='rgba(255,255,255,0.2)', width=1)
        ),
        text=[f'{high_avg:+.1f}%', f'{low_avg:+.1f}%'],
        textposition='outside',
        textfont=dict(color=COLORS['text'], size=14),
        hovertemplate='<b>%{x}</b><br>Avg Return: %{y:.2f}%<extra></extra>',
        showlegend=False
    ), row=1, col=2)
    
    fig.add_hline(y=0, line_color='rgba(255,255,255,0.3)', line_width=1, row=1, col=2)
    
    fig.update_layout(
        **_get_base_layout('Out-of-Sample Validation: Innovation Score Framework', height=500, width=1100)
    )
    
    # Update axes
    fig.update_xaxes(gridcolor='rgba(255,255,255,0.05)', tickfont=dict(color=COLORS['text']), 
                     title_font=dict(color=COLORS['muted']), row=1, col=1)
    fig.update_xaxes(gridcolor='rgba(255,255,255,0.05)', tickfont=dict(color=COLORS['text']), 
                     title_font=dict(color=COLORS['muted']), row=1, col=2)
    fig.update_yaxes(gridcolor='rgba(255,255,255,0.05)', tickfont=dict(color=COLORS['text'], size=9), 
                     title_font=dict(color=COLORS['muted']), row=1, col=1)
    fig.update_yaxes(gridcolor='rgba(255,255,255,0.05)', tickfont=dict(color=COLORS['text']), 
                     title_font=dict(color=COLORS['muted']), row=1, col=2)
    
    fig.update_xaxes(title_text='Innovation Score', row=1, col=1)
    fig.update_yaxes(title_text='Avg 30-Day Return (%)', row=1, col=2)
    
    # Update subplot title colors
    for annotation in fig['layout']['annotations']:
        annotation['font'] = dict(color=COLORS['accent'], size=14)
    
    if show:
        fig.show()
    if output_path:
        fig.write_html(output_path, include_plotlyjs='cdn')
        print(f'✓ Saved to {output_path}')
    
    return fig


# =============================================================================
# CUMULATIVE RETURN CHARTS
# =============================================================================

def plot_average_cumulative_return(event_windows: dict, output_path: str = None,
                                    show: bool = True) -> go.Figure:
    """
    Create chart showing average cumulative return across all test events.
    
    Parameters:
    -----------
    event_windows : dict
        Dictionary mapping event names to dictionaries with 'data' key containing DataFrame
        with 't' and 'Cumulative_Return_From_Event' columns
    output_path : str, optional
        Path to save HTML file
    show : bool
        Whether to display the figure
        
    Returns:
    --------
    go.Figure
    """
    all_returns = []
    t_range = range(-30, 31)
    
    for event_name, event_data in event_windows.items():
        window_data = event_data['data'] if isinstance(event_data, dict) else event_data
        event_returns_series = pd.Series(
            window_data['Cumulative_Return_From_Event'].values,
            index=window_data['t'].values
        )
        event_returns_series = event_returns_series.reindex(t_range).interpolate(method='linear')
        all_returns.append(event_returns_series)
    
    returns_df = pd.DataFrame(all_returns).T
    returns_df.index = t_range
    mean_return = returns_df.mean(axis=1)
    std_return = returns_df.std(axis=1)
    
    avg_30d_return = mean_return.loc[30] if 30 in mean_return.index else mean_return.iloc[-1]
    avg_event_day = mean_return.loc[0] if 0 in mean_return.index else 0
    
    fig = go.Figure()
    
    # Pre-event and post-event shaded regions
    fig.add_vrect(x0=-30, x1=0, fillcolor='rgba(251,191,36,0.08)', line_width=0)
    fig.add_vrect(x0=0, x1=30, fillcolor='rgba(74,222,128,0.08)', line_width=0)
    
    # Confidence band
    fig.add_trace(go.Scatter(
        x=list(mean_return.index) + list(mean_return.index)[::-1],
        y=list(mean_return.values + std_return.values) + list(mean_return.values - std_return.values)[::-1],
        fill='toself',
        fillcolor='rgba(96,165,250,0.25)',
        line=dict(color='rgba(0,0,0,0)'),
        name='±1 Std Dev',
        hoverinfo='skip'
    ))
    
    # Mean line
    fig.add_trace(go.Scatter(
        x=mean_return.index,
        y=mean_return.values,
        mode='lines',
        name='Average Cumulative Return',
        line=dict(color=COLORS['accent'], width=3),
        hovertemplate='Day: %{x}<br>Return: %{y:.2f}%<extra></extra>'
    ))
    
    # Event day markers
    fig.add_vline(x=0, line_dash='dash', line_color=COLORS['negative'], line_width=2.5)
    fig.add_hline(y=0, line_color='rgba(255,255,255,0.3)', line_width=1)
    
    fig.add_trace(go.Scatter(
        x=[0], y=[avg_event_day],
        mode='markers',
        marker=dict(size=12, color=COLORS['negative'], symbol='diamond'),
        name='Event Day',
        hovertemplate='Event Day<br>Return: %{y:.2f}%<extra></extra>'
    ))
    
    fig.add_trace(go.Scatter(
        x=[30], y=[avg_30d_return],
        mode='markers',
        marker=dict(size=12, color=COLORS['positive'], symbol='star'),
        name='30-Day End',
        hovertemplate='30-Day End<br>Return: %{y:.2f}%<extra></extra>'
    ))
    
    # Statistics annotation
    stats_text = (f"<b>Average Statistics:</b><br>"
                  f"• Event Day Return: {avg_event_day:.2f}%<br>"
                  f"• 30-Day Return: {avg_30d_return:.2f}%<br>"
                  f"• Events Analyzed: {len(event_windows)}")
    
    fig.add_annotation(
        x=0.02, y=0.98, xref='paper', yref='paper',
        text=stats_text, showarrow=False,
        font=dict(color=COLORS['text'], size=12), align='left',
        bgcolor='rgba(13,16,36,0.9)', bordercolor=COLORS['accent'], borderwidth=1, borderpad=10
    )
    
    # Pre/Post event labels
    fig.add_annotation(x=-15, y=mean_return.max()*0.9, text="Pre-Event", showarrow=False,
                       font=dict(color='#fbbf24', size=11), opacity=0.7)
    fig.add_annotation(x=15, y=mean_return.max()*0.9, text="Post-Event", showarrow=False,
                       font=dict(color=COLORS['positive'], size=11), opacity=0.7)
    
    fig.update_layout(
        **_get_base_layout('Average Cumulative Return: Out-of-Sample Innovation Events',
                          '±30 Trading Days Window', height=600, width=1000),
        xaxis=dict(
            **_get_axis_config('Days Relative to Event (t=0 is Event Day)'),
            range=[-32, 32], dtick=5
        ),
        yaxis=_get_axis_config('Average Cumulative Return (%)'),
        legend=dict(
            **_get_legend_config(x=0.98, y=0.02),
            xanchor='right', yanchor='bottom'
        ),
        hovermode='x unified'
    )
    
    if show:
        fig.show()
    if output_path:
        fig.write_html(output_path, include_plotlyjs='cdn')
        print(f"✓ Saved to {output_path}")
    
    return fig


def plot_individual_event_window(event_data: pd.DataFrame, event_name: str, event_date: str = '',
                                  output_path: str = None, show: bool = True) -> go.Figure:
    """
    Create chart for individual event cumulative return window.
    
    Parameters:
    -----------
    event_data : pd.DataFrame
        DataFrame with 't' and 'Cumulative_Return_From_Event' columns
    event_name : str
        Name of the event
    event_date : str
        Date of the event
    output_path : str, optional
        Path to save HTML file
    show : bool
        Whether to display the figure
        
    Returns:
    --------
    go.Figure
    """
    t = event_data['t']
    y = event_data['Cumulative_Return_From_Event']
    
    fig = go.Figure()
    
    # Main line
    fig.add_trace(go.Scatter(
        x=t, y=y,
        mode='lines',
        name=event_name,
        line=dict(color=COLORS['accent'], width=2.5),
        hovertemplate=f"<b>{event_name}</b><br>t=%{{x}}<br>Return=%{{y:.2f}}%<extra></extra>"
    ))
    
    # Positive fill
    fig.add_trace(go.Scatter(
        x=t, y=y.clip(lower=0),
        fill='tozeroy',
        mode='none',
        fillcolor='rgba(78, 205, 196, 0.3)',
        showlegend=False,
        hoverinfo='skip'
    ))
    
    # Negative fill
    fig.add_trace(go.Scatter(
        x=t, y=y.clip(upper=0),
        fill='tozeroy',
        mode='none',
        fillcolor='rgba(255, 107, 107, 0.3)',
        showlegend=False,
        hoverinfo='skip'
    ))
    
    # Event day marker
    fig.add_vline(x=0, line_dash="dash", line_color="rgba(255,107,107,0.7)", line_width=1.5)
    fig.add_hline(y=0, line_dash="dot", line_color="rgba(255,255,255,0.3)")
    
    subtitle = f'{event_date}' if event_date else ''
    fig.update_layout(
        **_get_base_layout(f'{event_name} - ±30 Day Cumulative Return', subtitle, height=400, width=700),
        xaxis=_get_axis_config('Days Relative to Event'),
        yaxis=_get_axis_config('Cumulative Return (%)'),
        showlegend=False
    )
    
    if show:
        fig.show()
    if output_path:
        fig.write_html(output_path, include_plotlyjs='cdn')
        print(f"✓ Saved to {output_path}")
    
    return fig


# =============================================================================
# INDIVIDUAL EVENT WINDOWS GRID
# =============================================================================

# Extended color palette for events
EVENT_COLORS = [
    '#ffc46a', '#9fb0ff', '#ff6b6b', '#4ecdc4', '#a29bfe', '#fd79a8', 
    '#74b9ff', '#55efc4', '#fab1a0', '#81ecec', '#dfe6e9', '#b2bec3',
    '#ffeaa7', '#00b894', '#e17055', '#0984e3', '#6c5ce7', '#fdcb6e',
    '#e84393', '#00cec9', '#2d3436', '#636e72'
]


def plot_individual_event_windows_grid(event_windows: dict, output_path: str = None,
                                        show: bool = True, n_cols: int = 4) -> go.Figure:
    """
    Create a grid of subplots showing individual event windows with ±30 day cumulative returns.
    
    Parameters:
    -----------
    event_windows : dict
        Dictionary mapping event names to dictionaries with 'data' and 'info' keys.
        - data: DataFrame with 't' and 'Cumulative_Return_From_Event' columns
        - info: dict with 'company', 'date', etc.
    output_path : str, optional
        Path to save HTML file
    show : bool
        Whether to display the figure
    n_cols : int
        Number of columns in the grid (default: 4)
        
    Returns:
    --------
    go.Figure
    """
    n_events = len(event_windows)
    n_rows = (n_events + n_cols - 1) // n_cols
    
    # Create subplot grid
    fig = make_subplots(
        rows=n_rows, cols=n_cols,
        subplot_titles=[name for name in event_windows.keys()],
        horizontal_spacing=0.06,
        vertical_spacing=0.12
    )
    
    for idx, (event_name, event_data) in enumerate(event_windows.items()):
        row = idx // n_cols + 1
        col = idx % n_cols + 1
        color = EVENT_COLORS[idx % len(EVENT_COLORS)]
        
        window_data = event_data['data'] if isinstance(event_data, dict) else event_data
        event_info = event_data.get('info', {}) if isinstance(event_data, dict) else {}
        
        t_values = window_data['t'].values
        cum_returns = window_data['Cumulative_Return_From_Event'].values
        
        # Fill positive area
        fig.add_trace(go.Scatter(
            x=t_values,
            y=[r if r >= 0 else 0 for r in cum_returns],
            fill='tozeroy',
            fillcolor='rgba(74, 222, 128, 0.2)',
            line=dict(width=0),
            showlegend=False,
            hoverinfo='skip'
        ), row=row, col=col)
        
        # Fill negative area
        fig.add_trace(go.Scatter(
            x=t_values,
            y=[r if r < 0 else 0 for r in cum_returns],
            fill='tozeroy',
            fillcolor='rgba(248, 113, 113, 0.2)',
            line=dict(width=0),
            showlegend=False,
            hoverinfo='skip'
        ), row=row, col=col)
        
        # Main line
        fig.add_trace(go.Scatter(
            x=t_values,
            y=cum_returns,
            mode='lines',
            line=dict(color=color, width=2.5),
            name=event_name,
            showlegend=False,
            hovertemplate=f'<b>{event_name}</b><br>Day: %{{x}}<br>Return: %{{y:.2f}}%<extra></extra>'
        ), row=row, col=col)
        
        # Event day vertical line (t=0)
        fig.add_vline(
            x=0, row=row, col=col,
            line=dict(color='#f87171', width=2, dash='dash'),
            opacity=0.7
        )
        
        # Zero horizontal line
        fig.add_hline(
            y=0, row=row, col=col,
            line=dict(color='rgba(255,255,255,0.3)', width=1),
        )
        
        # Pre-event shaded region (orange tint)
        fig.add_vrect(
            x0=-30, x1=0, row=row, col=col,
            fillcolor='rgba(255, 196, 106, 0.05)',
            line_width=0
        )
        
        # Post-event shaded region (green tint)
        fig.add_vrect(
            x0=0, x1=30, row=row, col=col,
            fillcolor='rgba(74, 222, 128, 0.05)',
            line_width=0
        )
        
        # Calculate 30-day return for annotation
        post_event = window_data[window_data['t'] > 0]
        if len(post_event) > 0:
            final_return = post_event['Cumulative_Return_From_Event'].iloc[-1]
            annotation_color = COLORS['positive'] if final_return > 0 else COLORS['negative']
            
            # Add annotation for 30d return
            y_pos = max(cum_returns) * 0.9 if max(cum_returns) > 0 else min(cum_returns) * 0.1
            fig.add_annotation(
                x=25, y=y_pos,
                text=f"<b>30d: {final_return:+.1f}%</b>",
                showarrow=False,
                font=dict(size=10, color=COLORS['bg']),
                bgcolor=annotation_color,
                borderpad=4,
                row=row, col=col
            )
    
    # Update subplot titles with company and date info
    for idx, (event_name, event_data) in enumerate(event_windows.items()):
        event_info = event_data.get('info', {}) if isinstance(event_data, dict) else {}
        company = event_info.get('company', '')
        date = event_info.get('date', '')
        
        if company or date:
            fig.layout.annotations[idx].update(
                text=f"<b>{event_name}</b><br><sup>{company} • {date}</sup>",
                font=dict(size=11, color=COLORS['accent'])
            )
        else:
            fig.layout.annotations[idx].update(
                font=dict(size=11, color=COLORS['accent'])
            )
    
    # Update layout
    fig.update_layout(
        title=dict(
            text="Out-of-Sample Test Events: ±30 Day Cumulative Returns<br><sup>Stock Performance Around Innovation Announcements</sup>",
            font=dict(size=20, color=COLORS['accent']),
            x=0.5
        ),
        paper_bgcolor=COLORS['bg'],
        plot_bgcolor=COLORS['panel'],
        font=dict(color=COLORS['text'], family='"Source Sans 3", Arial, sans-serif'),
        height=280 * n_rows,
        width=1400,
        margin=dict(t=100, b=60, l=60, r=60),
        showlegend=False
    )
    
    # Update all axes
    fig.update_xaxes(
        title_text="Days Relative to Event",
        gridcolor='rgba(255,255,255,0.05)',
        tickfont=dict(color=COLORS['text'], size=9),
        title_font=dict(color=COLORS['muted'], size=10),
        zeroline=True,
        zerolinecolor='rgba(255,255,255,0.2)'
    )
    
    fig.update_yaxes(
        title_text="Cumulative Return (%)",
        gridcolor='rgba(255,255,255,0.05)',
        tickfont=dict(color=COLORS['text'], size=9),
        title_font=dict(color=COLORS['muted'], size=10),
        zeroline=True,
        zerolinecolor='rgba(255,255,255,0.2)'
    )
    
    if show:
        fig.show()
    if output_path:
        fig.write_html(output_path, include_plotlyjs='cdn')
        print(f"✓ Interactive visualization saved to '{output_path}'")
    
    return fig


# =============================================================================
# UNIFIED PLOTLY VISUALIZATIONS (matches notebook inline code styling)
# =============================================================================

def plot_unified_event_day_vs_30d(df: pd.DataFrame, output_path: str = None,
                                   show: bool = True) -> go.Figure:
    """
    Create scatter plot of Event Day Return vs 30-Day Cumulative Return.
    Uses unified dark theme styling matching the notebook inline plots.
    
    Parameters:
    -----------
    df : pd.DataFrame
        DataFrame with 'Event_Day_Return', 'Cumulative_Return_30d', 'Source', 'Event' columns
    output_path : str, optional
        Path to save HTML file
    show : bool
        Whether to display the figure
        
    Returns:
    --------
    go.Figure
    """
    scatter_df = df.dropna(subset=['Event_Day_Return', 'Cumulative_Return_30d']).copy()
    
    fig = go.Figure()
    
    for source in scatter_df['Source'].unique():
        source_data = scatter_df[scatter_df['Source'] == source]
        fig.add_trace(go.Scatter(
            x=source_data['Event_Day_Return'],
            y=source_data['Cumulative_Return_30d'],
            mode='markers+text',
            name=source,
            marker=dict(
                size=12, 
                color=SOURCE_COLORS.get(source, COLORS['muted']),
                line=dict(color='rgba(255,255,255,0.3)', width=1)
            ),
            text=source_data['Event'].str[:15],
            textposition='top center',
            textfont=dict(size=8, color=COLORS['muted']),
            hovertemplate="<b>%{text}</b><br>Event Day: %{x:.2f}%<br>30-Day: %{y:.2f}%<extra></extra>"
        ))
    
    # Add quadrant lines
    fig.add_vline(x=0, line_dash="dot", line_color="rgba(255,255,255,0.3)")
    fig.add_hline(y=0, line_dash="dot", line_color="rgba(255,255,255,0.3)")
    
    # Add quadrant labels
    x_max = scatter_df['Event_Day_Return'].max()
    x_min = scatter_df['Event_Day_Return'].min()
    y_max = scatter_df['Cumulative_Return_30d'].max()
    y_min = scatter_df['Cumulative_Return_30d'].min()
    
    fig.add_annotation(x=x_max*0.6, y=y_max*0.85, text="✓ Immediate + Sustained", showarrow=False,
                       font=dict(color=COLORS['positive'], size=11))
    fig.add_annotation(x=x_min*0.6, y=y_max*0.85, text="⚡ Delayed Recognition", showarrow=False,
                       font=dict(color=COLORS['accent'], size=11))
    fig.add_annotation(x=x_max*0.6, y=y_min*0.85, text="📉 Fade Out", showarrow=False,
                       font=dict(color=COLORS['negative'], size=11))
    fig.add_annotation(x=x_min*0.6, y=y_min*0.85, text="✗ Rejection", showarrow=False,
                       font=dict(color=COLORS['muted'], size=11))
    
    fig.update_layout(
        paper_bgcolor=COLORS['bg'],
        plot_bgcolor=COLORS['panel'],
        font=dict(color=COLORS['text']),
        title=dict(
            text="Event Day Return vs 30-Day Cumulative Return<br><sup style='color:#9fb0ff'>Does the initial reaction predict sustained performance?</sup>",
            font=dict(size=18, color=COLORS['text'])
        ),
        xaxis=dict(
            gridcolor='rgba(255,255,255,0.08)', 
            zerolinecolor='rgba(255,255,255,0.15)', 
            title="Event Day Return (%)",
            tickfont=dict(color=COLORS['text'])
        ),
        yaxis=dict(
            gridcolor='rgba(255,255,255,0.08)', 
            zerolinecolor='rgba(255,255,255,0.15)', 
            title="30-Day Cumulative Return (%)",
            tickfont=dict(color=COLORS['text'])
        ),
        height=550,
        legend=dict(
            orientation='h', yanchor='bottom', y=1.02, xanchor='center', x=0.5,
            bgcolor='rgba(13,16,36,0.8)', bordercolor='rgba(255,255,255,0.08)',
            font=dict(color=COLORS['text'])
        ),
    )
    
    if show:
        fig.show()
    if output_path:
        fig.write_html(output_path, include_plotlyjs='cdn')
        print(f"✓ Saved: {output_path}")
    
    return fig


def plot_unified_innovation_scores(df: pd.DataFrame, output_path: str = None,
                                    show: bool = True) -> go.Figure:
    """
    Create horizontal bar chart of events ranked by innovation score.
    Uses unified dark theme styling matching the notebook inline plots.
    
    Parameters:
    -----------
    df : pd.DataFrame
        DataFrame with 'Innovation_Score', 'Event', 'Source' columns
    output_path : str, optional
        Path to save HTML file
    show : bool
        Whether to display the figure
        
    Returns:
    --------
    go.Figure
    """
    scores_sorted = df.dropna(subset=['Innovation_Score']).sort_values('Innovation_Score', ascending=True)
    
    def get_score_color(score):
        if score >= 70:
            return COLORS['positive']  # High
        elif score >= 50:
            return COLORS['accent']  # Medium
        else:
            return COLORS['negative']  # Low
    
    bar_colors = [get_score_color(s) for s in scores_sorted['Innovation_Score']]
    
    fig = go.Figure()
    
    fig.add_trace(go.Bar(
        y=scores_sorted['Event'] + ' (' + scores_sorted['Source'] + ')',
        x=scores_sorted['Innovation_Score'],
        orientation='h',
        marker_color=bar_colors,
        text=[f"{x:.0f}" for x in scores_sorted['Innovation_Score']],
        textposition='outside',
        textfont=dict(color=COLORS['text'], size=10),
        hovertemplate="<b>%{y}</b><br>Innovation Score: %{x:.1f}<extra></extra>"
    ))
    
    # Add threshold lines
    fig.add_vline(x=70, line_dash="dash", line_color=COLORS['positive'], line_width=1,
                  annotation_text="High Impact", annotation_font_color=COLORS['positive'])
    fig.add_vline(x=50, line_dash="dash", line_color=COLORS['accent'], line_width=1,
                  annotation_text="Medium", annotation_font_color=COLORS['accent'])
    
    fig.update_layout(
        paper_bgcolor=COLORS['bg'],
        plot_bgcolor=COLORS['panel'],
        font=dict(color=COLORS['text']),
        title=dict(
            text="Innovation Signature Scores<br><sup style='color:#9fb0ff'>Composite metric: Return + Volatility Change + Sustained Growth</sup>",
            font=dict(size=18, color=COLORS['text'])
        ),
        xaxis=dict(
            gridcolor='rgba(255,255,255,0.08)', 
            zerolinecolor='rgba(255,255,255,0.15)', 
            title="Innovation Score (0-100)",
            tickfont=dict(color=COLORS['text'])
        ),
        yaxis=dict(
            gridcolor='rgba(255,255,255,0.08)', 
            zerolinecolor='rgba(255,255,255,0.15)', 
            title="",
            tickfont=dict(color=COLORS['text'])
        ),
        height=700,
        margin=dict(l=280, r=80, t=100, b=60),
    )
    
    if show:
        fig.show()
    if output_path:
        fig.write_html(output_path, include_plotlyjs='cdn')
        print(f"✓ Saved: {output_path}")
    
    return fig


def plot_unified_event_type_returns(df: pd.DataFrame, output_path: str = None,
                                     show: bool = True) -> go.Figure:
    """
    Create horizontal bar chart showing returns by event type with error bars.
    Uses unified dark theme styling matching the notebook inline plots.
    
    Parameters:
    -----------
    df : pd.DataFrame
        DataFrame with 'Event_Type', 'Cumulative_Return_30d' columns
    output_path : str, optional
        Path to save HTML file
    show : bool
        Whether to display the figure
        
    Returns:
    --------
    go.Figure
    """
    type_stats = df.groupby('Event_Type').agg({
        'Cumulative_Return_30d': ['mean', 'std', 'count']
    }).round(2)
    type_stats.columns = ['Mean_Return', 'Std_Return', 'Count']
    type_stats = type_stats.reset_index().sort_values('Mean_Return', ascending=True)
    
    bar_colors = [COLORS['positive'] if x > 0 else COLORS['negative'] for x in type_stats['Mean_Return']]
    
    fig = go.Figure()
    
    fig.add_trace(go.Bar(
        y=type_stats['Event_Type'],
        x=type_stats['Mean_Return'],
        orientation='h',
        marker_color=bar_colors,
        error_x=dict(type='data', array=type_stats['Std_Return'], color='rgba(255,255,255,0.4)'),
        text=[f"{x:.1f}% (n={int(n)})" for x, n in zip(type_stats['Mean_Return'], type_stats['Count'])],
        textposition='outside',
        textfont=dict(color=COLORS['text'], size=10),
        hovertemplate="<b>%{y}</b><br>Mean Return: %{x:.2f}%<extra></extra>"
    ))
    
    fig.add_vline(x=0, line_dash="solid", line_color="rgba(255,255,255,0.3)", line_width=1)
    
    fig.update_layout(
        paper_bgcolor=COLORS['bg'],
        plot_bgcolor=COLORS['panel'],
        font=dict(color=COLORS['text']),
        title=dict(
            text="30-Day Returns by Event Type<br><sup style='color:#9fb0ff'>Which types of announcements drive the best returns?</sup>",
            font=dict(size=18, color=COLORS['text'])
        ),
        xaxis=dict(
            gridcolor='rgba(255,255,255,0.08)', 
            zerolinecolor='rgba(255,255,255,0.15)', 
            title="Mean 30-Day Return (%) ± Std Dev",
            tickfont=dict(color=COLORS['text'])
        ),
        yaxis=dict(
            gridcolor='rgba(255,255,255,0.08)', 
            zerolinecolor='rgba(255,255,255,0.15)', 
            title="",
            tickfont=dict(color=COLORS['text'])
        ),
        height=450,
        margin=dict(l=200, r=100, t=100, b=60),
    )
    
    if show:
        fig.show()
    if output_path:
        fig.write_html(output_path, include_plotlyjs='cdn')
        print(f"✓ Saved: {output_path}")
    
    return fig


def generate_all_unified_plots(single_company_events: pd.DataFrame, 
                                event_windows: dict = None,
                                output_dir: str = 'data/innovation_patterns/plotly',
                                show: bool = True) -> dict:
    """
    Generate all unified Plotly visualizations at once.
    
    Parameters:
    -----------
    single_company_events : pd.DataFrame
        DataFrame with event data including Innovation_Score, Event_Day_Return, etc.
    event_windows : dict, optional
        Dictionary of event windows for the grid plot
    output_dir : str
        Directory to save HTML files
    show : bool
        Whether to display the figures
        
    Returns:
    --------
    dict : Dictionary of generated figures
    """
    import os
    os.makedirs(output_dir, exist_ok=True)
    
    figures = {}
    
    print("=" * 80)
    print("GENERATING UNIFIED PLOTLY VISUALIZATIONS")
    print("=" * 80)
    
    # Plot 1: Event Day vs 30-Day Return
    print("\n📊 Creating Event Day vs 30-Day Return Scatter...")
    figures['event_day_vs_30d'] = plot_unified_event_day_vs_30d(
        single_company_events,
        output_path=f'{output_dir}/plotly_01_event_day_vs_30d.html',
        show=show
    )
    
    # Plot 2: Innovation Scores
    if 'Innovation_Score' in single_company_events.columns:
        print("\n📊 Creating Innovation Scores Chart...")
        figures['innovation_scores'] = plot_unified_innovation_scores(
            single_company_events,
            output_path=f'{output_dir}/plotly_02_innovation_scores.html',
            show=show
        )
    
    # Plot 3: Event Type Returns
    if 'Event_Type' in single_company_events.columns:
        print("\n📊 Creating Event Type Comparison...")
        figures['event_type_returns'] = plot_unified_event_type_returns(
            single_company_events,
            output_path=f'{output_dir}/plotly_03_event_type_returns.html',
            show=show
        )
    
    # Plot 4: Individual Event Windows Grid (if data provided)
    if event_windows:
        print("\n📊 Creating Individual Event Windows Grid...")
        figures['event_windows_grid'] = plot_individual_event_windows_grid(
            event_windows,
            output_path=f'{output_dir}/plotly_event_windows_grid.html',
            show=show
        )
    
    print("\n" + "=" * 80)
    print("✅ All Plotly visualizations created and exported!")
    print("=" * 80)
    
    return figures


# =============================================================================
# UTILITY FUNCTIONS
# =============================================================================

def save_all_plots_to_directory(output_dir: str = 'data/innovation_patterns/plotly'):
    """
    Print instructions for saving all plots to a directory.
    
    Parameters:
    -----------
    output_dir : str
        Output directory path
    """
    print(f"""
    ================================================================================
    To save all plots, call each plotting function with output_path parameter:
    
    Example:
        plot_correlation_heatmap(corr_matrix, labels, 
                                  output_path='{output_dir}/correlation_matrix.html')
        
        plot_event_day_vs_30d_scatter(df, 
                                       output_path='{output_dir}/event_day_vs_30d.html')
    ================================================================================
    """)


# Export all public functions
__all__ = [
    # Colors and config
    'COLORS', 'SOURCE_COLORS', 'SCORE_COLORS', 'CATEGORY_COLORS', 'CHART_COLORS', 'EVENT_COLORS',
    
    # Pattern 1: Correlation
    'plot_correlation_heatmap',
    
    # Pattern 2: Event Day vs 30-Day
    'plot_event_day_vs_30d_scatter',
    'plot_quadrant_analysis_bar',
    
    # Pattern 3: Volatility
    'plot_volatility_vs_returns_scatter',
    'plot_volatility_comparison_bar',
    
    # Pattern 4: Winner Ratio
    'plot_winner_ratio_vs_return_scatter',
    'plot_winner_ratio_boxplot',
    'plot_innovation_score_ranking',
    
    # Pattern 5: Event Type/Domain
    'plot_returns_by_event_type',
    'plot_returns_by_domain',
    
    # Pattern 6: Announcement vs Delivery
    'plot_reveal_vs_delivery_boxplot',
    'plot_paired_comparison',
    
    # Pattern 7: Innovation Scores
    'plot_innovation_scores_ranking_full',
    'plot_innovation_scores_by_company',
    
    # Combined Framework
    'plot_framework_sector_ranking',
    'plot_framework_top15_events',
    'plot_framework_score_vs_returns',
    
    # Out-of-Sample Validation
    'plot_out_of_sample_validation',
    
    # Cumulative Returns
    'plot_average_cumulative_return',
    'plot_individual_event_window',
    
    # Individual Event Windows Grid
    'plot_individual_event_windows_grid',
    
    # Unified Visualizations (matching notebook inline code styling)
    'plot_unified_event_day_vs_30d',
    'plot_unified_innovation_scores',
    'plot_unified_event_type_returns',
    'generate_all_unified_plots',
    
    # Utilities
    'save_all_plots_to_directory',
]
