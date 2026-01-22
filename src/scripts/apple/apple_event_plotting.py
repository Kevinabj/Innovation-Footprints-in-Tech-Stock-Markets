"""
Apple Event Plotting Module
============================

This module provides all Plotly plotting functions for the Apple event analysis.
All functions use a consistent dark theme and can be imported into Jupyter notebooks
to reduce code duplication.

Usage in notebook:
    from src.scripts.apple.apple_event_plotting import (
        plot_apple_cumulative_returns_grid,
        plot_apple_event_detailed,
        plot_apple_ai_boom,
        plot_apple_volume_analysis,
        plot_apple_extended_event_windows,
    )
"""

import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import numpy as np
import pandas as pd

# =============================================================================
# DARK THEME COLOR PALETTE (Same as NVIDIA for consistency)
# =============================================================================

COLORS = {
    'bg': '#050814',
    'panel': '#0d1024',
    'panel_alt': '#0f1530',
    'border': 'rgba(255, 255, 255, 0.08)',
    'accent': '#ffc46a',      # Golden yellow for main elements
    'muted': '#9fb0ff',       # Light blue
    'text': '#e8edff',        # White/light blue text
    'positive': '#4ade80',    # Green for positive returns
    'negative': '#f87171',    # Red for negative returns
    'event_line': '#ff6b6b', # Red for event day line
}

# Extended color palette for multiple events (same as NVIDIA)
CHART_COLORS = ['#ffc46a', '#9fb0ff', '#ff6b6b', '#4ecdc4', '#a29bfe', '#fd79a8', '#74b9ff', '#55efc4']


# =============================================================================
# PLOT 1: 2x4 Grid - Cumulative Returns per Event
# =============================================================================

def plot_apple_cumulative_returns_grid(event_windows: dict, apple_events: dict,
                                        output_path: str = None, show: bool = True) -> go.Figure:
    """
    Create 2x4 subplot grid showing cumulative returns for each Apple event.
    
    Parameters:
    -----------
    event_windows : dict
        Dictionary mapping event names to window DataFrames with 't' and 'Cumulative_Return_From_Event' columns
    apple_events : dict
        Dictionary mapping event names to event metadata (must have 'date' key)
    output_path : str, optional
        Path to save HTML file
    show : bool
        Whether to display the figure
        
    Returns:
    --------
    go.Figure
    """
    # Create 2x4 subplot grid with event name + date as titles
    subplot_titles = [f"{name}<br><span style='font-size:10px'>{apple_events[name]['date']}</span>" 
                      for name in event_windows.keys()]
    fig = make_subplots(
        rows=2, cols=4,
        subplot_titles=subplot_titles,
        horizontal_spacing=0.06,
        vertical_spacing=0.18,
    )

    # Dark theme colors
    colors = ['#ffc46a', '#9fb0ff', '#ff6b6b', '#4ecdc4', '#a29bfe', '#fd79a8', '#74b9ff', '#55efc4']

    for idx, (event_name, window_data) in enumerate(event_windows.items()):
        row = idx // 4 + 1
        col = idx % 4 + 1
        event_info = apple_events[event_name]
        
        t = window_data['t']
        y = window_data['Cumulative_Return_From_Event']
        
        # Main line
        fig.add_trace(
            go.Scatter(
                x=t, y=y,
                mode='lines',
                name=event_name,
                line=dict(color=colors[idx], width=2.5),
                showlegend=False,
                hovertemplate=f"<b>{event_name}</b><br>t=%{{x}}<br>Return=%{{y:.2f}}%<extra></extra>",
            ),
            row=row, col=col,
        )
        
        # Positive fill (teal/green)
        fig.add_trace(
            go.Scatter(
                x=t, y=y.clip(lower=0),
                fill='tozeroy',
                mode='none',
                fillcolor='rgba(78,205,196,0.3)',
                showlegend=False,
                hoverinfo='skip',
            ),
            row=row, col=col,
        )
        
        # Negative fill (red)
        fig.add_trace(
            go.Scatter(
                x=t, y=y.clip(upper=0),
                fill='tozeroy',
                mode='none',
                fillcolor='rgba(255,107,107,0.3)',
                showlegend=False,
                hoverinfo='skip',
            ),
            row=row, col=col,
        )
        
        # Event day vertical line
        fig.add_vline(x=0, line_width=1.5, line_dash='dash', line_color='#ff6b6b', row=row, col=col)
        
        # Calculate final 30-day return
        post_event = window_data[window_data['t'] > 0]
        if len(post_event) > 0:
            final_return = post_event['Cumulative_Return_From_Event'].iloc[-1]
        else:
            final_return = 0.0
        
        # Annotation: final return
        sign = '+' if final_return >= 0 else ''
        annotation_color = '#55efc4' if final_return >= 0 else '#ff6b6b'
        # Plotly uses 'x domain' for first subplot, 'x2 domain' for second, etc.
        xref = 'x domain' if idx == 0 else f'x{idx+1} domain'
        yref = 'y domain' if idx == 0 else f'y{idx+1} domain'
        fig.add_annotation(
            x=0.95, y=0.95,
            xref=xref, yref=yref,
            text=f"<b>{sign}{final_return:.1f}%</b>",
            showarrow=False,
            font=dict(size=13, color=annotation_color),
            bgcolor='rgba(13,16,36,0.9)',
            bordercolor=annotation_color,
            borderwidth=1,
            borderpad=3,
        )

    fig.update_layout(
        title=dict(
            text='Apple Innovation Events — Cumulative Return per Event (±30 Day Window)',
            font=dict(color='#e8edff', size=16),
        ),
        paper_bgcolor='#050814',
        plot_bgcolor='#0d1024',
        font=dict(color='#e8edff'),
        height=550,
        margin=dict(t=80),
    )

    # Update subplot titles color to white
    for annotation in fig.layout.annotations:
        annotation.font.color = 'white'
        annotation.font.size = 11

    fig.update_xaxes(
        title_text='t', 
        title_standoff=0, 
        tickfont=dict(size=9, color='#9fb0ff'),
        gridcolor='rgba(255,255,255,0.06)',
        zerolinecolor='rgba(255,255,255,0.1)',
    )
    fig.update_yaxes(
        title_text='%', 
        title_standoff=0, 
        tickfont=dict(size=9, color='#9fb0ff'),
        gridcolor='rgba(255,255,255,0.06)',
        zerolinecolor='rgba(255,255,255,0.1)',
    )

    if output_path:
        fig.write_html(output_path, include_plotlyjs='cdn')
        print(f"✓ Saved to {output_path}")
    
    if show:
        fig.show()
    
    return fig


# =============================================================================
# PLOT 2: Detailed Event Analysis (3 Stacked Plots)
# =============================================================================

def plot_apple_event_detailed(window_data: pd.DataFrame, event_name: str, 
                               event_info: dict, output_path: str = None, 
                               show: bool = True) -> go.Figure:
    """
    Create detailed 3-stacked subplot visualization for a single Apple event.
    Shows: Stock Price, Daily Returns, Cumulative Return.
    
    Parameters:
    -----------
    window_data : pd.DataFrame
        Event window DataFrame with 't', 'Close', 'Return', 'Cumulative_Return_From_Event' columns
    event_name : str
        Name of the event
    event_info : dict
        Event metadata dictionary with 'date' and 'description' keys
    output_path : str, optional
        Path to save HTML file
    show : bool
        Whether to display the figure
        
    Returns:
    --------
    go.Figure
    """
    # Create figure with 3 stacked subplots
    fig = make_subplots(
        rows=3, cols=1,
        subplot_titles=(
            'Stock Price Evolution',
            'Daily Returns (%)',
            'Cumulative Return from Event Day'
        ),
        vertical_spacing=0.08,
        row_heights=[0.33, 0.33, 0.34]
    )

    # =============================================================================
    # Subplot 1: Stock Price
    # =============================================================================
    fig.add_trace(
        go.Scatter(
            x=window_data['t'],
            y=window_data['Close'],
            mode='lines+markers',
            name='Stock Price',
            line=dict(color=COLORS['accent'], width=2),
            marker=dict(size=5, color=COLORS['accent']),
            hovertemplate='Day %{x}<br>Price: $%{y:.2f}<extra></extra>'
        ),
        row=1, col=1
    )

    # Add pre/post event shading for subplot 1
    fig.add_vrect(
        x0=window_data['t'].min(), x1=0,
        fillcolor='rgba(255, 196, 106, 0.1)', line_width=0,
        annotation_text="Pre-Event", annotation_position="top left",
        annotation=dict(font_color=COLORS['muted']),
        row=1, col=1
    )
    fig.add_vrect(
        x0=0, x1=window_data['t'].max(),
        fillcolor='rgba(74, 222, 128, 0.1)', line_width=0,
        annotation_text="Post-Event", annotation_position="top right",
        annotation=dict(font_color=COLORS['muted']),
        row=1, col=1
    )

    # Event day line for subplot 1
    fig.add_vline(x=0, line_dash="dash", line_color=COLORS['event_line'], line_width=2, row=1, col=1)

    # =============================================================================
    # Subplot 2: Daily Returns (Bar Chart)
    # =============================================================================
    bar_colors = [COLORS['positive'] if x > 0 else COLORS['negative'] for x in window_data['Return']]

    fig.add_trace(
        go.Bar(
            x=window_data['t'],
            y=window_data['Return'],
            name='Daily Return',
            marker_color=bar_colors,
            opacity=0.8,
            hovertemplate='Day %{x}<br>Return: %{y:.2f}%<extra></extra>'
        ),
        row=2, col=1
    )

    # Event day line and zero line for subplot 2
    fig.add_vline(x=0, line_dash="dash", line_color=COLORS['event_line'], line_width=2, row=2, col=1)
    fig.add_hline(y=0, line_color=COLORS['muted'], line_width=1, opacity=0.5, row=2, col=1)

    # =============================================================================
    # Subplot 3: Cumulative Return from Event Day
    # =============================================================================
    fig.add_trace(
        go.Scatter(
            x=window_data['t'],
            y=window_data['Cumulative_Return_From_Event'],
            mode='lines+markers',
            name='Cumulative Return',
            line=dict(color=COLORS['muted'], width=3),
            marker=dict(size=5, color=COLORS['muted']),
            fill='tozeroy',
            fillcolor='rgba(159, 176, 255, 0.2)',
            hovertemplate='Day %{x}<br>Cumulative Return: %{y:.2f}%<extra></extra>'
        ),
        row=3, col=1
    )

    # Event day line and zero line for subplot 3
    fig.add_vline(x=0, line_dash="dash", line_color=COLORS['event_line'], line_width=2, row=3, col=1)
    fig.add_hline(y=0, line_color=COLORS['text'], line_width=1, opacity=0.3, row=3, col=1)

    # =============================================================================
    # Layout Configuration - Dark Theme
    # =============================================================================
    fig.update_layout(
        title=dict(
            text=f"<b>{event_name}</b> ({event_info['date']})<br><span style='font-size:12px;color:{COLORS['muted']}'>{event_info['description'][:80]}...</span>",
            font=dict(size=18, color=COLORS['text']),
            x=0.5,
            xanchor='center'
        ),
        height=900,
        showlegend=False,
        paper_bgcolor=COLORS['bg'],
        plot_bgcolor=COLORS['panel'],
        font=dict(color=COLORS['text'], family="Source Sans 3, Helvetica Neue, Arial, sans-serif"),
        margin=dict(t=100, b=60, l=80, r=40),
    )

    # Update all axes with dark theme styling
    fig.update_xaxes(
        gridcolor=COLORS['border'],
        linecolor=COLORS['border'],
        tickfont=dict(color=COLORS['text']),
        title_font=dict(color=COLORS['text']),
        zeroline=False
    )

    fig.update_yaxes(
        gridcolor=COLORS['border'],
        linecolor=COLORS['border'],
        tickfont=dict(color=COLORS['text']),
        title_font=dict(color=COLORS['text']),
        zeroline=False
    )

    # Specific axis labels
    fig.update_yaxes(title_text="Close Price ($)", row=1, col=1)
    fig.update_yaxes(title_text="Return (%)", row=2, col=1)
    fig.update_yaxes(title_text="Cumulative Return (%)", row=3, col=1)
    fig.update_xaxes(title_text="Days Relative to Event (t=0 is Event Day)", row=3, col=1)

    # Update subplot title colors
    for annotation in fig.layout.annotations:
        annotation.font.color = COLORS['text']
        annotation.font.size = 14

    # Add 30-day return annotation
    if len(window_data[window_data['t'] > 0]) > 0:
        final_cum_return = window_data[window_data['t'] > 0]['Cumulative_Return_From_Event'].iloc[-1]
        fig.add_annotation(
            text=f"<b>30-Day Cumulative Return: {final_cum_return:+.2f}%</b>",
            xref="paper", yref="paper",
            x=0.98, y=0.02,
            showarrow=False,
            font=dict(size=12, color=COLORS['accent']),
            bgcolor=COLORS['panel_alt'],
            bordercolor=COLORS['border'],
            borderwidth=1,
            borderpad=6
        )

    if output_path:
        fig.write_html(output_path, include_plotlyjs='cdn')
        print(f"\n✓ Plotly visualization complete for {event_name} (Dark Theme)")
        print(f"✓ Saved: {output_path}")
    
    if show:
        fig.show()
    
    return fig


# =============================================================================
# PLOT 3: Apple AI Boom Impact
# =============================================================================

def plot_apple_ai_boom(aapl_data: pd.DataFrame, apple_events: dict, 
                        ai_era_start: str = '2022-01-01', output_path: str = None,
                        show: bool = True) -> go.Figure:
    """
    Create visualization showing Apple's AI boom impact from a specified start date.
    
    Parameters:
    -----------
    aapl_data : pd.DataFrame
        Full Apple stock data with 'Date', 'Close' columns
    apple_events : dict
        Dictionary mapping event names to event metadata (must have 'date' key)
    ai_era_start : str
        Start date for AI era analysis (default: '2022-01-01')
    output_path : str, optional
        Path to save HTML file
    show : bool
        Whether to display the figure
        
    Returns:
    --------
    go.Figure
    """
    # Filter data for AI era
    ai_boom_data = aapl_data[aapl_data['Date'] >= ai_era_start].copy()
    ai_boom_data['Cumulative_Return'] = ((ai_boom_data['Close'] / ai_boom_data['Close'].iloc[0]) - 1) * 100

    # Create figure with 2 stacked subplots
    fig = make_subplots(
        rows=2, cols=1,
        subplot_titles=(
            'Apple Stock Price During AI Era (2022-Present)',
            'Apple Cumulative Return Since Jan 2022'
        ),
        vertical_spacing=0.12,
        row_heights=[0.5, 0.5]
    )

    # =============================================================================
    # Subplot 1: Stock Price
    # =============================================================================
    fig.add_trace(
        go.Scatter(
            x=ai_boom_data['Date'],
            y=ai_boom_data['Close'],
            mode='lines',
            name='AAPL Close',
            line=dict(color=COLORS['accent'], width=2),
            hovertemplate='%{x|%Y-%m-%d}<br>Price: $%{y:.2f}<extra></extra>'
        ),
        row=1, col=1
    )

    # Add event markers for AI-era events
    event_colors_plotly = {
        'M1 Chip Announcement': '#AF52DE',
        'Vision Pro Announcement': '#FF9500'
    }
    for event_name, event_info in apple_events.items():
        event_date = pd.to_datetime(event_info['date'])
        if event_date >= pd.to_datetime(ai_era_start):
            color = event_colors_plotly.get(event_name, COLORS['muted'])
            fig.add_vline(x=event_date, line_dash="dash", line_color=color, line_width=2, row=1, col=1)
            fig.add_annotation(
                x=event_date, y=1.02, yref="paper",
                text=event_name, showarrow=False,
                font=dict(size=9, color=color),
                textangle=-45, xanchor="left"
            )

    # =============================================================================
    # Subplot 2: Cumulative Return
    # =============================================================================
    fig.add_trace(
        go.Scatter(
            x=ai_boom_data['Date'],
            y=ai_boom_data['Cumulative_Return'],
            mode='lines',
            name='Cumulative Return',
            line=dict(color=COLORS['muted'], width=2),
            fill='tozeroy',
            fillcolor='rgba(159, 176, 255, 0.2)',
            hovertemplate='%{x|%Y-%m-%d}<br>Return: %{y:.1f}%<extra></extra>'
        ),
        row=2, col=1
    )

    # Add event markers for subplot 2
    for event_name, event_info in apple_events.items():
        event_date = pd.to_datetime(event_info['date'])
        if event_date >= pd.to_datetime(ai_era_start):
            color = event_colors_plotly.get(event_name, COLORS['muted'])
            fig.add_vline(x=event_date, line_dash="dash", line_color=color, line_width=2, row=2, col=1)

    # Zero line for cumulative return
    fig.add_hline(y=0, line_color=COLORS['text'], line_width=1, opacity=0.3, row=2, col=1)

    # =============================================================================
    # Layout Configuration - Dark Theme
    # =============================================================================
    total_return = ai_boom_data['Cumulative_Return'].iloc[-1]

    fig.update_layout(
        title=dict(
            text=f"<b>Apple AI Boom Era Analysis</b><br><span style='font-size:12px;color:{COLORS['muted']}'>Stock performance from January 2022 to present</span>",
            font=dict(size=18, color=COLORS['text']),
            x=0.5,
            xanchor='center'
        ),
        height=700,
        showlegend=False,
        paper_bgcolor=COLORS['bg'],
        plot_bgcolor=COLORS['panel'],
        font=dict(color=COLORS['text'], family="Source Sans 3, Helvetica Neue, Arial, sans-serif"),
        margin=dict(t=120, b=60, l=80, r=40),
    )

    # Update axes
    fig.update_xaxes(
        gridcolor=COLORS['border'],
        linecolor=COLORS['border'],
        tickfont=dict(color=COLORS['text']),
        title_font=dict(color=COLORS['text']),
        zeroline=False
    )

    fig.update_yaxes(
        gridcolor=COLORS['border'],
        linecolor=COLORS['border'],
        tickfont=dict(color=COLORS['text']),
        title_font=dict(color=COLORS['text']),
        zeroline=False
    )

    fig.update_yaxes(title_text="Close Price ($)", row=1, col=1)
    fig.update_yaxes(title_text="Cumulative Return (%)", row=2, col=1)
    fig.update_xaxes(title_text="Date", row=2, col=1)

    # Update subplot title colors
    for annotation in fig.layout.annotations:
        if hasattr(annotation, 'font'):
            annotation.font.color = COLORS['text']
            annotation.font.size = 14

    # Add total return annotation
    fig.add_annotation(
        text=f"<b>Total Return: {total_return:+.1f}%</b>",
        xref="paper", yref="paper",
        x=0.98, y=0.02,
        showarrow=False,
        font=dict(size=14, color=COLORS['accent']),
        bgcolor=COLORS['panel_alt'],
        bordercolor=COLORS['border'],
        borderwidth=1,
        borderpad=8
    )

    if output_path:
        fig.write_html(output_path, include_plotlyjs='cdn')
        print(f"\n✓ Plotly AI Boom visualization complete for Apple (Dark Theme)")
        print(f"✓ Saved: {output_path}")
    
    if show:
        fig.show()
    
    return fig


# =============================================================================
# PLOT 4: Extended Event Window Analysis (±90 Days)
# =============================================================================

def plot_apple_extended_event_windows(extended_event_windows: dict, apple_events: dict,
                                      window_days: int = 90, output_path: str = None,
                                      show: bool = True) -> go.Figure:
    """
    Create 2x4 subplot grid showing cumulative returns for extended event windows (±90 days).
    
    Parameters:
    -----------
    extended_event_windows : dict
        Dictionary mapping event names to window DataFrames with 't' and 'Cumulative_Return_From_Event' columns
    apple_events : dict
        Dictionary mapping event names to event metadata (must have 'date' and 'domain' keys)
    window_days : int
        Number of days in the extended window (default: 90)
    output_path : str, optional
        Path to save HTML file
    show : bool
        Whether to display the figure
        
    Returns:
    --------
    go.Figure
    """
    # Create 2x4 subplot grid with event name + date + domain as titles
    subplot_titles = [f"{name}<br><span style='font-size:9px'>{apple_events[name]['date']} - {apple_events[name]['domain']}</span>" 
                      for name in extended_event_windows.keys()]
    fig = make_subplots(
        rows=2, cols=4,
        subplot_titles=subplot_titles,
        horizontal_spacing=0.06,
        vertical_spacing=0.18,
    )

    # Dark theme colors (same as other plots)
    colors = ['#ffc46a', '#9fb0ff', '#ff6b6b', '#4ecdc4', '#a29bfe', '#fd79a8', '#74b9ff', '#55efc4']

    for idx, (event_name, window_data) in enumerate(extended_event_windows.items()):
        row = idx // 4 + 1
        col = idx % 4 + 1
        event_info = apple_events[event_name]
        
        t = window_data['t']
        y = window_data['Cumulative_Return_From_Event']
        
        # Main line
        fig.add_trace(
            go.Scatter(
                x=t, y=y,
                mode='lines',
                name=event_name,
                line=dict(color=colors[idx], width=2.5),
                showlegend=False,
                hovertemplate=f"<b>{event_name}</b><br>t=%{{x}}<br>Return=%{{y:.2f}}%<extra></extra>",
            ),
            row=row, col=col,
        )
        
        # Positive fill (teal/green)
        fig.add_trace(
            go.Scatter(
                x=t, y=y.clip(lower=0),
                fill='tozeroy',
                mode='none',
                fillcolor='rgba(78,205,196,0.3)',
                showlegend=False,
                hoverinfo='skip',
            ),
            row=row, col=col,
        )
        
        # Negative fill (red)
        fig.add_trace(
            go.Scatter(
                x=t, y=y.clip(upper=0),
                fill='tozeroy',
                mode='none',
                fillcolor='rgba(255,107,107,0.3)',
                showlegend=False,
                hoverinfo='skip',
            ),
            row=row, col=col,
        )
        
        # Event day vertical line
        fig.add_vline(x=0, line_width=1.5, line_dash='dash', line_color='#ff6b6b', row=row, col=col)
        
        # Zero line
        fig.add_hline(y=0, line_width=1, line_dash='dot', line_color='rgba(255,255,255,0.3)', row=row, col=col)
        
        # Pre-event shading
        fig.add_vrect(
            x0=window_data['t'].min(), x1=0,
            fillcolor='rgba(255, 196, 106, 0.08)', line_width=0,
            row=row, col=col
        )
        
        # Post-event shading
        fig.add_vrect(
            x0=0, x1=window_data['t'].max(),
            fillcolor='rgba(74, 222, 128, 0.08)', line_width=0,
            row=row, col=col
        )
        
        # Calculate final return
        post_event = window_data[window_data['t'] > 0]
        if len(post_event) > 0:
            final_return = post_event['Cumulative_Return_From_Event'].iloc[-1]
        else:
            final_return = 0.0
        
        # Annotation: final return
        sign = '+' if final_return >= 0 else ''
        annotation_color = '#55efc4' if final_return >= 0 else '#ff6b6b'
        # Plotly uses 'x domain' for first subplot, 'x2 domain' for second, etc.
        xref = 'x domain' if idx == 0 else f'x{idx+1} domain'
        yref = 'y domain' if idx == 0 else f'y{idx+1} domain'
        fig.add_annotation(
            x=0.95, y=0.05,
            xref=xref, yref=yref,
            text=f"<b>{window_days}-Day Return: {sign}{final_return:.1f}%</b>",
            showarrow=False,
            font=dict(size=11, color=annotation_color),
            bgcolor='rgba(13,16,36,0.9)',
            bordercolor=annotation_color,
            borderwidth=1,
            borderpad=3,
        )

    fig.update_layout(
        title=dict(
            text=f'Apple Innovation Events: Extended Stock Performance Analysis<br><span style="font-size:12px">±{window_days} Trading Days Event Windows</span>',
            font=dict(color='#e8edff', size=16),
        ),
        paper_bgcolor='#050814',
        plot_bgcolor='#0d1024',
        font=dict(color='#e8edff'),
        height=600,
        margin=dict(t=100, b=60, l=60, r=40),
    )

    # Update subplot titles color to white
    for annotation in fig.layout.annotations:
        if hasattr(annotation, 'font'):
            annotation.font.color = 'white'
            annotation.font.size = 10

    fig.update_xaxes(
        title_text='Days Relative to Event (t)', 
        title_standoff=5, 
        tickfont=dict(size=9, color='#9fb0ff'),
        gridcolor='rgba(255,255,255,0.06)',
        zerolinecolor='rgba(255,255,255,0.1)',
    )
    fig.update_yaxes(
        title_text='Cumulative Return (%)', 
        title_standoff=5, 
        tickfont=dict(size=9, color='#9fb0ff'),
        gridcolor='rgba(255,255,255,0.06)',
        zerolinecolor='rgba(255,255,255,0.1)',
    )

    if output_path:
        fig.write_html(output_path, include_plotlyjs='cdn')
        print(f"✓ Saved extended window visualization to {output_path}")
    
    if show:
        fig.show()
    
    return fig


# =============================================================================
# PLOT 5: Volume Analysis Around Events
# =============================================================================

def plot_apple_volume_analysis(event_windows: dict, apple_events: dict,
                                output_path: str = None, show: bool = True) -> go.Figure:
    """
    Create 2x4 subplot grid showing normalized trading volume for each Apple event.
    Volume is normalized to event day = 100.
    
    Parameters:
    -----------
    event_windows : dict
        Dictionary mapping event names to window DataFrames with 't', 'Volume', 'Normalized_Volume' columns
    apple_events : dict
        Dictionary mapping event names to event metadata (must have 'date' key)
    output_path : str, optional
        Path to save HTML file
    show : bool
        Whether to display the figure
        
    Returns:
    --------
    go.Figure
    """
    # Create 2x4 subplot grid with event name + date as titles
    subplot_titles = [f"{name}<br><span style='font-size:10px'>{apple_events[name]['date']}</span>" 
                      for name in event_windows.keys()]
    fig = make_subplots(
        rows=2, cols=4,
        subplot_titles=subplot_titles,
        horizontal_spacing=0.06,
        vertical_spacing=0.18,
    )

    # Dark theme colors (same as other plots)
    colors = ['#ffc46a', '#9fb0ff', '#ff6b6b', '#4ecdc4', '#a29bfe', '#fd79a8', '#74b9ff', '#55efc4']

    for idx, (event_name, window_data) in enumerate(event_windows.items()):
        row = idx // 4 + 1
        col = idx % 4 + 1
        event_info = apple_events[event_name]
        
        t = window_data['t']
        normalized_vol = window_data['Normalized_Volume']
        
        # Bar chart for normalized volume
        fig.add_trace(
            go.Bar(
                x=t,
                y=normalized_vol,
                name=event_name,
                marker=dict(
                    color=colors[idx],
                    opacity=0.7,
                    line=dict(color='rgba(0,0,0,0.3)', width=0.5)
                ),
                showlegend=False,
                hovertemplate=f"<b>{event_name}</b><br>Day %{{x}}<br>Volume: %{{y:.1f}}%<extra></extra>",
            ),
            row=row, col=col,
        )
        
        # Event day vertical line
        fig.add_vline(x=0, line_width=1.5, line_dash='dash', line_color='#ff6b6b', row=row, col=col)
        
        # Event day volume baseline (100%)
        fig.add_hline(y=100, line_width=1, line_dash='dot', line_color='rgba(255,255,255,0.5)', row=row, col=col)
        
        # Pre-event shading
        fig.add_vrect(
            x0=window_data['t'].min(), x1=0,
            fillcolor='rgba(255, 196, 106, 0.05)', line_width=0,
            row=row, col=col
        )
        
        # Post-event shading
        fig.add_vrect(
            x0=0, x1=window_data['t'].max(),
            fillcolor='rgba(74, 222, 128, 0.05)', line_width=0,
            row=row, col=col
        )
        
        # Calculate volume change percentage
        pre_vol = window_data[window_data['t'] < 0]['Volume'].mean()
        post_vol = window_data[window_data['t'] > 0]['Volume'].mean()
        vol_change = ((post_vol / pre_vol) - 1) * 100
        
        # Annotation: volume change
        annotation_color = '#55efc4' if vol_change >= 0 else '#ff6b6b'
        xref = 'x domain' if idx == 0 else f'x{idx+1} domain'
        yref = 'y domain' if idx == 0 else f'y{idx+1} domain'
        fig.add_annotation(
            x=0.95, y=0.95,
            xref=xref, yref=yref,
            text=f"<b>Vol Change: {vol_change:+.1f}%</b>",
            showarrow=False,
            font=dict(size=10, color=annotation_color),
            bgcolor='rgba(13,16,36,0.9)',
            bordercolor=annotation_color,
            borderwidth=1,
            borderpad=3,
        )

    fig.update_layout(
        title=dict(
            text='Apple Events: Trading Volume Analysis<br><span style="font-size:12px">(Normalized to Event Day = 100)</span>',
            font=dict(color='#e8edff', size=16),
        ),
        paper_bgcolor='#050814',
        plot_bgcolor='#0d1024',
        font=dict(color='#e8edff'),
        height=600,
        margin=dict(t=100, b=60, l=60, r=40),
    )

    # Update subplot titles color to white
    for annotation in fig.layout.annotations:
        if hasattr(annotation, 'font'):
            annotation.font.color = 'white'
            annotation.font.size = 10

    fig.update_xaxes(
        title_text='Days Relative to Event', 
        title_standoff=5, 
        tickfont=dict(size=9, color='#9fb0ff'),
        gridcolor='rgba(255,255,255,0.06)',
        zerolinecolor='rgba(255,255,255,0.1)',
    )
    fig.update_yaxes(
        title_text='Normalized Volume (%)', 
        title_standoff=5, 
        tickfont=dict(size=9, color='#9fb0ff'),
        gridcolor='rgba(255,255,255,0.06)',
        zerolinecolor='rgba(255,255,255,0.1)',
    )

    if output_path:
        fig.write_html(output_path, include_plotlyjs='cdn')
        print(f"✓ Saved volume analysis visualization to {output_path}")
    
    if show:
        fig.show()
    
    return fig


# =============================================================================
# PLOT 6: Cumulative Returns Comparison (Line Chart)
# =============================================================================

def plot_apple_cumulative_returns_comparison(cumulative_long_df: pd.DataFrame,
                                              output_path: str = None,
                                              show: bool = True) -> go.Figure:
    """
    Create line chart comparing cumulative returns across all Apple events.
    
    Parameters:
    -----------
    cumulative_long_df : pd.DataFrame
        Long-format DataFrame with 'Day_Relative', 'Cumulative_Return_Pct', 'Event' columns
    output_path : str, optional
        Path to save HTML file
    show : bool
        Whether to display the figure
        
    Returns:
    --------
    go.Figure
    """
    # Import unified color palette
    import sys
    import os
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))
    try:
        from utils.plot_colors import (
            COLORS as DARK_COLORS, DARK_BG, DARK_PANEL, DARK_TEXT, DARK_MUTED,
            DARK_GRID, DARK_ZEROLINE
        )
    except ImportError:
        # Fallback to local colors
        DARK_COLORS = CHART_COLORS
        DARK_BG = COLORS['bg']
        DARK_PANEL = COLORS['panel']
        DARK_TEXT = COLORS['text']
        DARK_MUTED = COLORS['muted']
        DARK_GRID = COLORS['border']
        DARK_ZEROLINE = 'rgba(255,255,255,0.15)'

    fig = px.line(
        cumulative_long_df, 
        x='Day_Relative', 
        y='Cumulative_Return_Pct',
        color='Event',
        title='Apple Stock: Cumulative Returns Around Major Events<br><sup>30 days before and after each event (Event Day = 0)</sup>',
        labels={
            'Day_Relative': 'Days Relative to Event',
            'Cumulative_Return_Pct': 'Cumulative Return (%)',
            'Event': 'Event'
        },
        color_discrete_sequence=DARK_COLORS
    )
    fig.add_vline(x=0, line_dash="dash", line_color="#ff6b6b", annotation_text="Event Day", annotation_font_color=DARK_TEXT)
    fig.add_hline(y=0, line_dash="dot", line_color="rgba(255,255,255,0.3)")
    fig.update_layout(
        paper_bgcolor=DARK_BG,
        plot_bgcolor=DARK_PANEL,
        font=dict(color=DARK_TEXT),
        hovermode='x unified',
        legend=dict(
            orientation='h', yanchor='bottom', y=1.02, xanchor='right', x=1,
            bgcolor='rgba(13,16,36,0.8)', bordercolor='rgba(255,255,255,0.08)', borderwidth=1
        ),
        title_font=dict(color=DARK_TEXT),
    )
    
    if output_path:
        fig.write_html(output_path, include_plotlyjs='cdn')
        print(f"   ✓ Saved: {output_path}")
    
    if show:
        fig.show()
    
    return fig


# =============================================================================
# PLOT 7: Event Day Returns Bar Chart
# =============================================================================

def plot_apple_event_day_returns(event_summary_df: pd.DataFrame,
                                  output_path: str = None,
                                  show: bool = True) -> go.Figure:
    """
    Create horizontal bar chart showing event day returns.
    
    Parameters:
    -----------
    event_summary_df : pd.DataFrame
        DataFrame with 'Event' and 'Event_Day_Return_Pct' columns
    output_path : str, optional
        Path to save HTML file
    show : bool
        Whether to display the figure
        
    Returns:
    --------
    go.Figure
    """
    import sys
    import os
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))
    try:
        from utils.plot_colors import DARK_BG, DARK_PANEL, DARK_TEXT
    except ImportError:
        DARK_BG = COLORS['bg']
        DARK_PANEL = COLORS['panel']
        DARK_TEXT = COLORS['text']

    fig = px.bar(
        event_summary_df.sort_values('Event_Day_Return_Pct', ascending=True),
        x='Event_Day_Return_Pct',
        y='Event',
        color='Event_Day_Return_Pct',
        color_continuous_scale=['#ff6b6b', '#ffc46a', '#55efc4'],
        title='Apple Stock: Event Day Returns<br><sup>Percentage change on the day of each event</sup>',
        labels={'Event_Day_Return_Pct': 'Return (%)', 'Event': ''},
        orientation='h'
    )
    fig.update_layout(
        paper_bgcolor=DARK_BG,
        plot_bgcolor=DARK_PANEL,
        font=dict(color=DARK_TEXT),
        showlegend=False, 
        coloraxis_showscale=False, 
        title_font=dict(color=DARK_TEXT)
    )
    
    if output_path:
        fig.write_html(output_path, include_plotlyjs='cdn')
        print(f"   ✓ Saved: {output_path}")
    
    if show:
        fig.show()
    
    return fig


# =============================================================================
# PLOT 8: Long-term Price with Event Markers
# =============================================================================

def plot_apple_price_history_events(aapl_plot: pd.DataFrame, apple_events: dict,
                                     output_path: str = None,
                                     show: bool = True) -> go.Figure:
    """
    Create line chart showing Apple long-term price history with event markers.
    
    Parameters:
    -----------
    aapl_plot : pd.DataFrame
        DataFrame with 'Date', 'Close', 'Event' columns
    apple_events : dict
        Dictionary mapping event names to event metadata
    output_path : str, optional
        Path to save HTML file
    show : bool
        Whether to display the figure
        
    Returns:
    --------
    go.Figure
    """
    import sys
    import os
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))
    try:
        from utils.plot_colors import DARK_BG, DARK_PANEL, DARK_TEXT, DARK_MUTED
    except ImportError:
        DARK_BG = COLORS['bg']
        DARK_PANEL = COLORS['panel']
        DARK_TEXT = COLORS['text']
        DARK_MUTED = COLORS['muted']

    fig = go.Figure()
    
    # Add price line
    fig.add_trace(go.Scatter(
        x=aapl_plot['Date'],
        y=aapl_plot['Close'],
        mode='lines',
        name='AAPL Close Price',
        line=dict(color='#74b9ff', width=1.5)
    ))
    
    # Add event markers
    events_df = aapl_plot.dropna(subset=["Event"])
    fig.add_trace(go.Scatter(
        x=events_df['Date'],
        y=events_df['Close'],
        mode='markers+text',
        name='Events',
        marker=dict(size=12, color='#ffc46a', symbol='star'),
        text=events_df['Event'],
        textposition='top center',
        textfont=dict(size=9, color=DARK_TEXT)
    ))
    
    fig.update_layout(
        paper_bgcolor=DARK_BG,
        plot_bgcolor=DARK_PANEL,
        font=dict(color=DARK_TEXT),
        title=dict(text='Apple Stock Price History with Major Events<br><sup>1980 to Present</sup>', font=dict(color=DARK_TEXT)),
        xaxis_title='Date',
        yaxis_title='Close Price ($)',
        hovermode='x unified',
        showlegend=True,
        legend=dict(bgcolor='rgba(13,16,36,0.8)', bordercolor='rgba(255,255,255,0.08)', borderwidth=1)
    )
    
    if output_path:
        fig.write_html(output_path, include_plotlyjs='cdn')
        print(f"   ✓ Saved: {output_path}")
    
    if show:
        fig.show()
    
    return fig


# =============================================================================
# PLOT 9: Volatility Comparison (Grouped Bar)
# =============================================================================

def plot_apple_volatility_comparison(volatility_df: pd.DataFrame,
                                      output_path: str = None,
                                      show: bool = True) -> go.Figure:
    """
    Create grouped bar chart comparing pre-event vs post-event volatility.
    
    Parameters:
    -----------
    volatility_df : pd.DataFrame
        DataFrame with 'Event', 'Period', 'Volatility_Pct' columns
    output_path : str, optional
        Path to save HTML file
    show : bool
        Whether to display the figure
        
    Returns:
    --------
    go.Figure
    """
    import sys
    import os
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))
    try:
        from utils.plot_colors import DARK_BG, DARK_PANEL, DARK_TEXT
    except ImportError:
        DARK_BG = COLORS['bg']
        DARK_PANEL = COLORS['panel']
        DARK_TEXT = COLORS['text']

    fig = px.bar(
        volatility_df,
        x='Event',
        y='Volatility_Pct',
        color='Period',
        barmode='group',
        title='Apple Stock: Volatility Before vs After Events<br><sup>Standard deviation of daily returns</sup>',
        labels={'Volatility_Pct': 'Volatility (%)', 'Event': ''},
        color_discrete_map={'Pre-Event (30 days)': '#9fb0ff', 'Post-Event (30 days)': '#ff6b6b'}
    )
    fig.update_layout(
        paper_bgcolor=DARK_BG,
        plot_bgcolor=DARK_PANEL,
        font=dict(color=DARK_TEXT),
        xaxis_tickangle=-45, 
        title_font=dict(color=DARK_TEXT),
        legend=dict(bgcolor='rgba(13,16,36,0.8)', bordercolor='rgba(255,255,255,0.08)', borderwidth=1)
    )
    
    if output_path:
        fig.write_html(output_path, include_plotlyjs='cdn')
        print(f"   ✓ Saved: {output_path}")
    
    if show:
        fig.show()
    
    return fig


# =============================================================================
# PLOT 10: 30-Day Cumulative Return Comparison
# =============================================================================

def plot_apple_30day_cumulative_returns(event_summary_df: pd.DataFrame,
                                          output_path: str = None,
                                          show: bool = True) -> go.Figure:
    """
    Create horizontal bar chart showing 30-day cumulative returns by event.
    
    Parameters:
    -----------
    event_summary_df : pd.DataFrame
        DataFrame with 'Event', 'Cumulative_Return_30d_Pct', 'Domain' columns
    output_path : str, optional
        Path to save HTML file
    show : bool
        Whether to display the figure
        
    Returns:
    --------
    go.Figure
    """
    import sys
    import os
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))
    try:
        from utils.plot_colors import DARK_COLORS, DARK_BG, DARK_PANEL, DARK_TEXT
    except ImportError:
        DARK_COLORS = CHART_COLORS
        DARK_BG = COLORS['bg']
        DARK_PANEL = COLORS['panel']
        DARK_TEXT = COLORS['text']

    fig = px.bar(
        event_summary_df.sort_values('Cumulative_Return_30d_Pct', ascending=True),
        x='Cumulative_Return_30d_Pct',
        y='Event',
        color='Domain',
        title='Apple Stock: 30-Day Post-Event Cumulative Returns<br><sup>Total return in 30 trading days after each event</sup>',
        labels={'Cumulative_Return_30d_Pct': 'Cumulative Return (%)', 'Event': ''},
        orientation='h',
        color_discrete_sequence=DARK_COLORS
    )
    fig.update_layout(
        paper_bgcolor=DARK_BG,
        plot_bgcolor=DARK_PANEL,
        font=dict(color=DARK_TEXT),
        title_font=dict(color=DARK_TEXT),
        legend=dict(bgcolor='rgba(13,16,36,0.8)', bordercolor='rgba(255,255,255,0.08)', borderwidth=1)
    )
    
    if output_path:
        fig.write_html(output_path, include_plotlyjs='cdn')
        print(f"   ✓ Saved: {output_path}")
    
    if show:
        fig.show()
    
    return fig


# Export all public functions
__all__ = [
    'COLORS',
    'CHART_COLORS',
    'plot_apple_cumulative_returns_grid',
    'plot_apple_event_detailed',
    'plot_apple_ai_boom',
    'plot_apple_extended_event_windows',
    'plot_apple_volume_analysis',
    'plot_apple_cumulative_returns_comparison',
    'plot_apple_event_day_returns',
    'plot_apple_price_history_events',
    'plot_apple_volatility_comparison',
    'plot_apple_30day_cumulative_returns',
    'plot_event_cumret',
]

import numpy as np
import plotly.graph_objects as go

def plot_event_cumret(
    window_data,
    event_name: str,
    event_info: dict | None = None,
    annotate_days=(30, 90),
    output_path: str | None = None,
    show: bool = True,
):
    # ---- helpers ----
    def closest_point(t_target: float):
        i = (window_data["t"] - t_target).abs().idxmin()
        return float(window_data.loc[i, "t"]), float(window_data.loc[i, "Cumulative_Return_From_Event"])

    t = window_data["t"]
    y = window_data["Cumulative_Return_From_Event"]

    date_txt = f" — {event_info.get('date','')}" if isinstance(event_info, dict) else ""
    title = f"{event_name}{date_txt}<br><span style='font-size:12px'>Cumulative return around event</span>"

    fig = go.Figure()

    # main line
    fig.add_trace(go.Scatter(
        x=t, y=y, mode="lines",
        line=dict(color="#5df0ff", width=2.8),
        hovertemplate=f"<b>{event_name}</b><br>t=%{{x}}<br>CAR=%{{y:.2f}}%<extra></extra>",
        showlegend=False,
    ))

    # positive fill
    fig.add_trace(go.Scatter(
        x=t, y=np.clip(y, 0, None),
        fill="tozeroy", mode="none",
        fillcolor="rgba(78,205,196,0.25)",
        hoverinfo="skip", showlegend=False,
    ))

    # negative fill
    fig.add_trace(go.Scatter(
        x=t, y=np.clip(y, None, 0),
        fill="tozeroy", mode="none",
        fillcolor="rgba(255,107,107,0.25)",
        hoverinfo="skip", showlegend=False,
    ))

    # reference lines
    fig.add_vline(x=0, line_width=1.5, line_dash="dash", line_color="rgba(255,255,255,0.7)")
    fig.add_hline(y=0, line_width=1, line_dash="dot", line_color="rgba(255,255,255,0.25)")

    # annotations (robust: closest t)
    for d in annotate_days:
        xd, yd = closest_point(d)
        fig.add_annotation(
            x=xd, y=yd,
            text=f"{int(d)}d: {yd:+.1f}%",
            showarrow=True, arrowhead=2,
            font=dict(size=12, color="#e8edff"),
            bgcolor="rgba(13,16,36,0.85)",
            bordercolor="rgba(255,255,255,0.25)",
            borderwidth=1,
            borderpad=4,
        )

    # layout (same aesthetic as your grid)
    fig.update_layout(
        title=dict(text=title, x=0.5, font=dict(size=16, color="#e8edff")),
        paper_bgcolor="#050814",
        plot_bgcolor="#0d1024",
        font=dict(color="#e8edff"),
        hovermode="x unified",
        height=480,
        margin=dict(t=80, l=60, r=30, b=50),
        showlegend=False,
    )
    fig.update_xaxes(
        title_text="t (trading days relative to event)",
        gridcolor="rgba(255,255,255,0.06)",
        zerolinecolor="rgba(255,255,255,0.12)",
    )
    fig.update_yaxes(
        title_text="Cumulative return (%)",
        ticksuffix="%",
        gridcolor="rgba(255,255,255,0.06)",
        zerolinecolor="rgba(255,255,255,0.12)",
    )

    if output_path:
        fig.write_html(output_path, include_plotlyjs="cdn")

    return fig
