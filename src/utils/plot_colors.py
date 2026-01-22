"""
Unified Color Palette and Plotly Styling for Data Story Visualizations
=======================================================================

This module provides consistent colors, themes, and helper functions for creating
Plotly visualizations across all analysis notebooks.

Color Palette: Dark theme optimized for web and presentation
"""

import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import numpy as np

# =============================================================================
# DARK THEME COLOR PALETTE
# =============================================================================

# Background colors
DARK_BG = '#050814'           # Main background (darkest)
DARK_PANEL = '#0d1024'        # Panel/plot background
DARK_CARD = '#141832'         # Card/container background

# Text colors
DARK_TEXT = '#e8edff'         # Primary text (light)
DARK_MUTED = '#9fb0ff'        # Muted/secondary text
DARK_SUBTLE = '#6b7db3'       # Subtle text/labels

# Grid and lines
DARK_GRID = 'rgba(255,255,255,0.08)'      # Grid lines
DARK_ZEROLINE = 'rgba(255,255,255,0.15)'  # Zero line
DARK_BORDER = 'rgba(255,255,255,0.08)'    # Border color

# =============================================================================
# MAIN COLOR PALETTE (8 distinct colors for events/categories)
# =============================================================================

COLORS = [
    '#ffc46a',  # Gold/Amber (primary highlight)
    '#9fb0ff',  # Soft Blue (secondary)
    '#ff6b6b',  # Coral Red (negative/alert)
    '#4ecdc4',  # Teal (positive/success)
    '#a29bfe',  # Lavender Purple
    '#fd79a8',  # Pink
    '#74b9ff',  # Sky Blue
    '#55efc4',  # Mint Green
]

# Extended palette for larger datasets (16 colors)
COLORS_EXTENDED = COLORS + [
    '#fab1a0',  # Peach
    '#81ecec',  # Cyan
    '#dfe6e9',  # Light Gray
    '#ffeaa7',  # Light Yellow
    '#b2bec3',  # Gray Blue
    '#00cec9',  # Dark Teal
    '#e17055',  # Burnt Orange
    '#6c5ce7',  # Purple
]

# =============================================================================
# COMPANY/DOMAIN SPECIFIC COLORS
# =============================================================================

COMPANY_COLORS = {
    # Tech Giants
    'AAPL': '#ffc46a',   # Gold (Apple)
    'NVDA': '#55efc4',   # Mint (NVIDIA green)
    'TSLA': '#ff6b6b',   # Red (Tesla)
    'MSFT': '#74b9ff',   # Blue (Microsoft)
    'GOOGL': '#4ecdc4',  # Teal (Google)
    'META': '#9fb0ff',   # Blue (Meta)
    'AMZN': '#fab1a0',   # Orange (Amazon)
    'TSM': '#a29bfe',    # Purple (TSMC)
    
    # Healthcare
    'LLY': '#55efc4',    # Green (Eli Lilly - growth)
    'NVO': '#4ecdc4',    # Teal (Novo Nordisk)
    'PFE': '#74b9ff',    # Blue (Pfizer)
    'JNJ': '#ff6b6b',    # Red (J&J)
    'MRK': '#a29bfe',    # Purple (Merck)
    'ABBV': '#ffc46a',   # Gold (AbbVie)
}

DOMAIN_COLORS = {
    # Innovation domains
    'AI Hardware': '#55efc4',
    'Generative AI': '#9fb0ff',
    'AI/Chatbot': '#9fb0ff',
    'Open Source AI': '#4ecdc4',
    'Enterprise AI': '#74b9ff',
    'AI Assistants': '#a29bfe',
    'Spatial Computing': '#ffc46a',
    
    # Product types
    'Product Launch': '#55efc4',
    'Product Announcement': '#ffc46a',
    'Platform Technology': '#74b9ff',
    'Software Release': '#a29bfe',
    
    # Healthcare domains
    'Vaccine Technology': '#4ecdc4',
    'Obesity Treatment': '#55efc4',
    'Drug Launch': '#9fb0ff',
    'Gene Therapy': '#fd79a8',
    'AI Drug Discovery': '#74b9ff',
    'Surgical Robotics': '#a29bfe',
    
    # Company analysis types
    'Apple': '#ffc46a',
    'NVIDIA': '#55efc4',
    'Tesla': '#ff6b6b',
    'Innovation Sector': '#9fb0ff',
    'Healthcare Sector': '#4ecdc4',
}

# =============================================================================
# GRADIENT COLORSCALES
# =============================================================================

# For heatmaps and continuous data
COLORSCALE_DIVERGING = [
    [0, '#ff6b6b'],      # Negative (red)
    [0.5, '#0d1024'],    # Zero (dark)
    [1, '#55efc4'],      # Positive (green)
]

COLORSCALE_SEQUENTIAL = [
    [0, '#0d1024'],      # Low (dark)
    [0.5, '#9fb0ff'],    # Mid (blue)
    [1, '#ffc46a'],      # High (gold)
]

COLORSCALE_RETURNS = [
    [0, '#ff6b6b'],      # Negative returns
    [0.5, '#ffc46a'],    # Near zero
    [1, '#55efc4'],      # Positive returns
]

# =============================================================================
# DARK LAYOUT TEMPLATE
# =============================================================================

def get_dark_layout(**kwargs):
    """
    Get the standard dark theme layout for Plotly figures.
    
    Parameters:
    -----------
    **kwargs : dict
        Additional layout parameters to override defaults
        
    Returns:
    --------
    dict : Layout configuration dictionary
    """
    layout = dict(
        paper_bgcolor=DARK_BG,
        plot_bgcolor=DARK_PANEL,
        font=dict(color=DARK_TEXT, family='Inter, -apple-system, BlinkMacSystemFont, sans-serif'),
        title=dict(font=dict(color=DARK_TEXT, size=18)),
        xaxis=dict(
            gridcolor=DARK_GRID,
            zerolinecolor=DARK_ZEROLINE,
            tickfont=dict(color=DARK_MUTED),
            title_font=dict(color=DARK_TEXT),
        ),
        yaxis=dict(
            gridcolor=DARK_GRID,
            zerolinecolor=DARK_ZEROLINE,
            tickfont=dict(color=DARK_MUTED),
            title_font=dict(color=DARK_TEXT),
        ),
        legend=dict(
            bgcolor='rgba(13,16,36,0.8)',
            bordercolor=DARK_BORDER,
            borderwidth=1,
            font=dict(color=DARK_TEXT),
        ),
        hoverlabel=dict(
            bgcolor=DARK_CARD,
            font_size=12,
            font_family='Inter, sans-serif',
        ),
        margin=dict(l=60, r=40, t=80, b=60),
    )
    
    # Override with any provided kwargs
    layout.update(kwargs)
    return layout


def apply_dark_theme(fig, **kwargs):
    """
    Apply the dark theme to an existing Plotly figure.
    
    Parameters:
    -----------
    fig : plotly.graph_objects.Figure
        The figure to style
    **kwargs : dict
        Additional layout parameters
        
    Returns:
    --------
    plotly.graph_objects.Figure : The styled figure
    """
    fig.update_layout(**get_dark_layout(**kwargs))
    return fig


# =============================================================================
# HELPER FUNCTIONS FOR CREATING PLOTS
# =============================================================================

def create_line_chart(df, x, y, color=None, title='', subtitle='', **kwargs):
    """
    Create a styled line chart with dark theme.
    
    Parameters:
    -----------
    df : pd.DataFrame
        Data source
    x, y : str
        Column names for x and y axes
    color : str, optional
        Column name for color grouping
    title : str
        Chart title
    subtitle : str
        Chart subtitle
        
    Returns:
    --------
    plotly.graph_objects.Figure
    """
    full_title = f"{title}<br><sup style='color:{DARK_MUTED}'>{subtitle}</sup>" if subtitle else title
    
    fig = px.line(
        df, x=x, y=y, color=color,
        title=full_title,
        color_discrete_sequence=COLORS,
        **kwargs
    )
    
    return apply_dark_theme(fig)


def create_bar_chart(df, x, y, color=None, title='', subtitle='', orientation='v', **kwargs):
    """
    Create a styled bar chart with dark theme.
    
    Parameters:
    -----------
    df : pd.DataFrame
        Data source
    x, y : str
        Column names for x and y axes
    color : str, optional
        Column name for color grouping
    title : str
        Chart title
    subtitle : str
        Chart subtitle
    orientation : str
        'v' for vertical, 'h' for horizontal
        
    Returns:
    --------
    plotly.graph_objects.Figure
    """
    full_title = f"{title}<br><sup style='color:{DARK_MUTED}'>{subtitle}</sup>" if subtitle else title
    
    fig = px.bar(
        df, x=x, y=y, color=color,
        title=full_title,
        orientation=orientation,
        color_discrete_sequence=COLORS,
        **kwargs
    )
    
    return apply_dark_theme(fig)


def create_scatter_chart(df, x, y, color=None, size=None, title='', subtitle='', text=None, **kwargs):
    """
    Create a styled scatter chart with dark theme.
    
    Parameters:
    -----------
    df : pd.DataFrame
        Data source
    x, y : str
        Column names for x and y axes
    color : str, optional
        Column name for color grouping
    size : str, optional
        Column name for marker size
    title : str
        Chart title
    subtitle : str
        Chart subtitle
    text : str, optional
        Column name for text labels
        
    Returns:
    --------
    plotly.graph_objects.Figure
    """
    full_title = f"{title}<br><sup style='color:{DARK_MUTED}'>{subtitle}</sup>" if subtitle else title
    
    fig = px.scatter(
        df, x=x, y=y, color=color, size=size, text=text,
        title=full_title,
        color_discrete_sequence=COLORS,
        **kwargs
    )
    
    return apply_dark_theme(fig)


def create_heatmap(z, x_labels, y_labels, title='', subtitle='', colorscale=None, **kwargs):
    """
    Create a styled heatmap with dark theme.
    
    Parameters:
    -----------
    z : array-like
        2D array of values
    x_labels, y_labels : list
        Labels for x and y axes
    title : str
        Chart title
    subtitle : str
        Chart subtitle
    colorscale : list, optional
        Custom colorscale (default: COLORSCALE_DIVERGING)
        
    Returns:
    --------
    plotly.graph_objects.Figure
    """
    full_title = f"{title}<br><sup style='color:{DARK_MUTED}'>{subtitle}</sup>" if subtitle else title
    
    if colorscale is None:
        colorscale = COLORSCALE_DIVERGING
    
    fig = go.Figure(data=go.Heatmap(
        z=z,
        x=x_labels,
        y=y_labels,
        colorscale=colorscale,
        **kwargs
    ))
    
    fig.update_layout(title=full_title)
    return apply_dark_theme(fig)


def create_subplots_figure(rows, cols, subplot_titles=None, **kwargs):
    """
    Create a subplot figure with dark theme ready for adding traces.
    
    Parameters:
    -----------
    rows, cols : int
        Number of rows and columns
    subplot_titles : list, optional
        Titles for each subplot
    **kwargs : dict
        Additional make_subplots parameters
        
    Returns:
    --------
    plotly.graph_objects.Figure
    """
    fig = make_subplots(
        rows=rows, cols=cols,
        subplot_titles=subplot_titles,
        horizontal_spacing=0.06,
        vertical_spacing=0.12,
        **kwargs
    )
    
    return apply_dark_theme(fig)


def add_event_line(fig, x=0, line_dash='dash', label='Event Day', row=None, col=None):
    """
    Add a vertical event marker line to a figure.
    
    Parameters:
    -----------
    fig : plotly.graph_objects.Figure
        The figure to modify
    x : numeric
        X position for the vertical line
    line_dash : str
        Dash style ('dash', 'dot', 'solid')
    label : str
        Annotation text
    row, col : int, optional
        For subplot figures, specify which subplot
    """
    fig.add_vline(
        x=x,
        line_dash=line_dash,
        line_color=COLORS[2],  # Coral red
        annotation_text=label,
        annotation_font_color=DARK_TEXT,
        row=row, col=col
    )
    return fig


def add_zero_line(fig, row=None, col=None):
    """
    Add a horizontal zero line to a figure.
    """
    fig.add_hline(
        y=0,
        line_dash='dot',
        line_color='rgba(255,255,255,0.3)',
        row=row, col=col
    )
    return fig


def get_color_for_value(value, positive_color=None, negative_color=None, neutral_color=None):
    """
    Get color based on whether value is positive, negative, or neutral.
    
    Parameters:
    -----------
    value : numeric
        The value to color
    positive_color : str, optional
        Color for positive values (default: mint green)
    negative_color : str, optional
        Color for negative values (default: coral red)
    neutral_color : str, optional
        Color for zero/neutral values (default: muted blue)
        
    Returns:
    --------
    str : Hex color code
    """
    if positive_color is None:
        positive_color = COLORS[3]  # Teal
    if negative_color is None:
        negative_color = COLORS[2]  # Coral red
    if neutral_color is None:
        neutral_color = COLORS[1]  # Soft blue
    
    if value > 0:
        return positive_color
    elif value < 0:
        return negative_color
    else:
        return neutral_color


def style_for_export(fig, width=1200, height=700):
    """
    Prepare a figure for HTML/image export with optimal sizing.
    
    Parameters:
    -----------
    fig : plotly.graph_objects.Figure
        The figure to style
    width, height : int
        Export dimensions in pixels
        
    Returns:
    --------
    plotly.graph_objects.Figure
    """
    fig.update_layout(
        width=width,
        height=height,
        margin=dict(l=80, r=80, t=100, b=80),
    )
    return fig


# =============================================================================
# CUMULATIVE RETURN CHART (Common pattern across notebooks)
# =============================================================================

def create_cumulative_returns_chart(event_windows, events_dict, title='Cumulative Returns Around Events'):
    """
    Create a multi-event cumulative returns comparison chart.
    
    Parameters:
    -----------
    event_windows : dict
        Dictionary mapping event names to DataFrames with 't' and 'Cumulative_Return_From_Event' columns
    events_dict : dict
        Dictionary with event info (date, domain, etc.)
    title : str
        Chart title
        
    Returns:
    --------
    plotly.graph_objects.Figure
    """
    fig = go.Figure()
    
    for idx, (event_name, window_data) in enumerate(event_windows.items()):
        event_info = events_dict.get(event_name, {})
        event_date = event_info.get('date', '')
        
        fig.add_trace(
            go.Scatter(
                x=window_data['t'],
                y=window_data['Cumulative_Return_From_Event'],
                mode='lines+markers',
                name=event_name,
                line=dict(color=COLORS[idx % len(COLORS)], width=3),
                marker=dict(size=6),
                customdata=[event_date] * len(window_data),
                hovertemplate=(
                    "<b>%{fullData.name}</b>" +
                    "<br>Date: %{customdata}" +
                    "<br>Day: %{x}" +
                    "<br>Return: %{y:.2f}%" +
                    "<extra></extra>"
                ),
            )
        )
    
    fig.add_vline(x=0, line_dash="dash", line_color=COLORS[2], annotation_text="Event Day")
    fig.add_hline(y=0, line_dash="dot", line_color="rgba(255,255,255,0.3)")
    
    fig.update_layout(
        title=f"{title}<br><sup style='color:{DARK_MUTED}'>30 days before and after each event (Event Day = 0)</sup>",
        xaxis_title='Days Relative to Event',
        yaxis_title='Cumulative Return (%)',
        hovermode='x unified',
        legend=dict(orientation='h', yanchor='bottom', y=1.02, xanchor='right', x=1),
    )
    
    return apply_dark_theme(fig)


def create_event_subplots(event_windows, events_dict, title='Individual Event Windows'):
    """
    Create a subplot grid showing individual event windows with fill.
    
    Parameters:
    -----------
    event_windows : dict
        Dictionary mapping event names to DataFrames
    events_dict : dict
        Dictionary with event info
    title : str
        Overall chart title
        
    Returns:
    --------
    plotly.graph_objects.Figure
    """
    n_events = len(event_windows)
    n_cols = min(4, n_events)
    n_rows = (n_events + n_cols - 1) // n_cols
    
    subplot_titles = [
        f"{name}<br><span style='font-size:10px;color:{DARK_MUTED}'>{events_dict.get(name, {}).get('date', '')}</span>" 
        for name in event_windows.keys()
    ]
    
    fig = make_subplots(
        rows=n_rows, cols=n_cols,
        subplot_titles=subplot_titles,
        horizontal_spacing=0.06,
        vertical_spacing=0.18,
    )
    
    for idx, (event_name, window_data) in enumerate(event_windows.items()):
        row = idx // n_cols + 1
        col = idx % n_cols + 1
        
        t = window_data['t']
        y = window_data['Cumulative_Return_From_Event']
        
        # Main line
        fig.add_trace(
            go.Scatter(
                x=t, y=y,
                mode='lines',
                name=event_name,
                line=dict(color=COLORS[idx % len(COLORS)], width=2.5),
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
                fillcolor='rgba(78, 205, 196, 0.3)',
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
                fillcolor='rgba(255, 107, 107, 0.3)',
                showlegend=False,
                hoverinfo='skip',
            ),
            row=row, col=col,
        )
        
        # Event day marker
        fig.add_vline(x=0, line_dash="dash", line_color="rgba(255,107,107,0.7)", 
                      line_width=1.5, row=row, col=col)
        fig.add_hline(y=0, line_dash="dot", line_color="rgba(255,255,255,0.3)", 
                      row=row, col=col)
    
    fig.update_layout(
        title=f"{title}<br><sup style='color:{DARK_MUTED}'>Cumulative returns ±30 trading days around each event</sup>",
        height=300 * n_rows + 100,
        showlegend=False,
    )
    
    # Update all axes
    for i in range(1, n_events + 1):
        fig.update_xaxes(title_text='Days', row=(i-1)//n_cols + 1, col=(i-1)%n_cols + 1)
        fig.update_yaxes(title_text='Return %', row=(i-1)//n_cols + 1, col=(i-1)%n_cols + 1)
    
    return apply_dark_theme(fig)


# =============================================================================
# PRINT PALETTE INFO (for reference)
# =============================================================================

def print_color_palette():
    """Print the color palette for reference."""
    print("=" * 60)
    print("UNIFIED COLOR PALETTE")
    print("=" * 60)
    print(f"\n{'Background Colors:'}")
    print(f"  DARK_BG:     {DARK_BG}")
    print(f"  DARK_PANEL:  {DARK_PANEL}")
    print(f"  DARK_CARD:   {DARK_CARD}")
    
    print(f"\n{'Text Colors:'}")
    print(f"  DARK_TEXT:   {DARK_TEXT}")
    print(f"  DARK_MUTED:  {DARK_MUTED}")
    print(f"  DARK_SUBTLE: {DARK_SUBTLE}")
    
    print(f"\n{'Main Palette (8 colors):'}")
    for i, color in enumerate(COLORS):
        print(f"  [{i}] {color}")
    
    print("=" * 60)


if __name__ == '__main__':
    print_color_palette()
