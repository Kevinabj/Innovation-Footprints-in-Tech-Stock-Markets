"""
Dual Plot Interactive Stock Viewer
===================================

Interactive dashboard with two synchronized plots:
- Top: Stock closing price
- Bottom: Trading volume

Both plots zoom and pan together for easy analysis.

Usage:
    python src/scripts/dual_plot_viewer.py
"""

import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from dash import Dash, dcc, html, Input, Output, callback
import webbrowser
from threading import Timer
import numpy as np

print("=" * 70)
print("📊 LOADING FULL STOCK DATASET")
print("=" * 70)

# Load full stock data
print("\n✓ Loading stock data...")
stock_df = pd.read_csv('data/stock_data_clean.csv')
stock_df['Date'] = pd.to_datetime(stock_df['Date'], errors='coerce')

# Remove rows with invalid dates
stock_df = stock_df.dropna(subset=['Date'])

# Get list of tickers
available_tickers = sorted(stock_df['Ticker'].unique())
print(f"✓ Loaded {len(available_tickers)} tickers")
print(f"✓ Total records: {len(stock_df):,}")

# Load innovation events if available
try:
    events_df = pd.read_csv('data/innovation_events_master.csv')
    events_df['event_date_utc'] = pd.to_datetime(events_df['event_date_utc'], errors='coerce')
    events_df = events_df.dropna(subset=['event_date_utc'])
    print(f"✓ Loaded {len(events_df)} innovation events")
except Exception as e:
    events_df = None
    print(f"⚠ No innovation events loaded: {e}")

print("=" * 70)

# Create Dash app
app = Dash(__name__)
app.title = "Stock Price & Volume Viewer"

# Define the layout
app.layout = html.Div([
    # Header
    html.Div([
        html.H1("📈 Interactive Stock Viewer - Dual Plot", 
                style={
                    'textAlign': 'center', 
                    'color': '#2c3e50', 
                    'marginBottom': 10,
                    'fontWeight': 'bold'
                }),
        html.P("Synchronized price and volume charts with interactive zoom and pan",
               style={
                   'textAlign': 'center', 
                   'color': '#7f8c8d', 
                   'marginBottom': 30,
                   'fontSize': 16
               }),
    ], style={'backgroundColor': '#ecf0f1', 'padding': '20px', 'borderRadius': '10px'}),
    
    # Controls
    html.Div([
        html.Div([
            html.Label("📊 Select Ticker:", 
                      style={'fontWeight': 'bold', 'fontSize': 16, 'marginBottom': 10, 'color': '#34495e'}),
            dcc.Dropdown(
                id='ticker-dropdown',
                options=[{'label': ticker, 'value': ticker} for ticker in available_tickers],
                value='AAPL' if 'AAPL' in available_tickers else available_tickers[0],
                style={'width': '300px', 'fontSize': 14},
                clearable=False
            ),
        ], style={'display': 'inline-block', 'marginRight': 40}),
        
        html.Div([
            html.Label("🚀 Innovation Events:", 
                      style={'fontWeight': 'bold', 'fontSize': 16, 'marginBottom': 10, 'color': '#34495e'}),
            dcc.Checklist(
                id='show-events',
                options=[{'label': ' Show events on chart', 'value': 'show'}],
                value=['show'] if events_df is not None else [],
                style={'fontSize': 14, 'marginTop': 5}
            ),
        ], style={'display': 'inline-block'}),
    ], style={'marginLeft': 40, 'marginTop': 20, 'marginBottom': 30}),
    
    # Graph
    html.Div([
        dcc.Loading(
            id="loading-graph",
            type="circle",
            children=[
                dcc.Graph(
                    id='dual-plot-graph', 
                    style={'height': '80vh'},
                    config={
                        'displayModeBar': True,
                        'displaylogo': False,
                        'modeBarButtonsToRemove': [
                            'select2d',     # Remove box select
                            'lasso2d',      # Remove lasso select
                            'select',       # Remove any other select
                            'lasso',        # Remove any other lasso
                        ],
                        'doubleClick': 'reset',  # Double-click resets view
                    }
                )
            ]
        ),
    ]),
    
    # Info footer
    html.Div([
        html.P(id='stock-info', 
               style={
                   'textAlign': 'center', 
                   'color': '#2c3e50', 
                   'marginTop': 20, 
                   'fontSize': 14,
                   'fontWeight': '500'
               }),
    ]),
    
], style={
    'fontFamily': 'Arial, Helvetica, sans-serif', 
    'padding': '20px', 
    'backgroundColor': '#f8f9fa'
})


@callback(
    [Output('dual-plot-graph', 'figure'),
     Output('stock-info', 'children')],
    [Input('ticker-dropdown', 'value'),
     Input('show-events', 'value')]
)
def update_dual_plot(selected_ticker, show_events_list):
    """Update both plots based on selected ticker"""
    
    show_events = 'show' in show_events_list if show_events_list else False
    
    # Filter data for selected ticker
    ticker_data = stock_df[stock_df['Ticker'] == selected_ticker].copy()
    ticker_data = ticker_data.sort_values('Date').reset_index(drop=True)
    
    # Remove any rows with missing dates or prices
    ticker_data = ticker_data.dropna(subset=['Date', 'Close'])
    
    if ticker_data.empty:
        # Return empty figure with message
        fig = go.Figure()
        fig.add_annotation(
            text=f"No data available for {selected_ticker}",
            xref="paper", yref="paper",
            x=0.5, y=0.5, showarrow=False,
            font=dict(size=20, color="red")
        )
        return fig, f"❌ No data found for {selected_ticker}"
    
    # Create figure with 2 subplots (rows)
    fig = make_subplots(
        rows=2, cols=1,
        shared_xaxes=True,  # Share X-axis for synchronized horizontal zoom
        shared_yaxes=False,  # Independent Y-axes for separate vertical zoom
        vertical_spacing=0.08,
        row_heights=[0.65, 0.35],
        subplot_titles=(
            f'<b>{selected_ticker} - Closing Price</b>',
            '<b>Trading Volume</b>'
        )
    )
    
    # ============================================
    # Plot 1: Closing Price (Top)
    # ============================================
    fig.add_trace(
        go.Scatter(
            x=ticker_data['Date'],
            y=ticker_data['Close'],
            mode='lines',
            name='Close Price',
            line=dict(color='#3498db', width=2.5),
            hovertemplate='<b>Date</b>: %{x|%Y-%m-%d}<br>' +
                          '<b>Close</b>: $%{y:.2f}<br>' +
                          '<extra></extra>'
        ),
        row=1, col=1
    )
    
    # ============================================
    # Plot 2: Volume (Bottom) - FULLY VISIBLE!
    # ============================================
    if 'Volume' in ticker_data.columns:
        # Create color based on price change - BRIGHT AND SOLID!
        colors = []
        for i in range(len(ticker_data)):
            if i == 0:
                colors.append('#3498db')  # solid bright blue
            else:
                if ticker_data.iloc[i]['Close'] >= ticker_data.iloc[i-1]['Close']:
                    colors.append('#2ecc71')  # solid bright green for up
                else:
                    colors.append('#e74c3c')  # solid bright red for down
        
        fig.add_trace(
            go.Bar(
                x=ticker_data['Date'],
                y=ticker_data['Volume'],
                name='Volume',
                marker=dict(
                    color=colors,
                    line=dict(width=0.2, color='rgba(0,0,0,0.5)')  # Thin dark outline for definition
                ),
                opacity=1.0,  # Fully opaque!
                width=None,  # Let plotly auto-calculate optimal width
                hovertemplate='<b>Date</b>: %{x|%Y-%m-%d}<br>' +
                              '<b>Volume</b>: %{y:,.0f}<br>' +
                              '<extra></extra>'
            ),
            row=2, col=1
        )
    
    # ============================================
    # Add Innovation Events
    # ============================================
    if show_events and events_df is not None:
        ticker_events = events_df[events_df['ticker'] == selected_ticker]
        
        if not ticker_events.empty:
            for _, event in ticker_events.iterrows():
                event_date = event['event_date_utc']
                
                # Find closest price to event date
                date_diffs = abs(ticker_data['Date'] - event_date)
                closest_idx = date_diffs.idxmin()
                closest_price = ticker_data.loc[closest_idx, 'Close']
                closest_date = ticker_data.loc[closest_idx, 'Date']
                
                # Add vertical line on BOTH plots
                for row_num in [1, 2]:
                    fig.add_vline(
                        x=closest_date.value,  # Use timestamp value
                        line_dash="dash",
                        line_color="red",
                        opacity=0.5,
                        line_width=2,
                        row=row_num, col=1
                    )
                
                # Add annotation only on price plot
                fig.add_annotation(
                    x=closest_date,
                    y=closest_price,
                    text=f"🚀 {event['short_title'][:20]}",
                    showarrow=True,
                    arrowhead=2,
                    arrowsize=1,
                    arrowwidth=2,
                    arrowcolor="red",
                    ax=40,
                    ay=-40,
                    bgcolor="rgba(255, 255, 255, 0.8)",
                    bordercolor="red",
                    borderwidth=1,
                    font=dict(size=10, color="darkred"),
                    row=1, col=1
                )
                
                # Add star marker on price plot
                fig.add_trace(
                    go.Scatter(
                        x=[closest_date],
                        y=[closest_price],
                        mode='markers',
                        marker=dict(
                            size=15,
                            color='red',
                            symbol='star',
                            line=dict(width=2, color='darkred')
                        ),
                        showlegend=False,
                        hovertemplate='<b>🚀 Innovation Event</b><br>' +
                                      '<b>' + event['short_title'] + '</b><br>' +
                                      '<b>Date</b>: %{x|%Y-%m-%d}<br>' +
                                      '<b>Price</b>: $%{y:.2f}<br>' +
                                      '<b>Type</b>: ' + event['event_type'] + '<br>' +
                                      '<b>Domain</b>: ' + event['innovation_domain'] + '<br>' +
                                      '<extra></extra>'
                    ),
                    row=1, col=1
                )
    
    # ============================================
    # Update Layout
    # ============================================
    fig.update_layout(
        title=dict(
            text=f'<b>📊 {selected_ticker} - Price & Volume Analysis</b>',
            font=dict(size=24, color='#2c3e50'),
            x=0.5,
            xanchor='center'
        ),
        hovermode='x unified',
        plot_bgcolor='white',
        paper_bgcolor='#f8f9fa',
        showlegend=True,
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="right",
            x=1
        ),
        margin=dict(t=100, b=80, l=80, r=40),
        bargap=0,  # Remove gaps between bars - makes them solid when zoomed out!
        bargroupgap=0,
        dragmode='zoom'  # Enable standard box zoom on both X and Y
    )
    
    # Update X-axes - allow zoom in both directions
    fig.update_xaxes(
        showgrid=True,
        gridcolor='lightgray',
        showline=True,
        linewidth=1,
        linecolor='gray',
        mirror=True,
        fixedrange=False,  # Allow X-axis zoom
        row=2, col=1
    )
    fig.update_xaxes(
        showgrid=True,
        gridcolor='lightgray',
        fixedrange=False,  # Allow X-axis zoom
        row=1, col=1
    )
    
    # Update Y-axes - allow zoom in both directions
    fig.update_yaxes(
        title_text='Price ($)',
        title_font=dict(size=14, color='#2c3e50'),
        showgrid=True,
        gridcolor='lightgray',
        showline=True,
        linewidth=1,
        linecolor='gray',
        mirror=True,
        fixedrange=False,  # Allow Y-axis zoom
        row=1, col=1
    )
    
    fig.update_yaxes(
        title_text='Volume',
        title_font=dict(size=14, color='#2c3e50'),
        showgrid=True,
        gridcolor='lightgray',
        showline=True,
        linewidth=1,
        linecolor='gray',
        mirror=True,
        fixedrange=False,  # Allow Y-axis zoom
        row=2, col=1
    )
    
    # Bottom x-axis label
    fig.update_xaxes(
        title_text='Date',
        title_font=dict(size=14, color='#2c3e50'),
        row=2, col=1
    )
    
    # ============================================
    # Create Info Text
    # ============================================
    data_points = len(ticker_data)
    
    # Safe date formatting
    try:
        min_date = ticker_data['Date'].min()
        max_date = ticker_data['Date'].max()
        date_range = f"{min_date.strftime('%Y-%m-%d')} to {max_date.strftime('%Y-%m-%d')}"
    except:
        date_range = "Date range unavailable"
    
    min_price = ticker_data['Close'].min()
    max_price = ticker_data['Close'].max()
    latest_price = ticker_data['Close'].iloc[-1]
    first_price = ticker_data['Close'].iloc[0]
    total_return = ((latest_price - first_price) / first_price) * 100
    
    info_text = (
        f"📊 {selected_ticker} | "
        f"📈 {data_points:,} trading days | "
        f"📅 {date_range} | "
        f"💰 ${min_price:.2f} - ${max_price:.2f} | "
        f"💵 Latest: ${latest_price:.2f} | "
        f"📊 Total Return: {total_return:+.2f}%"
    )
    
    if show_events and events_df is not None:
        n_events = len(events_df[events_df['ticker'] == selected_ticker])
        if n_events > 0:
            info_text += f" | 🚀 {n_events} Innovation Events"
    
    return fig, info_text


def open_browser():
    """Open browser after a short delay"""
    webbrowser.open_new("http://127.0.0.1:8050/")


if __name__ == '__main__':
    print("\n" + "="*70)
    print("🚀 STARTING DUAL PLOT INTERACTIVE VIEWER")
    print("="*70)
    print("\n📍 Opening browser at: http://127.0.0.1:8050/")
    print("\n💡 Interactive Features:")
    print("   • 📊 Two synchronized plots (price + volume)")
    print("   • 🔍 Zoom: Click and drag on either plot")
    print("   • 👆 Pan: Hold Shift and drag")
    print("   • 🔄 Reset: Double-click any plot")
    print("   • ℹ️  Hover: See detailed information")
    print("   • 🚀 Toggle innovation events on/off")
    print("   • 📷 Download: Click camera icon")
    print("   • 🔗 Both plots zoom/pan together!")
    print("\n🛑 To stop: Press Ctrl+C in this terminal")
    print("="*70 + "\n")
    
    # Open browser after 1.5 seconds
    Timer(1.5, open_browser).start()
    
    # Run the app
    app.run(debug=False, port=8050, host='127.0.0.1')

