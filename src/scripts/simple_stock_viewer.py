"""
Simple Interactive Stock Viewer - Full Dataset
===============================================

Visualize any stock from the full dataset with Dash.
Loads all raw stock data and creates an interactive plot.

Usage:
    python src/scripts/simple_stock_viewer.py
"""

import pandas as pd
import plotly.graph_objects as go
from dash import Dash, dcc, html, Input, Output
import webbrowser
from threading import Timer
import os

print("=" * 70)
print("📊 LOADING STOCK DATA FROM FULL DATASET")
print("=" * 70)

# Load all stock data from the raw CSV files
data_dir = 'data'
all_data = {}

# First try to load from the clean stock data if it exists
if os.path.exists('data/stock_data_clean.csv'):
    print("\n✓ Loading from stock_data_clean.csv...")
    stock_df = pd.read_csv('data/stock_data_clean.csv')
    stock_df['Date'] = pd.to_datetime(stock_df['Date'])
    
    # Group by ticker
    for ticker in stock_df['Ticker'].unique():
        all_data[ticker] = stock_df[stock_df['Ticker'] == ticker].sort_values('Date')
    
    print(f"✓ Loaded {len(all_data)} tickers from clean data")

else:
    print("\n❌ Could not find stock_data_clean.csv")
    print("Please ensure your data files are in the 'data' directory")
    exit(1)

# Load innovation events if available
try:
    events_df = pd.read_csv('data/innovation_events_master.csv')
    events_df['event_date_utc'] = pd.to_datetime(events_df['event_date_utc'])
    print(f"✓ Loaded {len(events_df)} innovation events")
except:
    events_df = None
    print("⚠ No innovation events loaded")

available_tickers = sorted(all_data.keys())
print(f"\n✓ Total tickers available: {len(available_tickers)}")
print("=" * 70)

# Create Dash app
app = Dash(__name__)

# Define the layout
app.layout = html.Div([
    html.Div([
        html.H1("📈 Interactive Stock Price Viewer - Full Dataset", 
                style={'textAlign': 'center', 'color': '#2c3e50', 'marginBottom': 10}),
        html.P("Visualize any stock from the complete historical dataset with zoom, pan, and hover",
               style={'textAlign': 'center', 'color': '#7f8c8d', 'marginBottom': 30}),
    ]),
    
    html.Div([
        html.Div([
            html.Label("Select Ticker:", style={'fontWeight': 'bold', 'fontSize': 16, 'marginBottom': 10}),
            dcc.Dropdown(
                id='ticker-dropdown',
                options=[{'label': f"{ticker}", 'value': ticker} for ticker in available_tickers],
                value='AAPL' if 'AAPL' in available_tickers else available_tickers[0],
                style={'width': '300px'}
            ),
        ], style={'display': 'inline-block', 'marginRight': 30}),
        
        html.Div([
            html.Label("Show Innovation Events:", style={'fontWeight': 'bold', 'fontSize': 16, 'marginBottom': 10}),
            dcc.Checklist(
                id='show-events',
                options=[{'label': ' Mark innovation events', 'value': 'show'}],
                value=['show'] if events_df is not None else [],
                style={'fontSize': 14}
            ),
        ], style={'display': 'inline-block'}),
    ], style={'marginLeft': 40, 'marginBottom': 30}),
    
    html.Div([
        dcc.Graph(id='stock-price-graph', style={'height': '75vh'}),
    ]),
    
    html.Div([
        html.P(id='stock-info', style={'textAlign': 'center', 'color': '#7f8c8d', 'marginTop': 20, 'fontSize': 14}),
    ]),
    
], style={'fontFamily': 'Arial, sans-serif', 'padding': '20px', 'backgroundColor': '#f8f9fa'})


@app.callback(
    [Output('stock-price-graph', 'figure'),
     Output('stock-info', 'children')],
    [Input('ticker-dropdown', 'value'),
     Input('show-events', 'value')]
)
def update_graph(selected_ticker, show_events_list):
    """Update the graph based on selected ticker"""
    
    show_events = 'show' in show_events_list if show_events_list else False
    
    # Get ticker data
    ticker_data = all_data[selected_ticker].copy()
    
    # Create the figure
    fig = go.Figure()
    
    # Add the closing price line
    fig.add_trace(go.Scatter(
        x=ticker_data['Date'],
        y=ticker_data['Close'],
        mode='lines',
        name='Close Price',
        line=dict(color='#3498db', width=2.5),
        hovertemplate='<b>Date</b>: %{x|%Y-%m-%d}<br>' +
                      '<b>Close</b>: $%{y:.2f}<br>' +
                      '<extra></extra>'
    ))
    
    # Add volume bars as a separate subplot if Volume exists
    if 'Volume' in ticker_data.columns:
        from plotly.subplots import make_subplots
        
        fig = make_subplots(
            rows=2, cols=1,
            shared_xaxes=True,
            vertical_spacing=0.05,
            row_heights=[0.7, 0.3],
            subplot_titles=(f'{selected_ticker} - Closing Price', 'Trading Volume')
        )
        
        # Add price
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
        
        # Add volume
        fig.add_trace(
            go.Bar(
                x=ticker_data['Date'],
                y=ticker_data['Volume'],
                name='Volume',
                marker_color='rgba(52, 152, 219, 0.4)',
                hovertemplate='<b>Volume</b>: %{y:,.0f}<br><extra></extra>'
            ),
            row=2, col=1
        )
    
    # Add innovation events if requested
    if show_events and events_df is not None:
        ticker_events = events_df[events_df['ticker'] == selected_ticker]
        if not ticker_events.empty:
            for _, event in ticker_events.iterrows():
                event_date = event['event_date_utc']
                # Find the price on that date (or closest)
                if event_date in ticker_data['Date'].values:
                    closest_price = ticker_data[ticker_data['Date'] == event_date]['Close'].values[0]
                else:
                    closest_date_idx = (ticker_data['Date'] - event_date).abs().idxmin()
                    closest_price = ticker_data.loc[closest_date_idx, 'Close']
                
                # Add vertical line for event
                fig.add_vline(
                    x=event_date, 
                    line_dash="dash", 
                    line_color="red",
                    opacity=0.6,
                    annotation_text=event['short_title'][:30],
                    annotation_position="top",
                    annotation_font_size=10,
                    row=1 if 'Volume' in ticker_data.columns else None
                )
                
                # Add star marker for event
                fig.add_trace(go.Scatter(
                    x=[event_date],
                    y=[closest_price],
                    mode='markers',
                    name=event['short_title'],
                    marker=dict(size=15, color='red', symbol='star', line=dict(width=1, color='darkred')),
                    hovertemplate='<b>🚀 ' + event['short_title'] + '</b><br>' +
                                  '<b>Date</b>: %{x|%Y-%m-%d}<br>' +
                                  '<b>Price</b>: $%{y:.2f}<br>' +
                                  '<b>Type</b>: ' + event['event_type'] + '<br>' +
                                  '<b>Domain</b>: ' + event['innovation_domain'] + '<br>' +
                                  '<extra></extra>',
                    showlegend=False
                ), row=1, col=1 if 'Volume' in ticker_data.columns else None)
    
    # Update layout
    fig.update_layout(
        title=dict(
            text=f'<b>📈 {selected_ticker} - Historical Price Data</b>',
            font=dict(size=26, color='#2c3e50'),
            x=0.5,
            xanchor='center'
        ),
        hovermode='x unified',
        plot_bgcolor='white',
        paper_bgcolor='#f8f9fa',
        showlegend=True,
        legend=dict(
            yanchor="top",
            y=0.99,
            xanchor="left",
            x=0.01,
            bgcolor="rgba(255,255,255,0.9)",
            bordercolor="lightgray",
            borderwidth=1
        )
    )
    
    # Update axes
    fig.update_xaxes(
        showgrid=True,
        gridcolor='lightgray',
        showline=True,
        linewidth=1,
        linecolor='gray',
        title_text='Date',
        title_font=dict(size=14)
    )
    
    fig.update_yaxes(
        showgrid=True,
        gridcolor='lightgray',
        showline=True,
        linewidth=1,
        linecolor='gray',
        title_text='Price ($)',
        title_font=dict(size=14),
        row=1, col=1
    )
    
    if 'Volume' in ticker_data.columns:
        fig.update_yaxes(
            title_text='Volume',
            title_font=dict(size=14),
            row=2, col=1
        )
    
    # Create info text
    data_points = len(ticker_data)
    date_range = f"{ticker_data['Date'].min().strftime('%Y-%m-%d')} to {ticker_data['Date'].max().strftime('%Y-%m-%d')}"
    min_price = ticker_data['Close'].min()
    max_price = ticker_data['Close'].max()
    latest_price = ticker_data['Close'].iloc[-1]
    first_price = ticker_data['Close'].iloc[0]
    total_return = ((latest_price - first_price) / first_price) * 100
    
    info_text = f"📊 {selected_ticker}: {data_points:,} trading days | 📅 {date_range} | 💰 ${min_price:.2f} - ${max_price:.2f} | 💵 Latest: ${latest_price:.2f} | 📈 Return: {total_return:+.2f}%"
    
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
    print("🚀 Starting Interactive Stock Viewer...")
    print("="*70)
    print("\n📍 Opening browser at: http://127.0.0.1:8050/")
    print("\n💡 Interactive Features:")
    print("   • 🔍 Zoom: Click and drag on the plot")
    print("   • 👆 Pan: Hold Shift and drag")
    print("   • 🔄 Reset: Double-click the plot")
    print("   • ℹ️  Hover: See detailed price and volume info")
    print("   • 🚀 Toggle innovation events on/off")
    print("   • 📷 Download: Click camera icon (top-right)")
    print("\n🛑 To stop: Press Ctrl+C in this terminal")
    print("="*70 + "\n")
    
    # Open browser after 1.5 seconds
    Timer(1.5, open_browser).start()
    
    # Run the app
    app.run(debug=False, port=8050)

