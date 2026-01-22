"""
Interactive Stock Price Viewer using Dash
==========================================

This script creates an interactive web-based dashboard for visualizing stock prices.
Features:
- Dropdown to select any ticker from the dataset
- Interactive plot with zoom, pan, and hover tooltips
- Automatically opens in your default browser
- Marks innovation events on the timeline

Usage:
    python src/scripts/interactive_stock_viewer.py

Then open http://127.0.0.1:8050/ in your browser (should open automatically)
"""

import pandas as pd
import plotly.graph_objects as go
from dash import Dash, dcc, html, Input, Output
import webbrowser
from threading import Timer

# Load the stock data - using FULL CLEAN DATASET
print("Loading stock data from full dataset...")
stock_df = pd.read_csv('data/stock_data_clean.csv')
stock_df['Date'] = pd.to_datetime(stock_df['Date'])

# Load innovation events
try:
    events_df = pd.read_csv('data/innovation_events_master.csv')
    events_df['event_date_utc'] = pd.to_datetime(events_df['event_date_utc'])
    print(f"Loaded {len(events_df)} innovation events")
except:
    events_df = None
    print("No innovation events found")

# Get list of available tickers
available_tickers = sorted(stock_df['Ticker'].unique())
print(f"Loaded data for {len(available_tickers)} tickers")

# Create Dash app
app = Dash(__name__)

# Define the layout
app.layout = html.Div([
    html.Div([
        html.H1("📈 Interactive Stock Price Viewer", 
                style={'textAlign': 'center', 'color': '#2c3e50', 'marginBottom': 10}),
        html.P("Select a ticker to visualize its closing price over time with interactive zoom and pan controls",
               style={'textAlign': 'center', 'color': '#7f8c8d', 'marginBottom': 30}),
    ]),
    
    html.Div([
        html.Label("Select Ticker:", style={'fontWeight': 'bold', 'fontSize': 16, 'marginBottom': 10}),
        dcc.Dropdown(
            id='ticker-dropdown',
            options=[{'label': ticker, 'value': ticker} for ticker in available_tickers],
            value='AAPL' if 'AAPL' in available_tickers else available_tickers[0],
            style={'width': '300px', 'marginBottom': 20}
        ),
    ], style={'marginLeft': 40}),
    
    html.Div([
        dcc.Graph(id='stock-price-graph', style={'height': '70vh'}),
    ]),
    
    html.Div([
        html.P(id='stock-info', style={'textAlign': 'center', 'color': '#7f8c8d', 'marginTop': 20}),
    ]),
    
], style={'fontFamily': 'Arial, sans-serif', 'padding': '20px'})


@app.callback(
    [Output('stock-price-graph', 'figure'),
     Output('stock-info', 'children')],
    [Input('ticker-dropdown', 'value')]
)
def update_graph(selected_ticker):
    """Update the graph based on selected ticker"""
    
    # Filter data for selected ticker
    ticker_data = stock_df[stock_df['Ticker'] == selected_ticker].copy()
    ticker_data = ticker_data.sort_values('Date')
    
    # Create the figure
    fig = go.Figure()
    
    # Add the closing price line
    fig.add_trace(go.Scatter(
        x=ticker_data['Date'],
        y=ticker_data['Close'],
        mode='lines',
        name='Close Price',
        line=dict(color='#3498db', width=2),
        hovertemplate='<b>Date</b>: %{x|%Y-%m-%d}<br>' +
                      '<b>Close</b>: $%{y:.2f}<br>' +
                      '<extra></extra>'
    ))
    
    # Add innovation events if available
    if events_df is not None:
        ticker_events = events_df[events_df['ticker'] == selected_ticker]
        if not ticker_events.empty:
            for _, event in ticker_events.iterrows():
                event_date = event['event_date_utc']
                # Find the price on that date (or closest)
                closest_date_idx = (ticker_data['Date'] - event_date).abs().idxmin()
                closest_price = ticker_data.loc[closest_date_idx, 'Close']
                
                # Add vertical line for event
                fig.add_vline(
                    x=event_date, 
                    line_dash="dash", 
                    line_color="red",
                    opacity=0.5,
                    annotation_text=event['short_title'][:30],
                    annotation_position="top"
                )
                
                # Add marker for event
                fig.add_trace(go.Scatter(
                    x=[event_date],
                    y=[closest_price],
                    mode='markers',
                    name=event['short_title'],
                    marker=dict(size=12, color='red', symbol='star'),
                    hovertemplate='<b>Event</b>: ' + event['short_title'] + '<br>' +
                                  '<b>Date</b>: %{x|%Y-%m-%d}<br>' +
                                  '<b>Price</b>: $%{y:.2f}<br>' +
                                  '<b>Type</b>: ' + event['event_type'] + '<br>' +
                                  '<extra></extra>'
                ))
    
    # Update layout
    fig.update_layout(
        title=f'{selected_ticker} - Closing Price Over Time',
        title_font=dict(size=24, color='#2c3e50'),
        xaxis_title='Date',
        yaxis_title='Price ($)',
        hovermode='x unified',
        plot_bgcolor='white',
        paper_bgcolor='white',
        xaxis=dict(
            showgrid=True,
            gridcolor='lightgray',
            showline=True,
            linewidth=2,
            linecolor='black'
        ),
        yaxis=dict(
            showgrid=True,
            gridcolor='lightgray',
            showline=True,
            linewidth=2,
            linecolor='black'
        ),
        showlegend=True,
        legend=dict(
            yanchor="top",
            y=0.99,
            xanchor="left",
            x=0.01,
            bgcolor="rgba(255,255,255,0.8)"
        )
    )
    
    # Create info text
    data_points = len(ticker_data)
    date_range = f"{ticker_data['Date'].min().strftime('%Y-%m-%d')} to {ticker_data['Date'].max().strftime('%Y-%m-%d')}"
    min_price = ticker_data['Close'].min()
    max_price = ticker_data['Close'].max()
    
    info_text = f"📊 {selected_ticker}: {data_points:,} trading days | Date Range: {date_range} | Price Range: ${min_price:.2f} - ${max_price:.2f}"
    
    if events_df is not None:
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
    print("\n📍 The app will open in your browser at: http://127.0.0.1:8050/")
    print("\n💡 Features:")
    print("   • Select any ticker from the dropdown")
    print("   • Zoom: Click and drag on the plot")
    print("   • Pan: Hold shift and drag")
    print("   • Reset: Double-click the plot")
    print("   • Hover: See detailed price information")
    print("   • Innovation events marked with red stars (if available)")
    print("\n🛑 To stop: Press Ctrl+C in this terminal")
    print("="*70 + "\n")
    
    # Open browser after 1.5 seconds
    Timer(1.5, open_browser).start()
    
    # Run the app
    app.run(debug=False, port=8050)

