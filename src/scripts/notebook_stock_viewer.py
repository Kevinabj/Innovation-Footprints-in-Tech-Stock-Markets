"""
Interactive Stock Price Viewer - Notebook Version
==================================================

Copy this code into a Jupyter notebook cell to create an interactive stock viewer.
This version is optimized for inline display in Jupyter notebooks.
"""

import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

def create_interactive_stock_plot(ticker, stock_df, events_df=None, height=600):
    """
    Create an interactive stock price plot for a given ticker.
    
    Parameters:
    -----------
    ticker : str
        Stock ticker symbol (e.g., 'AAPL', 'GOOGL', 'TSLA')
    stock_df : pd.DataFrame
        DataFrame with columns: ['Ticker', 'Date', 'Close']
    events_df : pd.DataFrame, optional
        DataFrame with innovation events
    height : int
        Height of the plot in pixels
    
    Returns:
    --------
    plotly.graph_objects.Figure
        Interactive Plotly figure
    """
    
    # Filter data for selected ticker
    ticker_data = stock_df[stock_df['Ticker'] == ticker].copy()
    ticker_data = ticker_data.sort_values('Date')
    
    if ticker_data.empty:
        print(f"❌ No data found for ticker: {ticker}")
        return None
    
    # Create figure
    fig = go.Figure()
    
    # Add closing price line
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
    
    # Add volume if available
    if 'Volume' in ticker_data.columns:
        # Create subplot with secondary y-axis
        fig = make_subplots(
            rows=2, cols=1,
            shared_xaxes=True,
            vertical_spacing=0.03,
            row_heights=[0.7, 0.3],
            subplot_titles=(f'{ticker} - Closing Price', 'Trading Volume')
        )
        
        # Price on main plot
        fig.add_trace(
            go.Scatter(
                x=ticker_data['Date'],
                y=ticker_data['Close'],
                mode='lines',
                name='Close Price',
                line=dict(color='#3498db', width=2),
                hovertemplate='<b>Date</b>: %{x|%Y-%m-%d}<br>' +
                              '<b>Close</b>: $%{y:.2f}<br>' +
                              '<extra></extra>'
            ),
            row=1, col=1
        )
        
        # Volume on secondary plot
        fig.add_trace(
            go.Bar(
                x=ticker_data['Date'],
                y=ticker_data['Volume'],
                name='Volume',
                marker_color='rgba(52, 152, 219, 0.3)',
                hovertemplate='<b>Date</b>: %{x|%Y-%m-%d}<br>' +
                              '<b>Volume</b>: %{y:,.0f}<br>' +
                              '<extra></extra>'
            ),
            row=2, col=1
        )
    
    # Add innovation events if available
    if events_df is not None:
        ticker_events = events_df[events_df['ticker'] == ticker]
        if not ticker_events.empty:
            print(f"📊 Found {len(ticker_events)} innovation events for {ticker}")
            for idx, event in ticker_events.iterrows():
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
                    annotation_text=event['short_title'][:25],
                    annotation_position="top",
                    row=1 if 'Volume' in ticker_data.columns else None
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
                                  '<b>Domain</b>: ' + event['innovation_domain'] + '<br>' +
                                  '<extra></extra>',
                    showlegend=False
                ), row=1, col=1 if 'Volume' in ticker_data.columns else None)
    
    # Update layout
    fig.update_layout(
        title=dict(
            text=f'<b>{ticker} - Interactive Stock Price Viewer</b>',
            font=dict(size=24, color='#2c3e50'),
            x=0.5,
            xanchor='center'
        ),
        hovermode='x unified',
        plot_bgcolor='white',
        paper_bgcolor='white',
        height=height,
        showlegend=True,
        legend=dict(
            yanchor="top",
            y=0.99,
            xanchor="left",
            x=0.01,
            bgcolor="rgba(255,255,255,0.9)"
        )
    )
    
    # Update axes
    fig.update_xaxes(
        showgrid=True,
        gridcolor='lightgray',
        showline=True,
        linewidth=2,
        linecolor='black',
        title_text='Date'
    )
    
    fig.update_yaxes(
        showgrid=True,
        gridcolor='lightgray',
        showline=True,
        linewidth=2,
        linecolor='black',
        title_text='Price ($)',
        row=1, col=1
    )
    
    if 'Volume' in ticker_data.columns:
        fig.update_yaxes(
            title_text='Volume',
            row=2, col=1
        )
    
    # Print info
    data_points = len(ticker_data)
    date_range = f"{ticker_data['Date'].min().strftime('%Y-%m-%d')} to {ticker_data['Date'].max().strftime('%Y-%m-%d')}"
    min_price = ticker_data['Close'].min()
    max_price = ticker_data['Close'].max()
    latest_price = ticker_data.iloc[-1]['Close']
    
    print(f"\n{'='*70}")
    print(f"📈 {ticker} Stock Data Summary")
    print(f"{'='*70}")
    print(f"📊 Trading Days: {data_points:,}")
    print(f"📅 Date Range: {date_range}")
    print(f"💰 Price Range: ${min_price:.2f} - ${max_price:.2f}")
    print(f"💵 Latest Price: ${latest_price:.2f}")
    
    if events_df is not None:
        n_events = len(events_df[events_df['ticker'] == ticker])
        if n_events > 0:
            print(f"🚀 Innovation Events: {n_events}")
    
    print(f"{'='*70}\n")
    print("💡 Interactive Features:")
    print("   • Zoom: Click and drag on the plot")
    print("   • Pan: Hold shift and drag")
    print("   • Reset: Double-click the plot")
    print("   • Hover: See detailed information")
    print(f"{'='*70}\n")
    
    return fig


# Example usage for notebook:
"""
# Load data
stock_df = pd.read_csv('data/stock_data_features.csv')
stock_df['Date'] = pd.to_datetime(stock_df['Date'])

# Load events (optional)
try:
    events_df = pd.read_csv('data/innovation_events_master.csv')
    events_df['event_date_utc'] = pd.to_datetime(events_df['event_date_utc'])
except:
    events_df = None

# Create interactive plot for any ticker
ticker = 'AAPL'  # Change this to any ticker: 'GOOGL', 'TSLA', 'MSFT', etc.
fig = create_interactive_stock_plot(ticker, stock_df, events_df, height=700)
fig.show()
"""

