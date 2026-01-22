"""
🔥 Interactive Stock Correlation Dashboard 🔥

A Dash-based web application for interactive stock correlation analysis.
Features:
- Real-time stock selection with dropdowns
- Interactive correlation heatmaps
- Pairwise correlation analysis with live plots
- Date range filtering
- Multiple correlation methods (Pearson, Kendall, Spearman)

Author: Swiss Data Explorers 2025
"""

import dash
from dash import dcc, html, Input, Output, State, callback_context
import plotly.graph_objs as go
import plotly.express as px
import pandas as pd
import numpy as np
import plotly.figure_factory as ff
from datetime import datetime, timedelta
import warnings
# Import stock analyzer (handle both direct script execution and module import)
try:
    from .stock_analyzer import StockCorrelationAnalyzer
except ImportError:
    from stock_analyzer import StockCorrelationAnalyzer

warnings.filterwarnings('ignore')

# Initialize the analyzer
print("🚀 Initializing Stock Correlation Analyzer...")
analyzer = StockCorrelationAnalyzer(fast_mode=True)

# Initialize fast mode
if not analyzer.initialize_fast_mode():
    print("❌ Failed to initialize analyzer!")
    exit(1)

print("✅ Analyzer ready!")

# Initialize Dash app
app = dash.Dash(__name__)
app.title = "🔥 Stock Correlation Dashboard"

# Define the layout
app.layout = html.Div([
    # Header
    html.Div([
        html.H1("🔥 Stock Correlation Analysis Dashboard", 
                style={'textAlign': 'center', 'color': '#2E86AB', 'marginBottom': '30px'}),
        html.P("Interactive correlation analysis with real-time visualizations", 
               style={'textAlign': 'center', 'color': '#666', 'fontSize': '16px'})
    ]),
    
    # Main content area
    html.Div([
        # Left sidebar - Controls
        html.Div([
            html.H3("📊 Analysis Controls", style={'color': '#2E86AB', 'marginBottom': '20px'}),
            
            # Analysis type selection
            html.Label("Analysis Type:", style={'fontWeight': 'bold', 'marginTop': '20px'}),
            dcc.RadioItems(
                id='analysis-type',
                options=[
                    {'label': '🎯 Pairwise Correlation', 'value': 'pairwise'},
                    {'label': '🔥 Correlation Heatmap', 'value': 'heatmap'},
                    {'label': '📈 Time Series Comparison', 'value': 'timeseries'},
                    {'label': '📊 Statistical Screener', 'value': 'screener'},
                    {'label': '📦 Distribution Analysis', 'value': 'distribution'},
                    {'label': '🔗 Joint Plot Analysis', 'value': 'jointplot'},
                    {'label': '📈 Volume Analysis', 'value': 'volume'}
                ],
                value='pairwise',
                style={'marginBottom': '20px'}
            ),
            
            # Stock selection for pairwise
            html.Div([
                html.Label("Select Stocks:", style={'fontWeight': 'bold'}),
                html.Div([
                    html.Label("Stock 1:", style={'marginTop': '10px'}),
                    dcc.Dropdown(
                        id='stock1-dropdown',
                        placeholder="Select first stock...",
                        style={'marginBottom': '10px'},
                        searchable=True,
                        clearable=True
                    ),
                    html.Label("Stock 2:", style={'marginTop': '10px'}),
                    dcc.Dropdown(
                        id='stock2-dropdown',
                        placeholder="Select second stock...",
                        style={'marginBottom': '10px'},
                        searchable=True,
                        clearable=True
                    )
                ])
            ], id='pairwise-controls'),
            
            # Stock selection for heatmap
            html.Div([
                html.Label("Select Stocks for Heatmap:", style={'fontWeight': 'bold'}),
                dcc.Dropdown(
                    id='heatmap-stocks',
                    placeholder="Select stocks (multiple)...",
                    multi=True,
                    style={'marginBottom': '10px'}
                ),
                html.Label("Max Stocks:", style={'marginTop': '10px'}),
                dcc.Slider(
                    id='max-stocks-slider',
                    min=5,
                    max=50,
                    step=5,
                    value=20,
                    marks={i: str(i) for i in range(5, 51, 5)},
                    tooltip={"placement": "bottom", "always_visible": True}
                )
            ], id='heatmap-controls', style={'display': 'none'}),
            
            # Statistical screener controls
            html.Div([
                html.Label("Screening Criteria:", style={'fontWeight': 'bold'}),
                html.Label("Min Correlation:", style={'marginTop': '10px'}),
                dcc.Slider(
                    id='min-correlation-slider',
                    min=-1, max=1, step=0.1, value=0.3,
                    marks={i/10: f'{i/10:.1f}' for i in range(-10, 11, 2)},
                    tooltip={"placement": "bottom", "always_visible": True}
                ),
                html.Label("Min Volatility:", style={'marginTop': '10px'}),
                dcc.Slider(
                    id='min-volatility-slider',
                    min=0, max=0.1, step=0.01, value=0.02,
                    marks={i/100: f'{i/100:.2f}' for i in range(0, 11, 2)},
                    tooltip={"placement": "bottom", "always_visible": True}
                ),
                html.Label("Max Stocks to Show:", style={'marginTop': '10px'}),
                dcc.Slider(
                    id='screener-max-stocks',
                    min=10, max=100, step=10, value=50,
                    marks={i: str(i) for i in range(10, 101, 20)},
                    tooltip={"placement": "bottom", "always_visible": True}
                )
            ], id='screener-controls', style={'display': 'none'}),
            
            # Distribution analysis controls
            html.Div([
                html.Label("Select Stocks for Distribution:", style={'fontWeight': 'bold'}),
                dcc.Dropdown(
                    id='distribution-stocks',
                    placeholder="Select stocks (multiple)...",
                    multi=True,
                    style={'marginBottom': '10px'}
                ),
                html.Label("Analysis Type:", style={'marginTop': '10px'}),
                dcc.RadioItems(
                    id='distribution-type',
                    options=[
                        {'label': 'Box Plot', 'value': 'box'},
                        {'label': 'Violin Plot', 'value': 'violin'},
                        {'label': 'Histogram', 'value': 'histogram'},
                        {'label': 'Density Plot', 'value': 'density'}
                    ],
                    value='box',
                    style={'marginBottom': '10px'}
                )
            ], id='distribution-controls', style={'display': 'none'}),
            
            # Joint plot controls
            html.Div([
                html.Label("Joint Plot Variables:", style={'fontWeight': 'bold'}),
                html.Label("X Variable:", style={'marginTop': '10px'}),
                dcc.Dropdown(
                    id='jointplot-x',
                    options=[
                        {'label': 'Daily Returns', 'value': 'returns'},
                        {'label': 'Volume', 'value': 'volume'},
                        {'label': 'Volatility', 'value': 'volatility'},
                        {'label': 'Price', 'value': 'price'}
                    ],
                    value='returns',
                    style={'marginBottom': '10px'}
                ),
                html.Label("Y Variable:", style={'marginTop': '10px'}),
                dcc.Dropdown(
                    id='jointplot-y',
                    options=[
                        {'label': 'Daily Returns', 'value': 'returns'},
                        {'label': 'Volume', 'value': 'volume'},
                        {'label': 'Volatility', 'value': 'volatility'},
                        {'label': 'Price', 'value': 'price'}
                    ],
                    value='volatility',
                    style={'marginBottom': '10px'}
                ),
                html.Label("Plot Type:", style={'marginTop': '10px'}),
                dcc.RadioItems(
                    id='jointplot-type',
                    options=[
                        {'label': 'Scatter', 'value': 'scatter'},
                        {'label': 'Hexbin', 'value': 'hex'},
                        {'label': 'KDE', 'value': 'kde'},
                        {'label': 'Regression', 'value': 'reg'}
                    ],
                    value='hex',
                    style={'marginBottom': '10px'}
                )
            ], id='jointplot-controls', style={'display': 'none'}),
            
            # Volume analysis controls
            html.Div([
                html.Label("Volume Analysis:", style={'fontWeight': 'bold'}),
                html.Label("Select Stocks:", style={'marginTop': '10px'}),
                dcc.Dropdown(
                    id='volume-stocks',
                    placeholder="Select stocks (multiple)...",
                    multi=True,
                    style={'marginBottom': '10px'}
                ),
                html.Label("Analysis Type:", style={'marginTop': '10px'}),
                dcc.RadioItems(
                    id='volume-analysis-type',
                    options=[
                        {'label': 'Volume vs Returns', 'value': 'volume_returns'},
                        {'label': 'Volume Correlation', 'value': 'volume_corr'},
                        {'label': 'Volume Distribution', 'value': 'volume_dist'},
                        {'label': 'Volume Time Series', 'value': 'volume_ts'}
                    ],
                    value='volume_returns',
                    style={'marginBottom': '10px'}
                )
            ], id='volume-controls', style={'display': 'none'}),
            
            # Correlation method selection
            html.Label("Correlation Method:", style={'fontWeight': 'bold', 'marginTop': '20px'}),
            dcc.Dropdown(
                id='correlation-method',
                options=[
                    {'label': 'Pearson (Linear)', 'value': 'pearson'},
                    {'label': 'Kendall (Rank)', 'value': 'kendall'},
                    {'label': 'Spearman (Rank)', 'value': 'spearman'}
                ],
                value='pearson',
                style={'marginBottom': '20px'}
            ),
            
            # Date range selection
            html.Label("Date Range:", style={'fontWeight': 'bold'}),
            dcc.DatePickerRange(
                id='date-range',
                start_date=analyzer.returns_pivot.index.min().date() if analyzer.returns_pivot is not None else datetime(2020, 1, 1).date(),
                end_date=analyzer.returns_pivot.index.max().date() if analyzer.returns_pivot is not None else datetime.now().date(),
                display_format='YYYY-MM-DD',
                style={'marginBottom': '20px'}
            ),
            
            # Update button
            html.Button('🔄 Update Analysis', id='update-button', n_clicks=0,
                       style={'backgroundColor': '#2E86AB', 'color': 'white', 'border': 'none',
                              'padding': '10px 20px', 'borderRadius': '5px', 'cursor': 'pointer',
                              'fontSize': '16px', 'width': '100%', 'marginTop': '20px'})
            
        ], style={'width': '30%', 'display': 'inline-block', 'verticalAlign': 'top',
                  'padding': '20px', 'backgroundColor': '#f8f9fa', 'borderRadius': '10px',
                  'marginRight': '20px', 'height': 'fit-content'}),
        
        # Right side - Visualizations
        html.Div([
            # Loading indicator
            dcc.Loading(
                id="loading",
                type="default",
                children=[
                    # Main plot area
                    html.Div(id='main-plot', style={'marginBottom': '30px'}),
                    
                    # Statistics panel
                    html.Div(id='stats-panel', style={'marginBottom': '30px'}),
                    
                    # Data summary
                    html.Div(id='data-summary')
                ]
            )
        ], style={'width': '65%', 'display': 'inline-block', 'verticalAlign': 'top'})
    ], style={'display': 'flex', 'marginTop': '20px'}),
    
    # Footer
    html.Div([
        html.Hr(),
        html.P("Swiss Data Explorers 2025 - Interactive Stock Correlation Analysis",
               style={'textAlign': 'center', 'color': '#666', 'fontSize': '14px'})
    ], style={'marginTop': '50px'})
])

# Callback to initialize stock dropdowns when app starts
@app.callback(
    [Output('stock1-dropdown', 'options'),
     Output('stock2-dropdown', 'options'),
     Output('heatmap-stocks', 'options'),
     Output('distribution-stocks', 'options'),
     Output('volume-stocks', 'options')],
    [Input('analysis-type', 'value')],
    prevent_initial_call=False
)
def initialize_stock_options(analysis_type):
    """Initialize stock dropdown options"""
    if analyzer.tickers is None:
        print("⚠️ No tickers available")
        return [], [], [], [], []
    
    # Create options for dropdowns
    stock_options = [{'label': ticker, 'value': ticker} for ticker in analyzer.tickers]
    print(f"✅ Initialized {len(stock_options)} stock options")
    
    return stock_options, stock_options, stock_options, stock_options, stock_options

# Callback to show/hide controls based on analysis type
@app.callback(
    [Output('pairwise-controls', 'style'),
     Output('heatmap-controls', 'style'),
     Output('screener-controls', 'style'),
     Output('distribution-controls', 'style'),
     Output('jointplot-controls', 'style'),
     Output('volume-controls', 'style')],
    [Input('analysis-type', 'value')]
)
def toggle_controls(analysis_type):
    styles = [
        {'display': 'none'},  # pairwise-controls
        {'display': 'none'},  # heatmap-controls
        {'display': 'none'},  # screener-controls
        {'display': 'none'},  # distribution-controls
        {'display': 'none'},  # jointplot-controls
        {'display': 'none'}   # volume-controls
    ]
    
    if analysis_type == 'pairwise':
        styles[0] = {'display': 'block'}
    elif analysis_type == 'heatmap':
        styles[1] = {'display': 'block'}
    elif analysis_type == 'screener':
        styles[2] = {'display': 'block'}
    elif analysis_type == 'distribution':
        styles[3] = {'display': 'block'}
    elif analysis_type == 'jointplot':
        styles[4] = {'display': 'block'}
    elif analysis_type == 'volume':
        styles[5] = {'display': 'block'}
    elif analysis_type == 'timeseries':
        styles[0] = {'display': 'block'}  # Use pairwise controls for timeseries
    
    return styles

# Main callback for analysis
@app.callback(
    [Output('main-plot', 'children'),
     Output('stats-panel', 'children'),
     Output('data-summary', 'children')],
    [Input('update-button', 'n_clicks')],
    [State('analysis-type', 'value'),
     State('stock1-dropdown', 'value'),
     State('stock2-dropdown', 'value'),
     State('heatmap-stocks', 'value'),
     State('max-stocks-slider', 'value'),
     State('correlation-method', 'value'),
     State('date-range', 'start_date'),
     State('date-range', 'end_date'),
     State('min-correlation-slider', 'value'),
     State('min-volatility-slider', 'value'),
     State('screener-max-stocks', 'value'),
     State('distribution-stocks', 'value'),
     State('distribution-type', 'value'),
     State('jointplot-x', 'value'),
     State('jointplot-y', 'value'),
     State('jointplot-type', 'value'),
     State('volume-stocks', 'value'),
     State('volume-analysis-type', 'value')]
)
def update_analysis(n_clicks, analysis_type, stock1, stock2, heatmap_stocks, max_stocks, 
                   correlation_method, start_date, end_date, min_corr, min_vol, screener_max,
                   dist_stocks, dist_type, joint_x, joint_y, joint_type, vol_stocks, vol_type):
    
    if analyzer.returns_pivot is None:
        return html.Div("❌ No data available"), html.Div(), html.Div()
    
    # Filter data by date range
    filtered_data = analyzer.returns_pivot.copy()
    if start_date and end_date:
        filtered_data = filtered_data[(filtered_data.index >= start_date) & 
                                    (filtered_data.index <= end_date)]
    
    if analysis_type == 'pairwise':
        return create_pairwise_analysis(stock1, stock2, filtered_data, correlation_method)
    elif analysis_type == 'heatmap':
        return create_heatmap_analysis(heatmap_stocks, max_stocks, filtered_data, correlation_method)
    elif analysis_type == 'timeseries':
        return create_timeseries_analysis(stock1, stock2, filtered_data)
    elif analysis_type == 'screener':
        return create_screener_analysis(filtered_data, min_corr, min_vol, screener_max, correlation_method)
    elif analysis_type == 'distribution':
        return create_distribution_analysis(dist_stocks, dist_type, filtered_data)
    elif analysis_type == 'jointplot':
        return create_jointplot_analysis(stock1, stock2, joint_x, joint_y, joint_type, filtered_data)
    elif analysis_type == 'volume':
        return create_volume_analysis(vol_stocks, vol_type, filtered_data)
    else:
        return html.Div("Select an analysis type"), html.Div(), html.Div()

def create_pairwise_analysis(stock1, stock2, data, method):
    """Create pairwise correlation analysis"""
    
    if not stock1 or not stock2:
        return html.Div("Please select both stocks"), html.Div(), html.Div()
    
    if stock1 not in data.columns or stock2 not in data.columns:
        return html.Div("One or both stocks not found in data"), html.Div(), html.Div()
    
    # Get data for both stocks
    stock_data = data[[stock1, stock2]].dropna()
    
    if len(stock_data) < 2:
        return html.Div("Not enough data points"), html.Div(), html.Div()
    
    # Calculate correlation
    correlation = stock_data[stock1].corr(stock_data[stock2], method=method)
    
    # Create scatter plot
    fig_scatter = px.scatter(
        stock_data, x=stock1, y=stock2,
        title=f'{stock1} vs {stock2} - Daily Returns',
        labels={stock1: f'{stock1} Daily Returns', stock2: f'{stock2} Daily Returns'},
        trendline='ols'
    )
    fig_scatter.update_layout(height=400)
    
    # Create time series plot
    fig_timeseries = go.Figure()
    fig_timeseries.add_trace(go.Scatter(
        x=stock_data.index, y=stock_data[stock1],
        name=stock1, line=dict(color='blue')
    ))
    fig_timeseries.add_trace(go.Scatter(
        x=stock_data.index, y=stock_data[stock2],
        name=stock2, line=dict(color='red')
    ))
    fig_timeseries.update_layout(
        title=f'{stock1} vs {stock2} - Time Series',
        xaxis_title='Date',
        yaxis_title='Daily Returns',
        height=300
    )
    
    # Create rolling correlation plot
    rolling_corr = stock_data[stock1].rolling(window=252).corr(stock_data[stock2])
    fig_rolling = go.Figure()
    fig_rolling.add_trace(go.Scatter(
        x=rolling_corr.index, y=rolling_corr.values,
        name='Rolling Correlation (1 Year)',
        line=dict(color='green')
    ))
    fig_rolling.update_layout(
        title=f'{stock1} vs {stock2} - Rolling Correlation',
        xaxis_title='Date',
        yaxis_title='Correlation',
        height=300
    )
    
    # Statistics panel
    stats = html.Div([
        html.H4("📊 Correlation Statistics", style={'color': '#2E86AB'}),
        html.P(f"Correlation ({method.title()}): {correlation:.4f}"),
        html.P(f"Data Points: {len(stock_data):,}"),
        html.P(f"Period: {stock_data.index.min().date()} to {stock_data.index.max().date()}"),
        html.P(f"{stock1} Mean Return: {stock_data[stock1].mean():.4f}"),
        html.P(f"{stock2} Mean Return: {stock_data[stock2].mean():.4f}"),
        html.P(f"{stock1} Volatility: {stock_data[stock1].std():.4f}"),
        html.P(f"{stock2} Volatility: {stock_data[stock2].std():.4f}")
    ], style={'backgroundColor': '#f8f9fa', 'padding': '15px', 'borderRadius': '5px'})
    
    # Data summary
    summary = html.Div([
        html.H4("📈 Data Summary", style={'color': '#2E86AB'}),
        html.P(f"Total stocks available: {len(analyzer.tickers):,}"),
        html.P(f"Date range: {data.index.min().date()} to {data.index.max().date()}"),
        html.P(f"Analysis method: {method.title()} correlation")
    ], style={'backgroundColor': '#f8f9fa', 'padding': '15px', 'borderRadius': '5px'})
    
    return [
        html.Div([
            dcc.Graph(figure=fig_scatter),
            dcc.Graph(figure=fig_timeseries),
            dcc.Graph(figure=fig_rolling)
        ]),
        stats,
        summary
    ]

def create_heatmap_analysis(selected_stocks, max_stocks, data, method):
    """Create correlation heatmap analysis"""
    
    # Select stocks
    if selected_stocks:
        stocks_to_analyze = selected_stocks
    else:
        # Use top stocks by data availability
        stock_counts = data.count().sort_values(ascending=False)
        stocks_to_analyze = stock_counts.head(max_stocks).index.tolist()
    
    # Filter data
    heatmap_data = data[stocks_to_analyze].dropna()
    
    if len(heatmap_data) < 2:
        return html.Div("Not enough data for heatmap"), html.Div(), html.Div()
    
    # Calculate correlation matrix
    corr_matrix = heatmap_data.corr(method=method)
    
    # Create heatmap
    fig = go.Figure(data=go.Heatmap(
        z=corr_matrix.values,
        x=corr_matrix.columns,
        y=corr_matrix.columns,
        colorscale='RdBu',
        zmid=0,
        text=np.round(corr_matrix.values, 2),
        texttemplate="%{text}",
        textfont={"size": 10},
        hoverongaps=False
    ))
    
    fig.update_layout(
        title=f'Correlation Heatmap ({method.title()}) - {len(stocks_to_analyze)} Stocks',
        height=600,
        xaxis_title="Stocks",
        yaxis_title="Stocks"
    )
    
    # Statistics panel
    stats = html.Div([
        html.H4("🔥 Heatmap Statistics", style={'color': '#2E86AB'}),
        html.P(f"Stocks analyzed: {len(stocks_to_analyze)}"),
        html.P(f"Correlation method: {method.title()}"),
        html.P(f"Data points: {len(heatmap_data):,}"),
        html.P(f"Period: {heatmap_data.index.min().date()} to {heatmap_data.index.max().date()}"),
        html.P(f"Average correlation: {corr_matrix.values[np.triu_indices_from(corr_matrix.values, k=1)].mean():.4f}")
    ], style={'backgroundColor': '#f8f9fa', 'padding': '15px', 'borderRadius': '5px'})
    
    # Data summary
    summary = html.Div([
        html.H4("📊 Heatmap Summary", style={'color': '#2E86AB'}),
        html.P(f"Selected stocks: {', '.join(stocks_to_analyze[:10])}{'...' if len(stocks_to_analyze) > 10 else ''}"),
        html.P(f"Matrix size: {corr_matrix.shape[0]} × {corr_matrix.shape[1]}"),
        html.P(f"Total correlations: {len(corr_matrix.values[np.triu_indices_from(corr_matrix.values, k=1)])}")
    ], style={'backgroundColor': '#f8f9fa', 'padding': '15px', 'borderRadius': '5px'})
    
    return [
        dcc.Graph(figure=fig),
        stats,
        summary
    ]

def create_timeseries_analysis(stock1, stock2, data):
    """Create time series comparison analysis"""
    
    if not stock1 or not stock2:
        return html.Div("Please select both stocks"), html.Div(), html.Div()
    
    if stock1 not in data.columns or stock2 not in data.columns:
        return html.Div("One or both stocks not found in data"), html.Div(), html.Div()
    
    # Get data
    stock_data = data[[stock1, stock2]].dropna()
    
    # Create cumulative returns plot
    cum_returns = (1 + stock_data).cumprod()
    
    fig_cum = go.Figure()
    fig_cum.add_trace(go.Scatter(
        x=cum_returns.index, y=cum_returns[stock1],
        name=f'{stock1} (Cumulative)',
        line=dict(color='blue')
    ))
    fig_cum.add_trace(go.Scatter(
        x=cum_returns.index, y=cum_returns[stock2],
        name=f'{stock2} (Cumulative)',
        line=dict(color='red')
    ))
    fig_cum.update_layout(
        title=f'{stock1} vs {stock2} - Cumulative Returns',
        xaxis_title='Date',
        yaxis_title='Cumulative Return',
        height=400
    )
    
    # Create volatility comparison
    rolling_vol = stock_data.rolling(window=252).std()
    
    fig_vol = go.Figure()
    fig_vol.add_trace(go.Scatter(
        x=rolling_vol.index, y=rolling_vol[stock1],
        name=f'{stock1} Volatility',
        line=dict(color='blue')
    ))
    fig_vol.add_trace(go.Scatter(
        x=rolling_vol.index, y=rolling_vol[stock2],
        name=f'{stock2} Volatility',
        line=dict(color='red')
    ))
    fig_vol.update_layout(
        title=f'{stock1} vs {stock2} - Rolling Volatility (1 Year)',
        xaxis_title='Date',
        yaxis_title='Volatility',
        height=300
    )
    
    # Statistics panel
    total_return1 = cum_returns[stock1].iloc[-1] - 1
    total_return2 = cum_returns[stock2].iloc[-1] - 1
    
    stats = html.Div([
        html.H4("📈 Time Series Statistics", style={'color': '#2E86AB'}),
        html.P(f"{stock1} Total Return: {total_return1:.2%}"),
        html.P(f"{stock2} Total Return: {total_return2:.2%}"),
        html.P(f"{stock1} Annualized Volatility: {stock_data[stock1].std() * np.sqrt(252):.2%}"),
        html.P(f"{stock2} Annualized Volatility: {stock_data[stock2].std() * np.sqrt(252):.2%}"),
        html.P(f"Period: {stock_data.index.min().date()} to {stock_data.index.max().date()}"),
        html.P(f"Trading days: {len(stock_data):,}")
    ], style={'backgroundColor': '#f8f9fa', 'padding': '15px', 'borderRadius': '5px'})
    
    # Data summary
    summary = html.Div([
        html.H4("📊 Time Series Summary", style={'color': '#2E86AB'}),
        html.P(f"Analysis: Cumulative returns and volatility comparison"),
        html.P(f"Window: 252 trading days (1 year) for rolling calculations"),
        html.P(f"Data quality: {len(stock_data)} valid data points")
    ], style={'backgroundColor': '#f8f9fa', 'padding': '15px', 'borderRadius': '5px'})
    
    return [
        html.Div([
            dcc.Graph(figure=fig_cum),
            dcc.Graph(figure=fig_vol)
        ]),
        stats,
        summary
    ]

def create_screener_analysis(data, min_corr, min_vol, max_stocks, method):
    """Create statistical screener analysis"""
    
    # Calculate statistics for all stocks
    stats_data = []
    
    for ticker in data.columns:
        stock_data = data[ticker].dropna()
        if len(stock_data) < 30:  # Skip stocks with insufficient data
            continue
            
        stats = {
            'Ticker': ticker,
            'Mean_Return': stock_data.mean(),
            'Volatility': stock_data.std(),
            'Sharpe_Ratio': stock_data.mean() / stock_data.std() if stock_data.std() > 0 else 0,
            'Max_Drawdown': (stock_data.cumsum() - stock_data.cumsum().expanding().max()).min(),
            'Data_Points': len(stock_data)
        }
        stats_data.append(stats)
    
    stats_df = pd.DataFrame(stats_data)
    
    # Filter by criteria
    filtered_df = stats_df[
        (stats_df['Volatility'] >= min_vol) &
        (stats_df['Data_Points'] >= 100)
    ].head(max_stocks)
    
    # Create correlation matrix for filtered stocks
    if len(filtered_df) > 1:
        corr_data = data[filtered_df['Ticker']].dropna()
        corr_matrix = corr_data.corr(method=method)
        
        # Find high correlations
        high_corr_pairs = []
        for i in range(len(corr_matrix.columns)):
            for j in range(i+1, len(corr_matrix.columns)):
                corr_val = corr_matrix.iloc[i, j]
                if abs(corr_val) >= min_corr:
                    high_corr_pairs.append({
                        'Stock1': corr_matrix.columns[i],
                        'Stock2': corr_matrix.columns[j],
                        'Correlation': corr_val
                    })
        
        high_corr_df = pd.DataFrame(high_corr_pairs)
        
        # Create visualizations
        fig1 = px.scatter(
            filtered_df, x='Volatility', y='Mean_Return',
            size='Sharpe_Ratio', hover_data=['Ticker', 'Max_Drawdown'],
            title=f'Risk-Return Profile (Min Vol: {min_vol:.3f})'
        )
        
        fig2 = px.bar(
            filtered_df.head(20), x='Ticker', y='Sharpe_Ratio',
            title='Top 20 Stocks by Sharpe Ratio'
        )
        
        if len(high_corr_df) > 0:
            fig3 = px.bar(
                high_corr_df.head(20), x='Correlation', y='Stock1',
                color='Correlation', title=f'High Correlation Pairs (≥{min_corr:.1f})'
            )
        else:
            fig3 = go.Figure().add_annotation(
                text=f"No pairs found with correlation ≥ {min_corr:.1f}",
                xref="paper", yref="paper", x=0.5, y=0.5, showarrow=False
            )
        
        # Statistics panel
        stats = html.Div([
            html.H4("📊 Screener Statistics", style={'color': '#2E86AB'}),
            html.P(f"Stocks analyzed: {len(stats_df):,}"),
            html.P(f"Stocks meeting criteria: {len(filtered_df):,}"),
            html.P(f"High correlation pairs: {len(high_corr_df):,}"),
            html.P(f"Average volatility: {filtered_df['Volatility'].mean():.4f}"),
            html.P(f"Average Sharpe ratio: {filtered_df['Sharpe_Ratio'].mean():.4f}"),
            html.P(f"Correlation method: {method.title()}")
        ], style={'backgroundColor': '#f8f9fa', 'padding': '15px', 'borderRadius': '5px'})
        
        # Data summary
        summary = html.Div([
            html.H4("📈 Screener Summary", style={'color': '#2E86AB'}),
            html.P(f"Min volatility threshold: {min_vol:.3f}"),
            html.P(f"Min correlation threshold: {min_corr:.1f}"),
            html.P(f"Max stocks displayed: {max_stocks}"),
            html.P(f"Date range: {data.index.min().date()} to {data.index.max().date()}")
        ], style={'backgroundColor': '#f8f9fa', 'padding': '15px', 'borderRadius': '5px'})
        
        return [
            html.Div([
                dcc.Graph(figure=fig1),
                dcc.Graph(figure=fig2),
                dcc.Graph(figure=fig3)
            ]),
            stats,
            summary
        ]
    else:
        return html.Div("Not enough stocks meet the criteria"), html.Div(), html.Div()

def create_distribution_analysis(selected_stocks, dist_type, data):
    """Create distribution analysis"""
    
    if not selected_stocks:
        # Use top stocks by data availability
        stock_counts = data.count().sort_values(ascending=False)
        selected_stocks = stock_counts.head(10).index.tolist()
    
    # Filter data
    dist_data = data[selected_stocks].dropna()
    
    if len(dist_data) < 2:
        return html.Div("Not enough data for distribution analysis"), html.Div(), html.Div()
    
    # Create distribution plots
    if dist_type == 'box':
        fig = go.Figure()
        for stock in selected_stocks:
            fig.add_trace(go.Box(y=dist_data[stock], name=stock))
        fig.update_layout(title='Box Plot of Daily Returns', yaxis_title='Daily Returns')
        
    elif dist_type == 'violin':
        fig = go.Figure()
        for stock in selected_stocks:
            fig.add_trace(go.Violin(y=dist_data[stock], name=stock, box_visible=True))
        fig.update_layout(title='Violin Plot of Daily Returns', yaxis_title='Daily Returns')
        
    elif dist_type == 'histogram':
        fig = go.Figure()
        for stock in selected_stocks:
            fig.add_trace(go.Histogram(x=dist_data[stock], name=stock, opacity=0.7))
        fig.update_layout(title='Histogram of Daily Returns', xaxis_title='Daily Returns', barmode='overlay')
        
    elif dist_type == 'density':
        fig = go.Figure()
        for stock in selected_stocks:
            # Create density plot using histogram
            hist, bins = np.histogram(dist_data[stock].dropna(), bins=50, density=True)
            fig.add_trace(go.Scatter(x=bins[:-1], y=hist, mode='lines', name=stock, fill='tonexty'))
        fig.update_layout(title='Density Plot of Daily Returns', xaxis_title='Daily Returns', yaxis_title='Density')
    
    # Statistics panel
    stats_data = []
    for stock in selected_stocks:
        stock_data = dist_data[stock].dropna()
        stats_data.append({
            'Stock': stock,
            'Mean': stock_data.mean(),
            'Std': stock_data.std(),
            'Skewness': stock_data.skew(),
            'Kurtosis': stock_data.kurtosis(),
            'Min': stock_data.min(),
            'Max': stock_data.max()
        })
    
    stats_df = pd.DataFrame(stats_data)
    
    stats = html.Div([
        html.H4("📊 Distribution Statistics", style={'color': '#2E86AB'}),
        html.P(f"Stocks analyzed: {len(selected_stocks)}"),
        html.P(f"Data points per stock: {len(dist_data):,}"),
        html.P(f"Average skewness: {stats_df['Skewness'].mean():.4f}"),
        html.P(f"Average kurtosis: {stats_df['Kurtosis'].mean():.4f}"),
        html.P(f"Plot type: {dist_type.title()}")
    ], style={'backgroundColor': '#f8f9fa', 'padding': '15px', 'borderRadius': '5px'})
    
    # Data summary
    summary = html.Div([
        html.H4("📈 Distribution Summary", style={'color': '#2E86AB'}),
        html.P(f"Selected stocks: {', '.join(selected_stocks[:5])}{'...' if len(selected_stocks) > 5 else ''}"),
        html.P(f"Date range: {data.index.min().date()} to {data.index.max().date()}"),
        html.P(f"Analysis type: {dist_type.title()} distribution")
    ], style={'backgroundColor': '#f8f9fa', 'padding': '15px', 'borderRadius': '5px'})
    
    return [
        dcc.Graph(figure=fig),
        stats,
        summary
    ]

def create_jointplot_analysis(stock1, stock2, x_var, y_var, plot_type, data):
    """Create joint plot analysis"""
    
    if not stock1 or not stock2:
        return html.Div("Please select both stocks"), html.Div(), html.Div()
    
    if stock1 not in data.columns or stock2 not in data.columns:
        return html.Div("One or both stocks not found in data"), html.Div(), html.Div()
    
    # Get stock data
    stock_data = data[[stock1, stock2]].dropna()
    
    if len(stock_data) < 2:
        return html.Div("Not enough data for joint plot"), html.Div(), html.Div()
    
    # Prepare data based on variable selection
    if x_var == 'returns':
        x_data = stock_data[stock1]
        x_label = f'{stock1} Daily Returns'
    elif x_var == 'volatility':
        x_data = stock_data[stock1].rolling(30).std()
        x_label = f'{stock1} Rolling Volatility (30d)'
    else:
        x_data = stock_data[stock1]
        x_label = f'{stock1} Data'
    
    if y_var == 'returns':
        y_data = stock_data[stock2]
        y_label = f'{stock2} Daily Returns'
    elif y_var == 'volatility':
        y_data = stock_data[stock2].rolling(30).std()
        y_label = f'{stock2} Rolling Volatility (30d)'
    else:
        y_data = stock_data[stock2]
        y_label = f'{stock2} Data'
    
    # Remove NaN values
    valid_data = pd.DataFrame({'x': x_data, 'y': y_data}).dropna()
    
    if len(valid_data) < 2:
        return html.Div("Not enough valid data for joint plot"), html.Div(), html.Div()
    
    # Create joint plot
    if plot_type == 'scatter':
        fig = px.scatter(valid_data, x='x', y='y', title=f'{x_label} vs {y_label}')
        
    elif plot_type == 'hex':
        fig = go.Figure(data=go.Hexbin(
            x=valid_data['x'], y=valid_data['y'],
            nbinsx=30, nbinsy=30,
            colorscale='Blues'
        ))
        fig.update_layout(title=f'{x_label} vs {y_label} (Hexbin)')
        
    elif plot_type == 'kde':
        # Create KDE plot using histogram2d
        fig = go.Figure(data=go.Histogram2d(
            x=valid_data['x'], y=valid_data['y'],
            nbinsx=30, nbinsy=30,
            colorscale='Blues'
        ))
        fig.update_layout(title=f'{x_label} vs {y_label} (KDE)')
        
    elif plot_type == 'reg':
        fig = px.scatter(valid_data, x='x', y='y', trendline='ols',
                        title=f'{x_label} vs {y_label} (Regression)')
    
    # Calculate correlation
    correlation = valid_data['x'].corr(valid_data['y'])
    
    # Statistics panel
    stats = html.Div([
        html.H4("🔗 Joint Plot Statistics", style={'color': '#2E86AB'}),
        html.P(f"Correlation: {correlation:.4f}"),
        html.P(f"Data points: {len(valid_data):,}"),
        html.P(f"X variable: {x_label}"),
        html.P(f"Y variable: {y_label}"),
        html.P(f"Plot type: {plot_type.title()}"),
        html.P(f"X mean: {valid_data['x'].mean():.4f}"),
        html.P(f"Y mean: {valid_data['y'].mean():.4f}")
    ], style={'backgroundColor': '#f8f9fa', 'padding': '15px', 'borderRadius': '5px'})
    
    # Data summary
    summary = html.Div([
        html.H4("📊 Joint Plot Summary", style={'color': '#2E86AB'}),
        html.P(f"Analysis: {stock1} vs {stock2}"),
        html.P(f"Variables: {x_var} vs {y_var}"),
        html.P(f"Date range: {data.index.min().date()} to {data.index.max().date()}"),
        html.P(f"Visualization: {plot_type.title()} plot")
    ], style={'backgroundColor': '#f8f9fa', 'padding': '15px', 'borderRadius': '5px'})
    
    return [
        dcc.Graph(figure=fig),
        stats,
        summary
    ]

def create_volume_analysis(selected_stocks, vol_type, data):
    """Create volume analysis"""
    
    if not selected_stocks:
        # Use top stocks by data availability
        stock_counts = data.count().sort_values(ascending=False)
        selected_stocks = stock_counts.head(5).index.tolist()
    
    # Note: This is a simplified version since we don't have volume data in returns
    # In a real implementation, you'd load volume data separately
    
    if vol_type == 'volume_returns':
        # Simulate volume-returns relationship
        fig = go.Figure()
        for stock in selected_stocks:
            stock_data = data[stock].dropna()
            # Simulate volume as random data for demonstration
            simulated_volume = np.random.lognormal(mean=10, sigma=1, size=len(stock_data))
            fig.add_trace(go.Scatter(
                x=simulated_volume, y=stock_data,
                mode='markers', name=stock,
                opacity=0.6
            ))
        fig.update_layout(
            title='Volume vs Returns (Simulated)',
            xaxis_title='Volume (Simulated)',
            yaxis_title='Daily Returns'
        )
        
    elif vol_type == 'volume_corr':
        # Create correlation matrix for volume (simulated)
        vol_data = pd.DataFrame()
        for stock in selected_stocks:
            stock_data = data[stock].dropna()
            vol_data[stock] = np.random.lognormal(mean=10, sigma=1, size=len(stock_data))
        
        corr_matrix = vol_data.corr()
        
        fig = go.Figure(data=go.Heatmap(
            z=corr_matrix.values,
            x=corr_matrix.columns,
            y=corr_matrix.columns,
            colorscale='RdBu',
            zmid=0
        ))
        fig.update_layout(title='Volume Correlation Matrix (Simulated)')
        
    elif vol_type == 'volume_dist':
        # Volume distribution
        fig = go.Figure()
        for stock in selected_stocks:
            stock_data = data[stock].dropna()
            simulated_volume = np.random.lognormal(mean=10, sigma=1, size=len(stock_data))
            fig.add_trace(go.Histogram(x=simulated_volume, name=stock, opacity=0.7))
        fig.update_layout(
            title='Volume Distribution (Simulated)',
            xaxis_title='Volume',
            barmode='overlay'
        )
        
    elif vol_type == 'volume_ts':
        # Volume time series
        fig = go.Figure()
        for stock in selected_stocks:
            stock_data = data[stock].dropna()
            simulated_volume = np.random.lognormal(mean=10, sigma=1, size=len(stock_data))
            fig.add_trace(go.Scatter(
                x=stock_data.index, y=simulated_volume,
                name=f'{stock} Volume',
                line=dict(width=1)
            ))
        fig.update_layout(
            title='Volume Time Series (Simulated)',
            xaxis_title='Date',
            yaxis_title='Volume'
        )
    
    # Statistics panel
    stats = html.Div([
        html.H4("📈 Volume Analysis Statistics", style={'color': '#2E86AB'}),
        html.P(f"Stocks analyzed: {len(selected_stocks)}"),
        html.P(f"Analysis type: {vol_type.replace('_', ' ').title()}"),
        html.P(f"Note: Volume data is simulated for demonstration"),
        html.P(f"Date range: {data.index.min().date()} to {data.index.max().date()}")
    ], style={'backgroundColor': '#f8f9fa', 'padding': '15px', 'borderRadius': '5px'})
    
    # Data summary
    summary = html.Div([
        html.H4("📊 Volume Summary", style={'color': '#2E86AB'}),
        html.P(f"Selected stocks: {', '.join(selected_stocks)}"),
        html.P(f"Analysis: {vol_type.replace('_', ' ').title()}"),
        html.P(f"Data type: Simulated volume data"),
        html.P(f"Purpose: Demonstrate volume analysis capabilities")
    ], style={'backgroundColor': '#f8f9fa', 'padding': '15px', 'borderRadius': '5px'})
    
    return [
        dcc.Graph(figure=fig),
        stats,
        summary
    ]

if __name__ == '__main__':
    print("🚀 Starting Interactive Dashboard...")
    print("📱 Open your browser to: http://127.0.0.1:8051")
    app.run(debug=True, host='127.0.0.1', port=8051)