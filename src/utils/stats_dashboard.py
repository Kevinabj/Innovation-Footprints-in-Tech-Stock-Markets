#!/usr/bin/env python3
"""
Stock Features Correlation Dashboard
Advanced correlation and distribution analysis using technical features from stock_data_features.csv

Run this script to launch the interactive dashboard:
    python src/utils/stats_dashboard.py

The dashboard will be available at: http://127.0.0.1:8052
"""

import warnings
warnings.filterwarnings('ignore')

# Import necessary libraries
from dash import Dash, dcc, html, Input, Output, State, dash_table
import plotly.graph_objs as go
import plotly.express as px
import pandas as pd
import numpy as np
from datetime import datetime

# Statistical libraries
from scipy import stats
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.preprocessing import PolynomialFeatures
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
from sklearn.model_selection import train_test_split

# Import the stock analyzer (handle both direct script execution and module import)
try:
    from .stock_analyzer import StockCorrelationAnalyzer
except ImportError:
    from stock_analyzer import StockCorrelationAnalyzer

# =============================================================================
# DATA LOADING
# =============================================================================

# Global variables to store loaded data
features_data = None
tickers = None
feature_columns = None
return_features = None
volatility_features = None
momentum_features = None
ma_features = None
volume_features = None
extreme_features = None
other_features = None
feature_pivots = None
available_features = None
feature_categories = None

def load_dashboard_data(max_tickers=None):
    """
    Load and prepare dashboard data with optional ticker filtering.
    
    Parameters:
    -----------
    max_tickers : int, optional
        Maximum number of tickers to load in chronological order (by first appearance).
        If None, loads all tickers.
    """
    global features_data, tickers, feature_columns, return_features, volatility_features
    global momentum_features, ma_features, volume_features, extreme_features, other_features
    global feature_pivots, available_features, feature_categories
    
    print("🚀 Loading Stock Features Data...")
    print("📂 Reading: data/stock_data_features.csv")
    
    import os
    
    # Check if file exists
    if not os.path.exists('data/stock_data_features.csv'):
        print("❌ ERROR: File 'data/stock_data_features.csv' not found!")
        print("   Please ensure:")
        print("   1. You are in the correct working directory (project root)")
        print("   2. The data/ directory exists")
        print("   3. The stock_data_features.csv file exists in the data/ directory")
        print(f"   Current working directory: {os.getcwd()}")
        return False

    try:
        # Load the features dataset
        features_data = pd.read_csv('data/stock_data_features.csv')
        
        if features_data is None or len(features_data) == 0:
            print("❌ ERROR: Loaded data is empty!")
            return False
            
        features_data['Date'] = pd.to_datetime(features_data['Date'])
        
        # Filter tickers by chronological order if specified
        if max_tickers is not None:
            print(f"📊 Filtering to first {max_tickers} tickers by chronological order...")
            
            # Get first appearance date for each ticker
            first_appearance = features_data.groupby('Ticker')['Date'].min().sort_values()
            
            # Select first N tickers
            selected_tickers = first_appearance.head(max_tickers).index.tolist()
            
            # Filter the dataset
            features_data = features_data[features_data['Ticker'].isin(selected_tickers)].copy()
            
            print(f"   ✅ Filtered from {len(first_appearance)} to {len(selected_tickers)} tickers")
            print(f"   📅 Date range of selected tickers: {first_appearance.iloc[0].date()} to {first_appearance.iloc[min(max_tickers-1, len(first_appearance)-1)].date()}")
        
        # Get unique tickers
        tickers = sorted(features_data['Ticker'].unique())
        
        # Get available feature columns (exclude Date, Ticker)
        all_columns = features_data.columns.tolist()
        feature_columns = [col for col in all_columns if col not in ['Date', 'Ticker']]
        
        # Categorize features
        return_features = [col for col in feature_columns if 'return' in col.lower() or col in ['Return', 'Adj_Return', 'Log_Return']]
        volatility_features = [col for col in feature_columns if 'volatility' in col.lower() or 'vol' in col.lower()]
        momentum_features = [col for col in feature_columns if 'momentum' in col.lower()]
        ma_features = [col for col in feature_columns if 'MA_' in col or 'ma_' in col.lower()]
        volume_features = [col for col in feature_columns if 'volume' in col.lower() and col not in ['Extreme_Volume']]
        extreme_features = [col for col in feature_columns if 'extreme' in col.lower()]
        other_features = [col for col in feature_columns if col not in return_features + volatility_features + 
                         momentum_features + ma_features + volume_features + extreme_features]
        
        print(f"✅ Features data loaded!")
        print(f"📊 Tickers: {len(tickers):,}")
        print(f"📅 Date range: {features_data['Date'].min().date()} to {features_data['Date'].max().date()}")
        print(f"🔢 Total features: {len(feature_columns)}")
        print(f"   📈 Return features: {len(return_features)}")
        print(f"   📊 Volatility features: {len(volatility_features)}")
        print(f"   🎯 Momentum features: {len(momentum_features)}")
        print(f"   📉 Moving Average features: {len(ma_features)}")
        print(f"   📦 Volume features: {len(volume_features)}")
        print(f"   ⚡ Extreme features: {len(extreme_features)}")
        
        # Create pivot tables for each feature
        print("\n🔄 Creating pivot tables for all features...")
        feature_pivots = {}
        
        for feature in feature_columns:
            try:
                pivot = features_data.pivot_table(
                    index='Date',
                    columns='Ticker',
                    values=feature
                )
                feature_pivots[feature] = pivot
            except Exception as e:
                print(f"   ⚠️ Could not pivot {feature}: {e}")
        
        print(f"✅ Created {len(feature_pivots)} feature pivot tables")
        
        # Store for easy access
        available_features = list(feature_pivots.keys())
        
        # Feature categories for UI
        feature_categories = {
            'Returns': return_features,
            'Volatility': volatility_features,
            'Momentum': momentum_features,
            'Moving Averages': ma_features,
            'Volume': volume_features,
            'Extreme Events': extreme_features,
            'Other': other_features
        }
        
        print("✅ Dashboard ready!")
        return True
        
    except Exception as e:
        print(f"❌ Error loading features data: {e}")
        print("   Please ensure:")
        print("   1. 'data/stock_data_features.csv' exists")
        print("   2. The file is a valid CSV with required columns")
        print("   3. You have read permissions for the file")
        import traceback
        print("\nFull error traceback:")
        traceback.print_exc()
        return False

# Note: Data is NOT loaded automatically on import.
# You must call load_dashboard_data() explicitly before using the dashboard.
# Example: load_dashboard_data(max_tickers=500)

# =============================================================================
# ANALYSIS FUNCTIONS
# =============================================================================

def create_pairwise_analysis(stock1, stock2, data1, data2, metric1, metric2, method):
    """Create pairwise correlation analysis between two stocks"""
    
    if not stock1 or not stock2:
        return html.Div("Please select both stocks"), html.Div(), html.Div()
    
    if stock1 not in data1.columns or stock2 not in data2.columns:
        return html.Div("One or both stocks not found in data"), html.Div(), html.Div()
    
    # Get data for both stocks with their respective metrics
    stock_data = pd.DataFrame({
        stock1: data1[stock1],
        stock2: data2[stock2]
    }).dropna()
    
    if len(stock_data) < 2:
        return html.Div("Not enough data points"), html.Div(), html.Div()
    
    # Calculate correlation
    correlation = stock_data[stock1].corr(stock_data[stock2], method=method)
    
    # Create scatter plot
    fig_scatter = px.scatter(
        stock_data, x=stock1, y=stock2,
        title=f'{stock1} ({metric1}) vs {stock2} ({metric2})',
        labels={stock1: f'{stock1} {metric1}', stock2: f'{stock2} {metric2}'},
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
        title=f'{stock1} ({metric1}) vs {stock2} ({metric2}) - Time Series',
        xaxis_title='Date',
        yaxis_title=f'{metric1} / {metric2}' if metric1 == metric2 else 'Value',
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
        html.P(f"{stock1} Mean: {stock_data[stock1].mean():.4f}"),
        html.P(f"{stock2} Mean: {stock_data[stock2].mean():.4f}"),
        html.P(f"{stock1} Std Dev: {stock_data[stock1].std():.4f}"),
        html.P(f"{stock2} Std Dev: {stock_data[stock2].std():.4f}")
    ], style={'backgroundColor': '#f8f9fa', 'padding': '15px', 'borderRadius': '5px'})
    
    # Data summary
    summary = html.Div([
        html.H4("📈 Data Summary", style={'color': '#2E86AB'}),
        html.P(f"Metric 1: {metric1} (Stock: {stock1})"),
        html.P(f"Metric 2: {metric2} (Stock: {stock2})"),
        html.P(f"Date range: {stock_data.index.min().date()} to {stock_data.index.max().date()}"),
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

def create_heatmap_analysis(heatmap_type, selected_stocks, single_stock, single_feature, 
                           multi_features, cross_feature_features, max_stocks, method, start_date, end_date):
    """Create correlation heatmap analysis - supports 3 types"""
    
    try:
        if heatmap_type == 'cross_stock':
            # Type 1: Cross-Stock Correlation (single feature across multiple stocks)
            return create_cross_stock_heatmap(selected_stocks, single_feature, max_stocks, method, start_date, end_date)
        
        elif heatmap_type == 'cross_feature':
            # Type 2: Cross-Feature Correlation (multiple features for single stock)
            return create_cross_feature_heatmap(single_stock, cross_feature_features, method, start_date, end_date)
        
        elif heatmap_type == 'multi_feature':
            # Type 3: Multiple Features across Multiple Stocks
            return create_multi_feature_heatmap(selected_stocks, multi_features, max_stocks, method, start_date, end_date)
        
        else:
            return html.Div("Invalid heatmap type"), html.Div(), html.Div()
            
    except Exception as e:
        return html.Div(f"❌ Error: {str(e)}"), html.Div(), html.Div()

def create_cross_stock_heatmap(selected_stocks, feature, max_stocks, method, start_date, end_date):
    """Cross-Stock Correlation: Single feature across multiple stocks"""
    
    if not feature or feature not in feature_pivots:
        return html.Div("Please select a feature"), html.Div(), html.Div()
    
    # Get data for the selected feature
    data = feature_pivots[feature].copy()
    
    # Filter by date range
    if start_date and end_date:
        data = data[(data.index >= start_date) & (data.index <= end_date)]
    
    # Select stocks
    if selected_stocks:
        stocks_to_analyze = [s for s in selected_stocks if s in data.columns]
    else:
        # Use top stocks by data availability
        stock_counts = data.count().sort_values(ascending=False)
        stocks_to_analyze = stock_counts.head(max_stocks).index.tolist()
    
    if len(stocks_to_analyze) < 2:
        return html.Div("Not enough stocks selected"), html.Div(), html.Div()
    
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
        title=f'Cross-Stock Correlation: {feature}<br>({method.title()}) - {len(stocks_to_analyze)} Stocks',
        height=600,
        xaxis_title="Stocks",
        yaxis_title="Stocks"
    )
    
    # Statistics panel
    stats = html.Div([
        html.H4("🔥 Cross-Stock Heatmap Statistics", style={'color': '#2E86AB'}),
        html.P(f"Feature: {feature}"),
        html.P(f"Stocks analyzed: {len(stocks_to_analyze)}"),
        html.P(f"Correlation method: {method.title()}"),
        html.P(f"Data points: {len(heatmap_data):,}"),
        html.P(f"Period: {heatmap_data.index.min().date()} to {heatmap_data.index.max().date()}"),
        html.P(f"Average correlation: {corr_matrix.values[np.triu_indices_from(corr_matrix.values, k=1)].mean():.4f}")
    ], style={'backgroundColor': '#f8f9fa', 'padding': '15px', 'borderRadius': '5px'})
    
    # Data summary
    summary = html.Div([
        html.H4("📊 Summary", style={'color': '#2E86AB'}),
        html.P(f"Analysis: How {feature} correlates across stocks"),
        html.P(f"Stocks: {', '.join(stocks_to_analyze[:5])}{'...' if len(stocks_to_analyze) > 5 else ''}"),
        html.P(f"Matrix size: {corr_matrix.shape[0]} × {corr_matrix.shape[1]}"),
    ], style={'backgroundColor': '#f8f9fa', 'padding': '15px', 'borderRadius': '5px'})
    
    return [dcc.Graph(figure=fig), stats, summary]

def create_cross_feature_heatmap(stock, selected_features, method, start_date, end_date):
    """Cross-Feature Correlation: Selected features for a single stock"""
    
    if not stock:
        return html.Div("Please select a stock"), html.Div(), html.Div()
    
    # Determine which features to use
    if selected_features and len(selected_features) > 0:
        # Use user-selected features
        features_to_analyze = selected_features
    else:
        # Use all available features if none selected
        features_to_analyze = list(feature_pivots.keys())
    
    # Collect feature data for this stock
    stock_features = {}
    for feature_name in features_to_analyze:
        if feature_name in feature_pivots and stock in feature_pivots[feature_name].columns:
            data = feature_pivots[feature_name][stock].copy()
            # Filter by date range
            if start_date and end_date:
                data = data[(data.index >= start_date) & (data.index <= end_date)]
            stock_features[feature_name] = data
    
    if len(stock_features) < 2:
        return html.Div(f"Not enough features for {stock}. Please select at least 2 features or leave empty to use all."), html.Div(), html.Div()
    
    # Create dataframe of all features for this stock
    features_df = pd.DataFrame(stock_features).dropna()
    
    if len(features_df) < 2:
        return html.Div("Not enough data for heatmap"), html.Div(), html.Div()
    
    # Calculate correlation matrix
    corr_matrix = features_df.corr(method=method)
    
    # Create heatmap
    fig = go.Figure(data=go.Heatmap(
        z=corr_matrix.values,
        x=corr_matrix.columns,
        y=corr_matrix.columns,
        colorscale='RdBu',
        zmid=0,
        text=np.round(corr_matrix.values, 2),
        texttemplate="%{text}",
        textfont={"size": 8},
        hoverongaps=False
    ))
    
    # Title based on whether features were selected or all used
    feature_description = f"Selected {len(stock_features)} Features" if selected_features else f"All {len(stock_features)} Features"
    
    fig.update_layout(
        title=f'Cross-Feature Correlation for {stock}<br>({method.title()}) - {feature_description}',
        height=700,
        xaxis_title="Features",
        yaxis_title="Features",
        xaxis={'tickangle': -45}
    )
    
    # Statistics panel
    stats = html.Div([
        html.H4("🔬 Cross-Feature Heatmap Statistics", style={'color': '#2E86AB'}),
        html.P(f"Stock: {stock}"),
        html.P(f"Features analyzed: {len(stock_features)}" + (" (selected)" if selected_features else " (all)")),
        html.P(f"Correlation method: {method.title()}"),
        html.P(f"Data points: {len(features_df):,}"),
        html.P(f"Period: {features_df.index.min().date()} to {features_df.index.max().date()}"),
        html.P(f"Average correlation: {corr_matrix.values[np.triu_indices_from(corr_matrix.values, k=1)].mean():.4f}")
    ], style={'backgroundColor': '#f8f9fa', 'padding': '15px', 'borderRadius': '5px'})
    
    # Data summary
    feature_list = ', '.join(list(stock_features.keys())[:5]) + ('...' if len(stock_features) > 5 else '')
    summary = html.Div([
        html.H4("📊 Summary", style={'color': '#2E86AB'}),
        html.P(f"Analysis: How features correlate within {stock}"),
        html.P(f"Features: {feature_list}"),
        html.P(f"Shows which technical indicators move together"),
        html.P(f"Matrix size: {corr_matrix.shape[0]} × {corr_matrix.shape[1]}"),
    ], style={'backgroundColor': '#f8f9fa', 'padding': '15px', 'borderRadius': '5px'})
    
    return [dcc.Graph(figure=fig), stats, summary]

def create_multi_feature_heatmap(selected_stocks, selected_features, max_stocks, method, start_date, end_date):
    """Multiple Features across Multiple Stocks"""
    
    if not selected_features or len(selected_features) < 2:
        return html.Div("Please select at least 2 features"), html.Div(), html.Div()
    
    # Select stocks
    if not selected_stocks:
        # Use first feature to determine top stocks
        first_feature = selected_features[0]
        if first_feature in feature_pivots:
            data = feature_pivots[first_feature]
            stock_counts = data.count().sort_values(ascending=False)
            selected_stocks = stock_counts.head(min(10, max_stocks)).index.tolist()
        else:
            return html.Div("Feature not found"), html.Div(), html.Div()
    
    # Build combined data: Stock_Feature combinations
    combined_data = {}
    for stock in selected_stocks:
        for feature in selected_features:
            if feature in feature_pivots and stock in feature_pivots[feature].columns:
                data = feature_pivots[feature][stock].copy()
                # Filter by date range
                if start_date and end_date:
                    data = data[(data.index >= start_date) & (data.index <= end_date)]
                combined_data[f"{stock}_{feature}"] = data
    
    if len(combined_data) < 2:
        return html.Div("Not enough data for heatmap"), html.Div(), html.Div()
    
    # Create dataframe
    combined_df = pd.DataFrame(combined_data).dropna()
    
    if len(combined_df) < 2:
        return html.Div("Not enough overlapping data"), html.Div(), html.Div()
    
    # Calculate correlation matrix
    corr_matrix = combined_df.corr(method=method)
    
    # Create heatmap
    fig = go.Figure(data=go.Heatmap(
        z=corr_matrix.values,
        x=corr_matrix.columns,
        y=corr_matrix.columns,
        colorscale='RdBu',
        zmid=0,
        text=np.round(corr_matrix.values, 2),
        texttemplate="%{text}",
        textfont={"size": 6},
        hoverongaps=False
    ))
    
    fig.update_layout(
        title=f'Multi-Feature Correlation<br>{len(selected_stocks)} Stocks × {len(selected_features)} Features ({method.title()})',
        height=800,
        xaxis_title="Stock_Feature",
        yaxis_title="Stock_Feature",
        xaxis={'tickangle': -90}
    )
    
    # Statistics panel
    stats = html.Div([
        html.H4("🎯 Multi-Feature Heatmap Statistics", style={'color': '#2E86AB'}),
        html.P(f"Stocks: {len(selected_stocks)}"),
        html.P(f"Features: {len(selected_features)}"),
        html.P(f"Total combinations: {len(combined_data)}"),
        html.P(f"Correlation method: {method.title()}"),
        html.P(f"Data points: {len(combined_df):,}"),
        html.P(f"Period: {combined_df.index.min().date()} to {combined_df.index.max().date()}"),
        html.P(f"Average correlation: {corr_matrix.values[np.triu_indices_from(corr_matrix.values, k=1)].mean():.4f}")
    ], style={'backgroundColor': '#f8f9fa', 'padding': '15px', 'borderRadius': '5px'})
    
    # Data summary
    summary = html.Div([
        html.H4("📊 Summary", style={'color': '#2E86AB'}),
        html.P(f"Analysis: Correlations across stocks and features"),
        html.P(f"Stocks: {', '.join(selected_stocks[:3])}{'...' if len(selected_stocks) > 3 else ''}"),
        html.P(f"Features: {', '.join(selected_features[:3])}{'...' if len(selected_features) > 3 else ''}"),
        html.P(f"Matrix size: {corr_matrix.shape[0]} × {corr_matrix.shape[1]}"),
    ], style={'backgroundColor': '#f8f9fa', 'padding': '15px', 'borderRadius': '5px'})
    
    return [dcc.Graph(figure=fig), stats, summary]

def create_timeseries_analysis(stock1, stock2, data1, data2, metric1, metric2):
    """Create time series comparison analysis"""
    
    if not stock1 or not stock2:
        return html.Div("Please select both stocks"), html.Div(), html.Div()
    
    if stock1 not in data1.columns or stock2 not in data2.columns:
        return html.Div("One or both stocks not found in data"), html.Div(), html.Div()
    
    # Get data for both stocks with their respective metrics
    stock_data = pd.DataFrame({
        stock1: data1[stock1],
        stock2: data2[stock2]
    }).dropna()
    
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
        title=f'{stock1} ({metric1}) vs {stock2} ({metric2}) - Cumulative Growth',
        xaxis_title='Date',
        yaxis_title='Cumulative Growth' if metric1 == metric2 == 'Returns' else 'Normalized Value',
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
        title=f'{stock1} ({metric1}) vs {stock2} ({metric2}) - Rolling Std Dev (1 Year)',
        xaxis_title='Date',
        yaxis_title='Rolling Standard Deviation',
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
        html.P(f"Variable 1: {stock1} {metric1}"),
        html.P(f"Variable 2: {stock2} {metric2}"),
        html.P(f"Analysis: Cumulative growth and rolling standard deviation"),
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

print("✅ Analysis functions loaded!")

# =============================================================================
# CREATE DASH APP
# =============================================================================

app = Dash(__name__)
app.title = "🧩 Stock Features Correlation Dashboard"

# Define the layout
app.layout = html.Div([
    # Header
    html.Div([
        html.H1("🧩 Stock Features Correlation Dashboard", 
                style={'textAlign': 'center', 'color': '#2E86AB', 'marginBottom': '30px'}),
        html.P("Advanced correlation and distribution analysis using technical features", 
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
                    {'label': '📈 Time Series Comparison', 'value': 'timeseries'}
                ],
                value='heatmap',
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
                ]),
                
                # Metric selection
                html.Hr(style={'marginTop': '15px', 'marginBottom': '15px'}),
                html.Label("Metrics to Analyze:", style={'fontWeight': 'bold'}),
                html.Div([
                    html.Label("Metric for Stock 1:", style={'marginTop': '10px', 'fontSize': '12px'}),
                    dcc.Dropdown(
                        id='metric1-dropdown',
                        placeholder="Select metric...",
                        value='Returns',
                        style={'marginBottom': '10px'},
                        searchable=True
                    ),
                    html.Label("Metric for Stock 2:", style={'marginTop': '10px', 'fontSize': '12px'}),
                    dcc.Dropdown(
                        id='metric2-dropdown',
                        placeholder="Select metric...",
                        value='Returns',
                        style={'marginBottom': '10px'},
                        searchable=True
                    )
                ])
            ], id='pairwise-controls'),
            
            # Stock and Feature selection for heatmap
            html.Div([
                html.Label("Heatmap Type:", style={'fontWeight': 'bold'}),
                dcc.RadioItems(
                    id='heatmap-type',
                    options=[
                        {'label': '📊 Cross-Stock (single feature)', 'value': 'cross_stock'},
                        {'label': '🔬 Cross-Feature (single stock)', 'value': 'cross_feature'},
                        {'label': '🎯 Multiple Features (multiple stocks)', 'value': 'multi_feature'}
                    ],
                    value='cross_stock',
                    style={'marginBottom': '15px'}
                ),
                
                html.Div([
                    html.Label("Select Feature:", style={'marginTop': '10px'}),
                    dcc.Dropdown(
                        id='heatmap-feature',
                        placeholder="Select feature...",
                        style={'marginBottom': '10px'}
                    ),
                ], id='single-feature-control'),
                
                html.Div([
                    html.Label("Select Features (multiple):", style={'marginTop': '10px'}),
                    dcc.Dropdown(
                        id='heatmap-features',
                        placeholder="Select features...",
                        multi=True,
                        style={'marginBottom': '10px'}
                    ),
                ], id='multi-feature-control', style={'display': 'none'}),
                
                html.Div([
                    html.Label("Select Single Stock:", style={'marginTop': '10px'}),
                    dcc.Dropdown(
                        id='heatmap-single-stock',
                        placeholder="Select stock...",
                        style={'marginBottom': '10px'},
                        searchable=True
                    ),
                    html.Label("Select Features to Compare:", style={'marginTop': '10px'}),
                    dcc.Dropdown(
                        id='cross-feature-features',
                        placeholder="Select features (leave empty for all)...",
                        multi=True,
                        style={'marginBottom': '10px'}
                    ),
                ], id='single-stock-control', style={'display': 'none'}),
                
                html.Div([
                    html.Label("Select Stocks (multiple):", style={'marginTop': '10px'}),
                    dcc.Dropdown(
                        id='heatmap-stocks',
                        placeholder="Select stocks (multiple)...",
                        multi=True,
                        style={'marginBottom': '10px'}
                    ),
                ], id='multi-stock-control'),
                
                html.Label("Max Stocks:", style={'marginTop': '10px'}),
                dcc.Slider(
                    id='max-stocks-slider',
                    min=5,
                    max=50,
                    step=5,
                    value=20,
                    marks={i: str(i) for i in range(5, 51, 10)},
                    tooltip={"placement": "bottom", "always_visible": True}
                )
            ], id='heatmap-controls', style={'display': 'none'}),
            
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
                start_date=features_data['Date'].min().date() if features_data is not None else datetime(2000, 1, 1).date(),
                end_date=features_data['Date'].max().date() if features_data is not None else datetime.now().date(),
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

# =============================================================================
# CALLBACKS
# =============================================================================

# Callback to initialize stock and metric dropdowns when app starts
@app.callback(
    [Output('stock1-dropdown', 'options'),
     Output('stock2-dropdown', 'options'),
     Output('heatmap-stocks', 'options'),
     Output('heatmap-single-stock', 'options'),
     Output('metric1-dropdown', 'options'),
     Output('metric2-dropdown', 'options'),
     Output('heatmap-feature', 'options'),
     Output('heatmap-features', 'options'),
     Output('cross-feature-features', 'options')],
    [Input('analysis-type', 'value')],
    prevent_initial_call=False
)
def initialize_dropdowns(analysis_type):
    """Initialize stock and feature dropdown options"""
    # Check if data has been loaded
    if tickers is None or available_features is None:
        # Return empty options if data not loaded yet
        empty = []
        return empty, empty, empty, empty, empty, empty, empty, empty, empty
    
    # Create options for stock dropdowns
    stock_options = [{'label': ticker, 'value': ticker} for ticker in tickers]
    
    # Create options for feature dropdowns  
    feature_options = [{'label': feature, 'value': feature} for feature in available_features]
    
    return stock_options, stock_options, stock_options, stock_options, feature_options, feature_options, feature_options, feature_options, feature_options

# Callback to show/hide controls based on analysis type
@app.callback(
    [Output('pairwise-controls', 'style'),
     Output('heatmap-controls', 'style')],
    [Input('analysis-type', 'value')]
)
def toggle_controls(analysis_type):
    if analysis_type in ['pairwise', 'timeseries']:
        # Show pairwise controls for these analysis types
        return {'display': 'block'}, {'display': 'none'}
    elif analysis_type == 'heatmap':
        return {'display': 'none'}, {'display': 'block'}
    else:
        return {'display': 'none'}, {'display': 'none'}

# Callback to show/hide heatmap sub-controls based on heatmap type
@app.callback(
    [Output('single-feature-control', 'style'),
     Output('multi-feature-control', 'style'),
     Output('single-stock-control', 'style'),
     Output('multi-stock-control', 'style')],
    [Input('heatmap-type', 'value')]
)
def toggle_heatmap_controls(heatmap_type):
    if heatmap_type == 'cross_stock':
        # Show single feature selector + multi-stock selector, hide others
        return {'display': 'block'}, {'display': 'none'}, {'display': 'none'}, {'display': 'block'}
    elif heatmap_type == 'cross_feature':
        # Show single stock selector + feature multi-selector, hide others
        return {'display': 'none'}, {'display': 'none'}, {'display': 'block'}, {'display': 'none'}
    elif heatmap_type == 'multi_feature':
        # Show multiple features selector + multi-stock selector, hide others
        return {'display': 'none'}, {'display': 'block'}, {'display': 'none'}, {'display': 'block'}
    else:
        return {'display': 'block'}, {'display': 'none'}, {'display': 'none'}, {'display': 'block'}

# Main callback for analysis
@app.callback(
    [Output('main-plot', 'children'),
     Output('stats-panel', 'children'),
     Output('data-summary', 'children')],
    [Input('update-button', 'n_clicks')],
    [State('analysis-type', 'value'),
     State('stock1-dropdown', 'value'),
     State('stock2-dropdown', 'value'),
     State('metric1-dropdown', 'value'),
     State('metric2-dropdown', 'value'),
     State('heatmap-type', 'value'),
     State('heatmap-stocks', 'value'),
     State('heatmap-single-stock', 'value'),
     State('heatmap-feature', 'value'),
     State('heatmap-features', 'value'),
     State('cross-feature-features', 'value'),
     State('max-stocks-slider', 'value'),
     State('correlation-method', 'value'),
     State('date-range', 'start_date'),
     State('date-range', 'end_date')]
)
def update_analysis(n_clicks, analysis_type, stock1, stock2, metric1, metric2, 
                   heatmap_type, heatmap_stocks, heatmap_single_stock, heatmap_feature, heatmap_features,
                   cross_feature_features, max_stocks, correlation_method, start_date, end_date):
    
    # Check if data has been loaded
    if feature_pivots is None or available_features is None or not available_features:
        return (
            html.Div("⚠️ Please load data first by calling stats_dashboard.load_dashboard_data(max_tickers=N)", 
                    style={'color': 'red', 'fontSize': '16px', 'padding': '20px'}),
            html.Div("No data loaded"),
            html.Div("Data not loaded")
        )
    
    # Additional safety check for feature_pivots
    if not feature_pivots or len(feature_pivots) == 0:
        return (
            html.Div("⚠️ No feature data available. Please reload data by calling stats_dashboard.load_dashboard_data(max_tickers=N)", 
                    style={'color': 'red', 'fontSize': '16px', 'padding': '20px'}),
            html.Div("No feature data"),
            html.Div("Feature data empty")
        )
    
    # Get the appropriate data based on selected features
    # Default to first available feature if not specified
    try:
        metric1 = metric1 or available_features[0]
        metric2 = metric2 or available_features[0]
        
        # Get default feature if metric doesn't exist
        default_feature = list(feature_pivots.values())[0] if feature_pivots else None
        if default_feature is None:
            return (
                html.Div("⚠️ No feature data available", style={'color': 'red'}),
                html.Div("No data"),
                html.Div("No data")
            )
        
        # Filter data by date range for the selected features
        data1 = feature_pivots.get(metric1, default_feature).copy()
        data2 = feature_pivots.get(metric2, default_feature).copy()
    except (IndexError, TypeError, KeyError) as e:
        return (
            html.Div(f"⚠️ Error accessing data: {str(e)}. Please reload data.", 
                    style={'color': 'red', 'fontSize': '16px', 'padding': '20px'}),
            html.Div("Data access error"),
            html.Div(f"Error: {str(e)}")
        )
    
    if start_date and end_date:
        data1 = data1[(data1.index >= start_date) & (data1.index <= end_date)]
        data2 = data2[(data2.index >= start_date) & (data2.index <= end_date)]
    
    # For heatmap, handle different types
    if analysis_type == 'heatmap':
        return create_heatmap_analysis(
            heatmap_type, heatmap_stocks, heatmap_single_stock, 
            heatmap_feature, heatmap_features, cross_feature_features,
            max_stocks, correlation_method, start_date, end_date
        )
    
    # For other analyses, use both features
    if analysis_type == 'pairwise':
        return create_pairwise_analysis(stock1, stock2, data1, data2, metric1, metric2, correlation_method)
    elif analysis_type == 'timeseries':
        return create_timeseries_analysis(stock1, stock2, data1, data2, metric1, metric2)
    else:
        return html.Div("Select an analysis type"), html.Div(), html.Div()

print("✅ Callbacks registered!")

# =============================================================================
# RUN THE APP
# =============================================================================

if __name__ == '__main__':
    PORT = 8052
    print("\n" + "="*70)
    print("🚀 Starting Stats Dashboard...")
    print("="*70)
    
    # Load data before starting the server
    import os
    # Change to project root directory if running from script location
    script_dir = os.path.dirname(os.path.abspath(__file__))
    project_root = os.path.abspath(os.path.join(script_dir, '..', '..'))
    os.chdir(project_root)
    print(f"📂 Working directory: {os.getcwd()}")
    
    # Load the dashboard data (None = load all tickers)
    if not load_dashboard_data(max_tickers=None):
        print("❌ Failed to load data. Exiting...")
        exit(1)
    
    print(f"\n📡 Dashboard running on: http://127.0.0.1:{PORT}")
    print(f"📊 Press Ctrl+C to stop the server")
    print("="*70 + "\n")
    
    app.run(debug=False, host='127.0.0.1', port=PORT)