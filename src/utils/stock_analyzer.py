"""
Stock Correlation Analyzer

A class for analyzing stock market correlations with fast mode optimization.
"""

import pandas as pd
import numpy as np
import os
from datetime import datetime
import matplotlib.pyplot as plt
import seaborn as sns
import warnings

warnings.filterwarnings('ignore')


class StockCorrelationAnalyzer:
    """
    A comprehensive stock correlation analyzer with caching support.
    """
    
    def __init__(self, data_path='data/stock_data_clean.csv', fast_mode=False):
        """
        Initialize the Stock Correlation Analyzer
        
        Parameters:
        -----------
        data_path : str
            Path to the stock data CSV file
        fast_mode : bool
            If True, uses cached returns data when available
        """
        self.data_path = data_path
        self.fast_mode = fast_mode
        self.stock_data = None
        self.returns_pivot = None
        self.tickers = None
        self.cache_file = 'data/stock_returns.csv'
        
    def load_data(self):
        """Load stock data from CSV file"""
        try:
            print(f"📂 Loading data from {self.data_path}...")
            self.stock_data = pd.read_csv(self.data_path)
            
            # Convert Date to datetime
            if 'Date' in self.stock_data.columns:
                self.stock_data['Date'] = pd.to_datetime(self.stock_data['Date'])
            
            print(f"✅ Loaded {len(self.stock_data):,} records")
            print(f"📊 Columns: {list(self.stock_data.columns)}")
            print(f"🏢 Tickers: {self.stock_data['Ticker'].nunique():,} unique stocks")
            
            return True
        except Exception as e:
            print(f"❌ Error loading data: {e}")
            return False
    
    def compute_daily_returns(self):
        """Compute daily returns for all stocks"""
        if self.stock_data is None:
            print("⚠️  Data not loaded. Call load_data() first.")
            return False
        
        try:
            print("🔄 Computing daily returns...")
            
            # Sort by ticker and date
            self.stock_data = self.stock_data.sort_values(['Ticker', 'Date'])
            
            # Find the price column (Adj Close or Close)
            price_col = 'Adj Close' if 'Adj Close' in self.stock_data.columns else 'Close'
            
            # Compute returns for each ticker
            self.stock_data['Returns'] = self.stock_data.groupby('Ticker')[price_col].pct_change()
            
            # Create pivot table with dates as index and tickers as columns
            self.returns_pivot = self.stock_data.pivot_table(
                index='Date',
                columns='Ticker',
                values='Returns'
            )
            
            # Store ticker list
            self.tickers = self.returns_pivot.columns.tolist()
            
            print(f"✅ Computed returns for {len(self.tickers):,} stocks")
            print(f"📅 Date range: {self.returns_pivot.index.min().date()} to {self.returns_pivot.index.max().date()}")
            print(f"📊 Shape: {self.returns_pivot.shape}")
            
            return True
        except Exception as e:
            print(f"❌ Error computing returns: {e}")
            return False
    
    def save_returns_data(self, filepath=None):
        """Save returns data to CSV for fast loading"""
        if self.returns_pivot is None:
            print("⚠️  No returns data to save. Compute returns first.")
            return False
        
        try:
            if filepath is None:
                filepath = self.cache_file
            
            # Ensure directory exists
            os.makedirs(os.path.dirname(filepath), exist_ok=True)
            
            print(f"💾 Saving returns data to {filepath}...")
            self.returns_pivot.to_csv(filepath)
            print("✅ Returns data saved successfully!")
            return True
        except Exception as e:
            print(f"❌ Error saving returns data: {e}")
            return False
    
    def load_returns_data(self, filepath=None):
        """Load cached returns data from CSV"""
        if filepath is None:
            filepath = self.cache_file
        
        try:
            if not os.path.exists(filepath):
                print(f"⚠️  Cache file not found: {filepath}")
                return False
            
            print(f"⚡ Loading cached returns from {filepath}...")
            self.returns_pivot = pd.read_csv(filepath, index_col=0, parse_dates=True)
            self.tickers = self.returns_pivot.columns.tolist()
            
            print(f"✅ Loaded returns for {len(self.tickers):,} stocks")
            print(f"📅 Date range: {self.returns_pivot.index.min().date()} to {self.returns_pivot.index.max().date()}")
            
            return True
        except Exception as e:
            print(f"❌ Error loading cached returns: {e}")
            return False
    
    def initialize_fast_mode(self):
        """
        Initialize fast mode - load cached data if available, otherwise compute
        """
        if self.fast_mode:
            # Try to load cached data first
            if self.load_returns_data():
                print("⚡ Fast mode: Using cached data")
                return True
        
        # If fast mode failed or not enabled, compute from scratch
        print("🔄 Computing returns from source data...")
        if not self.load_data():
            return False
        
        if not self.compute_daily_returns():
            return False
        
        # Save for future fast mode usage
        if self.fast_mode:
            self.save_returns_data()
        
        return True
    
    def compute_pairwise_correlation(self, ticker1, ticker2, start_date=None, end_date=None, method='pearson'):
        """
        Compute correlation between two stocks
        
        Parameters:
        -----------
        ticker1, ticker2 : str
            Stock ticker symbols
        start_date, end_date : str or datetime, optional
            Date range for analysis
        method : str
            Correlation method ('pearson', 'kendall', 'spearman')
        
        Returns:
        --------
        float : Correlation coefficient
        """
        if self.returns_pivot is None:
            print("⚠️  Returns data not available.")
            return None
        
        if ticker1 not in self.tickers or ticker2 not in self.tickers:
            print(f"⚠️  One or both tickers not found in data.")
            return None
        
        # Filter by date range if provided
        data = self.returns_pivot[[ticker1, ticker2]].copy()
        if start_date:
            data = data[data.index >= pd.to_datetime(start_date)]
        if end_date:
            data = data[data.index <= pd.to_datetime(end_date)]
        
        # Drop missing values
        data = data.dropna()
        
        if len(data) < 2:
            print("⚠️  Not enough data points for correlation.")
            return None
        
        # Compute correlation
        correlation = data[ticker1].corr(data[ticker2], method=method)
        
        print(f"\n📊 Correlation Analysis:")
        print(f"   {ticker1} vs {ticker2}")
        print(f"   Correlation ({method}): {correlation:.4f}")
        print(f"   Data points: {len(data):,}")
        print(f"   Period: {data.index.min().date()} to {data.index.max().date()}")
        
        return correlation
    
    def plot_pairwise_correlation(self, ticker1, ticker2, start_date=None, end_date=None, method='pearson'):
        """
        Create comprehensive visualization of pairwise correlation
        """
        if self.returns_pivot is None:
            print("⚠️  Returns data not available.")
            return
        
        # Get data
        data = self.returns_pivot[[ticker1, ticker2]].copy()
        if start_date:
            data = data[data.index >= pd.to_datetime(start_date)]
        if end_date:
            data = data[data.index <= pd.to_datetime(end_date)]
        data = data.dropna()
        
        if len(data) < 2:
            print("⚠️  Not enough data for plotting.")
            return
        
        # Compute correlation
        correlation = data[ticker1].corr(data[ticker2], method=method)
        
        # Create figure with subplots
        fig, axes = plt.subplots(2, 2, figsize=(15, 12))
        fig.suptitle(f'{ticker1} vs {ticker2} - Correlation Analysis\nCorrelation: {correlation:.4f}', 
                     fontsize=16, fontweight='bold')
        
        # 1. Scatter plot
        axes[0, 0].scatter(data[ticker1], data[ticker2], alpha=0.5)
        axes[0, 0].set_xlabel(f'{ticker1} Returns')
        axes[0, 0].set_ylabel(f'{ticker2} Returns')
        axes[0, 0].set_title('Scatter Plot')
        axes[0, 0].grid(True, alpha=0.3)
        
        # Add trend line
        z = np.polyfit(data[ticker1], data[ticker2], 1)
        p = np.poly1d(z)
        axes[0, 0].plot(data[ticker1].sort_values(), p(data[ticker1].sort_values()), 
                       "r--", alpha=0.8, linewidth=2)
        
        # 2. Time series
        axes[0, 1].plot(data.index, data[ticker1], label=ticker1, alpha=0.7)
        axes[0, 1].plot(data.index, data[ticker2], label=ticker2, alpha=0.7)
        axes[0, 1].set_xlabel('Date')
        axes[0, 1].set_ylabel('Returns')
        axes[0, 1].set_title('Time Series')
        axes[0, 1].legend()
        axes[0, 1].grid(True, alpha=0.3)
        
        # 3. Rolling correlation
        rolling_corr = data[ticker1].rolling(window=252).corr(data[ticker2])
        axes[1, 0].plot(rolling_corr.index, rolling_corr, color='green')
        axes[1, 0].set_xlabel('Date')
        axes[1, 0].set_ylabel('Rolling Correlation')
        axes[1, 0].set_title('Rolling Correlation (1 Year Window)')
        axes[1, 0].axhline(y=0, color='r', linestyle='--', alpha=0.3)
        axes[1, 0].grid(True, alpha=0.3)
        
        # 4. Distribution comparison
        axes[1, 1].hist(data[ticker1], bins=50, alpha=0.5, label=ticker1, density=True)
        axes[1, 1].hist(data[ticker2], bins=50, alpha=0.5, label=ticker2, density=True)
        axes[1, 1].set_xlabel('Returns')
        axes[1, 1].set_ylabel('Density')
        axes[1, 1].set_title('Distribution Comparison')
        axes[1, 1].legend()
        axes[1, 1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.show()
    
    def create_correlation_heatmap(self, tickers=None, start_date=None, end_date=None, 
                                   method='pearson', figsize=(12, 10)):
        """
        Create correlation heatmap for selected stocks
        
        Parameters:
        -----------
        tickers : list, optional
            List of ticker symbols. If None, uses all tickers (limited to 50)
        start_date, end_date : str or datetime, optional
            Date range for analysis
        method : str
            Correlation method ('pearson', 'kendall', 'spearman')
        figsize : tuple
            Figure size
        """
        if self.returns_pivot is None:
            print("⚠️  Returns data not available.")
            return
        
        # Select tickers
        if tickers is None:
            # Use top 50 stocks by data availability
            stock_counts = self.returns_pivot.count().sort_values(ascending=False)
            tickers = stock_counts.head(50).index.tolist()
            print(f"📊 Using top 50 stocks by data availability")
        
        # Filter by tickers
        data = self.returns_pivot[tickers].copy()
        
        # Filter by date range
        if start_date:
            data = data[data.index >= pd.to_datetime(start_date)]
        if end_date:
            data = data[data.index <= pd.to_datetime(end_date)]
        
        # Drop columns with insufficient data
        data = data.dropna(thresh=len(data) * 0.5, axis=1)
        
        if len(data.columns) < 2:
            print("⚠️  Not enough stocks with sufficient data.")
            return
        
        print(f"🔥 Creating heatmap for {len(data.columns)} stocks...")
        
        # Compute correlation matrix
        corr_matrix = data.corr(method=method)
        
        # Create heatmap
        plt.figure(figsize=figsize)
        sns.heatmap(corr_matrix, annot=True, fmt='.2f', cmap='RdBu_r', 
                   center=0, vmin=-1, vmax=1, square=True, linewidths=0.5,
                   cbar_kws={"shrink": 0.8})
        plt.title(f'Stock Correlation Heatmap ({method.title()})\n{len(data.columns)} Stocks', 
                 fontsize=14, fontweight='bold', pad=20)
        plt.tight_layout()
        plt.show()
        
        print(f"✅ Heatmap created!")
        print(f"   Stocks: {len(data.columns)}")
        print(f"   Period: {data.index.min().date()} to {data.index.max().date()}")
        print(f"   Avg correlation: {corr_matrix.values[np.triu_indices_from(corr_matrix.values, k=1)].mean():.4f}")
    
    def show_data_summary(self):
        """Display summary statistics of the loaded data"""
        if self.returns_pivot is None:
            print("⚠️  No data available.")
            return
        
        print("\n" + "="*60)
        print("📊 DATA SUMMARY")
        print("="*60)
        print(f"Total Stocks: {len(self.tickers):,}")
        print(f"Date Range: {self.returns_pivot.index.min().date()} to {self.returns_pivot.index.max().date()}")
        print(f"Total Trading Days: {len(self.returns_pivot):,}")
        print(f"\nReturns Statistics:")
        print(f"  Mean Daily Return: {self.returns_pivot.mean().mean():.6f}")
        print(f"  Std Dev: {self.returns_pivot.std().mean():.6f}")
        print(f"  Min Return: {self.returns_pivot.min().min():.6f}")
        print(f"  Max Return: {self.returns_pivot.max().max():.6f}")
        print(f"\nData Quality:")
        print(f"  Avg Missing Values per Stock: {self.returns_pivot.isna().sum().mean():.1f}")
        print(f"  % Complete Data: {(1 - self.returns_pivot.isna().sum().mean() / len(self.returns_pivot)) * 100:.1f}%")
        print("="*60 + "\n")

