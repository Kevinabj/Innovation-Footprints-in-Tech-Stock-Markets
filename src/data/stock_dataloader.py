"""
Stock Market Data Loader
=========================

This module provides utilities for loading and managing stock market data
from the Kaggle dataset.

Author: Swiss Data Explorers 2025
"""

import pandas as pd
import numpy as np
import os
from pathlib import Path
from typing import List, Dict, Optional, Union
import kagglehub


class StockDataLoader:
    """
    A class to load and manage stock market data from the Kaggle dataset.
    
    Attributes:
        dataset_path (str): Path to the downloaded dataset
        stocks_path (str): Path to the stocks directory
        available_tickers (List[str]): List of available stock tickers
    """
    
    def __init__(self, use_adapter: bool = True):
        """
        Initialize the StockDataLoader.
        
        Args:
            use_adapter (bool): If True, use KaggleDatasetAdapter for on-demand loading
                               If False, download entire dataset (not recommended)
        """
        self.dataset_name = "jacksoncrow/stock-market-dataset"
        self.use_adapter = use_adapter
        self.dataset_path = None
        self.stocks_path = None
        
        # Common S&P 500 tickers that are likely available
        # This is a subset for quick reference
        self.common_tickers = [
            'AAPL', 'MSFT', 'GOOGL', 'AMZN', 'META', 'NVDA', 'TSLA', 'AMD',
            'JPM', 'BAC', 'WFC', 'GS', 'MS', 'C', 'BLK',
            'JNJ', 'PFE', 'UNH', 'CVS', 'ABBV', 'LLY', 'MRNA',
            'WMT', 'TGT', 'HD', 'NKE', 'MCD', 'SBUX', 'KO',
            'XOM', 'CVX', 'COP', 'SLB',
            'DIS', 'NFLX', 'CMCSA', 'VZ', 'T',
            'BA', 'CAT', 'GE', 'MMM', 'HON'
        ]
        
        print(f"✓ StockDataLoader initialized")
        print(f"  Mode: {'On-demand loading (efficient)' if use_adapter else 'Full download'}")
    
    def load_stock(self, ticker: str, parse_dates: bool = True) -> pd.DataFrame:
        """
        Load data for a single stock ticker.
        
        Args:
            ticker (str): Stock ticker symbol (e.g., 'AAPL')
            parse_dates (bool): If True, convert Date column to datetime
            
        Returns:
            pd.DataFrame: Stock data with Date, Open, High, Low, Close, Volume columns
        """
        from kagglehub import KaggleDatasetAdapter
        
        ticker = ticker.upper()
        file_path = f"stocks/{ticker}.csv"
        
        try:
            if self.use_adapter:
                # Load on-demand using KaggleDatasetAdapter
                df = kagglehub.load_dataset(
                    KaggleDatasetAdapter.PANDAS,
                    self.dataset_name,
                    file_path
                )
            else:
                # Load from downloaded files (legacy method)
                if not self.dataset_path:
                    raise ValueError("Dataset not downloaded. Initialize with use_adapter=True or download first.")
                full_path = os.path.join(self.stocks_path, f'{ticker}.csv')
                df = pd.read_csv(full_path)
            
            if parse_dates and 'Date' in df.columns:
                df['Date'] = pd.to_datetime(df['Date'], errors='coerce')
                df = df.sort_values('Date').reset_index(drop=True)
            
            return df
            
        except Exception as e:
            raise ValueError(f"Failed to load {ticker}: {str(e)}")
    
    def load_multiple_stocks(self, 
                            tickers: List[str], 
                            parse_dates: bool = True) -> Dict[str, pd.DataFrame]:
        """
        Load data for multiple stock tickers.
        
        Args:
            tickers (List[str]): List of stock ticker symbols
            parse_dates (bool): If True, convert Date column to datetime
            
        Returns:
            Dict[str, pd.DataFrame]: Dictionary mapping tickers to their dataframes
        """
        data = {}
        for ticker in tickers:
            try:
                df = self.load_stock(ticker, parse_dates=parse_dates)
                data[ticker] = df
                print(f"✓ Loaded {ticker}: {len(df):,} records")
            except Exception as e:
                print(f"✗ Failed to load {ticker}: {str(e)}")
        
        return data
    
    def get_available_tickers(self, pattern: Optional[str] = None) -> List[str]:
        """
        Get list of common available tickers, optionally filtered by a pattern.
        
        Note: This returns a subset of common tickers. The full dataset may contain more.
        
        Args:
            pattern (str, optional): Filter tickers containing this pattern
            
        Returns:
            List[str]: List of common ticker symbols
        """
        if pattern:
            return [t for t in self.common_tickers if pattern.upper() in t.upper()]
        return self.common_tickers.copy()
    
    def get_dataset_info(self) -> Dict:
        """
        Get information about the dataset.
        
        Returns:
            Dict: Dictionary with dataset information
        """
        return {
            'dataset_name': self.dataset_name,
            'loading_mode': 'On-demand (KaggleDatasetAdapter)' if self.use_adapter else 'Downloaded',
            'common_tickers_count': len(self.common_tickers),
            'sample_tickers': self.common_tickers[:10],  # Show first 10
            'note': 'Dataset contains many S&P 500 stocks. Try loading any ticker to check availability.'
        }
    
    def load_stocks_by_date_range(self,
                                  tickers: List[str],
                                  start_date: Union[str, pd.Timestamp],
                                  end_date: Union[str, pd.Timestamp]) -> Dict[str, pd.DataFrame]:
        """
        Load stock data filtered by date range.
        
        Args:
            tickers (List[str]): List of stock ticker symbols
            start_date (str or pd.Timestamp): Start date for filtering
            end_date (str or pd.Timestamp): End date for filtering
            
        Returns:
            Dict[str, pd.DataFrame]: Dictionary mapping tickers to filtered dataframes
        """
        start_date = pd.to_datetime(start_date)
        end_date = pd.to_datetime(end_date)
        
        data = self.load_multiple_stocks(tickers, parse_dates=True)
        
        # Filter by date range
        filtered_data = {}
        for ticker, df in data.items():
            mask = (df['Date'] >= start_date) & (df['Date'] <= end_date)
            filtered_df = df[mask].copy()
            filtered_data[ticker] = filtered_df
            print(f"  {ticker}: {len(filtered_df):,} records in date range")
        
        return filtered_data


def get_innovation_companies() -> Dict[str, List[str]]:
    """
    Get a dictionary of companies grouped by innovation themes.
    
    Returns:
        Dict[str, List[str]]: Dictionary mapping themes to ticker lists
    """
    return {
        'tech_giants': ['AAPL', 'MSFT', 'GOOGL', 'AMZN', 'META'],
        'innovation_leaders': ['AAPL', 'TSLA', 'NVDA', 'AMD'],
        'cloud_computing': ['MSFT', 'AMZN', 'GOOGL', 'IBM', 'ORCL'],
        'biotech': ['JNJ', 'PFE', 'MRNA', 'BNTX', 'GILD'],
        'electric_vehicles': ['TSLA', 'F', 'GM', 'NIO'],
        'ai_ml': ['NVDA', 'GOOGL', 'MSFT', 'META', 'AMD'],
        'mobile_revolution': ['AAPL', 'QCOM', 'NOK', 'ERIC']
    }


def get_key_innovation_dates() -> Dict[str, str]:
    """
    Get a dictionary of key innovation dates relevant for the analysis.
    
    Returns:
        Dict[str, str]: Dictionary mapping event names to dates
    """
    return {
        'iphone_launch': '2007-06-29',
        'ipad_launch': '2010-04-03',
        'aws_launch': '2006-03-14',
        'azure_launch': '2010-02-01',
        'tesla_model_s': '2012-06-22',
        'chatgpt_launch': '2022-11-30',
        'covid_vaccine_approval': '2020-12-11',
        'google_ipo': '2004-08-19',
        'facebook_ipo': '2012-05-18',
        'bitcoin_peak_2017': '2017-12-17'
    }

