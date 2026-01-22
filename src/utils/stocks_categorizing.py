"""
Stocks Categorizing Utility
============================
Fetches sector and industry data from Yahoo Finance for a list of stock tickers.
Uses parallel processing with rate limiting to balance speed and API safety.

Usage:
    As a module:
        from src.utils.stocks_categorizing import fetch_sector_data
        df_sectors = fetch_sector_data('data/stock_data_clean.csv')
    
    As a script:
        python src/utils/stocks_categorizing.py --input data/stock_data_clean.csv --output data/ticker_sectors.csv
"""

import yfinance as yf
import pandas as pd
import time
from pathlib import Path
import warnings
from concurrent.futures import ThreadPoolExecutor, as_completed
from threading import Lock, Semaphore
import random
import argparse
import sys

warnings.filterwarnings('ignore')


class StockCategorizer:
    """Fetches and categorizes stock tickers by sector and industry from Yahoo Finance."""
    
    def __init__(self, 
                 max_workers=6, 
                 save_interval=100, 
                 requests_per_second=0.5, 
                 max_retries=3):
        """
        Initialize the StockCategorizer.
        
        Parameters:
        -----------
        max_workers : int
            Number of parallel workers for fetching data (default: 6)
        save_interval : int
            Save progress every N tickers (default: 100)
        requests_per_second : float
            Rate limit per worker (default: 0.5 = 1 request every 2 seconds)
        max_retries : int
            Number of retry attempts for failed requests (default: 3)
        """
        self.max_workers = max_workers
        self.save_interval = save_interval
        self.requests_per_second = requests_per_second
        self.request_delay = 1.0 / requests_per_second
        self.max_retries = max_retries
        self.rate_limiter = Semaphore(max_workers)
        
    def fetch_ticker_data(self, ticker):
        """
        Fetch sector and industry data for a single ticker with retry logic.
        
        Parameters:
        -----------
        ticker : str
            Stock ticker symbol
            
        Returns:
        --------
        dict
            Dictionary with Ticker, Sector, Industry, and Status
        """
        for attempt in range(self.max_retries):
            try:
                # Rate limiting
                with self.rate_limiter:
                    # Add small random jitter to avoid thundering herd
                    time.sleep(self.request_delay + random.uniform(0, 0.1))
                    
                    yf_ticker = yf.Ticker(ticker)
                    info = yf_ticker.info
                    
                    sector = info.get("sector", "Unknown")
                    industry = info.get("industry", "Unknown")
                    
                    return {
                        'Ticker': ticker,
                        'Sector': sector,
                        'Industry': industry,
                        'Status': 'Success'
                    }
            except Exception as e:
                if attempt < self.max_retries - 1:
                    # Exponential backoff: wait longer between retries
                    wait_time = (2 ** attempt) + random.uniform(0.5, 1.5)
                    time.sleep(wait_time)
                    continue
                else:
                    # Final attempt failed
                    return {
                        'Ticker': ticker,
                        'Sector': 'Unknown',
                        'Industry': 'Unknown',
                        'Status': f'Failed after {self.max_retries} attempts: {str(e)[:50]}'
                    }
    
    def categorize_stocks(self, input_data, output_file='data/ticker_sectors.csv', 
                         ticker_column='Ticker', resume=True, verbose=True):
        """
        Fetch sector/industry data for all tickers in the input data.
        
        Parameters:
        -----------
        input_data : str, Path, pd.DataFrame, or list
            Either a file path to CSV containing tickers, a DataFrame, or a list of tickers
        output_file : str or Path
            Path to save the output CSV file (default: 'data/ticker_sectors.csv')
        ticker_column : str
            Name of the column containing ticker symbols (default: 'Ticker')
        resume : bool
            If True, resume from existing output file if it exists (default: True)
        verbose : bool
            If True, print progress information (default: True)
            
        Returns:
        --------
        pd.DataFrame
            DataFrame with Ticker, Sector, Industry, and Status columns
        """
        if verbose:
            print("="*70)
            print("FETCHING SECTOR & INDUSTRY DATA FROM YAHOO FINANCE (PARALLEL)")
            print("="*70)
        
        # Load tickers from input
        if verbose:
            print("\n1. Loading tickers from input...")
        
        if isinstance(input_data, (str, Path)):
            df = pd.read_csv(input_data)
            all_tickers = sorted(df[ticker_column].unique())
        elif isinstance(input_data, pd.DataFrame):
            all_tickers = sorted(input_data[ticker_column].unique())
        elif isinstance(input_data, (list, tuple)):
            all_tickers = sorted(set(input_data))
        else:
            raise ValueError("input_data must be a file path, DataFrame, or list of tickers")
        
        if verbose:
            print(f"   Found {len(all_tickers):,} unique tickers")
        
        # Check for existing results to resume from
        output_path = Path(output_file)
        results = []
        remaining_tickers = all_tickers
        
        if resume and output_path.exists():
            if verbose:
                print(f"\n2. Found existing sector data file: {output_file}")
            existing_df = pd.read_csv(output_file)
            if verbose:
                print(f"   Already processed: {len(existing_df):,} tickers")
            
            processed_tickers = set(existing_df['Ticker'].values)
            remaining_tickers = [t for t in all_tickers if t not in processed_tickers]
            
            if verbose:
                print(f"   Remaining to process: {len(remaining_tickers):,} tickers")
            
            results = existing_df.to_dict('records')
        else:
            if verbose:
                print(f"\n2. No existing sector data found. Starting fresh...")
        
        if len(remaining_tickers) == 0:
            if verbose:
                print("\n✓ All tickers already processed!")
            return pd.DataFrame(results)
        
        if verbose:
            print(f"\n3. Fetching sector/industry data for {len(remaining_tickers):,} tickers...")
            print(f"   Using {self.max_workers} parallel workers with rate limiting")
            print(f"   Rate limit: ~{self.requests_per_second * self.max_workers:.1f} requests/second")
            print(f"   Progress will be saved every {self.save_interval} tickers.")
            print("="*70)
        
        # Track progress
        total_to_process = len(remaining_tickers)
        successful = 0
        failed = 0
        processed = 0
        results_lock = Lock()
        start_time = time.time()
        
        # Process tickers in parallel
        with ThreadPoolExecutor(max_workers=self.max_workers) as executor:
            # Submit all tasks
            future_to_ticker = {
                executor.submit(self.fetch_ticker_data, ticker): ticker 
                for ticker in remaining_tickers
            }
            
            # Process completed tasks as they finish
            for future in as_completed(future_to_ticker):
                result = future.result()
                
                # Thread-safe update of results
                with results_lock:
                    results.append(result)
                    processed += 1
                    
                    if result['Status'] == 'Success':
                        successful += 1
                    else:
                        failed += 1
                    
                    # Print progress every 50 tickers
                    if verbose and (processed % 50 == 0 or processed == total_to_process):
                        elapsed = time.time() - start_time
                        rate = processed / elapsed if elapsed > 0 else 0
                        eta = (total_to_process - processed) / rate if rate > 0 else 0
                        
                        print(f"   Progress: {processed:,}/{total_to_process:,} "
                              f"({100*processed/total_to_process:.1f}%) | "
                              f"✓ {successful:,} | ✗ {failed:,} | "
                              f"Rate: {rate:.1f} tickers/sec | ETA: {eta/60:.1f} min")
                    
                    # Save progress periodically
                    if processed % self.save_interval == 0:
                        temp_df = pd.DataFrame(results)
                        temp_df.to_csv(output_path, index=False)
                        if verbose:
                            print(f"   💾 Progress saved to {output_file}")
        
        # Final save
        df_sectors = pd.DataFrame(results)
        df_sectors.to_csv(output_path, index=False)
        
        total_time = time.time() - start_time
        
        if verbose:
            print("="*70)
            print("SECTOR DATA COLLECTION COMPLETE")
            print("="*70)
            print(f"\n✓ Total tickers processed: {len(df_sectors):,}")
            print(f"✓ Successfully categorized: {successful:,}")
            print(f"✗ Failed/Unknown: {failed:,}")
            print(f"⏱️  Total time: {total_time/60:.1f} minutes")
            print(f"⚡ Average rate: {len(df_sectors)/total_time:.1f} tickers/second")
            print(f"\n📁 Saved to: {output_file}")
            print("="*70)
        
        return df_sectors


def fetch_sector_data(input_data, 
                     output_file='data/ticker_sectors.csv',
                     ticker_column='Ticker',
                     max_workers=6,
                     save_interval=100,
                     requests_per_second=0.5,
                     max_retries=3,
                     resume=True,
                     verbose=True):
    """
    Convenience function to fetch sector and industry data for stock tickers.
    
    Parameters:
    -----------
    input_data : str, Path, pd.DataFrame, or list
        Either a file path to CSV, a DataFrame, or a list of tickers
    output_file : str or Path
        Path to save the output CSV (default: 'data/ticker_sectors.csv')
    ticker_column : str
        Name of the column containing ticker symbols (default: 'Ticker')
    max_workers : int
        Number of parallel workers (default: 6)
    save_interval : int
        Save progress every N tickers (default: 100)
    requests_per_second : float
        Rate limit per worker (default: 0.5)
    max_retries : int
        Retry attempts for failed requests (default: 3)
    resume : bool
        Resume from existing output file if it exists (default: True)
    verbose : bool
        Print progress information (default: True)
        
    Returns:
    --------
    pd.DataFrame
        DataFrame with Ticker, Sector, Industry, and Status columns
        
    Examples:
    ---------
    # From a CSV file
    >>> df_sectors = fetch_sector_data('data/stock_data_clean.csv')
    
    # From a DataFrame
    >>> df_sectors = fetch_sector_data(df, ticker_column='Ticker')
    
    # From a list of tickers
    >>> tickers = ['AAPL', 'MSFT', 'GOOGL']
    >>> df_sectors = fetch_sector_data(tickers, output_file='my_sectors.csv')
    """
    categorizer = StockCategorizer(
        max_workers=max_workers,
        save_interval=save_interval,
        requests_per_second=requests_per_second,
        max_retries=max_retries
    )
    
    return categorizer.categorize_stocks(
        input_data=input_data,
        output_file=output_file,
        ticker_column=ticker_column,
        resume=resume,
        verbose=verbose
    )


def main():
    """Command-line interface for the stock categorizer."""
    parser = argparse.ArgumentParser(
        description='Fetch sector and industry data for stock tickers from Yahoo Finance',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python src/utils/stocks_categorizing.py --input data/stock_data_clean.csv
  python src/utils/stocks_categorizing.py -i data/stock_data_clean.csv -o data/my_sectors.csv
  python src/utils/stocks_categorizing.py -i data/stock_data_clean.csv --workers 10 --no-resume
        """
    )
    
    parser.add_argument('-i', '--input', required=True,
                       help='Input CSV file containing tickers')
    parser.add_argument('-o', '--output', default='data/ticker_sectors.csv',
                       help='Output CSV file (default: data/ticker_sectors.csv)')
    parser.add_argument('-c', '--ticker-column', default='Ticker',
                       help='Name of the ticker column (default: Ticker)')
    parser.add_argument('-w', '--workers', type=int, default=6,
                       help='Number of parallel workers (default: 6)')
    parser.add_argument('-s', '--save-interval', type=int, default=100,
                       help='Save progress every N tickers (default: 100)')
    parser.add_argument('-r', '--rate', type=float, default=0.5,
                       help='Requests per second per worker (default: 0.5)')
    parser.add_argument('--max-retries', type=int, default=3,
                       help='Maximum retry attempts (default: 3)')
    parser.add_argument('--no-resume', action='store_true',
                       help='Start fresh instead of resuming from existing output')
    parser.add_argument('-q', '--quiet', action='store_true',
                       help='Suppress progress output')
    
    args = parser.parse_args()
    
    try:
        fetch_sector_data(
            input_data=args.input,
            output_file=args.output,
            ticker_column=args.ticker_column,
            max_workers=args.workers,
            save_interval=args.save_interval,
            requests_per_second=args.rate,
            max_retries=args.max_retries,
            resume=not args.no_resume,
            verbose=not args.quiet
        )
        return 0
    except Exception as e:
        print(f"\n❌ Error: {e}", file=sys.stderr)
        return 1


if __name__ == '__main__':
    sys.exit(main())

