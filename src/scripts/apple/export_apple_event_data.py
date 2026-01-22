"""
Apple Event Data Exporter

This script exports Apple stock data around key innovation events
for visualization in Plotly and Flourish.

Usage:
    python src/scripts/apple/export_apple_event_data.py

Output Directory: data/apple_event_exports/
"""

import os
import sys
import numpy as np
import pandas as pd
from datetime import datetime

# Add project root to path for imports
project_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
sys.path.insert(0, project_root)

from utils.data_extender import fetch_kaggle_style_history

# =============================================================================
# APPLE INNOVATION EVENTS
# =============================================================================
APPLE_EVENTS = {
    'iPod Launch': {
        'date': '2001-10-23',
        'ticker': 'AAPL',
        'description': 'Apple unveiled the original iPod with the tagline "1,000 songs in your pocket", revolutionizing the portable music industry and beginning Apple\'s consumer electronics transformation.',
        'source': 'https://www.apple.com/newsroom/2001/10/23Apple-Presents-iPod/',
        'domain': 'Consumer Electronics',
        'event_type': 'Product Launch'
    },
    'iPhone Launch': {
        'date': '2007-06-29',
        'ticker': 'AAPL',
        'description': 'Apple released the first iPhone, combining a phone, widescreen iPod, and internet device into one revolutionary product that redefined the smartphone industry.',
        'source': 'https://www.apple.com/newsroom/2007/01/09Apple-Reinvents-the-Phone-with-iPhone/',
        'domain': 'Mobile/Smartphone',
        'event_type': 'Product Launch'
    },
    'iPad Launch': {
        'date': '2010-04-03',
        'ticker': 'AAPL',
        'description': 'Apple launched the iPad, creating an entirely new category of mobile devices that defined the modern tablet market and changed how people consume digital content.',
        'source': 'https://www.apple.com/newsroom/2010/01/27Apple-Launches-iPad/',
        'domain': 'Tablet Computing',
        'event_type': 'Product Launch'
    },
    'iPhone 5S Touch ID': {
        'date': '2013-09-20',
        'ticker': 'AAPL',
        'description': 'Apple released iPhone 5S featuring Touch ID, the first fingerprint sensor integrated into a smartphone home button, revolutionizing mobile security and authentication.',
        'source': 'https://www.apple.com/newsroom/2013/09/10Apple-Introduces-iPhone-5s-The-Most-Forward-Thinking-Smartphone-in-the-World/',
        'domain': 'Mobile Security',
        'event_type': 'Product Launch'
    },
    'Apple Pay Launch': {
        'date': '2014-10-20',
        'ticker': 'AAPL',
        'description': 'Apple launched Apple Pay, revolutionizing mobile payments with secure NFC technology and Touch ID authentication, transforming how consumers make purchases.',
        'source': 'https://www.apple.com/newsroom/2014/10/20Apple-Announces-Apple-Pay/',
        'domain': 'Mobile Payments',
        'event_type': 'Product Launch'
    },
    'AirPods Launch': {
        'date': '2016-12-13',
        'ticker': 'AAPL',
        'description': 'Apple released AirPods, wireless earbuds with the W1 chip that created a new category of truly wireless audio and became a cultural phenomenon.',
        'source': 'https://www.apple.com/newsroom/2016/12/13AirPods-the-New-Wireless-Headphones-from-Apple-Available-Starting-December-19/',
        'domain': 'Audio/Wearables',
        'event_type': 'Product Launch'
    },
    'M1 Chip Announcement': {
        'date': '2020-11-10',
        'ticker': 'AAPL',
        'description': 'Apple announced the M1 chip, the first Apple Silicon processor for Mac, marking the historic transition from Intel and delivering breakthrough performance and efficiency.',
        'source': 'https://www.apple.com/newsroom/2020/11/apple-unleashes-m1/',
        'domain': 'Semiconductors',
        'event_type': 'Product Launch'
    },
    'Vision Pro Announcement': {
        'date': '2023-06-05',
        'ticker': 'AAPL',
        'description': 'Apple unveiled Vision Pro at WWDC 2023, a revolutionary spatial computer that seamlessly blends digital content with the physical world, entering the AR/VR market.',
        'source': 'https://www.apple.com/newsroom/2023/06/introducing-apple-vision-pro/',
        'domain': 'Spatial Computing',
        'event_type': 'Product Announcement'
    }
}


def extract_event_window(df: pd.DataFrame, event_date: str, window_days: int = 30) -> pd.DataFrame:
    """
    Extract event window around a specific date.
    
    Parameters
    ----------
    df : pd.DataFrame
        Stock data with Date column
    event_date : str or pd.Timestamp
        Event date
    window_days : int
        Number of trading days before and after event
        
    Returns
    -------
    pd.DataFrame
        Event window data with relative time index
    """
    event_date = pd.to_datetime(event_date)
    
    # Find the event date index (or nearest trading day)
    if event_date in df['Date'].values:
        event_idx = df[df['Date'] == event_date].index[0]
    else:
        # Find nearest trading day after event date
        future_dates = df[df['Date'] >= event_date]
        if len(future_dates) == 0:
            return None
        event_idx = future_dates.index[0]
        print(f"   ⚠️  Event date {event_date.date()} not a trading day, using {df.loc[event_idx, 'Date'].date()}")
    
    # Extract window
    start_idx = max(0, event_idx - window_days)
    end_idx = min(len(df) - 1, event_idx + window_days)
    
    window_data = df.iloc[start_idx:end_idx + 1].copy()
    
    # Add relative time index (t=0 at event)
    window_data['t'] = range(-len(window_data[window_data['Date'] <= df.loc[event_idx, 'Date']]) + 1, 
                              len(window_data[window_data['Date'] > df.loc[event_idx, 'Date']]) + 1)
    
    # Calculate cumulative return from t=0
    event_close = window_data[window_data['t'] == 0]['Close'].values[0]
    window_data['Cumulative_Return_From_Event'] = ((window_data['Close'] / event_close) - 1) * 100
    
    return window_data


def load_apple_data() -> pd.DataFrame:
    """Load and prepare Apple stock data."""
    print("=" * 80)
    print("LOADING APPLE STOCK DATA")
    print("=" * 80)
    
    # Fetch Apple data from earliest event to today
    start_date = '1980-12-12'  # Apple IPO date
    snapshot_end = datetime.now()
    
    print(f"\n📥 Fetching Apple data from {start_date} to {snapshot_end.date()}...")
    
    aapl_data = fetch_kaggle_style_history('AAPL', start=start_date, end=snapshot_end)
    
    # Convert Date to datetime
    aapl_data['Date'] = pd.to_datetime(aapl_data['Date'])
    
    # Sort by date
    aapl_data = aapl_data.sort_values('Date').reset_index(drop=True)
    
    # Calculate daily percentage return
    aapl_data['Return'] = aapl_data['Close'].pct_change() * 100
    
    print(f"\n✓ Loaded Apple stock data")
    print(f"  Records: {len(aapl_data):,}")
    print(f"  Date range: {aapl_data['Date'].min().date()} to {aapl_data['Date'].max().date()}")
    
    return aapl_data


def extract_all_event_windows(aapl_data: pd.DataFrame, window_days: int = 30) -> dict:
    """Extract event windows for all Apple events."""
    print("\n" + "=" * 80)
    print("EXTRACTING EVENT WINDOWS")
    print("=" * 80)
    
    event_windows = {}
    
    for event_name, event_info in APPLE_EVENTS.items():
        print(f"\n🍎 {event_name} ({event_info['date']})")
        
        window_data = extract_event_window(aapl_data, event_info['date'], window_days=window_days)
        
        if window_data is not None:
            event_windows[event_name] = window_data
            print(f"   ✓ Extracted window: {len(window_data)} days")
            print(f"   Date range: {window_data['Date'].min().date()} to {window_data['Date'].max().date()}")
            print(f"   Pre-event days: {(window_data['t'] < 0).sum()}")
            print(f"   Post-event days: {(window_data['t'] > 0).sum()}")
        else:
            print(f"   ✗ Could not extract window (data not available)")
    
    print("\n" + "=" * 80)
    print(f"✓ Extracted windows for {len(event_windows)} events")
    print("=" * 80)
    
    return event_windows


def create_cumulative_long_df(event_windows: dict, apple_events: dict = None) -> pd.DataFrame:
    """
    Create cumulative_long_df from event_windows.
    
    This is useful for Plotly visualizations in notebooks.
    
    Parameters
    ----------
    event_windows : dict
        Dictionary of event window DataFrames
    apple_events : dict, optional
        Dictionary of event metadata. If None, uses APPLE_EVENTS.
        
    Returns
    -------
    pd.DataFrame
        Long-format DataFrame with cumulative returns for all events
    """
    if apple_events is None:
        apple_events = APPLE_EVENTS
    
    cumulative_long = []
    for event_name, window_data in event_windows.items():
        event_info = apple_events[event_name]
        for _, row in window_data.iterrows():
            cumulative_long.append({
                'Event': event_name,
                'Event_Date': event_info['date'],
                'Domain': event_info['domain'],
                'Day_Relative': row['t'],
                'Date': row['Date'].strftime('%Y-%m-%d'),
                'Close_Price': row['Close'],
                'Daily_Return_Pct': row['Return'],
                'Cumulative_Return_Pct': row['Cumulative_Return_From_Event'],
                'Volume': row['Volume']
            })
    
    cumulative_long_df = pd.DataFrame(cumulative_long)
    print(f"✓ Created cumulative_long_df with {len(cumulative_long_df)} rows")
    return cumulative_long_df


def export_all_data(aapl_data: pd.DataFrame, event_windows: dict, output_dir: str = 'data/apple_event_exports'):
    """Export all data for visualization tools."""
    # Create output directory
    os.makedirs(output_dir, exist_ok=True)
    
    print("\n" + "=" * 80)
    print("EXPORTING DATA FOR VISUALIZATION TOOLS")
    print("=" * 80)
    
    # -------------------------------------------------------------------------
    # 1. EVENT SUMMARY STATISTICS (Great for Bar Charts, Tables)
    # -------------------------------------------------------------------------
    print("\n📊 1. Exporting Event Summary Statistics...")
    
    event_summary = []
    for event_name, window_data in event_windows.items():
        event_info = APPLE_EVENTS[event_name]
        pre_event = window_data[window_data['t'] < 0]
        post_event = window_data[window_data['t'] > 0]
        event_day = window_data[window_data['t'] == 0]
        
        summary = {
            'Event': event_name,
            'Date': event_info['date'],
            'Domain': event_info['domain'],
            'Event_Type': event_info['event_type'],
            'Event_Day_Return_Pct': event_day['Return'].iloc[0] if len(event_day) > 0 else np.nan,
            'Cumulative_Return_30d_Pct': post_event['Cumulative_Return_From_Event'].iloc[-1] if len(post_event) > 0 else np.nan,
            'Pre_Event_Avg_Return_Pct': pre_event['Return'].mean(),
            'Post_Event_Avg_Return_Pct': post_event['Return'].mean(),
            'Pre_Event_Volatility_Pct': pre_event['Return'].std(),
            'Post_Event_Volatility_Pct': post_event['Return'].std(),
            'Pre_Event_Avg_Volume': pre_event['Volume'].mean(),
            'Post_Event_Avg_Volume': post_event['Volume'].mean(),
            'Volume_Change_Pct': ((post_event['Volume'].mean() / pre_event['Volume'].mean()) - 1) * 100,
            'Event_Day_Price': event_day['Close'].iloc[0] if len(event_day) > 0 else np.nan,
            'Price_30d_After': post_event['Close'].iloc[-1] if len(post_event) > 0 else np.nan
        }
        event_summary.append(summary)
    
    event_summary_df = pd.DataFrame(event_summary)
    event_summary_df.to_csv(f'{output_dir}/01_event_summary_stats.csv', index=False)
    print(f"   ✓ Saved: {output_dir}/01_event_summary_stats.csv")
    print(event_summary_df[['Event', 'Date', 'Event_Day_Return_Pct', 'Cumulative_Return_30d_Pct']].to_string(index=False))
    
    # -------------------------------------------------------------------------
    # 2. CUMULATIVE RETURNS TIME SERIES (Great for Line Charts, Racing Charts)
    # -------------------------------------------------------------------------
    print("\n📈 2. Exporting Cumulative Returns Time Series...")
    
    # Wide format - each event as a column (good for Flourish line chart race)
    cumulative_wide = pd.DataFrame({'Day_Relative_to_Event': range(-30, 31)})
    for event_name, window_data in event_windows.items():
        # Align data to relative day index
        event_returns = window_data[['t', 'Cumulative_Return_From_Event']].copy()
        event_returns = event_returns.rename(columns={'Cumulative_Return_From_Event': event_name})
        cumulative_wide = cumulative_wide.merge(
            event_returns[['t', event_name]], 
            left_on='Day_Relative_to_Event', 
            right_on='t', 
            how='left'
        ).drop('t', axis=1)
    
    cumulative_wide.to_csv(f'{output_dir}/02_cumulative_returns_wide.csv', index=False)
    print(f"   ✓ Saved: {output_dir}/02_cumulative_returns_wide.csv")
    
    # Long format - better for Plotly animations
    cumulative_long_df = create_cumulative_long_df(event_windows, APPLE_EVENTS)
    cumulative_long_df.to_csv(f'{output_dir}/03_cumulative_returns_long.csv', index=False)
    print(f"   ✓ Saved: {output_dir}/03_cumulative_returns_long.csv")
    
    # -------------------------------------------------------------------------
    # 3. APPLE LONG-TERM PRICE HISTORY WITH EVENT MARKERS (Great for Timeline)
    # -------------------------------------------------------------------------
    print("\n📅 3. Exporting Long-term Price History with Events...")
    
    # Full Apple history
    aapl_export = aapl_data[['Date', 'Open', 'High', 'Low', 'Close', 'Volume', 'Return']].copy()
    aapl_export['Date'] = aapl_export['Date'].dt.strftime('%Y-%m-%d')
    
    # Add event markers
    aapl_export['Event'] = ''
    aapl_export['Event_Type'] = ''
    for event_name, event_info in APPLE_EVENTS.items():
        mask = aapl_export['Date'] == event_info['date']
        if mask.any():
            aapl_export.loc[mask, 'Event'] = event_name
            aapl_export.loc[mask, 'Event_Type'] = event_info['event_type']
    
    aapl_export.to_csv(f'{output_dir}/04_aapl_full_history.csv', index=False)
    print(f"   ✓ Saved: {output_dir}/04_aapl_full_history.csv")
    
    # -------------------------------------------------------------------------
    # 4. AI ERA DATA (2020-Present) - Detailed for Storytelling
    # -------------------------------------------------------------------------
    print("\n🤖 4. Exporting AI Era Data (2020-Present)...")
    
    ai_era = aapl_data[aapl_data['Date'] >= '2020-01-01'].copy()
    ai_era['Date'] = ai_era['Date'].dt.strftime('%Y-%m-%d')
    ai_era['Cumulative_Return_Pct'] = ((ai_era['Close'] / ai_era['Close'].iloc[0]) - 1) * 100
    
    # Add event markers
    ai_era['Event'] = ''
    ai_era['Event_Description'] = ''
    for event_name, event_info in APPLE_EVENTS.items():
        mask = ai_era['Date'] == event_info['date']
        if mask.any():
            ai_era.loc[mask, 'Event'] = event_name
            ai_era.loc[mask, 'Event_Description'] = event_info['description']
    
    ai_era_export = ai_era[['Date', 'Close', 'Volume', 'Return', 'Cumulative_Return_Pct', 'Event', 'Event_Description']]
    ai_era_export.to_csv(f'{output_dir}/05_aapl_ai_era_2020_present.csv', index=False)
    print(f"   ✓ Saved: {output_dir}/05_aapl_ai_era_2020_present.csv")
    
    # -------------------------------------------------------------------------
    # 5. EVENT COMPARISON - NORMALIZED RETURNS (Great for Flourish Line Race)
    # -------------------------------------------------------------------------
    print("\n🏁 5. Exporting Normalized Returns for Comparison...")
    
    # Normalize all events to start at 100 on event day
    normalized_data = []
    for event_name, window_data in event_windows.items():
        event_info = APPLE_EVENTS[event_name]
        event_day_price = window_data[window_data['t'] == 0]['Close'].iloc[0]
        
        for _, row in window_data.iterrows():
            normalized_data.append({
                'Event': event_name,
                'Year': event_info['date'][:4],
                'Domain': event_info['domain'],
                'Day': row['t'],
                'Normalized_Price': (row['Close'] / event_day_price) * 100,
                'Daily_Return_Pct': row['Return']
            })
    
    normalized_df = pd.DataFrame(normalized_data)
    normalized_df.to_csv(f'{output_dir}/06_normalized_price_comparison.csv', index=False)
    print(f"   ✓ Saved: {output_dir}/06_normalized_price_comparison.csv")
    
    # -------------------------------------------------------------------------
    # 6. VOLATILITY COMPARISON (Great for Bar Charts)
    # -------------------------------------------------------------------------
    print("\n📉 6. Exporting Volatility Comparison...")
    
    volatility_data = []
    for event_name, window_data in event_windows.items():
        event_info = APPLE_EVENTS[event_name]
        pre_event = window_data[window_data['t'] < 0]
        post_event = window_data[window_data['t'] > 0]
        
        volatility_data.append({
            'Event': event_name,
            'Date': event_info['date'],
            'Period': 'Pre-Event (30 days)',
            'Volatility_Pct': pre_event['Return'].std(),
            'Avg_Daily_Return_Pct': pre_event['Return'].mean()
        })
        volatility_data.append({
            'Event': event_name,
            'Date': event_info['date'],
            'Period': 'Post-Event (30 days)',
            'Volatility_Pct': post_event['Return'].std(),
            'Avg_Daily_Return_Pct': post_event['Return'].mean()
        })
    
    volatility_df = pd.DataFrame(volatility_data)
    volatility_df.to_csv(f'{output_dir}/07_volatility_comparison.csv', index=False)
    print(f"   ✓ Saved: {output_dir}/07_volatility_comparison.csv")
    
    # -------------------------------------------------------------------------
    # 7. EVENTS METADATA (For annotations and tooltips)
    # -------------------------------------------------------------------------
    print("\n📋 7. Exporting Events Metadata...")
    
    events_meta = []
    for event_name, event_info in APPLE_EVENTS.items():
        events_meta.append({
            'Event': event_name,
            'Date': event_info['date'],
            'Year': event_info['date'][:4],
            'Domain': event_info['domain'],
            'Event_Type': event_info['event_type'],
            'Description': event_info['description'],
            'Source_URL': event_info['source']
        })
    
    events_meta_df = pd.DataFrame(events_meta)
    events_meta_df.to_csv(f'{output_dir}/08_events_metadata.csv', index=False)
    print(f"   ✓ Saved: {output_dir}/08_events_metadata.csv")
    
    # -------------------------------------------------------------------------
    # 8. FLOURISH LINE CHART RACE FORMAT
    # -------------------------------------------------------------------------
    print("\n🏁 8. Exporting Flourish Line Chart Race Format...")
    
    # Create wide format: Events as ROWS, Days as COLUMNS
    # This is what Flourish Line Chart Race expects
    flourish_race_data = {}
    
    for event_name, window_data in event_windows.items():
        event_day_price = window_data[window_data['t'] == 0]['Close'].iloc[0]
        
        for _, row in window_data.iterrows():
            day = int(row['t'])
            normalized = (row['Close'] / event_day_price) * 100
            
            if event_name not in flourish_race_data:
                flourish_race_data[event_name] = {}
            flourish_race_data[event_name][day] = round(normalized, 2)
    
    # Create DataFrame with Events as rows, Days as columns
    days = list(range(-30, 31))
    flourish_df = pd.DataFrame(index=list(flourish_race_data.keys()), columns=['Label'] + [f'Day {d}' for d in days])
    
    for event_name, day_values in flourish_race_data.items():
        flourish_df.loc[event_name, 'Label'] = event_name
        for day in days:
            col_name = f'Day {day}'
            flourish_df.loc[event_name, col_name] = day_values.get(day, None)
    
    flourish_df.to_csv(f'{output_dir}/09_flourish_line_race.csv', index=False)
    print(f"   ✓ Saved: {output_dir}/09_flourish_line_race.csv")
    print("\n   📋 FLOURISH MAPPING INSTRUCTIONS:")
    print("   - Label  →  'Label' column")
    print("   - Values →  Select ALL 'Day -30' to 'Day 30' columns")
    print("   - (Color by and Filter are optional)")
    
    # -------------------------------------------------------------------------
    # SUMMARY
    # -------------------------------------------------------------------------
    print("\n" + "=" * 80)
    print("✅ ALL EXPORTS COMPLETE!")
    print("=" * 80)
    print(f"\n📁 Output Directory: {output_dir}/")
    print("\nFiles created:")
    print("  1. 01_event_summary_stats.csv      - Summary stats for each event (bar charts, tables)")
    print("  2. 02_cumulative_returns_wide.csv  - Wide format for line charts")
    print("  3. 03_cumulative_returns_long.csv  - Long format for Plotly animations")
    print("  4. 04_aapl_full_history.csv        - Full Apple history with event markers")
    print("  5. 05_aapl_ai_era_2020_present.csv - AI era focus (2020-present)")
    print("  6. 06_normalized_price_comparison.csv - Normalized prices (starts at 100)")
    print("  7. 07_volatility_comparison.csv    - Pre/post event volatility")
    print("  8. 08_events_metadata.csv          - Event descriptions and sources")
    print("  9. 09_flourish_line_race.csv       - Flourish Line Chart Race format")
    print("=" * 80)
    print("\nFLOURISH:")
    print("  • Line Chart Race (09_flourish_line_race.csv) ← PERFECT FORMAT!")
    print("=" * 80)


def main():
    """Main entry point for the script."""
    print("\n" + "=" * 80)
    print("APPLE EVENT DATA EXPORTER")
    print("=" * 80)
    print(f"Run time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    
    # Load Apple stock data
    aapl_data = load_apple_data()
    
    # Extract event windows
    event_windows = extract_all_event_windows(aapl_data, window_days=30)
    
    # Export all data
    export_all_data(aapl_data, event_windows)
    
    print("\n✅ Script completed successfully!")


if __name__ == '__main__':
    main()
