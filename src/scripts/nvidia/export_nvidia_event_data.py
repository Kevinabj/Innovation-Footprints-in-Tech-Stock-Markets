"""
NVIDIA Event Data Exporter

This script exports NVIDIA stock data around key innovation events
for visualization in Plotly and Flourish.

Usage:
    python src/scripts/nvidia/export_nvidia_event_data.py

Output Directory: data/nvidia_event_exports/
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
# NVIDIA INNOVATION EVENTS
# =============================================================================
NVIDIA_EVENTS = {
    'CUDA Launch': {
        'date': '2007-06-23',
        'ticker': 'NVDA',
        'description': 'NVIDIA launched CUDA (Compute Unified Device Architecture), enabling general-purpose computing on GPUs and revolutionizing parallel computing.',
        'source': 'https://nvidianews.nvidia.com/news/nvidia-launches-cuda-revolutionary-new-gpu-computing-architecture',
        'domain': 'GPU Computing',
        'event_type': 'Platform Launch'
    },
    'Tesla V100 Launch': {
        'date': '2017-05-10',
        'ticker': 'NVDA',
        'description': 'NVIDIA unveiled the Tesla V100, featuring the first Tensor Cores designed specifically for deep learning and AI workloads.',
        'source': 'https://nvidianews.nvidia.com/news/nvidia-volta-and-the-dawn-of-ai-computing',
        'domain': 'AI Hardware',
        'event_type': 'Product Launch'
    },
    'H100 Hopper Launch': {
        'date': '2022-03-22',
        'ticker': 'NVDA',
        'description': 'NVIDIA announced the H100 Tensor Core GPU based on Hopper architecture, delivering breakthrough AI training and inference performance.',
        'source': 'https://nvidianews.nvidia.com/news/nvidia-announces-hopper-architecture-the-next-generation-of-accelerated-computing',
        'domain': 'AI Hardware',
        'event_type': 'Product Launch'
    },
    'DGX-1 Launch': {
        'date': '2016-04-05',
        'ticker': 'NVDA',
        'description': "NVIDIA unveiled the DGX-1, the world's first deep learning supercomputer in a box, featuring 8 Tesla P100 GPUs with 170 teraflops of performance, revolutionizing AI research infrastructure.",
        'source': 'https://nvidianews.nvidia.com/news/nvidia-launches-worlds-first-deep-learning-supercomputer',
        'domain': 'AI Hardware',
        'event_type': 'Product Launch'
    },
    'RTX 2080 Ti Launch': {
        'date': '2018-08-20',
        'ticker': 'NVDA',
        'description': 'NVIDIA unveiled the GeForce RTX 2080 Ti at Gamescom, introducing real-time ray tracing to consumer GPUs with the revolutionary Turing architecture.',
        'source': 'https://nvidianews.nvidia.com/news/nvidia-reinvents-computer-graphics-with-turing-gpu-architecture',
        'domain': 'Gaming/Graphics',
        'event_type': 'Product Launch'
    },
    'A100 Ampere Launch': {
        'date': '2020-05-14',
        'ticker': 'NVDA',
        'description': 'NVIDIA announced the A100 GPU based on Ampere architecture at GTC 2020, the largest 7nm chip ever built, delivering 20x AI performance improvement.',
        'source': 'https://nvidianews.nvidia.com/news/nvidia-announces-a100-worlds-most-advanced-ai-and-hpc-chip',
        'domain': 'AI Hardware',
        'event_type': 'Product Launch'
    },
    'Arm Acquisition Announcement': {
        'date': '2020-09-13',
        'ticker': 'NVDA',
        'description': 'NVIDIA announced agreement to acquire Arm Limited from SoftBank for $40 billion, the largest semiconductor deal ever at the time. Deal later terminated in 2022.',
        'source': 'https://nvidianews.nvidia.com/news/nvidia-to-acquire-arm-for-40-billion-creating-worlds-premier-computing-company-for-the-age-of-ai',
        'domain': 'M&A/Corporate',
        'event_type': 'Acquisition'
    },
    'Blackwell B200 Announcement': {
        'date': '2024-03-18',
        'ticker': 'NVDA',
        'description': 'NVIDIA unveiled Blackwell B200 GPU at GTC 2024, featuring 208 billion transistors with 2.5x better training performance and 5x better inference performance than H100.',
        'source': 'https://nvidianews.nvidia.com/news/nvidia-blackwell-platform-arrives-to-power-a-new-era-of-computing',
        'domain': 'AI Hardware',
        'event_type': 'Product Launch'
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


def load_nvidia_data() -> pd.DataFrame:
    """Load and prepare NVIDIA stock data."""
    print("=" * 80)
    print("LOADING NVIDIA STOCK DATA")
    print("=" * 80)
    
    # Fetch NVIDIA data from earliest event to today
    start_date = '1999-01-22'  # NVIDIA IPO date
    snapshot_end = datetime.now()
    
    print(f"\n📥 Fetching NVIDIA data from {start_date} to {snapshot_end.date()}...")
    
    nvda_data = fetch_kaggle_style_history('NVDA', start=start_date, end=snapshot_end)
    
    # Convert Date to datetime
    nvda_data['Date'] = pd.to_datetime(nvda_data['Date'])
    
    # Sort by date
    nvda_data = nvda_data.sort_values('Date').reset_index(drop=True)
    
    # Calculate daily percentage return
    nvda_data['Return'] = nvda_data['Close'].pct_change() * 100
    
    print(f"\n✓ Loaded NVIDIA stock data")
    print(f"  Records: {len(nvda_data):,}")
    print(f"  Date range: {nvda_data['Date'].min().date()} to {nvda_data['Date'].max().date()}")
    
    return nvda_data


def extract_all_event_windows(nvda_data: pd.DataFrame, window_days: int = 30) -> dict:
    """Extract event windows for all NVIDIA events."""
    print("\n" + "=" * 80)
    print("EXTRACTING EVENT WINDOWS")
    print("=" * 80)
    
    event_windows = {}
    
    for event_name, event_info in NVIDIA_EVENTS.items():
        print(f"\n🖥️ {event_name} ({event_info['date']})")
        
        window_data = extract_event_window(nvda_data, event_info['date'], window_days=window_days)
        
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


def create_cumulative_long_df(event_windows: dict, nvidia_events: dict = None) -> pd.DataFrame:
    """
    Create cumulative_long_df from event_windows.
    
    This is useful for Plotly visualizations in notebooks.
    
    Parameters
    ----------
    event_windows : dict
        Dictionary of event window DataFrames
    nvidia_events : dict, optional
        Dictionary of event metadata. If None, uses NVIDIA_EVENTS.
        
    Returns
    -------
    pd.DataFrame
        Long-format DataFrame with cumulative returns for all events
    """
    if nvidia_events is None:
        nvidia_events = NVIDIA_EVENTS
    
    cumulative_long = []
    for event_name, window_data in event_windows.items():
        event_info = nvidia_events[event_name]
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


def export_all_data(nvda_data: pd.DataFrame, event_windows: dict, output_dir: str = 'data/nvidia_event_exports'):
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
        event_info = NVIDIA_EVENTS[event_name]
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
    cumulative_long_df = create_cumulative_long_df(event_windows, NVIDIA_EVENTS)
    cumulative_long_df.to_csv(f'{output_dir}/03_cumulative_returns_long.csv', index=False)
    print(f"   ✓ Saved: {output_dir}/03_cumulative_returns_long.csv")
    
    # -------------------------------------------------------------------------
    # 3. NVIDIA LONG-TERM PRICE HISTORY WITH EVENT MARKERS (Great for Timeline)
    # -------------------------------------------------------------------------
    print("\n📅 3. Exporting Long-term Price History with Events...")
    
    # Full NVIDIA history
    nvda_export = nvda_data[['Date', 'Open', 'High', 'Low', 'Close', 'Volume', 'Return']].copy()
    nvda_export['Date'] = nvda_export['Date'].dt.strftime('%Y-%m-%d')
    
    # Add event markers
    nvda_export['Event'] = ''
    nvda_export['Event_Type'] = ''
    for event_name, event_info in NVIDIA_EVENTS.items():
        mask = nvda_export['Date'] == event_info['date']
        if mask.any():
            nvda_export.loc[mask, 'Event'] = event_name
            nvda_export.loc[mask, 'Event_Type'] = event_info['event_type']
    
    nvda_export.to_csv(f'{output_dir}/04_nvda_full_history.csv', index=False)
    print(f"   ✓ Saved: {output_dir}/04_nvda_full_history.csv")
    
    # -------------------------------------------------------------------------
    # 4. AI ERA DATA (2020-Present) - Detailed for Storytelling
    # -------------------------------------------------------------------------
    print("\n🤖 4. Exporting AI Era Data (2020-Present)...")
    
    ai_era = nvda_data[nvda_data['Date'] >= '2020-01-01'].copy()
    ai_era['Date'] = ai_era['Date'].dt.strftime('%Y-%m-%d')
    ai_era['Cumulative_Return_Pct'] = ((ai_era['Close'] / ai_era['Close'].iloc[0]) - 1) * 100
    
    # Add event markers
    ai_era['Event'] = ''
    ai_era['Event_Description'] = ''
    for event_name, event_info in NVIDIA_EVENTS.items():
        mask = ai_era['Date'] == event_info['date']
        if mask.any():
            ai_era.loc[mask, 'Event'] = event_name
            ai_era.loc[mask, 'Event_Description'] = event_info['description']
    
    ai_era_export = ai_era[['Date', 'Close', 'Volume', 'Return', 'Cumulative_Return_Pct', 'Event', 'Event_Description']]
    ai_era_export.to_csv(f'{output_dir}/05_nvda_ai_era_2020_present.csv', index=False)
    print(f"   ✓ Saved: {output_dir}/05_nvda_ai_era_2020_present.csv")
    
    # -------------------------------------------------------------------------
    # 5. EVENT COMPARISON - NORMALIZED RETURNS (Great for Flourish Line Race)
    # -------------------------------------------------------------------------
    print("\n🏁 5. Exporting Normalized Returns for Comparison...")
    
    # Normalize all events to start at 100 on event day
    normalized_data = []
    for event_name, window_data in event_windows.items():
        event_info = NVIDIA_EVENTS[event_name]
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
        event_info = NVIDIA_EVENTS[event_name]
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
    for event_name, event_info in NVIDIA_EVENTS.items():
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
        
        # Get normalized prices for each day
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
    print("   " + "-" * 40)
    print("     Label  →  'Label' column")
    print("     Values →  Select ALL 'Day -30' to 'Day 30' columns")
    print("     (Color by and Filter are optional)")
    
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
    print("  4. 04_nvda_full_history.csv        - Full NVIDIA history with event markers")
    print("  5. 05_nvda_ai_era_2020_present.csv - AI era focus (2020-present)")
    print("  6. 06_normalized_price_comparison.csv - Normalized prices (starts at 100)")
    print("  7. 07_volatility_comparison.csv    - Pre/post event volatility")
    print("  8. 08_events_metadata.csv          - Event descriptions and sources")
    print("  9. 09_flourish_line_race.csv       - Flourish Line Chart Race format")
    
    print("\n🎨 RECOMMENDED VISUALIZATIONS:")
    print("-" * 40)
    print("PLOTLY:")
    print("  • Line chart with event markers (04_nvda_full_history.csv)")
    print("  • Animated scatter/line (03_cumulative_returns_long.csv)")
    print("  • Grouped bar chart for volatility (07_volatility_comparison.csv)")
    print("")
    print("FLOURISH:")
    print("  • Line Chart Race (09_flourish_line_race.csv) ← PERFECT FORMAT!")
    print("  • Story with annotations (08_events_metadata.csv)")
    print("  • Bar Chart Race (02_cumulative_returns_wide.csv)")
    print("  • Timeline with cards (08_events_metadata.csv)")
    print("=" * 80)


def main():
    """Main entry point for the script."""
    print("\n" + "=" * 80)
    print("NVIDIA EVENT DATA EXPORTER")
    print("=" * 80)
    print(f"Run time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    
    # Load NVIDIA stock data
    nvda_data = load_nvidia_data()
    
    # Extract event windows
    event_windows = extract_all_event_windows(nvda_data, window_days=30)
    
    # Export all data
    export_all_data(nvda_data, event_windows)
    
    print("\n✅ Script completed successfully!")


if __name__ == '__main__':
    main()
