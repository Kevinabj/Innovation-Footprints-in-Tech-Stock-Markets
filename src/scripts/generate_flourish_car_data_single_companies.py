# =============================================================================
# FLOURISH LINE CHART RACE - CUMULATIVE RETURNS EXPORT
# Generates CSVs for Apple, Tesla, and NVIDIA event cumulative returns
# =============================================================================
import pandas as pd
import numpy as np
import os
import sys
from pathlib import Path

# Get project root (script is in src/scripts/)
SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent.parent

# Add project paths
sys.path.append(str(PROJECT_ROOT))
sys.path.append(str(PROJECT_ROOT / "src"))

import utils.data_extender as data_extender
from utils.data_extender import fetch_kaggle_style_history

# =============================================================================
# CONFIGURATION
# =============================================================================
OUTPUT_DIR = PROJECT_ROOT / 'data' / 'flourish_exports'
os.makedirs(OUTPUT_DIR, exist_ok=True)

WINDOW_DAYS = 30

# =============================================================================
# EVENT DEFINITIONS
# =============================================================================
apple_events = {
    'iPod Launch': {'date': '2001-10-23', 'ticker': 'AAPL'},
    'iPhone Launch': {'date': '2007-06-29', 'ticker': 'AAPL'},
    'iPad Launch': {'date': '2010-04-03', 'ticker': 'AAPL'},
    'iPhone 5S Touch ID': {'date': '2013-09-20', 'ticker': 'AAPL'},
    'Apple Pay Launch': {'date': '2014-10-20', 'ticker': 'AAPL'},
    'AirPods Launch': {'date': '2016-12-13', 'ticker': 'AAPL'},
    'M1 Chip Announcement': {'date': '2020-11-10', 'ticker': 'AAPL'},
    'Vision Pro Announcement': {'date': '2023-06-05', 'ticker': 'AAPL'},
}

tesla_events = {
    'Autopilot Announcement': {'date': '2014-10-10', 'ticker': 'TSLA'},
    'Model 3 First Deliveries': {'date': '2017-07-28', 'ticker': 'TSLA'},
    'Cybertruck Reveal': {'date': '2019-11-21', 'ticker': 'TSLA'},
    'Tesla Bot Announcement': {'date': '2021-08-19', 'ticker': 'TSLA'},
    'Dojo Supercomputer Announcement': {'date': '2021-08-19', 'ticker': 'TSLA'},
    'Cybertruck Deliveries Begin': {'date': '2023-11-30', 'ticker': 'TSLA'},
    'Optimus Gen 2 Reveal': {'date': '2023-12-13', 'ticker': 'TSLA'},
    'FSD v12 Wide Rollout': {'date': '2024-03-16', 'ticker': 'TSLA'},
}

nvidia_events = {
    'CUDA Launch': {'date': '2007-06-23', 'ticker': 'NVDA'},
    'Tesla V100 Launch': {'date': '2017-05-10', 'ticker': 'NVDA'},
    'H100 Hopper Launch': {'date': '2022-03-22', 'ticker': 'NVDA'},
    'DGX-1 Launch': {'date': '2016-04-05', 'ticker': 'NVDA'},
    'RTX 2080 Ti Launch': {'date': '2018-08-20', 'ticker': 'NVDA'},
    'A100 Ampere Launch': {'date': '2020-05-14', 'ticker': 'NVDA'},
    'Arm Acquisition Announcement': {'date': '2020-09-13', 'ticker': 'NVDA'},
    'Blackwell B200 Announcement': {'date': '2024-03-18', 'ticker': 'NVDA'},
}

# =============================================================================
# HELPER FUNCTIONS
# =============================================================================
def extract_event_window(df, event_date, window_days=30):
    """Extract a window of trading days around an event date."""
    df = df.copy()
    df['Date'] = pd.to_datetime(df['Date'])
    event_date = pd.to_datetime(event_date)
    
    # Find the closest trading day to the event date
    df_sorted = df.sort_values('Date')
    idx = df_sorted['Date'].searchsorted(event_date)
    
    if idx >= len(df_sorted):
        idx = len(df_sorted) - 1
    
    # Get the actual event day index
    event_idx = df_sorted.index[idx]
    event_position = df_sorted.index.get_loc(event_idx)
    
    # Calculate window boundaries
    start_pos = max(0, event_position - window_days)
    end_pos = min(len(df_sorted), event_position + window_days + 1)
    
    # Extract window
    window = df_sorted.iloc[start_pos:end_pos].copy()
    
    # Calculate t (days relative to event)
    # t should be negative before event, 0 at event, positive after
    t_start = start_pos - event_position
    window['t'] = range(t_start, t_start + len(window))
    
    # Calculate cumulative return from event day
    event_day_price = window[window['t'] == 0]['Close'].values
    if len(event_day_price) > 0:
        window['Cumulative_Return_From_Event'] = ((window['Close'] / event_day_price[0]) - 1) * 100
    else:
        window['Cumulative_Return_From_Event'] = 0
    
    return window

def create_flourish_df(events_dict, stock_data, company_name):
    """Create Flourish-format DataFrame for a company's events."""
    # Column names for Flourish
    columns = ['Label'] + [f'Day {i}' for i in range(-WINDOW_DAYS, WINDOW_DAYS + 1)]
    
    rows = []
    
    for event_name, event_info in events_dict.items():
        print(f"   Processing: {event_name}")
        
        window = extract_event_window(stock_data, event_info['date'], WINDOW_DAYS)
        
        if window is None or len(window) == 0:
            print(f"      ⚠ Could not extract window for {event_name}")
            continue
        
        # Create row with event name as label
        row = {'Label': event_name}
        
        # Fill in cumulative returns for each day
        for t in range(-WINDOW_DAYS, WINDOW_DAYS + 1):
            col_name = f'Day {t}'
            day_data = window[window['t'] == t]
            
            if len(day_data) > 0:
                row[col_name] = round(day_data['Cumulative_Return_From_Event'].values[0], 2)
            else:
                row[col_name] = None  # Missing data
        
        rows.append(row)
    
    df = pd.DataFrame(rows, columns=columns)
    return df

# =============================================================================
# MAIN EXECUTION
# =============================================================================
if __name__ == "__main__":
    print("="*80)
    print("FLOURISH LINE CHART RACE - CUMULATIVE RETURNS EXPORT")
    print("="*80)
    print(f"Project root: {PROJECT_ROOT}")
    print(f"Output directory: {OUTPUT_DIR}")

    # Load and extend stock data
    print("\n📊 Loading stock data...")
    
    # Set date range
    snapshot_end = pd.Timestamp.utcnow().normalize()
    start_date = '1990-01-01'
    
    # Fetch stock data for each ticker
    print("   Fetching AAPL...")
    aapl_data = fetch_kaggle_style_history('AAPL', start=start_date, end=snapshot_end)
    aapl_data['Date'] = pd.to_datetime(aapl_data['Date'])
    
    print("   Fetching TSLA...")
    tsla_data = fetch_kaggle_style_history('TSLA', start=start_date, end=snapshot_end)
    tsla_data['Date'] = pd.to_datetime(tsla_data['Date'])
    
    print("   Fetching NVDA...")
    nvda_data = fetch_kaggle_style_history('NVDA', start=start_date, end=snapshot_end)
    nvda_data['Date'] = pd.to_datetime(nvda_data['Date'])

    print(f"   ✓ AAPL: {len(aapl_data):,} records")
    print(f"   ✓ TSLA: {len(tsla_data):,} records")
    print(f"   ✓ NVDA: {len(nvda_data):,} records")

    # =============================================================================
    # GENERATE APPLE CSV
    # =============================================================================
    print("\n🍎 Generating Apple Flourish CSV...")
    apple_df = create_flourish_df(apple_events, aapl_data, 'Apple')
    apple_output = OUTPUT_DIR / 'apple_events_cumulative_returns_flourish.csv'
    apple_df.to_csv(apple_output, index=False)
    print(f"   ✓ Saved: {apple_output}")
    print(f"   Events: {len(apple_df)}")

    # =============================================================================
    # GENERATE TESLA CSV
    # =============================================================================
    print("\n⚡ Generating Tesla Flourish CSV...")
    tesla_df = create_flourish_df(tesla_events, tsla_data, 'Tesla')
    tesla_output = OUTPUT_DIR / 'tesla_events_cumulative_returns_flourish.csv'
    tesla_df.to_csv(tesla_output, index=False)
    print(f"   ✓ Saved: {tesla_output}")
    print(f"   Events: {len(tesla_df)}")

    # =============================================================================
    # GENERATE NVIDIA CSV
    # =============================================================================
    print("\n🖥️ Generating NVIDIA Flourish CSV...")
    nvidia_df = create_flourish_df(nvidia_events, nvda_data, 'NVIDIA')
    nvidia_output = OUTPUT_DIR / 'nvidia_events_cumulative_returns_flourish.csv'
    nvidia_df.to_csv(nvidia_output, index=False)
    print(f"   ✓ Saved: {nvidia_output}")
    print(f"   Events: {len(nvidia_df)}")

    # =============================================================================
    # GENERATE COMBINED CSV (All Companies)
    # =============================================================================
    print("\n🌐 Generating Combined Flourish CSV (All Companies)...")

    # Add company prefix to labels
    apple_df_combined = apple_df.copy()
    apple_df_combined['Label'] = 'Apple: ' + apple_df_combined['Label']

    tesla_df_combined = tesla_df.copy()
    tesla_df_combined['Label'] = 'Tesla: ' + tesla_df_combined['Label']

    nvidia_df_combined = nvidia_df.copy()
    nvidia_df_combined['Label'] = 'NVIDIA: ' + nvidia_df_combined['Label']

    combined_df = pd.concat([apple_df_combined, tesla_df_combined, nvidia_df_combined], ignore_index=True)
    combined_output = OUTPUT_DIR / 'all_events_cumulative_returns_flourish.csv'
    combined_df.to_csv(combined_output, index=False)
    print(f"   ✓ Saved: {combined_output}")
    print(f"   Total Events: {len(combined_df)}")

    # =============================================================================
    # SUMMARY
    # =============================================================================
    print("\n" + "="*80)
    print("✓ EXPORT COMPLETE!")
    print("="*80)
    print(f"\nGenerated files in '{OUTPUT_DIR}/':")
    print(f"   1. apple_events_cumulative_returns_flourish.csv  ({len(apple_df)} events)")
    print(f"   2. tesla_events_cumulative_returns_flourish.csv  ({len(tesla_df)} events)")
    print(f"   3. nvidia_events_cumulative_returns_flourish.csv ({len(nvidia_df)} events)")
    print(f"   4. all_events_cumulative_returns_flourish.csv    ({len(combined_df)} events)")
    print("\nColumns: Label, Day -30 to Day 30 (Cumulative Return %)")
    print("="*80)





    # run python src/scripts/generate_flourish_car_data.py to generate the csv files for the Flourish line chart race