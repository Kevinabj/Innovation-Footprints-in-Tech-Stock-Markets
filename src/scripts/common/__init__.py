# Common utilities for event analysis notebooks

# Single-company analysis (Tesla, NVIDIA, Apple)
from .event_analysis_utils import (
    extract_event_window,
    extract_all_event_windows,
    plot_abnormal_car_placebo_and_volume,
    build_event_summary_df,
)
from .data_loading_utils import (
    load_stock_data,
    compute_returns,
    setup_environment,
)
from .event_stats_utils import (
    compute_event_statistics,
    compute_all_event_statistics,
    print_event_statistics_summary,
)

# Sector-wide analysis (Innovation Sector, Healthcare Sector)
from .sector_data_utils import (
    fetch_stock_data,
    fetch_multiple_stocks,
    compute_returns_for_all,
    create_combined_dataframe,
)
from .sector_event_utils import (
    extract_event_window_single,
    extract_event_windows_multi,
    extract_all_event_windows_sector,
    compute_sector_event_statistics,
    print_sector_statistics_summary,
    get_top_performers_by_event,
    get_worst_performers_by_event,
)

__all__ = [
    # Single-company event window extraction
    'extract_event_window',
    'extract_all_event_windows',
    'plot_abnormal_car_placebo_and_volume',
    'build_event_summary_df',
    # Single-company data loading
    'load_stock_data',
    'compute_returns',
    'setup_environment',
    # Single-company statistics
    'compute_event_statistics',
    'compute_all_event_statistics',
    'print_event_statistics_summary',
    # Sector-wide data loading
    'fetch_stock_data',
    'fetch_multiple_stocks',
    'compute_returns_for_all',
    'create_combined_dataframe',
    # Sector-wide event analysis
    'extract_event_window_single',
    'extract_event_windows_multi',
    'extract_all_event_windows_sector',
    'compute_sector_event_statistics',
    'print_sector_statistics_summary',
    'get_top_performers_by_event',
    'get_worst_performers_by_event',
]
