# Stocks Data Loader Module

## Overview

The `stocksdataloader.py` module provides a simple, function-based interface for loading stock market data from Kaggle's Stock Market Dataset (`jacksoncrow/stock-market-dataset`).

## Features

- **On-demand loading**: Uses `KaggleDatasetAdapter` for efficient loading of only the stocks you need
- **Simple API**: Easy-to-use functions for common data loading tasks
- **Date range filtering**: Load data for specific time periods
- **Wide format conversion**: Convert multiple stocks into a single dataframe for analysis
- **Built-in validation**: Automatic date parsing and sorting
- **Helpful output**: Informative messages about loaded data

## Installation

Ensure you have the required packages:

```bash
pip install pandas numpy kagglehub matplotlib seaborn
```

## Quick Start

### Basic Usage

```python
from src.data import stocksdataloader as sdl

# Load a single stock
aapl_df = sdl.load_stock_data('AAPL')
print(aapl_df.head())
```

### Load Multiple Stocks

```python
# Load several stocks at once
tickers = ['AAPL', 'MSFT', 'GOOGL', 'NVDA']
stocks_data = sdl.load_multiple_stocks(tickers)

# Access individual stock data
aapl = stocks_data['AAPL']
msft = stocks_data['MSFT']
```

### Quick Load (Shortcut)

```python
# Even simpler syntax
stocks = sdl.quick_load('AAPL', 'MSFT', 'GOOGL')
```

### Load Stocks in a Date Range

```python
# Load stocks for a specific period
data = sdl.load_stocks_in_date_range(
    tickers=['AAPL', 'MSFT', 'TSLA'],
    start_date='2020-01-01',
    end_date='2024-12-31'
)
```

### Combine Stocks into Wide Format

```python
# Load multiple stocks
stocks = sdl.load_multiple_stocks(['AAPL', 'MSFT', 'GOOGL'])

# Combine closing prices into a single dataframe
closing_prices = sdl.combine_stocks_to_wide_format(stocks, column='Close')

# Now you have a dataframe with Date as index and one column per stock
print(closing_prices.head())
```

## Available Functions

### Core Functions

#### `load_stock_data(ticker, parse_dates=True)`
Load data for a single stock ticker.

**Parameters:**
- `ticker` (str): Stock ticker symbol (e.g., 'AAPL')
- `parse_dates` (bool): If True, convert Date column to datetime and sort by date

**Returns:**
- `pd.DataFrame`: Stock data with columns [Date, Open, High, Low, Close, Adj Close, Volume]

**Example:**
```python
df = sdl.load_stock_data('AAPL')
```

---

#### `load_multiple_stocks(tickers, parse_dates=True, verbose=True)`
Load data for multiple stock tickers.

**Parameters:**
- `tickers` (List[str]): List of stock ticker symbols
- `parse_dates` (bool): If True, convert Date column to datetime
- `verbose` (bool): If True, print loading status for each ticker

**Returns:**
- `Dict[str, pd.DataFrame]`: Dictionary mapping tickers to their dataframes

**Example:**
```python
data = sdl.load_multiple_stocks(['AAPL', 'MSFT', 'GOOGL'])
```

---

#### `load_stocks_in_date_range(tickers, start_date, end_date, verbose=True)`
Load stock data filtered by a specific date range.

**Parameters:**
- `tickers` (List[str]): List of stock ticker symbols
- `start_date` (str or pd.Timestamp): Start date (e.g., '2020-01-01')
- `end_date` (str or pd.Timestamp): End date (e.g., '2023-12-31')
- `verbose` (bool): If True, print loading status

**Returns:**
- `Dict[str, pd.DataFrame]`: Dictionary mapping tickers to filtered dataframes

**Example:**
```python
data = sdl.load_stocks_in_date_range(
    ['AAPL', 'MSFT'], 
    '2020-01-01', 
    '2023-12-31'
)
```

---

#### `quick_load(*tickers)`
Quick load function with simplified syntax.

**Parameters:**
- `*tickers`: Variable number of ticker symbols

**Returns:**
- `Dict[str, pd.DataFrame]`: Dictionary of stock dataframes

**Example:**
```python
data = sdl.quick_load('AAPL', 'MSFT', 'GOOGL')
```

---

### Helper Functions

#### `get_stock_summary(ticker)`
Get a summary of statistics for a single stock.

**Parameters:**
- `ticker` (str): Stock ticker symbol

**Returns:**
- `Dict`: Summary statistics including date range, record count, price stats

**Example:**
```python
summary = sdl.get_stock_summary('AAPL')
print(f"Records: {summary['records']}")
print(f"Date range: {summary['date_range']}")
```

---

#### `combine_stocks_to_wide_format(data, column='Close')`
Combine multiple stock dataframes into a single wide-format dataframe.

**Parameters:**
- `data` (Dict[str, pd.DataFrame]): Dictionary of stock dataframes
- `column` (str): Column to extract (e.g., 'Close', 'Open', 'Volume')

**Returns:**
- `pd.DataFrame`: Wide-format dataframe with Date index and ticker columns

**Example:**
```python
stocks = sdl.load_multiple_stocks(['AAPL', 'MSFT', 'GOOGL'])
prices = sdl.combine_stocks_to_wide_format(stocks, column='Close')
```

---

#### `get_common_tickers()`
Get a dictionary of common ticker symbols grouped by category.

**Returns:**
- `Dict[str, List[str]]`: Dictionary mapping categories to ticker lists

**Example:**
```python
tickers = sdl.get_common_tickers()
print(tickers['tech'])  # ['AAPL', 'MSFT', 'GOOGL', ...]
print(tickers['finance'])  # ['JPM', 'BAC', 'WFC', ...]
```

**Available categories:**
- `tech`: Technology companies
- `finance`: Financial institutions
- `healthcare`: Healthcare and pharma companies
- `retail`: Retail companies
- `energy`: Energy sector
- `automotive`: Automotive manufacturers
- `entertainment`: Entertainment and media
- `telecom`: Telecommunications
- `industrial`: Industrial companies

---

## DataFrame Structure

The loaded dataframes have the following columns:

| Column | Description |
|--------|-------------|
| Date | Trading date (datetime) |
| Open | Opening price |
| High | Highest price during the day |
| Low | Lowest price during the day |
| Close | Closing price |
| Adj Close | Adjusted closing price |
| Volume | Trading volume |

## Example Workflow

Here's a complete workflow for analyzing tech stocks:

```python
from src.data import stocksdataloader as sdl
import matplotlib.pyplot as plt

# 1. Get common tech tickers
tickers = sdl.get_common_tickers()
tech_stocks = tickers['tech'][:5]  # Get first 5 tech stocks

# 2. Load stock data for the COVID-19 period
data = sdl.load_stocks_in_date_range(
    tickers=tech_stocks,
    start_date='2020-01-01',
    end_date='2023-12-31'
)

# 3. Combine into wide format for analysis
closing_prices = sdl.combine_stocks_to_wide_format(data, column='Close')

# 4. Calculate daily returns
returns = closing_prices.pct_change()

# 5. Visualize
closing_prices.plot(figsize=(14, 6), title='Tech Stocks Performance (2020-2023)')
plt.ylabel('Price (USD)')
plt.xlabel('Date')
plt.show()

# 6. Get summary statistics
for ticker in tech_stocks:
    summary = sdl.get_stock_summary(ticker)
    print(f"\n{ticker}:")
    print(f"  Records: {summary['records']:,}")
    print(f"  Date range: {summary['date_range']}")
    print(f"  Price range: ${summary['price_stats']['min_close']:.2f} - ${summary['price_stats']['max_close']:.2f}")
```

## Testing the Module

You can test the module by running it directly:

```bash
python src/data/stocksdataloader.py
```

This will run example usage demonstrating all key features.

## Error Handling

The module includes built-in error handling:

- If a ticker is not found, it will print an error message and skip that ticker
- When loading multiple stocks, failed tickers are tracked and reported
- Date parsing errors are handled gracefully

## Performance Tips

1. **Use date range filtering**: If you only need recent data, use `load_stocks_in_date_range()` to reduce memory usage
2. **Load only what you need**: Don't load all stocks at once; load specific tickers you're analyzing
3. **Wide format for analysis**: Use `combine_stocks_to_wide_format()` when you need to compare multiple stocks

## Dataset Information

- **Source**: Kaggle - `jacksoncrow/stock-market-dataset`
- **Content**: Historical stock prices for S&P 500 companies
- **Date Range**: Varies by company, typically from IPO date to April 2020
- **Update Frequency**: Static dataset (not real-time)

## Troubleshooting

### Import Error
If you get an import error, make sure you're running from the project root:
```python
import sys
sys.path.append('.')
from src.data import stocksdataloader as sdl
```

### Kaggle Authentication
If you're not authenticated with Kaggle, follow the kagglehub setup instructions:
1. Create a Kaggle account
2. Go to Account Settings > API > Create New API Token
3. Place the downloaded `kaggle.json` in the appropriate location

