# Innovation Footprints in Stock Markets

## Website link: https://ydib11.github.io/Swissdata/

## Abstract 
This project examines whether public stock markets recognize transformative innovations in real time or only in hindsight. We identify well-documented innovation milestones, such as the launch of the first iPhone or major biotech breakthroughs, and analyze stock price movements and trading volumes around those dates. The objective is to determine if markets show immediate signals of recognition, through abnormal returns, trading-volume spikes, or pre-announcement drift, or if the impact only becomes visible later as the technology proves itself. 

Using daily OHLCV data from U.S. tech and biotech firms, we constructed an event calendar with 45 innovation events across 6 categories, aligned events to trading days, and ran comprehensive event studies to compute abnormal returns and cumulative abnormal returns (CAR). We analyzed both single-company events and sector-wide spillover effects, identified distinct innovation patterns, and developed an innovation scoring framework. The analysis spans from 2001 (iPod launch) to 2024 (latest AI and healthcare innovations), providing insights into how quickly markets process and price major technological developments and whether innovation leaves timely and measurable signatures in stock market data.

---

### Quickstart

```bash
# clone project
git clone <project link>
cd <project repo>

# [OPTIONAL] create conda environment
conda create -n <env_name> python=3.11
conda activate <env_name>

# install requirements
pip install -r pip_requirements.txt

# Load data (first time only - will download from Kaggle)
# Run Cell 3 in results.ipynb to load stock data
# The loader automatically handles data location and Windows compatibility
```

### Running Analyses

**Main Pipeline:**
- `results.ipynb` - Complete analysis pipeline (Steps 1-7) covering the results of  all notebooks listed below.

**Single-Company Event Analyses:**
- `apple_event_analysis.ipynb` - Analyzes 8 Apple innovation events
- `nvidia_event_analysis.ipynb` - Analyzes 8 NVIDIA innovation events  
- `tesla_event_analysis.ipynb` - Analyzes 8 Tesla innovation events

**Sector-Wide Analyses:**
- `innovation_sector_event_analysis.ipynb` - Cross-sector innovation impact (13 events)
- `healthcare_sector_event_analysis.ipynb` - Healthcare innovation impact (10 events)

**Pattern Discovery:**
- `innovation_pattern_identification.ipynb` - Identifies innovation archetypes and patterns
- `stock_comovement_analysis.ipynb` - Analyzes stock comovement around events

---

## Project Structure

The project is organized as follows:

```
├── data/
│   ├── ticker_sectors.csv                    # Company sector classifications
│   ├── apple_event_exports/                   # Apple event analysis exports
│   ├── nvidia_event_exports/                 # NVIDIA event analysis exports
│   ├── tesla_event_exports/                  # Tesla event analysis exports
│   ├── healthcare_sector_exports/            # Healthcare sector analysis exports
│   ├── innovation_sector_exports/             # Innovation sector analysis exports
│   ├── innovation_patterns/                  # Innovation pattern visualizations
│   ├── comovement_exports/                   # Stock comovement analysis
│   ├── flourish_exports/                     # Flourish visualization data
│   └── stock-market-dataset/                  # Historical stock data (1965-2019)
│
├── src/
│   ├── data/
│   │   ├── events_catalog.py                 # Centralized innovation events database
│   │   ├── stock_dataloader.py               # Stock data loading utilities
│   │   ├── stocksdataloader.py               # Alternative data loader
│   │   └── README_STOCKS_DATALOADER.md       # Data loader documentation
│   │
│   ├── models/
│   │   └── some_model.py                     # Model definitions
│   │
│   ├── scripts/
│   │   ├── common/                           # Shared utilities for all analyses
│   │   │   ├── data_loading_utils.py         # Data loading helpers
│   │   │   ├── event_analysis_utils.py       # Event window extraction
│   │   │   ├── event_stats_utils.py          # Event statistics computation
│   │   │   ├── sector_data_utils.py          # Sector-wide data utilities
│   │   │   └── sector_event_utils.py          # Sector event analysis
│   │   │
│   │   ├── apple/                            # Apple-specific analysis scripts
│   │   │   ├── apple_event_plotting.py
│   │   │   └── export_apple_event_data.py
│   │   │
│   │   ├── nvidia/                           # NVIDIA-specific analysis scripts
│   │   │   ├── nvidia_event_plotting.py
│   │   │   └── export_nvidia_event_data.py
│   │   │
│   │   ├── tesla/                            # Tesla-specific analysis scripts
│   │   │   ├── tesla_event_plotting.py
│   │   │   └── export_tesla_event_data.py
│   │   │
│   │   ├── healthcare/                       # Healthcare sector scripts
│   │   │   ├── generate_healthcare_companies.py
│   │   │   ├── generate_healthcare_flourish_data.py
│   │   │   ├── healthcare_plotly_visualizations.py
│   │   │   └── ...
│   │   │
│   │   ├── tech_com/                         # Innovation sector scripts
│   │   │   ├── generate_innovation_companies.py
│   │   │   ├── generate_innovation_flourish_data.py
│   │   │   ├── innovation_plotly_visualizations.py
│   │   │   └── ...
│   │   │
│   │   ├── innovation_patterns/               # Innovation pattern analysis
│   │   │   ├── generate_innovation_dashboard.py
│   │   │   ├── innovation_pattern_plotting.py
│   │   │   └── ...
│   │   │
│   │   ├── functions.py                      # Core analysis functions
│   │   ├── preprocessing.py                  # Data preprocessing
│   │   └── ...                               # Additional utility scripts
│   │
│   └── utils/
│       ├── event_analysis.py                 # Event study analysis utilities
│       ├── innovation_scorer.py              # Innovation signature scoring
│       ├── charting.py                       # Interactive charting utilities
│       ├── correlations.py                   # Correlation analysis
│       ├── data_utils.py                     # Data manipulation utilities
│       ├── stock_analyzer.py                 # Stock analysis tools
│       └── ...                               # Additional utility modules
│
├── notebooks/
│   ├── apple_event_analysis.ipynb            # Apple innovation events analysis
│   ├── nvidia_event_analysis.ipynb          # NVIDIA innovation events analysis
│   ├── tesla_event_analysis.ipynb            # Tesla innovation events analysis
│   ├── innovation_sector_event_analysis.ipynb # Cross-sector innovation analysis
│   ├── healthcare_sector_event_analysis.ipynb # Healthcare innovation analysis
│   ├── innovation_pattern_identification.ipynb # Innovation pattern discovery
│   ├── stock_comovement_analysis.ipynb      # Stock comovement analysis
│   ├── data_story.ipynb                      # Data story narrative notebook
│   └── event_analysis.ipynb                  # Standalone event analysis
│
├── tests/
│   └── test_some_model_on_some_sample.py
│
├── results.ipynb                             # Main analysis pipeline
├── pip_requirements.txt                      # Python dependencies
├── README.md                                 # This file
└── .gitignore
```

---

## Research Questions

This project addresses the following key questions:

1. **Immediate Market Recognition**: Do tech stocks show positive abnormal returns and higher trading volume immediately after major innovation announcements?

2. **Pre-Announcement Effects**: Do stocks show price increases before the announcement, suggesting anticipation or early information leakage?

3. **Spillover Effects**: Do other companies' stocks move as well when a firm announces a breakthrough (e.g., suppliers, competitors, partners), indicating spillover effects across the industry?

4. **Contextual Variation**: Do these reactions vary depending on context, such as:
   - Type of innovation (device, platform/OS, chip, cloud service, AI hardware/model)
   - Company size (mega-cap vs smaller firms)
   - Tech segment (hardware, semiconductors, software/cloud)
   - Time period (e.g., 2005–2010 vs 2011–2019, pre-AI era vs AI era)

5. **Innovation Patterns**: Can we identify distinct patterns in how markets respond to different types of innovations?

6. **Healthcare Innovations**: How do healthcare innovations (drug approvals, medical AI) compare to tech innovations in market response?

---

## Datasets

### Primary Data Sources

**1. Historical Stock Data (1965-2019)**  
- Source: Kaggle dataset (`jacksoncrow/stock-market-dataset`)
- Format: Daily OHLCV data for U.S. stocks
- Location: `data/stock-market-dataset/`
- Automatic loading via `kagglehub` with fallback to manual ZIP extraction

**2. Yahoo Finance Data Extension**  
- Extends historical data to recent dates (2020-present)
- Fetches data for selected tech and healthcare tickers
- Automatically merges with historical data without duplicates
- Cached for efficient repeated analyses
- Implementation: `src/data/stock_dataloader.py`, `src/utils/data_extender.py`

**3. Events Catalog** (`src/data/events_catalog.py`)  
- **45 innovation events** across 6 categories:
  - Tesla: 8 events (Autopilot, Model 3, Cybertruck, FSD, etc.)
  - NVIDIA: 8 events (CUDA, V100, H100, A100, Blackwell, etc.)
  - Apple: 8 events (iPod, iPhone, iPad, M1 Chip, Vision Pro, etc.)
  - Innovation Sector: 13 cross-sector events (S3, TensorFlow, GPT-4, etc.)
  - Healthcare Drugs: 7 events (mRNA vaccines, GLP-1, CRISPR, etc.)
  - Healthcare Tech: 3 events (AlphaFold 2, GPT-4 Medical, Da Vinci 5)
- Each event includes: date, ticker, description, source URL, domain, event type
- Dates normalized to US/Eastern timezone
- Events after 16:00 ET anchored to next trading day
- All events verified with source URLs

**4. Sector Classifications** (`data/ticker_sectors.csv`)  
- Company sector and industry classifications
- Used for sector-wide analysis and filtering

---

## Methods

### Data Collection & Management

**1. Stock Data Loading** (`src/data/stock_dataloader.py`, `src/scripts/common/data_loading_utils.py`)  
- Fetches daily OHLCV stock data from Yahoo Finance API with caching support
- Loads historical data from Kaggle dataset (1965-2019)
- Handles multi-device compatibility and Windows-specific issues (PRN.csv)
- Automatic data extension to recent dates via Yahoo Finance

**2. Events Catalog** (`src/data/events_catalog.py`)  
- Centralized database of innovation events across multiple categories:
  - **Tesla Events** (8 events): Autopilot, Model 3, Cybertruck, FSD, etc.
  - **NVIDIA Events** (8 events): CUDA, V100, H100, A100, Blackwell, etc.
  - **Apple Events** (8 events): iPod, iPhone, iPad, M1 Chip, Vision Pro, etc.
  - **Innovation Sector Events** (13 events): S3, iPhone, TensorFlow, GPT-4, etc.
  - **Healthcare Drug Events** (7 events): mRNA vaccines, GLP-1 drugs, CRISPR, etc.
  - **Healthcare Tech Events** (3 events): AlphaFold 2, GPT-4 Medical, Da Vinci 5
- Each event includes: date, ticker, description, source URL, domain, event type
- Helper functions for querying events by ticker, category, or date range

**3. Data Cleaning** (`src/scripts/functions.py`, `src/utils/data_utils.py`)  
- Removes anomalous prices (>$10k), validates adjusted close values
- Detects stock splits (>50% jumps), eliminates duplicates
- Handles missing values via forward-fill, interpolation, or dropping
- Validates data integrity and consistency

### Analysis Methods

**1. Event Study Analysis** (`src/utils/event_analysis.py`, `src/scripts/common/event_analysis_utils.py`)  
- Extracts event windows (±30 days around event dates)
- Computes cumulative abnormal returns (CAR)
- Calculates event-day returns, volume spikes, and pre-announcement drift
- Supports both single-company and sector-wide event studies
- Generates event statistics: mean CAR, winner ratios, volatility changes

**2. Innovation Scoring** (`src/utils/innovation_scorer.py`)  
- Computes innovation signature scores based on:
  - Event-day return magnitude
  - 30-day cumulative return
  - Volume spike intensity
  - Volatility change
  - Winner ratio (for sector events)
- Categorizes innovations into tiers (High/Medium/Low impact)
- Enables cross-event and cross-sector comparisons

**3. Pattern Identification** (`innovation_pattern_identification.ipynb`)  
- Identifies three innovation archetypes:
  - **Instant Footprint**: High event-day return, high 30-day return
  - **Delayed Recognition**: Low event-day return, high 30-day return
  - **Anticipated**: High event-day return, low 30-day return
- Analyzes patterns across event types, sectors, and time periods
- Validates patterns with out-of-sample testing

**4. Sector-Wide Analysis** (`src/scripts/common/sector_event_utils.py`)  
- Analyzes spillover effects across entire sectors
- Identifies primary beneficiaries and losers for each innovation
- Computes winner ratios (percentage of companies with positive returns)
- Tracks cumulative sector performance over time

**5. Stock Comovement Analysis** (`stock_comovement_analysis.ipynb`)  
- Analyzes how stocks move together around innovation events
- Identifies correlated movements across suppliers, competitors, partners
- Visualizes comovement patterns and network effects

### Technical Analysis

**1. Volatility Measures** (`src/scripts/functions.py`)  
- Calculates rolling standard deviation of returns over 5-day, 20-day, and 60-day windows
- Quantifies short-term, monthly, and quarterly risk
- Compares pre-event vs post-event volatility

**2. Technical Indicators** (`src/scripts/functions.py`)  
- Generates moving averages (5/20/50/200-day)
- Momentum indicators (5/20-day rate of change)
- Volume moving average (20-day) and volume ratio (current/average)
- RSI and other technical indicators

**3. Correlation Analysis** (`src/utils/stock_analyzer.py`, `src/utils/stats_dashboard.py`)  
- Computes Pearson, Spearman, and Kendall correlations
- Cross-stock correlations (single feature across stocks)
- Cross-feature correlations (multiple features within stock)
- Rolling 1-year correlation windows

### Visualization & Export

**1. Interactive Visualizations** (`src/utils/charting.py`, `src/scripts/*/plotting.py`)  
- Interactive Plotly charts with zoom/pan controls
- Cumulative return charts with event windows
- Volume analysis charts
- Multi-event comparison visualizations
- Sector-wide performance dashboards

**2. Flourish Data Exports** (`src/scripts/*/generate_flourish_*.py`)  
- Exports data in Flourish-compatible formats
- Line chart races for cumulative returns over time
- Bar chart races for sector performance
- Timeline visualizations

**3. Innovation Dashboard** (`src/scripts/innovation_patterns/generate_innovation_dashboard.py`)  
- Interactive dashboard for exploring innovation scores
- Filterable by sector, event type, time period
- Visual exploration of innovation patterns

---

## Key Outputs & Findings

### Analysis Results

**Event Analysis Exports:**
- Individual event visualizations (Plotly HTML files)
- Cumulative return charts with ±30 day windows
- Event summary statistics (CSV exports)
- Multi-event comparison visualizations

**Sector Analysis:**
- Top 25 companies by market cap for each sector
- Winner/loser ratios for each innovation event
- Primary beneficiaries identification
- Sector-wide cumulative return analysis

**Innovation Patterns:**
- Three innovation archetypes identified:
  - **Instant Footprint**: Immediate market recognition
  - **Delayed Recognition**: Gradual market appreciation
  - **Anticipated**: Pre-announcement price movements
- Innovation signature scores for all events
- Pattern validation with out-of-sample testing

**Visualizations:**
- Interactive Plotly dashboards
- Flourish line chart races
- Flourish bar chart races
- Innovation score explorer dashboard
- Correlation heatmaps and scatter plots

### Data Exports

All analysis results are exported to `data/` subdirectories:
- `data/apple_event_exports/` - Apple event analysis results
- `data/nvidia_event_exports/` - NVIDIA event analysis results
- `data/tesla_event_exports/` - Tesla event analysis results
- `data/healthcare_sector_exports/` - Healthcare sector analysis
- `data/innovation_sector_exports/` - Innovation sector analysis
- `data/innovation_patterns/` - Pattern identification results
- `data/flourish_exports/` - Flourish visualization data

---

## Team Organization

**Team Structure:** 5 members working collaboratively on shared pipeline
| Member | Contributions |
|--------|---------------|
| **Kevin Aboujaoude** | Data analysis, statistical modeling, and plotting. Implemented event study methodology and generated visualizations for company-specific and sector-wide analyses. |
| **Rami Aschkar** | Repository organization and code structuring. Refactored codebase into modular components, established project architecture, and ensured code quality. |
| **Youssef Dib** | Website development. Built the data story website using Jekyll/GitHub Pages, designed the layout, and integrated interactive visualizations. |
| **Chloé Abou Halka** | Data story writing and README documentation. Crafted the narrative for the data story, wrote analysis interpretations, and maintained project documentation. |
| **Michel Bassil** | Data story contributions and code review. Provided feedback on visualizations and analysis, contributed to narrative development, and validated results. |




