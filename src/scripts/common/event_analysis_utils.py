"""
Event Analysis Utilities

Common functions for extracting event windows from stock data.
Used across Tesla, NVIDIA, Apple, and other event analysis notebooks.
"""

import pandas as pd
import numpy as np
from typing import Dict, Optional, Any


def extract_event_window(
    df: pd.DataFrame,
    event_date: str,
    window_days: int = 30,
    verbose: bool = True
) -> Optional[pd.DataFrame]:
    """
    Extract event window around a specific date.
    
    Parameters:
    -----------
    df : pd.DataFrame
        Stock data with Date column
    event_date : str or pd.Timestamp
        Event date
    window_days : int
        Number of trading days before and after event
    verbose : bool
        Whether to print warnings for non-trading days
        
    Returns:
    --------
    pd.DataFrame : Event window data with relative time index, or None if data unavailable
    
    The returned DataFrame includes:
    - Original columns from df
    - 't': Relative time index (t=0 at event day)
    - 'Cumulative_Return_From_Event': Cumulative return from event day close price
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
        if verbose:
            print(f"   ⚠️  Event date {event_date.date()} not a trading day, using {df.loc[event_idx, 'Date'].date()}")
    
    # Extract window
    start_idx = max(0, event_idx - window_days)
    end_idx = min(len(df) - 1, event_idx + window_days)
    
    window_data = df.iloc[start_idx:end_idx + 1].copy()
    
    # Add relative time index (t=0 at event)
    window_data['t'] = range(
        -len(window_data[window_data['Date'] <= df.loc[event_idx, 'Date']]) + 1, 
        len(window_data[window_data['Date'] > df.loc[event_idx, 'Date']]) + 1
    )
    
    # Calculate cumulative return from t=0
    event_close = window_data[window_data['t'] == 0]['Close'].values[0]
    window_data['Cumulative_Return_From_Event'] = ((window_data['Close'] / event_close) - 1) * 100
    
    return window_data


def extract_all_event_windows(
    stock_data: pd.DataFrame,
    events: Dict[str, Dict[str, Any]],
    window_days: int = 30,
    event_emoji: str = "📊",
    verbose: bool = True
) -> Dict[str, pd.DataFrame]:
    """
    Extract event windows for all events in a dictionary.
    
    Parameters:
    -----------
    stock_data : pd.DataFrame
        Stock data with Date column and price data
    events : Dict[str, Dict]
        Dictionary of events where keys are event names and values contain at least 'date' key
        Example:
        {
            'Event Name': {
                'date': '2020-01-15',
                'ticker': 'AAPL',
                'description': '...',
                ...
            }
        }
    window_days : int
        Number of trading days before and after each event
    event_emoji : str
        Emoji to use in print statements
    verbose : bool
        Whether to print progress and details
        
    Returns:
    --------
    Dict[str, pd.DataFrame] : Dictionary mapping event names to their window DataFrames
    """
    if verbose:
        print("=" * 80)
        print("EXTRACTING EVENT WINDOWS")
        print("=" * 80)
    
    event_windows = {}
    
    for event_name, event_info in events.items():
        if verbose:
            print(f"\n{event_emoji} {event_name} ({event_info['date']})")
        
        window_data = extract_event_window(
            stock_data, 
            event_info['date'], 
            window_days=window_days,
            verbose=verbose
        )
        
        if window_data is not None:
            event_windows[event_name] = window_data
            if verbose:
                print(f"   ✓ Extracted window: {len(window_data)} days")
                print(f"   Date range: {window_data['Date'].min().date()} to {window_data['Date'].max().date()}")
                print(f"   Pre-event days: {(window_data['t'] < 0).sum()}")
                print(f"   Post-event days: {(window_data['t'] > 0).sum()}")
        else:
            if verbose:
                print(f"   ✗ Could not extract window (data not available)")
    
    if verbose:
        print("\n" + "=" * 80)
        print(f"✓ Extracted windows for {len(event_windows)} events")
        print("=" * 80)
    
    return event_windows
import numpy as np
import pandas as pd
import plotly.graph_objects as go

def plot_abnormal_car_placebo_and_volume(
    df,
    events,                     # dict: event_name -> {"date": "..."} or event_name -> "YYYY-MM-DD"
    ticker="AAPL",
    market_ticker="SPY",
    price_col="Close",
    win=30,
    est=250,
    gap=30,
    n_placebo=200,
    seed=0,
):
    # ---------- small helpers (kept inside, so results.ipynb stays clean) ----------
    def _market_ret(df_):
        if market_ticker in set(df_["Ticker"]):
            m = (df_[df_["Ticker"] == market_ticker][["Date", "Return"]]
                 .dropna().sort_values("Date").set_index("Date")["Return"])
        else:
            m = df_.dropna(subset=["Return"]).groupby("Date")["Return"].mean()
        return m

    def _event_window_abnormal(df_ticker, market_ret, event_date):
        dft = df_ticker.dropna(subset=["Date"]).sort_values("Date").reset_index(drop=True)
        event_date = pd.to_datetime(event_date)

        idx = dft["Date"].searchsorted(event_date)  # nearest trading day on/after
        if idx >= len(dft) or idx - win < 0 or idx + win >= len(dft):
            return None

        # estimation: [idx-(est+gap), idx-gap)
        est_start = max(0, idx - (est + gap))
        est_end   = max(0, idx - gap)
        est_df = dft.iloc[est_start:est_end].copy()
        est_df = est_df.join(market_ret.rename("Rm"), on="Date").dropna(subset=["Return", "Rm"])
        if len(est_df) < 40:
            return None

        # fit market model: R = alpha + beta*Rm
        X = np.column_stack([np.ones(len(est_df)), est_df["Rm"].to_numpy()])
        y = est_df["Return"].to_numpy()
        alpha, beta = np.linalg.lstsq(X, y, rcond=None)[0]

        # event window
        w = dft.iloc[idx - win : idx + win + 1].copy()
        w = w.join(market_ret.rename("Rm"), on="Date")
        w["AR"]  = w["Return"] - (alpha + beta * w["Rm"])
        w["CAR"] = w["AR"].fillna(0).cumsum()
        w["t"]   = np.arange(-win, win + 1)

        # abnormal volume vs estimation median
        if "Volume" in w.columns and "Volume" in est_df.columns:
            base = est_df["Volume"].median()
            w["Abn_Vol"] = (w["Volume"] / base - 1) if (pd.notna(base) and base > 0) else np.nan
        else:
            w["Abn_Vol"] = np.nan

        return w[["Date", "t", "Return", "AR", "CAR", "Volume", "Abn_Vol"]]

    def _matrix(windows, col):
        M = pd.concat([w.set_index("t")[col] for w in windows], axis=1)
        return M

    def _stats(M):
        return pd.DataFrame({
            "mean":   M.mean(axis=1),
            "p10":    M.quantile(0.10, axis=1),
            "p90":    M.quantile(0.90, axis=1),
            "median": M.median(axis=1),
            "p25":    M.quantile(0.25, axis=1),
            "p75":    M.quantile(0.75, axis=1),
        })

    def _dark_layout(fig, title, ytitle, height=450):
        fig.update_layout(
            template="plotly_dark",
            paper_bgcolor="#050814",
            plot_bgcolor="#0d1024",
            font=dict(color="#e8edff"),
            title=dict(text=title, x=0.5),
            hovermode="x unified",
            height=height,
            margin=dict(t=70, l=60, r=25, b=55),
            legend=dict(bgcolor="rgba(13,16,36,0.75)", bordercolor="rgba(255,255,255,0.12)", borderwidth=1),
        )
        fig.update_xaxes(title_text="t (trading days relative to event)", gridcolor="rgba(255,255,255,0.06)", zerolinecolor="rgba(255,255,255,0.12)")
        fig.update_yaxes(title_text=ytitle, gridcolor="rgba(255,255,255,0.06)", zerolinecolor="rgba(255,255,255,0.12)")
        fig.add_vline(x=0, line_width=1.4, line_dash="dash", line_color="rgba(255,255,255,0.7)")
        fig.add_hline(y=0, line_width=1.0, line_dash="dot",  line_color="rgba(255,255,255,0.25)")
        return fig

    # ---------- prep ----------
    df = df.sort_values(["Ticker", "Date"]).copy()
    df["Date"] = pd.to_datetime(df["Date"])

    if "Return" not in df.columns:
        df["Return"] = df.groupby("Ticker")[price_col].pct_change()

    market_ret = _market_ret(df)
    dft = df[df["Ticker"] == ticker].copy()

    # ---------- real windows ----------
    real_windows = []
    for name, info in events.items():
        d = info.get("date") if isinstance(info, dict) else info
        w = _event_window_abnormal(dft, market_ret, d)
        if w is not None:
            w["Event"] = name
            real_windows.append(w)

    # ---------- placebo windows ----------
    rng = np.random.default_rng(seed)
    min_i = est + gap + win
    max_i = len(dft) - win - 1
    if max_i <= min_i:
        raise ValueError("Not enough history for estimation+gap+window on this ticker.")

    placebo_idxs = rng.integers(min_i, max_i, size=n_placebo)

    placebo_windows = []
    dft_sorted = dft.dropna(subset=["Date"]).sort_values("Date").reset_index(drop=True)
    for i in placebo_idxs:
        fake_date = dft_sorted.iloc[i]["Date"]
        w = _event_window_abnormal(dft_sorted, market_ret, fake_date)
        if w is not None:
            placebo_windows.append(w)

    # ---------- matrices ----------
    real_car_M = _matrix(real_windows, "CAR")
    plc_car_M  = _matrix(placebo_windows, "CAR")
    real_vol_M = _matrix(real_windows, "Abn_Vol")

    real_car = _stats(real_car_M)
    plc_car  = _stats(plc_car_M)
    vol      = _stats(real_vol_M)

    t = real_car.index

    # ---------- plot 1: CAR real vs placebo ----------
    fig_car = go.Figure()

    # real band (10–90)
    fig_car.add_trace(go.Scatter(x=t, y=100*real_car["p90"], mode="lines", line=dict(width=0), showlegend=False, hoverinfo="skip"))
    fig_car.add_trace(go.Scatter(x=t, y=100*real_car["p10"], mode="lines", line=dict(width=0),
                                 fill="tonexty", fillcolor="rgba(93,240,255,0.18)", name="Real (10–90%)", hoverinfo="skip"))
    fig_car.add_trace(go.Scatter(x=t, y=100*real_car["mean"], mode="lines",
                                 line=dict(color="#5df0ff", width=2.8), name="Real (mean)",
                                 hovertemplate="t=%{x}<br>CAR=%{y:.2f}%<extra></extra>"))

    # placebo band (10–90)
    fig_car.add_trace(go.Scatter(x=t, y=100*plc_car["p90"], mode="lines", line=dict(width=0), showlegend=False, hoverinfo="skip"))
    fig_car.add_trace(go.Scatter(x=t, y=100*plc_car["p10"], mode="lines", line=dict(width=0),
                                 fill="tonexty", fillcolor="rgba(159,176,255,0.14)", name="Placebo (10–90%)", hoverinfo="skip"))
    fig_car.add_trace(go.Scatter(x=t, y=100*plc_car["mean"], mode="lines",
                                 line=dict(color="#9fb0ff", width=2.4), name="Placebo (mean)",
                                 hovertemplate="t=%{x}<br>CAR=%{y:.2f}%<extra></extra>"))

    _dark_layout(fig_car, f"{ticker} — Abnormal CAR (market-model): Real events vs Placebo", "CAR (%)")

    # ---------- plot 2: abnormal volume ----------
    fig_vol = go.Figure()

    # IQR band (25–75)
    fig_vol.add_trace(go.Scatter(x=t, y=100*vol["p75"], mode="lines", line=dict(width=0), showlegend=False, hoverinfo="skip"))
    fig_vol.add_trace(go.Scatter(x=t, y=100*vol["p25"], mode="lines", line=dict(width=0),
                                 fill="tonexty", fillcolor="rgba(255,196,106,0.18)", name="IQR (25–75%)", hoverinfo="skip"))
    fig_vol.add_trace(go.Scatter(x=t, y=100*vol["median"], mode="lines",
                                 line=dict(color="#ffc46a", width=2.6), name="Median abnormal volume",
                                 hovertemplate="t=%{x}<br>AbnVol=%{y:.1f}%<extra></extra>"))

    _dark_layout(fig_vol, f"{ticker} — Abnormal Volume around events", "Abnormal Volume (%)", height=380)

    fig_car.show()
    fig_vol.show()

    return {
        "fig_car": fig_car,
        "fig_vol": fig_vol,
        "real_windows": real_windows,
        "placebo_windows": placebo_windows,
        "real_car_matrix": real_car_M,
        "placebo_car_matrix": plc_car_M,
        "real_abnvol_matrix": real_vol_M,
    }

def build_event_summary_df(event_windows, events_meta, t_target=30):
    rows = []
    for name, w in event_windows.items():
        w = w.dropna(subset=["t", "Cumulative_Return_From_Event"])
        if len(w) == 0:
            continue
        # closest row to t=30 (robust)
        i = (w["t"] - t_target).abs().idxmin()
        car = float(w.loc[i, "Cumulative_Return_From_Event"])  # in return units (0.12 = 12%)
        rows.append({
            "Event": name,
            "Cumulative_Return_30d_Pct": car,
            "Domain": (events_meta.get(name, {}) or {}).get("domain", "Unknown"),
        })
    return pd.DataFrame(rows)
