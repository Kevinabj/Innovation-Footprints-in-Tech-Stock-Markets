"""Dash-based monthly candlestick chart with dynamic ticker selection."""

import sys
from typing import Optional, Sequence

import numpy as np
import pandas as pd
import dash
from dash import Dash, dcc, html, Input, Output
from dash.exceptions import PreventUpdate
import plotly.graph_objects as go
from plotly.subplots import make_subplots

if "./src" not in sys.path:
    sys.path.append("./src")
if "clean_stock_data" not in globals():
    from utils.data_utils import clean_stock_data
if "StockDataLoader" not in globals():
    from data.stock_dataloader import StockDataLoader


UP_COLOR = "#26a69a"
DOWN_COLOR = "#ef5350"

EMA_PRESET_BY_TIMEFRAME = {
    "D": (12, 26, 50, 200),
    "W": (10, 20, 50),
    "M": (6, 12, 24),
    "Q": (4, 8, 12),
}

EMA_OPTIONS_BY_TIMEFRAME = {
    "D": (5, 8, 12, 20, 26, 34, 50, 100, 150, 200),
    "W": (5, 10, 13, 20, 26, 40, 52),
    "M": (3, 6, 9, 12, 18, 24, 36, 48),
    "Q": (2, 4, 6, 8, 12, 16),
}

DEFAULT_EMA_OPTIONS = (10, 20, 50, 100, 200)

INDICATOR_BUFFER_BY_TIMEFRAME = {
    "D": 200,   # ~200 trading days
    "W": 40,    # ~40 weeks
    "M": 12,    # ~1 year
    "Q": 8,     # ~8 quarters
}

def _normalize_timeframe(value: Optional[str]) -> str:
    return (value or "M").upper()


def _ema_options_for_timeframe(timeframe: str) -> Sequence[int]:
    tf = _normalize_timeframe(timeframe)
    options = EMA_OPTIONS_BY_TIMEFRAME.get(tf)
    if options:
        return options
    return DEFAULT_EMA_OPTIONS


def _ema_presets_for_timeframe(timeframe: str) -> Sequence[int]:
    tf = _normalize_timeframe(timeframe)
    presets = EMA_PRESET_BY_TIMEFRAME.get(tf)
    if presets:
        return presets
    return (20, 50)


def load_monthly_stock(
    ticker: str,
    all_data: Optional[dict] = None,
    *,
    start_date: Optional[pd.Timestamp] = None,
    end_date: Optional[pd.Timestamp] = None,
    lookback: int = 120,
    loader: Optional["StockDataLoader"] = None,
    timeframe: str = "M",
    indicator_buffer: Optional[int] = None,
) -> pd.DataFrame:
    """Fetch, clean, and resample stock data to OHLC bars for the requested timeframe."""
    ticker = ticker.upper()
    if not ticker:
        raise ValueError("Ticker symbol must be provided.")

    if all_data is not None and ticker in all_data:
        daily = clean_stock_data(all_data[ticker], ticker=ticker)
    else:
        data_loader = loader or StockDataLoader(use_adapter=True)
        daily = clean_stock_data(data_loader.load_stock(ticker), ticker=ticker)

    daily = (
        daily[["Date", "Open", "High", "Low", "Close", "Volume"]]
        .dropna(subset=["Date", "Open", "High", "Low", "Close"])
        .sort_values("Date")
        .assign(Volume=lambda df_: df_["Volume"].fillna(0))
    )

    timeframe = (timeframe or "M").upper()
    resample_rule = {
        "D": "D",
        "W": "W",
        "M": "M",
        "Q": "Q",
    }.get(timeframe, timeframe)

    monthly = (
        daily.set_index("Date")
        .resample(resample_rule)
        .agg(
            {
                "Open": "first",
                "High": "max",
                "Low": "min",
                "Close": "last",
                "Volume": "sum",
            }
        )
        .dropna(subset=["Open", "High", "Low", "Close"])
        .reset_index()
    )

    # --- indicator warm-up + robust windowing
    default_buffer = INDICATOR_BUFFER_BY_TIMEFRAME.get(timeframe, 50)
    buffer_periods = int(indicator_buffer) if indicator_buffer is not None else default_buffer

    dates = monthly["Date"].reset_index(drop=True)
    n_rows = len(monthly)
    if n_rows == 0:
        raise ValueError(f"No {ticker} data available after resampling.")

    # Resolve start/end indices
    start_idx = 0
    end_idx = n_rows - 1

    if end_date is not None:
        end_ts = pd.to_datetime(end_date)
        end_idx = int(dates.searchsorted(end_ts, side="right") - 1)
        if end_idx < 0:
            raise ValueError(f"No {ticker} data on or before {end_ts.date()}.")
        end_idx = min(end_idx, n_rows - 1)

    if start_date is not None:
        start_ts = pd.to_datetime(start_date)
        start_idx = int(dates.searchsorted(start_ts, side="left"))
        if start_idx >= n_rows:
            raise ValueError(f"No {ticker} data on or after {start_ts.date()}.")
    else:
        # default start index based on lookback
        lookback_periods = int(lookback)
        start_idx = max(0, end_idx - max(lookback_periods - 1, 0))

    if start_idx > end_idx:
        raise ValueError(
            f"Invalid window for {ticker}: start {dates.iloc[start_idx].date()} "
            f"is after end {dates.iloc[end_idx].date()}."
        )

    warmup_idx = max(0, start_idx - buffer_periods)
    filtered = monthly.iloc[warmup_idx : end_idx + 1].reset_index(drop=True)

    if filtered.empty:
        raise ValueError(
            f"No {ticker} data available in the chosen window. Adjust the filters or timeframe."
        )
    return filtered

def load_aapl_monthly(
    all_data: Optional[dict] = None,
    *,
    start_date: Optional[pd.Timestamp] = None,
    end_date: Optional[pd.Timestamp] = None,
    lookback: int = 120,
    loader: Optional["StockDataLoader"] = None,
    timeframe: str = "M",
) -> pd.DataFrame:
    """Deprecated helper kept for backward compatibility."""
    return load_monthly_stock(
        "AAPL",
        all_data=all_data,
        start_date=start_date,
        end_date=end_date,
        lookback=lookback,
        loader=loader,
        timeframe=timeframe,
    )


def build_candlestick_figure(
    monthly_data: pd.DataFrame,
    ticker: str,
    *,
    log_scale: bool = False,
    moving_average_windows: Optional[Sequence[int]] = None,
    show_volume: bool = True,
    show_rsi: bool = False,
    rsi_window: int = 14,
    timeframe: str = "M",
    timeframe_label: Optional[str] = None,
    visible_window: Optional[pd.DataFrame] = None,
) -> go.Figure:
    """Create a Plotly candlestick figure with optional volume and RSI subplots."""
    monthly = monthly_data.copy()
    moving_average_windows = (
        tuple(sorted({int(w) for w in moving_average_windows if int(w) > 0}))
        if moving_average_windows
        else tuple()
    )

    show_rsi = bool(show_rsi)
    timeframe = (timeframe or "M").upper()
    timeframe_label = timeframe_label or timeframe
    rsi_window = max(int(rsi_window), 1)

    for window in moving_average_windows:
        ema_series = monthly["Close"].ewm(
            span=window,
            adjust=False,
            min_periods=max(1, window // 2),
        ).mean()
        monthly[f"EMA {window}"] = ema_series

    if show_rsi:
        delta = monthly["Close"].diff()
        gains = delta.clip(lower=0.0)
        losses = (-delta).clip(lower=0.0)
        avg_gain = gains.ewm(alpha=1 / rsi_window, adjust=False, min_periods=rsi_window).mean()
        avg_loss = losses.ewm(alpha=1 / rsi_window, adjust=False, min_periods=rsi_window).mean()
        rs = avg_gain / avg_loss.replace(0.0, np.nan)
        rsi = 100.0 - (100.0 / (1.0 + rs))
        monthly["RSI"] = rsi.clip(0.0, 100.0).fillna(50.0)

    bar_colors = np.where(
        monthly["Close"] >= monthly["Open"], UP_COLOR, DOWN_COLOR
    )

    if show_volume and show_rsi:
        row_template = [("price", 0.62), ("volume", 0.23), ("rsi", 0.15)]
    elif show_volume:
        row_template = [("price", 0.75), ("volume", 0.25)]
    elif show_rsi:
        row_template = [("price", 0.78), ("rsi", 0.22)]
    else:
        row_template = [("price", 1.0)]

    rows = [name for name, _ in row_template]
    row_heights = [height for _, height in row_template]
    row_lookup = {name: idx + 1 for idx, name in enumerate(rows)}

    fig = make_subplots(
        rows=len(rows),
        cols=1,
        shared_xaxes=len(rows) > 1,
        row_heights=row_heights,
        vertical_spacing=0.04,
    )

    fig.add_trace(
        go.Candlestick(
            name="Price",
            x=monthly["Date"],
            open=monthly["Open"],
            high=monthly["High"],
            low=monthly["Low"],
            close=monthly["Close"],
            increasing_line_color=UP_COLOR,
            increasing_fillcolor=UP_COLOR,
            decreasing_line_color=DOWN_COLOR,
            decreasing_fillcolor=DOWN_COLOR,
            showlegend=False,
        ),
        row=row_lookup["price"],
        col=1,
    )

    for window in moving_average_windows:
        ma_series = monthly[f"EMA {window}"]
        fig.add_trace(
            go.Scatter(
                name=f"{window}-period EMA",
                x=monthly["Date"],
                y=ma_series,
                mode="lines",
                line=dict(width=1.6),
                hovertemplate=f"{window}-period EMA: {{y:.2f}}<extra></extra>",
            ),
            row=row_lookup["price"],
            col=1,
        )

    if show_volume:
        fig.add_trace(
            go.Bar(
                name="Volume (millions)",
                x=monthly["Date"],
                y=monthly["Volume"] / 1e6,
                marker=dict(
                    color=bar_colors.tolist(),
                    opacity=0.9,                 # adjust to taste
                    line=dict(width=0)           # optional, keeps bars crisp
                ),
                showlegend=False,
                hovertemplate="Volume: %{y:.2f}M<extra></extra>",
            ),
            row=row_lookup["volume"],
            col=1,
        )

    if show_rsi and "RSI" in monthly:
        rsi_row = row_lookup["rsi"]
        fig.add_trace(
            go.Scatter(
                name=f"RSI ({rsi_window})",
                x=monthly["Date"],
                y=monthly["RSI"],
                mode="lines",
                line=dict(color="#ff9800", width=1.6),
                hovertemplate=f"RSI ({rsi_window}): {{y:.2f}}<extra></extra>",
            ),
            row=rsi_row,
            col=1,
        )
        for level, color in ((70, "#d66b6b"), (30, "#5c8bd6"), (50, "#b0b0b0")):
            fig.add_trace(
                go.Scatter(
                    name=f"RSI {level}",
                    x=monthly["Date"],
                    y=np.full(len(monthly), float(level)),
                    mode="lines",
                    line=dict(color=color, width=1, dash="dot"),
                    hoverinfo="skip",
                    showlegend=False,
                ),
                row=rsi_row,
                col=1,
            )

    base_height = 640
    fig_height = base_height + (len(rows) - 1) * 160

    fig.update_layout(
        title=f"{ticker.upper()} {timeframe_label} Candlestick",
        template="plotly_white",
        height=fig_height,
        margin=dict(l=60, r=40, t=60, b=40),
        hovermode="x unified",
        dragmode="zoom",
        uirevision=f"{ticker.upper()}-{timeframe}-{int(show_volume)}-{int(show_rsi)}-{int(log_scale)}-{int(rsi_window)}",
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="right",
            x=1,
        ),
    )

    # ----- Price axis scaling
    if log_scale:
        price_axis_kwargs = dict(
            title_text="Price ($)",
            type="log",
            fixedrange=False,
            autorange=True,
        )
    else:
        price_window = (
            visible_window
            if visible_window is not None and not visible_window.empty
            else monthly
        )
        price_cols = ["Open", "High", "Low", "Close"]
        price_floor = float(np.nanmin(price_window[price_cols].min(axis=1)))
        price_ceiling = float(np.nanmax(price_window[price_cols].max(axis=1)))
        if np.isclose(price_floor, price_ceiling):
            price_ceiling = price_floor * 1.01 if price_floor else 1.0
        span = price_ceiling - price_floor
        padding = max(span * 0.05, price_ceiling * 0.01, 0.5)
        y_min = max(price_floor - padding, 0.0)
        y_max = price_ceiling + padding
        price_axis_kwargs = dict(
            title_text="Price ($)",
            type="linear",
            fixedrange=False,
            autorange=False,
            range=[y_min, y_max],
            rangemode="normal",
        )
    fig.update_yaxes(
        **price_axis_kwargs,
        row=row_lookup["price"],
        col=1,
    )

    # ----- Axes cosmetics
    xaxis_common = dict(
        rangeslider_visible=False,
        showspikes=True,
        spikemode="across",
        spikesnap="cursor",
        showgrid=True,
        gridcolor="#e1e5ed",
        showline=True,
        linecolor="#b0b0b0",
        linewidth=1,
    )
    fig.update_xaxes(row=row_lookup["price"], col=1, **xaxis_common)
    for section in rows[1:]:
        fig.update_xaxes(matches="x", row=row_lookup[section], col=1, **xaxis_common)

    fig.update_yaxes(
        showgrid=True,
        gridcolor="#e1e5ed",
        showline=True,
        linecolor="#b0b0b0",
        linewidth=1,
        showspikes=True,
        spikemode="across",
        spikesnap="cursor",
        row=row_lookup["price"],
        col=1,
    )
    if "volume" in row_lookup:
        fig.update_yaxes(
            title_text="Volume (millions)",
            fixedrange=False,
            autorange=True,
            rangemode="tozero",
            showgrid=True,
            gridcolor="#f0f3f6",
            showline=True,
            linecolor="#b0b0b0",
            linewidth=1,
            showspikes=True,
            spikemode="across",
            spikesnap="cursor",
            row=row_lookup["volume"],
            col=1,
        )
    if show_rsi and "rsi" in row_lookup:
        fig.update_yaxes(
            title_text=f"RSI ({rsi_window})",
            range=[0, 100],
            tickmode="array",
            tickvals=[0, 30, 50, 70, 100],
            showgrid=True,
            gridcolor="#f0f3f6",
            showline=True,
            linecolor="#b0b0b0",
            linewidth=1,
            showspikes=True,
            spikemode="across",
            spikesnap="cursor",
            row=row_lookup["rsi"],
            col=1,
        )

    layout_rangeslider_overrides = {}
    for axis_index in range(1, len(rows) + 1):
        axis_key = "xaxis" if axis_index == 1 else f"xaxis{axis_index}"
        layout_rangeslider_overrides[f"{axis_key}_rangeslider_visible"] = False
    fig.update_layout(**layout_rangeslider_overrides)
    return fig


def create_app(
    all_data: Optional[dict] = None,
    *,
    start_date: Optional[pd.Timestamp] = None,
    end_date: Optional[pd.Timestamp] = None,
    lookback: int = 120,
    tickers: Optional[Sequence[str]] = None,
    rsi_window: int = 14,
) -> Dash:
    """Instantiate a Dash app with interactive controls for monthly stock charts.

    The UI includes ticker selection, a months-back slider, log-scale, volume,
    and RSI toggles, plus optional moving-average overlays to keep the dashboard
    flexible and presentation-ready.
    """
    loader = None
    if all_data is None:
        loader = StockDataLoader(use_adapter=True)

    if tickers is not None:
        available_tickers = [t.upper() for t in tickers]
    elif all_data:
        available_tickers = sorted(
            [
                t.upper()
                for t, df in all_data.items()
                if df is not None and not getattr(df, "empty", True)
            ]
        )
    else:
        available_tickers = loader.get_available_tickers() if loader else ["AAPL"]

    if not available_tickers:
        raise ValueError("No tickers available to display.")

    timeframe_options = {
        "D": "Daily",
        "W": "Weekly",
        "M": "Monthly",
        "Q": "Quarterly",
    }
    default_timeframe = "M"
    default_ticker = available_tickers[0]
    default_moving_averages = list(_ema_presets_for_timeframe(default_timeframe))
    moving_average_dropdown_options = [
        {"label": f"{window}-period EMA", "value": window}
        for window in _ema_options_for_timeframe(default_timeframe)
    ]
    monthly = load_monthly_stock(
        default_ticker,
        all_data=all_data,
        start_date=start_date,
        end_date=end_date,
        lookback=lookback,
        loader=loader,
        timeframe=default_timeframe,
    )
    default_options = ["volume"]
    lookback_slider_min = 12
    lookback_slider_max = max(lookback_slider_min, max(lookback, 240))
    lookback_slider_step = 6
    default_lookback = min(
        max(lookback, lookback_slider_min),
        lookback_slider_max,
    )
    lookback_mark_values = [12, 24, 36, 60, 120, 180, 240]
    lookback_marks = {
        value: str(value)
        for value in lookback_mark_values
        if value <= lookback_slider_max
    }
    if lookback_slider_max not in lookback_marks:
        lookback_marks[lookback_slider_max] = str(lookback_slider_max)

    visible_initial_count = min(lookback, len(monthly)) if len(monthly) else 0
    visible_initial = monthly.tail(visible_initial_count) if visible_initial_count else monthly
    figure = build_candlestick_figure(
        monthly,
        default_ticker,
        moving_average_windows=default_moving_averages,
        show_volume="volume" in default_options,
        show_rsi="rsi" in default_options,
        rsi_window=rsi_window,
        timeframe=default_timeframe,
        timeframe_label=timeframe_options.get(default_timeframe, default_timeframe),
        visible_window=visible_initial,
    )
    if not visible_initial.empty:
        figure.update_xaxes(
            range=[visible_initial["Date"].iloc[0], visible_initial["Date"].iloc[-1]],
            matches=None,
        )

    graph_config = {
        "displayModeBar": True,
        "displaylogo": False,
        "scrollZoom": True,
        "doubleClick": "autosize",
        "modeBarButtonsToRemove": ["select2d", "lasso2d"],
    }

    app = Dash(__name__, title="Monthly Candlestick Dashboard")
    app.layout = html.Div(
        children=[
            html.H1("Monthly Candlestick Dashboard"),
            html.Div(
                [
                    html.Div(
                        [
                            html.Label("Ticker"),
                            dcc.Dropdown(
                                id="ticker-select",
                                options=[
                                    {"label": t, "value": t} for t in available_tickers
                                ],
                                value=default_ticker,
                                clearable=False,
                                style={"width": "100%"},
                            ),
                        ],
                        style={"minWidth": "200px", "flex": "1"},
                    ),
                    html.Div(
                        [
                            html.Label("Lookback (periods)"),
                            dcc.Slider(
                                id="lookback-slider",
                                min=lookback_slider_min,
                                max=lookback_slider_max,
                                step=lookback_slider_step,
                                value=default_lookback,
                                marks=lookback_marks,
                                updatemode="mouseup",
                                tooltip={"placement": "bottom"},
                                persistence=True,
                            ),
                        ],
                        style={"flex": "2", "padding": "0 16px", "minWidth": "240px"},
                    ),
                    html.Div(
                        [
                            html.Label("Timeframe"),
                            dcc.Dropdown(
                                id="timeframe-select",
                                options=[
                                    {"label": label, "value": value}
                                    for value, label in timeframe_options.items()
                                ],
                                value=default_timeframe,
                                clearable=False,
                                style={"width": "100%"},
                            ),
                        ],
                        style={"minWidth": "180px", "flex": "1"},
                    ),
                    html.Div(
                        [
                            html.Label("Chart options"),
                            dcc.Checklist(
                                id="chart-options",
                                options=[
                                    {"label": "Log price scale", "value": "log"},
                                    {"label": "Show volume", "value": "volume"},
                                    {"label": "Show RSI", "value": "rsi"},
                                ],
                                value=default_options,
                                persistence=True,
                                inputStyle={"marginRight": "6px"},
                                labelStyle={
                                    "display": "inline-block",
                                    "marginRight": "16px",
                                },
                            ),
                        ],
                        style={"flex": "1", "minWidth": "200px"},
                    ),
                    html.Div(
                        [
                            html.Label("Moving averages (EMAs)"),
                            dcc.Dropdown(
                                id="moving-average-select",
                                options=moving_average_dropdown_options,
                                value=default_moving_averages,
                                multi=True,
                                placeholder="Select EMA overlays",
                                style={"width": "100%"},
                            ),
                        ],
                        style={"minWidth": "220px", "flex": "1"},
                    ),
                ],
                style={
                    "display": "flex",
                    "flexWrap": "wrap",
                    "gap": "16px",
                    "padding": "16px",
                    "backgroundColor": "#f7f9fc",
                    "borderRadius": "12px",
                    "boxShadow": "0 1px 3px rgba(15, 23, 42, 0.1)",
                },
            ),
            html.Div(
                dcc.Loading(
                    type="default",
                    children=dcc.Graph(
                        id="candlestick-graph",
                        figure=figure,
                        config=graph_config,
                        style={"height": "720px"},
                    ),
                ),
                style={"marginTop": "24px"},
            ),
        ],
        style={"maxWidth": "1200px", "margin": "0 auto", "padding": "16px"},
    )

    @app.callback(
        Output("candlestick-graph", "figure"),
        Output("moving-average-select", "options"),
        Output("moving-average-select", "value"),
        Input("ticker-select", "value"),
        Input("lookback-slider", "value"),
        Input("timeframe-select", "value"),
        Input("chart-options", "value"),
        Input("moving-average-select", "value"),
    )
    def update_chart(
        selected_ticker: Optional[str],
        lookback_value: Optional[int],
        timeframe_value: Optional[str],
        options_value: Optional[Sequence[str]],
        moving_average_value: Optional[Sequence[int]],
    ) -> go.Figure:
        if not selected_ticker:
            raise PreventUpdate

        triggered_id = None
        if hasattr(dash, "ctx"):
            triggered_id = dash.ctx.triggered_id
        else:  # Dash < 2.9 fallback
            ctx = getattr(dash, "callback_context", None)
            if ctx and getattr(ctx, "triggered", None):
                triggered_id = ctx.triggered[0]["prop_id"].split(".")[0]

        if options_value is None:
            if triggered_id == "chart-options":
                option_flags = set()
            else:
                option_flags = set(default_options)
        else:
            option_flags = set(options_value)
        use_log_scale = "log" in option_flags
        show_volume = "volume" in option_flags
        show_rsi = "rsi" in option_flags
        effective_lookback = (
            int(lookback_value) if lookback_value is not None else default_lookback
        )
        effective_lookback = min(
            max(effective_lookback, lookback_slider_min),
            lookback_slider_max,
        )
        timeframe_value = _normalize_timeframe(timeframe_value or default_timeframe)
        dropdown_options = [
            {"label": f"{window}-period EMA", "value": window}
            for window in _ema_options_for_timeframe(timeframe_value)
        ]
        preset_ma = list(_ema_presets_for_timeframe(timeframe_value))
        if moving_average_value is None:
            user_ma = None
        else:
            user_ma = sorted({int(v) for v in moving_average_value if v is not None and int(v) > 0})

        if triggered_id == "timeframe-select":
            selected_ma = preset_ma
        elif moving_average_value is not None:
            selected_ma = user_ma
        else:
            selected_ma = preset_ma

        selected_ma = selected_ma or []
        ma_windows = selected_ma if selected_ma else None

        monthly_data = load_monthly_stock(
            selected_ticker,
            all_data=all_data,
            start_date=start_date,
            end_date=end_date,
            lookback=effective_lookback,
            loader=loader,
            timeframe=timeframe_value,
        )
        visible_count = min(effective_lookback, len(monthly_data)) if len(monthly_data) else 0
        visible_data = monthly_data.tail(visible_count) if visible_count else monthly_data
        figure = build_candlestick_figure(
            monthly_data,
            selected_ticker,
            log_scale=use_log_scale,
            moving_average_windows=ma_windows,
            show_volume=show_volume,
            show_rsi=show_rsi,
            rsi_window=rsi_window,
            timeframe=timeframe_value,
            timeframe_label=timeframe_options.get(timeframe_value, timeframe_value),
            visible_window=visible_data,
        )
        if not visible_data.empty:
            figure.update_xaxes(
                range=[visible_data["Date"].iloc[0], visible_data["Date"].iloc[-1]],
                matches=None,
            )
        return figure, dropdown_options, selected_ma

    return app


if __name__ == "__main__":
    app = create_app(globals().get("all_data"))
    app.run(debug=True)
