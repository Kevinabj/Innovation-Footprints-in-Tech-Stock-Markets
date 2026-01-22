from plotly.subplots import make_subplots
import plotly.graph_objects as go
import numpy as np

def plot_event_windows_grid(
    *,
    events: dict,                 # {name: {"date": "...", ...}, ...}
    windows_by_event: dict,       # {name: {ticker: window_df, ...}, ...}
    colors: list,
    get_dark_layout_fn,
    output_dir: str,
    output_name: str,             # "plotly_04_individual_windows.html"
    title: str,                   # main title (HTML allowed)
    subtitle: str,                # subtitle (HTML allowed)
    n_cols: int = 4,
    window_col: str = "Cumulative_Return",
    t_col: str = "t",
    date_key: str = "date",
    horizontal_spacing: float = 0.06,
    vertical_spacing: float = 0.18,
    row_height: int = 300,
    line_width: float = 2.5,
):
    event_items = list(events.items())
    n_events = len(event_items)
    n_rows = (n_events + n_cols - 1) // n_cols

    subplot_titles = [
        f"<b>{name[:25]}</b><br><span style='font-size:10px;color:#9fb0ff'>{info.get(date_key, '')}</span>"
        for name, info in event_items
    ]

    fig = make_subplots(
        rows=n_rows, cols=n_cols,
        subplot_titles=subplot_titles,
        horizontal_spacing=horizontal_spacing,
        vertical_spacing=vertical_spacing,
    )

    for idx, (event_name, event_info) in enumerate(event_items):
        row = idx // n_cols + 1
        col = idx % n_cols + 1

        windows = windows_by_event.get(event_name, {})
        if not windows:
            continue

        # sector average per day t
        all_days = {}
        for _, window in windows.items():
            # window is a dataframe with columns t + Cumulative_Return
            for _, r in window.iterrows():
                t = int(r[t_col])
                all_days.setdefault(t, []).append(r[window_col])

        if not all_days:
            continue

        days_sorted = sorted(all_days.keys())
        avg_returns = np.array([np.mean(all_days[d]) for d in days_sorted])

        # main line
        fig.add_trace(
            go.Scatter(
                x=days_sorted, y=avg_returns,
                mode="lines",
                line=dict(color=colors[idx % len(colors)], width=line_width),
                showlegend=False,
                hovertemplate=f"<b>{event_name[:25]}</b><br>Day: %{{x}}<br>Return: %{{y:.2f}}%<extra></extra>",
            ),
            row=row, col=col
        )

        # positive fill
        fig.add_trace(
            go.Scatter(
                x=days_sorted, y=np.clip(avg_returns, 0, None),
                fill="tozeroy", mode="none",
                fillcolor="rgba(78, 205, 196, 0.3)",
                showlegend=False, hoverinfo="skip",
            ),
            row=row, col=col
        )

        # negative fill
        fig.add_trace(
            go.Scatter(
                x=days_sorted, y=np.clip(avg_returns, None, 0),
                fill="tozeroy", mode="none",
                fillcolor="rgba(255, 107, 107, 0.3)",
                showlegend=False, hoverinfo="skip",
            ),
            row=row, col=col
        )

        fig.add_vline(x=0, line_dash="dash", line_color="rgba(255,107,107,0.7)", line_width=1.5, row=row, col=col)
        fig.add_hline(y=0, line_dash="dot",  line_color="rgba(255,255,255,0.3)", row=row, col=col)

    fig.update_layout(
        **get_dark_layout_fn(
            title=dict(
                text=f"{title}<br><sup style='color:#9fb0ff'>{subtitle}</sup>",
                font=dict(size=16),
            ),
            height=row_height * n_rows + 100,
            showlegend=False,
        )
    )

    fig.show()
    fig.write_html(f"{output_dir}/{output_name}", include_plotlyjs="cdn")
    print(f"✓ Saved: {output_dir}/{output_name}")

    return fig











import numpy as np
import pandas as pd
import plotly.graph_objects as go

def plot_bubble_event_vs_longterm(
    *,
    tickers: list,
    events: dict,                    # dict of events (keys are event names)
    windows_by_event: dict,          # {event_name: {ticker: window_df}}
    longterm_df: pd.DataFrame,       # must have ['Ticker','Total_Return_Pct'] (or configure)
    companies_df: pd.DataFrame | None = None,  # optional metadata
    t_target: int = 30,
    longterm_col: str = "Total_Return_Pct",
    longterm_label: str = "Total Return Since 2022 (%)",
    output_dir: str = "outputs",
    output_name: str = "plotly_bubble.html",
    title: str = "Event Response vs Long-term Performance",
    subtitle: str = "Bubble size = Total Return magnitude | X = Avg 30-day event return",
    colors: list | None = None,
    dark_text: str = "#ffffff",
    dark_muted: str = "#9fb0ff",
    get_dark_layout_fn=None,
    width: int = 1000,
    height: int = 700,
    min_events_per_ticker: int = 1,  # require at least this many events with t=target
):
    """
    Builds a bubble chart:
      x = average event cumulative return at t=t_target
      y = long-term total return (from longterm_df)
      bubble size ~ |y| + constant
      color = consistency bucket based on x,y thresholds
    Returns (fig, bubble_df).
    """
    if colors is None:
        colors = ["#5df0ff", "#ffc46a", "#9fb0ff", "#ff6b6b"]

    if get_dark_layout_fn is None:
        # minimal default
        def get_dark_layout_fn(**kwargs):
            base = dict(template="plotly_dark", margin=dict(l=40, r=40, t=90, b=40))
            base.update(kwargs)
            return base

    # fast lookup for long-term returns
    lt = longterm_df.copy()
    lt["Ticker"] = lt["Ticker"].astype(str)
    lt_map = lt.set_index("Ticker")[longterm_col].to_dict()

    # metadata lookup (optional)
    if companies_df is not None:
        meta = companies_df.copy()
        meta["Ticker"] = meta["Ticker"].astype(str)

        name_map = meta.set_index("Ticker").get("Company_Name", pd.Series(dtype=str)).to_dict()
        industry_map = meta.set_index("Ticker").get("Industry", pd.Series(dtype=str)).to_dict()
    else:
        name_map = {}
        industry_map = {}

    bubble_data = []
    event_names = list(events.keys())

    for ticker in tickers:
        ticker = str(ticker)

        # collect t_target values across events
        vals = []
        for ev in event_names:
            windows = windows_by_event.get(ev, {})
            w = windows.get(ticker)
            if w is None or len(w) == 0:
                continue

            trow = w[w["t"] == t_target]
            if len(trow) > 0:
                vals.append(float(trow["Cumulative_Return"].iloc[0]))

        if len(vals) < min_events_per_ticker:
            continue

        avg_30 = float(np.mean(vals))
        total_return = float(lt_map.get(ticker, 0.0))

        # classify
        if avg_30 > 2 and total_return > 50:
            consistency = "Consistent Winner"
        elif avg_30 < -2 and total_return < 0:
            consistency = "Consistent Loser"
        else:
            consistency = "Mixed Performance"

        company_name = name_map.get(ticker, ticker)
        industry = industry_map.get(ticker, "Unknown")

        bubble_data.append({
            "Ticker": ticker,
            "Company_Name": company_name,
            "Industry": industry,
            "Avg_30d_Return": avg_30,
            "Total_Return": total_return,
            "Bubble_Size": abs(total_return) + 20,
            "Consistency": consistency,
            "N_events_used": len(vals),
        })

    bubble_df = pd.DataFrame(bubble_data)
    fig = go.Figure()

    consistency_colors = {
        "Consistent Winner": colors[3],
        "Consistent Loser": colors[2],
        "Mixed Performance": colors[1],
    }

    for consistency in ["Consistent Winner", "Mixed Performance", "Consistent Loser"]:
        df_subset = bubble_df[bubble_df["Consistency"] == consistency]
        if df_subset.empty:
            continue

        fig.add_trace(
            go.Scatter(
                x=df_subset["Avg_30d_Return"],
                y=df_subset["Total_Return"],
                mode="markers+text",
                name=consistency,
                text=df_subset["Ticker"],
                textposition="top center",
                textfont=dict(color=dark_text, size=9),
                marker=dict(
                    size=df_subset["Bubble_Size"] / 4,
                    color=consistency_colors[consistency],
                    opacity=0.7,
                    line=dict(color="white", width=1),
                ),
                customdata=df_subset[["Company_Name", "Industry", "N_events_used"]].values,
                hovertemplate=(
                    "<b>%{text}</b><br>"
                    "%{customdata[0]}<br>"
                    "Industry: %{customdata[1]}<br>"
                    "Events used: %{customdata[2]}<br>"
                    f"Avg {t_target}-Day Return: %{{x:.1f}}%<br>"
                    f"{longterm_label}: %{{y:.1f}}%<br>"
                    "<extra></extra>"
                ),
            )
        )

    fig.add_hline(y=0, line_dash="dot", line_color="rgba(255,255,255,0.4)")
    fig.add_vline(x=0, line_dash="dot", line_color="rgba(255,255,255,0.4)")

    fig.update_layout(**get_dark_layout_fn())
    fig.update_layout(
        title=dict(
            text=f"{title}<br><sup style='color:{dark_muted}'>{subtitle}</sup>",
            font=dict(size=18),
        ),
        xaxis_title=f"Average {t_target}-Day Event Return (%)",
        yaxis_title=longterm_label,
        height=height,
        width=width,
        legend=dict(
            title=dict(text="Performance Category", font=dict(color=dark_text)),
            x=0.02, y=0.98,
            bgcolor="rgba(13,16,36,0.9)",
            bordercolor="rgba(255,255,255,0.08)",
        ),
    )

    fig.show()
    fig.write_html(f"{output_dir}/{output_name}", include_plotlyjs="cdn")
    print(f"✓ Saved: {output_dir}/{output_name}")

    return fig, bubble_df
