import os
import json
from functools import lru_cache
from math import ceil, exp, log, sqrt

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from flask import Flask, abort, jsonify, render_template, request

app = Flask(__name__)

STOCKS_DIR = "stocks"
PER_PAGE = 24
MC_DAYS = 30
MC_SIMULATIONS = 300
RISK_FREE_RATE = 0.05  # demonstration value for Black-Scholes projection


def discover_symbols():
    if not os.path.isdir(STOCKS_DIR):
        raise FileNotFoundError(f"Folder not found: {STOCKS_DIR}")

    symbols = []
    for fname in os.listdir(STOCKS_DIR):
        if fname.lower().endswith(".csv"):
            symbols.append(os.path.splitext(fname)[0])
    symbols.sort()
    return symbols


def paginate(items, page, per_page):
    total = len(items)
    total_pages = max(1, ceil(total / per_page))
    page = max(1, min(page, total_pages))
    start = (page - 1) * per_page
    end = start + per_page
    sliced = items[start:end]

    window_start = max(1, page - 2)
    window_end = min(total_pages, page + 2)
    page_window = list(range(window_start, window_end + 1))

    return sliced, total_pages, page_window, page


@lru_cache(maxsize=256)
def load_symbol_df(symbol: str) -> pd.DataFrame:
    path = os.path.join(STOCKS_DIR, f"{symbol}.csv")
    if not os.path.exists(path):
        raise FileNotFoundError(f"CSV not found for symbol: {symbol}")

    df = pd.read_csv(path)
    df.columns = [c.strip() for c in df.columns]

    rename_map = {}
    for c in df.columns:
        lc = c.lower().strip()
        if lc == "date":
            rename_map[c] = "Date"
        elif lc == "open":
            rename_map[c] = "Open"
        elif lc == "high":
            rename_map[c] = "High"
        elif lc == "low":
            rename_map[c] = "Low"
        elif lc == "close":
            rename_map[c] = "Close"
        elif lc in ["adj close", "adjclose", "adjusted close"]:
            rename_map[c] = "Adj Close"
        elif lc == "volume":
            rename_map[c] = "Volume"
        elif lc in ["symbol", "ticker", "stock", "name"]:
            rename_map[c] = "Symbol"

    df = df.rename(columns=rename_map)

    required = {"Date", "Open", "High", "Low", "Close", "Volume"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"{symbol}.csv is missing columns: {sorted(missing)}")

    df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
    df = df.dropna(subset=["Date"]).copy()

    for col in ["Open", "High", "Low", "Close", "Volume", "Adj Close"]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    df = df.dropna(subset=["Open", "High", "Low", "Close", "Volume"]).copy()
    df = df.sort_values("Date").reset_index(drop=True)

    if "Symbol" not in df.columns:
        df["Symbol"] = symbol
    else:
        df["Symbol"] = df["Symbol"].fillna(symbol).astype(str)

    return df


def estimate_parameters(df: pd.DataFrame):
    closes = df["Close"].astype(float)
    log_returns = np.log(closes / closes.shift(1)).dropna()

    if len(log_returns) < 2:
        raise ValueError("Not enough data to estimate volatility.")

    mu_annual = float(log_returns.mean() * 252)
    sigma_annual = float(log_returns.std() * sqrt(252))
    last_price = float(closes.iloc[-1])

    return last_price, mu_annual, sigma_annual


def prepare_simulation_frame(df: pd.DataFrame, selected_date=None):
    sub = df.sort_values("Date").reset_index(drop=True).copy()

    if selected_date:
        target = pd.to_datetime(selected_date, errors="coerce")
        if pd.isna(target):
            raise ValueError("Please select a valid date on the chart.")

        anchored = sub[sub["Date"] <= target].copy()
        if anchored.empty:
            raise ValueError("The selected point is before the available price history.")
        sub = anchored.reset_index(drop=True)

    if len(sub) < 3:
        raise ValueError("Not enough historical data before this point to run the simulation.")

    anchor = sub.iloc[-1]
    context = {
        "selected_date": anchor["Date"].strftime("%Y-%m-%d"),
        "selected_price": float(anchor["Close"]),
        "rows_used": int(len(sub)),
    }
    return sub, context


def figure_payload(fig):
    return json.loads(fig.to_json())


def apply_chart_style(fig, title, height=560):
    fig.update_layout(
        template="plotly_dark",
        height=height,
        paper_bgcolor="#0b1220",
        plot_bgcolor="#0b1220",
        font=dict(color="#e5e7eb"),
        hovermode="x unified",
        margin=dict(l=30, r=30, t=110, b=40),
        title=dict(
            text=title,
            x=0.01,
            xanchor="left",
            y=0.98,
            yanchor="top",
            font=dict(size=18),
        ),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.08,
            xanchor="left",
            x=0,
            font=dict(size=13),
        ),
        xaxis_rangeslider_visible=False,
    )
    return fig


def build_historical_chart(df: pd.DataFrame, symbol: str):
    sub = df.sort_values("Date").reset_index(drop=True).copy()

    sub["SMA20"] = sub["Close"].rolling(20).mean()
    sub["SMA50"] = sub["Close"].rolling(50).mean()

    latest = sub.iloc[-1]
    prev = sub.iloc[-2] if len(sub) > 1 else latest

    close = float(latest["Close"])
    prev_close = float(prev["Close"])
    change = close - prev_close
    change_pct = (change / prev_close * 100) if prev_close else 0.0

    high_52 = float(sub["High"].tail(252).max())
    low_52 = float(sub["Low"].tail(252).min())
    avg_vol_20 = float(sub["Volume"].tail(20).mean())

    fig = go.Figure()

    fig.add_trace(
        go.Candlestick(
            x=sub["Date"],
            open=sub["Open"],
            high=sub["High"],
            low=sub["Low"],
            close=sub["Close"],
            name="OHLC",
            increasing_line_color="#16a34a",
            decreasing_line_color="#dc2626",
        )
    )

    fig.add_trace(
        go.Scatter(
            x=sub["Date"],
            y=sub["SMA20"],
            mode="lines",
            name="SMA 20",
            line=dict(width=1.6),
        )
    )

    fig.add_trace(
        go.Scatter(
            x=sub["Date"],
            y=sub["SMA50"],
            mode="lines",
            name="SMA 50",
            line=dict(width=1.6),
        )
    )

    # separate secondary figure for volume so the main chart stays clean
    # volume is still displayed in a subplot below
    from plotly.subplots import make_subplots

    fig = make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.04,
        row_heights=[0.72, 0.28],
        specs=[[{"type": "candlestick"}], [{"type": "bar"}]],
    )

    fig.add_trace(
        go.Candlestick(
            x=sub["Date"],
            open=sub["Open"],
            high=sub["High"],
            low=sub["Low"],
            close=sub["Close"],
            name="OHLC",
            increasing_line_color="#16a34a",
            decreasing_line_color="#dc2626",
        ),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=sub["Date"],
            y=sub["SMA20"],
            mode="lines",
            name="SMA 20",
            line=dict(width=1.6),
        ),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=sub["Date"],
            y=sub["SMA50"],
            mode="lines",
            name="SMA 50",
            line=dict(width=1.6),
        ),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Bar(
            x=sub["Date"],
            y=sub["Volume"],
            name="Volume",
            opacity=0.55,
        ),
        row=2,
        col=1,
    )

    apply_chart_style(fig, f"{symbol} Historical Price Chart", height=760)
    fig.update_layout(legend=dict(orientation="h", yanchor="bottom", y=1.06, xanchor="left", x=0))

    fig.update_xaxes(showgrid=False, row=1, col=1, automargin=True)
    fig.update_yaxes(showgrid=True, gridcolor="#273244", row=1, col=1, automargin=True)
    fig.update_yaxes(showgrid=True, gridcolor="#273244", row=2, col=1, automargin=True)

    return {
        "chart_html": fig.to_html(full_html=False, include_plotlyjs=False, config={"displayModeBar": True}),
        "latest_date": latest["Date"].strftime("%Y-%m-%d"),
        "close": close,
        "change": change,
        "change_pct": change_pct,
        "high_52": high_52,
        "low_52": low_52,
        "avg_vol_20": avg_vol_20,
        "rows": len(sub),
    }


def build_monte_carlo_figure(df: pd.DataFrame, symbol: str, selected_date=None):
    sub, context = prepare_simulation_frame(df, selected_date)
    last_price, mu, sigma = estimate_parameters(sub)

    dt = 1 / 252
    rng = np.random.default_rng(42)

    paths = np.zeros((MC_DAYS + 1, MC_SIMULATIONS), dtype=float)
    paths[0] = last_price

    for t in range(1, MC_DAYS + 1):
        z = rng.standard_normal(MC_SIMULATIONS)
        paths[t] = paths[t - 1] * np.exp((mu - 0.5 * sigma**2) * dt + sigma * sqrt(dt) * z)

    future_days = np.arange(MC_DAYS + 1)
    p5 = np.percentile(paths, 5, axis=1)
    p50 = np.percentile(paths, 50, axis=1)
    p95 = np.percentile(paths, 95, axis=1)

    fig = go.Figure()

    for i in range(min(40, MC_SIMULATIONS)):
        fig.add_trace(
            go.Scatter(
                x=future_days,
                y=paths[:, i],
                mode="lines",
                line=dict(width=1),
                opacity=0.16,
                showlegend=False,
                hoverinfo="skip",
            )
        )

    fig.add_trace(
        go.Scatter(
            x=future_days,
            y=p95,
            line=dict(width=0),
            showlegend=False,
            hoverinfo="skip",
            name="Upper band",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=future_days,
            y=p5,
            fill="tonexty",
            fillcolor="rgba(96,165,250,0.18)",
            line=dict(width=0),
            showlegend=False,
            hoverinfo="skip",
            name="Lower band",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=future_days,
            y=p50,
            mode="lines",
            name="Median Monte Carlo path",
            line=dict(width=3),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=[0],
            y=[last_price],
            mode="markers",
            name="Selected start price",
            marker=dict(size=11),
        )
    )

    title_suffix = f" from {context['selected_date']}"
    apply_chart_style(fig, f"{symbol} Monte Carlo Forecast{title_suffix} ({MC_DAYS} Trading Days)", height=560)
    fig.update_xaxes(title_text="Future trading days", automargin=True)
    fig.update_yaxes(title_text="Simulated price", automargin=True)

    stats = {
        **context,
        "mu": mu,
        "sigma": sigma,
        "expected_end": float(paths[-1].mean()),
        "ci_low": float(np.percentile(paths[-1], 5)),
        "ci_high": float(np.percentile(paths[-1], 95)),
    }

    return fig, stats


def build_monte_carlo_chart(df: pd.DataFrame, symbol: str, selected_date=None):
    fig, stats = build_monte_carlo_figure(df, symbol, selected_date)
    return fig.to_html(full_html=False, include_plotlyjs=False, config={"displayModeBar": True}), stats


def build_black_scholes_figure(df: pd.DataFrame, symbol: str, selected_date=None):
    sub, context = prepare_simulation_frame(df, selected_date)
    last_price, _, sigma = estimate_parameters(sub)

    r = RISK_FREE_RATE
    dt = 1 / 252
    future_days = np.arange(MC_DAYS + 1)

    expected_path = np.array([last_price * exp(r * dt * t) for t in future_days])
    median_path = np.array([last_price * exp((r - 0.5 * sigma**2) * dt * t) for t in future_days])

    z05 = -1.6448536269514722
    z95 = 1.6448536269514722

    lower = []
    upper = []

    for t in future_days:
        tau = dt * t
        if t == 0:
            lower.append(last_price)
            upper.append(last_price)
        else:
            mu_ln = log(last_price) + (r - 0.5 * sigma**2) * tau
            s_ln = sigma * sqrt(tau)
            lower.append(exp(mu_ln + z05 * s_ln))
            upper.append(exp(mu_ln + z95 * s_ln))

    fig = go.Figure()

    fig.add_trace(
        go.Scatter(
            x=future_days,
            y=upper,
            line=dict(width=0),
            showlegend=False,
            hoverinfo="skip",
            name="Upper band",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=future_days,
            y=lower,
            fill="tonexty",
            fillcolor="rgba(34,197,94,0.15)",
            line=dict(width=0),
            showlegend=False,
            hoverinfo="skip",
            name="Lower band",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=future_days,
            y=expected_path,
            mode="lines",
            name="BS expected path",
            line=dict(width=3),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=future_days,
            y=median_path,
            mode="lines",
            name="BS median path",
            line=dict(width=2, dash="dash"),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=[0],
            y=[last_price],
            mode="markers",
            name="Selected start price",
            marker=dict(size=11),
        )
    )

    title_suffix = f" from {context['selected_date']}"
    apply_chart_style(fig, f"{symbol} Black-Scholes Projection{title_suffix} ({MC_DAYS} Trading Days)", height=560)
    fig.update_xaxes(title_text="Future trading days", automargin=True)
    fig.update_yaxes(title_text="Projected price", automargin=True)

    stats = {
        **context,
        "r": r,
        "sigma": sigma,
        "expected_end": float(expected_path[-1]),
        "median_end": float(median_path[-1]),
        "ci_low": float(lower[-1]),
        "ci_high": float(upper[-1]),
    }

    return fig, stats


def build_black_scholes_chart(df: pd.DataFrame, symbol: str, selected_date=None):
    fig, stats = build_black_scholes_figure(df, symbol, selected_date)
    return fig.to_html(full_html=False, include_plotlyjs=False, config={"displayModeBar": True}), stats


def build_comparison_figure(df: pd.DataFrame, symbol: str, selected_date=None):
    full = df.sort_values("Date").reset_index(drop=True).copy()
    sub, context = prepare_simulation_frame(full, selected_date)
    last_price, mu, sigma = estimate_parameters(sub)

    hist_dates = full["Date"].tolist()
    hist_close = full["Close"].astype(float).tolist()

    future_dates = pd.bdate_range(start=sub["Date"].iloc[-1] + pd.Timedelta(days=1), periods=MC_DAYS)
    t = np.arange(1, MC_DAYS + 1) / 252

    mc_mean = np.array([last_price * exp(mu * tt) for tt in t])
    bs_expected = np.array([last_price * exp(RISK_FREE_RATE * tt) for tt in t])

    fig = go.Figure()

    fig.add_trace(
        go.Scatter(
            x=hist_dates,
            y=hist_close,
            mode="lines",
            name="Actual close",
            line=dict(width=2),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=future_dates,
            y=mc_mean,
            mode="lines",
            name="Monte Carlo mean",
            line=dict(width=3),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=future_dates,
            y=bs_expected,
            mode="lines",
            name="Black-Scholes expected",
            line=dict(width=3, dash="dash"),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=[sub["Date"].iloc[-1]],
            y=[last_price],
            mode="markers",
            name="Selected start price",
            marker=dict(size=11),
        )
    )

    title_suffix = f" from {context['selected_date']}"
    apply_chart_style(fig, f"{symbol} Comparison{title_suffix}: Actual vs Monte Carlo vs Black-Scholes", height=560)
    fig.update_xaxes(title_text="Date", automargin=True)
    fig.update_yaxes(title_text="Price", automargin=True)

    stats = {
        **context,
        "last_price": last_price,
        "mu": mu,
        "sigma": sigma,
        "mc_end": float(mc_mean[-1]),
        "bs_end": float(bs_expected[-1]),
    }

    return fig, stats


def build_comparison_chart(df: pd.DataFrame, symbol: str, selected_date=None):
    fig, stats = build_comparison_figure(df, symbol, selected_date)
    return fig.to_html(full_html=False, include_plotlyjs=False, config={"displayModeBar": True}), stats


@app.route("/")
def index():
    all_symbols = discover_symbols()
    q = request.args.get("q", "").strip().upper()
    page = request.args.get("page", 1, type=int)

    if q:
        filtered = [s for s in all_symbols if q in s.upper()]
    else:
        filtered = all_symbols

    symbols_page, total_pages, page_window, current_page = paginate(filtered, page, PER_PAGE)

    return render_template(
        "index.html",
        symbols=symbols_page,
        q=q,
        page=current_page,
        total_pages=total_pages,
        page_window=page_window,
        total_symbols=len(filtered),
        total_all_symbols=len(all_symbols),
    )


@app.route("/stock/<symbol>")
def stock_detail(symbol):
    symbols = discover_symbols()
    if symbol not in symbols:
        abort(404, description=f"Unknown symbol: {symbol}")

    df = load_symbol_df(symbol)

    hist = build_historical_chart(df, symbol)
    mc_html, mc_stats = build_monte_carlo_chart(df, symbol)
    bs_html, bs_stats = build_black_scholes_chart(df, symbol)
    compare_html, compare_stats = build_comparison_chart(df, symbol)

    return render_template(
        "stock.html",
        symbol=symbol,
        hist_html=hist["chart_html"],
        mc_html=mc_html,
        bs_html=bs_html,
        compare_html=compare_html,
        latest_date=hist["latest_date"],
        close=hist["close"],
        change=hist["change"],
        change_pct=hist["change_pct"],
        high_52=hist["high_52"],
        low_52=hist["low_52"],
        avg_vol_20=hist["avg_vol_20"],
        rows=hist["rows"],
        mc_stats=mc_stats,
        bs_stats=bs_stats,
        compare_stats=compare_stats,
    )


@app.route("/stock/<symbol>/simulate-at")
def simulate_at(symbol):
    symbols = discover_symbols()
    if symbol not in symbols:
        abort(404, description=f"Unknown symbol: {symbol}")

    selected_date = request.args.get("date", "").strip()
    if not selected_date:
        return jsonify({"error": "Select a date on the historical chart first."}), 400

    try:
        df = load_symbol_df(symbol)
        mc_fig, mc_stats = build_monte_carlo_figure(df, symbol, selected_date)
        bs_fig, bs_stats = build_black_scholes_figure(df, symbol, selected_date)
        compare_fig, compare_stats = build_comparison_figure(df, symbol, selected_date)
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400

    return jsonify(
        {
            "selected": {
                "date": mc_stats["selected_date"],
                "price": mc_stats["selected_price"],
                "rows_used": mc_stats["rows_used"],
            },
            "mc": figure_payload(mc_fig),
            "mc_stats": mc_stats,
            "bs": figure_payload(bs_fig),
            "bs_stats": bs_stats,
            "compare": figure_payload(compare_fig),
            "compare_stats": compare_stats,
        }
    )


if __name__ == "__main__":
    port = int(os.getenv("PORT", 5000))
    app.run(host="0.0.0.0", port=port,debug=True)
