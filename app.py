from pathlib import Path
import html
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st
import yfinance as yf
from keras.models import load_model
from sklearn.preprocessing import MinMaxScaler

# ---------------- PAGE CONFIG ----------------
st.set_page_config(
    page_title="AI Stock Graphics Terminal",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------- THEME & CSS ----------------
st.markdown(
    """
<style>
.stApp {
    background: radial-gradient(circle at top right, #11192b 0%, #0b0f19 55%, #070a12 100%);
    color: #e6edf3;
}
.hero-banner {
    background: linear-gradient(135deg, rgba(0, 212, 255, 0.14), rgba(124, 77, 255, 0.14));
    border: 1px solid rgba(0, 212, 255, 0.28);
    border-radius: 16px;
    padding: 20px 24px;
    margin-bottom: 18px;
}
.hero-title {
    font-size: 1.9rem;
    font-weight: 700;
    margin: 0;
    background: linear-gradient(90deg, #38bdf8, #818cf8, #34d399);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
}
.hero-subtitle {
    color: #94a3b8;
    font-size: 0.95rem;
    margin-top: 6px;
    margin-bottom: 0;
}
.kpi-grid {
    display: grid;
    grid-template-columns: repeat(4, minmax(0, 1fr));
    gap: 14px;
    margin-bottom: 18px;
}
@media (max-width: 900px) {
    .kpi-grid { grid-template-columns: repeat(2, minmax(0, 1fr)); }
}
.kpi-card {
    background: rgba(20, 27, 45, 0.85);
    border: 1px solid rgba(148, 163, 184, 0.18);
    border-radius: 14px;
    padding: 16px 18px;
    box-shadow: 0 8px 24px rgba(0, 0, 0, 0.25);
}
.kpi-label {
    color: #94a3b8;
    font-size: 0.82rem;
    text-transform: uppercase;
    letter-spacing: 0.06em;
    margin-bottom: 6px;
}
.kpi-value {
    color: #f8fafc;
    font-size: 1.55rem;
    font-weight: 700;
    line-height: 1.2;
}
.kpi-badge-up {
    display: inline-block;
    margin-top: 8px;
    padding: 3px 9px;
    border-radius: 999px;
    font-size: 0.78rem;
    font-weight: 600;
    color: #34d399;
    background: rgba(52, 211, 153, 0.14);
    border: 1px solid rgba(52, 211, 153, 0.3);
}
.kpi-badge-down {
    display: inline-block;
    margin-top: 8px;
    padding: 3px 9px;
    border-radius: 999px;
    font-size: 0.78rem;
    font-weight: 600;
    color: #f87171;
    background: rgba(248, 113, 113, 0.14);
    border: 1px solid rgba(248, 113, 113, 0.3);
}
.kpi-badge-neutral {
    display: inline-block;
    margin-top: 8px;
    padding: 3px 9px;
    border-radius: 999px;
    font-size: 0.78rem;
    font-weight: 600;
    color: #38bdf8;
    background: rgba(56, 189, 248, 0.14);
    border: 1px solid rgba(56, 189, 248, 0.3);
}
.section-header {
    font-size: 1.15rem;
    font-weight: 600;
    color: #e2e8f0;
    margin: 14px 0 8px 0;
    padding-left: 10px;
    border-left: 3px solid #38bdf8;
}
</style>
""",
    unsafe_allow_html=True,
)

PLOTLY_FONT = dict(family="Inter, Segoe UI, sans-serif", color="#cbd5e1")
CARD_BG = "rgba(17, 24, 39, 0.65)"
GRID_COLOR = "rgba(148, 163, 184, 0.12)"


def get_currency_symbol(ticker: str) -> str:
    """Return display currency symbol inferred from ticker suffix."""
    upper = ticker.strip().upper()
    if upper.endswith((".NS", ".BO")):
        return "₹"
    return "$"


@st.cache_resource(show_spinner=False)
def load_lstm_model(model_path: str):
    """Load and cache the pre-trained Keras LSTM model."""
    return load_model(model_path)


@st.cache_data(ttl=300, show_spinner=False)
def load_stock_data(ticker: str, start_date, end_date) -> pd.DataFrame:
    """Fetch historical OHLCV stock data from Yahoo Finance."""
    stock = yf.Ticker(ticker.strip())
    df = stock.history(start=start_date, end=end_date)
    if df.empty:
        return df
    df = df.copy()
    if getattr(df.index, "tz", None) is not None:
        df.index = df.index.tz_localize(None)
    return df


@st.cache_data(ttl=300, show_spinner=False)
def run_lstm_predictions(
    ticker: str,
    start_str: str,
    end_str: str,
    close_values: np.ndarray,
    model_path: str,
    future_days: int = 7,
) -> tuple[np.ndarray, np.ndarray, float, list[float]]:
    """Run and cache backtest + multi-day LSTM predictions for a ticker window."""
    model = load_lstm_model(model_path)

    split_idx = max(100, int(len(close_values) * 0.70))
    train_tail = close_values[split_idx - 100 : split_idx]
    test_vals = close_values[split_idx:]
    final_vals = np.concatenate([train_tail, test_vals]).reshape(-1, 1)

    scaler = MinMaxScaler(feature_range=(0, 1))
    input_data = scaler.fit_transform(final_vals).astype(np.float32)

    flat_scaled = input_data[:, 0]
    x_test = np.lib.stride_tricks.sliding_window_view(flat_scaled[:-1], 100)[..., np.newaxis]
    y_test_scaled = flat_scaled[100:]

    y_pred_scaled = model(x_test, training=False).numpy()
    y_predicted = scaler.inverse_transform(y_pred_scaled.reshape(-1, 1)).flatten()
    y_test = scaler.inverse_transform(y_test_scaled.reshape(-1, 1)).flatten()

    # 7-trading-day iterative forecast (day 1 is the next trading day)
    window = flat_scaled[-100:].tolist()
    future_scaled = []
    for _ in range(future_days):
        x_in = np.asarray(window[-100:], dtype=np.float32).reshape(1, 100, 1)
        yhat = float(model(x_in, training=False).numpy()[0, 0])
        window.append(yhat)
        future_scaled.append(yhat)

    future_predictions = (
        scaler.inverse_transform(np.asarray(future_scaled).reshape(-1, 1)).flatten().tolist()
    )
    next_day_price = float(future_predictions[0])
    return y_test, y_predicted, next_day_price, future_predictions


def render_kpi_cards(
    currency: str,
    current_price: float,
    day_change: float,
    day_change_pct: float,
    period_high: float,
    high_date: str,
    period_low: float,
    low_date: str,
    next_day_price: float,
    next_date_str: str,
) -> None:
    """Render four styled KPI cards for live and predicted metrics."""
    day_cls = "kpi-badge-up" if day_change >= 0 else "kpi-badge-down"
    day_arrow = "▲" if day_change >= 0 else "▼"
    pred_diff = next_day_price - current_price
    pred_pct = (pred_diff / current_price * 100.0) if current_price else 0.0
    pred_cls = "kpi-badge-up" if pred_diff >= 0 else "kpi-badge-down"
    pred_arrow = "▲" if pred_diff >= 0 else "▼"

    st.markdown(
        f"""
        <div class="kpi-grid">
            <div class="kpi-card">
                <div class="kpi-label">Current Close</div>
                <div class="kpi-value">{currency} {current_price:,.2f}</div>
                <span class="{day_cls}">{day_arrow} {day_change:+,.2f} ({day_change_pct:+.2f}%)</span>
            </div>
            <div class="kpi-card">
                <div class="kpi-label">Period High</div>
                <div class="kpi-value">{currency} {period_high:,.2f}</div>
                <span class="kpi-badge-neutral">Peak: {html.escape(high_date)}</span>
            </div>
            <div class="kpi-card">
                <div class="kpi-label">Period Low</div>
                <div class="kpi-value">{currency} {period_low:,.2f}</div>
                <span class="kpi-badge-neutral">Floor: {html.escape(low_date)}</span>
            </div>
            <div class="kpi-card">
                <div class="kpi-label">AI Next Day ({html.escape(next_date_str)})</div>
                <div class="kpi-value">{currency} {next_day_price:,.2f}</div>
                <span class="{pred_cls}">{pred_arrow} {pred_diff:+,.2f} ({pred_pct:+.2f}%)</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def build_candlestick_volume_chart(df: pd.DataFrame, currency: str, chart_mode: str) -> go.Figure:
    """Create interactive OHLC candlestick/area price chart with volume bars."""
    fig = make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.05,
        row_heights=[0.74, 0.26],
    )

    if chart_mode == "Candlestick":
        fig.add_trace(
            go.Candlestick(
                x=df.index,
                open=df["Open"],
                high=df["High"],
                low=df["Low"],
                close=df["Close"],
                name="OHLC",
                increasing_line_color="#22c55e",
                increasing_fillcolor="rgba(34, 197, 94, 0.75)",
                decreasing_line_color="#ef4444",
                decreasing_fillcolor="rgba(239, 68, 68, 0.75)",
            ),
            row=1,
            col=1,
        )
    else:
        fig.add_trace(
            go.Scatter(
                x=df.index,
                y=df["Close"],
                mode="lines",
                name="Close Price",
                line=dict(color="#38bdf8", width=2.4),
                fill="tozeroy",
                fillcolor="rgba(56, 189, 248, 0.14)",
                hovertemplate=f"<b>Date:</b> %{{x|%d %b %Y}}<br><b>Close:</b> {currency} %{{y:,.2f}}<extra></extra>",
            ),
            row=1,
            col=1,
        )

    vol_colors = [
        "rgba(34, 197, 94, 0.65)" if c >= o else "rgba(239, 68, 68, 0.65)"
        for o, c in zip(df["Open"], df["Close"])
    ]
    fig.add_trace(
        go.Bar(
            x=df.index,
            y=df["Volume"],
            name="Volume",
            marker_color=vol_colors,
            hovertemplate="<b>Volume:</b> %{y:,.0f}<extra></extra>",
        ),
        row=2,
        col=1,
    )

    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor=CARD_BG,
        plot_bgcolor="rgba(0,0,0,0)",
        font=PLOTLY_FONT,
        height=540,
        margin=dict(l=16, r=16, t=42, b=16),
        hovermode="x unified",
        showlegend=False,
        xaxis_rangeslider_visible=False,
    )
    fig.update_xaxes(
        gridcolor=GRID_COLOR,
        rangeselector=dict(
            bgcolor="rgba(30, 41, 59, 0.85)",
            activecolor="#0284c7",
            buttons=[
                dict(count=1, label="1M", step="month", stepmode="backward"),
                dict(count=3, label="3M", step="month", stepmode="backward"),
                dict(count=6, label="6M", step="month", stepmode="backward"),
                dict(count=1, label="1Y", step="year", stepmode="backward"),
                dict(step="all", label="ALL"),
            ],
        ),
        row=1,
        col=1,
    )
    fig.update_xaxes(gridcolor=GRID_COLOR, row=2, col=1)
    fig.update_yaxes(title_text=f"Price ({currency})", gridcolor=GRID_COLOR, row=1, col=1)
    fig.update_yaxes(title_text="Volume", gridcolor=GRID_COLOR, row=2, col=1)
    return fig


def build_moving_average_chart(df: pd.DataFrame, currency: str) -> go.Figure:
    """Create interactive closing price with 100-day and 200-day moving averages."""
    ma100 = df["Close"].rolling(100).mean()
    ma200 = df["Close"].rolling(200).mean()

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=df.index,
            y=df["Close"],
            mode="lines",
            name="Close",
            line=dict(color="#38bdf8", width=2.2),
            fill="tozeroy",
            fillcolor="rgba(56, 189, 248, 0.10)",
            hovertemplate=f"{currency} %{{y:,.2f}}",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=df.index,
            y=ma100,
            mode="lines",
            name="100-Day MA",
            line=dict(color="#f59e0b", width=2.0),
            hovertemplate=f"{currency} %{{y:,.2f}}",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=df.index,
            y=ma200,
            mode="lines",
            name="200-Day MA",
            line=dict(color="#e879f9", width=2.0, dash="dot"),
            hovertemplate=f"{currency} %{{y:,.2f}}",
        )
    )
    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor=CARD_BG,
        plot_bgcolor="rgba(0,0,0,0)",
        font=PLOTLY_FONT,
        height=420,
        margin=dict(l=16, r=16, t=24, b=16),
        hovermode="x unified",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        yaxis_title=f"Price ({currency})",
        xaxis=dict(gridcolor=GRID_COLOR),
        yaxis=dict(gridcolor=GRID_COLOR),
    )
    return fig


def build_price_gauge(df: pd.DataFrame, currency: str) -> go.Figure:
    """Create a bullet/gauge indicator showing current price inside period range."""
    current = float(df["Close"].iloc[-1])
    low = float(df["Low"].min())
    high = float(df["High"].max())
    mean_close = float(df["Close"].mean())

    fig = go.Figure(
        go.Indicator(
            mode="gauge+number+delta",
            value=current,
            number={"prefix": f"{currency} ", "valueformat": ",.2f", "font": {"size": 30}},
            delta={
                "reference": mean_close,
                "relative": True,
                "valueformat": ".1%",
                "increasing": {"color": "#34d399"},
                "decreasing": {"color": "#f87171"},
            },
            title={"text": "Price Position vs Period Average", "font": {"size": 15, "color": "#cbd5e1"}},
            gauge={
                "axis": {"range": [low, high], "tickcolor": "#94a3b8"},
                "bar": {"color": "#38bdf8", "thickness": 0.35},
                "bgcolor": "rgba(30, 41, 59, 0.7)",
                "borderwidth": 1,
                "bordercolor": "rgba(148, 163, 184, 0.25)",
                "steps": [
                    {"range": [low, mean_close], "color": "rgba(248, 113, 113, 0.16)"},
                    {"range": [mean_close, high], "color": "rgba(52, 211, 153, 0.16)"},
                ],
                "threshold": {
                    "line": {"color": "#f59e0b", "width": 3},
                    "thickness": 0.8,
                    "value": mean_close,
                },
            },
        )
    )
    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor=CARD_BG,
        font=PLOTLY_FONT,
        height=320,
        margin=dict(l=24, r=24, t=50, b=16),
    )
    return fig


def build_returns_histogram(df: pd.DataFrame) -> go.Figure:
    """Create a visual daily percentage return distribution histogram."""
    returns = df["Close"].pct_change().dropna() * 100.0
    pos = returns[returns >= 0]
    neg = returns[returns < 0]
    avg_ret = float(returns.mean()) if not returns.empty else 0.0

    fig = go.Figure()
    fig.add_trace(
        go.Histogram(
            x=pos,
            name="Gain Days",
            marker_color="rgba(52, 211, 153, 0.78)",
            nbinsx=30,
        )
    )
    fig.add_trace(
        go.Histogram(
            x=neg,
            name="Loss Days",
            marker_color="rgba(248, 113, 113, 0.78)",
            nbinsx=30,
        )
    )
    fig.add_vline(
        x=avg_ret,
        line_dash="dash",
        line_color="#38bdf8",
        annotation_text=f"Mean: {avg_ret:+.2f}%",
        annotation_position="top right",
    )
    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor=CARD_BG,
        plot_bgcolor="rgba(0,0,0,0)",
        font=PLOTLY_FONT,
        barmode="overlay",
        height=320,
        margin=dict(l=16, r=16, t=42, b=16),
        title=dict(text="Daily Return Distribution (%)", font=dict(size=15)),
        xaxis_title="Daily Return (%)",
        yaxis_title="Trading Days",
        xaxis=dict(gridcolor=GRID_COLOR),
        yaxis=dict(gridcolor=GRID_COLOR),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    return fig


def build_forecast_chart(
    df: pd.DataFrame,
    future_dates: pd.DatetimeIndex,
    future_predictions: list[float],
    currency: str,
) -> go.Figure:
    """Plot recent 60-day history seamlessly connected to the 7-day AI forecast."""
    recent = df["Close"].tail(60)
    bridge_dates = pd.DatetimeIndex([recent.index[-1]]).append(future_dates)
    bridge_vals = [float(recent.iloc[-1])] + [float(v) for v in future_predictions]

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=recent.index,
            y=recent.values,
            mode="lines",
            name="Recent Close (60D)",
            line=dict(color="#38bdf8", width=2.4),
            fill="tozeroy",
            fillcolor="rgba(56, 189, 248, 0.10)",
            hovertemplate=f"<b>Date:</b> %{{x|%d %b %Y}}<br><b>Close:</b> {currency} %{{y:,.2f}}<extra></extra>",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=bridge_dates,
            y=bridge_vals,
            mode="lines+markers+text",
            name="7-Day AI Forecast",
            line=dict(color="#34d399", width=3, dash="solid"),
            marker=dict(size=8, color="#34d399", line=dict(width=1.5, color="#0b0f19")),
            text=[""] + [f"{v:,.1f}" for v in future_predictions],
            textposition="top center",
            textfont=dict(size=10, color="#a7f3d0"),
            hovertemplate=f"<b>Date:</b> %{{x|%d %b %Y}}<br><b>Forecast:</b> {currency} %{{y:,.2f}}<extra></extra>",
        )
    )
    fig.add_vrect(
        x0=recent.index[-1],
        x1=future_dates[-1],
        fillcolor="rgba(52, 211, 153, 0.08)",
        layer="below",
        line_width=0,
    )
    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor=CARD_BG,
        plot_bgcolor="rgba(0,0,0,0)",
        font=PLOTLY_FONT,
        height=400,
        margin=dict(l=16, r=16, t=36, b=16),
        title=dict(text="60-Day Context + 7-Day AI Trajectory", font=dict(size=15)),
        yaxis_title=f"Price ({currency})",
        hovermode="x unified",
        xaxis=dict(gridcolor=GRID_COLOR),
        yaxis=dict(gridcolor=GRID_COLOR),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    return fig


def build_forecast_bar_chart(
    future_dates: pd.DatetimeIndex,
    future_predictions: list[float],
    current_price: float,
    currency: str,
) -> go.Figure:
    """Create day-by-day forecast bar graphic showing % delta vs current price."""
    labels = [d.strftime("%d %b") for d in future_dates]
    pct_deltas = [((p - current_price) / current_price * 100.0) if current_price else 0.0 for p in future_predictions]
    colors = ["rgba(52, 211, 153, 0.85)" if d >= 0 else "rgba(248, 113, 113, 0.85)" for d in pct_deltas]

    fig = go.Figure(
        go.Bar(
            x=labels,
            y=future_predictions,
            marker_color=colors,
            text=[f"{currency}{p:,.1f}<br>({d:+.1f}%)" for p, d in zip(future_predictions, pct_deltas)],
            textposition="outside",
            hovertemplate=f"<b>%{{x}}</b><br>Predicted: {currency} %{{y:,.2f}}<extra></extra>",
        )
    )
    min_y = min(future_predictions + [current_price]) * 0.97
    max_y = max(future_predictions + [current_price]) * 1.04
    fig.add_hline(
        y=current_price,
        line_dash="dot",
        line_color="#38bdf8",
        annotation_text=f"Current: {currency}{current_price:,.2f}",
        annotation_position="bottom right",
    )
    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor=CARD_BG,
        plot_bgcolor="rgba(0,0,0,0)",
        font=PLOTLY_FONT,
        height=400,
        margin=dict(l=16, r=16, t=36, b=16),
        title=dict(text="Day-by-Day Price Targets", font=dict(size=15)),
        yaxis=dict(range=[min_y, max_y], title=f"Price ({currency})", gridcolor=GRID_COLOR),
        xaxis=dict(gridcolor=GRID_COLOR),
    )
    return fig


def build_prediction_comparison_chart(
    dates: pd.DatetimeIndex,
    y_test: np.ndarray,
    y_predicted: np.ndarray,
    currency: str,
) -> go.Figure:
    """Plot actual test prices vs LSTM predictions with shaded error gap."""
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=dates,
            y=y_test,
            mode="lines",
            name="Actual Price",
            line=dict(color="#38bdf8", width=2.2),
            hovertemplate=f"<b>Actual:</b> {currency} %{{y:,.2f}}<extra></extra>",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=dates,
            y=y_predicted,
            mode="lines",
            name="LSTM Predicted",
            line=dict(color="#fb7185", width=2.2),
            fill="tonexty",
            fillcolor="rgba(251, 113, 133, 0.12)",
            hovertemplate=f"<b>Predicted:</b> {currency} %{{y:,.2f}}<extra></extra>",
        )
    )
    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor=CARD_BG,
        plot_bgcolor="rgba(0,0,0,0)",
        font=PLOTLY_FONT,
        height=460,
        margin=dict(l=16, r=16, t=24, b=16),
        hovermode="x unified",
        xaxis_title="Date",
        yaxis_title=f"Price ({currency})",
        xaxis=dict(gridcolor=GRID_COLOR),
        yaxis=dict(gridcolor=GRID_COLOR),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    return fig


# ---------------- HERO HEADER ----------------
st.markdown(
    """
<div class="hero-banner">
    <p class="hero-title">📈 AI Stock Graphics & Trend Terminal</p>
    <p class="hero-subtitle">Interactive market graphics, moving-average overlays, return distributions, and LSTM deep-learning forecasts.</p>
</div>
""",
    unsafe_allow_html=True,
)

# ---------------- SIDEBAR ----------------
st.sidebar.header("⚙ Market Controls")

stock_list = {
    "ITC": "ITC.NS",
    "TCS": "TCS.NS",
    "Reliance": "RELIANCE.NS",
    "Infosys": "INFY.NS",
    "HDFC Bank": "HDFCBANK.NS",
}

selected_stock = st.sidebar.selectbox("Choose Stock", list(stock_list.keys()))
default_ticker = stock_list[selected_stock]
user_input = st.sidebar.text_input("Or Enter Custom Ticker", default_ticker).strip() or default_ticker

start = st.sidebar.date_input("Start Date", pd.to_datetime("2020-01-01"))
end = st.sidebar.date_input("End Date", pd.to_datetime("today"))
chart_mode = st.sidebar.radio("Primary Chart Style", ["Candlestick", "Area Line"], horizontal=True)

# ---------------- LOAD DATA ----------------
with st.spinner("📡 Fetching live market data..."):
    df = load_stock_data(user_input, start, end)

if df.empty:
    st.error("❌ Invalid ticker or no stock data found for the selected range.")
    st.stop()

if len(df) < 110:
    st.warning("⚠️ Please select a wider date range (at least 110 trading days) so the 100-day LSTM model can generate predictions.")
    st.stop()

currency = get_currency_symbol(user_input)

# ---------------- LSTM INFERENCE ----------------
model_path = str(Path(__file__).resolve().parent / "keras_model.h5")
future_days = 7

with st.spinner("🧠 Running LSTM predictions..."):
    y_test, y_predicted, next_day_price, future_predictions = run_lstm_predictions(
        ticker=user_input,
        start_str=str(start),
        end_str=str(end),
        close_values=df["Close"].to_numpy(dtype=np.float64),
        model_path=model_path,
        future_days=future_days,
    )

last_date = df.index[-1]
next_date = last_date + pd.offsets.BDay(1)
future_dates = pd.bdate_range(start=next_date, periods=future_days)

# ---------------- KPI CARDS ----------------
current_price = float(df["Close"].iloc[-1])
prev_close = float(df["Close"].iloc[-2]) if len(df) >= 2 else current_price
day_change = current_price - prev_close
day_change_pct = (day_change / prev_close * 100.0) if prev_close else 0.0

period_high = float(df["High"].max())
high_date = df["High"].idxmax().strftime("%d %b %Y")
period_low = float(df["Low"].min())
low_date = df["Low"].idxmin().strftime("%d %b %Y")

render_kpi_cards(
    currency=currency,
    current_price=current_price,
    day_change=day_change,
    day_change_pct=day_change_pct,
    period_high=period_high,
    high_date=high_date,
    period_low=period_low,
    low_date=low_date,
    next_day_price=next_day_price,
    next_date_str=next_date.strftime("%d %b"),
)

# ---------------- PRIMARY PRICE & VOLUME GRAPHICS ----------------
st.markdown('<div class="section-header">Price Action & Volume</div>', unsafe_allow_html=True)
st.plotly_chart(build_candlestick_volume_chart(df, currency, chart_mode), width="stretch")

# ---------------- MARKET VISUAL ANALYTICS ----------------
st.markdown('<div class="section-header">Trend & Return Analytics</div>', unsafe_allow_html=True)
tab_ma, tab_dist = st.tabs(["📉 Moving Averages (100 & 200 MA)", "🎯 Range Gauge & Return Distribution"])

with tab_ma:
    st.plotly_chart(build_moving_average_chart(df, currency), width="stretch")

with tab_dist:
    col_gauge, col_hist = st.columns(2)
    with col_gauge:
        st.plotly_chart(build_price_gauge(df, currency), width="stretch")
    with col_hist:
        st.plotly_chart(build_returns_histogram(df), width="stretch")

# ---------------- 7-DAY AI FORECAST GRAPHICS ----------------
st.markdown('<div class="section-header">7-Trading-Day AI Forecast</div>', unsafe_allow_html=True)
col_traj, col_bars = st.columns([1.35, 1])
with col_traj:
    st.plotly_chart(build_forecast_chart(df, future_dates, future_predictions, currency), width="stretch")
with col_bars:
    st.plotly_chart(build_forecast_bar_chart(future_dates, future_predictions, current_price, currency), width="stretch")

# ---------------- PREDICTION VS ACTUAL GRAPHIC ----------------
st.markdown('<div class="section-header">Model Backtest: Predicted vs Actual</div>', unsafe_allow_html=True)
mae = float(np.mean(np.abs(y_test - y_predicted)))
rmse = float(np.sqrt(np.mean((y_test - y_predicted) ** 2)))
mape = float(np.mean(np.abs((y_test - y_predicted) / np.where(y_test == 0, 1, y_test))) * 100.0)

m1, m2, m3 = st.columns(3)
m1.metric("Mean Absolute Error (MAE)", f"{currency} {mae:,.2f}")
m2.metric("Root Mean Squared Error (RMSE)", f"{currency} {rmse:,.2f}")
m3.metric("Mean Absolute % Error (MAPE)", f"{mape:.2f}%")

test_dates = df.index[-len(y_test) :]
st.plotly_chart(build_prediction_comparison_chart(test_dates, y_test, y_predicted, currency), width="stretch")

# ---------------- OPTIONAL RAW NUMBERS ----------------
with st.expander("📋 View Underlying Data & Forecast Table"):
    forecast_df = pd.DataFrame(
        {
            "Date": future_dates.strftime("%d %b %Y"),
            f"Predicted Price ({currency})": np.round(future_predictions, 2),
        }
    )
    c_tbl1, c_tbl2 = st.columns(2)
    with c_tbl1:
        st.caption("7-Day Forecast")
        st.dataframe(forecast_df, width="stretch", hide_index=True)
    with c_tbl2:
        st.caption("Historical Summary Statistics")
        st.dataframe(df.describe().round(2), width="stretch")

# ---------------- FOOTER ----------------
st.markdown("---")
st.caption(
    f"Last market close: {last_date.strftime('%d %b %Y')} • Built with Streamlit, Plotly & TensorFlow LSTM"
)
