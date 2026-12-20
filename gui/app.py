#!/usr/bin/env python3
import json
import math
import os
import socket
from contextlib import closing
from datetime import timedelta
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import psycopg2
import requests
import streamlit as st
from dotenv import load_dotenv

# ==============================================================================
# KONFIGURASI HALAMAN & ENVIRONMENT
# ==============================================================================
st.set_page_config(
    page_title="Forex Prediction & Drift Monitor",
    layout="wide",
)

BASE_DIR = Path(__file__).resolve().parent
load_dotenv(dotenv_path=BASE_DIR / ".env")

TWELVEDATA_URL = "https://api.twelvedata.com/time_series"
AUTO_REFRESH_INTERVAL = 600   # 10 menit
CACHE_TTL_SEC = 300           # 5 menit (selalu kadaluwarsa sebelum siklus 10 menit)

OHLC_BARS = 500
PREDICT_HIST_ROWS = 200
PREDICT_PAGE_SIZE = 50
RMSE_ROWS = 750

# Setengah lebar tampilan awal (agar candle prediksi / titik terakhir tepat di tengah)
OHLC_HALF_WINDOW_BARS = 45
RMSE_HALF_WINDOW_SPAN = pd.Timedelta(days=4, hours=12)

# Hapus seluruh opsi zoom pada toolbar Plotly dan nonaktifkan scroll-zoom
PLOTLY_CONFIG = {
    "scrollZoom": False,
    "displaylogo": False,
    "doubleClick": "reset",
    "modeBarButtonsToRemove": [
        "zoom2d",
        "zoomIn2d",
        "zoomOut2d",
        "autoScale2d",
        "select2d",
        "lasso2d",
    ],
}

PAIR_CONFIG = {
    "EURUSD": {
        "display_name": "EUR/USD",
        "symbol": "EUR/USD",
        "digits": 5,
        "db_env": "NEON_DB_URL_EURUSD",
        "threshold_env": "RMSE_THRESHOLD_EURUSD",
        "mult_env": "THRESHOLD_EURUSD",
        "config_file": "initial_model_eurusd_config.json",
        "config_path_env": "CONFIG_PATH_EURUSD",
    },
    "USDJPY": {
        "display_name": "USD/JPY",
        "symbol": "USD/JPY",
        "digits": 3,
        "db_env": "NEON_DB_URL_USDJPY",
        "threshold_env": "RMSE_THRESHOLD_USDJPY",
        "mult_env": "THRESHOLD_USDJPY",
        "config_file": "initial_model_usdjpy_config.json",
        "config_path_env": "CONFIG_PATH_USDJPY",
    },
}
PAIR_OPTIONS = list(PAIR_CONFIG.keys())

OFFLINE_MESSAGE = "Tidak terhubung ke internet. Silakan sambungkan perangkat Anda ke internet."


# ==============================================================================
# HELPER CONFIG & DETEKSI KONEKSI INTERNET
# ==============================================================================
def get_config_value(key: str, default: str = "") -> str:
    try:
        if key in st.secrets:
            val = st.secrets[key]
            return str(val).strip() if val is not None else default
    except Exception:
        pass
    return (os.getenv(key) or default).strip()


def is_connection_error(exc: BaseException | None) -> bool:
    """Deteksi kegagalan koneksi internet, timeout, atau resolusi DNS."""
    if exc is None:
        return False

    network_keywords = (
        "could not translate host name",
        "name or service not known",
        "temporary failure in name resolution",
        "network is unreachable",
        "failed to resolve",
        "failed to establish a new connection",
        "max retries exceeded",
        "connection refused",
        "connection reset",
        "connection aborted",
        "connection timed out",
        "timeout expired",
        "no route to host",
        "getaddrinfo failed",
        "server closed the connection unexpectedly",
    )

    current: BaseException | None = exc
    for _ in range(5):
        if current is None:
            break
        if isinstance(
            current,
            (
                requests.exceptions.ConnectionError,
                requests.exceptions.Timeout,
                socket.gaierror,
                ConnectionError,
                TimeoutError,
            ),
        ):
            return True
        msg = str(current).lower()
        if any(kw in msg for kw in network_keywords):
            return True
        current = current.__cause__ or current.__context__
    return False


def format_update_caption(timestamps: list[pd.Timestamp]) -> str:
    last_updated = max(timestamps) if timestamps else pd.Timestamp.now(tz="UTC")
    next_update = last_updated + timedelta(seconds=AUTO_REFRESH_INTERVAL)
    return (
        f"Update terakhir: **{last_updated.strftime('%Y-%m-%d %H:%M:%S UTC')}** | "
        f"Update berikutnya: **{next_update.strftime('%Y-%m-%d %H:%M:%S UTC')}**"
    )


# ==============================================================================
# HELPER API TWELVE DATA (DENGAN FAILOVER KEY CADANGAN)
# ==============================================================================
class TwelveDataRateLimitError(RuntimeError):
    pass


def load_twelvedata_api_keys() -> list[tuple[str, str]]:
    candidates = [
        ("UTAMA", get_config_value("TWELVEDATA_API_KEY")),
        ("CADANGAN", get_config_value("TWELVEDATA_API_KEY_BACKUP")),
    ]
    keys: list[tuple[str, str]] = []
    seen: set[str] = set()
    for label, key in candidates:
        if key and key not in seen:
            keys.append((label, key))
            seen.add(key)
    return keys


def is_rate_limit_error(code, message: str) -> bool:
    if str(code) == "429":
        return True
    msg_lower = (message or "").lower()
    limit_keywords = (
        "api credits",
        "rate limit",
        "too many requests",
        "run out of",
        "limit exceeded",
        "daily limit",
        "quota",
    )
    return any(kw in msg_lower for kw in limit_keywords)


@st.cache_data(ttl=CACHE_TTL_SEC, show_spinner=False)
def fetch_twelvedata_ohlc(
    symbol: str,
    n_bars: int = OHLC_BARS,
) -> tuple[pd.DataFrame, str, pd.Timestamp]:
    """Mengambil n_bars candle 1h closed terakhir dari Twelve Data (tanpa candle berjalan)."""
    api_keys = load_twelvedata_api_keys()
    if not api_keys:
        raise RuntimeError(
            "API key Twelve Data belum diatur di Streamlit Secrets / .env "
            "(TWELVEDATA_API_KEY / TWELVEDATA_API_KEY_BACKUP)."
        )

    last_err: Exception | None = None
    for key_label, api_key in api_keys:
        try:
            current_hour_utc = pd.Timestamp.now(tz="UTC").floor("h")
            resp = requests.get(
                TWELVEDATA_URL,
                params={
                    "symbol": symbol,
                    "interval": "1h",
                    "outputsize": n_bars + 5,
                    "timezone": "UTC",
                    "order": "DESC",
                    "apikey": api_key,
                },
                timeout=20,
            )

            payload = None
            try:
                payload = resp.json()
            except ValueError:
                payload = None

            if resp.status_code == 429:
                msg = payload.get("message", resp.text) if isinstance(payload, dict) else resp.text
                raise TwelveDataRateLimitError(f"HTTP 429: {msg}")

            resp.raise_for_status()

            if not isinstance(payload, dict):
                raise ValueError("Respons Twelve Data bukan JSON valid.")

            if payload.get("status") == "error" or "values" not in payload:
                code = payload.get("code")
                msg = str(payload.get("message", payload))
                if is_rate_limit_error(code, msg):
                    raise TwelveDataRateLimitError(f"code={code}: {msg}")
                raise RuntimeError(f"Twelve Data error ({code}): {msg}")

            values = payload["values"]
            if not values:
                raise ValueError("Respons values kosong dari Twelve Data.")

            df = pd.DataFrame(values)
            required_cols = {"datetime", "open", "high", "low", "close"}
            if not required_cols.issubset(df.columns):
                raise ValueError(f"Kolom wajib tidak lengkap: {list(df.columns)}")

            df["datetime"] = pd.to_datetime(df["datetime"], utc=True)
            for col in ["open", "high", "low", "close"]:
                df[col] = pd.to_numeric(df[col], errors="coerce")

            df = df.dropna(subset=["open", "high", "low", "close"])
            df = df[df["datetime"] < current_hour_utc]
            df = df.drop_duplicates(subset=["datetime"], keep="last")
            df = df.sort_values("datetime").tail(n_bars).reset_index(drop=True)

            if df.empty:
                raise ValueError(
                    f"Tidak ada candle closed valid (< {current_hour_utc.isoformat()}) dari Twelve Data."
                )

            fetched_at = pd.Timestamp.now(tz="UTC")
            return df[["datetime", "open", "high", "low", "close"]], key_label, fetched_at

        except TwelveDataRateLimitError as exc:
            last_err = exc
            continue
        except Exception as exc:
            last_err = exc
            break

    raise RuntimeError(f"Gagal mengambil data Twelve Data untuk {symbol}: {last_err}") from last_err


# ==============================================================================
# HELPER NEON DB (KONEKSI TERPISAH PER PAIR & DITUTUP OTOMATIS)
# ==============================================================================
def get_db_conn(pair: str):
    env_name = PAIR_CONFIG[pair]["db_env"]
    db_url = get_config_value(env_name)
    if not db_url:
        raise RuntimeError(f"Variabel {env_name} belum diatur di Streamlit Secrets / .env.")
    try:
        return psycopg2.connect(db_url, connect_timeout=10)
    except Exception as exc:
        raise RuntimeError(f"[{env_name}] {exc}") from exc


@st.cache_data(ttl=CACHE_TTL_SEC, show_spinner=False)
def load_predict_data(pair: str, limit: int = PREDICT_HIST_ROWS + 1) -> tuple[pd.DataFrame, pd.Timestamp]:
    """Ambil 201 baris terbaru: baris ke-0 = prediksi aktif, baris 1..200 = histori tabel."""
    query = """
        SELECT timestamp, high, low, close, high_scaled, low_scaled, close_scaled
        FROM data_predict
        ORDER BY timestamp DESC
        LIMIT %s
    """
    with closing(get_db_conn(pair)) as conn:
        with conn.cursor() as cur:
            cur.execute(query, (limit,))
            rows = cur.fetchall()
            cols = [desc[0] for desc in cur.description]

    df = pd.DataFrame(rows, columns=cols)
    if not df.empty:
        df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
        for col in ["high", "low", "close", "high_scaled", "low_scaled", "close_scaled"]:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    return df, pd.Timestamp.now(tz="UTC")


@st.cache_data(ttl=CACHE_TTL_SEC, show_spinner=False)
def load_rmse_data(pair: str, limit: int = RMSE_ROWS) -> tuple[pd.DataFrame, pd.Timestamp]:
    """Ambil 750 baris terakhir dari tabel rmse_sw lalu urutkan kronologis (lama -> baru)."""
    query = """
        SELECT timestamp, rmse_sw
        FROM rmse_sw
        ORDER BY timestamp DESC
        LIMIT %s
    """
    with closing(get_db_conn(pair)) as conn:
        with conn.cursor() as cur:
            cur.execute(query, (limit,))
            rows = cur.fetchall()
            cols = [desc[0] for desc in cur.description]

    df = pd.DataFrame(rows, columns=cols)
    if not df.empty:
        df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
        df["rmse_sw"] = pd.to_numeric(df["rmse_sw"], errors="coerce")
        df = df.sort_values("timestamp").reset_index(drop=True)
    return df, pd.Timestamp.now(tz="UTC")


@st.cache_data(ttl=CACHE_TTL_SEC, show_spinner=False)
def load_log_data(pair: str) -> tuple[pd.DataFrame, pd.Timestamp]:
    """Ambil seluruh data dari tabel log Neon DB."""
    query = """
        SELECT id, timestamp, action, previous_model, new_model,
               rmse_window, lr, epochs, batch_size, detail
        FROM log
        ORDER BY timestamp DESC, id DESC
    """
    with closing(get_db_conn(pair)) as conn:
        with conn.cursor() as cur:
            cur.execute(query)
            rows = cur.fetchall()
            cols = [desc[0] for desc in cur.description]

    df = pd.DataFrame(rows, columns=cols)
    if not df.empty:
        df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
    return df, pd.Timestamp.now(tz="UTC")


def get_rmse_threshold(pair: str) -> float | None:
    """Ambil Threshold RMSE langsung atau hitung dari THRESHOLD * initial_rmse JSON di folder /gui."""
    cfg = PAIR_CONFIG[pair]
    direct_val = get_config_value(cfg["threshold_env"])
    if direct_val:
        try:
            return float(direct_val)
        except ValueError:
            return None

    mult_str = get_config_value(cfg["mult_env"])
    if not mult_str:
        return None

    try:
        mult_val = float(mult_str)
    except ValueError:
        return None

    override_path = get_config_value(cfg["config_path_env"])
    if override_path:
        cfg_path = Path(override_path)
        if not cfg_path.is_absolute():
            cfg_path = BASE_DIR / cfg_path
    else:
        cfg_path = BASE_DIR / cfg["config_file"]

    if not cfg_path.exists():
        return None

    try:
        with open(cfg_path, "r", encoding="utf-8") as f:
            init_cfg = json.load(f)
        return mult_val * float(init_cfg["initial_rmse"])
    except (KeyError, TypeError, ValueError, json.JSONDecodeError):
        return None


# ==============================================================================
# HELPER KOMPONEN UI (NAVBAR, SELECTOR PAIR, METRIK)
# ==============================================================================
def render_sidebar_nav() -> str:
    if "active_page" not in st.session_state:
        st.session_state["active_page"] = "Prediksi"

    def _set_page(target: str):
        st.session_state["active_page"] = target

    active = st.session_state["active_page"]
    pred_color = "#3b82f6" if active == "Prediksi" else "rgba(128, 134, 148, 0.9)"
    pred_weight = "600" if active == "Prediksi" else "500"
    mon_color = "#3b82f6" if active == "Monitoring Log" else "rgba(128, 134, 148, 0.9)"
    mon_weight = "600" if active == "Monitoring Log" else "500"

    st.markdown(
        f"""
        <style>
        [data-testid="stSidebar"] [data-testid="stVerticalBlock"] {{
            gap: 0.25rem;
        }}
        [data-testid="stSidebar"] .st-key-nav_prediksi button,
        [data-testid="stSidebar"] .st-key-nav_monitoring button {{
            justify-content: flex-start !important;
            text-align: left !important;
            padding: 0.5rem 0.65rem !important;
            border: none !important;
            background: transparent !important;
            box-shadow: none !important;
            border-radius: 0.5rem !important;
            width: 100% !important;
        }}
        [data-testid="stSidebar"] .st-key-nav_prediksi button:hover,
        [data-testid="stSidebar"] .st-key-nav_monitoring button:hover {{
            background: rgba(59, 130, 246, 0.08) !important;
        }}
        [data-testid="stSidebar"] .st-key-nav_prediksi button p,
        [data-testid="stSidebar"] .st-key-nav_prediksi button [data-testid="stIconMaterial"] {{
            color: {pred_color} !important;
        }}
        [data-testid="stSidebar"] .st-key-nav_prediksi button p {{
            font-weight: {pred_weight} !important;
            font-size: 0.95rem !important;
        }}
        [data-testid="stSidebar"] .st-key-nav_monitoring button p,
        [data-testid="stSidebar"] .st-key-nav_monitoring button [data-testid="stIconMaterial"] {{
            color: {mon_color} !important;
        }}
        [data-testid="stSidebar"] .st-key-nav_monitoring button p {{
            font-weight: {mon_weight} !important;
            font-size: 0.95rem !important;
        }}
        [data-testid="stSidebar"] button [data-testid="stIconMaterial"] {{
            font-size: 1.2rem !important;
            font-weight: 400 !important;
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )

    with st.sidebar:
        st.button(
            "Prediksi",
            icon=":material/candlestick_chart:",
            key="nav_prediksi",
            use_container_width=True,
            on_click=_set_page,
            args=("Prediksi",),
        )
        st.button(
            "Monitoring Log",
            icon=":material/monitoring:",
            key="nav_monitoring",
            use_container_width=True,
            on_click=_set_page,
            args=("Monitoring Log",),
        )

    return st.session_state["active_page"]


def render_pair_selector(widget_key: str) -> str:
    if "selected_pair" not in st.session_state:
        st.session_state["selected_pair"] = "EURUSD"

    def _sync_pair():
        st.session_state["selected_pair"] = st.session_state[widget_key]

    if widget_key not in st.session_state or st.session_state[widget_key] != st.session_state["selected_pair"]:
        st.session_state[widget_key] = st.session_state["selected_pair"]

    return st.selectbox(
        "PAIR FOREX",
        options=PAIR_OPTIONS,
        key=widget_key,
        on_change=_sync_pair,
        format_func=lambda p: PAIR_CONFIG[p]["display_name"],
    )


def render_prediction_metric(label: str, value_text: str, is_green: bool):
    color_css = "color: #22c55e;" if is_green else ""
    st.markdown(
        f"""
        <div style="padding: 2px 0;">
            <div style="font-size: 0.875rem; font-weight: 400; margin-bottom: 4px; {color_css}">
                {label}
            </div>
            <div style="font-size: 2rem; font-weight: 600; line-height: 1.2; {color_css}">
                {value_text}
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


# ==============================================================================
# HELPER GRAFIK INTERAKTIF (DEFAULT PAN, CENTERED RESET AXES, TANPA ZOOM)
# ==============================================================================
def build_ohlc_chart(
    df_real: pd.DataFrame,
    latest_pred: pd.Series | None,
    pair: str,
) -> go.Figure:
    digits = PAIR_CONFIG[pair]["digits"]
    display_name = PAIR_CONFIG[pair]["display_name"]

    real_labels = df_real["datetime"].dt.strftime("%d %b %H:%M").tolist()
    real_hover = [
        (
            f"<b>Data Real (Twelve Data)</b><br>"
            f"Waktu (UTC): {row.datetime.strftime('%Y-%m-%d %H:%M')}<br>"
            f"Open: {row.open:.{digits}f}<br>"
            f"High: {row.high:.{digits}f}<br>"
            f"Low: {row.low:.{digits}f}<br>"
            f"Close: {row.close:.{digits}f}"
        )
        for row in df_real.itertuples()
    ]

    fig = go.Figure()
    fig.add_trace(
        go.Candlestick(
            x=real_labels,
            open=df_real["open"],
            high=df_real["high"],
            low=df_real["low"],
            close=df_real["close"],
            name="Data Real",
            increasing=dict(line=dict(color="#26a69a"), fillcolor="#26a69a"),
            decreasing=dict(line=dict(color="#ef5350"), fillcolor="#ef5350"),
            text=real_hover,
            hoverinfo="text",
        )
    )

    draw_high = None
    draw_low = None
    if latest_pred is not None:
        pred_ts_display = latest_pred["timestamp"] + pd.Timedelta(hours=1)
        pred_label = f"{pred_ts_display.strftime('%d %b %H:%M')} (Pred)"

        pred_open = float(df_real["close"].iloc[-1])
        pred_high = float(latest_pred["high"])
        pred_low = float(latest_pred["low"])
        pred_close = float(latest_pred["close"])

        draw_high = max(pred_high, pred_open, pred_close)
        draw_low = min(pred_low, pred_open, pred_close)

        pred_hover = [
            (
                f"<b>Prediksi (data_predict)</b><br>"
                f"Target Waktu (UTC): {pred_ts_display.strftime('%Y-%m-%d %H:%M')}<br>"
                f"Open (est. Close real terakhir): {pred_open:.{digits}f}<br>"
                f"Prediksi High: {pred_high:.{digits}f}<br>"
                f"Prediksi Low: {pred_low:.{digits}f}<br>"
                f"Prediksi Close: {pred_close:.{digits}f}"
            )
        ]

        fig.add_trace(
            go.Candlestick(
                x=[pred_label],
                open=[pred_open],
                high=[draw_high],
                low=[draw_low],
                close=[pred_close],
                name="Prediksi Berikutnya",
                increasing=dict(line=dict(color="#f59e0b", width=2), fillcolor="rgba(245, 158, 11, 0.75)"),
                decreasing=dict(line=dict(color="#3b82f6", width=2), fillcolor="rgba(59, 130, 246, 0.75)"),
                text=pred_hover,
                hoverinfo="text",
            )
        )

    # Posisikan candle prediksi (atau real terakhir) tepat di tengah sumbu X
    # dan jadikan rentang tersebut sebagai home / reset axes.
    center_idx = len(df_real) if latest_pred is not None else len(df_real) - 1
    x_min = center_idx - OHLC_HALF_WINDOW_BARS
    x_max = center_idx + OHLC_HALF_WINDOW_BARS

    vis_start = max(0, int(x_min))
    df_vis = df_real.iloc[vis_start:]
    if df_vis.empty:
        df_vis = df_real

    y_low_vals = [float(df_vis["low"].min())]
    y_high_vals = [float(df_vis["high"].max())]
    if draw_low is not None and draw_high is not None:
        y_low_vals.append(draw_low)
        y_high_vals.append(draw_high)

    y_low_ref = min(y_low_vals)
    y_high_ref = max(y_high_vals)
    y_span = y_high_ref - y_low_ref
    y_pad = y_span * 0.12 if y_span > 0 else max(abs(y_high_ref) * 0.005, 0.0005)
    y_min = y_low_ref - y_pad
    y_max = y_high_ref + y_pad

    fig.update_layout(
        title=f"{display_name}",
        dragmode="pan",
        height=490,
        margin=dict(l=12, r=12, t=48, b=40),
        xaxis=dict(
            title="Waktu (UTC)",
            type="category",
            range=[x_min, x_max],
            autorange=False,
            rangeslider=dict(visible=False),
            nticks=12,
            tickangle=-25,
        ),
        yaxis=dict(
            title="Harga",
            tickformat=f".{digits}f",
            range=[y_min, y_max],
            autorange=False,
            fixedrange=False,
        ),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1.0),
        hovermode="x",
        uirevision=f"ohlc-{pair}",
    )
    return fig


def build_rmse_chart(
    df_rmse: pd.DataFrame,
    threshold: float | None,
    pair: str,
) -> go.Figure:
    display_name = PAIR_CONFIG[pair]["display_name"]
    fig = go.Figure()

    fig.add_trace(
        go.Scatter(
            x=df_rmse["timestamp"],
            y=df_rmse["rmse_sw"],
            mode="lines+markers",
            name="RMSE Sliding Window",
            line=dict(color="#2563eb", width=2),
            marker=dict(size=4),
            hovertemplate="Waktu (UTC): %{x|%Y-%m-%d %H:%M}<br>RMSE SW: %{y:.6f}<extra></extra>",
        )
    )

    if threshold is not None:
        fig.add_hline(
            y=threshold,
            line_dash="dash",
            line_color="#ef4444",
            line_width=2,
            annotation_text=f"Threshold RMSE ({threshold:.6f})",
            annotation_position="top left",
            annotation_font_color="#ef4444",
        )

        df_drift = df_rmse[df_rmse["rmse_sw"] > threshold]
        if not df_drift.empty:
            fig.add_trace(
                go.Scatter(
                    x=df_drift["timestamp"],
                    y=df_drift["rmse_sw"],
                    mode="markers",
                    name="Threshold",
                    marker=dict(color="#ef4444", size=7, symbol="circle"),
                    hovertemplate=(
                        "<b>Drift terdeteksi</b><br>"
                        "Waktu (UTC): %{x|%Y-%m-%d %H:%M}<br>"
                        "RMSE SW: %{y:.6f}<extra></extra>"
                    ),
                )
            )

    # Posisikan nilai RMSE terakhir tepat di tengah sumbu X dan pastikan threshold tetap terlihat
    latest_ts = df_rmse["timestamp"].iloc[-1]
    x_min = latest_ts - RMSE_HALF_WINDOW_SPAN
    x_max = latest_ts + RMSE_HALF_WINDOW_SPAN

    visible_rmse = df_rmse[df_rmse["timestamp"] >= x_min]["rmse_sw"].dropna()
    if visible_rmse.empty:
        visible_rmse = df_rmse["rmse_sw"].dropna()

    y_axis_cfg: dict = {
        "title": "RMSE (Scaled)",
        "tickformat": ".6f",
        "fixedrange": False,
    }
    if not visible_rmse.empty:
        y_low_ref = float(visible_rmse.min())
        y_high_ref = float(visible_rmse.max())
        if threshold is not None:
            y_low_ref = min(y_low_ref, threshold)
            y_high_ref = max(y_high_ref, threshold)

        y_span = y_high_ref - y_low_ref
        if y_span > 0:
            pad_bottom = y_span * 0.10
            pad_top = y_span * 0.16
        else:
            pad_bottom = max(abs(y_high_ref) * 0.1, 0.001)
            pad_top = pad_bottom

        y_axis_cfg["range"] = [max(0.0, y_low_ref - pad_bottom), y_high_ref + pad_top]
        y_axis_cfg["autorange"] = False

    fig.update_layout(
        title=f"RMSE Sliding Window {display_name}",
        dragmode="pan",
        height=460,
        margin=dict(l=12, r=12, t=48, b=36),
        xaxis=dict(
            title="Waktu (UTC)",
            range=[x_min, x_max],
            autorange=False,
        ),
        yaxis=y_axis_cfg,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1.0),
        hovermode="x unified",
        uirevision=f"rmse-{pair}",
    )
    return fig


# ==============================================================================
# HALAMAN 1: PREDIKSI (AUTO-REFRESH TIAP 10 MENIT TANPA REFRESH SELURUH HALAMAN)
# ==============================================================================
@st.fragment(run_every=AUTO_REFRESH_INTERVAL)
def render_prediksi_page():
    col_pair, col_high, col_low, col_close = st.columns([1.8, 1, 1, 1], vertical_alignment="bottom")
    with col_pair:
        pair = render_pair_selector("pair_widget_prediksi")

    digits = PAIR_CONFIG[pair]["digits"]
    symbol = PAIR_CONFIG[pair]["symbol"]

    df_real = None
    real_err: Exception | None = None
    update_timestamps: list[pd.Timestamp] = []
    try:
        df_real, _, fetched_ts = fetch_twelvedata_ohlc(symbol, n_bars=OHLC_BARS)
        update_timestamps.append(fetched_ts)
    except Exception as exc:
        real_err = exc

    df_pred = pd.DataFrame()
    pred_err: Exception | None = None
    try:
        df_pred, fetched_ts = load_predict_data(pair, limit=PREDICT_HIST_ROWS + 1)
        update_timestamps.append(fetched_ts)
    except Exception as exc:
        pred_err = exc

    latest_pred = df_pred.iloc[0] if not df_pred.empty else None
    hist_pred = df_pred.iloc[1 : PREDICT_HIST_ROWS + 1].copy() if len(df_pred) > 1 else pd.DataFrame()

    prev_close = float(df_real["close"].iloc[-1]) if (df_real is not None and not df_real.empty) else None
    is_bullish = (
        latest_pred is not None
        and prev_close is not None
        and float(latest_pred["close"]) > prev_close
    )

    with col_high:
        render_prediction_metric(
            "Prediksi HIGH",
            f"{float(latest_pred['high']):.{digits}f}" if latest_pred is not None else "-",
            is_bullish,
        )
    with col_low:
        render_prediction_metric(
            "Prediksi LOW",
            f"{float(latest_pred['low']):.{digits}f}" if latest_pred is not None else "-",
            is_bullish,
        )
    with col_close:
        render_prediction_metric(
            "Prediksi CLOSE",
            f"{float(latest_pred['close']):.{digits}f}" if latest_pred is not None else "-",
            is_bullish,
        )

    st.caption(format_update_caption(update_timestamps))

    has_offline = False
    for err in (real_err, pred_err):
        if err is not None:
            if is_connection_error(err):
                has_offline = True
            else:
                st.error(f"Gagal memuat data: {err}")

    if has_offline:
        st.warning(OFFLINE_MESSAGE)

    with st.container(border=True):
        if df_real is not None and not df_real.empty:
            fig_ohlc = build_ohlc_chart(df_real, latest_pred, pair)
            st.plotly_chart(fig_ohlc, use_container_width=True, config=PLOTLY_CONFIG)
        elif not has_offline:
            st.info("Belum ada data OHLC valid dari Twelve Data untuk ditampilkan.")

    with st.container(border=True):
        st.subheader("Data Prediksi Historis")
        if not hist_pred.empty:
            total_rows = len(hist_pred)
            total_pages = max(1, math.ceil(total_rows / PREDICT_PAGE_SIZE))
            page_key = f"hist_page_{pair}"
            if page_key not in st.session_state:
                st.session_state[page_key] = 1

            current_page = min(max(1, int(st.session_state[page_key])), total_pages)
            st.session_state[page_key] = current_page

            start_idx = (current_page - 1) * PREDICT_PAGE_SIZE
            end_idx = min(start_idx + PREDICT_PAGE_SIZE, total_rows)
            page_df = hist_pred.iloc[start_idx:end_idx]

            hist_display = pd.DataFrame(
                {
                    "Timestamp (UTC)": (page_df["timestamp"] + pd.Timedelta(hours=1)).dt.strftime(
                        "%Y-%m-%d %H:%M"
                    ),
                    "High": page_df["high"].astype(float),
                    "Low": page_df["low"].astype(float),
                    "Close": page_df["close"].astype(float),
                }
            )
            num_fmt = f"%.{digits}f"
            st.dataframe(
                hist_display,
                use_container_width=True,
                hide_index=True,
                column_config={
                    "Timestamp (UTC)": st.column_config.TextColumn("Timestamp (UTC)"),
                    "High": st.column_config.NumberColumn("High", format=num_fmt),
                    "Low": st.column_config.NumberColumn("Low", format=num_fmt),
                    "Close": st.column_config.NumberColumn("Close", format=num_fmt),
                },
            )

            def _change_hist_page(new_page: int):
                st.session_state[page_key] = new_page

            p_prev, p_info, p_next = st.columns([1, 2, 1], vertical_alignment="center")
            with p_prev:
                st.button(
                    "← Sebelumnya",
                    key=f"hist_prev_{pair}",
                    disabled=(current_page <= 1),
                    use_container_width=True,
                    on_click=_change_hist_page,
                    args=(current_page - 1,),
                )
            with p_info:
                st.markdown(
                    f"<div style='text-align: center; font-size: 0.9rem;'>"
                    f"Halaman {current_page} / {total_pages}"
                    f"</div>",
                    unsafe_allow_html=True,
                )
            with p_next:
                st.button(
                    "Berikutnya →",
                    key=f"hist_next_{pair}",
                    disabled=(current_page >= total_pages),
                    use_container_width=True,
                    on_click=_change_hist_page,
                    args=(current_page + 1,),
                )
        elif not has_offline:
            st.info("Belum ada cukup data historis di tabel `data_predict`.")


# ==============================================================================
# HALAMAN 2: MONITORING LOG (AUTO-REFRESH TIAP 10 MENIT TANPA REFRESH SELURUH HALAMAN)
# ==============================================================================
@st.fragment(run_every=AUTO_REFRESH_INTERVAL)
def render_monitoring_page():
    col_pair, col_thresh, col_curr = st.columns([2.0, 1.1, 1.1], vertical_alignment="bottom")
    with col_pair:
        pair = render_pair_selector("pair_widget_monitoring")

    rmse_threshold = get_rmse_threshold(pair)

    df_rmse = pd.DataFrame()
    rmse_err: Exception | None = None
    update_timestamps: list[pd.Timestamp] = []
    try:
        df_rmse, fetched_ts = load_rmse_data(pair, limit=RMSE_ROWS)
        update_timestamps.append(fetched_ts)
    except Exception as exc:
        rmse_err = exc

    df_log = pd.DataFrame()
    log_err: Exception | None = None
    try:
        df_log, fetched_ts = load_log_data(pair)
        update_timestamps.append(fetched_ts)
    except Exception as exc:
        log_err = exc

    latest_rmse = float(df_rmse["rmse_sw"].iloc[-1]) if not df_rmse.empty else None

    if rmse_threshold is not None:
        col_thresh.metric("Threshold RMSE", f"{rmse_threshold:.6f}")
    else:
        col_thresh.metric("Threshold RMSE", "Belum diatur")

    if latest_rmse is not None:
        delta_text = None
        if rmse_threshold is not None:
            diff = latest_rmse - rmse_threshold
            delta_text = f"{diff:+.6f} vs threshold"
        col_curr.metric(
            "RMSE Window Saat Ini",
            f"{latest_rmse:.6f}",
            delta=delta_text,
            delta_color="inverse",
        )
    else:
        col_curr.metric("RMSE Window Saat Ini", "-")

    st.caption(format_update_caption(update_timestamps))

    has_offline = False
    for err in (rmse_err, log_err):
        if err is not None:
            if is_connection_error(err):
                has_offline = True
            else:
                st.error(f"Gagal memuat data: {err}")

    if has_offline:
        st.warning(OFFLINE_MESSAGE)

    with st.container(border=True):
        if not df_rmse.empty:
            fig_rmse = build_rmse_chart(df_rmse, rmse_threshold, pair)
            st.plotly_chart(fig_rmse, use_container_width=True, config=PLOTLY_CONFIG)
        elif not has_offline:
            st.info("Belum ada data di tabel `rmse_sw`.")

    with st.container(border=True):
        st.subheader("Tabel Log")
        if not df_log.empty:
            log_display = pd.DataFrame(
                {
                    "Timestamp (UTC)": df_log["timestamp"].dt.strftime("%Y-%m-%d %H:%M:%S"),
                    "Action": df_log["action"],
                    "Previous Model": df_log["previous_model"],
                    "New Model": df_log["new_model"],
                    "RMSE Window": pd.to_numeric(df_log["rmse_window"], errors="coerce"),
                    "LR": pd.to_numeric(df_log["lr"], errors="coerce"),
                    "Epochs": df_log["epochs"],
                    "Batch Size": df_log["batch_size"],
                    "Detail": df_log["detail"].apply(
                        lambda v: json.dumps(v, ensure_ascii=False)
                        if isinstance(v, (dict, list))
                        else ("" if v is None else str(v))
                    ),
                }
            )
            st.dataframe(
                log_display,
                use_container_width=True,
                hide_index=True,
                column_config={
                    "RMSE Window": st.column_config.NumberColumn("RMSE Window", format="%.6f"),
                    "LR": st.column_config.NumberColumn("LR", format="%.6f"),
                },
            )
        elif not has_offline:
            st.info("Belum ada entri di tabel `log`.")


# ==============================================================================
# RENDER NAVIGASI & HALAMAN AKTIF
# ==============================================================================
active_page = render_sidebar_nav()

if active_page == "Prediksi":
    st.title("Prediksi Nilai Tukar Valas")
    render_prediksi_page()
else:
    st.title("Monitoring Log")
    render_monitoring_page()