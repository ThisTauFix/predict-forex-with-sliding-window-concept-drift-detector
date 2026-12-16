#!/usr/bin/env python3
import warnings
warnings.filterwarnings("ignore")

import fcntl
import json
import os
import pickle
import random
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

import pandas as pd
import psycopg2
import yfinance as yf
from dotenv import load_dotenv

# ==============================================================================
# KONFIGURASI UTAMA (Samakan dengan Seed.ipynb & operate_model.py)
# ==============================================================================
PAIR = "eurusd"
WINDOW = 60
THRESHOLD = 1.3

BASE_DIR = Path(__file__).resolve().parent
load_dotenv(dotenv_path=BASE_DIR / ".env")

NEON_DB_URL = os.getenv("NEON_DB_URL")

PAIR_TICKER_MAP = {
    "eurusd": "EURUSD=X",
    "usdjpy": "USDJPY=X"
}
YF_TICKER = PAIR_TICKER_MAP.get(PAIR.lower(), f"{PAIR.upper()}=X")

CONFIG_PATH = BASE_DIR / f"initial_model_{PAIR.lower()}_config.json"
SCALER_PATH = BASE_DIR / "Scaler" / "Minmax_scaler.pkl"
STATE_PATH = BASE_DIR / f"state_{PAIR.lower()}_{WINDOW}_{THRESHOLD}.json"
QUEUE_PATH = BASE_DIR / f"queue_{PAIR.lower()}.json"
LOCK_PATH = BASE_DIR / f".lock_{PAIR.lower()}_io.lock"

OPERATE_SCRIPT_PATH = BASE_DIR / "operate_model.py"
OPERATE_LOG_PATH = BASE_DIR / "cron_operate.log"


def log_msg(msg: str):
    now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    print(f"[{now_str}] [SKRIP-1] {msg}", flush=True)


def get_db_conn():
    if not NEON_DB_URL:
        raise RuntimeError("NEON_DB_URL tidak ditemukan di file .env.")
    return psycopg2.connect(NEON_DB_URL)


def init_db():
    ddl = """
    CREATE TABLE IF NOT EXISTS data_real (
        timestamp TIMESTAMPTZ PRIMARY KEY,
        open DOUBLE PRECISION NOT NULL,
        high DOUBLE PRECISION NOT NULL,
        low DOUBLE PRECISION NOT NULL,
        close DOUBLE PRECISION NOT NULL,
        ema DOUBLE PRECISION NOT NULL
    );
    """
    with get_db_conn() as conn:
        with conn.cursor() as cur:
            cur.execute(ddl)
        conn.commit()


def fetch_latest_closed_candle(ticker: str, max_retries: int = 4) -> pd.Series:
    last_err = None
    for attempt in range(1, max_retries + 1):
        try:
            df = yf.download(
                ticker,
                period="5d",
                interval="1h",
                progress=False,
                auto_adjust=False,
            )
            if df is None or df.empty:
                raise ValueError("DataFrame kosong dari yfinance.")

            if isinstance(df.columns, pd.MultiIndex):
                df.columns = df.columns.get_level_values(0)

            df.index = pd.to_datetime(df.index, utc=True)
            df = df.sort_index()
            df = df[~df.index.duplicated(keep="last")]
            df.columns = df.columns.str.lower()

            current_hour_utc = pd.Timestamp.now(tz="UTC").floor("h")
            df = df[df.index < current_hour_utc]
            df = df[["open", "high", "low", "close"]].dropna()

            if df.empty:
                raise ValueError("Tidak ada candle closed yang valid.")

            return df.iloc[-1]

        except Exception as exc:
            last_err = exc
            log_msg(f"Percobaan {attempt}/{max_retries} gagal mengambil yfinance: {exc}")
            if attempt < max_retries:
                delay = random.uniform(1.0, 8.0)
                time.sleep(delay)

    raise RuntimeError(f"Gagal mengambil data yfinance setelah {max_retries} percobaan: {last_err}")


def atomic_write_json(path: Path, payload):
    tmp_path = path.with_suffix(".tmp")
    with open(tmp_path, "w") as f:
        json.dump(payload, f)
    os.replace(tmp_path, path)


def trigger_operate_model():
    if not OPERATE_SCRIPT_PATH.exists():
        log_msg(f"ERROR: File {OPERATE_SCRIPT_PATH.name} tidak ditemukan.")
        return

    log_msg(f"Menjalankan {OPERATE_SCRIPT_PATH.name} secara otomatis...")
    env = os.environ.copy()
    env["TF_CPP_MIN_LOG_LEVEL"] = "3"
    env["ABSL_MIN_LOG_LEVEL"] = "2"

    with open(OPERATE_LOG_PATH, "a") as op_log:
        result = subprocess.run(
            [sys.executable, str(OPERATE_SCRIPT_PATH)],
            cwd=str(BASE_DIR),
            stdout=op_log,
            stderr=subprocess.STDOUT,
            env=env,
        )

    if result.returncode == 0:
        log_msg(f"{OPERATE_SCRIPT_PATH.name} selesai dijalankan (exit code 0).")
    else:
        log_msg(
            f"WARNING: {OPERATE_SCRIPT_PATH.name} selesai dengan exit code {result.returncode}. "
            f"Periksa {OPERATE_LOG_PATH.name}."
        )


def main():
    if not NEON_DB_URL:
        log_msg("ERROR: Variabel NEON_DB_URL belum diatur di dalam file .env.")
        sys.exit(1)

    initial_sleep = random.uniform(0.0, 120.0)
    log_msg(f"Menunggu random sleep {initial_sleep:.2f} detik...")
    time.sleep(initial_sleep)

    if not STATE_PATH.exists():
        log_msg(f"ERROR: File state {STATE_PATH.name} tidak ditemukan. Jalankan Seed.ipynb terlebih dahulu.")
        sys.exit(1)

    with open(CONFIG_PATH, "r") as f:
        init_config = json.load(f)
    lag = int(init_config["lag"])

    with open(SCALER_PATH, "rb") as f:
        scaler_price = pickle.load(f)

    latest_row = fetch_latest_closed_candle(YF_TICKER, max_retries=4)
    candle_ts: pd.Timestamp = latest_row.name
    candle_ts_iso = candle_ts.isoformat()

    init_db()

    has_new_data = False

    with open(LOCK_PATH, "w") as lock_file:
        fcntl.flock(lock_file, fcntl.LOCK_EX)

        with open(STATE_PATH, "r") as f:
            state = json.load(f)

        last_real_ts_str = state.get("last_real_timestamp")
        if last_real_ts_str is not None:
            last_real_ts = pd.Timestamp(last_real_ts_str)
            if candle_ts <= last_real_ts:
                log_msg(
                    f"Pasar libur / tidak ada candle baru (timestamp={candle_ts_iso} == last={last_real_ts_str}). Skip."
                )
                return

        open_val = float(latest_row["open"])
        high_val = float(latest_row["high"])
        low_val = float(latest_row["low"])
        close_val = float(latest_row["close"])

        prev_ema = state.get("last_ema")
        if prev_ema is None:
            ema_val = close_val
        else:
            alpha = 2.0 / (9.0 + 1.0)
            ema_val = alpha * close_val + (1.0 - alpha) * float(prev_ema)

        with get_db_conn() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    INSERT INTO data_real (timestamp, open, high, low, close, ema)
                    VALUES (%s, %s, %s, %s, %s, %s)
                    ON CONFLICT (timestamp) DO NOTHING
                    """,
                    (candle_ts.to_pydatetime(), open_val, high_val, low_val, close_val, ema_val),
                )
            conn.commit()
        log_msg(f"Data baru disimpan ke data_real: {candle_ts_iso} | Close={close_val:.5f}, EMA={ema_val:.5f}")

        scaled_open = float(scaler_price.transform([[open_val]])[0, 0])
        scaled_high = float(scaler_price.transform([[high_val]])[0, 0])
        scaled_low = float(scaler_price.transform([[low_val]])[0, 0])
        scaled_close = float(scaler_price.transform([[close_val]])[0, 0])
        scaled_ema = float(scaler_price.transform([[ema_val]])[0, 0])

        new_scaled_feature_row = [scaled_open, scaled_high, scaled_low, scaled_close, scaled_ema]
        new_scaled_target = [scaled_high, scaled_low, scaled_close]

        recent_scaled_rows = state.get("recent_scaled_rows", [])
        recent_scaled_rows.append(new_scaled_feature_row)
        if len(recent_scaled_rows) > lag:
            recent_scaled_rows = recent_scaled_rows[-lag:]

        if QUEUE_PATH.exists():
            with open(QUEUE_PATH, "r") as f:
                queue_data = json.load(f)
        else:
            queue_data = []

        if queue_data and "y" not in queue_data[-1]:
            queue_data[-1]["y"] = new_scaled_target
            queue_data[-1]["timestamp"] = candle_ts_iso

        if len(recent_scaled_rows) == lag:
            queue_data.append(
                {
                    "x": recent_scaled_rows,
                    "feature_timestamp": candle_ts_iso,
                    "predicted": False,
                }
            )

        atomic_write_json(QUEUE_PATH, queue_data)

        state["last_real_timestamp"] = candle_ts_iso
        state["last_ema"] = ema_val
        state["recent_scaled_rows"] = recent_scaled_rows
        atomic_write_json(STATE_PATH, state)

        has_new_data = True
        log_msg(f"Queue diperbarui (total item dalam antrian: {len(queue_data)}).")

    # Panggil operate_model.py SETELAH blok LOCK_PATH keluar agar tidak terjadi deadlock I/O
    if has_new_data:
        trigger_operate_model()


if __name__ == "__main__":
    main()