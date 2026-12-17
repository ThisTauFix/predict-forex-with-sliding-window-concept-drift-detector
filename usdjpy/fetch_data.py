#!/usr/bin/env python3
import warnings
warnings.filterwarnings("ignore")

import fcntl
import json
import os
import pickle
import random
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
PAIR = "usdjpy"
WINDOW = 40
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


def log_msg(msg: str):
    now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    print(f"[{now_str}] [SKRIP-1] {msg}", flush=True)


def to_utc_timestamp(ts_val) -> pd.Timestamp:
    ts = pd.Timestamp(ts_val)
    return ts.tz_localize("UTC") if ts.tzinfo is None else ts.tz_convert("UTC")


def get_db_conn():
    if not NEON_DB_URL:
        raise RuntimeError("NEON_DB_URL tidak ditemukan di file .env.")
    return psycopg2.connect(NEON_DB_URL)


def init_db(conn):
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
    with conn:
        with conn.cursor() as cur:
            cur.execute(ddl)


def fetch_closed_candles_df(
    ticker: str, last_real_ts: pd.Timestamp | None, max_retries: int = 4
) -> tuple[pd.DataFrame, pd.Timestamp]:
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
            df = df[["open", "high", "low", "close"]]

            if df.empty:
                raise ValueError("Kolom OHLC kosong dari yfinance.")

            raw_last_ts = df.index[-1]
            nan_mask = df.isna().any(axis=1)
            nan_timestamps = df.index[nan_mask]
            df = df[~nan_mask]

            if len(df) < 2:
                raise ValueError(
                    "Data valid yfinance kurang dari 2 baris (butuh minimal 1 closed + 1 live)."
                )

            # Tanpa melihat jam VPS: baris paling akhir = candle live berjalan,
            # semua baris sebelumnya (df.iloc[:-1]) = candle closed.
            live_ts = df.index[-1]
            df_closed = df.iloc[:-1]
            closed_last_ts = df_closed.index[-1]

            if len(nan_timestamps) > 0 and live_ts < raw_last_ts:
                sample_nan = ", ".join(ts.isoformat() for ts in nan_timestamps[-3:])
                log_msg(
                    f"INFO: {len(nan_timestamps)} baris NaN dihapus "
                    f"(contoh: {sample_nan} | live valid={live_ts.isoformat()})."
                )

            # Deteksi baris NaN baru setelah last_real_ts (termasuk jika candle live masih NaN)
            nan_after_last = (
                nan_timestamps[nan_timestamps > last_real_ts]
                if last_real_ts is not None
                else pd.DatetimeIndex([])
            )
            if len(nan_after_last) > 0:
                gap_str = ", ".join(ts.isoformat() for ts in nan_after_last[-3:])
                log_msg(
                    f"WARNING: Ada {len(nan_after_last)} baris NaN setelah {last_real_ts.isoformat()} "
                    f"({gap_str}) pada percobaan {attempt}/{max_retries}."
                )
                if attempt < max_retries:
                    time.sleep(random.uniform(2.0, 5.0))
                    continue

            # Deteksi data stale/mundur dari Yahoo Finance dan cetak OHLC untuk verifikasi
            if last_real_ts is not None and closed_last_ts < last_real_ts:
                last_row = df_closed.iloc[-1]
                log_msg(
                    f"WARNING: yfinance mengembalikan data stale/mundur "
                    f"(closed={closed_last_ts.isoformat()} < last_saved={last_real_ts.isoformat()} | "
                    f"live={live_ts.isoformat()} | "
                    f"O={last_row['open']:.6f}, H={last_row['high']:.6f}, "
                    f"L={last_row['low']:.6f}, C={last_row['close']:.6f}) "
                    f"pada percobaan {attempt}/{max_retries}."
                )
                if attempt < max_retries:
                    time.sleep(random.uniform(2.0, 5.0))
                    continue

            return df_closed, live_ts

        except Exception as exc:
            last_err = exc
            log_msg(f"Percobaan {attempt}/{max_retries} gagal mengambil yfinance: {exc}")
            if attempt < max_retries:
                time.sleep(random.uniform(1.0, 5.0))

    raise RuntimeError(f"Gagal mengambil data yfinance setelah {max_retries} percobaan: {last_err}")


def atomic_write_json(path: Path, payload):
    tmp_path = path.with_suffix(".tmp")
    with open(tmp_path, "w") as f:
        json.dump(payload, f)
    os.replace(tmp_path, path)


def main():
    if not NEON_DB_URL:
        log_msg("ERROR: Variabel NEON_DB_URL belum diatur di dalam file .env.")
        sys.exit(1)

    # Dibatasi 0-15 detik agar selesai jauh sebelum operate_model.py berjalan di +3 menit
    initial_sleep = random.uniform(45.0, 100.0)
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

    # Baca hint timestamp terakhir tanpa menahan lock saat download jaringan
    with open(STATE_PATH, "r") as f:
        state_hint = json.load(f)
    last_ts_hint = (
        to_utc_timestamp(state_hint["last_real_timestamp"])
        if state_hint.get("last_real_timestamp") is not None
        else None
    )

    df_closed, live_ts = fetch_closed_candles_df(
        YF_TICKER, last_real_ts=last_ts_hint, max_retries=4
    )
    live_ts_iso = live_ts.isoformat()

    with open(LOCK_PATH, "w") as lock_file:
        fcntl.flock(lock_file, fcntl.LOCK_EX)

        with open(STATE_PATH, "r") as f:
            state = json.load(f)

        last_real_ts_str = state.get("last_real_timestamp")
        last_real_ts = to_utc_timestamp(last_real_ts_str) if last_real_ts_str is not None else None

        if last_real_ts is not None:
            latest_ts = df_closed.index[-1]
            latest_ts_iso = latest_ts.isoformat()

            if latest_ts < last_real_ts:
                log_msg(
                    f"Data yfinance basi/mundur "
                    f"(closed={latest_ts_iso} < last={last_real_ts_str} | live={live_ts_iso}). "
                    "Skip tanpa menyentuh DB."
                )
                return

            if latest_ts == last_real_ts:
                log_msg(
                    f"Belum ada candle closed baru / pasar libur "
                    f"(closed={latest_ts_iso} == last={last_real_ts_str} | live={live_ts_iso}). Skip."
                )
                return

            new_rows = df_closed[df_closed.index > last_real_ts]
        else:
            new_rows = df_closed.tail(1)

        if new_rows.empty:
            log_msg("Tidak ada candle baru setelah filter timestamp. Skip.")
            return

        if len(new_rows) > 1:
            log_msg(
                f"Terdeteksi {len(new_rows)} candle baru sekaligus "
                f"({new_rows.index[0].isoformat()} s/d {new_rows.index[-1].isoformat()}). "
                "Memproses secara berurutan..."
            )

        recent_scaled_rows = [list(r) for r in state.get("recent_scaled_rows", [])]
        if QUEUE_PATH.exists():
            with open(QUEUE_PATH, "r") as f:
                queue_data = json.load(f)
        else:
            queue_data = []

        prev_ema = state.get("last_ema")
        prev_ts_check = last_real_ts
        alpha = 2.0 / (9.0 + 1.0)

        # Hanya buka 1 koneksi Neon DB jika benar-benar ada candle baru
        conn = get_db_conn()
        try:
            init_db(conn)

            for candle_ts, row in new_rows.iterrows():
                candle_ts_iso = candle_ts.isoformat()
                open_val = float(row["open"])
                high_val = float(row["high"])
                low_val = float(row["low"])
                close_val = float(row["close"])

                if prev_ts_check is not None and (candle_ts - prev_ts_check) > pd.Timedelta(hours=1):
                    log_msg(
                        f"INFO: Jeda waktu terdeteksi antara {prev_ts_check.isoformat()} dan {candle_ts_iso} "
                        "(normal saat akhir pekan/libur pasar)."
                    )

                if prev_ema is None:
                    ema_val = close_val
                else:
                    ema_val = alpha * close_val + (1.0 - alpha) * float(prev_ema)

                with conn:
                    with conn.cursor() as cur:
                        cur.execute(
                            """
                            INSERT INTO data_real (timestamp, open, high, low, close, ema)
                            VALUES (%s, %s, %s, %s, %s, %s)
                            ON CONFLICT (timestamp) DO NOTHING
                            """,
                            (candle_ts.to_pydatetime(), open_val, high_val, low_val, close_val, ema_val),
                        )
                log_msg(
                    f"Data baru disimpan ke data_real: {candle_ts_iso} | "
                    f"Close={close_val:.5f}, EMA={ema_val:.5f} (live={live_ts_iso})"
                )

                scaled_open = float(scaler_price.transform([[open_val]])[0, 0])
                scaled_high = float(scaler_price.transform([[high_val]])[0, 0])
                scaled_low = float(scaler_price.transform([[low_val]])[0, 0])
                scaled_close = float(scaler_price.transform([[close_val]])[0, 0])
                scaled_ema = float(scaler_price.transform([[ema_val]])[0, 0])

                new_scaled_feature_row = [scaled_open, scaled_high, scaled_low, scaled_close, scaled_ema]
                new_scaled_target = [scaled_high, scaled_low, scaled_close]

                recent_scaled_rows.append(new_scaled_feature_row)
                if len(recent_scaled_rows) > lag:
                    recent_scaled_rows = recent_scaled_rows[-lag:]

                if queue_data and "y" not in queue_data[-1]:
                    queue_data[-1]["y"] = new_scaled_target
                    queue_data[-1]["timestamp"] = candle_ts_iso

                if len(recent_scaled_rows) == lag:
                    queue_data.append(
                        {
                            "x": [list(r) for r in recent_scaled_rows],
                            "feature_timestamp": candle_ts_iso,
                            "predicted": False,
                        }
                    )

                atomic_write_json(QUEUE_PATH, queue_data)

                state["last_real_timestamp"] = candle_ts_iso
                state["last_ema"] = ema_val
                state["recent_scaled_rows"] = recent_scaled_rows
                atomic_write_json(STATE_PATH, state)

                prev_ema = ema_val
                prev_ts_check = candle_ts
        finally:
            conn.close()

        log_msg(f"Queue diperbarui (total item dalam antrian: {len(queue_data)}).")


if __name__ == "__main__":
    main()