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
from contextlib import closing
from datetime import datetime, timedelta, timezone
from pathlib import Path

import dukascopy_python as duka
import pandas as pd
import psycopg2
from dotenv import load_dotenv
from dukascopy_python.instruments import I_EUR_USD, I_USD_JPY

# ==============================================================================
# KONFIGURASI UTAMA (Samakan dengan seed-eurusd.ipynb & operate_model.py)
# ==============================================================================
PAIR = "eurusd"
WINDOW = 120
THRESHOLD = 1.1
N_FEATURES = 4  # open, high, low, close (tanpa EMA)

INITIAL_SLEEP_MIN = 4.0
INITIAL_SLEEP_MAX = 6.0
RETRY_SLEEP_SEC = 10.0
MAX_RETRIES = 4

DEFAULT_LOOKBACK_DAYS = 3      # Minimal 3 hari agar mencakup penutupan Jumat
LOOKBACK_BUFFER_HOURS = 6      # Buffer saat menyambung dari last_real_ts
MAX_CHUNK_DAYS = 30            # Pecah request jika downtime > 30 hari
CHUNK_SLEEP_SEC = 1.5

BASE_DIR = Path(__file__).resolve().parent
load_dotenv(dotenv_path=BASE_DIR / ".env")

NEON_DB_URL = os.getenv("NEON_DB_URL")

PAIR_INSTRUMENT_MAP = {
    "eurusd": I_EUR_USD,
    "usdjpy": I_USD_JPY,
}
if PAIR.lower() not in PAIR_INSTRUMENT_MAP:
    raise ValueError(
        f"PAIR '{PAIR}' belum didukung. Pilihan tersedia: {list(PAIR_INSTRUMENT_MAP.keys())}"
    )
DUKA_INSTRUMENT = PAIR_INSTRUMENT_MAP[PAIR.lower()]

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
        close DOUBLE PRECISION NOT NULL
    );
    ALTER TABLE data_real DROP COLUMN IF EXISTS ema;
    """
    with conn:
        with conn.cursor() as cur:
            cur.execute(ddl)


def normalize_dukascopy_df(candles) -> pd.DataFrame:
    df = duka.to_dataframe(candles)
    if df is None or df.empty:
        return pd.DataFrame(columns=["open", "high", "low", "close"])

    df = df.copy()
    df.columns = [str(c).strip().lower() for c in df.columns]

    if not isinstance(df.index, pd.DatetimeIndex):
        for ts_col in ("timestamp", "datetime", "time", "date"):
            if ts_col in df.columns:
                df = df.set_index(ts_col)
                break

    required_cols = {"open", "high", "low", "close"}
    if not required_cols.issubset(df.columns):
        raise ValueError(f"Kolom wajib tidak lengkap dari Dukascopy: {list(df.columns)}")

    df.index = pd.to_datetime(df.index, utc=True)
    df = df.sort_index()
    df = df[~df.index.duplicated(keep="last")]
    df = df[["open", "high", "low", "close"]]

    for col in ["open", "high", "low", "close"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    return df


def fetch_dukascopy_range(instrument, start_dt: datetime, end_dt: datetime) -> pd.DataFrame:
    chunks: list[pd.DataFrame] = []
    chunk_start = start_dt

    while chunk_start < end_dt:
        chunk_end = min(chunk_start + timedelta(days=MAX_CHUNK_DAYS), end_dt)
        candles = duka.fetch_candles(
            instrument=instrument,
            interval=1,
            time_unit=duka.TimeUnit.HOUR,
            offer_side=duka.OfferSide.BID,
            start=chunk_start,
            end=chunk_end,
        )
        df_chunk = normalize_dukascopy_df(candles)
        if not df_chunk.empty:
            chunks.append(df_chunk)

        chunk_start = chunk_end
        if chunk_start < end_dt:
            time.sleep(CHUNK_SLEEP_SEC)

    if not chunks:
        return pd.DataFrame(columns=["open", "high", "low", "close"])

    df_all = pd.concat(chunks).sort_index()
    df_all = df_all[~df_all.index.duplicated(keep="last")]
    return df_all


def fetch_closed_candles_df(
    instrument,
    last_real_ts: pd.Timestamp | None,
    max_retries: int = MAX_RETRIES,
) -> pd.DataFrame:
    last_err = None

    for attempt in range(1, max_retries + 1):
        try:
            end_dt = datetime.now(timezone.utc)
            default_start = end_dt - timedelta(days=DEFAULT_LOOKBACK_DAYS)

            if last_real_ts is not None:
                resume_start = (last_real_ts - pd.Timedelta(hours=LOOKBACK_BUFFER_HOURS)).to_pydatetime()
                start_dt = min(default_start, resume_start)
            else:
                start_dt = default_start

            df = fetch_dukascopy_range(instrument, start_dt, end_dt)
            if df.empty:
                raise ValueError("Data kosong dari Dukascopy.")

            nan_mask = df.isna().any(axis=1)
            nan_timestamps = df.index[nan_mask]
            # Data paling akhir Dukascopy sudah berstatus closed, jadi langsung dipakai seluruhnya
            df_closed = df[~nan_mask]

            if df_closed.empty:
                raise ValueError("Seluruh baris dari Dukascopy bernilai NaN.")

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
                    time.sleep(RETRY_SLEEP_SEC)
                    continue

            closed_last_ts = df_closed.index[-1]

            if last_real_ts is not None and closed_last_ts < last_real_ts:
                last_row = df_closed.iloc[-1]
                log_msg(
                    f"WARNING: Dukascopy mengembalikan data stale/mundur "
                    f"(closed={closed_last_ts.isoformat()} < last_saved={last_real_ts.isoformat()} | "
                    f"O={last_row['open']:.5f}, H={last_row['high']:.5f}, "
                    f"L={last_row['low']:.5f}, C={last_row['close']:.5f}) "
                    f"pada percobaan {attempt}/{max_retries}."
                )
                if attempt < max_retries:
                    time.sleep(RETRY_SLEEP_SEC)
                    continue

            if last_real_ts is not None and df_closed.index[0] > last_real_ts:
                log_msg(
                    f"WARNING: Candle tertua dari Dukascopy ({df_closed.index[0].isoformat()}) "
                    f"lebih baru dari last_saved ({last_real_ts.isoformat()}). "
                    "Kemungkinan terjadi gap data atau periode libur panjang."
                )

            return df_closed

        except Exception as exc:
            last_err = exc
            log_msg(
                f"Percobaan {attempt}/{max_retries} gagal mengambil data Dukascopy: {exc}"
            )
            if attempt < max_retries:
                time.sleep(RETRY_SLEEP_SEC)

    raise RuntimeError(f"Gagal mengambil data Dukascopy setelah {max_retries} percobaan: {last_err}")


def atomic_write_json(path: Path, payload):
    tmp_path = path.with_suffix(".tmp")
    with open(tmp_path, "w") as f:
        json.dump(payload, f)
    os.replace(tmp_path, path)


def main():
    if not NEON_DB_URL:
        log_msg("ERROR: Variabel NEON_DB_URL belum diatur di dalam file .env.")
        sys.exit(1)

    initial_sleep = random.uniform(INITIAL_SLEEP_MIN, INITIAL_SLEEP_MAX)
    log_msg(f"Menunggu random sleep {initial_sleep:.2f} detik...")
    time.sleep(initial_sleep)

    if not STATE_PATH.exists():
        log_msg(f"ERROR: File state {STATE_PATH.name} tidak ditemukan. Jalankan seed-eurusd.ipynb terlebih dahulu.")
        sys.exit(1)

    with open(CONFIG_PATH, "r") as f:
        init_config = json.load(f)
    lag = int(init_config["lag"])

    with open(SCALER_PATH, "rb") as f:
        scaler_price = pickle.load(f)

    with open(STATE_PATH, "r") as f:
        state_hint = json.load(f)
    last_ts_hint = (
        to_utc_timestamp(state_hint["last_real_timestamp"])
        if state_hint.get("last_real_timestamp") is not None
        else None
    )

    df_closed = fetch_closed_candles_df(
        DUKA_INSTRUMENT,
        last_real_ts=last_ts_hint,
        max_retries=MAX_RETRIES,
    )

    with open(LOCK_PATH, "w") as lock_file:
        fcntl.flock(lock_file, fcntl.LOCK_EX)

        with open(STATE_PATH, "r") as f:
            state = json.load(f)

        recent_scaled_rows = [list(r) for r in state.get("recent_scaled_rows", [])]
        if any(len(r) != N_FEATURES for r in recent_scaled_rows):
            log_msg(
                f"ERROR: Jumlah fitur pada recent_scaled_rows tidak sama dengan {N_FEATURES} "
                "(kemungkinan state lama masih menyertakan EMA). Jalankan ulang seed-eurusd.ipynb."
            )
            sys.exit(1)

        last_real_ts_str = state.get("last_real_timestamp")
        last_real_ts = to_utc_timestamp(last_real_ts_str) if last_real_ts_str is not None else None

        if last_real_ts is not None:
            latest_ts = df_closed.index[-1]
            latest_ts_iso = latest_ts.isoformat()

            if latest_ts < last_real_ts:
                log_msg(
                    f"Data Dukascopy basi/mundur "
                    f"(closed={latest_ts_iso} < last={last_real_ts_str}). "
                    "Skip tanpa menyentuh DB."
                )
                return

            if latest_ts == last_real_ts:
                log_msg(
                    f"Belum ada perubahan data / candle closed baru (market tutup atau belum rilis) "
                    f"(closed={latest_ts_iso} == last={last_real_ts_str}). Skip."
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

        if QUEUE_PATH.exists():
            with open(QUEUE_PATH, "r") as f:
                queue_data = json.load(f)
        else:
            queue_data = []

        prev_ts_check = last_real_ts

        with closing(get_db_conn()) as conn:
            init_db(conn)

            for candle_ts, row in new_rows.iterrows():
                candle_ts_iso = candle_ts.isoformat()
                open_val = float(row["open"])
                high_val = float(row["high"])
                low_val = float(row["low"])
                close_val = float(row["close"])

                if prev_ts_check is not None and (candle_ts - prev_ts_check) > pd.Timedelta(hours=1):
                    log_msg(
                        f"INFO: Jeda waktu terdeteksi antara {prev_ts_check.isoformat()} dan {candle_ts_iso}."
                    )

                with conn:
                    with conn.cursor() as cur:
                        cur.execute(
                            """
                            INSERT INTO data_real (timestamp, open, high, low, close)
                            VALUES (%s, %s, %s, %s, %s)
                            ON CONFLICT (timestamp) DO NOTHING
                            """,
                            (candle_ts.to_pydatetime(), open_val, high_val, low_val, close_val),
                        )
                log_msg(
                    f"Data baru disimpan ke data_real: {candle_ts_iso} | "
                    f"O={open_val:.5f}, H={high_val:.5f}, L={low_val:.5f}, C={close_val:.5f}"
                )

                scaled_open = float(scaler_price.transform([[open_val]])[0, 0])
                scaled_high = float(scaler_price.transform([[high_val]])[0, 0])
                scaled_low = float(scaler_price.transform([[low_val]])[0, 0])
                scaled_close = float(scaler_price.transform([[close_val]])[0, 0])

                new_scaled_feature_row = [scaled_open, scaled_high, scaled_low, scaled_close]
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
                state["recent_scaled_rows"] = recent_scaled_rows
                state.pop("last_ema", None)
                atomic_write_json(STATE_PATH, state)

                prev_ts_check = candle_ts

        log_msg(f"Queue diperbarui (total item dalam antrian: {len(queue_data)}).")


if __name__ == "__main__":
    main()
