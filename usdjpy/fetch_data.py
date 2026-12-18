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
import requests
from dotenv import load_dotenv

# ==============================================================================
# KONFIGURASI UTAMA (Samakan dengan Seed.ipynb & operate_model.py)
# ==============================================================================
PAIR = "usdjpy"
WINDOW = 40
THRESHOLD = 1.3

INITIAL_SLEEP_MIN = 4.0
INITIAL_SLEEP_MAX = 6.0
RETRY_SLEEP_SEC = 10.0
MAX_RETRIES = 4

BASE_DIR = Path(__file__).resolve().parent
load_dotenv(dotenv_path=BASE_DIR / ".env")

NEON_DB_URL = os.getenv("NEON_DB_URL")
TWELVEDATA_URL = "https://api.twelvedata.com/time_series"


def load_twelvedata_api_keys() -> list[tuple[str, str]]:
    candidates = [
        ("UTAMA", (os.getenv("TWELVEDATA_API_KEY") or "").strip()),
        ("CADANGAN", (os.getenv("TWELVEDATA_API_KEY_BACKUP") or "").strip()),
    ]
    keys: list[tuple[str, str]] = []
    seen: set[str] = set()
    for label, key in candidates:
        if key and key not in seen:
            keys.append((label, key))
            seen.add(key)
    return keys


TWELVEDATA_API_KEYS = load_twelvedata_api_keys()

PAIR_TICKER_MAP = {
    "eurusd": "EUR/USD",
    "usdjpy": "USD/JPY",
}
TD_SYMBOL = PAIR_TICKER_MAP.get(PAIR.lower(), f"{PAIR[:3].upper()}/{PAIR[3:].upper()}")

CONFIG_PATH = BASE_DIR / f"initial_model_{PAIR.lower()}_config.json"
SCALER_PATH = BASE_DIR / "Scaler" / "Minmax_scaler.pkl"
STATE_PATH = BASE_DIR / f"state_{PAIR.lower()}_{WINDOW}_{THRESHOLD}.json"
QUEUE_PATH = BASE_DIR / f"queue_{PAIR.lower()}.json"
LOCK_PATH = BASE_DIR / f".lock_{PAIR.lower()}_io.lock"


class TwelveDataRateLimitError(RuntimeError):
    pass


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


def log_msg(msg: str):
    now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    print(f"[{now_str}] [SKRIP-1] {msg}", flush=True)


def to_utc_timestamp(ts_val) -> pd.Timestamp:
    ts = pd.Timestamp(ts_val)
    return ts.tz_localize("UTC") if ts.tzinfo is None else ts.tz_convert("UTC")



def calc_outputsize(last_real_ts: pd.Timestamp | None, current_hour_utc: pd.Timestamp) -> int:
    if last_real_ts is None:
        return 24
    hours_since = max(0, int((current_hour_utc - last_real_ts).total_seconds() // 3600))
    return max(10, min(5000, hours_since + 5))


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
    symbol: str,
    api_keys: list[tuple[str, str]],
    last_real_ts: pd.Timestamp | None,
    max_retries: int = MAX_RETRIES,
) -> tuple[pd.DataFrame, pd.Timestamp | None, str]:
    if not api_keys:
        raise RuntimeError(
            "Tidak ada API key Twelve Data yang ditemukan di .env "
            "(isi TWELVEDATA_API_KEY dan/atau TWELVEDATA_API_KEY_BACKUP)."
        )

    last_err = None
    key_idx = 0
    attempt = 1

    while attempt <= max_retries:
        key_label, api_key = api_keys[key_idx]
        try:
            current_hour_utc = pd.Timestamp.now(tz="UTC").floor("h")
            outputsize = calc_outputsize(last_real_ts, current_hour_utc)

            resp = requests.get(
                TWELVEDATA_URL,
                params={
                    "symbol": symbol,
                    "interval": "1h",
                    "outputsize": outputsize,
                    "timezone": "UTC",
                    "order": "ASC",
                    "apikey": api_key,
                },
                timeout=15,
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
                raise ValueError("Respons Twelve Data bukan format JSON valid.")

            if payload.get("status") == "error" or "values" not in payload:
                code = payload.get("code")
                msg = str(payload.get("message", payload))
                if is_rate_limit_error(code, msg):
                    raise TwelveDataRateLimitError(f"code={code}: {msg}")
                raise RuntimeError(f"Twelve Data API error ({code}): {msg}")

            values = payload["values"]
            if not values:
                raise ValueError("Respons values kosong dari Twelve Data.")

            df = pd.DataFrame(values)
            required_cols = {"datetime", "open", "high", "low", "close"}
            if not required_cols.issubset(df.columns):
                raise ValueError(f"Kolom wajib tidak lengkap dari Twelve Data: {list(df.columns)}")

            df["datetime"] = pd.to_datetime(df["datetime"], utc=True)
            df = df.set_index("datetime").sort_index()
            df = df[~df.index.duplicated(keep="last")]
            df = df[["open", "high", "low", "close"]]

            for col in ["open", "high", "low", "close"]:
                df[col] = pd.to_numeric(df[col], errors="coerce")

            nan_mask = df.isna().any(axis=1)
            nan_timestamps = df.index[nan_mask]
            df = df[~nan_mask]

            live_df = df[df.index >= current_hour_utc]
            live_ts = live_df.index[-1] if not live_df.empty else None
            df_closed = df[df.index < current_hour_utc]

            if df_closed.empty:
                raise ValueError(
                    f"Belum ada candle closed valid (< {current_hour_utc.isoformat()}) dari Twelve Data."
                )

            nan_after_last = (
                nan_timestamps[
                    (nan_timestamps > last_real_ts) & (nan_timestamps < current_hour_utc)
                ]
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
                    attempt += 1
                    continue

            closed_last_ts = df_closed.index[-1]

            if last_real_ts is not None and closed_last_ts < last_real_ts:
                last_row = df_closed.iloc[-1]
                log_msg(
                    f"WARNING: Twelve Data mengembalikan data stale/mundur "
                    f"(closed={closed_last_ts.isoformat()} < last_saved={last_real_ts.isoformat()} | "
                    f"O={last_row['open']:.5f}, H={last_row['high']:.5f}, "
                    f"L={last_row['low']:.5f}, C={last_row['close']:.5f}) "
                    f"pada percobaan {attempt}/{max_retries}."
                )
                if attempt < max_retries:
                    time.sleep(RETRY_SLEEP_SEC)
                    attempt += 1
                    continue

            if last_real_ts is not None and df_closed.index[0] > last_real_ts:
                log_msg(
                    f"WARNING: Candle tertua dari Twelve Data ({df_closed.index[0].isoformat()}) "
                    f"lebih baru dari last_saved ({last_real_ts.isoformat()}). "
                    "Kemungkinan jeda downtime melebihi outputsize=5000."
                )

            return df_closed, live_ts, key_label

        except TwelveDataRateLimitError as exc:
            last_err = exc
            log_msg(f"WARNING: API key Twelve Data {key_label} mengalami limit: {exc}")
            if key_idx + 1 < len(api_keys):
                key_idx += 1
                next_label = api_keys[key_idx][0]
                log_msg(f"Beralih ke API key Twelve Data {next_label} dan mencoba ulang segera...")
                continue

            log_msg(
                f"Semua API key Twelve Data sudah dicoba pada percobaan {attempt}/{max_retries}."
            )
            if attempt < max_retries:
                time.sleep(RETRY_SLEEP_SEC)
            attempt += 1

        except Exception as exc:
            last_err = exc
            log_msg(
                f"Percobaan {attempt}/{max_retries} gagal mengambil Twelve Data "
                f"(key {key_label}): {exc}"
            )
            if attempt < max_retries:
                time.sleep(RETRY_SLEEP_SEC)
            attempt += 1

    raise RuntimeError(f"Gagal mengambil data Twelve Data setelah {max_retries} percobaan: {last_err}")


def atomic_write_json(path: Path, payload):
    tmp_path = path.with_suffix(".tmp")
    with open(tmp_path, "w") as f:
        json.dump(payload, f)
    os.replace(tmp_path, path)


def main():
    if not NEON_DB_URL:
        log_msg("ERROR: Variabel NEON_DB_URL belum diatur di dalam file .env.")
        sys.exit(1)

    if not TWELVEDATA_API_KEYS:
        log_msg(
            "ERROR: Variabel TWELVEDATA_API_KEY (atau TWELVEDATA_API_KEY_BACKUP) "
            "belum diatur di dalam file .env."
        )
        sys.exit(1)

    initial_sleep = random.uniform(INITIAL_SLEEP_MIN, INITIAL_SLEEP_MAX)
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

    with open(STATE_PATH, "r") as f:
        state_hint = json.load(f)
    last_ts_hint = (
        to_utc_timestamp(state_hint["last_real_timestamp"])
        if state_hint.get("last_real_timestamp") is not None
        else None
    )

    df_closed, live_ts, used_key_label = fetch_closed_candles_df(
        TD_SYMBOL,
        api_keys=TWELVEDATA_API_KEYS,
        last_real_ts=last_ts_hint,
        max_retries=MAX_RETRIES,
    )
    live_ts_iso = live_ts.isoformat() if live_ts is not None else "belum ada"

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
                    f"Data Twelve Data basi/mundur "
                    f"(closed={latest_ts_iso} < last={last_real_ts_str} | "
                    f"key={used_key_label} | live={live_ts_iso}). "
                    "Skip tanpa menyentuh DB."
                )
                return

            if latest_ts == last_real_ts:
                log_msg(
                    f"Belum ada perubahan data / candle closed baru (market tutup atau belum rilis) "
                    f"(closed={latest_ts_iso} == last={last_real_ts_str} | "
                    f"key={used_key_label} | live={live_ts_iso}). Skip."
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
                    # [BERUBAH] Log informasi murni tanpa asumsi akhir pekan/libur
                    log_msg(
                        f"INFO: Jeda waktu terdeteksi antara {prev_ts_check.isoformat()} dan {candle_ts_iso}."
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
                    f"Close={close_val:.5f}, EMA={ema_val:.5f} "
                    f"(key={used_key_label}, live={live_ts_iso})"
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