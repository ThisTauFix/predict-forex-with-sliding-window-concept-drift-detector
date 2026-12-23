#!/usr/bin/env python3
import fcntl
import gc
import json
import os
import pickle
import sys
import warnings
from contextlib import closing
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import psycopg2
from dotenv import load_dotenv

import optuna
import optunahub
import tensorflow as tf
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping
from sklearn.metrics import root_mean_squared_error

warnings.filterwarnings("ignore")
optuna.logging.set_verbosity(optuna.logging.WARNING)

# ==============================================================================
# KONFIGURASI UTAMA (Samakan dengan seed-eurusd.ipynb & fetch_data.py)
# ==============================================================================
PAIR = "eurusd"
WINDOW = 120
THRESHOLD = 1.1
N_FEATURES = 4  # open, high, low, close (tanpa EMA)
N_TARGETS = 3   # target_high, target_low, target_close

BASE_DIR = Path(__file__).resolve().parent
load_dotenv(dotenv_path=BASE_DIR / ".env")

NEON_DB_URL = os.getenv("NEON_DB_URL")

CONFIG_PATH = BASE_DIR / f"initial_model_{PAIR.lower()}_config.json"
SCALER_PATH = BASE_DIR / "Scaler" / "Minmax_scaler.pkl"
STATE_PATH = BASE_DIR / f"state_{PAIR.lower()}_{WINDOW}_{THRESHOLD}.json"
QUEUE_PATH = BASE_DIR / f"queue_{PAIR.lower()}.json"

WORKER_LOCK_PATH = BASE_DIR / f".lock_{PAIR.lower()}_worker.lock"
IO_LOCK_PATH = BASE_DIR / f".lock_{PAIR.lower()}_io.lock"


def log_msg(msg: str):
    now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    print(f"[{now_str}] [SKRIP-2] {msg}", flush=True)


def get_db_conn():
    if not NEON_DB_URL:
        raise RuntimeError("NEON_DB_URL tidak ditemukan di file .env.")
    return psycopg2.connect(NEON_DB_URL)


def init_db():
    ddl = """
    CREATE TABLE IF NOT EXISTS data_predict (
        timestamp TIMESTAMPTZ PRIMARY KEY,
        high DOUBLE PRECISION NOT NULL,
        low DOUBLE PRECISION NOT NULL,
        close DOUBLE PRECISION NOT NULL,
        high_scaled DOUBLE PRECISION NOT NULL,
        low_scaled DOUBLE PRECISION NOT NULL,
        close_scaled DOUBLE PRECISION NOT NULL
    );

    CREATE TABLE IF NOT EXISTS rmse_sw (
        timestamp TIMESTAMPTZ PRIMARY KEY,
        rmse_sw DOUBLE PRECISION NOT NULL
    );

    CREATE TABLE IF NOT EXISTS log (
        id SERIAL PRIMARY KEY,
        timestamp TIMESTAMPTZ NOT NULL,
        action VARCHAR(50) NOT NULL,
        previous_model VARCHAR(100),
        new_model VARCHAR(100),
        rmse_window DOUBLE PRECISION,
        lr DOUBLE PRECISION,
        epochs INTEGER,
        batch_size INTEGER,
        detail JSONB
    );
    """
    with closing(get_db_conn()) as conn:
        with conn.cursor() as cur:
            cur.execute(ddl)
        conn.commit()


def atomic_write_json(path: Path, payload):
    tmp_path = path.with_suffix(".tmp")
    with open(tmp_path, "w") as f:
        json.dump(payload, f)
    os.replace(tmp_path, path)


def inverse_transform_hlc(scaler, y_scaled: np.ndarray) -> np.ndarray:
    """Mengembalikan nilai scaled (N, 3) ke skala asli menggunakan scaler 1-kolom (open)."""
    return scaler.inverse_transform(y_scaled.reshape(-1, 1)).reshape(y_scaled.shape)


def create_xy(X_data, y_data, lag: int):
    X_data = np.asarray(X_data, dtype=np.float32)
    y_data = np.asarray(y_data, dtype=np.float32)

    if len(X_data) < lag:
        return (
            np.empty((0, lag, X_data.shape[1]), dtype=np.float32),
            np.empty((0, y_data.shape[1]), dtype=np.float32),
        )

    X = []
    y = []

    # +1 agar baris terakhir (sampel terbaru / pemicu drift) ikut masuk
    for i in range(lag, len(X_data) + 1):
        X.append(X_data[i - lag:i])
        y.append(y_data[i - 1])

    return np.array(X, dtype=np.float32), np.array(y, dtype=np.float32)


def insert_prediction_to_db(ts_dt, y_pred_unscaled: np.ndarray, y_pred_scaled: np.ndarray):
    with closing(get_db_conn()) as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                INSERT INTO data_predict (
                    timestamp, high, low, close, high_scaled, low_scaled, close_scaled
                )
                VALUES (%s, %s, %s, %s, %s, %s, %s)
                ON CONFLICT (timestamp) DO UPDATE SET
                    high = EXCLUDED.high,
                    low = EXCLUDED.low,
                    close = EXCLUDED.close,
                    high_scaled = EXCLUDED.high_scaled,
                    low_scaled = EXCLUDED.low_scaled,
                    close_scaled = EXCLUDED.close_scaled
                """,
                (
                    ts_dt,
                    float(y_pred_unscaled[0, 0]),
                    float(y_pred_unscaled[0, 1]),
                    float(y_pred_unscaled[0, 2]),
                    float(y_pred_scaled[0, 0]),
                    float(y_pred_scaled[0, 1]),
                    float(y_pred_scaled[0, 2]),
                ),
            )
        conn.commit()


def read_queue_snapshot():
    with open(IO_LOCK_PATH, "w") as lock_file:
        fcntl.flock(lock_file, fcntl.LOCK_EX)
        if not QUEUE_PATH.exists():
            return []
        with open(QUEUE_PATH, "r") as f:
            return json.load(f)


def mark_item_predicted(feature_timestamp: str, y_pred_scaled_list: list):
    """Menandai item X terakhir sudah diprediksi tanpa menghapusnya dari queue (masih menunggu Y)."""
    with open(IO_LOCK_PATH, "w") as lock_file:
        fcntl.flock(lock_file, fcntl.LOCK_EX)
        if not QUEUE_PATH.exists():
            return
        with open(QUEUE_PATH, "r") as f:
            queue_data = json.load(f)

        for item in queue_data:
            if item.get("feature_timestamp") == feature_timestamp:
                item["y_pred_scaled"] = y_pred_scaled_list
                item["predicted"] = True
                break

        atomic_write_json(QUEUE_PATH, queue_data)


def remove_one_item_from_queue(feature_timestamp: str):
    """Menghapus 1 baris data yang baru saja selesai dievaluasi dari file JSON antrian."""
    with open(IO_LOCK_PATH, "w") as lock_file:
        fcntl.flock(lock_file, fcntl.LOCK_EX)
        if not QUEUE_PATH.exists():
            return
        with open(QUEUE_PATH, "r") as f:
            queue_data = json.load(f)

        updated_queue = []
        removed = False
        for item in queue_data:
            if not removed and item.get("feature_timestamp") == feature_timestamp and "y" in item:
                removed = True
                continue
            updated_queue.append(item)

        atomic_write_json(QUEUE_PATH, updated_queue)


def save_state_safely(state_updates: dict):
    with open(IO_LOCK_PATH, "w") as lock_file:
        fcntl.flock(lock_file, fcntl.LOCK_EX)
        with open(STATE_PATH, "r") as f:
            current_state = json.load(f)
        current_state.update(state_updates)
        current_state.pop("last_ema", None)
        atomic_write_json(STATE_PATH, current_state)


def model_versioning(model_list_rel, X_window, y_window, initial_rmse, current_model_name):
    best_model_rel = None
    best_rmse = initial_rmse

    for rel_path in model_list_rel:
        candidate_path = BASE_DIR / rel_path
        if not candidate_path.exists():
            continue
        candidate_model = tf.keras.models.load_model(candidate_path)
        if candidate_model.name != current_model_name:
            pred = np.asarray(candidate_model.predict_on_batch(X_window), dtype=np.float32)
            cand_rmse = float(root_mean_squared_error(y_window, pred))
            if cand_rmse < best_rmse:
                best_rmse = cand_rmse
                best_model_rel = rel_path
        del candidate_model
        tf.keras.backend.clear_session()

    gc.collect()
    return best_model_rel, best_rmse


class UpdateModel:
    def __init__(self, X, y):
        self.X = X
        self.y = y

    def weight(self, lr, epochs, batch_size, base_model, mode="train", val_split=0.0):
        new_model = tf.keras.models.clone_model(base_model)
        new_model.set_weights(base_model.get_weights())
        new_model.compile(
            optimizer=Adam(learning_rate=lr, clipnorm=0.5),
            loss="mse",
        )

        earlystop = EarlyStopping(
            monitor="loss",
            patience=30,
            mode="min",
            restore_best_weights=True,
            verbose=0,
        )

        history = new_model.fit(
            self.X,
            self.y,
            validation_split=val_split,
            shuffle=False,
            batch_size=batch_size,
            epochs=epochs,
            callbacks=[earlystop] if mode == "train" else [],
            verbose=0,
        )
        return new_model, history.history


def finetuning_model(base_model, X_data, y_data, model_num, limit_lr, limit_epochs, sampler_pso):
    def objective(trial):
        lr = trial.suggest_float("learning_rate", 0.0001, limit_lr)
        ep = trial.suggest_int("epochs", 25, limit_epochs)
        bs = trial.suggest_int("batch_size", 8, 16)
        cand_model, hist = UpdateModel(X_data, y_data).weight(
            lr, ep, bs, base_model, mode="tuning", val_split=0.3
        )
        val_rmse = float(hist["val_loss"][-1] ** 0.5)
        del cand_model, hist
        tf.keras.backend.clear_session()
        return val_rmse

    study = optuna.create_study(direction="minimize", sampler=sampler_pso)
    study.optimize(objective, n_trials=20, show_progress_bar=False)

    ft_lr = float(study.best_trial.params["learning_rate"])
    ft_epochs = int(study.best_trial.params["epochs"])
    ft_batch_size = int(study.best_trial.params["batch_size"])

    new_model, history = UpdateModel(X_data, y_data).weight(
        ft_lr, ft_epochs, ft_batch_size, base_model, mode="train", val_split=0.0
    )
    new_model.name = f"model_{model_num}"
    rel_save_path = f"Models/{model_num}.keras"
    new_model.save(BASE_DIR / rel_save_path)

    del study, history
    gc.collect()
    return new_model, rel_save_path, ft_lr, ft_epochs, ft_batch_size


def main():
    if not NEON_DB_URL:
        log_msg("ERROR: Variabel NEON_DB_URL belum diatur di dalam file .env.")
        sys.exit(1)

    worker_lock = open(WORKER_LOCK_PATH, "w")
    try:
        fcntl.flock(worker_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        log_msg("Proses operate_model.py lain masih berjalan (flock aktif). Keluar.")
        sys.exit(0)

    try:
        if not STATE_PATH.exists():
            log_msg(f"ERROR: File state {STATE_PATH.name} tidak ditemukan.")
            sys.exit(1)

        initial_snapshot = read_queue_snapshot()
        has_work = any(
            ("x" in it and "y" in it) or ("x" in it and "y" not in it and not it.get("predicted", False))
            for it in initial_snapshot
        )
        if not has_work:
            log_msg("Antrian JSON kosong / tidak ada data baru untuk diproses (pasar libur). Skip.")
            return

        init_db()

        with open(CONFIG_PATH, "r") as f:
            init_config = json.load(f)
        lag = int(init_config["lag"])
        initial_rmse = float(init_config["initial_rmse"])
        limit_lr = float(init_config["learning_rate"])
        limit_epochs = int(init_config["epochs"])
        rmse_threshold = THRESHOLD * initial_rmse

        with open(SCALER_PATH, "rb") as f:
            scaler_price = pickle.load(f)

        with open(STATE_PATH, "r") as f:
            state = json.load(f)

        active_model_rel = state["active_model_path"]
        next_model_number = int(state["next_model_number"])
        model_list = list(state["model_list"])

        error_window = np.array(state.get("error_window", []), dtype=np.float32)
        if error_window.size == 0:
            error_window = np.empty((0, N_TARGETS), dtype=np.float32)
        elif error_window.ndim != 2 or error_window.shape[1] != N_TARGETS:
            raise ValueError(
                f"Shape error_window tidak sesuai ({error_window.shape}). "
                f"Diharapkan 2D (*, {N_TARGETS}). Jalankan ulang seed-eurusd.ipynb."
            )

        data_x_window = np.array(state.get("data_x_window", []), dtype=np.float32)
        if data_x_window.size == 0:
            data_x_window = np.empty((0, N_FEATURES), dtype=np.float32)
        elif data_x_window.ndim != 2 or data_x_window.shape[1] != N_FEATURES:
            raise ValueError(
                f"Shape data_x_window tidak sesuai ({data_x_window.shape}). "
                f"Diharapkan 2D (*, {N_FEATURES}) tanpa EMA. Jalankan ulang seed-eurusd.ipynb."
            )

        data_y_window = np.array(state.get("data_y_window", []), dtype=np.float32)
        if data_y_window.size == 0:
            data_y_window = np.empty((0, N_TARGETS), dtype=np.float32)
        elif data_y_window.ndim != 2 or data_y_window.shape[1] != N_TARGETS:
            raise ValueError(
                f"Shape data_y_window tidak sesuai ({data_y_window.shape}). "
                f"Diharapkan 2D (*, {N_TARGETS}). Jalankan ulang seed-eurusd.ipynb."
            )

        model = tf.keras.models.load_model(BASE_DIR / active_model_rel)
        if not model.name:
            model.name = state.get("active_model_name", f"model_{Path(active_model_rel).stem}")

        expected_shape = (None, lag, N_FEATURES)
        if tuple(model.input_shape) != expected_shape:
            raise ValueError(
                f"Input shape model aktif {model.input_shape} tidak sesuai dengan konfigurasi "
                f"tanpa EMA {expected_shape}. Pastikan model terbaru sudah disalin ke Models/."
            )

        pso_module = None
        pso_sampler = None

        while True:
            snapshot = read_queue_snapshot()
            ready_to_eval = [it for it in snapshot if "x" in it and "y" in it]
            unpredicted_tail = [
                it for it in snapshot if "x" in it and "y" not in it and not it.get("predicted", False)
            ]

            if not ready_to_eval and not unpredicted_tail:
                log_msg("Seluruh antrian siap dan prediksi data X terakhir telah selesai diproses.")
                break

            # 1. Evaluasi item yang sudah memiliki pasangan X dan Y (sliding window, versioning, fine-tuning)
            for item in ready_to_eval:
                x_seq = np.array([item["x"]], dtype=np.float32)   # (1, lag, 4)
                if x_seq.ndim != 3 or x_seq.shape[1] != lag or x_seq.shape[2] != N_FEATURES:
                    raise ValueError(
                        f"Shape input x pada queue ({x_seq.shape}) tidak sesuai "
                        f"dengan (1, {lag}, {N_FEATURES})."
                    )
                # Sampel mentah terbaru (tanpa lookback) yang sejajar dengan target y_i
                x_raw_i = x_seq[0, -1:, :]                        # (1, 4)
                y_i = np.array([item["y"]], dtype=np.float32)     # (1, 3)

                feat_ts_str = item["feature_timestamp"]
                feat_ts_dt = pd.Timestamp(feat_ts_str).to_pydatetime()
                targ_ts_str = item["timestamp"]
                targ_ts_dt = pd.Timestamp(targ_ts_str).to_pydatetime()

                if item.get("predicted") and "y_pred_scaled" in item:
                    y_pred_scaled = np.array([item["y_pred_scaled"]], dtype=np.float32)
                else:
                    y_pred_scaled = np.asarray(model.predict_on_batch(x_seq), dtype=np.float32)
                    y_pred_unscaled = inverse_transform_hlc(scaler_price, y_pred_scaled)
                    insert_prediction_to_db(feat_ts_dt, y_pred_unscaled, y_pred_scaled)

                sq_err = (y_i - y_pred_scaled) ** 2
                error_window = np.concatenate([error_window, sq_err], axis=0)
                if len(error_window) > WINDOW:
                    error_window = error_window[-WINDOW:]

                # Simpan sampel mentah (2D) ke buffer adaptasi, jaga maksimal = WINDOW terbaru
                data_x_window = np.concatenate([data_x_window, x_raw_i], axis=0)
                data_y_window = np.concatenate([data_y_window, y_i], axis=0)
                if len(data_x_window) > WINDOW:
                    data_x_window = data_x_window[-WINDOW:]
                    data_y_window = data_y_window[-WINDOW:]

                if len(error_window) == WINDOW:
                    rmse_window = float(np.sqrt(np.mean(error_window)))
                    log_msg(
                        f"[{targ_ts_str}] RMSE SW = {rmse_window:.6f} (Threshold = {rmse_threshold:.6f}) | "
                        f"error window = {len(error_window)} | raw data = {len(data_x_window)}"
                    )

                    with closing(get_db_conn()) as conn:
                        with conn.cursor() as cur:
                            cur.execute(
                                """
                                INSERT INTO rmse_sw (timestamp, rmse_sw)
                                VALUES (%s, %s)
                                ON CONFLICT (timestamp) DO UPDATE SET
                                    rmse_sw = EXCLUDED.rmse_sw
                                """,
                                (targ_ts_dt, rmse_window),
                            )
                        conn.commit()

                    if rmse_window > rmse_threshold and len(data_x_window) >= WINDOW:
                        # Bentuk lookback dari data_x_window & data_y_window sebelum versioning/fine-tuning
                        X_ft, y_ft = create_xy(data_x_window, data_y_window, lag)
                        if len(X_ft) == 0:
                            log_msg(
                                f"[{targ_ts_str}] Skip adaptasi: raw data ({len(data_x_window)}) "
                                f"kurang dari lag ({lag})."
                            )
                        else:
                            prev_model_name = model.name
                            best_rel, _ = model_versioning(
                                model_list, X_ft, y_ft, initial_rmse, prev_model_name
                            )

                            if best_rel is None:
                                log_msg(
                                    f"[{targ_ts_str}] Concept drift terdeteksi! Fine tuning dari "
                                    f"{prev_model_name} ke model_{next_model_number} "
                                    f"(raw={len(data_x_window)}, seq={len(X_ft)})..."
                                )
                                if pso_sampler is None:
                                    pso_module = optunahub.load_module("samplers/pso")
                                    pso_sampler = pso_module.PSOSampler(
                                        n_particles=20,
                                        inertia=0.8,
                                        cognitive=1.5,
                                        social=1.5,
                                        seed=67,
                                    )

                                model, new_rel, ft_lr, ft_epochs, ft_bs = finetuning_model(
                                    model,
                                    X_ft,
                                    y_ft,
                                    next_model_number,
                                    limit_lr,
                                    limit_epochs,
                                    pso_sampler,
                                )
                                active_model_rel = new_rel
                                model_list.append(new_rel)

                                detail_obj = {
                                    "action": "model_finetuning",
                                    "previous_model": prev_model_name,
                                    "new_model": model.name,
                                    "rmse_window": rmse_window,
                                    "lr": ft_lr,
                                    "epochs": ft_epochs,
                                    "batch_size": ft_bs,
                                    "raw_data_size": int(len(data_x_window)),
                                    "seq_data_size": int(len(X_ft)),
                                }
                                with closing(get_db_conn()) as conn:
                                    with conn.cursor() as cur:
                                        cur.execute(
                                            """
                                            INSERT INTO log (
                                                timestamp, action, previous_model, new_model,
                                                rmse_window, lr, epochs, batch_size, detail
                                            )
                                            VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s::jsonb)
                                            """,
                                            (
                                                targ_ts_dt,
                                                "model_finetuning",
                                                prev_model_name,
                                                model.name,
                                                rmse_window,
                                                ft_lr,
                                                ft_epochs,
                                                ft_bs,
                                                json.dumps(detail_obj),
                                            ),
                                        )
                                    conn.commit()

                                next_model_number += 1
                            else:
                                log_msg(
                                    f"[{targ_ts_str}] Concept drift terdeteksi! Model versioning dari "
                                    f"{prev_model_name} ke {best_rel} "
                                    f"(raw={len(data_x_window)}, seq={len(X_ft)})."
                                )
                                model = tf.keras.models.load_model(BASE_DIR / best_rel)
                                active_model_rel = best_rel

                                detail_obj = {
                                    "action": "model_versioning",
                                    "previous_model": prev_model_name,
                                    "new_model": model.name,
                                    "rmse_window": rmse_window,
                                    "change_to": best_rel,
                                    "raw_data_size": int(len(data_x_window)),
                                    "seq_data_size": int(len(X_ft)),
                                }
                                with closing(get_db_conn()) as conn:
                                    with conn.cursor() as cur:
                                        cur.execute(
                                            """
                                            INSERT INTO log (
                                                timestamp, action, previous_model, new_model,
                                                rmse_window, detail
                                            )
                                            VALUES (%s, %s, %s, %s, %s, %s::jsonb)
                                            """,
                                            (
                                                targ_ts_dt,
                                                "model_versioning",
                                                prev_model_name,
                                                model.name,
                                                rmse_window,
                                                json.dumps(detail_obj),
                                            ),
                                        )
                                    conn.commit()

                            # Reset buffer data adaptasi (error_window & recent_scaled_rows TIDAK di-reset)
                            data_x_window = np.empty((0, N_FEATURES), dtype=np.float32)
                            data_y_window = np.empty((0, N_TARGETS), dtype=np.float32)

                save_state_safely(
                    {
                        "active_model_path": active_model_rel,
                        "active_model_name": model.name,
                        "next_model_number": next_model_number,
                        "model_list": model_list,
                        "error_window": error_window.tolist(),
                        "data_x_window": data_x_window.tolist(),
                        "data_y_window": data_y_window.tolist(),
                    }
                )
                remove_one_item_from_queue(feat_ts_str)
                log_msg(f"Evaluasi X={feat_ts_str} (Y={targ_ts_str}) selesai & dihapus dari queue.")

            # 2. Prediksi data X terakhir (yang belum punya Y) dan simpan ke data_predict dengan timestamp = X terakhir
            latest_snapshot = read_queue_snapshot()
            for item in latest_snapshot:
                if "x" in item and "y" not in item and not item.get("predicted", False):
                    x_i = np.array([item["x"]], dtype=np.float32)
                    if x_i.ndim != 3 or x_i.shape[1] != lag or x_i.shape[2] != N_FEATURES:
                        raise ValueError(
                            f"Shape input x tail pada queue ({x_i.shape}) tidak sesuai "
                            f"dengan (1, {lag}, {N_FEATURES})."
                        )
                    feat_ts_str = item["feature_timestamp"]
                    feat_ts_dt = pd.Timestamp(feat_ts_str).to_pydatetime()

                    y_pred_scaled = np.asarray(model.predict_on_batch(x_i), dtype=np.float32)
                    y_pred_unscaled = inverse_transform_hlc(scaler_price, y_pred_scaled)

                    insert_prediction_to_db(feat_ts_dt, y_pred_unscaled, y_pred_scaled)
                    mark_item_predicted(
                        feat_ts_str,
                        [
                            float(y_pred_scaled[0, 0]),
                            float(y_pred_scaled[0, 1]),
                            float(y_pred_scaled[0, 2]),
                        ],
                    )
                    log_msg(f"Prediksi data X terakhir disimpan ke data_predict dengan timestamp={feat_ts_str}.")

    finally:
        fcntl.flock(worker_lock, fcntl.LOCK_UN)
        worker_lock.close()


if __name__ == "__main__":
    main()
