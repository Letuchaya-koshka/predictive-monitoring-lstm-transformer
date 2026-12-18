"""Оценка раннего предупреждения о высокой загрузке CPU по прогнозам ресурсов.

Сравниваются Persistence, Linear Regression, LSTM и Transformer.
Все методы формируют прогноз CPU на 60 секунд вперёд; предупреждение выдаётся,
если прогнозируемая загрузка достигает порога, вычисленного как 90-й перцентиль
CPU в обучающем временном интервале. Тестовые данные не участвуют в выборе порога.
"""
from __future__ import annotations

import argparse
import json
import random
import sys
import time
import hashlib
import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LinearRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.preprocessing import MinMaxScaler
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from models import LSTMForecaster, TransformerForecaster

# Ограничение числа CPU-потоков уменьшает накладные расходы параллелизма
# на небольших последовательностях и делает время эпох более предсказуемым.
if not torch.cuda.is_available():
    torch.set_num_threads(max(1, min(4, os.cpu_count() or 1)))

ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = ROOT / "config" / "settings.json"
CONFIG = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
FEATURES = CONFIG["features"]
CPU_FEATURE = "cpu_util_percent"
HORIZON_STEPS = 6  # 6 * 10 секунд = 60 секунд для текущего набора данных
OUT = ROOT / "results" / "early_warning_from_forecasts"


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def make_windows(values: np.ndarray, timestamps: np.ndarray, lookback: int,
                 horizon: int, step_seconds: float):
    xs, ys, target_indices = [], [], []
    last_start = len(values) - lookback - horizon + 1
    for start in range(max(0, last_start)):
        target = start + lookback + horizon - 1
        segment = timestamps[start:target + 1]
        if np.all(np.isclose(np.diff(segment), step_seconds)):
            xs.append(values[start:start + lookback])
            ys.append(values[target])
            target_indices.append(target)
    if not xs:
        raise ValueError("Не удалось сформировать временные окна. Проверьте данные и шаг времени.")
    return (np.asarray(xs, dtype=np.float32),
            np.asarray(ys, dtype=np.float32),
            np.asarray(target_indices, dtype=np.int64))


def calculate_metrics(method: str, run: int, actual_labels: np.ndarray,
                      predicted_scores: np.ndarray, threshold: float,
                      horizon_seconds: float) -> dict:
    predicted_labels = (predicted_scores >= threshold).astype(np.int8)
    tn, fp, fn, tp = confusion_matrix(
        actual_labels, predicted_labels, labels=[0, 1]
    ).ravel()
    return {
        "method": method,
        "run": run,
        "n_test": int(len(actual_labels)),
        "positive_rate_percent": float(actual_labels.mean() * 100.0),
        "cpu_threshold_percent": float(threshold),
        "warning_horizon_seconds": float(horizon_seconds),
        "accuracy": float(accuracy_score(actual_labels, predicted_labels)),
        "balanced_accuracy": float(balanced_accuracy_score(actual_labels, predicted_labels)),
        "precision": float(precision_score(actual_labels, predicted_labels, zero_division=0)),
        "recall": float(recall_score(actual_labels, predicted_labels, zero_division=0)),
        "F1": float(f1_score(actual_labels, predicted_labels, zero_division=0)),
        "ROC_AUC": float(roc_auc_score(actual_labels, predicted_scores)),
        "PR_AUC_average_precision": float(average_precision_score(actual_labels, predicted_scores)),
        "TN": int(tn), "FP": int(fp), "FN": int(fn), "TP": int(tp),
    }


def train_neural_model(model: nn.Module, x_train: np.ndarray, y_train: np.ndarray,
                       x_val: np.ndarray, y_val: np.ndarray, seed: int):
    set_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)
    train_loader = DataLoader(
        TensorDataset(torch.from_numpy(x_train), torch.from_numpy(y_train)),
        batch_size=int(CONFIG["batch_size"]), shuffle=True,
    )
    val_loader = DataLoader(
        TensorDataset(torch.from_numpy(x_val), torch.from_numpy(y_val)),
        batch_size=int(CONFIG["batch_size"]), shuffle=False,
    )
    optimizer = torch.optim.Adam(model.parameters(), lr=float(CONFIG["learning_rate"]))
    loss_function = nn.MSELoss()
    best_loss = float("inf")
    best_state = None

    for epoch in range(int(CONFIG["epochs"])):
        epoch_started = time.time()
        model.train()
        n_batches = len(train_loader)
        for batch_idx, (xb, yb) in enumerate(train_loader, start=1):
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = loss_function(model(xb), yb)
            loss.backward()
            optimizer.step()
            if batch_idx % 50 == 0 or batch_idx == n_batches:
                print(
                    f"        batch {batch_idx}/{n_batches}",
                    flush=True,
                )

        model.eval()
        val_losses = []
        with torch.no_grad():
            for xb, yb in val_loader:
                val_losses.append(
                    loss_function(model(xb.to(device)), yb.to(device)).item()
                )
        current_loss = float(np.mean(val_losses))
        print(
            f"      epoch {epoch + 1}/{CONFIG['epochs']}: "
            f"val_loss={current_loss:.6f}; "
            f"время={time.time() - epoch_started:.1f} с",
            flush=True,
        )
        if current_loss < best_loss:
            best_loss = current_loss
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict(best_state)
    return model, device, best_loss


def load_and_prepare():
    data_path = ROOT / "data" / "processed" / "selected_machine.csv"
    if not data_path.exists():
        raise FileNotFoundError(
            f"Не найден {data_path}. В архиве ожидается подготовленный CSV."
        )
    frame = pd.read_csv(data_path)
    required = ["time_stamp", *FEATURES]
    missing = [column for column in required if column not in frame.columns]
    if missing:
        raise ValueError(f"В подготовленном CSV отсутствуют столбцы: {missing}")
    frame = frame[required].apply(pd.to_numeric, errors="coerce").dropna()
    frame = frame.sort_values("time_stamp").drop_duplicates("time_stamp").reset_index(drop=True)
    if len(frame) < 2000:
        raise ValueError("Недостаточно валидных наблюдений для эксперимента.")

    diffs = frame["time_stamp"].diff().dropna()
    step_seconds = float(diffs.value_counts().index[0])
    if not np.isfinite(step_seconds) or step_seconds <= 0:
        raise ValueError("Не удалось определить положительный шаг временного ряда.")

    lookback = int(CONFIG["lookback"])
    horizon_seconds = HORIZON_STEPS * step_seconds
    raw_values = frame[FEATURES].to_numpy(dtype=np.float32)
    timestamps = frame["time_stamp"].to_numpy(dtype=np.float64)
    train_end = int(len(frame) * float(CONFIG["train_ratio"]))
    validation_end = int(
        len(frame) * (float(CONFIG["train_ratio"]) + float(CONFIG["validation_ratio"]))
    )

    scaler = MinMaxScaler().fit(raw_values[:train_end])
    scaled_values = scaler.transform(raw_values).astype(np.float32)
    x, y, target_indices = make_windows(
        scaled_values, timestamps, lookback, HORIZON_STEPS, step_seconds
    )
    train_mask = target_indices < train_end
    validation_mask = (target_indices >= train_end) & (target_indices < validation_end)
    test_mask = target_indices >= validation_end

    split = {
        "x_train": x[train_mask], "y_train": y[train_mask],
        "x_val": x[validation_mask], "y_val": y[validation_mask],
        "x_test": x[test_mask], "y_test": y[test_mask],
        "test_indices": target_indices[test_mask],
    }
    if min(len(split["x_train"]), len(split["x_val"]), len(split["x_test"])) == 0:
        raise ValueError("Одна из частей выборки пуста. Проверьте разбиение и данные.")

    cpu_index = FEATURES.index(CPU_FEATURE)
    # Порог определяется только по сырой обучающей части, без доступа к val/test.
    cpu_threshold = float(np.quantile(raw_values[:train_end, cpu_index], 0.90))
    # Берём фактический CPU напрямую из исходного ряда, чтобы избежать
    # погрешности MinMax inverse_transform на точном значении порога (например, 60.0).
    actual_cpu_test = raw_values[target_indices[test_mask], cpu_index].astype(float)
    actual_labels = (actual_cpu_test >= cpu_threshold).astype(np.int8)
    if len(np.unique(actual_labels)) < 2:
        raise ValueError(
            "В тестовой части после применения порога нет обоих классов; "
            "оценка Precision/Recall/F1 будет ненадёжной."
        )
    dataset_sha256 = hashlib.sha256(data_path.read_bytes()).hexdigest()
    return {
        "dataset_sha256": dataset_sha256,
        "frame": frame, "raw_values": raw_values, "timestamps": timestamps,
        "scaler": scaler, "split": split, "train_end": train_end,
        "validation_end": validation_end, "step_seconds": step_seconds,
        "horizon_seconds": horizon_seconds, "cpu_index": cpu_index,
        "cpu_threshold": cpu_threshold, "actual_cpu_test": actual_cpu_test,
        "actual_labels": actual_labels,
    }


def smoke_test(data: dict) -> None:
    split = data["split"]
    profile = {
        "rows": int(len(data["frame"])),
        "machine_id": CONFIG.get("machine_id"),
        "time_step_seconds": data["step_seconds"],
        "lookback_steps": int(CONFIG["lookback"]),
        "lookback_seconds": float(CONFIG["lookback"] * data["step_seconds"]),
        "forecast_horizon_steps": HORIZON_STEPS,
        "forecast_horizon_seconds": data["horizon_seconds"],
        "cpu_threshold_percent": data["cpu_threshold"],
        "threshold_rule": "90th percentile of CPU values in chronological training period only",
        "train_windows": int(len(split["x_train"])),
        "validation_windows": int(len(split["x_val"])),
        "test_windows": int(len(split["x_test"])),
        "test_high_load_percent": float(data["actual_labels"].mean() * 100.0),
    }
    print("ПРЕДВАРИТЕЛЬНАЯ ПРОВЕРКА ПРОЙДЕНА")
    print(json.dumps(profile, ensure_ascii=False, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--smoke-test", action="store_true",
        help="проверить данные, временные окна и порог без обучения моделей",
    )
    parser.add_argument(
        "--force-retrain", action="store_true",
        help="игнорировать сохранённые результаты завершённых нейросетевых запусков",
    )
    args = parser.parse_args()

    started = time.time()
    data = load_and_prepare()
    if args.smoke_test:
        smoke_test(data)
        return

    split = data["split"]
    scaler = data["scaler"]
    cpu_index = data["cpu_index"]
    threshold = data["cpu_threshold"]
    horizon_seconds = data["horizon_seconds"]
    actual_labels = data["actual_labels"]
    actual_cpu_test = data["actual_cpu_test"]
    test_indices = split["test_indices"]
    cpu_actual_original = scaler.inverse_transform(split["y_test"])[:, cpu_index]

    print("\n" + "=" * 72)
    print("ФИНАЛЬНЫЙ ЭКСПЕРИМЕНТ: РАННЕЕ ПРЕДУПРЕЖДЕНИЕ ПО ПРОГНОЗУ CPU")
    print("=" * 72)
    print(f"Машина: {CONFIG.get('machine_id')}")
    print(f"Шаг ряда: {data['step_seconds']:g} сек; горизонт: {horizon_seconds:g} сек")
    print(f"Порог CPU (90-й перцентиль train): {threshold:.4f}%")
    print(
        f"Окна: train={len(split['x_train']):,}; "
        f"val={len(split['x_val']):,}; test={len(split['x_test']):,}"
    )
    print(f"Высокая загрузка в тесте: {actual_labels.mean() * 100:.2f}%")
    print("\nВсе методы предупреждают об одном целевом событии: CPU >= порога через 60 секунд.")

    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "figures").mkdir(exist_ok=True)
    (OUT / "tables").mkdir(exist_ok=True)
    cache_dir = OUT / "cache"
    cache_dir.mkdir(exist_ok=True)

    rows = []
    score_series = {}
    predicted_cpu_for_plot = {}

    # Persistence: прогнозируемое значение равно последнему доступному CPU.
    # Последнее наблюдение входного окна находится за horizon шагов до target.
    latest_input_indices = test_indices - HORIZON_STEPS
    persistence_cpu = data["raw_values"][latest_input_indices, cpu_index].astype(float)
    rows.append(calculate_metrics(
        "Persistence", 0, actual_labels, persistence_cpu, threshold, horizon_seconds
    ))
    score_series["Persistence"] = persistence_cpu
    predicted_cpu_for_plot["Persistence"] = persistence_cpu

    # Linear Regression: один и тот же многомерный вход, целевой вектор через 60 сек.
    lr = LinearRegression()
    lr.fit(
        split["x_train"].reshape(len(split["x_train"]), -1),
        split["y_train"],
    )
    lr_scaled = lr.predict(split["x_test"].reshape(len(split["x_test"]), -1))
    lr_original = scaler.inverse_transform(lr_scaled)
    lr_cpu = lr_original[:, cpu_index]
    rows.append(calculate_metrics(
        "LinearRegression", 0, actual_labels, lr_cpu, threshold, horizon_seconds
    ))
    score_series["LinearRegression"] = lr_cpu
    predicted_cpu_for_plot["LinearRegression"] = lr_cpu

    neural_validation_losses = {}
    for model_name in ["LSTM", "Transformer"]:
        all_scores = []
        for run in range(int(CONFIG["n_runs"])):
            seed = int(CONFIG["seed_base"]) + run
            set_seed(seed)
            if model_name == "LSTM":
                model = LSTMForecaster(
                    len(FEATURES), int(CONFIG["hidden_size"]), int(CONFIG["num_layers"])
                )
            else:
                model = TransformerForecaster(
                    len(FEATURES), int(CONFIG["hidden_size"]),
                    int(CONFIG["transformer_heads"]), int(CONFIG["transformer_layers"])
                )
            print(
                f"\nОбучение {model_name}: запуск {run + 1}/{CONFIG['n_runs']}, seed={seed}",
                flush=True,
            )
            cache_path = cache_dir / f"{model_name.lower()}_seed_{seed}.npz"
            cache_payload = {
                "cache_version": 2,
                "dataset_sha256": data["dataset_sha256"],
                "features": FEATURES,
                "lookback": int(CONFIG["lookback"]),
                "horizon_steps": HORIZON_STEPS,
                "seed": seed,
                "model": model_name,
                "epochs": int(CONFIG["epochs"]),
                "batch_size": int(CONFIG["batch_size"]),
                "learning_rate": float(CONFIG["learning_rate"]),
                "hidden_size": int(CONFIG["hidden_size"]),
                "num_layers": int(CONFIG["num_layers"]),
                "transformer_heads": int(CONFIG["transformer_heads"]),
                "transformer_layers": int(CONFIG["transformer_layers"]),
            }
            cache_signature = hashlib.sha256(
                json.dumps(cache_payload, sort_keys=True).encode("utf-8")
            ).hexdigest()
            cached = False
            if cache_path.exists() and not args.force_retrain:
                try:
                    with np.load(cache_path, allow_pickle=False) as saved:
                        if str(saved["signature"].item()) == cache_signature:
                            cpu_prediction = saved["cpu_prediction"].astype(float)
                            best_val_loss = float(saved["best_val_loss"].item())
                            cached = len(cpu_prediction) == len(actual_labels)
                except (OSError, KeyError, ValueError):
                    cached = False
            if cached:
                print(f"      Используется сохранённый результат: {cache_path.name}", flush=True)
            else:
                model, device, best_val_loss = train_neural_model(
                    model, split["x_train"], split["y_train"],
                    split["x_val"], split["y_val"], seed,
                )
                model.eval()
                with torch.no_grad():
                    pred_scaled = model(torch.from_numpy(split["x_test"]).to(device)).cpu().numpy()
                pred_original = scaler.inverse_transform(pred_scaled)
                cpu_prediction = pred_original[:, cpu_index]
                np.savez_compressed(
                    cache_path,
                    signature=np.asarray(cache_signature),
                    cpu_prediction=np.asarray(cpu_prediction, dtype=np.float64),
                    best_val_loss=np.asarray(best_val_loss, dtype=np.float64),
                )
                print(f"      Результат запуска сохранён: {cache_path.name}", flush=True)

            neural_validation_losses[f"{model_name}_seed_{seed}"] = best_val_loss
            all_scores.append(cpu_prediction)
            rows.append(calculate_metrics(
                model_name, run + 1, actual_labels, cpu_prediction,
                threshold, horizon_seconds,
            ))
            # Частичная таблица сохраняется после каждого завершённого запуска.
            pd.DataFrame(rows).to_csv(
                OUT / "tables" / "metrics_by_run_partial.csv",
                index=False, encoding="utf-8-sig",
            )
            if run == 0:
                predicted_cpu_for_plot[model_name] = cpu_prediction

        score_series[model_name] = np.mean(np.vstack(all_scores), axis=0)

    metrics = pd.DataFrame(rows)
    metrics.to_csv(OUT / "tables" / "metrics_by_run.csv", index=False, encoding="utf-8-sig")

    summary_columns = [
        "accuracy", "balanced_accuracy", "precision", "recall", "F1",
        "ROC_AUC", "PR_AUC_average_precision",
    ]
    summary_rows = []
    for method, group in metrics.groupby("method", sort=False):
        item = {"method": method, "runs": int(len(group))}
        for column in summary_columns:
            item[f"{column}_mean"] = float(group[column].mean())
            item[f"{column}_std"] = float(group[column].std(ddof=1)) if len(group) > 1 else None
        summary_rows.append(item)
    summary = pd.DataFrame(summary_rows)
    summary.to_csv(OUT / "tables" / "metrics_summary.csv", index=False, encoding="utf-8-sig")

    prediction_frame = pd.DataFrame({
        "time_stamp": data["timestamps"][test_indices],
        "cpu_actual_60s": actual_cpu_test,
        "high_load_actual": actual_labels,
        "cpu_threshold_percent": threshold,
    })
    for method, values in score_series.items():
        prediction_frame[f"cpu_forecast_{method}"] = values
        prediction_frame[f"warning_{method}"] = (values >= threshold).astype(np.int8)
    prediction_frame.to_csv(
        OUT / "tables" / "test_predictions.csv", index=False, encoding="utf-8-sig"
    )

    profile = {
        "experiment": "Early warning derived from direct 60-second CPU forecasts",
        "source_file": "data/processed/selected_machine.csv",
        "machine_id": CONFIG.get("machine_id"),
        "rows_after_cleaning": int(len(data["frame"])),
        "time_step_seconds": data["step_seconds"],
        "lookback_steps": int(CONFIG["lookback"]),
        "lookback_seconds": float(CONFIG["lookback"] * data["step_seconds"]),
        "forecast_horizon_steps": HORIZON_STEPS,
        "forecast_horizon_seconds": horizon_seconds,
        "cpu_threshold_percent": threshold,
        "threshold_rule": "90th percentile of CPU values in chronological training period only",
        "train_windows": int(len(split["x_train"])),
        "validation_windows": int(len(split["x_val"])),
        "test_windows": int(len(split["x_test"])),
        "test_high_load_percent": float(actual_labels.mean() * 100.0),
        "features": FEATURES,
        "neural_runs": int(CONFIG["n_runs"]),
        "neural_seeds": [int(CONFIG["seed_base"]) + i for i in range(int(CONFIG["n_runs"]))],
        "validation_best_losses": neural_validation_losses,
        "device": "CUDA" if torch.cuda.is_available() else "CPU",
        "notes": [
            "Warning is derived from the forecasted CPU value, not from a separate classifier.",
            "The threshold is the training-period 90th percentile and is specific to this machine/trace.",
            "Validation and test periods are not used to calculate the CPU threshold.",
            "The fixed warning lead is the forecast horizon; this experiment does not control the server.",
            "The 5 neural runs are reported separately and summarized with mean and standard deviation.",
        ],
        "elapsed_seconds": float(time.time() - started),
    }
    (OUT / "tables" / "experiment_profile.json").write_text(
        json.dumps(profile, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    # Plot: F1 comparison on the same chronological test subset.
    f1_plot = metrics.groupby("method", sort=False)["F1"].mean().reset_index()
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.bar(f1_plot["method"], f1_plot["F1"])
    ax.set_ylabel("F1 на тестовой выборке")
    ax.set_ylim(0, 1)
    ax.set_title("Раннее предупреждение по прогнозу CPU за 60 секунд")
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(OUT / "figures" / "f1_comparison.png", dpi=160)
    plt.close(fig)

    # Plot: CPU forecasts and target threshold for the first 300 test windows.
    count = min(300, len(actual_cpu_test))
    fig, ax = plt.subplots(figsize=(13, 5.5))
    ax.plot(actual_cpu_test[:count], label="Фактический CPU через 60 с", linewidth=2)
    for method, values in predicted_cpu_for_plot.items():
        ax.plot(values[:count], label=f"Прогноз {method}", alpha=0.85)
    ax.axhline(threshold, linestyle="--", label=f"Порог train q90 = {threshold:.1f}%")
    ax.set_xlabel("Окно тестовой выборки")
    ax.set_ylabel("Загрузка CPU, %")
    ax.set_title("Прогноз CPU и порог предупреждения на горизонте 60 секунд")
    ax.legend(ncol=2)
    ax.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(OUT / "figures" / "cpu_warning_forecasts.png", dpi=160)
    plt.close(fig)

    # Precision–Recall curve based on continuous forecasted CPU values.
    fig, ax = plt.subplots(figsize=(8, 5.5))
    for method, values in score_series.items():
        from sklearn.metrics import precision_recall_curve
        precision, recall, _ = precision_recall_curve(actual_labels, values)
        ax.plot(recall, precision, label=method)
    ax.axhline(actual_labels.mean(), linestyle="--", label="Доля положительного класса")
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title("Кривые Precision–Recall для прогноза CPU")
    ax.legend()
    ax.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(OUT / "figures" / "precision_recall.png", dpi=160)
    plt.close(fig)

    print("\nИТОГОВЫЕ РЕЗУЛЬТАТЫ")
    print(summary[["method", "runs", "precision_mean", "recall_mean", "F1_mean",
                   "PR_AUC_average_precision_mean"]].to_string(index=False))
    print(f"\nПорог CPU: {threshold:.4f}% (90-й перцентиль train)")
    print(f"Горизонт предупреждения: {horizon_seconds:g} секунд")
    print(f"Результаты сохранены: {OUT}")


if __name__ == "__main__":
    main()
