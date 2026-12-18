import json
import random
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.preprocessing import MinMaxScaler
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error

from models import LSTMForecaster, TransformerForecaster

ROOT = Path(__file__).resolve().parents[1]
C = json.loads((ROOT / "config/settings.json").read_text(encoding="utf-8"))
COLS = [
    "machine_id", "time_stamp", "cpu_util_percent", "mem_util_percent",
    "mem_gps", "mkpi", "net_in", "net_out", "disk_io_percent"
]
FEATS = C["features"]
PERCENT_FEATURES = [
    "cpu_util_percent",
    "mem_util_percent",
    "disk_io_percent"
]


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def read_chunks(path):
    """Read the headerless Alibaba CSV in bounded-memory chunks."""
    return pd.read_csv(
        path,
        header=None,
        names=COLS,
        chunksize=int(C.get("chunksize", 300000)),
        dtype={"machine_id": "string"},
        low_memory=True
    )


def clean_chunk(chunk):
    chunk = chunk.copy()
    for col in ["time_stamp"] + FEATS:
        chunk[col] = pd.to_numeric(chunk[col], errors="coerce")
    # Alibaba schema marks invalid utilization/normalized values as -1 or 101.
    for col in PERCENT_FEATURES:
        if col in chunk.columns:
            chunk.loc[~chunk[col].between(0, 100), col] = np.nan
    return chunk


def choose_machine_and_load(path):
    """Two-pass scan: count valid rows per machine, then load only the chosen machine."""
    counts = {}
    print("Этап 1/2: поиск машины с наибольшим числом полных наблюдений...")
    for chunk_no, chunk in enumerate(read_chunks(path), start=1):
        chunk = clean_chunk(chunk)
        valid = chunk.dropna(subset=["time_stamp"] + FEATS)
        part = valid.groupby("machine_id", observed=True).size()
        for machine_id, count in part.items():
            counts[str(machine_id)] = counts.get(str(machine_id), 0) + int(count)
        if chunk_no % 10 == 0:
            print(f"  Проверено блоков: {chunk_no}; машин найдено: {len(counts)}")

    if not counts:
        raise ValueError("Не найдено ни одной машины с валидными наблюдениями.")
    requested = C.get("machine_id")
    selected = str(requested) if requested is not None else max(counts, key=counts.get)
    if selected not in counts:
        raise ValueError(f"Машина {selected} не найдена среди валидных наблюдений.")

    print(f"Выбрана машина {selected}: {counts[selected]} полных наблюдений.")
    print("Этап 2/2: чтение строк только выбранной машины...")
    parts = []
    for chunk_no, chunk in enumerate(read_chunks(path), start=1):
        chunk = chunk.loc[chunk["machine_id"].astype("string") == selected]
        if not chunk.empty:
            chunk = clean_chunk(chunk)
            chunk = chunk.dropna(subset=["time_stamp"] + FEATS)
            if not chunk.empty:
                parts.append(chunk[["machine_id", "time_stamp"] + FEATS])
        if chunk_no % 10 == 0:
            print(f"  Повторно проверено блоков: {chunk_no}")

    if not parts:
        raise ValueError(f"Не удалось загрузить наблюдения машины {selected}.")
    one = pd.concat(parts, ignore_index=True)
    one = one.sort_values("time_stamp").drop_duplicates("time_stamp", keep="last")
    return selected, one


def metric(name, y_true, prediction, run):
    denominator = np.abs(y_true) + np.abs(prediction)
    smape = np.mean(np.where(
        denominator == 0, 0,
        2 * np.abs(y_true - prediction) / denominator
    )) * 100
    return {
        "model": name,
        "run": run,
        "MAE": mean_absolute_error(y_true, prediction),
        "RMSE": mean_squared_error(y_true, prediction) ** 0.5,
        "sMAPE_percent": smape
    }


def make_windows(values, timestamps, lookback, horizon, step):
    X, y, target_indices = [], [], []

    last_start = len(values) - lookback - horizon + 1

    for i in range(last_start):
        target_idx = i + lookback + horizon - 1

        # Проверяем все интервалы внутри окна и до целевого наблюдения.
        time_segment = timestamps[i:target_idx + 1]
        intervals = np.diff(time_segment)

        if not np.all(np.isclose(intervals, step)):
            continue

        X.append(values[i:i + lookback])
        y.append(values[target_idx])
        target_indices.append(target_idx)

    return (
        np.asarray(X, dtype=np.float32),
        np.asarray(y, dtype=np.float32),
        np.asarray(target_indices, dtype=np.int64)
    )


def fit_model(model, X_train, y_train, X_val, y_val, seed):
    seed_all(seed)

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )
    model.to(device)

    loader = DataLoader(
        TensorDataset(
            torch.tensor(X_train, dtype=torch.float32),
            torch.tensor(y_train, dtype=torch.float32)
        ),
        batch_size=int(C["batch_size"]),
        shuffle=True
    )

    val_loader = DataLoader(
        TensorDataset(
            torch.tensor(X_val, dtype=torch.float32),
            torch.tensor(y_val, dtype=torch.float32)
        ),
        batch_size=int(C["batch_size"]),
        shuffle=False
    )

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=float(C["learning_rate"])
    )
    loss_fn = nn.MSELoss()

    best_loss = float("inf")
    best_state = None

    for epoch in range(int(C["epochs"])):
        model.train()
        train_loss_sum = 0.0
        train_batches = 0

        for xb, yb in loader:
            xb = xb.to(device)
            yb = yb.to(device)

            optimizer.zero_grad()
            loss = loss_fn(model(xb), yb)
            loss.backward()
            optimizer.step()

            train_loss_sum += loss.item()
            train_batches += 1

        model.eval()
        val_loss_sum = 0.0
        val_batches = 0

        with torch.no_grad():
            for xb, yb in val_loader:
                xb = xb.to(device)
                yb = yb.to(device)

                val_loss_sum += loss_fn(model(xb), yb).item()
                val_batches += 1

        val_loss = val_loss_sum / val_batches
        train_loss = train_loss_sum / train_batches

        if val_loss < best_loss:
            best_loss = val_loss
            best_state = {
                key: value.detach().cpu().clone()
                for key, value in model.state_dict().items()
            }

        print(
            f"    Эпоха {epoch + 1}/{C['epochs']}: "
            f"train_loss={train_loss:.6f}, "
            f"val_loss={val_loss:.6f}"
        )

    if best_state is not None:
        model.load_state_dict(best_state)

    return model, device


def main():
    # Use the already cleaned series. This avoids scanning the 9 GB source CSV
    # twice every time the experiment is launched.
    prepared_path = ROOT / "data" / "processed" / "selected_machine.csv"
    raw_path = ROOT / C["input_file"]

    if not prepared_path.exists():
        raise FileNotFoundError(
            f"Не найден подготовленный файл: {prepared_path}. "
            "Сначала выполните профилирование выбранной машины."
        )
    if prepared_path.stat().st_size == 0:
        raise ValueError("Подготовленный файл selected_machine.csv пуст.")

    selected_machine = str(C.get("machine_id", "не указан"))
    print(f"Загрузка подготовленного временного ряда машины {selected_machine}...")
    one = pd.read_csv(prepared_path)

    required_columns = ["time_stamp"] + FEATS
    missing_columns = [col for col in required_columns if col not in one.columns]
    if missing_columns:
        raise ValueError(
            f"В подготовленном файле отсутствуют обязательные столбцы: {missing_columns}"
        )

    one = one[required_columns].copy()
    for col in required_columns:
        one[col] = pd.to_numeric(one[col], errors="coerce")

    if one[required_columns].isna().any().any():
        raise ValueError(
            "В подготовленном файле обнаружены пропуски или нечисловые значения. "
            "Повторно выполните профилирование исходного датасета."
        )

    one = one.sort_values("time_stamp").drop_duplicates(
        "time_stamp", keep="last"
    ).reset_index(drop=True)

    if len(one) < max(300, int(C["lookback"]) * 10):
        raise ValueError(
            f"Недостаточно валидных строк для машины {selected_machine}: {len(one)}"
        )

    print(f"Машина: {selected_machine}")
    print(f"Валидных наблюдений: {len(one)}")

    diffs = one["time_stamp"].diff().dropna()
    if diffs.empty:
        raise ValueError("Недостаточно временных меток для проверки шага.")
    step = float(diffs.value_counts().index[0])
    regular_share = float((diffs == step).mean())
    if regular_share < 0.95:
        warnings.warn(
            f"Только {regular_share:.1%} интервалов имеют наиболее частый шаг. "
            "Ряд нерегулярен; интерполяция автоматически не выполняется."
        )

    n = len(one)
    train_end = int(n * float(C["train_ratio"]))
    val_end = int(
        n * (
            float(C["train_ratio"])
            + float(C["validation_ratio"])
        )
    )

    values = one[FEATS].to_numpy(dtype=np.float32)

    # Масштабирование обучается только на тренировочной части.
    scaler = MinMaxScaler().fit(values[:train_end])
    scaled = scaler.transform(values).astype(np.float32)

    X, y, target_indices = make_windows(
        scaled,
        one["time_stamp"].to_numpy(),
        int(C["lookback"]),
        int(C["horizon"]),
        step
    )

    train_mask = target_indices < train_end
    val_mask = (
        (target_indices >= train_end)
        & (target_indices < val_end)
    )
    test_mask = target_indices >= val_end

    X_train, y_train = X[train_mask], y[train_mask]
    X_val, y_val = X[val_mask], y[val_mask]
    X_test, y_test = X[test_mask], y[test_mask]

    if min(len(X_train), len(X_val), len(X_test)) == 0:
        raise ValueError(
            "Одна из частей train/validation/test пуста."
        )

    print("\nПОДГОТОВКА ВЫБОРОК")
    print(f"Всего исходных наблюдений: {n}")
    print(f"Обучающих окон: {len(X_train)}")
    print(f"Проверочных окон: {len(X_val)}")
    print(f"Тестовых окон: {len(X_test)}")
    print(f"Исключено окон из-за временных разрывов: {n - int(C['lookback']) - int(C['horizon']) + 1 - len(X)}")

    (ROOT / "data/processed").mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        ROOT / "data/processed/windows.npz",
        X_train=X_train, y_train=y_train,
        X_val=X_val, y_val=y_val,
        X_test=X_test, y_test=y_test
    )

    profile = {
        "selected_machine_id": selected_machine,
        "valid_rows_after_cleaning": n,
        "timestamp_min_seconds": float(one.time_stamp.min()),
        "timestamp_max_seconds": float(one.time_stamp.max()),
        "most_common_step_seconds": step,
        "share_intervals_at_most_common_step": regular_share,
        "train_rows": train_end,
        "validation_rows": val_end - train_end,
        "test_rows": n - val_end,
        "train_windows": len(X_train),
        "validation_windows": len(X_val),
        "test_windows": len(X_test),
        "lookback_steps": int(C["lookback"]),
        "forecast_horizon_steps": int(C["horizon"]),
        "features": FEATS,
        "source_file": str(C["input_file"]),
        "source_file_size_bytes": (
            raw_path.stat().st_size if raw_path.exists() else None
        ),
        "prepared_file": str(prepared_path.relative_to(ROOT)),
        "prepared_file_size_bytes": prepared_path.stat().st_size
    }

    (ROOT / "results/tables").mkdir(parents=True, exist_ok=True)
    (ROOT / "results/figures").mkdir(parents=True, exist_ok=True)
    (ROOT / "results/tables/data_profile.json").write_text(
        json.dumps(profile, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    y_test_original = scaler.inverse_transform(y_test)
    rows = []
    persistence_prediction = scaler.inverse_transform(X_test[:, -1, :])
    rows.append(metric("Persistence", y_test_original, persistence_prediction, 0))

    linear = LinearRegression().fit(
        X_train.reshape(len(X_train), -1), y_train
    )
    linear_prediction = scaler.inverse_transform(
        linear.predict(X_test.reshape(len(X_test), -1))
    )
    rows.append(metric("LinearRegression", y_test_original, linear_prediction, 0))

    predictions = {}
    for model_name in ["LSTM", "Transformer"]:
        for run in range(int(C["n_runs"])):
            seed = int(C["seed_base"]) + run
            seed_all(seed)  # Seed before model construction, including initialization.
            if model_name == "LSTM":
                model = LSTMForecaster(
                    len(FEATS), int(C["hidden_size"]), int(C["num_layers"])
                )
            else:
                model = TransformerForecaster(
                    len(FEATS), int(C["hidden_size"]),
                    int(C["transformer_heads"]), int(C["transformer_layers"])
                )
            print(f"\nОбучение {model_name}, запуск {run + 1}/{C['n_runs']}, seed={seed}")
            model, device = fit_model(
                model, X_train, y_train, X_val, y_val, seed
            )
            model.eval()
            with torch.no_grad():
                prediction = model(torch.tensor(X_test, device=device)).cpu().numpy()
            prediction_original = scaler.inverse_transform(prediction)
            rows.append(metric(
                model_name, y_test_original, prediction_original, run + 1
            ))
            if run == 0:
                predictions[model_name] = prediction_original

    results = pd.DataFrame(rows)
    results.to_csv(
        ROOT / "results/tables/metrics_by_run.csv", index=False, encoding="utf-8-sig"
    )
    results.groupby("model")[["MAE", "RMSE", "sMAPE_percent"]].agg(
        ["mean", "std"]
    ).to_csv(
        ROOT / "results/tables/metrics_summary.csv", encoding="utf-8-sig"
    )

    cpu_index = FEATS.index("cpu_util_percent") if "cpu_util_percent" in FEATS else 0
    count = min(300, len(y_test_original))
    plt.figure(figsize=(12, 5))
    plt.plot(y_test_original[:count, cpu_index], label="Фактическое значение")
    for name, prediction in predictions.items():
        plt.plot(prediction[:count, cpu_index], label=name)
    plt.xlabel("Наблюдение тестовой выборки")
    plt.ylabel("Загрузка CPU, %")
    plt.title("Прогноз загрузки CPU на тестовом участке")
    plt.legend()
    plt.tight_layout()
    plt.savefig(ROOT / "results/figures/test_predictions.png", dpi=160)
    plt.close()

    print("\nЭксперимент завершён.")
    print("Профиль данных:", json.dumps(profile, ensure_ascii=False, indent=2))
    print("Вычислительное устройство:", "CUDA" if torch.cuda.is_available() else "CPU")
    print("Результаты сохранены в results/tables и results/figures.")


if __name__ == "__main__":
    main()
