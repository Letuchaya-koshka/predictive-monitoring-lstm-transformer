"""
Многогоризонтный эксперимент: прогноз на 10 секунд, 1 и 5 минут.
Использует уже подготовленный data/processed/selected_machine.csv.
Не изменяет результаты исходного одношагового эксперимента.\nМетрики рассчитываются отдельно для каждого признака в исходных единицах.
"""
import json
import random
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
OUT = ROOT / "results" / "multihorizon"
FEATS = C["features"]
HORIZONS = C.get("horizons_steps", [1, 6, 30])


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def make_windows(values, timestamps, lookback, horizon, step):
    X, y, target_indices = [], [], []
    last_start = len(values) - lookback - horizon + 1
    for i in range(max(0, last_start)):
        target_idx = i + lookback + horizon - 1
        segment = timestamps[i:target_idx + 1]
        if np.all(np.isclose(np.diff(segment), step)):
            X.append(values[i:i + lookback])
            y.append(values[target_idx])
            target_indices.append(target_idx)
    return (np.asarray(X, np.float32), np.asarray(y, np.float32),
            np.asarray(target_indices, np.int64))


def score_per_feature(
    name, y_true, prediction, run, horizon_steps, step_seconds, feature_names
):
    """
    Рассчитывает метрики отдельно для каждого признака в исходных единицах.
    Не объединяет CPU, память, сеть и диск в одну ошибку с несопоставимыми
    единицами измерения.
    """
    rows = []
    for feature_idx, feature_name in enumerate(feature_names):
        actual = y_true[:, feature_idx]
        predicted = prediction[:, feature_idx]
        denominator = np.abs(actual) + np.abs(predicted)
        smape = np.mean(
            np.where(
                denominator == 0,
                0.0,
                2.0 * np.abs(actual - predicted)
                / np.maximum(denominator, 1e-12),
            )
        ) * 100.0

        rows.append({
            "horizon_steps": int(horizon_steps),
            "horizon_seconds": int(round(horizon_steps * step_seconds)),
            "feature": feature_name,
            "model": name,
            "run": int(run),
            "MAE": float(mean_absolute_error(actual, predicted)),
            "RMSE": float(mean_squared_error(actual, predicted) ** 0.5),
            "sMAPE_percent": float(smape),
        })
    return rows


def fit_model(model, X_train, y_train, X_val, y_val, seed):
    seed_all(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    train_loader = DataLoader(
        TensorDataset(torch.from_numpy(X_train), torch.from_numpy(y_train)),
        batch_size=int(C["batch_size"]), shuffle=True
    )
    val_loader = DataLoader(
        TensorDataset(torch.from_numpy(X_val), torch.from_numpy(y_val)),
        batch_size=int(C["batch_size"]), shuffle=False
    )
    optimizer = torch.optim.Adam(model.parameters(), lr=float(C["learning_rate"]))
    loss_fn = nn.MSELoss()
    best_loss, best_state = float("inf"), None
    for epoch in range(int(C["epochs"])):
        model.train()
        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            loss = loss_fn(model(xb), yb)
            loss.backward()
            optimizer.step()
        model.eval()
        losses = []
        with torch.no_grad():
            for xb, yb in val_loader:
                losses.append(loss_fn(model(xb.to(device)), yb.to(device)).item())
        val_loss = float(np.mean(losses))
        print(f"      Эпоха {epoch+1}/{C['epochs']}: val_loss={val_loss:.6f}")
        if val_loss < best_loss:
            best_loss = val_loss
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    if best_state is not None:
        model.load_state_dict(best_state)
    return model, device


def main():
    data_path = ROOT / "data/processed/selected_machine.csv"
    if not data_path.exists():
        raise FileNotFoundError(f"Не найден {data_path}")
    df = pd.read_csv(data_path)
    required = ["time_stamp"] + FEATS
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"В подготовленном CSV отсутствуют столбцы: {missing}")
    df = df[required].apply(pd.to_numeric, errors="coerce").dropna()
    df = df.sort_values("time_stamp").drop_duplicates("time_stamp").reset_index(drop=True)
    if len(df) < 500:
        raise ValueError("Недостаточно подготовленных наблюдений.")
    diffs = df.time_stamp.diff().dropna()
    step = float(diffs.value_counts().index[0])
    if not np.isfinite(step) or step <= 0:
        raise ValueError("Не удалось определить положительный шаг временного ряда.")

    n = len(df)
    train_end = int(n * float(C["train_ratio"]))
    val_end = int(n * (float(C["train_ratio"]) + float(C["validation_ratio"])))
    raw = df[FEATS].to_numpy(np.float32)
    scaler = MinMaxScaler().fit(raw[:train_end])
    scaled = scaler.transform(raw).astype(np.float32)
    timestamps = df.time_stamp.to_numpy()
    lookback = int(C["lookback"])
    out_rows, profiles = [], []

    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "figures").mkdir(exist_ok=True)
    (OUT / "tables").mkdir(exist_ok=True)

    for horizon in HORIZONS:
        horizon = int(horizon)
        if horizon < 1:
            raise ValueError("Все horizons_steps должны быть >= 1.")
        print(f"\n{'='*68}\nГОРИЗОНТ: {horizon} шагов ({horizon*step:g} секунд)\n{'='*68}")
        X, y, idx = make_windows(scaled, timestamps, lookback, horizon, step)
        train_mask = idx < train_end
        val_mask = (idx >= train_end) & (idx < val_end)
        test_mask = idx >= val_end
        Xtr, ytr = X[train_mask], y[train_mask]
        Xv, yv = X[val_mask], y[val_mask]
        Xte, yte = X[test_mask], y[test_mask]
        if min(len(Xtr), len(Xv), len(Xte)) == 0:
            raise ValueError(f"Пустая часть выборки для горизонта {horizon}.")
        y_true = scaler.inverse_transform(yte)

        # Baselines are fitted/evaluated separately for each forecast horizon.
        persistence = scaler.inverse_transform(Xte[:, -1, :])
        out_rows.extend(score_per_feature(
            "Persistence", y_true, persistence, 0, horizon, step, FEATS
        ))
        lr = LinearRegression().fit(Xtr.reshape(len(Xtr), -1), ytr)
        lr_pred = scaler.inverse_transform(lr.predict(Xte.reshape(len(Xte), -1)))
        out_rows.extend(score_per_feature(
            "LinearRegression", y_true, lr_pred, 0, horizon, step, FEATS
        ))

        predictions_for_plot = {"Persistence": persistence, "LinearRegression": lr_pred}
        for model_name in ["LSTM", "Transformer"]:
            for run in range(int(C["n_runs"])):
                seed = int(C["seed_base"]) + run
                seed_all(seed)
                if model_name == "LSTM":
                    model = LSTMForecaster(len(FEATS), int(C["hidden_size"]), int(C["num_layers"]))
                else:
                    model = TransformerForecaster(
                        len(FEATS), int(C["hidden_size"]),
                        int(C["transformer_heads"]), int(C["transformer_layers"])
                    )
                print(f"\nОбучение {model_name}, запуск {run+1}/{C['n_runs']}, seed={seed}")
                model, device = fit_model(model, Xtr, ytr, Xv, yv, seed)
                model.eval()
                with torch.no_grad():
                    pred = model(torch.from_numpy(Xte).to(device)).cpu().numpy()
                pred_original = scaler.inverse_transform(pred)
                out_rows.extend(score_per_feature(
                    model_name, y_true, pred_original, run + 1, horizon, step, FEATS
                ))
                if run == 0:
                    predictions_for_plot[model_name] = pred_original

        # Separate CPU plot for each horizon.
        cpu_idx = FEATS.index("cpu_util_percent") if "cpu_util_percent" in FEATS else 0
        count = min(300, len(y_true))
        plt.figure(figsize=(12, 5))
        plt.plot(y_true[:count, cpu_idx], label="Фактическое значение", linewidth=2)
        for name, pred in predictions_for_plot.items():
            plt.plot(pred[:count, cpu_idx], label=name, alpha=0.85)
        plt.xlabel("Наблюдение тестовой выборки")
        plt.ylabel("Загрузка CPU, %")
        plt.title(f"Прогноз загрузки CPU: горизонт {horizon*step:g} секунд")
        plt.legend()
        plt.tight_layout()
        plt.savefig(OUT / "figures" / f"cpu_forecast_{horizon}_steps.png", dpi=160)
        plt.close()

        profiles.append({
            "machine_id": C.get("machine_id"),
            "horizon_steps": horizon,
            "horizon_seconds": horizon * step,
            "lookback_steps": lookback,
            "lookback_seconds": lookback * step,
            "time_step_seconds": step,
            "train_windows": int(len(Xtr)),
            "validation_windows": int(len(Xv)),
            "test_windows": int(len(Xte)),
            "features": FEATS,
            "n_runs_per_neural_model": int(C["n_runs"]),
            "seeds": [int(C["seed_base"]) + i for i in range(int(C["n_runs"]))]
        })

    # Основные результаты: метрики для каждого признака отдельно.
    # Это исключает некорректное объединение показателей с разными единицами
    # измерения (например, процентов загрузки и сетевого трафика).
    results = pd.DataFrame(out_rows)
    results = results.sort_values(
        ["horizon_steps", "feature", "model", "run"]
    ).reset_index(drop=True)

    results.to_csv(
        OUT / "tables/metrics_by_feature_by_run.csv",
        index=False,
        encoding="utf-8-sig",
    )

    summary = results.groupby(
        ["horizon_steps", "horizon_seconds", "feature", "model"],
        sort=True,
    )[["MAE", "RMSE", "sMAPE_percent"]].agg(["mean", "std"]).reset_index()

    summary.to_csv(
        OUT / "tables/metrics_by_feature_summary.csv",
        index=False,
        encoding="utf-8-sig",
    )
    (OUT / "tables/experiment_profiles.json").write_text(
        json.dumps(profiles, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print("\nМНОГОГОРИЗОНТНЫЙ ЭКСПЕРИМЕНТ ЗАВЕРШЁН")
    print(f"Результаты: {OUT}")
    print(
        "\\nОсновные результаты сохранены отдельно по каждому признаку:"
        f"\\n{OUT / 'tables/metrics_by_feature_summary.csv'}"
    )
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
