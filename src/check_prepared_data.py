
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler

ROOT = Path(__file__).resolve().parents[1]
CONFIG = json.loads(
    (ROOT / "config/settings.json").read_text(encoding="utf-8")
)

DATA_FILE = ROOT / "data/processed/selected_machine.csv"
OUTPUT_DIR = ROOT / "results/tables"

FEATURES = CONFIG["features"]
LOOKBACK = int(CONFIG["lookback"])
HORIZON = int(CONFIG["horizon"])

print("=" * 60)
print("ПРОВЕРКА ПОДГОТОВКИ ДАННЫХ")
print("=" * 60)

if not DATA_FILE.exists():
    raise FileNotFoundError(
        f"Не найден файл подготовленных данных: {DATA_FILE}"
    )

data = pd.read_csv(DATA_FILE)

required_columns = ["time_stamp"] + FEATURES
missing_columns = [
    column for column in required_columns
    if column not in data.columns
]
if missing_columns:
    raise ValueError(f"В файле отсутствуют столбцы: {missing_columns}")

data = data.dropna(subset=required_columns)
data = data.sort_values("time_stamp")
data = data.drop_duplicates("time_stamp").reset_index(drop=True)

timestamps = data["time_stamp"].to_numpy(dtype=np.float64)
values = data[FEATURES].to_numpy(dtype=np.float32)

diffs = np.diff(timestamps)
step = float(pd.Series(diffs).mode().iloc[0])

n = len(data)
train_end = int(n * CONFIG["train_ratio"])
val_end = int(
    n * (CONFIG["train_ratio"] + CONFIG["validation_ratio"])
)

scaler = MinMaxScaler().fit(values[:train_end])
scaled = scaler.transform(values).astype(np.float32)

X_counts = {"train": 0, "validation": 0, "test": 0}
excluded = 0

last_start = n - LOOKBACK - HORIZON + 1

for i in range(last_start):
    target_idx = i + LOOKBACK + HORIZON - 1
    intervals = np.diff(timestamps[i:target_idx + 1])

    if not np.all(np.isclose(intervals, step)):
        excluded += 1
        continue

    if target_idx < train_end:
        X_counts["train"] += 1
    elif target_idx < val_end:
        X_counts["validation"] += 1
    else:
        X_counts["test"] += 1

possible = max(0, last_start)

report = {
    "machine_id": CONFIG.get("machine_id"),
    "observations": n,
    "time_step_seconds": step,
    "lookback": LOOKBACK,
    "horizon": HORIZON,
    "train_rows": train_end,
    "validation_rows": val_end - train_end,
    "test_rows": n - val_end,
    "possible_windows_before_gap_filter": possible,
    "excluded_windows_due_to_gaps": excluded,
    "valid_windows": sum(X_counts.values()),
    "train_windows": X_counts["train"],
    "validation_windows": X_counts["validation"],
    "test_windows": X_counts["test"],
    "features": FEATURES,
    "scaler_fitted_on_train_only": True
}

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
output_file = OUTPUT_DIR / "prepared_data_check.json"
output_file.write_text(
    json.dumps(report, ensure_ascii=False, indent=2),
    encoding="utf-8"
)

print(f"Машина: {report['machine_id']}")
print(f"Исходных наблюдений: {n}")
print(f"Шаг временного ряда: {step} секунд")
print(f"Возможных окон до фильтрации: {possible}")
print(f"Исключено окон из-за разрывов: {excluded}")
print(f"Всего допустимых окон: {report['valid_windows']}")
print()
print("РАЗДЕЛЕНИЕ ВЫБОРОК:")
print(f"Train:      {X_counts['train']}")
print(f"Validation: {X_counts['validation']}")
print(f"Test:       {X_counts['test']}")
print()
print("Отчёт сохранён:", output_file)
print("=" * 60)
