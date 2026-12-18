
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
CONFIG = json.loads(
    (ROOT / "config" / "settings.json").read_text(encoding="utf-8")
)

FILE = ROOT / CONFIG["input_file"]
MACHINE_ID = "m_694"
CHUNK_SIZE = 300_000

COLUMNS = [
    "machine_id",
    "time_stamp",
    "cpu_util_percent",
    "mem_util_percent",
    "mem_gps",
    "mkpi",
    "net_in",
    "net_out",
    "disk_io_percent",
]

FEATURES = [
    "cpu_util_percent",
    "mem_util_percent",
    "net_in",
    "net_out",
    "disk_io_percent",
]

PERCENT_FEATURES = [
    "cpu_util_percent",
    "mem_util_percent",
    "disk_io_percent",
]


def main():
    print("=" * 65)
    print("ПРОФИЛИРОВАНИЕ ВРЕМЕННОГО РЯДА ALIBABA CLUSTER TRACE")
    print("=" * 65)
    print(f"Выбранная машина: {MACHINE_ID}")
    print("Чтение файла блоками...")

    parts = []

    for chunk_number, chunk in enumerate(
        pd.read_csv(
            FILE,
            header=None,
            names=COLUMNS,
            usecols=[0, 1, 2, 3, 6, 7, 8],
            chunksize=CHUNK_SIZE,
            dtype={"machine_id": "string"},
        ),
        start=1,
    ):
        selected = chunk[chunk["machine_id"] == MACHINE_ID].copy()

        if selected.empty:
            continue

        for column in ["time_stamp"] + FEATURES:
            selected[column] = pd.to_numeric(
                selected[column], errors="coerce"
            )

        for column in PERCENT_FEATURES:
            selected.loc[
                ~selected[column].between(0, 100), column
            ] = np.nan

        selected = selected.dropna(
            subset=["time_stamp"] + FEATURES
        )

        if not selected.empty:
            parts.append(selected[["time_stamp"] + FEATURES])

        if chunk_number % 100 == 0:
            print(f"Обработано блоков: {chunk_number}")

    if not parts:
        raise RuntimeError("Для выбранной машины не найдены данные.")

    data = pd.concat(parts, ignore_index=True)
    data = data.sort_values("time_stamp")
    data = data.drop_duplicates("time_stamp", keep="last")
    data = data.reset_index(drop=True)

    diffs = data["time_stamp"].diff().dropna()
    step_counts = diffs.value_counts()

    if step_counts.empty:
        raise RuntimeError("Недостаточно временных меток.")

    most_common_step = float(step_counts.index[0])
    regular_share = float((diffs == most_common_step).mean())

    profile = {
        "dataset": "Alibaba Cluster Trace v2018",
        "machine_id": MACHINE_ID,
        "valid_observations": int(len(data)),
        "timestamp_start_seconds": float(data.time_stamp.min()),
        "timestamp_end_seconds": float(data.time_stamp.max()),
        "most_common_step_seconds": most_common_step,
        "regular_intervals_share": regular_share,
        "duplicate_timestamps_removed": int(
            sum(len(part) for part in parts) - len(data)
        ),
        "features": FEATURES,
        "feature_statistics": {},
    }

    for column in FEATURES:
        profile["feature_statistics"][column] = {
            "mean": float(data[column].mean()),
            "std": float(data[column].std()),
            "min": float(data[column].min()),
            "max": float(data[column].max()),
        }

    output = ROOT / "results" / "tables"
    output.mkdir(parents=True, exist_ok=True)

    (output / "selected_machine_profile.json").write_text(
        json.dumps(profile, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    data.to_csv(
        ROOT / "data" / "processed" / "selected_machine.csv",
        index=False,
        encoding="utf-8-sig",
    )

    print("\nРЕЗУЛЬТАТЫ ПРОФИЛИРОВАНИЯ")
    print("-" * 65)
    print(f"Машина: {MACHINE_ID}")
    print(f"Валидных наблюдений: {len(data):,}")
    print(f"Начало временного ряда: {data.time_stamp.min()}")
    print(f"Конец временного ряда: {data.time_stamp.max()}")
    print(f"Наиболее частый шаг: {most_common_step} секунд")
    print(f"Доля интервалов с этим шагом: {regular_share:.2%}")

    print("\nСТАТИСТИКИ МЕТРИК")
    print(data[FEATURES].describe().round(3).to_string())

    print("\nПрофиль сохранён:")
    print(output / "selected_machine_profile.json")
    print("Очищенный ряд сохранён:")
    print(ROOT / "data" / "processed" / "selected_machine.csv")


if __name__ == "__main__":
    main()
