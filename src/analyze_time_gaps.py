
import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
FILE = ROOT / "data/processed/selected_machine.csv"
OUT = ROOT / "results/tables"

data = pd.read_csv(FILE)
diffs = data["time_stamp"].diff().dropna()

step = 10.0
gap_events = diffs[diffs > step]

report = {
    "observed_intervals": int(len(diffs)),
    "intervals_of_10_seconds": int((diffs == step).sum()),
    "intervals_longer_than_10_seconds": int(len(gap_events)),
    "expected_observations": int(
        (data["time_stamp"].iloc[-1] - data["time_stamp"].iloc[0]) / step
    ) + 1,
    "actual_observations": int(len(data)),
    "missing_expected_observations": int(
        round(
            (data["time_stamp"].iloc[-1] - data["time_stamp"].iloc[0]) / step
        ) + 1 - len(data)
    ),
    "maximum_interval_seconds": float(diffs.max()),
    "intervals_not_multiple_of_10": int((diffs % step != 0).sum()),
}

print("=" * 60)
print("АНАЛИЗ ВРЕМЕННЫХ ПРОПУСКОВ")
print("=" * 60)

for key, value in report.items():
    print(f"{key}: {value}")

print("\nРАСПРЕДЕЛЕНИЕ ИНТЕРВАЛОВ:")
print(diffs.value_counts().sort_index().head(20).to_string())

print("\n10 САМЫХ БОЛЬШИХ РАЗРЫВОВ:")
print(gap_events.sort_values(ascending=False).head(10).to_string())

OUT.mkdir(parents=True, exist_ok=True)

(OUT / "time_gaps_analysis.json").write_text(
    json.dumps(report, ensure_ascii=False, indent=2),
    encoding="utf-8"
)

print("\nОтчёт сохранён:", OUT / "time_gaps_analysis.json")
