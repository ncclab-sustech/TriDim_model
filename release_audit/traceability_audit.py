#!/usr/bin/env python3
"""Check dataset means and sample standard deviations against the five-seed logs."""
import csv
import json
from pathlib import Path
import runpy
import statistics

ROOT = Path(__file__).resolve().parents[1]


def main():
    runpy.run_path(str(ROOT / "scripts/verify_reported_results.py"), run_name="__main__")
    records = json.loads((ROOT / "reported/full_40_runs.json").read_text(encoding="utf-8"))
    protocol = json.loads((ROOT / "reported/protocol.json").read_text(encoding="utf-8"))
    with (ROOT / "reported/full_summary.csv").open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == len(protocol["configs"])
    assert {r["dataset"] for r in rows} == set(protocol["configs"])
    deviations = []
    for row in rows:
        values = [r["test_accuracy"] * 100 for r in records if r["dataset"] == row["dataset"]]
        assert sorted(map(int, row["seeds"].split(";"))) == protocol["seeds"]
        for column, expected in (("accuracy_mean_percent", statistics.mean(values)), ("sample_std_percent", statistics.stdev(values))):
            delta = abs(float(row[column]) - expected)
            assert delta < 1e-6, (row["dataset"], column, delta)
            deviations.append(delta)
    print(f"PASS: Full summary matches {len(records)} records. Maximum deviation {max(deviations):.3g} percentage points.")


if __name__ == "__main__":
    main()
