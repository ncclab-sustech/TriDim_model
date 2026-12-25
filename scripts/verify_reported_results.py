"""Verify the five-seed Full results with the Python standard library."""
import hashlib
import json
import re
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main():
    protocol = json.loads((ROOT / "reported/protocol.json").read_text(encoding="utf-8"))
    records = json.loads((ROOT / "reported/full_40_runs.json").read_text(encoding="utf-8"))
    seeds = protocol["seeds"]
    assert seeds == [17, 42, 43, 44, 45]
    expected = {(ds, seed) for ds in protocol["configs"] for seed in seeds}
    assert len(records) == len(expected) == 40
    assert {(r["dataset"], r["seed"]) for r in records} == expected
    for r in records:
        ds, seed = r["dataset"], r["seed"]
        assert r["model"] == protocol["model"] and r["config"] == protocol["configs"][ds]
        assert r["log_file"] == f"logs/full_5seeds/{ds}_seed{seed}.log"
        path = ROOT / r["log_file"]
        raw = path.read_bytes()
        assert hashlib.sha256(raw).hexdigest() == r["log_sha256"], path
        log = raw.decode("utf-8")
        assert f"tridim_{ds}_" in log and f"_seed_{seed}_" in log, path
        scores = re.findall(r"^Test results ---.*?Accuracy: ([0-9.]+).*?F1: ([0-9.]+)", log, re.M)
        assert len(scores) == 1, path
        acc, f1 = map(float, scores[0])
        assert 0 <= acc <= 1 and acc == r["test_accuracy"], path
        assert 0 <= f1 <= 1 and f1 == r["test_f1"], path

    means = []
    for ds in protocol["configs"]:
        values = [r["test_accuracy"] * 100 for r in records if r["dataset"] == ds]
        means.append(statistics.mean(values))
        print(f"{ds}: {means[-1]:.2f} +/- {statistics.stdev(values):.2f}%")
    macro = statistics.mean(means)
    assert abs(macro - protocol["macro_accuracy_percent"]) < 1e-10
    assert round(macro, 2) == 57.28
    print(f"Full, eight-dataset macro average: {macro:.2f}%")
    hashes = json.loads((ROOT / "release_sha256.json").read_text(encoding="utf-8"))
    for rel, digest in hashes.items():
        assert hashlib.sha256((ROOT / rel).read_bytes()).hexdigest() == digest, rel
    print("Verified 40 logs and release file hashes.")


if __name__ == "__main__":
    main()
