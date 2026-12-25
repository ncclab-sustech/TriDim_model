#!/usr/bin/env python3
"""Check the five-seed Full release without EEG recordings or training."""
import hashlib
import json
from pathlib import Path
import runpy

import yaml

ROOT = Path(__file__).resolve().parents[1]


def main():
    protocol = json.loads((ROOT / "reported/protocol.json").read_text(encoding="utf-8"))
    datasets = {"AD65", "BCIC2A", "FACED_new", "Physionet_MI", "SEED", "SEED_V", "SHU", "SleepEDF_full"}
    assert set(protocol["configs"]) == datasets, "Unexpected dataset registry"
    assert protocol["model"] == "tridim" and protocol["seeds"] == [17, 42, 43, 44, 45]
    registered = {ROOT / rel for rel in protocol["configs"].values()}
    assert registered == set((ROOT / "configs/paper/full").glob("*.yaml")), "Unregistered or missing configuration"
    for dataset, rel in protocol["configs"].items():
        cfg = yaml.safe_load((ROOT / rel).read_text(encoding="utf-8"))
        params = cfg["params"]
        assert cfg["dataset"] == dataset and params["model"] == protocol["model"], dataset
        assert params["seeds"] == protocol["seeds"] and params["itr"] == len(protocol["seeds"]), dataset
        assert params["seed"] == params["seed_start"] == protocol["seeds"][0], dataset
        assert params["train_ratio"] == .8 and params["val_ratio"] == .1, dataset
        assert params["select_metric"] == "Accuracy" and params["renormalize_axis_fusion"], dataset
        external = dataset in {"SEED_V", "SleepEDF_full"}
        assert params["split_mode"] == ("external_manifest" if external else "stratified_random"), dataset
        for mapping in (cfg, params):
            for key in ("electrode_csv", "canonical_channel_coord_path", "input_channel_coord_path"):
                if mapping.get(key):
                    path = (ROOT / mapping[key]).resolve()
                    assert path.is_relative_to(ROOT) and path.is_file(), (dataset, key)

    # The launcher builds splits locally. Compare the retained reference indices
    # with the fingerprints in the corresponding training logs.
    references = {
        "SEED_V": "SEED_V_10s_benchmark_seed_{seed}.json",
        "SleepEDF_full": "SleepEDF_full_senior_seed_{seed}_downsample_t40.json",
    }
    for dataset, template in references.items():
        for seed in (42, 43):
            path = ROOT / "configs/splits" / template.format(seed=seed)
            manifest = json.loads(path.read_text(encoding="utf-8"))
            assert manifest["seed"] == seed, path
            splits = manifest["splits"]
            seen = set()
            for name in ("train", "val", "test"):
                values = splits[name]
                assert values and all(type(i) is int and i >= 0 for i in values), path
                assert len(values) == len(set(values)) and seen.isdisjoint(values), (path, name)
                seen.update(values)
            payload = {"mode": "external_manifest", "seed": seed, **splits}
            digest = hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
            log = ROOT / "logs/full_5seeds" / f"{dataset}_seed{seed}.log"
            assert f"seed={seed} sha256={digest} " in log.read_text(encoding="utf-8"), path
    runpy.run_path(str(ROOT / "scripts/verify_reported_results.py"), run_name="__main__")
    print("PASS: 8 dataset configurations and 4 reference splits verified.")


if __name__ == "__main__":
    main()
