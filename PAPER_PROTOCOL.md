# TriDim Full benchmark

The Full model uses **17, 42, 43, 44 and 45** as split and initialization seeds on each of [eight datasets](data/datasets.csv). The [40 training logs](logs/full_5seeds/) correspond to the runs in the [results table](README.md#full-results).

## Splits and evaluation

- The nominal train, validation and test ratio is 8:1:1. The split unit is the participant for seven datasets and the recording for SleepEDF.
- The launcher builds SEED-V and SleepEDF splits in the local sample order. SleepEDF uses up to 40 training epochs per recording and sleep stage. Validation and test sets keep all eligible epochs.
- The [reference indices](configs/splits/) for seeds 42 and 43 on SEED-V and SleepEDF assume the original sample order. The logs include split fingerprints and sample counts for all five seeds.
- Each run selects the checkpoint with the highest validation accuracy and evaluates it on the held-out test set.
- Each dataset reports mean accuracy and sample standard deviation over five runs. The unweighted mean of the eight dataset means is **57.28%**.

## Reproduction

Follow the [installation and data instructions](README.md#installation). Preview the jobs, then train on the allocated GPUs.

```bash
python scripts/run_full_paper.py --dry-run
python scripts/run_full_paper.py --gpus 0 1 2 3
```

The [configuration files](configs/paper/full/) specify the training settings. Each run has a separate output directory under `runs/`. The [validation commands](VALIDATION.md) check the published logs and metrics without retraining.
