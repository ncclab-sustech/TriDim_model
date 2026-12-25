# Verify the Full benchmark

Run these checks from the repository root.

```bash
python scripts/verify_reported_results.py
python release_audit/traceability_audit.py
python scripts/validate_release.py
python scripts/run_full_paper.py --dry-run
python scripts/smoke_test_models.py
```

The first two checks use the Python standard library to compare 40 test results with their logs and recompute the [summary](reported/full_summary.csv). The expected macro accuracy is **57.28%**.

The release check and launcher preview require PyYAML. They validate the eight configurations and reference splits and preview 40 runs. The smoke test uses PyTorch and synthetic CPU inputs to check the Full model, including the SEED configuration with 3,251,600 parameters. These checks require no EEG recordings or checkpoints.
