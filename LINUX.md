[Project](README.md)

# Single-server runbook

Use an unprivileged user and a persistent working directory. No GPU, container daemon or cloud account is required. Confirm `python3.12 -V`, `df -h .` and `free -h` before installing. If Python is missing the venv module, install the matching venv package through your Linux distribution.

## Storage and access

Training stores run metadata in `runs/tracking.db` and MLflow artifacts under `runs/artifacts/`. A separate directory per run contains the portable JSON model and its evaluation. The MLflow experiment records an absolute artifact URI. Keep the directory fixed after creating it. Stop writers and back up the entire runs folder before moving or restoring it.

The local pointer `runs/release.json` records current and previous IDs. Only a trusted operator should be able to edit this folder. The model is numeric JSON. Anyone who can replace it and the metrics can still tamper with the result. Use signed immutable artifacts and independent approvals for a real deployment.

Keep both services on loopback. From a laptop, substitute your own host in the tunnel command below.

```bash
ssh -N -L 5051:127.0.0.1:5051 -L 8011:127.0.0.1:8011 user@your-linux-host
```

The Python package and [tracking launcher](tracking.sh) disable MLflow telemetry. No hosted tracking credentials are needed. See the [MLflow tracking server guide](https://mlflow.org/docs/latest/tracking/server/).

## Release drill

1. Record the current ID from `curl -fsS http://127.0.0.1:8011/health`.
2. Run `python -m risk.train --seed 43` and inspect the new evaluation. The old server still returns the previous ID.
3. Use `python -m risk.release "$(cat runs/latest)"`, stop the API and start it again with the same command. Verify the new ID and score a known payload.
4. Run `python -m risk.release rollback`. Restart the API and check that the original ID returned. Rollback is unavailable until two distinct approved runs exist.

Changing the pointer is atomic for a single writer. A running API reads the pointer at startup. With multiple workers, coordinate rolling restarts and expose the model ID in every prediction.

## Failure diagnosis

| Symptom | First check | Next action |
| --- | --- | --- |
| Missing release file | Inspect the working directory and evaluation | Promote an eligible run before starting the API |
| UI shows no runs | Compare backend URI and current folder | Start tracking from this repository using the launcher |
| 422 from the API | Inspect field names, ranges and JSON types | Send a boolean for config_changed and a number for uncovered_pct |
| Port in use | Inspect `ss -ltn` | Select an unused loopback port and adjust the tunnel |
| Feature shift | Check collection and release mix | Compare later labels by slice before changing the model |

The dependency snapshot targets Linux with Python 3.12. Direct inputs live in [requirements.in](requirements.in). Test upgrades in a fresh environment before replacing [requirements.txt](requirements.txt).
