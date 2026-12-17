"""Deployment risk lab."""

import os

# Keep the lab local, including MLflow's background telemetry.
os.environ["MLFLOW_DISABLE_TELEMETRY"] = "true"
os.environ["DO_NOT_TRACK"] = "true"
