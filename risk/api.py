"""Serve one approved local model per process. Restart after promotion."""

from fastapi import FastAPI
from pydantic import BaseModel, ConfigDict, Field

from risk.data import FEATURES
from risk.model import probability
from risk.release import load


class Release(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    changed_files: int = Field(ge=0, le=100000)
    recent_failures: int = Field(ge=0, le=10000)
    uncovered_pct: float = Field(ge=0, le=100, allow_inf_nan=False)
    config_changed: bool


def create_app(root="runs"):
    model = load(root)
    api = FastAPI(title="Deployment review lab")

    @api.get("/health")
    def health():
        return {"run_id": model["run_id"], "ready": True}

    @api.post("/predict")
    def predict(release: Release):
        row = [float(getattr(release, k)) for k in FEATURES]
        p = float(probability(model, row))
        return {
            "run_id": model["run_id"],
            "probability": round(p, 6),
            "threshold": model["threshold"],
            "review": p >= model["threshold"],
        }

    return api
