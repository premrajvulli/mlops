"""Feature shift measured in training standard deviations."""

import json

from risk.data import sample
from risk.release import load


def shifts(model, features):
    distances = abs(features.mean(axis=0) - model["mean"]) / model["scale"]
    return {
        name: round(float(d), 3)
        for name, d in zip(model["features"], distances)
        if d >= 0.5
    }


if __name__ == "__main__":
    model = load()
    for changed in [False, True]:
        batch, _ = sample(500, seed=100, shift=changed)
        print(
            json.dumps(
                {"shift_injected": changed, "review_features": shifts(model, batch)}
            )
        )
