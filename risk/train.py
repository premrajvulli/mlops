"""Train, track and save a candidate without switching the running service."""

import argparse
import hashlib
import json
from pathlib import Path

import mlflow

from risk.data import sample
from risk.model import acceptable, train


def run(root, seed=42):
    root = Path(root).resolve()
    root.mkdir(parents=True, exist_ok=True)
    mlflow.set_tracking_uri("sqlite:///" + str(root / "tracking.db"))
    experiment = "deployment-risk"
    if mlflow.get_experiment_by_name(experiment) is None:
        mlflow.create_experiment(
            experiment, artifact_location=(root / "artifacts").as_uri()
        )
    mlflow.set_experiment(experiment)
    x, y = sample(seed=seed)
    digest = hashlib.sha256(x.tobytes() + y.tobytes()).hexdigest()
    model, results = train(x, y)
    with mlflow.start_run(run_name=f"release-risk-{seed}") as active:
        run_id = active.info.run_id
        model["run_id"] = run_id
        results["eligible"] = acceptable(results)
        mlflow.log_params(
            {
                "seed": seed,
                "rows": len(y),
                "dataset_sha256": digest,
                "threshold": model["threshold"],
                "split": "60-20-20",
                "miss_cost": 5,
            }
        )
        for name in ("candidate", "baseline"):
            mlflow.log_metrics({name + "_" + k: v for k, v in results[name].items()})
        mlflow.set_tag("eligible", str(results["eligible"]))
        folder = root / run_id
        folder.mkdir()
        for filename, obj in (("model.json", model), ("evaluation.json", results)):
            path = folder / filename
            path.write_text(json.dumps(obj, indent=2) + "\n")
            mlflow.log_artifact(str(path))
    (root / "latest").write_text(run_id)
    return run_id, results


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=42)
    run_id, out = run("runs", parser.parse_args().seed)
    print("Run", run_id)
    print(json.dumps(out, indent=2))
