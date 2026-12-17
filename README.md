# MLOps on Linux • Which deployments need a second look?

A release with a recent failure is a good candidate for review. Can a small classifier catch more risky changes without burying the team in false alarms?

This lab generates synthetic deployment records, trains a logistic regression, tracks runs in MLflow and serves an approved version through FastAPI. The score is advisory. No deployment is blocked or executed.

**Start here** — [Measured results](RESULTS.md) · [Linux runbook](LINUX.md) · [Learning path](LESSONS.md) · [Tests](test_pipeline.py)

```mermaid
flowchart TD
  A[Synthetic release history] --> B[Validate and split by order]
  B --> C[Train and select threshold]
  C --> D[Compare with baseline]
  D --> E[MLflow run and artifacts]
  E --> F{Eligible and promoted?}
  F -->|Yes| G[Local release pointer]
  F -->|No| H[Keep current release]
  G --> I[FastAPI scoring]
  G --> J[Check incoming feature shift]
```

## Reproduce on Linux

Use Python 3.12 with venv installed. Run from this repo’s root. A CPU is enough. Initial installation needs package access.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest discover -v
python -m risk.train --seed 42
cat "runs/$(cat runs/latest)/evaluation.json"
```

Review cost, recall and the number of extra reviews. If the trade-off is acceptable for this exercise, promote that run.

```bash
python -m risk.release "$(cat runs/latest)"
python -m risk.monitor
python -m uvicorn risk.api:create_app --factory --host 127.0.0.1 --port 8011
```

In a second terminal, from the same folder, test the service and open the tracking UI.

```bash
source .venv/bin/activate
curl -fsS http://127.0.0.1:8011/health
curl -fsS http://127.0.0.1:8011/predict -H 'Content-Type: application/json' -d '{"changed_files":18,"recent_failures":1,"uncovered_pct":20.0,"config_changed":true}'
bash tracking.sh
```

Open [MLflow](http://127.0.0.1:5051) and select **deployment-risk**. The API is on 8011 and tracking is on 5051. Stop each foreground process with Ctrl+C.

## Read the code in order

| Module | Question |
| --- | --- |
| [Data](risk/data.py) | What can we know before a release begins? |
| [Model](risk/model.py) | How do we choose a threshold without tuning on the test set? |
| [Tracking](risk/train.py) | Which data, model and metrics produced this result? |
| [Release](risk/release.py) | What keeps a bad run from replacing the current version? |
| [API](risk/api.py) | Which inputs are accepted and how do users identify a version? |
| [Monitoring](risk/monitor.py) | Which input changed and what still needs investigation? |

The project uses the lifecycle in [Made With ML](https://madewithml.com/courses/mlops/) as a learning reference. The deployment-risk scenario, code and exercises are original. This single-host lab uses a local release file, with experiment tracking and artifact storage in MLflow. It does not implement a hosted registry or a production approval service.
