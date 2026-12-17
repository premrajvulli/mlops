"""Local, single-operator release pointer. Keep training independent from deployment."""

import argparse
import json
import re
from pathlib import Path

from risk.model import acceptable


def read_run(root, run_id):
    if not re.fullmatch(r"[0-9a-f]{32}", run_id):
        raise ValueError("Expected a local run ID")
    path = Path(root) / run_id
    model = json.loads((path / "model.json").read_text())
    results = json.loads((path / "evaluation.json").read_text())
    if model["run_id"] != run_id or not acceptable(results):
        raise ValueError("Run identity or quality gate failed")
    return model


def promote(root, run_id=None):
    root = Path(root)
    release = root / "release.json"
    old = json.loads(release.read_text()) if release.exists() else {}
    if run_id is None:
        run_id = old.get("previous")
        if not run_id:
            raise ValueError("No previous release")
    read_run(root, run_id)
    if old.get("current") == run_id:
        return run_id
    # Replace a complete file so a reader never gets half of a release.
    tmp = release.with_suffix(".tmp")
    tmp.write_text(json.dumps({"current": run_id, "previous": old.get("current")}))
    tmp.replace(release)
    return run_id


def load(root="runs"):
    current = json.loads((Path(root) / "release.json").read_text())["current"]
    return read_run(root, current)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("run_id", help="An approved run ID or rollback")
    arg = parser.parse_args().run_id
    print("Active run:", promote("runs", None if arg == "rollback" else arg))
