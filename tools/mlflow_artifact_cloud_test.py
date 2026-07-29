"""Small MLflow artifact storage smoke test.

This verifies that MLflow can store artifacts in the external artifact root
before the full model logging pipeline is run.

Required environment variables:
  MLFLOW_ARTIFACT_ROOT   s3://bucket/path, gs://bucket/path, or another MLflow artifact URI

Optional environment variables:
  MLFLOW_TRACKING_URI    Defaults to a local SQLite DB under ./mlruns_cloud_test
  MLFLOW_EXPERIMENT_NAME Defaults to Cloud Artifact Smoke Test

AWS S3 also needs AWS_ACCESS_KEY_ID, AWS_SECRET_ACCESS_KEY, and AWS_DEFAULT_REGION.
Google Cloud Storage needs its normal application credentials setup.
"""

from __future__ import annotations

import json
import os
from datetime import datetime, timezone
from pathlib import Path

import mlflow
from mlflow.tracking import MlflowClient


ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "tmp" / "mlflow_artifact_cloud_test"
ARTIFACT_ROOT = os.environ.get("MLFLOW_ARTIFACT_ROOT")
TRACKING_URI = os.environ.get(
    "MLFLOW_TRACKING_URI",
    f"sqlite:///{(OUT_DIR / 'mlflow_cloud_test.db').as_posix()}",
)
EXPERIMENT_NAME = os.environ.get("MLFLOW_EXPERIMENT_NAME", "Cloud Artifact Smoke Test")


def require_env(name: str) -> str:
    value = os.environ.get(name)
    if not value:
        raise SystemExit(f"Missing required environment variable: {name}")
    return value


def ensure_experiment(client: MlflowClient, name: str, artifact_root: str) -> str:
    experiment = client.get_experiment_by_name(name)
    if experiment is not None:
        print(f"Using existing experiment: {name}")
        print(f"Existing artifact location: {experiment.artifact_location}")
        return experiment.experiment_id

    experiment_id = client.create_experiment(name=name, artifact_location=artifact_root)
    print(f"Created experiment: {name}")
    print(f"Artifact location: {artifact_root}")
    return experiment_id


def main() -> None:
    artifact_root = require_env("MLFLOW_ARTIFACT_ROOT")
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    mlflow.set_tracking_uri(TRACKING_URI)
    client = MlflowClient(tracking_uri=TRACKING_URI)
    experiment_id = ensure_experiment(client, EXPERIMENT_NAME, artifact_root)

    payload = {
        "message": "MLflow cloud artifact smoke test",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "tracking_uri": TRACKING_URI,
        "artifact_root": artifact_root,
    }
    artifact_file = OUT_DIR / "artifact_test.json"
    artifact_file.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    with mlflow.start_run(experiment_id=experiment_id, run_name="cloud-artifact-smoke-test") as run:
        mlflow.log_param("artifact_root", artifact_root)
        mlflow.log_metric("artifact_test", 1.0)
        mlflow.log_artifact(str(artifact_file), artifact_path="smoke_test")
        run_id = run.info.run_id

    run = client.get_run(run_id)
    print("\nMLflow artifact smoke test completed.")
    print(f"Run ID: {run_id}")
    print(f"Run artifact URI: {run.info.artifact_uri}")
    print("Expected artifact: smoke_test/artifact_test.json")


if __name__ == "__main__":
    main()
