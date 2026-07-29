"""Small MLflow PostgreSQL backend + artifact storage smoke test.

This verifies that MLflow can store run metadata in a PostgreSQL backend while
storing artifacts in the configured artifact root, such as AWS S3.

Required environment variables:
  MLFLOW_BACKEND_STORE_URI   postgresql://USER:PASSWORD@HOST:PORT/DB_NAME
  MLFLOW_ARTIFACT_ROOT       s3://bucket/path or another MLflow artifact URI

Optional environment variables:
  MLFLOW_EXPERIMENT_NAME     Defaults to Backend URI Smoke Test

For AWS S3 artifacts, also set AWS_ACCESS_KEY_ID, AWS_SECRET_ACCESS_KEY, and
AWS_DEFAULT_REGION.
"""

from __future__ import annotations

import json
import os
from datetime import datetime, timezone
from pathlib import Path

import mlflow
from mlflow.tracking import MlflowClient


ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "tmp" / "mlflow_backend_uri_test"
BACKEND_STORE_URI = os.environ.get("MLFLOW_BACKEND_STORE_URI")
ARTIFACT_ROOT = os.environ.get("MLFLOW_ARTIFACT_ROOT")
EXPERIMENT_NAME = os.environ.get("MLFLOW_EXPERIMENT_NAME", "Backend URI Smoke Test")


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
    backend_uri = require_env("MLFLOW_BACKEND_STORE_URI")
    artifact_root = require_env("MLFLOW_ARTIFACT_ROOT")
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    mlflow.set_tracking_uri(backend_uri)
    client = MlflowClient(tracking_uri=backend_uri)
    experiment_id = ensure_experiment(client, EXPERIMENT_NAME, artifact_root)

    payload = {
        "message": "MLflow PostgreSQL backend URI smoke test",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "backend_store_uri_set": True,
        "artifact_root": artifact_root,
    }
    artifact_file = OUT_DIR / "backend_uri_artifact_test.json"
    artifact_file.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    with mlflow.start_run(experiment_id=experiment_id, run_name="backend-uri-smoke-test") as run:
        mlflow.log_param("backend_store", "postgresql")
        mlflow.log_param("artifact_root", artifact_root)
        mlflow.log_metric("backend_uri_test", 1.0)
        mlflow.log_artifact(str(artifact_file), artifact_path="backend_uri_smoke_test")
        run_id = run.info.run_id

    run = client.get_run(run_id)
    print("\nMLflow backend URI smoke test completed.")
    print(f"Run ID: {run_id}")
    print(f"Tracking URI: {mlflow.get_tracking_uri()}")
    print(f"Run artifact URI: {run.info.artifact_uri}")
    print("Expected artifact: backend_uri_smoke_test/backend_uri_artifact_test.json")


if __name__ == "__main__":
    main()
