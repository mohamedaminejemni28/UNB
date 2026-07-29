"""Log Young/Old XGBoost artifacts to MLflow/S3.

Required for S3 artifact storage:
  MLFLOW_ARTIFACT_ROOT=s3://bucket/path

Optional:
  MLFLOW_TRACKING_URI defaults to a shared local SQLite DB
  MLFLOW_EXPERIMENT_NAME defaults to Young_Old_S3
"""

from __future__ import annotations

import os
from pathlib import Path

import mlflow
import numpy as np
import pandas as pd
from mlflow.tracking import MlflowClient


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MLFLOW_DB = PROJECT_ROOT / "mlflow_young_old_s3.db"
TRACKING_URI = os.environ.get("MLFLOW_TRACKING_URI", f"sqlite:///{DEFAULT_MLFLOW_DB.as_posix()}")
ARTIFACT_ROOT = os.environ.get("MLFLOW_ARTIFACT_ROOT")
EXPERIMENT_NAME = os.environ.get("MLFLOW_EXPERIMENT_NAME", "Young_Old_S3")
SPEEDS = ["normal", "fast", "slow", "very-fast", "very-slow"]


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


def safe_int(value, default=None):
    try:
        if pd.isna(value):
            return default
        return int(float(value))
    except Exception:
        return default


def safe_float(value, default=None):
    try:
        if pd.isna(value):
            return default
        value = float(value)
        if not np.isfinite(value):
            return default
        return value
    except Exception:
        return default


def log_param_safe(name: str, value) -> None:
    if value is None:
        return
    value = str(value)
    if len(value) > 500:
        value = value[:500] + "..."
    mlflow.log_param(name, value)


def log_metric_safe(name: str, value) -> None:
    value = safe_float(value)
    if value is not None:
        mlflow.log_metric(name, value)


def log_file(path: Path, artifact_folder: str) -> bool:
    if path.exists():
        mlflow.log_artifact(str(path), artifact_path=artifact_folder)
        print(f"Logged file: {path}")
        return True

    print(f"Skipped missing file: {path}")
    return False


def log_folder(folder: Path, artifact_folder: str) -> int:
    if not folder.exists():
        print(f"Folder not found: {folder}")
        return 0

    extensions = {".png", ".jpg", ".jpeg", ".xlsx", ".xls", ".csv", ".txt", ".json", ".pkl", ".joblib"}
    logged = 0

    for file_path in folder.rglob("*"):
        if not file_path.is_file() or file_path.suffix.lower() not in extensions:
            continue
        mlflow.log_artifact(str(file_path), artifact_path=artifact_folder)
        print(f"Logged folder file: {file_path}")
        logged += 1

    print(f"Total files logged from {folder}: {logged}")
    return logged


def read_top3_file(file_path: Path):
    if not file_path.exists():
        print(f"Top3 file not found: {file_path}")
        return None

    excel = pd.ExcelFile(file_path)
    sheet_name = excel.sheet_names[0]
    df = pd.read_excel(file_path, sheet_name=sheet_name)
    print(f"Loaded Top3 file: {file_path}")
    print(f"Sheet used: {sheet_name}")
    return df


def get_cv_column(df):
    if "CV_accuracy" in df.columns:
        return "CV_accuracy"
    if "CV_Accuracy" in df.columns:
        return "CV_Accuracy"
    return None


def log_top3_metrics(df_top3, speed: str) -> None:
    if df_top3 is None or df_top3.empty:
        print(f"No Top3 data available for {speed}")
        return

    prefix = f"xgboost_{speed.replace('-', '_')}"
    cv_col = get_cv_column(df_top3)
    best_row = df_top3.iloc[0]

    log_param_safe(f"{prefix}_best_model_name", best_row.get("Name_Model", ""))
    log_param_safe(f"{prefix}_best_num_features", safe_int(best_row.get("#Features", 0), 0))

    for param in ["n_estimators", "max_depth", "learning_rate", "subsample", "colsample_bytree", "Random_State", "Features"]:
        if param in df_top3.columns:
            log_param_safe(f"{prefix}_best_{param}", best_row.get(param, ""))

    if cv_col is not None:
        log_metric_safe(f"{prefix}_best_CV_accuracy", best_row.get(cv_col, None))

    for metric in ["Test_Accuracy", "Sensitivity", "Specificity", "F1", "MCC", "NPV", "PPV", "Likelihood_Ratio"]:
        if metric in df_top3.columns:
            log_metric_safe(f"{prefix}_best_{metric}", best_row.get(metric, None))


def log_test_class_counts(test_file: Path, speed: str) -> None:
    if not test_file.exists():
        print(f"Test file not found for class counts: {test_file}")
        return

    excel = pd.ExcelFile(test_file)
    frames = []
    for sheet_name in excel.sheet_names:
        df = pd.read_excel(test_file, sheet_name=sheet_name)
        df["Sheet"] = sheet_name
        frames.append(df)

    df_all = pd.concat(frames, ignore_index=True)
    if "Group" not in df_all.columns:
        print(f"Group column not found in test file: {test_file}")
        return

    counts = df_all["Group"].value_counts().to_dict()
    prefix = f"xgboost_{speed.replace('-', '_')}"
    for group_value, count in counts.items():
        log_param_safe(f"{prefix}_test_class_count_{group_value}", int(count))
    log_param_safe(f"{prefix}_test_class_counts", counts)
    print(f"{speed} test class counts: {counts}")


def speed_files(speed: str) -> dict[str, Path]:
    result_dir = PROJECT_ROOT / "results" / "young-old" / speed
    return {
        "config": PROJECT_ROOT / "configs" / f"config_young_old_2024_{speed.replace('-', '_')}.yaml",
        "phase1_JA_TS": result_dir / "young_old_2024_JA_TS_features.xlsx",
        "phase2_NH_correlated": result_dir / "young_old_2024_NH_correlated_features.xlsx",
        "train_file": result_dir / "young_old_2024_train.xlsx",
        "test_file": result_dir / "young_old_2024_test.xlsx",
        "sfs_results": result_dir / "young_old_2024_phase4_1_SFS_results_XGBoost.xlsx",
        "step2_results": result_dir / "young_old_2024_Step_2_Results_XGBoost.xlsx",
        "scores": result_dir / "young_old_2024_Scores_XGBoost.xlsx",
        "scores_top3": result_dir / "young_old_2024_Scores_XGBoost_Top3.xlsx",
        "time_stats": result_dir / "young_old_2024_XGBoost_time_variable_stats.xlsx",
    }


def main() -> None:
    artifact_root = require_env("MLFLOW_ARTIFACT_ROOT")
    mlflow.set_tracking_uri(TRACKING_URI)
    client = MlflowClient(tracking_uri=TRACKING_URI)
    experiment_id = ensure_experiment(client, EXPERIMENT_NAME, artifact_root)

    with mlflow.start_run(experiment_id=experiment_id, run_name="Young_Old_2024_XGBoost_All_Speeds") as run:
        mlflow.log_param("dataset_name", "Young/Old 2024")
        mlflow.log_param("experiment_name", EXPERIMENT_NAME)
        mlflow.log_param("model_type", "XGBoost")
        mlflow.log_param("group_mapping", "Young=0, Older=1")
        mlflow.log_param("feature_selection_method", "SFS")
        mlflow.log_param("phase", "AllSpeedArtifacts")
        mlflow.log_param("tracking_uri", TRACKING_URI)
        mlflow.log_param("artifact_root", artifact_root)

        total_logged = 0
        for speed in SPEEDS:
            files = speed_files(speed)
            artifact_folder = f"young_old_xgboost_files/{speed}"
            mlflow.log_param(f"{speed}_result_dir", str(PROJECT_ROOT / "results" / "young-old" / speed))

            top3 = read_top3_file(files["scores_top3"])
            log_top3_metrics(top3, speed)
            log_test_class_counts(files["test_file"], speed)

            for path in files.values():
                if log_file(path, artifact_folder):
                    total_logged += 1

            shap_speed_dir = PROJECT_ROOT / "output-young_old" / speed
            total_logged += log_folder(shap_speed_dir, f"young_old_shap/{speed}")

        total_logged += log_folder(PROJECT_ROOT / "output-young_old", "young_old_shap_root")
        mlflow.log_metric("logged_artifact_file_count", total_logged)

        print("\nYoung/Old MLflow logging completed.")
        print(f"Run ID: {run.info.run_id}")
        print(f"Run artifact URI: {run.info.artifact_uri}")
        print(f"Logged artifact files: {total_logged}")


if __name__ == "__main__":
    main()
