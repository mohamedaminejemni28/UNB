from __future__ import annotations

from pathlib import Path
import os

import mlflow
from mlflow.exceptions import MlflowException
from mlflow.tracking import MlflowClient
import numpy as np
import pandas as pd


# ============================================================
# 1) PROJECT ROOTS
# ============================================================

THIS_FILE = Path(__file__).resolve()
SVM_PROJECT_ROOT = THIS_FILE.parents[1]
ALL_MODELS_ROOT = THIS_FILE.parents[4]

SVM_ROOT = Path(os.getenv("SVM_ROOT", str(SVM_PROJECT_ROOT)))
XGB_ROOT = Path(os.getenv("XGB_ROOT", str(ALL_MODELS_ROOT / "Gait-ML-Shap-main_y_Mohamed_XGboost" / "Gait-ML-Shap-main")))
RF_ROOT = Path(os.getenv("RF_ROOT", str(ALL_MODELS_ROOT / "Gait-ML-Shap-main_y_Mohamed -Random_Forest" / "Gait-ML-Shap-main")))
MLP_ROOT = Path(os.getenv("MLP_ROOT", str(ALL_MODELS_ROOT / "Gait-ML-Shap-main_y_Mohamed -MLP" / "Gait-ML-Shap-main")))
CATBOOST_ROOT = Path(os.getenv("CATBOOST_ROOT", str(ALL_MODELS_ROOT / "Gait-ML-Shap-main_y_Mohamed -CatBoost" / "Gait-ML-Shap-main")))
LIGHTGBM_ROOT = Path(os.getenv("LIGHTGBM_ROOT", str(ALL_MODELS_ROOT / "Gait-ML-Shap-main_y_Mohamed -LightGBM" / "Gait-ML-Shap-main")))
FT_TRANSFORMER_ROOT = Path(os.getenv("FT_TRANSFORMER_ROOT", str(ALL_MODELS_ROOT / "Gait-ML-Shap-main_y_Mohamed -FT-Transformer" / "Gait-ML-Shap-main")))
LSTM_GRU_ROOT = Path(os.getenv("LSTM_GRU_ROOT", str(ALL_MODELS_ROOT / "Gait-ML-Shap-main_y_Mohamed -LSTM_GRU" / "Gait-ML-Shap-main")))

MLFLOW_DB = Path(os.getenv("MLFLOW_DB", str(SVM_ROOT / "mlflow.db")))

DATASET_PREFIX = "young_old_2024"
DATASET_NAME = "Young vs Older 2024"
GROUP_MAPPING = "Young=0, Older=1"
SPEEDS = ["normal", "fast", "slow", "very-fast", "very-slow"]


# ============================================================
# 2) MLFLOW SETUP
# ============================================================

BACKEND_STORE_URI = os.getenv("MLFLOW_BACKEND_STORE_URI")
REMOTE_TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI")
LOCAL_TRACKING_URI = f"sqlite:///{MLFLOW_DB.as_posix()}"
IS_REMOTE_TRACKING = bool(BACKEND_STORE_URI or REMOTE_TRACKING_URI)

LOG_ARTIFACTS = os.getenv("LOG_MLFLOW_ARTIFACTS", "true").lower() == "true"
LOG_RAW_DATA = os.getenv("LOG_MLFLOW_RAW_DATA", "false").lower() == "true"
LOG_SCALAR_METRICS = os.getenv("LOG_MLFLOW_SCALAR_METRICS", "true").lower() == "true"

EXPERIMENT_NAME = os.getenv("MLFLOW_EXPERIMENT_NAME", "Young_Old_S3")
MLFLOW_ARTIFACT_ROOT = os.getenv("MLFLOW_ARTIFACT_ROOT")


def set_experiment_safely(base_experiment_name: str, artifact_root: str | None = None) -> str:
    client = MlflowClient()
    existing_experiment = client.get_experiment_by_name(base_experiment_name)

    if existing_experiment is None and artifact_root:
        client.create_experiment(base_experiment_name, artifact_location=artifact_root)

    try:
        mlflow.set_experiment(base_experiment_name)
        return base_experiment_name
    except MlflowException as error:
        if "Cannot set a deleted experiment" not in str(error):
            raise

        print(f"[MLflow] Experiment '{base_experiment_name}' was deleted before.")
        print("[MLflow] Trying a new experiment name instead...")

        for version in range(2, 21):
            new_name = f"{base_experiment_name}_v{version}"
            try:
                if MlflowClient().get_experiment_by_name(new_name) is None and artifact_root:
                    MlflowClient().create_experiment(new_name, artifact_location=artifact_root)
                mlflow.set_experiment(new_name)
                print(f"[MLflow] Using experiment name: {new_name}")
                return new_name
            except MlflowException as retry_error:
                if "Cannot set a deleted experiment" in str(retry_error):
                    continue
                raise

        raise MlflowException(f"Could not create active experiment after trying {base_experiment_name}_v2 to {base_experiment_name}_v20.")


def configure_mlflow() -> str:
    tracking_uri = BACKEND_STORE_URI or REMOTE_TRACKING_URI or LOCAL_TRACKING_URI
    mlflow.set_tracking_uri(tracking_uri)
    active_experiment_name = set_experiment_safely(EXPERIMENT_NAME, MLFLOW_ARTIFACT_ROOT)

    print("\n================ MLflow Configuration ================")
    print(f"Tracking URI        : {mlflow.get_tracking_uri()}")
    print(f"Backend store URI   : {BACKEND_STORE_URI or 'not set'}")
    print(f"Experiment name     : {active_experiment_name}")
    print(f"Remote tracking     : {IS_REMOTE_TRACKING}")
    print(f"Log artifacts       : {LOG_ARTIFACTS}")
    print(f"Artifact root       : {MLFLOW_ARTIFACT_ROOT or 'MLflow default/local'}")
    print(f"Log raw/train/test  : {LOG_RAW_DATA}")
    print(f"Log scalar metrics  : {LOG_SCALAR_METRICS}")
    print("======================================================\n")

    return active_experiment_name


# ============================================================
# 3) HELPERS
# ============================================================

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


def safe_int(value, default=None):
    try:
        if pd.isna(value):
            return default
        return int(float(value))
    except Exception:
        return default


def normalize_mlflow_name(name) -> str:
    name = str(name).strip()
    for old, new in [(" ", "_"), ("#", "num"), ("/", "_"), ("\\", "_"), ("(", ""), (")", ""), ("%", "pct"), ("-", "_"), (":", "_"), (";", "_"), (",", "_"), (".", "_")]:
        name = name.replace(old, new)
    while "__" in name:
        name = name.replace("__", "_")
    return name.strip("_")


def log_param_safe(name, value) -> None:
    if value is None:
        return
    if isinstance(value, float) and not np.isfinite(value):
        return
    value = str(value)
    if value.lower() == "nan":
        return
    if len(value) > 500:
        value = value[:500] + "..."
    mlflow.log_param(normalize_mlflow_name(name), value)


def log_metric_safe(name, value) -> None:
    value = safe_float(value)
    if value is None:
        return
    mlflow.log_metric(normalize_mlflow_name(name), value)


def is_private_or_raw_artifact(artifact_name, file_path) -> bool:
    artifact_name_lower = str(artifact_name).lower()
    file_path_lower = str(file_path).lower()
    sensitive_keywords = ["raw", "train", "test", "feature_names", "highly_correlated", "ja_ts", "nh_correlated", "data/raw", "data\\raw", "data/processed", "data\\processed"]
    return any(keyword in artifact_name_lower or keyword in file_path_lower for keyword in sensitive_keywords)


def should_log_artifact(file_path: Path) -> bool:
    if not LOG_ARTIFACTS:
        return False
    if IS_REMOTE_TRACKING and not LOG_RAW_DATA and is_private_or_raw_artifact(file_path.name, file_path):
        return False
    return True


def log_file(file_path: Path, artifact_folder: str) -> bool:
    if not file_path.exists() or not file_path.is_file():
        print(f"Skipped missing file: {file_path}")
        return False
    if not should_log_artifact(file_path):
        print(f"Skipped private/raw artifact: {file_path}")
        return False
    mlflow.log_artifact(str(file_path), artifact_path=artifact_folder)
    print(f"Logged file: {file_path}")
    return True


def log_folder_files(folder_path: Path, artifact_folder: str, extensions=None) -> int:
    if not LOG_ARTIFACTS:
        print(f"Artifact logging disabled. Skipping folder: {artifact_folder}")
        return 0

    folder = Path(folder_path)
    if not folder.exists():
        print(f"Folder not found: {folder}")
        return 0

    if extensions is None:
        extensions = {".png", ".jpg", ".jpeg", ".xlsx", ".xls", ".csv", ".docx", ".txt", ".json", ".pkl", ".joblib", ".pt", ".pth"}
    else:
        extensions = {ext.lower() for ext in extensions}

    logged_count = 0
    for file_path in folder.rglob("*"):
        if not file_path.is_file() or file_path.suffix.lower() not in extensions:
            continue
        if not should_log_artifact(file_path):
            print(f"Skipped private/raw folder artifact: {file_path}")
            continue
        relative_parent = file_path.parent.relative_to(folder).as_posix()
        final_artifact_folder = artifact_folder if relative_parent == "." else f"{artifact_folder}/{relative_parent}"
        mlflow.log_artifact(str(file_path), artifact_path=final_artifact_folder)
        print(f"Logged folder file: {file_path}")
        logged_count += 1

    print(f"Total files logged from {folder}: {logged_count}")
    return logged_count


def read_top3_file(file_path: Path):
    if not file_path.exists():
        return None
    excel = pd.ExcelFile(file_path)
    sheet_name = excel.sheet_names[0]
    df = pd.read_excel(file_path, sheet_name=sheet_name)
    print(f"Loaded Top3 file: {file_path}")
    print(f"Sheet used: {sheet_name}")
    return df


def metric_columns() -> set[str]:
    return {
        "CV_accuracy", "CV_Accuracy", "SFS_CV_Accuracy", "Mean_CV_Accuracy", "Best_CV_Accuracy", "CV_Balanced_Accuracy_Mean", "CV_F1_Mean", "CV_ROC_AUC_Mean",
        "Test_Accuracy", "Train_Accuracy", "Accuracy", "Sensitivity", "Specificity", "F1", "F1_Score", "MCC", "NPV", "PPV", "Likelihood_Ratio", "AUC", "ROC_AUC", "Precision", "Recall", "Balanced_Accuracy",
    }


def parameter_columns() -> set[str]:
    return {
        "Name_Model", "#Features", "Features", "Feature_Names", "Selected_Features", "Selected_Indices", "Ordered Indices", "Sheet", "Dataset_Sheet", "Random_State", "random_state", "Model", "Model_Name", "Model_Type",
        "C_Value", "Gamma_Value", "kernel", "n_estimators", "max_depth", "learning_rate", "subsample", "colsample_bytree", "min_samples_split", "min_samples_leaf", "max_features", "criterion",
        "num_leaves", "min_child_samples", "reg_alpha", "reg_lambda", "iterations", "depth", "l2_leaf_reg", "bagging_temperature", "random_strength", "hidden_layers", "hidden_layer_sizes", "dropout", "activation", "batch_size", "weight_decay", "learning_rate_init", "max_epochs", "patience",
    }


def log_top3_metrics(df_top3, model_prefix: str) -> None:
    if df_top3 is None or df_top3.empty:
        print(f"No Top3 data available for {model_prefix}")
        return

    best_row = df_top3.iloc[0]
    for column_name, value in best_row.items():
        try:
            if pd.isna(value):
                continue
        except Exception:
            pass
        clean_column = normalize_mlflow_name(column_name)
        if column_name in metric_columns():
            log_metric_safe(f"{model_prefix}_best_{clean_column}", value)
        elif column_name in parameter_columns():
            log_param_safe(f"{model_prefix}_best_{clean_column}", value)

    for rank, (_, row) in enumerate(df_top3.head(3).iterrows(), start=1):
        log_param_safe(f"{model_prefix}_top{rank}_model_name", row.get("Name_Model", row.get("Model", "")))
        log_param_safe(f"{model_prefix}_top{rank}_num_features", safe_int(row.get("#Features", 0), 0))
        for metric in metric_columns():
            if metric in df_top3.columns:
                log_metric_safe(f"{model_prefix}_top{rank}_{metric}", row.get(metric, None))


def log_test_class_counts(test_file: Path, model_prefix: str) -> None:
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
    for group_value, count in counts.items():
        log_param_safe(f"{model_prefix}_test_class_count_{group_value}", int(count))
    log_param_safe(f"{model_prefix}_test_class_counts", counts)
    print(f"{model_prefix} test class counts: {counts}")


def first_existing(paths: list[Path]) -> Path | None:
    for path in paths:
        if path.exists():
            return path
    return None


def find_top3_file(root: Path, model_file_label: str) -> Path | None:
    candidates = []
    for speed in SPEEDS:
        candidates.extend([
            root / "results" / "young-old" / speed / f"{DATASET_PREFIX}_Scores_{model_file_label}_Top3.xlsx",
            root / "results" / "young_old" / speed / f"{DATASET_PREFIX}_Scores_{model_file_label}_Top3.xlsx",
        ])
    candidates.extend([
        root / "results" / f"{DATASET_PREFIX}_Scores_{model_file_label}_Top3.xlsx",
        root / f"{DATASET_PREFIX}_Scores_{model_file_label}_Top3.xlsx",
        root / f"{DATASET_PREFIX}_Scores_RBF_Top3.xlsx",
    ])
    return first_existing(candidates)


def find_test_file(root: Path) -> Path | None:
    candidates = []
    for speed in SPEEDS:
        candidates.extend([
            root / "results" / "young-old" / speed / f"{DATASET_PREFIX}_test.xlsx",
            root / "results" / "young_old" / speed / f"{DATASET_PREFIX}_test.xlsx",
        ])
    candidates.extend([
        root / "results" / f"{DATASET_PREFIX}_test.xlsx",
        root / "data" / "processed" / f"{DATASET_PREFIX}_test.xlsx",
    ])
    return first_existing(candidates)


def log_common_run_params(model_config: dict, active_experiment_name: str) -> None:
    mlflow.log_param("dataset_name", DATASET_NAME)
    mlflow.log_param("dataset_prefix", DATASET_PREFIX)
    mlflow.log_param("experiment_name", active_experiment_name)
    mlflow.log_param("model_type", model_config["model_type"])
    mlflow.log_param("model_key", model_config["model_key"])
    mlflow.log_param("project_root", str(model_config["root"]))
    mlflow.log_param("group_mapping", GROUP_MAPPING)
    mlflow.log_param("feature_selection_method", "SFS")
    mlflow.log_param("phase", "AllSpeedArtifacts")
    mlflow.log_param("tracking_uri", mlflow.get_tracking_uri())
    mlflow.log_param("remote_tracking", IS_REMOTE_TRACKING)
    mlflow.log_param("log_artifacts", LOG_ARTIFACTS)
    mlflow.log_param("log_raw_data", LOG_RAW_DATA)
    mlflow.log_param("log_scalar_metrics", LOG_SCALAR_METRICS)
    if not IS_REMOTE_TRACKING:
        mlflow.log_param("tracking_db", str(MLFLOW_DB))


# ============================================================
# 4) MODEL CONFIGS
# ============================================================

MODEL_CONFIGS = [
    {"model_key": "svm", "model_type": "SVM_RBF", "model_file_label": "RBF", "root": SVM_ROOT, "run_name": "Young_Old_2024_SVM_RBF_All_Files"},
    {"model_key": "xgboost", "model_type": "XGBoost", "model_file_label": "XGBoost", "root": XGB_ROOT, "run_name": "Young_Old_2024_XGBoost_All_Files"},
    {"model_key": "random_forest", "model_type": "RandomForest", "model_file_label": "RandomForest", "root": RF_ROOT, "run_name": "Young_Old_2024_RandomForest_All_Files"},
    {"model_key": "mlp", "model_type": "MLP", "model_file_label": "MLP", "root": MLP_ROOT, "run_name": "Young_Old_2024_MLP_All_Files"},
    {"model_key": "catboost", "model_type": "CatBoost", "model_file_label": "CatBoost", "root": CATBOOST_ROOT, "run_name": "Young_Old_2024_CatBoost_All_Files"},
    {"model_key": "lightgbm", "model_type": "LightGBM", "model_file_label": "LightGBM", "root": LIGHTGBM_ROOT, "run_name": "Young_Old_2024_LightGBM_All_Files"},
    {"model_key": "ft_transformer", "model_type": "FTTransformer", "model_file_label": "FTTransformer", "root": FT_TRANSFORMER_ROOT, "run_name": "Young_Old_2024_FTTransformer_All_Files"},
    {"model_key": "lstm_gru", "model_type": "LSTM_GRU", "model_file_label": "LSTM_GRU", "root": LSTM_GRU_ROOT, "run_name": "Young_Old_2024_LSTM_GRU_All_Files"},
]



def model_label_candidates(model_file_label: str) -> list[str]:
    labels = [model_file_label]
    if model_file_label == "RBF":
        labels.extend(["SVM", "SVM_RBF"])
    if model_file_label == "FTTransformer":
        labels.append("FT_Transformer")
    return list(dict.fromkeys(labels))


def speed_result_dirs(root: Path, speed: str) -> list[Path]:
    return [
        root / "results" / "young-old" / speed,
        root / "results" / "young_old" / speed,
        root / "results" / speed,
    ]


def speed_output_dirs(root: Path, speed: str) -> list[Path]:
    return [
        root / "output-young_old" / speed,
        root / "output-young-old" / speed,
    ]


def first_existing_file(candidates: list[Path]) -> Path | None:
    for candidate in candidates:
        if candidate.exists() and candidate.is_file():
            return candidate
    return None


def first_existing_dir(candidates: list[Path]) -> Path | None:
    for candidate in candidates:
        if candidate.exists() and candidate.is_dir():
            return candidate
    return None


def file_candidates_for_speed(root: Path, speed: str, model_file_label: str) -> dict[str, list[Path]]:
    result_dirs = speed_result_dirs(root, speed)
    labels = model_label_candidates(model_file_label)

    candidates = {
        "step_01_review_features": [d / f"{DATASET_PREFIX}_JA_TS_features.xlsx" for d in result_dirs],
        "step_02_remove_correlated_features": [d / f"{DATASET_PREFIX}_NH_correlated_features.xlsx" for d in result_dirs],
        "step_03_train_test_split": [p for d in result_dirs for p in [d / f"{DATASET_PREFIX}_train.xlsx", d / f"{DATASET_PREFIX}_test.xlsx"]],
        "step_04_sfs_feature_selection": [d / f"{DATASET_PREFIX}_phase4_1_SFS_results_{label}.xlsx" for d in result_dirs for label in labels],
        "step_05_model_combinations": [d / f"{DATASET_PREFIX}_Step_2_Results_{label}.xlsx" for d in result_dirs for label in labels],
        "step_06_scores_and_top3": [p for d in result_dirs for label in labels for p in [d / f"{DATASET_PREFIX}_Scores_{label}.xlsx", d / f"{DATASET_PREFIX}_Scores_{label}_Top3.xlsx"]],
        "step_07_final_shap": [p for d in speed_output_dirs(root, speed) for label in labels for p in [d / f"{DATASET_PREFIX}_SHAP_data_{label}.xlsx", d / f"{DATASET_PREFIX}_SHAP_data.xlsx"]],
    }

    flat_dirs = [root / "results", root / "data" / "processed"]
    candidates["step_01_review_features"].extend(d / f"{DATASET_PREFIX}_JA_TS_features.xlsx" for d in flat_dirs)
    candidates["step_02_remove_correlated_features"].extend(d / f"{DATASET_PREFIX}_NH_correlated_features.xlsx" for d in flat_dirs)
    candidates["step_03_train_test_split"].extend(p for d in flat_dirs for p in [d / f"{DATASET_PREFIX}_train.xlsx", d / f"{DATASET_PREFIX}_test.xlsx"])
    candidates["step_04_sfs_feature_selection"].extend(d / f"{DATASET_PREFIX}_phase4_1_SFS_results_{label}.xlsx" for d in flat_dirs for label in labels)
    candidates["step_05_model_combinations"].extend(d / f"{DATASET_PREFIX}_Step_2_Results_{label}.xlsx" for d in flat_dirs for label in labels)
    candidates["step_06_scores_and_top3"].extend(p for d in flat_dirs for label in labels for p in [d / f"{DATASET_PREFIX}_Scores_{label}.xlsx", d / f"{DATASET_PREFIX}_Scores_{label}_Top3.xlsx"])
    candidates["step_07_final_shap"].extend(p for d in [root / "output-young_old", root / "output-young-old", root / "results"] for label in labels for p in [d / f"{DATASET_PREFIX}_SHAP_data_{label}.xlsx", d / f"{DATASET_PREFIX}_SHAP_data.xlsx"])

    return candidates


def shap_dirs_for_speed(root: Path, speed: str, model_file_label: str) -> list[Path]:
    labels = model_label_candidates(model_file_label)
    names = []
    for label in labels:
        names.extend([
            f"{DATASET_PREFIX}_SHAP_{label}",
            f"{DATASET_PREFIX}_SHAP",
        ])

    candidates = []
    for base in speed_output_dirs(root, speed):
        candidates.append(base)
        candidates.extend(base / name for name in names)
    for base in [root / "output-young_old", root / "output-young-old", root / "results"]:
        candidates.extend(base / name for name in names)
    return list(dict.fromkeys(candidates))


def checkpoint_dirs(root: Path) -> list[Path]:
    return [
        root / "results" / "mlp_checkpoints",
        root / "results" / "LSTM_GRU_checkpoints",
        root / "results" / "checkpoints",
    ]


def log_text_artifact(text: str, output_file: Path, artifact_folder: str) -> bool:
    output_file.parent.mkdir(parents=True, exist_ok=True)
    output_file.write_text(text, encoding="utf-8")
    mlflow.log_artifact(str(output_file), artifact_path=artifact_folder)
    print(f"Logged manifest: {artifact_folder}/{output_file.name}")
    return True


def log_step_for_speed(model_key: str, root: Path, speed: str, step_name: str, file_candidates: list[Path], artifact_folder: str, manifest_dir: Path) -> int:
    logged = 0
    logged_paths = []
    missing_names = []

    seen = set()
    for candidate in file_candidates:
        if candidate in seen:
            continue
        seen.add(candidate)
        if candidate.exists() and candidate.is_file():
            if log_file(candidate, artifact_folder):
                logged += 1
                logged_paths.append(str(candidate))
        else:
            missing_names.append(str(candidate))

    manifest = [
        f"Dataset: {DATASET_NAME}",
        f"Model: {model_key}",
        f"Speed: {speed}",
        f"Step: {step_name}",
        f"Project root: {root}",
        f"Logged files: {logged}",
        "",
        "Logged paths:",
        *(logged_paths or ["None"]),
        "",
        "Checked missing candidates:",
        *(missing_names[:25] or ["None"]),
    ]
    log_text_artifact("\n".join(manifest), manifest_dir / model_key / speed / step_name / "README.txt", artifact_folder)
    logged += 1
    return logged


def log_all_steps_for_speed(model_config: dict, speed: str, manifest_dir: Path) -> int:
    model_key = model_config["model_key"]
    root = model_config["root"]
    model_file_label = model_config["model_file_label"]
    file_map = file_candidates_for_speed(root, speed, model_file_label)

    logged = 0
    phase_descriptions = {
        "step_01_review_features": "Step 1 output after reviewing/keeping joint-angle and temporal-spatial features.",
        "step_02_remove_correlated_features": "Step 2 output after removing highly correlated or non-helpful features.",
        "step_03_train_test_split": "Step 3 train/test split files.",
        "step_04_sfs_feature_selection": "Step 4 sequential feature selection results.",
        "step_05_model_combinations": "Step 5 model-combination and hyperparameter search results.",
        "step_06_scores_and_top3": "Step 6 full scores and Top 3 model-candidate outputs.",
        "step_07_final_shap": "Final SHAP values, feature-importance tables, and SHAP plots.",
    }

    for step_name, description in phase_descriptions.items():
        artifact_folder = f"{step_name}/{model_key}/{speed}"
        candidates = file_map.get(step_name, [])
        logged += log_step_for_speed(model_key, root, speed, step_name, candidates, artifact_folder, manifest_dir)

        if step_name == "step_07_final_shap":
            shap_dir = first_existing_dir(shap_dirs_for_speed(root, speed, model_file_label))
            if shap_dir:
                logged += log_folder_files(shap_dir, artifact_folder)
            else:
                log_text_artifact(
                    f"{description}\nNo SHAP folder found for {model_key} / {speed}.",
                    manifest_dir / model_key / speed / step_name / "SHAP_FOLDER_MISSING.txt",
                    artifact_folder,
                )
                logged += 1

    return logged
# ============================================================
# 5) LOGGING
# ============================================================

def log_model_run(model_config: dict, active_experiment_name: str) -> None:
    model_key = model_config["model_key"]
    root = model_config["root"]
    model_file_label = model_config["model_file_label"]

    top3_file = find_top3_file(root, model_file_label)
    test_file = find_test_file(root)
    top3 = read_top3_file(top3_file) if top3_file else None
    manifest_dir = SVM_ROOT / "mlflow_analysis_tables" / DATASET_PREFIX

    with mlflow.start_run(run_name=model_config["run_name"]):
        log_common_run_params(model_config, active_experiment_name)

        logged_count = 0

        if LOG_SCALAR_METRICS:
            log_top3_metrics(top3, model_prefix=model_key)
        else:
            print("Scalar metric logging disabled.")

        if test_file:
            log_test_class_counts(test_file, model_prefix=model_key)
        else:
            print(f"No test file found for {model_key}")

        step_00_folder = f"step_00_inputs_and_config/{model_key}"
        for config_file in sorted((root / "configs").glob("config_young_old_2024*.yaml")):
            if log_file(config_file, step_00_folder):
                logged_count += 1
        if log_file(root / "configs" / "config.yaml", step_00_folder):
            logged_count += 1

        step_00_manifest = [
            f"Dataset: {DATASET_NAME}",
            f"Model: {model_key}",
            f"Step: step_00_inputs_and_config",
            f"Project root: {root}",
            "This folder contains model configuration artifacts. Raw data is skipped when remote tracking is enabled unless LOG_MLFLOW_RAW_DATA=true.",
        ]
        log_text_artifact("\n".join(step_00_manifest), manifest_dir / model_key / "step_00_inputs_and_config" / "README.txt", step_00_folder)
        logged_count += 1

        for speed in SPEEDS:
            logged_count += log_all_steps_for_speed(model_config, speed, manifest_dir)

        step_08_folder = f"step_08_model_checkpoints_optional/{model_key}"
        checkpoint_dir = first_existing_dir(checkpoint_dirs(root))
        if checkpoint_dir:
            logged_count += log_folder_files(checkpoint_dir, step_08_folder)
        else:
            log_text_artifact(
                f"Dataset: {DATASET_NAME}\nModel: {model_key}\nStep: step_08_model_checkpoints_optional\nNo checkpoint folder found.",
                manifest_dir / model_key / "step_08_model_checkpoints_optional" / "README.txt",
                step_08_folder,
            )
            logged_count += 1

        mlflow.log_metric("logged_artifact_file_count", logged_count)
        print(f"Run artifact URI: {mlflow.active_run().info.artifact_uri}")
        print(f"Logged artifact files for {model_key}: {logged_count}")

    print(f"Done. {DATASET_NAME} {model_config['model_type']} run logged successfully.")


def main() -> None:
    active_experiment_name = configure_mlflow()
    failed_models = []

    for model_config in MODEL_CONFIGS:
        print("\n======================================================")
        print(f"Starting MLflow logging for: {model_config['model_type']}")
        print(f"Root: {model_config['root']}")
        print("======================================================\n")

        try:
            log_model_run(model_config, active_experiment_name)
        except Exception as error:
            failed_models.append(model_config["model_type"])
            print("\n------------------------------------------------------")
            print(f"ERROR while logging {model_config['model_type']}")
            print(f"Reason: {error}")
            print("Continuing with next model...")
            print("------------------------------------------------------\n")

    print("\nDone. Young/Old all-model MLflow logging finished.")
    if failed_models:
        print(f"Models with errors: {failed_models}")
    else:
        print("All models logged successfully.")


if __name__ == "__main__":
    main()