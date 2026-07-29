from pathlib import Path
import os

import mlflow
from mlflow.exceptions import MlflowException
import pandas as pd
import numpy as np


# ============================================================
# 1) PROJECT ROOTS
# ============================================================
# You can keep the default Windows paths, or override them without changing
# the code by setting environment variables.
#
# PowerShell examples:
# $env:SVM_ROOT="C:\\Users\\k6qqj\\Desktop\\ALL_MODELS\\TASK_SVM\\Gait-ML-Shap-main\\Gait-ML-Shap-main"
# $env:XGB_ROOT="C:\\Users\\k6qqj\\Desktop\\ALL_MODELS\\Gait-ML-Shap-main_y_Mohamed_XGboost\\Gait-ML-Shap-main"
# $env:RF_ROOT="C:\\Users\\k6qqj\\Desktop\\ALL_MODELS\\Gait-ML-Shap-main_y_Mohamed -Random_Forest\\Gait-ML-Shap-main"
# $env:MLP_ROOT="C:\\Users\\k6qqj\\Desktop\\ALL_MODELS\\Gait-ML-Shap-main_y_Mohamed -MLP\\Gait-ML-Shap-main"
# $env:CATBOOST_ROOT="C:\\Users\\k6qqj\\Desktop\\ALL_MODELS\\Gait-ML-Shap-main_y_Mohamed -CatBoost\\Gait-ML-Shap-main"
# $env:LIGHTGBM_ROOT="C:\\Users\\k6qqj\\Desktop\\ALL_MODELS\\Gait-ML-Shap-main_y_Mohamed -LightGBM\\Gait-ML-Shap-main"
# $env:FT_TRANSFORMER_ROOT="C:\\Users\\k6qqj\\Desktop\\ALL_MODELS\\Gait-ML-Shap-main_y_Mohamed -FT-Transformer\\Gait-ML-Shap-main"
# $env:LSTM_GRU_ROOT="C:\\Users\\k6qqj\\Desktop\\ALL_MODELS\\Gait-ML-Shap-main_y_Mohamed -LSTM_GRU\\Gait-ML-Shap-main"

THIS_FILE = Path(__file__).resolve()
SVM_PROJECT_ROOT = THIS_FILE.parents[1]
ALL_MODELS_ROOT = THIS_FILE.parents[4]

SVM_ROOT = Path(
    os.getenv(
        "SVM_ROOT",
        str(SVM_PROJECT_ROOT),
    )
)

XGB_ROOT = Path(
    os.getenv(
        "XGB_ROOT",
        str(ALL_MODELS_ROOT / "Gait-ML-Shap-main_y_Mohamed_XGboost" / "Gait-ML-Shap-main"),
    )
)

RF_ROOT = Path(
    os.getenv(
        "RF_ROOT",
        str(ALL_MODELS_ROOT / "Gait-ML-Shap-main_y_Mohamed -Random_Forest" / "Gait-ML-Shap-main"),
    )
)

MLP_ROOT = Path(
    os.getenv(
        "MLP_ROOT",
        str(ALL_MODELS_ROOT / "Gait-ML-Shap-main_y_Mohamed -MLP" / "Gait-ML-Shap-main"),
    )
)

CATBOOST_ROOT = Path(
    os.getenv(
        "CATBOOST_ROOT",
        str(ALL_MODELS_ROOT / "Gait-ML-Shap-main_y_Mohamed -CatBoost" / "Gait-ML-Shap-main"),
    )
)

LIGHTGBM_ROOT = Path(
    os.getenv(
        "LIGHTGBM_ROOT",
        str(ALL_MODELS_ROOT / "Gait-ML-Shap-main_y_Mohamed -LightGBM" / "Gait-ML-Shap-main"),
    )
)

FT_TRANSFORMER_ROOT = Path(
    os.getenv(
        "FT_TRANSFORMER_ROOT",
        str(ALL_MODELS_ROOT / "Gait-ML-Shap-main_y_Mohamed -FT-Transformer" / "Gait-ML-Shap-main"),
    )
)

LSTM_GRU_ROOT = Path(
    os.getenv(
        "LSTM_GRU_ROOT",
        str(ALL_MODELS_ROOT / "Gait-ML-Shap-main_y_Mohamed -LSTM_GRU" / "Gait-ML-Shap-main"),
    )
)

MLFLOW_DB = Path(os.getenv("MLFLOW_DB", str(SVM_ROOT / "mlflow.db")))

DATASET_PREFIX = "autism_2024"
DATASET_NAME = "Autism 2024"
GROUP_MAPPING = "Control=0, Autism=1"


def p(root, relative_path):
    return root / relative_path


# ============================================================
# 2) MLFLOW SETUP
# ============================================================
# LOCAL MODE:
# If MLFLOW_BACKEND_STORE_URI and MLFLOW_TRACKING_URI are not set, this script logs to the local SQLite DB:
# sqlite:///.../mlflow.db
#
# DAGSHUB / REMOTE MODE:
# Set these variables before running the script:
#
# $env:MLFLOW_BACKEND_STORE_URI="postgresql://USER:PASSWORD@HOST:5432/DB_NAME"
# $env:MLFLOW_TRACKING_URI="https://dagshub.com/YOUR_USERNAME/YOUR_REPO_NAME.mlflow"
# $env:MLFLOW_TRACKING_USERNAME="YOUR_DAGSHUB_USERNAME"
# $env:MLFLOW_TRACKING_PASSWORD="YOUR_DAGSHUB_TOKEN"
# $env:MLFLOW_EXPERIMENT_NAME="Autism"
#
# IMPORTANT:
# Do not write your DagsHub token inside this script.

BACKEND_STORE_URI = os.getenv("MLFLOW_BACKEND_STORE_URI")
REMOTE_TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI")
LOCAL_TRACKING_URI = f"sqlite:///{MLFLOW_DB.as_posix()}"

IS_REMOTE_TRACKING = bool(BACKEND_STORE_URI or REMOTE_TRACKING_URI)

# Artifacts are logged by default so the MLflow Artifacts tab shows the
# step-wise pipeline outputs for each model run.
#
# To disable artifact logging manually:
# $env:LOG_MLFLOW_ARTIFACTS="false"
#
# To allow raw/train/test data artifacts manually:
# $env:LOG_MLFLOW_RAW_DATA="true"

DEFAULT_LOG_ARTIFACTS = "true"
LOG_ARTIFACTS = os.getenv("LOG_MLFLOW_ARTIFACTS", DEFAULT_LOG_ARTIFACTS).lower() == "true"
LOG_RAW_DATA = os.getenv("LOG_MLFLOW_RAW_DATA", "false").lower() == "true"
LOG_SCALAR_METRICS = os.getenv("LOG_MLFLOW_SCALAR_METRICS", "false").lower() == "true"

EXPERIMENT_NAME = os.getenv("MLFLOW_EXPERIMENT_NAME", "Autism")
MLFLOW_ARTIFACT_ROOT = os.getenv("MLFLOW_ARTIFACT_ROOT")


def set_experiment_safely(base_experiment_name, artifact_root=None):
    """
    Set the MLflow experiment.

    If the experiment was deleted before, MLflow refuses to reuse the same name.
    In that case, this function automatically tries:
        Autism_v2
        Autism_v3
        ...
    """
    client = mlflow.tracking.MlflowClient()
    existing_experiment = client.get_experiment_by_name(base_experiment_name)

    if existing_experiment is None and artifact_root:
        client.create_experiment(base_experiment_name, artifact_location=artifact_root)

    try:
        mlflow.set_experiment(base_experiment_name)
        return base_experiment_name

    except MlflowException as error:
        error_message = str(error)

        if "Cannot set a deleted experiment" not in error_message:
            raise

        print(f"[MLflow] Experiment '{base_experiment_name}' was deleted before.")
        print("[MLflow] Trying a new experiment name instead...")

        for version in range(2, 21):
            new_name = f"{base_experiment_name}_v{version}"

            try:
                if mlflow.tracking.MlflowClient().get_experiment_by_name(new_name) is None and artifact_root:
                    mlflow.tracking.MlflowClient().create_experiment(new_name, artifact_location=artifact_root)

                mlflow.set_experiment(new_name)
                print(f"[MLflow] Using experiment name: {new_name}")
                return new_name

            except MlflowException as retry_error:
                retry_message = str(retry_error)

                if "Cannot set a deleted experiment" in retry_message:
                    continue

                raise

        raise MlflowException(
            f"Could not create an active experiment after trying {base_experiment_name}_v2 to {base_experiment_name}_v20."
        )


def configure_mlflow():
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
# 3) HELPER FUNCTIONS
# ============================================================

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


def normalize_mlflow_name(name):
    """Make a safe MLflow metric/parameter name."""
    name = str(name).strip()
    for old, new in [
        (" ", "_"),
        ("#", "num"),
        ("/", "_"),
        ("\\", "_"),
        ("(", ""),
        (")", ""),
        ("%", "pct"),
        ("-", "_"),
        (":", "_"),
        (";", "_"),
        (",", "_"),
        (".", "_"),
    ]:
        name = name.replace(old, new)

    while "__" in name:
        name = name.replace("__", "_")

    return name.strip("_")


def log_param_safe(name, value):
    if value is None:
        return

    if isinstance(value, float) and not np.isfinite(value):
        return

    name = normalize_mlflow_name(name)
    value = str(value)

    if value.lower() == "nan":
        return

    if len(value) > 500:
        value = value[:500] + "..."

    mlflow.log_param(name, value)


def log_metric_safe(name, value):
    value = safe_float(value)

    if value is None:
        return

    name = normalize_mlflow_name(name)
    mlflow.log_metric(name, value)


def first_existing_path(candidate_paths):
    """Return the first existing path. If none exists, return the first candidate."""
    candidates = [Path(path) for path in candidate_paths]

    for path in candidates:
        if path.exists():
            return path

    return candidates[0]


def build_standard_model_files(root, model_key, model_file_label=None, shap_folder_name=None):
    """
    Build paths for a model that stores outputs inside results/.

    model_key: short internal prefix used for artifact names, for example "mlp".
    model_file_label: label used in file names, for example "MLP" or "LightGBM".
    """
    if model_file_label is None:
        model_file_label = model_key

    if shap_folder_name is None:
        shap_folder_name = f"{DATASET_PREFIX}_SHAP_{model_file_label}"

    return {
        "files": {
            "config_current": p(root, "configs/config.yaml"),

            f"{model_key}_raw_file": p(
                root,
                "data/raw/2024 FINAL - Autism Study MAR2024 ALL (AM+NM) Features.xlsx",
            ),
            "feature_names_file": p(
                root,
                "data/raw/ISB Abstract - Joint Angles and TS Variable Names.xlsx",
            ),
            "highly_correlated_features": p(
                root,
                "data/raw/Highly correlated features.xlsx",
            ),

            f"{model_key}_phase1_JA_TS": first_existing_path([
                p(root, f"results/{DATASET_PREFIX}_JA_TS_features.xlsx"),
                p(root, f"data/processed/{DATASET_PREFIX}_JA_TS_features.xlsx"),
            ]),
            f"{model_key}_phase2_NH_correlated": first_existing_path([
                p(root, f"results/{DATASET_PREFIX}_NH_correlated_features.xlsx"),
                p(root, f"data/processed/{DATASET_PREFIX}_NH_correlated_features.xlsx"),
            ]),
            f"{model_key}_train_file": first_existing_path([
                p(root, f"results/{DATASET_PREFIX}_train.xlsx"),
                p(root, f"data/processed/{DATASET_PREFIX}_train.xlsx"),
            ]),
            f"{model_key}_test_file": first_existing_path([
                p(root, f"results/{DATASET_PREFIX}_test.xlsx"),
                p(root, f"data/processed/{DATASET_PREFIX}_test.xlsx"),
            ]),

            f"{model_key}_sfs_results": first_existing_path([
                p(root, f"results/{DATASET_PREFIX}_phase4_1_SFS_results_{model_file_label}.xlsx"),
                p(root, f"results/{DATASET_PREFIX}_phase4_1_SFS_results.xlsx"),
                p(root, f"src/gaitml/features/{DATASET_PREFIX}_phase4_1_SFS_results.xlsx"),
            ]),
            f"{model_key}_step2_results": first_existing_path([
                p(root, f"results/{DATASET_PREFIX}_Step_2_Results_{model_file_label}.xlsx"),
                p(root, f"results/{DATASET_PREFIX}_Step_2_Results.xlsx"),
                p(root, f"{DATASET_PREFIX}_Step_2_Results_{model_file_label}.xlsx"),
                p(root, f"{DATASET_PREFIX}_Step_2_Results_Filtered.xlsx"),
            ]),
            f"{model_key}_scores": first_existing_path([
                p(root, f"results/{DATASET_PREFIX}_Scores_{model_file_label}.xlsx"),
                p(root, f"results/{DATASET_PREFIX}_Scores.xlsx"),
                p(root, f"{DATASET_PREFIX}_Scores_{model_file_label}.xlsx"),
                p(root, f"{DATASET_PREFIX}_Scores_RBF.xlsx"),
            ]),
            f"{model_key}_scores_top3": first_existing_path([
                p(root, f"results/{DATASET_PREFIX}_Scores_{model_file_label}_Top3.xlsx"),
                p(root, f"results/{DATASET_PREFIX}_Scores_Top3.xlsx"),
                p(root, f"{DATASET_PREFIX}_Scores_{model_file_label}_Top3.xlsx"),
                p(root, f"{DATASET_PREFIX}_Scores_RBF_Top3.xlsx"),
            ]),
            f"{model_key}_shap_excel": first_existing_path(
                [
                    p(root, f"output-autism/{DATASET_PREFIX}_SHAP_data_{model_file_label}.xlsx"),
                    p(root, f"output-autism/{DATASET_PREFIX}_SHAP_data.xlsx"),
                    p(root, f"results/{DATASET_PREFIX}_SHAP_data_{model_file_label}.xlsx"),
                    p(root, f"results/{DATASET_PREFIX}_SHAP_data.xlsx"),
                ]
            ),
        },
        "folders": {
            f"{model_key}_shap_plots": first_existing_path(
                [
                    p(root, f"output-autism/{shap_folder_name}"),
                    p(root, f"output-autism/{DATASET_PREFIX}_SHAP"),
                    p(root, f"results/{shap_folder_name}"),
                    p(root, f"results/{DATASET_PREFIX}_SHAP"),
                ]
            ),
            f"{model_key}_checkpoints": first_existing_path([
                p(root, "results/mlp_checkpoints"),
                p(root, "results/LSTM_GRU_checkpoints"),
                p(root, "results/checkpoints"),
            ]),
        },
    }


def read_top3_file(file_path):
    path = Path(file_path)

    if not path.exists():
        print(f"Top3 file not found: {path}")
        return None

    excel = pd.ExcelFile(path)
    sheet_name = excel.sheet_names[0]
    df = pd.read_excel(path, sheet_name=sheet_name)

    print(f"\nLoaded Top3 file: {path}")
    print(f"Sheet used: {sheet_name}")
    print(df.head())

    return df


def get_cv_column(df):
    possible_names = [
        "CV_accuracy",
        "CV_Accuracy",
        "SFS_CV_Accuracy",
        "Mean_CV_Accuracy",
        "Best_CV_Accuracy",
    ]

    for col in possible_names:
        if col in df.columns:
            return col

    return None


def is_metric_column(column_name):
    """Detect common evaluation metric columns."""
    metric_columns = {
        "CV_accuracy",
        "CV_Accuracy",
        "SFS_CV_Accuracy",
        "Mean_CV_Accuracy",
        "Best_CV_Accuracy",
        "Test_Accuracy",
        "Train_Accuracy",
        "Accuracy",
        "Sensitivity",
        "Specificity",
        "F1",
        "F1_Score",
        "MCC",
        "NPV",
        "PPV",
        "Likelihood_Ratio",
        "AUC",
        "ROC_AUC",
        "Precision",
        "Recall",
        "Balanced_Accuracy",
    }

    return str(column_name) in metric_columns


def is_likely_parameter_column(column_name):
    """Detect common model hyperparameter / information columns."""
    parameter_columns = {
        # common information
        "Name_Model",
        "#Features",
        "Features",
        "Ordered Indices",
        "Sheet",
        "Random_State",
        "random_state",
        "Model",
        "Model_Name",

        # SVM
        "C_Value",
        "Gamma_Value",
        "kernel",

        # XGBoost / Random Forest / LightGBM / CatBoost
        "n_estimators",
        "max_depth",
        "learning_rate",
        "subsample",
        "colsample_bytree",
        "colsample_bylevel",
        "min_samples_split",
        "min_samples_leaf",
        "max_features",
        "criterion",
        "num_leaves",
        "min_child_samples",
        "min_child_weight",
        "reg_alpha",
        "reg_lambda",
        "boosting_type",
        "objective",
        "iterations",
        "depth",
        "l2_leaf_reg",
        "border_count",
        "loss_function",
        "eval_metric",

        # MLP
        "hidden_layer_sizes",
        "activation",
        "solver",
        "alpha",
        "batch_size",
        "learning_rate_init",
        "learning_rate_schedule",
        "max_iter",
        "early_stopping",
        "validation_fraction",
        "beta_1",
        "beta_2",
        "epsilon",
    }

    return str(column_name) in parameter_columns


def log_best_row_all_supported_columns(best_row, model_prefix):
    """
    Generic logger for the first/best row.
    It logs known metrics as metrics and known hyperparameters/information as params.
    This makes the script robust for MLP, CatBoost, LightGBM, RandomForest, XGBoost, and SVM.
    """
    for column_name, value in best_row.items():
        if pd.isna(value):
            continue

        clean_column = normalize_mlflow_name(column_name)

        if is_metric_column(column_name):
            log_metric_safe(f"{model_prefix}_best_{clean_column}", value)
        elif is_likely_parameter_column(column_name):
            log_param_safe(f"{model_prefix}_best_{clean_column}", value)


def log_top3_metrics(df_top3, model_prefix):
    if df_top3 is None or df_top3.empty:
        print(f"No Top3 data available for {model_prefix}")
        return

    cv_col = get_cv_column(df_top3)
    best_row = df_top3.iloc[0]

    # Best model: generic logging of known metrics and parameters.
    log_best_row_all_supported_columns(best_row, model_prefix)

    # Stable common names, useful for comparing all models in MLflow.
    log_param_safe(f"{model_prefix}_best_model_name", best_row.get("Name_Model", ""))
    log_param_safe(
        f"{model_prefix}_best_num_features",
        safe_int(best_row.get("#Features", 0), 0),
    )

    if cv_col is not None:
        log_metric_safe(f"{model_prefix}_best_CV_accuracy", best_row.get(cv_col, None))

    for metric in [
        "Test_Accuracy",
        "Sensitivity",
        "Specificity",
        "F1",
        "F1_Score",
        "MCC",
        "NPV",
        "PPV",
        "Likelihood_Ratio",
        "AUC",
        "ROC_AUC",
        "Precision",
        "Recall",
        "Balanced_Accuracy",
    ]:
        if metric in df_top3.columns:
            log_metric_safe(f"{model_prefix}_best_{metric}", best_row.get(metric, None))

    # Top 3 models.
    for rank, (_, row) in enumerate(df_top3.head(3).iterrows(), start=1):
        log_param_safe(f"{model_prefix}_top{rank}_model_name", row.get("Name_Model", ""))
        log_param_safe(
            f"{model_prefix}_top{rank}_num_features",
            safe_int(row.get("#Features", 0), 0),
        )

        if "Features" in df_top3.columns:
            log_param_safe(f"{model_prefix}_top{rank}_features", row.get("Features", ""))

        if "Ordered Indices" in df_top3.columns:
            log_param_safe(
                f"{model_prefix}_top{rank}_ordered_indices",
                row.get("Ordered Indices", ""),
            )

        if cv_col is not None:
            log_metric_safe(f"{model_prefix}_top{rank}_CV_accuracy", row.get(cv_col, None))

        for metric in [
            "Test_Accuracy",
            "Sensitivity",
            "Specificity",
            "F1",
            "F1_Score",
            "MCC",
            "NPV",
            "PPV",
            "AUC",
            "ROC_AUC",
            "Precision",
            "Recall",
            "Balanced_Accuracy",
        ]:
            if metric in df_top3.columns:
                log_metric_safe(f"{model_prefix}_top{rank}_{metric}", row.get(metric, None))


def log_test_class_counts(test_file, model_prefix):
    path = Path(test_file)

    if not path.exists():
        print(f"Test file not found for class counts: {path}")
        return

    excel = pd.ExcelFile(path)
    all_dfs = []

    for sheet_name in excel.sheet_names:
        df = pd.read_excel(path, sheet_name=sheet_name)
        df["Sheet"] = sheet_name
        all_dfs.append(df)

    df_all = pd.concat(all_dfs, ignore_index=True)

    if "Group" not in df_all.columns:
        print(f"Group column not found in test file: {path}")
        return

    counts = df_all["Group"].value_counts().to_dict()

    for group_value, count in counts.items():
        log_param_safe(f"{model_prefix}_test_class_count_{group_value}", int(count))

    log_param_safe(f"{model_prefix}_test_class_counts", counts)

    print(f"{model_prefix} test class counts: {counts}")


def is_private_or_raw_artifact(artifact_name, file_path):
    """
    Return True for files that should not be uploaded to a remote server by default.
    This protects raw datasets, train/test splits, and participant-level data.
    """
    artifact_name_lower = str(artifact_name).lower()
    file_path_lower = str(file_path).lower()

    sensitive_keywords = [
        "raw",
        "train",
        "test",
        "feature_names",
        "highly_correlated",
        "ja_ts",
        "nh_correlated",
        "data/raw",
        "data\\raw",
        "data/processed",
        "data\\processed",
    ]

    return any(
        keyword in artifact_name_lower or keyword in file_path_lower
        for keyword in sensitive_keywords
    )


def log_individual_files(files_dict, artifact_folder):
    if not LOG_ARTIFACTS:
        print(f"Artifact logging disabled. Skipping folder: {artifact_folder}")
        return

    for artifact_name, file_path in files_dict.items():
        path = Path(file_path)

        if not path.exists():
            print(f"Skipped missing file: {path}")
            continue

        if IS_REMOTE_TRACKING and not LOG_RAW_DATA:
            if is_private_or_raw_artifact(artifact_name, path):
                print(f"Skipped private/raw artifact for remote tracking: {path}")
                continue

        mlflow.log_artifact(str(path), artifact_path=artifact_folder)
        print(f"Logged file: {path}")


def log_folder_files(
    folder_path,
    artifact_folder,
    extensions=None,
    include_keyword=None,
    exclude_keyword=None,
):
    if not LOG_ARTIFACTS:
        print(f"Artifact logging disabled. Skipping folder: {artifact_folder}")
        return

    folder = Path(folder_path)

    if not folder.exists():
        print(f"Folder not found: {folder}")
        return

    if extensions is None:
        extensions = [
            ".png",
            ".jpg",
            ".jpeg",
            ".xlsx",
            ".xls",
            ".csv",
            ".docx",
            ".txt",
            ".json",
        ]

    logged_count = 0

    for file_path in folder.rglob("*"):
        if not file_path.is_file():
            continue

        if file_path.suffix.lower() not in extensions:
            continue

        file_name = file_path.name

        if include_keyword is not None and include_keyword not in file_name:
            continue

        if exclude_keyword is not None and exclude_keyword in file_name:
            continue

        if IS_REMOTE_TRACKING and not LOG_RAW_DATA:
            if is_private_or_raw_artifact(file_name, file_path):
                print(f"Skipped private/raw folder artifact for remote tracking: {file_path}")
                continue

        mlflow.log_artifact(str(file_path), artifact_path=artifact_folder)

        print(f"Logged folder file: {file_path}")
        logged_count += 1

    print(f"Total files logged from {folder}: {logged_count}")



def should_log_artifact(artifact_name, file_path):
    if not LOG_ARTIFACTS:
        return False

    path = Path(file_path)
    if not path.exists():
        print(f"Skipped missing artifact: {path}")
        return False

    if IS_REMOTE_TRACKING and not LOG_RAW_DATA:
        if is_private_or_raw_artifact(artifact_name, path):
            print(f"Skipped private/raw artifact for remote tracking: {path}")
            return False

    return True


def log_artifact_if_allowed(artifact_name, file_path, artifact_folder):
    if not LOG_ARTIFACTS:
        print(f"Artifact logging disabled. Skipping folder: {artifact_folder}")
        return

    path = Path(file_path)
    if not should_log_artifact(artifact_name, path):
        return

    mlflow.log_artifact(str(path), artifact_path=artifact_folder)
    print(f"Logged artifact [{artifact_folder}]: {path}")


def log_table_artifact(df, output_path, artifact_folder, description=None):
    if not LOG_ARTIFACTS:
        return

    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output, index=False)
    mlflow.log_artifact(str(output), artifact_path=artifact_folder)
    print(f"Logged analysis table [{artifact_folder}]: {output}")

    if description:
        readme_path = output.with_suffix(".README.txt")
        readme_path.write_text(description, encoding="utf-8")
        mlflow.log_artifact(str(readme_path), artifact_path=artifact_folder)


def log_text_artifact(text, output_path, artifact_folder):
    if not LOG_ARTIFACTS:
        return

    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(text.strip() + "\n", encoding="utf-8")
    mlflow.log_artifact(str(output), artifact_path=artifact_folder)
    print(f"Logged text artifact [{artifact_folder}]: {output}")


def log_json_artifact(payload, output_path, artifact_folder):
    if not LOG_ARTIFACTS:
        return

    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    pd.Series(payload).to_json(output, indent=2)
    mlflow.log_artifact(str(output), artifact_path=artifact_folder)
    print(f"Logged analysis JSON [{artifact_folder}]: {output}")


def log_excel_sheets_as_tables(excel_path, table_prefix, artifact_folder, output_dir):
    path = Path(excel_path)
    if not path.exists() or not LOG_ARTIFACTS:
        return

    try:
        excel = pd.ExcelFile(path)
        for sheet_name in excel.sheet_names:
            df = pd.read_excel(path, sheet_name=sheet_name)
            safe_sheet = normalize_mlflow_name(sheet_name) or "sheet"
            table_path = Path(output_dir) / f"{table_prefix}_{safe_sheet}.csv"
            log_table_artifact(
                df,
                table_path,
                artifact_folder,
                description=f"CSV export of sheet '{sheet_name}' from {path.name}.",
            )
    except Exception as error:
        print(f"Could not export Excel sheets as CSV tables from {path}: {error}")


def build_best_model_summary(df_top3, model_key, model_type):
    if df_top3 is None or df_top3.empty:
        return pd.DataFrame()

    best_row = df_top3.iloc[0]
    summary = []
    for column_name, value in best_row.items():
        try:
            if pd.isna(value):
                continue
        except Exception:
            pass

        category = "metric" if is_metric_column(column_name) else "parameter_or_info"
        summary.append(
            {
                "model_key": model_key,
                "model_type": model_type,
                "column": column_name,
                "category": category,
                "value": value,
            }
        )

    return pd.DataFrame(summary)


def build_available_columns_table(df_top3, model_key, model_type):
    if df_top3 is None or df_top3.empty:
        return pd.DataFrame()

    rows = []
    for column_name in df_top3.columns:
        non_empty = int(df_top3[column_name].notna().sum())
        if non_empty == 0:
            continue
        rows.append(
            {
                "model_key": model_key,
                "model_type": model_type,
                "column": column_name,
                "non_empty_rows": non_empty,
                "category": "metric" if is_metric_column(column_name) else "parameter_or_info",
            }
        )

    return pd.DataFrame(rows)


def build_feature_table(df_top3, model_key, model_type):
    if df_top3 is None or df_top3.empty:
        return pd.DataFrame()

    feature_col = None
    for candidate in ["Feature_Names", "Features", "Selected_Features"]:
        if candidate in df_top3.columns:
            feature_col = candidate
            break

    if feature_col is None:
        return pd.DataFrame()

    rows = []
    for rank, (_, row) in enumerate(df_top3.head(3).iterrows(), start=1):
        value = row.get(feature_col)
        if pd.isna(value):
            continue
        rows.append(
            {
                "model_key": model_key,
                "model_type": model_type,
                "rank": rank,
                "model_run": row.get("Name_Model", row.get("Model", "")),
                "num_features": row.get("#Features", ""),
                "feature_column": feature_col,
                "features": value,
            }
        )

    return pd.DataFrame(rows)


def log_analysis_tables(df_top3, model_key, model_type, files, output_dir):
    artifact_folder = f"step_06_scores_and_top3/{model_key}/analysis_tables"
    out = Path(output_dir) / model_key

    if df_top3 is not None and not df_top3.empty:
        log_table_artifact(
            df_top3,
            out / "top3_model_runs.csv",
            artifact_folder,
            description="Top 3 model candidates exactly as loaded from the Top3 Excel file.",
        )

        best_summary = build_best_model_summary(df_top3, model_key, model_type)
        if not best_summary.empty:
            log_table_artifact(
                best_summary,
                out / "best_model_summary_long.csv",
                artifact_folder,
                description="Long-format table for the best ranked candidate. Easier to read than many MLflow scalar metrics.",
            )

        available_columns = build_available_columns_table(df_top3, model_key, model_type)
        if not available_columns.empty:
            log_table_artifact(
                available_columns,
                out / "available_columns.csv",
                artifact_folder,
                description="Columns that exist for this model. Empty/missing metrics are not included.",
            )

        feature_table = build_feature_table(df_top3, model_key, model_type)
        if not feature_table.empty:
            log_table_artifact(
                feature_table,
                out / "top3_feature_lists.csv",
                artifact_folder,
                description="Selected feature lists for the Top 3 candidates.",
            )

    top3_key = f"{model_key}_scores_top3"
    scores_key = f"{model_key}_scores"
    step2_key = f"{model_key}_step2_results"
    sfs_key = f"{model_key}_sfs_results"

    if top3_key in files:
        log_excel_sheets_as_tables(files[top3_key], "top3", artifact_folder, out / "excel_exports")
    if scores_key in files:
        log_excel_sheets_as_tables(files[scores_key], "all_scores", artifact_folder, out / "excel_exports")
    if step2_key in files:
        log_excel_sheets_as_tables(files[step2_key], "step2_combinations", f"step_05_model_combinations/{model_key}/tables", out / "excel_exports")
    if sfs_key in files:
        log_excel_sheets_as_tables(files[sfs_key], "sfs", f"step_04_sfs_feature_selection/{model_key}/tables", out / "excel_exports")


def log_phase_artifacts(model_key, files, folders, output_dir):
    phase_map = [
        (
            "step_00_inputs_and_config",
            "Inputs, model config, feature-name workbook, and correlation-reference workbook. Raw/participant-level files stay skipped on remote runs unless LOG_MLFLOW_RAW_DATA=true.",
            ["config_current", f"{model_key}_raw_file", "feature_names_file"],
            [],
        ),
        (
            "step_01_review_features",
            "Step 1 output after reviewing/keeping joint-angle and time-series features.",
            [f"{model_key}_phase1_JA_TS"],
            [],
        ),
        (
            "step_02_remove_correlated_features",
            "Step 2 output after removing highly correlated or non-helpful features.",
            ["highly_correlated_features", f"{model_key}_phase2_NH_correlated"],
            [],
        ),
        (
            "step_03_train_test_split",
            "Step 3 train/test split files. These are treated as private data on remote MLflow unless LOG_MLFLOW_RAW_DATA=true.",
            [f"{model_key}_train_file", f"{model_key}_test_file"],
            [],
        ),
        (
            "step_04_sfs_feature_selection",
            "Step 4 sequential feature selection results.",
            [f"{model_key}_sfs_results"],
            [],
        ),
        (
            "step_05_model_combinations",
            "Step 5 model-combination and hyperparameter search results.",
            [f"{model_key}_step2_results"],
            [],
        ),
        (
            "step_06_scores_and_top3",
            "Step 6 full scores and Top 3 model-candidate outputs.",
            [f"{model_key}_scores", f"{model_key}_scores_top3"],
            [],
        ),
        (
            "step_07_final_shap",
            "Final SHAP values, feature-importance tables, and SHAP plots.",
            [f"{model_key}_shap_excel"],
            [f"{model_key}_shap_plots"],
        ),
        (
            "step_08_model_checkpoints_optional",
            "Optional saved model checkpoints when a model family produces them.",
            [],
            [f"{model_key}_checkpoints"],
        ),
    ]

    for phase_folder, phase_description, file_keys, folder_keys in phase_map:
        artifact_folder = f"{phase_folder}/{model_key}"
        log_text_artifact(
            phase_description,
            Path(output_dir) / model_key / phase_folder / "README.txt",
            artifact_folder,
        )

        for file_key in file_keys:
            if file_key in files:
                log_artifact_if_allowed(file_key, files[file_key], artifact_folder)

        for folder_key in folder_keys:
            if folder_key in folders:
                extensions = [".png", ".jpg", ".jpeg"] if "shap_plots" in folder_key else [".pt", ".pth", ".pkl", ".joblib", ".json", ".txt", ".png"]
                log_folder_files(
                    folder_path=folders[folder_key],
                    artifact_folder=artifact_folder,
                    extensions=extensions,
                )

    manifest = {
        "model_key": model_key,
        "dataset_prefix": DATASET_PREFIX,
        "artifact_layout": "Artifacts are grouped by step folders: step_00 inputs/config, step_01 feature review, step_02 correlated-feature removal, step_03 train/test split, step_04 SFS, step_05 model combinations, step_06 scores/top3 tables, step_07 final SHAP outputs, and step_08 optional checkpoints.",
        "raw_data_logged": LOG_RAW_DATA,
        "scalar_metrics_logged": LOG_SCALAR_METRICS,
    }
    log_json_artifact(manifest, Path(output_dir) / model_key / "artifact_manifest.json", f"step_00_inputs_and_config/{model_key}")

def log_common_run_params(model_type, active_experiment_name, root_path):
    mlflow.log_param("dataset_name", DATASET_NAME)
    mlflow.log_param("dataset_prefix", DATASET_PREFIX)
    mlflow.log_param("experiment_name", active_experiment_name)
    mlflow.log_param("model_type", model_type)
    mlflow.log_param("project_root", str(root_path))
    mlflow.log_param("group_mapping", GROUP_MAPPING)
    mlflow.log_param("feature_selection_method", "SFS")
    mlflow.log_param("phase", "Top3_SHAP")
    mlflow.log_param("tracking_uri", mlflow.get_tracking_uri())
    mlflow.log_param("remote_tracking", IS_REMOTE_TRACKING)
    mlflow.log_param("log_artifacts", LOG_ARTIFACTS)
    mlflow.log_param("log_raw_data", LOG_RAW_DATA)
    mlflow.log_param("log_scalar_metrics", LOG_SCALAR_METRICS)

    if not IS_REMOTE_TRACKING:
        mlflow.log_param("tracking_db", str(MLFLOW_DB))


def log_model_run(model_config, active_experiment_name):
    model_key = model_config["model_key"]
    model_type = model_config["model_type"]
    root = model_config["root"]
    files = model_config["files"]
    folders = model_config.get("folders", {})
    run_name = model_config["run_name"]

    top3_key = f"{model_key}_scores_top3"
    test_key = f"{model_key}_test_file"

    top3 = read_top3_file(files[top3_key])
    analysis_output_dir = SVM_ROOT / "mlflow_analysis_tables" / DATASET_PREFIX

    with mlflow.start_run(run_name=run_name):
        log_common_run_params(model_type, active_experiment_name, root)

        if LOG_SCALAR_METRICS:
            log_top3_metrics(
                top3,
                model_prefix=model_key,
            )
        else:
            print("Scalar metric logging disabled. Analysis tables will be logged as artifacts instead.")

        log_test_class_counts(
            files[test_key],
            model_prefix=model_key,
        )

        log_phase_artifacts(
            model_key=model_key,
            files=files,
            folders=folders,
            output_dir=analysis_output_dir,
        )

        log_analysis_tables(
            df_top3=top3,
            model_key=model_key,
            model_type=model_type,
            files=files,
            output_dir=analysis_output_dir,
        )

    print(f"Done. {DATASET_NAME} {model_type} run logged successfully.")


# ============================================================
# 4) MODEL FILE CONFIGS - AUTISM
# ============================================================

# -----------------------------
# SVM files are kept close to your original script because your SVM project
# stores several outputs outside the results/ folder.
# -----------------------------
svm_files = {
    "config_current": p(SVM_ROOT, "configs/config.yaml"),

    "svm_raw_file": p(
        SVM_ROOT,
        "data/raw/2024 FINAL - Autism Study MAR2024 ALL (AM+NM) Features.xlsx",
    ),
    "feature_names_file": p(
        SVM_ROOT,
        "data/raw/ISB Abstract - Joint Angles and TS Variable Names.xlsx",
    ),
    "highly_correlated_features": p(
        SVM_ROOT,
        "data/raw/Highly correlated features.xlsx",
    ),

    "svm_phase1_JA_TS": p(
        SVM_ROOT,
        "data/processed/autism_2024_JA_TS_features.xlsx",
    ),
    "svm_phase2_NH_correlated": p(
        SVM_ROOT,
        "data/processed/autism_2024_NH_correlated_features.xlsx",
    ),
    "svm_train_file": p(
        SVM_ROOT,
        "data/processed/autism_2024_train.xlsx",
    ),
    "svm_test_file": p(
        SVM_ROOT,
        "data/processed/autism_2024_test.xlsx",
    ),

    "svm_sfs_results": p(
        SVM_ROOT,
        "src/gaitml/features/autism_2024_phase4_1_SFS_results.xlsx",
    ),
    "svm_step2_results": first_existing_path(
        [
            p(SVM_ROOT, "autism_2024_Step_2_Results_Filtered.xlsx"),
            p(SVM_ROOT, "results/autism_2024_Step_2_Results_RBF.xlsx"),
        ]
    ),
    "svm_scores": p(
        SVM_ROOT,
        "autism_2024_Scores_RBF.xlsx",
    ),
    "svm_scores_top3": p(
        SVM_ROOT,
        "autism_2024_Scores_RBF_Top3.xlsx",
    ),
    "svm_shap_excel": p(
        SVM_ROOT,
        "output-autism/autism_2024_SHAP_data.xlsx",
    ),
}

svm_folders = {
    "svm_shap_plots": p(
        SVM_ROOT,
        "output-autism/autism_2024_SHAP",
    ),
}

# -----------------------------
# XGBoost
# -----------------------------
xgb_config = build_standard_model_files(
    root=XGB_ROOT,
    model_key="xgboost",
    model_file_label="XGBoost",
    shap_folder_name="autism_2024_SHAP",
)

# -----------------------------
# Random Forest
# -----------------------------
rf_config = build_standard_model_files(
    root=RF_ROOT,
    model_key="random_forest",
    model_file_label="RandomForest",
    shap_folder_name="autism_2024_SHAP_RandomForest",
)

# -----------------------------
# MLP
# According to your results folder:
# autism_2024_phase4_1_SFS_results_MLP.xlsx
# autism_2024_Step_2_Results_MLP.xlsx
# autism_2024_Scores_MLP.xlsx
# autism_2024_Scores_MLP_Top3.xlsx
# -----------------------------
mlp_config = build_standard_model_files(
    root=MLP_ROOT,
    model_key="mlp",
    model_file_label="MLP",
    shap_folder_name="autism_2024_SHAP_MLP",
)

# -----------------------------
# CatBoost
# Expected names:
# autism_2024_phase4_1_SFS_results_CatBoost.xlsx
# autism_2024_Step_2_Results_CatBoost.xlsx
# autism_2024_Scores_CatBoost.xlsx
# autism_2024_Scores_CatBoost_Top3.xlsx
# -----------------------------
catboost_config = build_standard_model_files(
    root=CATBOOST_ROOT,
    model_key="catboost",
    model_file_label="CatBoost",
    shap_folder_name="autism_2024_SHAP_CatBoost",
)

# -----------------------------
# LightGBM
# According to your results folder:
# autism_2024_phase4_1_SFS_results_LightGBM.xlsx
# autism_2024_Step_2_Results_LightGBM.xlsx
# autism_2024_Scores_LightGBM.xlsx
# autism_2024_Scores_LightGBM_Top3.xlsx
# -----------------------------
lightgbm_config = build_standard_model_files(
    root=LIGHTGBM_ROOT,
    model_key="lightgbm",
    model_file_label="LightGBM",
    shap_folder_name="autism_2024_SHAP_LightGBM",
)

# -----------------------------
# FT-Transformer
# -----------------------------
ft_transformer_config = build_standard_model_files(
    root=FT_TRANSFORMER_ROOT,
    model_key="ft_transformer",
    model_file_label="FTTransformer",
    shap_folder_name="autism_2024_SHAP_FTTransformer",
)

# -----------------------------
# LSTM-GRU
# -----------------------------
lstm_gru_config = build_standard_model_files(
    root=LSTM_GRU_ROOT,
    model_key="lstm_gru",
    model_file_label="LSTM_GRU",
    shap_folder_name="autism_2024_SHAP_LSTM_GRU",
)


MODEL_CONFIGS = [
    {
        "model_key": "svm",
        "model_type": "SVM_RBF",
        "root": SVM_ROOT,
        "files": svm_files,
        "folders": svm_folders,
        "artifact_folder": "autism_svm_files",
        "shap_artifact_folder": "svm_shap_plots",
        "run_name": "Autism_2024_SVM_RBF_All_Files",
    },
    {
        "model_key": "xgboost",
        "model_type": "XGBoost",
        "root": XGB_ROOT,
        "files": xgb_config["files"],
        "folders": xgb_config["folders"],
        "artifact_folder": "autism_xgboost_files",
        "shap_artifact_folder": "xgboost_shap_plots",
        "run_name": "Autism_2024_XGBoost_All_Files",
    },
    {
        "model_key": "random_forest",
        "model_type": "RandomForest",
        "root": RF_ROOT,
        "files": rf_config["files"],
        "folders": rf_config["folders"],
        "artifact_folder": "autism_random_forest_files",
        "shap_artifact_folder": "random_forest_shap_plots",
        "run_name": "Autism_2024_RandomForest_All_Files",
    },
    {
        "model_key": "mlp",
        "model_type": "MLP",
        "root": MLP_ROOT,
        "files": mlp_config["files"],
        "folders": mlp_config["folders"],
        "artifact_folder": "autism_mlp_files",
        "shap_artifact_folder": "mlp_shap_plots",
        "run_name": "Autism_2024_MLP_All_Files",
    },
    {
        "model_key": "catboost",
        "model_type": "CatBoost",
        "root": CATBOOST_ROOT,
        "files": catboost_config["files"],
        "folders": catboost_config["folders"],
        "artifact_folder": "autism_catboost_files",
        "shap_artifact_folder": "catboost_shap_plots",
        "run_name": "Autism_2024_CatBoost_All_Files",
    },
    {
        "model_key": "lightgbm",
        "model_type": "LightGBM",
        "root": LIGHTGBM_ROOT,
        "files": lightgbm_config["files"],
        "folders": lightgbm_config["folders"],
        "artifact_folder": "autism_lightgbm_files",
        "shap_artifact_folder": "lightgbm_shap_plots",
        "run_name": "Autism_2024_LightGBM_All_Files",
    },
    {
        "model_key": "ft_transformer",
        "model_type": "FTTransformer",
        "root": FT_TRANSFORMER_ROOT,
        "files": ft_transformer_config["files"],
        "folders": ft_transformer_config["folders"],
        "artifact_folder": "autism_ft_transformer_files",
        "shap_artifact_folder": "ft_transformer_shap_plots",
        "run_name": "Autism_2024_FTTransformer_All_Files",
    },
    {
        "model_key": "lstm_gru",
        "model_type": "LSTM_GRU",
        "root": LSTM_GRU_ROOT,
        "files": lstm_gru_config["files"],
        "folders": lstm_gru_config["folders"],
        "artifact_folder": "autism_lstm_gru_files",
        "shap_artifact_folder": "lstm_gru_shap_plots",
        "run_name": "Autism_2024_LSTM_GRU_All_Files",
    },
]


# ============================================================
# 5) MAIN LOGGING PIPELINE
# ============================================================

def main():
    active_experiment_name = configure_mlflow()

    failed_models = []

    for model_config in MODEL_CONFIGS:
        print("\n======================================================")
        print(f"Starting MLflow logging for: {model_config['model_type']}")
        print(f"Root: {model_config['root']}")
        print("======================================================\n")

        try:
            log_model_run(
                model_config=model_config,
                active_experiment_name=active_experiment_name,
            )

        except Exception as error:
            failed_models.append(model_config["model_type"])

            print("\n------------------------------------------------------")
            print(f"ERROR while logging {model_config['model_type']}")
            print(f"Reason: {error}")
            print("Continuing with next model...")
            print("------------------------------------------------------\n")

    print("\nDone. Autism MLflow logging finished.")

    if failed_models:
        print(f"Models with errors: {failed_models}")
    else:
        print("All models logged successfully.")


if __name__ == "__main__":
    main()
