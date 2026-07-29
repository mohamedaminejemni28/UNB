from pathlib import Path
import os

import mlflow
from mlflow.exceptions import MlflowException
from mlflow.tracking import MlflowClient
import pandas as pd
import numpy as np


# ============================================================
# 1) PROJECT ROOTS
# ============================================================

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

DATASET_PREFIX = "flatfoot_control_older_2024"
DATASET_NAME = "Flatfoot Control Older 2024"
GROUP_MAPPING = "Control=0, Flatfoot=1"


def p(root, relative_path):
    return root / relative_path


# ============================================================
# 2) MLFLOW SETUP
# ============================================================

BACKEND_STORE_URI = os.getenv("MLFLOW_BACKEND_STORE_URI")
REMOTE_TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI")
LOCAL_TRACKING_URI = f"sqlite:///{MLFLOW_DB.as_posix()}"

IS_REMOTE_TRACKING = bool(BACKEND_STORE_URI or REMOTE_TRACKING_URI)

DEFAULT_LOG_ARTIFACTS = "true"
LOG_ARTIFACTS = os.getenv("LOG_MLFLOW_ARTIFACTS", DEFAULT_LOG_ARTIFACTS).lower() == "true"
LOG_RAW_DATA = os.getenv("LOG_MLFLOW_RAW_DATA", "false").lower() == "true"
LOG_SCALAR_METRICS = os.getenv("LOG_MLFLOW_SCALAR_METRICS", "true").lower() == "true"

EXPERIMENT_NAME = os.getenv("MLFLOW_EXPERIMENT_NAME", "Flatfoot_S3")
MLFLOW_ARTIFACT_ROOT = os.getenv("MLFLOW_ARTIFACT_ROOT")


def set_experiment_safely(base_experiment_name, artifact_root=None):
    client = MlflowClient()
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
                if MlflowClient().get_experiment_by_name(new_name) is None and artifact_root:
                    MlflowClient().create_experiment(new_name, artifact_location=artifact_root)

                mlflow.set_experiment(new_name)
                print(f"[MLflow] Using experiment name: {new_name}")
                return new_name

            except MlflowException as retry_error:
                retry_message = str(retry_error)

                if "Cannot set a deleted experiment" in retry_message:
                    continue

                raise

        raise MlflowException(
            f"Could not create active experiment after trying {base_experiment_name}_v2 to {base_experiment_name}_v20."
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
# 3) HELPERS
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
    candidates = [Path(path) for path in candidate_paths]

    for path in candidates:
        if path.exists():
            return path

    return candidates[0]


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
        "CV_Balanced_Accuracy_Mean",
    ]

    for col in possible_names:
        if col in df.columns:
            return col

    return None


def is_metric_column(column_name):
    metric_columns = {
        "CV_accuracy",
        "CV_Accuracy",
        "SFS_CV_Accuracy",
        "Mean_CV_Accuracy",
        "Best_CV_Accuracy",
        "CV_Balanced_Accuracy_Mean",
        "CV_F1_Mean",
        "CV_ROC_AUC_Mean",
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
    parameter_columns = {
        "Name_Model",
        "#Features",
        "Features",
        "Feature_Names",
        "Selected_Features",
        "Selected_Indices",
        "Ordered Indices",
        "Sheet",
        "Dataset_Sheet",
        "Random_State",
        "random_state",
        "Model",
        "Model_Name",
        "Model_Type",

        "C_Value",
        "Gamma_Value",
        "kernel",

        "n_estimators",
        "max_depth",
        "learning_rate",
        "subsample",
        "colsample_bytree",
        "min_samples_split",
        "min_samples_leaf",
        "max_features",
        "criterion",

        "num_leaves",
        "min_child_samples",
        "reg_alpha",
        "reg_lambda",

        "iterations",
        "depth",
        "l2_leaf_reg",
        "bagging_temperature",
        "random_strength",

        "hidden_layers",
        "hidden_layer_sizes",
        "dropout",
        "activation",
        "batch_size",
        "weight_decay",
        "learning_rate_init",
        "max_epochs",
        "patience",
    }

    return str(column_name) in parameter_columns


def log_best_row_all_supported_columns(best_row, model_prefix):
    for column_name, value in best_row.items():
        try:
            if pd.isna(value):
                continue
        except Exception:
            pass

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

    log_best_row_all_supported_columns(best_row, model_prefix)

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

    for rank, (_, row) in enumerate(df_top3.head(3).iterrows(), start=1):
        log_param_safe(f"{model_prefix}_top{rank}_model_name", row.get("Name_Model", ""))
        log_param_safe(
            f"{model_prefix}_top{rank}_num_features",
            safe_int(row.get("#Features", 0), 0),
        )

        if "Features" in df_top3.columns:
            log_param_safe(f"{model_prefix}_top{rank}_features", row.get("Features", ""))

        if "Feature_Names" in df_top3.columns:
            log_param_safe(f"{model_prefix}_top{rank}_feature_names", row.get("Feature_Names", ""))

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


def log_folder_files(folder_path, artifact_folder, extensions=None):
    if not LOG_ARTIFACTS:
        print(f"Artifact logging disabled. Skipping folder: {artifact_folder}")
        return

    folder = Path(folder_path)

    if not folder.exists():
        print(f"Folder not found: {folder}")
        return

    if extensions is None:
        extensions = [".png", ".jpg", ".jpeg", ".xlsx", ".xls", ".csv", ".txt", ".json"]

    logged_count = 0

    for file_path in folder.rglob("*"):
        if not file_path.is_file():
            continue

        if file_path.suffix.lower() not in extensions:
            continue

        if IS_REMOTE_TRACKING and not LOG_RAW_DATA:
            if is_private_or_raw_artifact(file_path.name, file_path):
                print(f"Skipped private/raw folder artifact for remote tracking: {file_path}")
                continue

        mlflow.log_artifact(str(file_path), artifact_path=artifact_folder)
        print(f"Logged folder file: {file_path}")
        logged_count += 1

    print(f"Total files logged from {folder}: {logged_count}")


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

    if not IS_REMOTE_TRACKING:
        mlflow.log_param("tracking_db", str(MLFLOW_DB))


# ============================================================
# 4) FILE CONFIGS
# ============================================================

def build_standard_model_files(root, model_key, model_file_label, shap_folder_name):
    return {
        "files": {
            "config_current": p(root, "configs/config.yaml"),

            f"{model_key}_raw_file": p(
                root,
                "data/raw/ALL FEATURES OLDER - Pes Planus and Control JUNE 25.xlsx",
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
            f"{model_key}_shap_excel": first_existing_path([
                p(root, f"output-flatfoot/{DATASET_PREFIX}_SHAP_data_{model_file_label}.xlsx"),
                p(root, f"output-flatfoot/{DATASET_PREFIX}_SHAP_data.xlsx"),
                p(root, f"results/{DATASET_PREFIX}_SHAP_data_{model_file_label}.xlsx"),
                p(root, f"results/{DATASET_PREFIX}_SHAP_data.xlsx"),
            ]),
        },
        "folders": {
            f"{model_key}_shap_plots": first_existing_path([
                p(root, f"output-flatfoot/{shap_folder_name}"),
                p(root, f"output-flatfoot/{DATASET_PREFIX}_SHAP"),
                p(root, f"results/{shap_folder_name}"),
                p(root, f"results/{DATASET_PREFIX}_SHAP"),
            ]),
            f"{model_key}_checkpoints": first_existing_path([
                p(root, "results/mlp_checkpoints"),
                p(root, "results/LSTM_GRU_checkpoints"),
                p(root, "results/checkpoints"),
            ]),
        },
    }


svm_config = build_standard_model_files(
    root=SVM_ROOT,
    model_key="svm",
    model_file_label="RBF",
    shap_folder_name=f"{DATASET_PREFIX}_SHAP",
)

xgb_config = build_standard_model_files(
    root=XGB_ROOT,
    model_key="xgboost",
    model_file_label="XGBoost",
    shap_folder_name=f"{DATASET_PREFIX}_SHAP",
)

rf_config = build_standard_model_files(
    root=RF_ROOT,
    model_key="random_forest",
    model_file_label="RandomForest",
    shap_folder_name=f"{DATASET_PREFIX}_SHAP_RandomForest",
)

mlp_config = build_standard_model_files(
    root=MLP_ROOT,
    model_key="mlp",
    model_file_label="MLP",
    shap_folder_name=f"{DATASET_PREFIX}_SHAP_MLP",
)

catboost_config = build_standard_model_files(
    root=CATBOOST_ROOT,
    model_key="catboost",
    model_file_label="CatBoost",
    shap_folder_name=f"{DATASET_PREFIX}_SHAP_CatBoost",
)

lightgbm_config = build_standard_model_files(
    root=LIGHTGBM_ROOT,
    model_key="lightgbm",
    model_file_label="LightGBM",
    shap_folder_name=f"{DATASET_PREFIX}_SHAP_LightGBM",
)

ft_transformer_config = build_standard_model_files(
    root=FT_TRANSFORMER_ROOT,
    model_key="ft_transformer",
    model_file_label="FTTransformer",
    shap_folder_name=f"{DATASET_PREFIX}_SHAP_FTTransformer",
)

lstm_gru_config = build_standard_model_files(
    root=LSTM_GRU_ROOT,
    model_key="lstm_gru",
    model_file_label="LSTM_GRU",
    shap_folder_name=f"{DATASET_PREFIX}_SHAP_LSTM_GRU",
)


MODEL_CONFIGS = [
    {
        "model_key": "svm",
        "model_type": "SVM_RBF",
        "root": SVM_ROOT,
        "files": svm_config["files"],
        "folders": svm_config["folders"],
        "artifact_folder": "flatfoot_svm_files",
        "shap_artifact_folder": "svm_shap_plots",
        "run_name": "Flatfoot_2024_SVM_RBF_All_Files",
    },
    {
        "model_key": "xgboost",
        "model_type": "XGBoost",
        "root": XGB_ROOT,
        "files": xgb_config["files"],
        "folders": xgb_config["folders"],
        "artifact_folder": "flatfoot_xgboost_files",
        "shap_artifact_folder": "xgboost_shap_plots",
        "run_name": "Flatfoot_2024_XGBoost_All_Files",
    },
    {
        "model_key": "random_forest",
        "model_type": "RandomForest",
        "root": RF_ROOT,
        "files": rf_config["files"],
        "folders": rf_config["folders"],
        "artifact_folder": "flatfoot_random_forest_files",
        "shap_artifact_folder": "random_forest_shap_plots",
        "run_name": "Flatfoot_2024_RandomForest_All_Files",
    },
    {
        "model_key": "mlp",
        "model_type": "MLP",
        "root": MLP_ROOT,
        "files": mlp_config["files"],
        "folders": mlp_config["folders"],
        "artifact_folder": "flatfoot_mlp_files",
        "shap_artifact_folder": "mlp_shap_plots",
        "run_name": "Flatfoot_2024_MLP_All_Files",
    },
    {
        "model_key": "catboost",
        "model_type": "CatBoost",
        "root": CATBOOST_ROOT,
        "files": catboost_config["files"],
        "folders": catboost_config["folders"],
        "artifact_folder": "flatfoot_catboost_files",
        "shap_artifact_folder": "catboost_shap_plots",
        "run_name": "Flatfoot_2024_CatBoost_All_Files",
    },
    {
        "model_key": "lightgbm",
        "model_type": "LightGBM",
        "root": LIGHTGBM_ROOT,
        "files": lightgbm_config["files"],
        "folders": lightgbm_config["folders"],
        "artifact_folder": "flatfoot_lightgbm_files",
        "shap_artifact_folder": "lightgbm_shap_plots",
        "run_name": "Flatfoot_2024_LightGBM_All_Files",
    },
    {
        "model_key": "ft_transformer",
        "model_type": "FTTransformer",
        "root": FT_TRANSFORMER_ROOT,
        "files": ft_transformer_config["files"],
        "folders": ft_transformer_config["folders"],
        "artifact_folder": "flatfoot_ft_transformer_files",
        "shap_artifact_folder": "ft_transformer_shap_plots",
        "run_name": "Flatfoot_2024_FTTransformer_All_Files",
    },
    {
        "model_key": "lstm_gru",
        "model_type": "LSTM_GRU",
        "root": LSTM_GRU_ROOT,
        "files": lstm_gru_config["files"],
        "folders": lstm_gru_config["folders"],
        "artifact_folder": "flatfoot_lstm_gru_files",
        "shap_artifact_folder": "lstm_gru_shap_plots",
        "run_name": "Flatfoot_2024_LSTM_GRU_All_Files",
    },
]


def log_text_artifact(text, output_file, artifact_folder):
    output_file = Path(output_file)
    output_file.parent.mkdir(parents=True, exist_ok=True)
    output_file.write_text(text, encoding="utf-8")
    mlflow.log_artifact(str(output_file), artifact_path=artifact_folder)
    print(f"Logged manifest: {artifact_folder}/{output_file.name}")


def log_file_key(files, file_key, artifact_folder):
    if file_key not in files:
        return 0

    path = Path(files[file_key])

    if not path.exists():
        print(f"Skipped missing file: {path}")
        return 0

    if not LOG_ARTIFACTS:
        print(f"Artifact logging disabled. Skipping file: {path}")
        return 0

    if IS_REMOTE_TRACKING and not LOG_RAW_DATA and is_private_or_raw_artifact(file_key, path):
        print(f"Skipped private/raw artifact for remote tracking: {path}")
        return 0

    mlflow.log_artifact(str(path), artifact_path=artifact_folder)
    print(f"Logged file: {path}")
    return 1


def log_phase_artifacts(model_key, files, folders, output_dir):
    phase_map = [
        (
            "step_00_inputs_and_config",
            "Inputs, model config, feature-name workbook, and correlation-reference workbook. Raw files stay skipped on remote runs unless LOG_MLFLOW_RAW_DATA=true.",
            ["config_current", f"{model_key}_raw_file", "feature_names_file"],
            [],
        ),
        (
            "step_01_review_features",
            "Step 1 output after reviewing/keeping joint-angle and temporal-spatial features.",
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
            "Step 3 train/test split files.",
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

    logged_count = 0

    for phase_folder, phase_description, file_keys, folder_keys in phase_map:
        artifact_folder = f"{phase_folder}/{model_key}"
        log_text_artifact(
            phase_description,
            Path(output_dir) / model_key / phase_folder / "README.txt",
            artifact_folder,
        )
        logged_count += 1

        for file_key in file_keys:
            logged_count += log_file_key(files, file_key, artifact_folder)

        for folder_key in folder_keys:
            if folder_key not in folders:
                continue

            folder_path = Path(folders[folder_key])
            extensions = [".png", ".jpg", ".jpeg"] if "shap_plots" in folder_key else [".pt", ".pth", ".pkl", ".joblib", ".json", ".txt", ".png"]

            if folder_path.exists():
                log_folder_files(
                    folder_path=folder_path,
                    artifact_folder=artifact_folder,
                    extensions=extensions,
                )
            else:
                log_text_artifact(
                    f"{phase_description}\nFolder not found: {folder_path}",
                    Path(output_dir) / model_key / phase_folder / f"{folder_key}_MISSING.txt",
                    artifact_folder,
                )
                logged_count += 1

    return logged_count
def log_model_run(model_config, active_experiment_name):
    model_key = model_config["model_key"]
    model_type = model_config["model_type"]
    root = model_config["root"]
    files = model_config["files"]
    folders = model_config["folders"]
    run_name = model_config["run_name"]

    top3_key = f"{model_key}_scores_top3"
    test_key = f"{model_key}_test_file"

    top3 = read_top3_file(files[top3_key])
    analysis_output_dir = SVM_ROOT / "mlflow_analysis_tables" / DATASET_PREFIX

    with mlflow.start_run(run_name=run_name):
        log_common_run_params(model_type, active_experiment_name, root)

        if LOG_SCALAR_METRICS:
            log_top3_metrics(top3, model_prefix=model_key)
        else:
            print("Scalar metric logging disabled.")

        log_test_class_counts(files[test_key], model_prefix=model_key)

        logged_count = log_phase_artifacts(
            model_key=model_key,
            files=files,
            folders=folders,
            output_dir=analysis_output_dir,
        )

        mlflow.log_metric("logged_artifact_file_count", logged_count)
        print(f"Run artifact URI: {mlflow.active_run().info.artifact_uri}")
        print(f"Logged artifact files/manifests for {model_key}: {logged_count}")

    print(f"Done. {DATASET_NAME} {model_type} run logged successfully.")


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

    print("\nDone. Flatfoot MLflow logging finished.")

    if failed_models:
        print(f"Models with errors: {failed_models}")
    else:
        print("All models logged successfully.")


if __name__ == "__main__":
    main()