# ALL_MODELS

This repository contains the gait machine-learning model workspace used for Autism, Young vs Older Adults, and Flatfoot vs Control experiments.

The project includes multiple model-family implementations, shared MLflow logging scripts, local/Render deployment support, and documentation for storing MLflow artifacts in AWS S3.

## Main Goals

- Train and evaluate gait classification models across several datasets.
- Compare multiple model families using the same phase-based pipeline structure.
- Save model outputs, plots, tables, SHAP files, and experiment artifacts with MLflow.
- Store MLflow artifacts in AWS S3 instead of relying only on local folders or Render container storage.
- Prepare the project for a cleaner shared deployment workflow using an external artifact store and, later, a PostgreSQL backend store.

## Datasets

The workspace has been prepared around these classification tasks:

- `autism_2024`: Autism vs Control gait classification.
- `young_old_2024`: Young vs Older Adults gait classification across multiple walking speeds.
- `flatfoot_control_older_2024`: Flatfoot vs Control classification for older adults.

Some raw and processed datasets are intentionally not described in detail here because they may contain private research data. Do not commit credentials, private participant data, or AWS secrets.

## Model Families

The workspace contains separate folders for model families:

- `TASK_SVM/Gait-ML-Shap-main/Gait-ML-Shap-main`: SVM/RBF pipeline and shared all-model MLflow loggers.
- `Gait-ML-Shap-main_y_Mohamed_XGboost/Gait-ML-Shap-main`: XGBoost pipeline.
- `Gait-ML-Shap-main_y_Mohamed -Random_Forest/Gait-ML-Shap-main`: Random Forest pipeline.
- `Gait-ML-Shap-main_y_Mohamed -MLP/Gait-ML-Shap-main`: MLP pipeline.
- `Gait-ML-Shap-main_y_Mohamed -CatBoost/Gait-ML-Shap-main`: CatBoost pipeline.
- `Gait-ML-Shap-main_y_Mohamed -LightGBM/Gait-ML-Shap-main`: LightGBM pipeline.
- `Gait-ML-Shap-main_y_Mohamed -FT-Transformer/Gait-ML-Shap-main`: FT Transformer pipeline.
- `Gait-ML-Shap-main_y_Mohamed -LSTM_GRU/Gait-ML-Shap-main`: LSTM/GRU pipeline.

## Pipeline Phases

Most model folders follow the same phase structure:

1. Review and filter gait features.
2. Remove highly correlated features.
3. Split data into train and test sets.
4. Run sequential feature selection.
5. Train/evaluate model combinations.
6. Produce score tables and Top 3 model summaries.
7. Generate SHAP outputs and plots.
8. Optionally save checkpoints or final model files.

The all-model MLflow scripts organize artifacts with matching step folders, for example:

```text
step_00_inputs_and_config/
step_01_review_features/
step_02_remove_correlated_features/
step_03_train_test_split/
step_04_sfs_feature_selection/
step_05_model_combinations/
step_06_scores_and_top3/
step_07_final_shap/
step_08_model_checkpoints_optional/
```

## MLflow And AWS S3 Artifact Storage

MLflow has two important storage concepts:

- Backend store: run metadata such as experiment names, run IDs, params, metrics, and tags.
- Artifact store: output files such as Excel tables, images, SHAP outputs, plots, JSON files, and model files.

This project uses S3 as the external artifact store so artifacts are saved outside Render and outside the local machine.

Example S3 artifact roots:

```text
s3://hpl-mlflow-artifacts-test/mlflow-artifacts
s3://hpl-mlflow-artifacts-young-old/mlflow-artifacts
s3://hpl-mlflow-artifacts-flatfoot/mlflow-artifacts
```

Important: MLflow does not change the artifact root for an existing experiment. If an experiment was created with a local artifact location or the wrong bucket, create a new experiment name.

## Environment Variables

Before running S3-backed MLflow logging, set AWS and MLflow environment variables in PowerShell:

```powershell
$env:AWS_ACCESS_KEY_ID="PASTE_ACCESS_KEY_ID"
$env:AWS_SECRET_ACCESS_KEY="PASTE_SECRET_ACCESS_KEY"
$env:AWS_DEFAULT_REGION="us-east-2"

$env:MLFLOW_EXPERIMENT_NAME="Young_Old_S3"
$env:MLFLOW_ARTIFACT_ROOT="s3://hpl-mlflow-artifacts-young-old/mlflow-artifacts"
$env:LOG_MLFLOW_ARTIFACTS="true"
```

Never commit or share real AWS keys.

Optional backend-store variable:

```powershell
$env:MLFLOW_BACKEND_STORE_URI="postgresql://USER:PASSWORD@HOST:PORT/DATABASE"
```

If `MLFLOW_BACKEND_STORE_URI` is not set, the scripts use a local SQLite MLflow database.

## Run Young/Old All-Model Artifact Logging

```powershell
cd C:\Users\k6qqj\Desktop\ALL_MODELS\TASK_SVM\Gait-ML-Shap-main\Gait-ML-Shap-main

$env:MLFLOW_EXPERIMENT_NAME="Young_Old_S3"
$env:MLFLOW_ARTIFACT_ROOT="s3://hpl-mlflow-artifacts-young-old/mlflow-artifacts"
$env:AWS_DEFAULT_REGION="us-east-2"
$env:LOG_MLFLOW_ARTIFACTS="true"

& C:\Users\k6qqj\Desktop\ALL_MODELS\.venv\Scripts\python.exe .\pipelines\mlflow_log_young_old_all_models.py
```

This creates one MLflow run per model family and logs artifacts for all Young/Old speeds:

```text
normal
fast
slow
very-fast
very-slow
```

## Run Autism All-Model Artifact Logging

```powershell
cd C:\Users\k6qqj\Desktop\ALL_MODELS\TASK_SVM\Gait-ML-Shap-main\Gait-ML-Shap-main

$env:MLFLOW_EXPERIMENT_NAME="Autism_S3"
$env:MLFLOW_ARTIFACT_ROOT="s3://hpl-mlflow-artifacts-test/mlflow-artifacts"
$env:AWS_DEFAULT_REGION="us-east-2"
$env:LOG_MLFLOW_ARTIFACTS="true"

& C:\Users\k6qqj\Desktop\ALL_MODELS\.venv\Scripts\python.exe .\pipelines\mlflow_log_autism_all_models.py
```

## Run Flatfoot All-Model Artifact Logging

```powershell
cd C:\Users\k6qqj\Desktop\ALL_MODELS\TASK_SVM\Gait-ML-Shap-main\Gait-ML-Shap-main

$env:MLFLOW_EXPERIMENT_NAME="Flatfoot_S3"
$env:MLFLOW_ARTIFACT_ROOT="s3://hpl-mlflow-artifacts-flatfoot/mlflow-artifacts"
$env:AWS_DEFAULT_REGION="us-east-2"
$env:LOG_MLFLOW_ARTIFACTS="true"

& C:\Users\k6qqj\Desktop\ALL_MODELS\.venv\Scripts\python.exe .\pipelines\mlflow_log_flatfoot_all_models.py
```

## S3 Smoke Tests

The `tools` folder contains small scripts for checking cloud storage before running the full pipeline:

- `tools/mlflow_artifact_cloud_test.py`: confirms artifact upload to S3.
- `tools/mlflow_backend_uri_test.py`: confirms MLflow backend-store and artifact-store configuration.

Use a new experiment name when testing a new bucket, because old experiments keep their original artifact location.

## Documentation

Detailed setup reports are stored in:

```text
docs_output/
```

These reports explain how to create an S3 bucket, create an IAM user, generate AWS access keys, set PowerShell environment variables, and run MLflow artifact logging.

## Repository Safety Notes

Do not commit:

- `.venv/`
- `.env`
- AWS credentials
- local MLflow databases
- `mlruns/`
- temporary render folders
- private raw participant data unless the team has explicitly approved it

Generated artifacts should normally go to S3 through MLflow, not GitHub.
