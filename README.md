# miniDL — Midterm Project for Deep Learning Course

## Overview

miniDL is a full machine learning pipeline built to predict mechanical and functional properties of friction-processed composites from small experimental datasets (only 36 to 72 samples). The whole project is focused on keeping things simple, avoiding overfitting, making models understandable, and tracking everything properly.

## Key Features

- 10 regression models (Linear, Ridge, ElasticNet, SVR, GPR, RandomForest, ExtraTrees, GradientBoosting, XGBoost, MLPRegressor)
- Single-output and multi-output regression pipelines
- Discretization support (continuous to categorical inputs)
- MLflow integration for experiment tracking, model versioning, and artifact storage
- Cross-validation (k-Fold, LOOCV, Nested CV) for small-data robustness
- Uncertainty quantification (GPR native + bootstrap)
- XAI (SHAP, LIME, Permutation Importance, Tree Interpreter)
- Automatic best-model selection based on multi-criteria scoring
- Comprehensive EDA (QQ-plots, KDE, Box-plots, Pair-plots, statistical tests)

## Quick Start

```bash
# Clone the repository
git clone https://github.com/your-username/minidl.git
cd minidl

# Install dependencies
pip install -r requirements.txt

# Run mlflow server
mlflow server --port 1234

# Run the pipeline
python run.py

# View MLflow UI
mlflow ui --port 1234 / or simply open http://localhost:1234
