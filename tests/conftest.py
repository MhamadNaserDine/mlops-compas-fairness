"""Shared pytest settings.

Tests that need the downloaded data, the trained models or the MLflow registry are
skipped (with a reason) until `uv run compas-pipeline` has been run once.
"""
import pytest

from compas_fairness import config as cfg

RAW_AVAILABLE = cfg.RAW_CSV.exists()
SPLIT_AVAILABLE = cfg.TRAIN_CSV.exists() and cfg.TEST_CSV.exists()
REGISTRY_AVAILABLE = (cfg.PROJECT_ROOT / "mlflow.db").exists() and (
    cfg.MODELS_DIR / "logreg_threshold_optimizer.joblib"
).exists()

needs_raw = pytest.mark.skipif(not RAW_AVAILABLE, reason="raw data not downloaded: run the pipeline first")
needs_split = pytest.mark.skipif(not SPLIT_AVAILABLE, reason="train/test split missing: run the pipeline first")
needs_registry = pytest.mark.skipif(not REGISTRY_AVAILABLE, reason="MLflow registry missing: run the pipeline first")
