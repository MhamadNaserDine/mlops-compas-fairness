"""MLflow pyfunc wrapper for LR + ThresholdOptimizer.

ThresholdOptimizer needs the sensitive attribute (race) at prediction time,
so the model input is: age, priors_count, c_charge_degree, race.
"""
import joblib
import mlflow
import numpy as np
import pandas as pd

from compas_fairness import config as cfg

FEATURES = cfg.NUM_FEATURES + cfg.CAT_FEATURES


class FairRiskModel(mlflow.pyfunc.PythonModel):
    def load_context(self, context):
        self.fair = joblib.load(context.artifacts["threshold_optimizer"])

    def predict(self, context, model_input, params=None):
        X = model_input[FEATURES]
        A = model_input[cfg.SENSITIVE]
        high = self.fair.predict(X, sensitive_features=A, random_state=cfg.SEED)
        proba = self.fair.estimator.predict_proba(X)[:, 1]
        return pd.DataFrame({
            "proba_logreg": proba,                     # score of the underlying LR
            "high_risk": np.asarray(high).astype(int)  # decision after ThresholdOptimizer
        })
