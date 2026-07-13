"""
src/utils.py
------------
Shared utility functions used across all pipeline components.

Functions
---------
save_object     : Serialize any Python object to disk with joblib.
load_object     : Deserialize a Python object from disk with joblib.
evaluate_models : Train multiple regressors with GridSearchCV and return R² scores.
"""

import os
import sys
import logging
import joblib
import numpy as np

from sklearn.model_selection import GridSearchCV
from sklearn.metrics import r2_score

from src.exception import CustomException

logger = logging.getLogger(__name__)


# ── Object persistence ────────────────────────────────────────────────────────

def save_object(file_path: str, obj: object) -> None:
    """
    Serialize `obj` to `file_path` using joblib.

    Creates all parent directories if they do not already exist so callers
    never need to worry about directory creation.

    Parameters
    ----------
    file_path : Destination path for the serialized object (e.g., artifacts/model.pkl).
    obj       : Any Python object to serialize.

    Raises
    ------
    CustomException : If a filesystem or serialization error occurs.
    """
    try:
        dir_path = os.path.dirname(file_path)
        os.makedirs(dir_path, exist_ok=True)
        joblib.dump(obj, file_path)
        logger.info("Object saved successfully to: %s", file_path)
    except Exception as e:
        raise CustomException(e, sys) from e


def load_object(file_path: str) -> object:
    """
    Deserialize an object from `file_path` using joblib.

    Parameters
    ----------
    file_path : Path to the serialized artifact.

    Returns
    -------
    object : The deserialized Python object.

    Raises
    ------
    CustomException : If the file does not exist or deserialization fails.
    """
    try:
        if not os.path.exists(file_path):
            raise FileNotFoundError(f"Artifact not found at path: {file_path}")
        obj = joblib.load(file_path)
        logger.info("Object loaded successfully from: %s", file_path)
        return obj
    except Exception as e:
        raise CustomException(e, sys) from e


# ── Model evaluation ──────────────────────────────────────────────────────────

def evaluate_models(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    models: dict,
    params: dict,
) -> dict:
    """
    Train each model in `models` with `GridSearchCV` hyperparameter tuning
    and return a dictionary mapping model name → R² Score on the test set.

    Parameters
    ----------
    X_train : Training feature matrix (already preprocessed).
    y_train : Training target vector.
    X_test  : Test feature matrix (already preprocessed).
    y_test  : Test target vector.
    models  : Dict of {name: estimator_instance}.
    params  : Dict of {name: param_grid_dict} for GridSearchCV.

    Returns
    -------
    dict : {model_name: r2_score_on_test}

    Raises
    ------
    CustomException : If any training or evaluation error occurs.
    """
    try:
        report = {}

        for model_name, model in models.items():
            param_grid = params.get(model_name, {})

            # ── Hyperparameter search ──────────────────────────────────────
            if param_grid:
                gs = GridSearchCV(
                    estimator=model,
                    param_grid=param_grid,
                    cv=3,
                    scoring="r2",
                    n_jobs=-1,
                    refit=True,
                )
                gs.fit(X_train, y_train)
                best_model = gs.best_estimator_
                logger.info(
                    "%s best params: %s | CV R²: %.4f",
                    model_name,
                    gs.best_params_,
                    gs.best_score_,
                )
            else:
                # No hyperparameters to tune – fit directly
                model.fit(X_train, y_train)
                best_model = model

            # ── Evaluate on held-out test set ──────────────────────────────
            y_test_pred = best_model.predict(X_test)
            test_r2 = r2_score(y_test, y_test_pred)
            report[model_name] = test_r2

            logger.info("%-30s  Test R²: %.4f", model_name, test_r2)

        return report

    except Exception as e:
        raise CustomException(e, sys) from e
