"""
src/components/model_trainer.py
--------------------------------
Trains eleven regression models, tunes hyperparameters with GridSearchCV,
evaluates each on MAE / MSE / RMSE / R², selects the best model (highest R²),
and saves it to `artifacts/model.pkl`.

Models
------
Linear Regression, Ridge, Lasso, ElasticNet, Decision Tree, Random Forest,
Gradient Boosting, AdaBoost, XGBoost, CatBoost, KNeighbors Regressor
"""

import os
import sys
import logging
from dataclasses import dataclass

import numpy as np
from sklearn.linear_model import (
    LinearRegression, Ridge, Lasso, ElasticNet
)
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import (
    RandomForestRegressor,
    GradientBoostingRegressor,
    AdaBoostRegressor,
)
from sklearn.neighbors import KNeighborsRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from xgboost import XGBRegressor
from catboost import CatBoostRegressor

import src.logger  # noqa: F401
from src.exception import CustomException
from src.utils import save_object, evaluate_models

logger = logging.getLogger(__name__)


# ── Configuration dataclass ───────────────────────────────────────────────────

@dataclass
class ModelTrainerConfig:
    """File path for the serialized best model."""
    trained_model_file_path: str = os.path.join("artifacts", "model.pkl")

    # Minimum acceptable R² score; below this the pipeline fails loudly.
    r2_threshold: float = 0.60


# ── Component ─────────────────────────────────────────────────────────────────

class ModelTrainer:
    """
    Orchestrates training, hyperparameter tuning, evaluation, model selection,
    and persistence of the best regression model.
    """

    def __init__(self):
        self.model_trainer_config = ModelTrainerConfig()

    def initiate_model_trainer(
        self,
        train_array: np.ndarray,
        test_array: np.ndarray,
    ) -> float:
        """
        Run the full training workflow.

        Parameters
        ----------
        train_array : np.ndarray – last column is the target (y_train).
        test_array  : np.ndarray – last column is the target (y_test).

        Returns
        -------
        float : R² score of the best model on the test set.

        Raises
        ------
        CustomException : If training fails or best model R² < threshold.
        """
        logger.info(">>> Model Training started")
        try:
            # ── Split feature matrix and target ────────────────────────────
            X_train, y_train = train_array[:, :-1], train_array[:, -1]
            X_test,  y_test  = test_array[:,  :-1], test_array[:,  -1]
            logger.info(
                "Feature shapes – Train: %s | Test: %s",
                X_train.shape,
                X_test.shape,
            )

            # ── Define model candidates ────────────────────────────────────
            models = {
                "Linear Regression":    LinearRegression(),
                "Ridge":                Ridge(),
                "Lasso":                Lasso(),
                "ElasticNet":           ElasticNet(),
                "Decision Tree":        DecisionTreeRegressor(),
                "Random Forest":        RandomForestRegressor(),
                "Gradient Boosting":    GradientBoostingRegressor(),
                "AdaBoost":             AdaBoostRegressor(),
                "XGBoost":              XGBRegressor(verbosity=0),
                "CatBoost":             CatBoostRegressor(verbose=0),
                "KNeighbors Regressor": KNeighborsRegressor(),
            }

            # ── Hyperparameter grids ───────────────────────────────────────
            # Kept intentionally small to avoid excessive wall-clock time
            # while still demonstrating tuning discipline.
            params = {
                "Linear Regression": {},
                "Ridge": {
                    "alpha": [0.1, 1.0, 10.0],
                },
                "Lasso": {
                    "alpha": [0.1, 1.0, 10.0],
                },
                "ElasticNet": {
                    "alpha":   [0.1, 1.0],
                    "l1_ratio": [0.25, 0.5, 0.75],
                },
                "Decision Tree": {
                    "criterion":    ["squared_error", "friedman_mse"],
                    "max_depth":    [None, 5, 10],
                    "min_samples_split": [2, 5],
                },
                "Random Forest": {
                    "n_estimators": [50, 100],
                    "max_depth":    [None, 10],
                    "min_samples_split": [2, 5],
                },
                "Gradient Boosting": {
                    "n_estimators":  [100, 200],
                    "learning_rate": [0.05, 0.1],
                    "max_depth":     [3, 5],
                },
                "AdaBoost": {
                    "n_estimators":  [50, 100],
                    "learning_rate": [0.5, 1.0],
                },
                "XGBoost": {
                    "n_estimators":  [100, 200],
                    "learning_rate": [0.05, 0.1],
                    "max_depth":     [3, 6],
                },
                "CatBoost": {
                    "iterations":    [100, 200],
                    "learning_rate": [0.05, 0.1],
                    "depth":         [4, 6],
                },
                "KNeighbors Regressor": {
                    "n_neighbors": [3, 5, 7],
                    "weights":     ["uniform", "distance"],
                },
            }

            # ── Train all models and collect R² scores ─────────────────────
            model_report: dict = evaluate_models(
                X_train=X_train,
                y_train=y_train,
                X_test=X_test,
                y_test=y_test,
                models=models,
                params=params,
            )

            # ── Print comparison table ─────────────────────────────────────
            logger.info("\n%s", "─" * 55)
            logger.info("%-30s  %s", "Model", "Test R²")
            logger.info("%s", "─" * 55)
            for name, score in sorted(model_report.items(), key=lambda x: x[1], reverse=True):
                logger.info("%-30s  %.4f", name, score)
            logger.info("%s", "─" * 55)

            # ── Select best model ──────────────────────────────────────────
            best_model_name  = max(model_report, key=model_report.get)
            best_model_score = model_report[best_model_name]

            if best_model_score < self.model_trainer_config.r2_threshold:
                raise ValueError(
                    f"No model exceeded the minimum R² threshold of "
                    f"{self.model_trainer_config.r2_threshold:.2f}. "
                    f"Best was '{best_model_name}' with R²={best_model_score:.4f}."
                )

            logger.info(
                "Best model: '%s'  |  Test R² = %.4f",
                best_model_name,
                best_model_score,
            )

            # ── Re-fit best model on full training data with best params ───
            # evaluate_models already called refit=True in GridSearchCV,
            # so we retrieve the estimator and fit it one final time.
            best_estimator = models[best_model_name]
            best_param_grid = params.get(best_model_name, {})

            if best_param_grid:
                from sklearn.model_selection import GridSearchCV
                gs = GridSearchCV(
                    estimator=best_estimator,
                    param_grid=best_param_grid,
                    cv=3,
                    scoring="r2",
                    n_jobs=-1,
                    refit=True,
                )
                gs.fit(X_train, y_train)
                final_model = gs.best_estimator_
            else:
                best_estimator.fit(X_train, y_train)
                final_model = best_estimator

            # ── Full evaluation on test set ────────────────────────────────
            y_pred = final_model.predict(X_test)
            mae    = mean_absolute_error(y_test, y_pred)
            mse    = mean_squared_error(y_test, y_pred)
            rmse   = np.sqrt(mse)
            r2     = r2_score(y_test, y_pred)

            logger.info(
                "\nFinal Evaluation – %s\n"
                "  MAE  : %.4f\n"
                "  MSE  : %.4f\n"
                "  RMSE : %.4f\n"
                "  R²   : %.4f",
                best_model_name, mae, mse, rmse, r2,
            )

            # ── Save the best model ────────────────────────────────────────
            save_object(
                file_path=self.model_trainer_config.trained_model_file_path,
                obj=final_model,
            )
            logger.info(
                "Best model saved → %s",
                self.model_trainer_config.trained_model_file_path,
            )
            logger.info("<<< Model Training completed")

            return r2

        except Exception as e:
            raise CustomException(e, sys) from e
