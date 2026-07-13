"""
src/components/data_transformation.py
--------------------------------------
Builds and applies a Scikit-Learn ColumnTransformer preprocessing pipeline.

Numerical pipeline:
    SimpleImputer(strategy="median")  →  StandardScaler()

Categorical pipeline:
    SimpleImputer(strategy="most_frequent")  →  OneHotEncoder(handle_unknown="ignore")

The fitted preprocessor is saved to `artifacts/preprocessor.pkl` so the
prediction pipeline can apply identical transformations at inference time.
"""

import os
import sys
import logging
from dataclasses import dataclass

import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

import src.logger  # noqa: F401
from src.exception import CustomException
from src.utils import save_object

logger = logging.getLogger(__name__)


# ── Configuration dataclass ───────────────────────────────────────────────────

@dataclass
class DataTransformationConfig:
    """Paths and column definitions for the transformation stage."""

    preprocessor_obj_file_path: str = os.path.join("artifacts", "preprocessor.pkl")

    # Numerical input features
    numerical_columns: tuple = ("reading_score", "writing_score")

    # Categorical input features
    categorical_columns: tuple = (
        "gender",
        "race_ethnicity",
        "parental_level_of_education",
        "lunch",
        "test_preparation_course",
    )

    # Target column (excluded from feature matrix)
    target_column: str = "math_score"


# ── Component ─────────────────────────────────────────────────────────────────

class DataTransformation:
    """
    Fits a preprocessing pipeline on training data, transforms both splits,
    and saves the fitted preprocessor as an artifact.
    """

    def __init__(self):
        self.data_transformation_config = DataTransformationConfig()

    # ── Pipeline factory ──────────────────────────────────────────────────────

    def get_data_transformer_object(self) -> ColumnTransformer:
        """
        Build and return an *unfitted* ColumnTransformer Preprocessor.

        Returns
        -------
        ColumnTransformer : Composed transformer for numerical + categorical columns.

        Raises
        ------
        CustomException : On construction failure.
        """
        try:
            # ── Numerical sub-pipeline ─────────────────────────────────────
            # median imputation is robust to outliers in score distributions
            numerical_pipeline = Pipeline(steps=[
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler",  StandardScaler()),
            ])

            # ── Categorical sub-pipeline ───────────────────────────────────
            # handle_unknown="ignore" means unseen categories at inference
            # produce an all-zero OHE row instead of raising an error
            categorical_pipeline = Pipeline(steps=[
                ("imputer", SimpleImputer(strategy="most_frequent")),
                ("one_hot_encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
                # Scale OHE output so it lives on the same scale as numerical features
                ("scaler", StandardScaler(with_mean=False)),
            ])

            logger.info("Numerical columns  : %s", list(self.data_transformation_config.numerical_columns))
            logger.info("Categorical columns: %s", list(self.data_transformation_config.categorical_columns))

            # ── Combine into a single ColumnTransformer ────────────────────
            preprocessor = ColumnTransformer(transformers=[
                ("num_pipeline", numerical_pipeline,  list(self.data_transformation_config.numerical_columns)),
                ("cat_pipeline", categorical_pipeline, list(self.data_transformation_config.categorical_columns)),
            ])

            return preprocessor

        except Exception as e:
            raise CustomException(e, sys) from e

    # ── Main entry point ──────────────────────────────────────────────────────

    def initiate_data_transformation(
        self,
        train_path: str,
        test_path: str,
    ) -> tuple[np.ndarray, np.ndarray, str]:
        """
        Load the train/test CSV files, fit the preprocessor on the training
        set, transform both sets, and persist the fitted preprocessor.

        Parameters
        ----------
        train_path : Path to artifacts/train.csv.
        test_path  : Path to artifacts/test.csv.

        Returns
        -------
        tuple :
            (train_arr, test_arr, preprocessor_path)
            train_arr / test_arr are np.ndarrays with features + target
            concatenated as the last column.

        Raises
        ------
        CustomException : On any processing failure.
        """
        logger.info(">>> Data Transformation started")
        try:
            train_df = pd.read_csv(train_path)
            test_df  = pd.read_csv(test_path)
            logger.info("Train shape: %s | Test shape: %s", train_df.shape, test_df.shape)

            # ── Separate features and target ───────────────────────────────
            target = self.data_transformation_config.target_column

            X_train = train_df.drop(columns=[target])
            y_train = train_df[target]

            X_test = test_df.drop(columns=[target])
            y_test  = test_df[target]

            # ── Build and fit preprocessor ─────────────────────────────────
            preprocessing_obj = self.get_data_transformer_object()
            logger.info("Fitting preprocessor on training data …")
            X_train_transformed = preprocessing_obj.fit_transform(X_train)
            X_test_transformed  = preprocessing_obj.transform(X_test)
            logger.info(
                "Transformed train shape: %s | test shape: %s",
                X_train_transformed.shape,
                X_test_transformed.shape,
            )

            # ── Concatenate features with target (last column) ─────────────
            train_arr = np.c_[X_train_transformed, np.array(y_train)]
            test_arr  = np.c_[X_test_transformed,  np.array(y_test)]

            # ── Persist the fitted preprocessor ───────────────────────────
            save_object(
                file_path=self.data_transformation_config.preprocessor_obj_file_path,
                obj=preprocessing_obj,
            )
            logger.info(
                "Preprocessor saved → %s",
                self.data_transformation_config.preprocessor_obj_file_path,
            )
            logger.info("<<< Data Transformation completed")

            return train_arr, test_arr, self.data_transformation_config.preprocessor_obj_file_path

        except Exception as e:
            raise CustomException(e, sys) from e
