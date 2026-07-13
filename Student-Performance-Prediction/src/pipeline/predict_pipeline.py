"""
src/pipeline/predict_pipeline.py
----------------------------------
Provides two classes used by the Flask web application:

CustomData
    A plain-data object that holds one student's input features and can
    convert itself to a pandas DataFrame ready for the preprocessor.

PredictPipeline
    Loads `artifacts/preprocessor.pkl` and `artifacts/model.pkl` at
    inference time and returns a predicted math score.
"""

import os
import sys
import logging

import pandas as pd

import src.logger  # noqa: F401
from src.exception import CustomException
from src.utils import load_object

logger = logging.getLogger(__name__)


# ── Data holder ───────────────────────────────────────────────────────────────

class CustomData:
    """
    Holds the seven input features for a single prediction request and
    converts them to a one-row DataFrame with the exact column names the
    preprocessor was trained on.

    Parameters
    ----------
    gender                      : "male" or "female"
    race_ethnicity              : "group A" … "group E"
    parental_level_of_education : e.g. "bachelor's degree"
    lunch                       : "standard" or "free/reduced"
    test_preparation_course     : "completed" or "none"
    reading_score               : int in [0, 100]
    writing_score               : int in [0, 100]
    """

    def __init__(
        self,
        gender: str,
        race_ethnicity: str,
        parental_level_of_education: str,
        lunch: str,
        test_preparation_course: str,
        reading_score: int,
        writing_score: int,
    ):
        self.gender                      = gender
        self.race_ethnicity              = race_ethnicity
        self.parental_level_of_education = parental_level_of_education
        self.lunch                       = lunch
        self.test_preparation_course     = test_preparation_course
        self.reading_score               = reading_score
        self.writing_score               = writing_score

    def get_data_as_dataframe(self) -> pd.DataFrame:
        """
        Return a single-row DataFrame mirroring the training feature schema.
        Column names must match exactly what the preprocessor was fitted on.
        """
        try:
            data_dict = {
                "gender":                      [self.gender],
                "race_ethnicity":              [self.race_ethnicity],
                "parental_level_of_education": [self.parental_level_of_education],
                "lunch":                       [self.lunch],
                "test_preparation_course":     [self.test_preparation_course],
                "reading_score":               [self.reading_score],
                "writing_score":               [self.writing_score],
            }
            df = pd.DataFrame(data_dict)
            logger.info("Input DataFrame created:\n%s", df.to_string())
            return df
        except Exception as e:
            raise CustomException(e, sys) from e


# ── Prediction pipeline ───────────────────────────────────────────────────────

class PredictPipeline:
    """
    Loads saved artifacts and produces a predicted math score for a given
    input DataFrame.
    """

    def __init__(self):
        # Resolve artifact paths relative to the project root
        project_root = os.path.dirname(
            os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        )
        self.model_path       = os.path.join(project_root, "artifacts", "model.pkl")
        self.preprocessor_path = os.path.join(project_root, "artifacts", "preprocessor.pkl")

    def predict(self, features: pd.DataFrame) -> float:
        """
        Transform `features` with the saved preprocessor and return the
        model's predicted math score.

        Parameters
        ----------
        features : pd.DataFrame – one-row DataFrame from CustomData.get_data_as_dataframe().

        Returns
        -------
        float : Predicted math score rounded to 2 decimal places.

        Raises
        ------
        CustomException : If artifacts are missing or prediction fails.
        """
        try:
            logger.info("Loading preprocessor from: %s", self.preprocessor_path)
            preprocessor = load_object(self.preprocessor_path)

            logger.info("Loading model from: %s", self.model_path)
            model = load_object(self.model_path)

            # Apply the same transformation used during training
            data_scaled = preprocessor.transform(features)
            prediction  = model.predict(data_scaled)

            predicted_score = round(float(prediction[0]), 2)
            logger.info("Predicted math score: %s", predicted_score)
            return predicted_score

        except Exception as e:
            raise CustomException(e, sys) from e
