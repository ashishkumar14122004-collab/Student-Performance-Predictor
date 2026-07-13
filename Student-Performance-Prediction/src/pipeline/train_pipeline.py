"""
src/pipeline/train_pipeline.py
--------------------------------
Orchestrates the complete training workflow by sequentially invoking:

    1. DataIngestion   → produces train.csv / test.csv
    2. DataValidator   → validates schema and score ranges
    3. DataTransformation → fits preprocessor, saves preprocessor.pkl
    4. ModelTrainer    → trains, tunes, selects, saves model.pkl

Run directly:
    python -m src.pipeline.train_pipeline
"""

import sys
import logging

import pandas as pd

import src.logger  # noqa: F401
from src.exception import CustomException
from src.components.data_ingestion      import DataIngestion
from src.components.data_validation     import DataValidator
from src.components.data_transformation import DataTransformation
from src.components.model_trainer       import ModelTrainer

logger = logging.getLogger(__name__)


class TrainPipeline:
    """
    Single entry-point that executes every stage of the ML training pipeline
    in the correct order.
    """

    def run_pipeline(self) -> float:
        """
        Execute all pipeline stages end-to-end.

        Returns
        -------
        float : Test R² score of the selected best model.

        Raises
        ------
        CustomException : If any stage fails; the exception is logged before re-raising.
        """
        logger.info("=" * 60)
        logger.info("         TRAINING PIPELINE – STARTED")
        logger.info("=" * 60)

        try:
            # ── Stage 1: Data Ingestion ────────────────────────────────────
            logger.info("[1/4] Data Ingestion …")
            data_ingestion = DataIngestion()
            train_path, test_path = data_ingestion.initiate_data_ingestion()

            # ── Stage 2: Data Validation ───────────────────────────────────
            logger.info("[2/4] Data Validation …")
            train_df = pd.read_csv(train_path)
            DataValidator(train_df).validate()

            # ── Stage 3: Data Transformation ──────────────────────────────
            logger.info("[3/4] Data Transformation …")
            data_transformation = DataTransformation()
            train_arr, test_arr, _ = data_transformation.initiate_data_transformation(
                train_path, test_path
            )

            # ── Stage 4: Model Training ────────────────────────────────────
            logger.info("[4/4] Model Training …")
            model_trainer = ModelTrainer()
            r2_score = model_trainer.initiate_model_trainer(train_arr, test_arr)

            logger.info("=" * 60)
            logger.info("  TRAINING PIPELINE COMPLETED  |  Best R² = %.4f", r2_score)
            logger.info("=" * 60)
            return r2_score

        except CustomException:
            raise
        except Exception as e:
            error = CustomException(e, sys)
            logger.error("Training pipeline failed: %s", error)
            raise error from e


# ── Allow direct execution ────────────────────────────────────────────────────
if __name__ == "__main__":
    pipeline = TrainPipeline()
    pipeline.run_pipeline()
