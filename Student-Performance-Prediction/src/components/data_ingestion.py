"""
src/components/data_ingestion.py
---------------------------------
Responsible for loading the raw dataset from disk and splitting it into
train / test CSV files saved under `artifacts/`.

Flow
----
1. Read raw CSV from the configured source path.
2. Save a raw copy to artifacts/raw.csv.
3. Split 80 / 20 → artifacts/train.csv + artifacts/test.csv.
4. Return paths to the two split files for the next stage.
"""

import os
import sys
import logging
from dataclasses import dataclass

import pandas as pd
from sklearn.model_selection import train_test_split

# Activate project-wide logging as early as possible
import src.logger  # noqa: F401  (side-effect import – configures root logger)
from src.exception import CustomException

logger = logging.getLogger(__name__)


# ── Configuration dataclass ───────────────────────────────────────────────────

@dataclass
class DataIngestionConfig:
    """
    All file paths used by the DataIngestion component.
    Defaults point to the standard `artifacts/` layout.
    """
    train_data_path: str = os.path.join("artifacts", "train.csv")
    test_data_path:  str = os.path.join("artifacts", "test.csv")
    raw_data_path:   str = os.path.join("artifacts", "raw.csv")


# ── Component ─────────────────────────────────────────────────────────────────

class DataIngestion:
    """
    Loads raw data from CSV, persists it, and splits into train/test sets.

    Attributes
    ----------
    ingestion_config : DataIngestionConfig instance holding all path settings.
    """

    def __init__(self):
        self.ingestion_config = DataIngestionConfig()

    def initiate_data_ingestion(self) -> tuple[str, str]:
        """
        Execute the full ingestion workflow.

        Returns
        -------
        tuple[str, str]
            (train_data_path, test_data_path) – paths to the saved CSV splits.

        Raises
        ------
        CustomException : On any I/O or processing failure.
        """
        logger.info(">>> Data Ingestion started")
        try:
            # ── Step 1: Locate the raw dataset ────────────────────────────
            # The CSV lives inside data/ at the project root.
            # __file__ is  src/components/data_ingestion.py
            # Walk up two levels  →  project root  →  data/stud.csv
            project_root = os.path.dirname(
                os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
            )
            raw_csv_path = os.path.join(project_root, "data", "stud.csv")

            if not os.path.exists(raw_csv_path):
                raise FileNotFoundError(
                    f"Raw dataset not found at '{raw_csv_path}'. "
                    "Please place 'stud.csv' inside the data/ directory."
                )

            df = pd.read_csv(raw_csv_path)
            logger.info("Raw dataset loaded: %d rows × %d columns", *df.shape)

            # ── Step 2: Persist a raw copy ─────────────────────────────────
            os.makedirs(os.path.dirname(self.ingestion_config.raw_data_path), exist_ok=True)
            df.to_csv(self.ingestion_config.raw_data_path, index=False, header=True)
            logger.info("Raw data saved → %s", self.ingestion_config.raw_data_path)

            # ── Step 3: Train / test split (80 / 20, stratify not needed for regression) ──
            train_set, test_set = train_test_split(df, test_size=0.2, random_state=42)

            train_set.to_csv(self.ingestion_config.train_data_path, index=False, header=True)
            test_set.to_csv(self.ingestion_config.test_data_path, index=False, header=True)

            logger.info(
                "Train set saved → %s  (%d rows)",
                self.ingestion_config.train_data_path,
                len(train_set),
            )
            logger.info(
                "Test set saved  → %s  (%d rows)",
                self.ingestion_config.test_data_path,
                len(test_set),
            )
            logger.info("<<< Data Ingestion completed")

            return (
                self.ingestion_config.train_data_path,
                self.ingestion_config.test_data_path,
            )

        except Exception as e:
            raise CustomException(e, sys) from e
