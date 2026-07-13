"""
src/components/data_validation.py
----------------------------------
Validates ingested DataFrames for:
  - Presence of all required columns (schema check).
  - Numeric range [0, 100] for score columns.

Validation is intentionally lightweight and fast – it is meant to catch
obvious issues before the expensive transformation / training stages run.
"""

import sys
import logging
from dataclasses import dataclass, field
from typing import List

import pandas as pd

import src.logger  # noqa: F401
from src.exception import CustomException

logger = logging.getLogger(__name__)


# ── Configuration dataclass ───────────────────────────────────────────────────

@dataclass
class DataValidationConfig:
    """Schema definition for the student performance dataset."""

    # Features the model will be trained on
    required_columns: List[str] = field(default_factory=lambda: [
        "gender",
        "race_ethnicity",
        "parental_level_of_education",
        "lunch",
        "test_preparation_course",
        "reading_score",
        "writing_score",
        "math_score",          # target column
    ])

    # Columns that must be numeric and within [0, 100]
    numeric_score_columns: List[str] = field(default_factory=lambda: [
        "reading_score",
        "writing_score",
        "math_score",
    ])

    score_min: float = 0.0
    score_max: float = 100.0


# ── Component ─────────────────────────────────────────────────────────────────

class DataValidator:
    """
    Validates a DataFrame against the expected schema.

    Parameters
    ----------
    df : pd.DataFrame – the DataFrame to validate.
    """

    def __init__(self, df: pd.DataFrame):
        self.df = df
        self.config = DataValidationConfig()

    def validate(self) -> bool:
        """
        Run all validation checks.

        Returns
        -------
        bool : True if all checks pass.

        Raises
        ------
        CustomException : If any mandatory check fails.
        """
        logger.info(">>> Data Validation started")
        try:
            self._check_required_columns()
            self._check_numeric_ranges()
            logger.info("<<< Data Validation passed – schema is valid")
            return True
        except CustomException:
            raise
        except Exception as e:
            raise CustomException(e, sys) from e

    # ── Private helpers ───────────────────────────────────────────────────────

    def _check_required_columns(self) -> None:
        """Raise if any expected column is absent from the DataFrame."""
        missing = [
            col for col in self.config.required_columns
            if col not in self.df.columns
        ]
        if missing:
            msg = f"Missing columns in dataset: {missing}"
            logger.error(msg)
            raise CustomException(ValueError(msg), sys)
        logger.info("Column schema check passed. All %d columns present.", len(self.config.required_columns))

    def _check_numeric_ranges(self) -> None:
        """
        Warn if any score column contains values outside [0, 100].
        We log a WARNING rather than raising so the pipeline can still run
        with potentially noisy real-world data.
        """
        for col in self.config.numeric_score_columns:
            if col not in self.df.columns:
                continue  # already caught by _check_required_columns
            out_of_range = self.df[
                (self.df[col] < self.config.score_min) |
                (self.df[col] > self.config.score_max)
            ]
            if len(out_of_range) > 0:
                logger.warning(
                    "Column '%s' has %d rows outside [%s, %s].",
                    col,
                    len(out_of_range),
                    self.config.score_min,
                    self.config.score_max,
                )
            else:
                logger.info("Column '%s' range check passed.", col)
