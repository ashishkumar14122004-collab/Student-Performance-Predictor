"""
app.py
------
Flask web application for the Student Performance Prediction System.

Routes
------
GET  /            → Render the prediction form (home.html).
POST /predictdata → Accept form data, run prediction, render result.
"""

import sys
import logging

from flask import Flask, request, render_template

import src.logger  # noqa: F401  – activates project-wide logging
from src.exception import CustomException
from src.pipeline.predict_pipeline import CustomData, PredictPipeline

logger = logging.getLogger(__name__)

# ── Flask application factory ─────────────────────────────────────────────────
application = Flask(__name__)
app = application  # gunicorn-friendly alias


# ── Routes ────────────────────────────────────────────────────────────────────

@app.route("/")
def index():
    """Render the home page with the input form."""
    return render_template("home.html")


@app.route("/predictdata", methods=["GET", "POST"])
def predict_datapoint():
    """
    Handle prediction requests.

    GET  → Render the empty form.
    POST → Validate inputs, run prediction pipeline, render result.
    """
    if request.method == "GET":
        return render_template("home.html")

    try:
        # ── Extract form values ────────────────────────────────────────────
        data = CustomData(
            gender                      = request.form.get("gender"),
            race_ethnicity              = request.form.get("ethnicity"),
            parental_level_of_education = request.form.get("parental_level_of_education"),
            lunch                       = request.form.get("lunch"),
            test_preparation_course     = request.form.get("test_preparation_course"),
            reading_score               = int(request.form.get("reading_score")),
            writing_score               = int(request.form.get("writing_score")),
        )

        # ── Build DataFrame and predict ────────────────────────────────────
        pred_df          = data.get_data_as_dataframe()
        predict_pipeline = PredictPipeline()
        results          = predict_pipeline.predict(pred_df)

        logger.info("Prediction request successful – predicted score: %.2f", results)

        return render_template(
            "home.html",
            results=results,
        )

    except CustomException as ce:
        logger.error("Prediction failed: %s", ce)
        return render_template(
            "home.html",
            error=str(ce),
        )
    except Exception as e:
        error = CustomException(e, sys)
        logger.error("Unexpected error during prediction: %s", error)
        return render_template(
            "home.html",
            error="An unexpected error occurred. Please try again.",
        )


# ── Entry point ───────────────────────────────────────────────────────────────
if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=False)
