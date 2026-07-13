# Requirements Document

## Introduction

The Student Performance Prediction System is an end-to-end machine learning application that predicts a student's Math Score based on demographic and academic features. The system ingests raw CSV data, validates and transforms it through preprocessing pipelines, trains and compares multiple regression models, automatically selects the best-performing model, and exposes predictions through a Flask web application. The project is containerized with Docker and follows production-ready engineering practices including structured logging, custom exception handling, and modular architecture.

---

## Glossary

- **System**: The Student Performance Prediction System as a whole.
- **Data_Ingestion**: The module responsible for loading raw CSV data and splitting it into train/test sets.
- **Data_Validator**: The module responsible for checking schema correctness, null values, and feature presence.
- **Data_Transformer**: The module responsible for applying preprocessing pipelines (imputation, encoding, scaling).
- **Model_Trainer**: The module responsible for training, comparing, evaluating, and saving regression models.
- **Train_Pipeline**: The orchestrator that sequentially invokes Data_Ingestion, Data_Validator, Data_Transformer, and Model_Trainer.
- **Predict_Pipeline**: The module that loads saved artifacts and produces math score predictions for new inputs.
- **Flask_App**: The web application that exposes prediction functionality through an HTTP interface.
- **Artifact**: A serialized file (preprocessor object or trained model) saved to the `artifacts/` directory.
- **Preprocessor**: A Scikit-Learn `ColumnTransformer` pipeline combining `OneHotEncoder` for categorical features and `StandardScaler` for numerical features.
- **Best_Model**: The regression model achieving the highest R² Score on the test set among all trained candidates.
- **Student**: An individual whose demographic and academic features are used as prediction inputs.
- **Math_Score**: The continuous numeric target variable (0–100) representing a student's mathematics exam result.
- **EDA_Notebook**: The Jupyter notebook (`notebooks/EDA.ipynb`) performing exploratory data analysis.
- **ModelTraining_Notebook**: The Jupyter notebook (`notebooks/ModelTraining.ipynb`) performing model experimentation.
- **Logger**: The centralized logging utility defined in `src/logger.py`.
- **CustomException**: The custom exception class defined in `src/exception.py` that includes file name and line number context.
- **Utils**: The utility module `src/utils.py` providing shared helper functions.

---

## Requirements

### Requirement 1: Project Structure and Configuration

**User Story:** As a developer, I want a well-organized project structure with clear module separation, so that the codebase is maintainable, extensible, and suitable for collaborative development.

#### Acceptance Criteria

1. THE System SHALL organize source code under `src/components/`, `src/pipeline/`, and root `src/` modules.
2. THE System SHALL store serialized artifacts (preprocessor, model) in the `artifacts/` directory.
3. THE System SHALL use Python `dataclasses` to define all configuration objects (e.g., `DataIngestionConfig`, `DataTransformationConfig`, `ModelTrainerConfig`).
4. THE System SHALL provide a `setup.py` that installs the `src` package so all modules are importable as `from src.components.X import Y`.
5. THE System SHALL provide a `requirements.txt` listing all pinned runtime dependencies.

---

### Requirement 2: Logging

**User Story:** As a developer, I want structured, timestamped log output written to rotating log files, so that I can trace execution and debug issues in production.

#### Acceptance Criteria

1. THE Logger SHALL write log entries in the format `[YYYY-MM-DD HH:MM:SS,mmm] lineno LineNo - logger name - LEVEL - message`.
2. WHEN any module is imported or executed, THE Logger SHALL create a timestamped log file under a `logs/` directory without requiring manual setup.
3. THE Logger SHALL support log levels DEBUG, INFO, WARNING, ERROR, and CRITICAL.
4. IF a log file cannot be created due to a filesystem error, THEN THE Logger SHALL raise an `OSError` with a descriptive message.

---

### Requirement 3: Custom Exception Handling

**User Story:** As a developer, I want custom exceptions that include the originating file name and line number, so that I can diagnose errors quickly without reading raw tracebacks.

#### Acceptance Criteria

1. THE CustomException SHALL accept an `error_message` string and a `sys` module reference as constructor arguments.
2. WHEN CustomException is raised, THE CustomException SHALL format the message as `Error occurred in python script name [{file}] line number [{line}] error message [{message}]`.
3. THE CustomException SHALL inherit from Python's built-in `Exception` class.
4. WHEN any component raises an error, THE System SHALL wrap it in CustomException before propagating.

---

### Requirement 4: Data Ingestion

**User Story:** As a data engineer, I want automated data loading and train/test splitting, so that I can reliably reproduce dataset splits for training and evaluation.

#### Acceptance Criteria

1. WHEN `DataIngestion.initiate_data_ingestion()` is called, THE Data_Ingestion SHALL read the raw CSV file from the path specified in `DataIngestionConfig`.
2. WHEN the raw data is loaded, THE Data_Ingestion SHALL save a copy to `artifacts/raw.csv`.
3. THE Data_Ingestion SHALL split the dataset into train and test subsets using an 80/20 ratio.
4. THE Data_Ingestion SHALL save the train split to `artifacts/train.csv` and the test split to `artifacts/test.csv`.
5. WHEN data ingestion completes successfully, THE Data_Ingestion SHALL log an INFO message confirming the file paths of saved artifacts.
6. IF the source CSV file is not found, THEN THE Data_Ingestion SHALL raise a CustomException with a descriptive message.

---

### Requirement 5: Data Validation

**User Story:** As a data engineer, I want automated schema validation on ingested data, so that pipeline failures are caught early with clear error messages.

#### Acceptance Criteria

1. WHEN `DataValidator.validate()` is called, THE Data_Validator SHALL check that all expected feature columns (`gender`, `race_ethnicity`, `parental_level_of_education`, `lunch`, `test_preparation_course`, `reading_score`, `writing_score`) and the target column (`math_score`) are present.
2. IF any expected column is missing, THEN THE Data_Validator SHALL raise a CustomException listing the missing columns.
3. WHEN validation passes, THE Data_Validator SHALL log an INFO message confirming schema is valid.
4. THE Data_Validator SHALL check that numerical columns (`reading_score`, `writing_score`, `math_score`) contain only numeric values in the range [0, 100].
5. IF numerical values are out of range, THEN THE Data_Validator SHALL log a WARNING message specifying the affected column and row count.

---

### Requirement 6: Data Transformation

**User Story:** As a data scientist, I want an automated preprocessing pipeline, so that categorical and numerical features are correctly encoded and scaled before model training.

#### Acceptance Criteria

1. THE Data_Transformer SHALL build a `ColumnTransformer` Preprocessor with two sub-pipelines: one for numerical features and one for categorical features.
2. THE numerical pipeline SHALL apply `SimpleImputer(strategy="median")` followed by `StandardScaler()`.
3. THE categorical pipeline SHALL apply `SimpleImputer(strategy="most_frequent")` followed by `OneHotEncoder(handle_unknown="ignore")`.
4. WHEN `DataTransformation.initiate_data_transformation()` is called, THE Data_Transformer SHALL fit the Preprocessor on the training data and transform both train and test sets.
5. THE Data_Transformer SHALL save the fitted Preprocessor object to `artifacts/preprocessor.pkl` using `joblib.dump`.
6. WHEN transformation completes, THE Data_Transformer SHALL log an INFO message confirming the preprocessor path.
7. IF an error occurs during transformation, THEN THE Data_Transformer SHALL raise a CustomException.

---

### Requirement 7: Model Training and Evaluation

**User Story:** As a data scientist, I want automated multi-model training and evaluation, so that the best-performing model is selected and saved without manual comparison.

#### Acceptance Criteria

1. THE Model_Trainer SHALL train the following eleven regression models: Linear Regression, Ridge, Lasso, ElasticNet, Decision Tree, Random Forest, Gradient Boosting, AdaBoost, XGBoost, CatBoost, and KNeighbors Regressor.
2. WHEN each model is trained, THE Model_Trainer SHALL evaluate it on the test set and compute MAE, MSE, RMSE, and R² Score.
3. THE Model_Trainer SHALL perform hyperparameter tuning using `GridSearchCV` with cross-validation for each model using a defined parameter grid.
4. THE Model_Trainer SHALL select the model with the highest R² Score on the test set as the Best_Model.
5. IF the Best_Model's R² Score is below 0.6, THEN THE Model_Trainer SHALL raise a CustomException indicating no suitable model was found.
6. THE Model_Trainer SHALL save the Best_Model to `artifacts/model.pkl` using `joblib.dump`.
7. WHEN model training completes, THE Model_Trainer SHALL log an INFO message reporting the Best_Model name and its R² Score.

---

### Requirement 8: Training Pipeline Orchestration

**User Story:** As a developer, I want a single entry-point training pipeline, so that the entire ML workflow can be triggered with one command.

#### Acceptance Criteria

1. WHEN `TrainPipeline.run_pipeline()` is called, THE Train_Pipeline SHALL sequentially invoke Data_Ingestion, Data_Validator, Data_Transformer, and Model_Trainer.
2. IF any stage raises a CustomException, THEN THE Train_Pipeline SHALL log the error and re-raise it without swallowing.
3. WHEN the pipeline completes successfully, THE Train_Pipeline SHALL log an INFO message stating "Training pipeline completed successfully".

---

### Requirement 9: Prediction Pipeline

**User Story:** As an application developer, I want a prediction pipeline that loads saved artifacts and scores new inputs, so that the Flask app can serve real-time predictions.

#### Acceptance Criteria

1. WHEN `PredictPipeline.predict(features)` is called, THE Predict_Pipeline SHALL load `artifacts/preprocessor.pkl` and `artifacts/model.pkl` using `joblib.load`.
2. THE Predict_Pipeline SHALL transform the input features using the loaded Preprocessor.
3. THE Predict_Pipeline SHALL return the predicted Math_Score as a float rounded to two decimal places.
4. IF either artifact file is not found, THEN THE Predict_Pipeline SHALL raise a CustomException.
5. THE System SHALL provide a `CustomData` class with attributes for all seven input features and a `get_data_as_dataframe()` method returning a single-row `pd.DataFrame`.

---

### Requirement 10: Flask Web Application

**User Story:** As a student or educator, I want a web interface to input student details and receive a predicted math score, so that I can get predictions without technical knowledge.

#### Acceptance Criteria

1. THE Flask_App SHALL expose a `GET /` route that renders `templates/home.html` with the prediction form.
2. WHEN a form is submitted via `POST /predictdata`, THE Flask_App SHALL validate all seven feature fields are present.
3. WHEN all fields are valid, THE Flask_App SHALL instantiate `CustomData`, call `PredictPipeline.predict()`, and render the result on `home.html`.
4. IF a prediction error occurs, THEN THE Flask_App SHALL render `home.html` with a user-friendly error message.
5. THE Flask_App `home.html` template SHALL include input fields for: gender (select), race/ethnicity (select), parental level of education (select), lunch (select), test preparation course (select), reading score (number), and writing score (number).
6. THE Flask_App template SHALL use modern CSS styling (gradients, card layout, responsive design) without external CSS frameworks.
7. THE Flask_App SHALL run on host `0.0.0.0` port `5000` when executed directly.

---

### Requirement 11: Utility Functions

**User Story:** As a developer, I want shared utility functions, so that common operations like saving/loading objects and model evaluation are not duplicated across modules.

#### Acceptance Criteria

1. THE Utils SHALL provide a `save_object(file_path, obj)` function that creates parent directories if absent and serializes `obj` to `file_path` using `joblib.dump`.
2. THE Utils SHALL provide a `load_object(file_path)` function that deserializes an object from `file_path` using `joblib.load`.
3. THE Utils SHALL provide an `evaluate_models(X_train, y_train, X_test, y_test, models, params)` function that trains each model with `GridSearchCV` and returns a dictionary of model name to R² Score.
4. IF `save_object` encounters a filesystem error, THEN THE Utils SHALL raise a CustomException.
5. IF `load_object` cannot find the file, THEN THE Utils SHALL raise a CustomException.

---

### Requirement 12: Jupyter Notebooks

**User Story:** As a data scientist, I want exploratory and model-training notebooks, so that analysis and experimentation are documented and reproducible.

#### Acceptance Criteria

1. THE EDA_Notebook SHALL include sections for: data loading, shape/dtypes inspection, missing value analysis, descriptive statistics, univariate distributions, bivariate analysis with `math_score`, and correlation heatmap.
2. THE ModelTraining_Notebook SHALL include sections for: data loading, preprocessing, training all eleven models, and displaying a comparison table of evaluation metrics.
3. WHEN the EDA_Notebook is executed top-to-bottom, THE EDA_Notebook SHALL complete without errors given the raw dataset.
4. WHEN the ModelTraining_Notebook is executed top-to-bottom, THE ModelTraining_Notebook SHALL complete without errors given the raw dataset.

---

### Requirement 13: Docker Support

**User Story:** As a DevOps engineer, I want Docker configuration for the application, so that it can be deployed consistently across environments.

#### Acceptance Criteria

1. THE System SHALL provide a `Dockerfile` that uses a Python 3.11 slim base image.
2. THE Dockerfile SHALL copy `requirements.txt` and install dependencies before copying application code (to leverage Docker layer caching).
3. THE Dockerfile SHALL expose port `5000` and set the default `CMD` to run `app.py`.
4. THE System SHALL provide a `.dockerignore` file excluding `__pycache__`, `.git`, `*.pyc`, `logs/`, and virtual environment directories.

---

### Requirement 14: Documentation

**User Story:** As a developer or recruiter, I want a comprehensive README, so that the project's purpose, setup, and usage are immediately clear.

#### Acceptance Criteria

1. THE System SHALL provide a `README.md` covering: project overview, features, tech stack, folder structure, setup instructions, training instructions, web app usage, Docker instructions, and model performance summary.
2. THE README shall use Markdown headers, code blocks, and badges to present information professionally.
3. THE System SHALL provide a `.gitignore` excluding: `__pycache__/`, `*.pyc`, `.env`, `logs/`, `artifacts/`, virtual environment directories, `.DS_Store`, and Jupyter checkpoint directories.
