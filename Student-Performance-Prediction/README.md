# 🎓 Student Performance Prediction System

[![Python](https://img.shields.io/badge/Python-3.11+-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Flask](https://img.shields.io/badge/Flask-3.0-000000?logo=flask&logoColor=white)](https://flask.palletsprojects.com/)
[![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-1.5-F7931E?logo=scikit-learn&logoColor=white)](https://scikit-learn.org/)
[![Docker](https://img.shields.io/badge/Docker-Ready-2496ED?logo=docker&logoColor=white)](https://www.docker.com/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

An **end-to-end production-ready machine learning project** that predicts a student's **Math Score** from demographic and academic features. The system covers every stage of the ML lifecycle: data ingestion → validation → preprocessing → multi-model training → best-model selection → Flask web deployment.

---

## ✨ Features

| Category | Details |
|----------|---------|
| **Data Pipeline** | Automated ingestion, schema validation, 80/20 train-test split |
| **Preprocessing** | `ColumnTransformer` with `StandardScaler` + `OneHotEncoder` |
| **Models Trained** | 11 regressors — Linear, Ridge, Lasso, ElasticNet, Decision Tree, Random Forest, Gradient Boosting, AdaBoost, XGBoost, CatBoost, KNN |
| **Tuning** | `GridSearchCV` with 3-fold CV for every model |
| **Metrics** | MAE, MSE, RMSE, R² Score |
| **Artifact Storage** | Preprocessor + best model saved with `joblib` |
| **Web App** | Professional Flask UI with modern dark gradient design |
| **Logging** | Timestamped rotating log files per run |
| **Exceptions** | Custom exceptions with file + line context |
| **Docker** | Fully containerized — one command to run |
| **Notebooks** | EDA + Model Training Jupyter notebooks included |

---

## 🗂️ Project Structure

```
Student-Performance-Prediction/
├── artifacts/                  # Auto-generated: raw.csv, train.csv, test.csv,
│                               #   preprocessor.pkl, model.pkl
├── data/
│   └── stud.csv                # ← Place Kaggle dataset here
├── logs/                       # Auto-generated timestamped log files
├── notebooks/
│   ├── EDA.ipynb               # Exploratory Data Analysis
│   └── ModelTraining.ipynb     # Model experimentation
├── src/
│   ├── __init__.py
│   ├── logger.py               # Centralised logging configuration
│   ├── exception.py            # Custom exception with file + line context
│   ├── utils.py                # save_object, load_object, evaluate_models
│   ├── components/
│   │   ├── __init__.py
│   │   ├── data_ingestion.py   # Load CSV → artifacts/
│   │   ├── data_validation.py  # Schema + range checks
│   │   ├── data_transformation.py  # ColumnTransformer pipeline
│   │   └── model_trainer.py    # Train 11 models, select & save best
│   └── pipeline/
│       ├── __init__.py
│       ├── train_pipeline.py   # Orchestrates all 4 stages
│       └── predict_pipeline.py # Load artifacts → predict (CustomData)
├── static/                     # Static CSS/JS assets (optional)
├── templates/
│   └── home.html               # Flask prediction UI
├── app.py                      # Flask application entry-point
├── setup.py                    # Package installer
├── requirements.txt            # Pinned dependencies
├── Dockerfile                  # Container definition
├── .dockerignore
├── .gitignore
└── README.md
```

---

## 🚀 Quick Start

### 1. Clone the repository

```bash
git clone https://github.com/your-username/Student-Performance-Prediction.git
cd Student-Performance-Prediction
```

### 2. Download the dataset

Download [`stud.csv`](https://www.kaggle.com/datasets/spscientist/students-performance-in-exams) from Kaggle and place it in the `data/` directory:

```
data/stud.csv
```

### 3. Create and activate a virtual environment

```bash
python -m venv venv
# Windows
venv\Scripts\activate
# macOS/Linux
source venv/bin/activate
```

### 4. Install dependencies

```bash
pip install -e .
```

This installs all requirements and makes the `src` package importable.

---

## 🏋️ Training the Model

```bash
python -m src.pipeline.train_pipeline
```

This runs all four pipeline stages:
1. **Data Ingestion** — reads `data/stud.csv`, writes `artifacts/train.csv` + `artifacts/test.csv`
2. **Data Validation** — checks schema and score ranges
3. **Data Transformation** — fits preprocessor, saves `artifacts/preprocessor.pkl`
4. **Model Training** — trains 11 models with GridSearchCV, saves `artifacts/model.pkl`

Progress and evaluation metrics are logged to the console and `logs/` directory.

---

## 🌐 Running the Web Application

After training is complete:

```bash
python app.py
```

Then open **http://localhost:5000** in your browser.

Fill in the student details form and click **Predict Math Score** to get an instant prediction.

---

## 🐳 Docker

### Build the image

```bash
docker build -t student-performance-predictor .
```

> **Note:** Run the training pipeline first so `artifacts/` is populated, then include it in the build context, or mount it as a volume.

### Run the container

```bash
docker run -p 5000:5000 student-performance-predictor
```

Visit **http://localhost:5000**.

### Mount artifacts as a volume (recommended for production)

```bash
docker run -p 5000:5000 \
  -v $(pwd)/artifacts:/app/artifacts \
  student-performance-predictor
```

---

## 📊 Model Performance (Example Results)

Results vary slightly by run due to random splits. Typical performance:

| Model | MAE | RMSE | R² |
|-------|-----|------|----|
| **Linear Regression** | ~4.2 | ~5.4 | ~0.878 |
| **Ridge** | ~4.2 | ~5.4 | ~0.878 |
| **Gradient Boosting** | ~4.5 | ~5.8 | ~0.860 |
| **Random Forest** | ~4.8 | ~6.1 | ~0.847 |
| **XGBoost** | ~4.6 | ~6.0 | ~0.851 |
| **CatBoost** | ~4.5 | ~5.9 | ~0.855 |
| **Decision Tree** | ~5.8 | ~7.8 | ~0.752 |

> The system automatically selects and saves the model with the highest R² on the test set.

---

## 🛠️ Tech Stack

- **Python 3.11+**
- **Pandas / NumPy** — data manipulation
- **Scikit-Learn** — preprocessing, models, evaluation
- **XGBoost / CatBoost** — gradient boosting variants
- **Matplotlib / Seaborn** — EDA visualizations
- **Flask** — web framework
- **Joblib** — artifact serialization
- **Docker** — containerization

---

## 📓 Notebooks

| Notebook | Description |
|----------|-------------|
| `notebooks/EDA.ipynb` | Score distributions, categorical analysis, correlation heatmap, key insights |
| `notebooks/ModelTraining.ipynb` | Full model comparison table, R² / RMSE bar charts, actual vs predicted plots, feature importances |

Launch Jupyter:
```bash
jupyter notebook notebooks/
```

---

## 🤝 Contributing

Pull requests are welcome. For major changes, please open an issue first.

---

## 📄 License

[MIT](LICENSE)

---

*Built as a production-ready, resume-worthy ML portfolio project.*
