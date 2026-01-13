# 🚴 Bike Sharing Demand Prediction - MLOps Project

> **Course**: MLOps 2025-26 | **Professor**: Dr. Salah Gontara  
> **Student**: [Your Name]

A complete MLOps pipeline for predicting bike rental demand using the UCI Bike Sharing Dataset.

---

## 📋 Table of Contents

1. [Project Overview](#1-project-overview)
2. [Architecture](#2-architecture)
3. [Quick Start](#3-quick-start)
4. [Dataset & Model](#4-dataset--model)
5. [Data Versioning (DVC)](#5-data-versioning-dvc)
6. [Experiment Tracking (MLflow)](#6-experiment-tracking-mlflow)
7. [MLOps Pipeline (ZenML)](#7-mlops-pipeline-zenml)
8. [Hyperparameter Optimization (Optuna)](#8-hyperparameter-optimization-optuna)
9. [Containerization (Docker)](#9-containerization-docker)
10. [CI/CD (GitHub Actions)](#10-cicd-github-actions)
11. [API & Deployment](#11-api--deployment)
12. [Demo: v1 → v2 Rollback](#12-demo-v1--v2-rollback)

---

## 1. Project Overview

### 🎯 Objective
Predict hourly bike rental demand based on weather, time, and seasonal factors.

### 📊 Key Metrics
| Metric | Baseline (Dense) | Optuna Best |
|--------|------------------|-------------|
| **RMSE** | ~95 | ~92 |
| **MAE** | ~65 | ~62 |
| **R²** | 0.82 | 0.84 |

### 🛠️ Tech Stack
- **ML Framework**: PyTorch
- **Data Versioning**: DVC
- **Experiment Tracking**: MLflow
- **Pipeline Orchestration**: ZenML
- **Hyperparameter Tuning**: Optuna
- **API**: FastAPI
- **Containerization**: Docker / Docker Compose
- **CI/CD**: GitHub Actions

---

## 2. Architecture

```
┌─────────────────────────────────────────────────────────────────────────┐
│                           MLOps Architecture                             │
├─────────────────────────────────────────────────────────────────────────┤
│                                                                          │
│   ┌──────────┐    ┌──────────┐    ┌──────────┐    ┌──────────┐         │
│   │   Data   │───▶│  Train   │───▶│ Evaluate │───▶│  Export  │         │
│   │  (DVC)   │    │ (ZenML)  │    │ (MLflow) │    │ (Model)  │         │
│   └──────────┘    └──────────┘    └──────────┘    └──────────┘         │
│        │               │               │               │                │
│        ▼               ▼               ▼               ▼                │
│   ┌──────────────────────────────────────────────────────────┐         │
│   │                    MLflow Tracking                        │         │
│   │              (Parameters, Metrics, Artifacts)             │         │
│   └──────────────────────────────────────────────────────────┘         │
│                                                                          │
│   ┌──────────────────────────────────────────────────────────┐         │
│   │                    Docker Compose                         │         │
│   │  ┌─────────┐  ┌─────────┐  ┌─────────┐  ┌─────────┐     │         │
│   │  │ API v1  │  │ API v2  │  │ MLflow  │  │  ZenML  │     │         │
│   │  │ :8000   │  │ :8001   │  │ :5000   │  │ :8080   │     │         │
│   │  └─────────┘  └─────────┘  └─────────┘  └─────────┘     │         │
│   └──────────────────────────────────────────────────────────┘         │
│                                                                          │
│   ┌──────────────────────────────────────────────────────────┐         │
│   │                   GitHub Actions CI/CD                    │         │
│   │         Lint → Test → Build → Push → Deploy              │         │
│   └──────────────────────────────────────────────────────────┘         │
│                                                                          │
└─────────────────────────────────────────────────────────────────────────┘
```

---

## 3. Quick Start

### Prerequisites
- Python 3.10+
- Docker Desktop
- Git

### Installation

```bash
# Clone repository
git clone <your-repo-url>
cd project_bike_mlops

# Create virtual environment
python -m venv venv
venv\Scripts\activate  # Windows
source venv/bin/activate  # Linux/Mac

# Install dependencies
pip install -r requirements.txt

# Pull data with DVC
dvc pull
```

### Run with Docker Compose

```bash
# Start all services
docker-compose up -d

# Access services:
# - API: http://localhost:8000
# - MLflow: http://localhost:5000
# - ZenML: http://localhost:8080
```

---

## 4. Dataset & Model

### 📁 Dataset: UCI Bike Sharing
- **Source**: [UCI ML Repository](https://archive.ics.uci.edu/ml/datasets/bike+sharing+dataset)
- **Records**: 17,379 hourly records
- **Period**: 2011-2012
- **Target**: `cnt` (total bike rentals per hour)

### Features Used
| Feature | Description | Type |
|---------|-------------|------|
| `season` | Season (1-4) | Categorical |
| `yr` | Year (0=2011, 1=2012) | Binary |
| `holiday` | Holiday flag | Binary |
| `weekday` | Day of week (0-6) | Categorical |
| `workingday` | Working day flag | Binary |
| `weathersit` | Weather condition (1-4) | Categorical |
| `temp` | Normalized temperature | Continuous |
| `atemp` | Normalized feeling temp | Continuous |
| `hum` | Normalized humidity | Continuous |
| `windspeed` | Normalized wind speed | Continuous |
| `hr` | Hour (0-23) → cyclic encoding | Continuous |
| `mnth` | Month (1-12) → cyclic encoding | Continuous |

### 🤖 Models Implemented
1. **Dense (Baseline)**: Simple feedforward neural network
2. **Conv1D**: 1D Convolutional network
3. **LSTM**: Recurrent network for sequence modeling

```python
# Baseline Dense Model Architecture
class DenseModel(nn.Module):
    def __init__(self, input_dim, units=64, dropout=0.2):
        self.model = nn.Sequential(
            nn.Linear(input_dim, units),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(units, units // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(units // 2, 1)
        )
```

---

## 5. Data Versioning (DVC)

### Why DVC?
- Track large data files without storing in Git
- Reproducibility: anyone can pull exact data version
- Remote storage support (S3, GCS, local)

### Setup

```bash
# Initialize DVC
dvc init

# Add data to DVC tracking
dvc add data/processed

# Commit DVC files to Git
git add data/processed.dvc .gitignore
git commit -m "Add processed data with DVC"

# Push data to remote storage
dvc push
```

### Reproduce Data

```bash
# Pull data on any machine
dvc pull

# Check data status
dvc status
```

### Project DVC Files
```
data/
├── processed.dvc          # DVC tracking file
├── processed/
│   ├── X_train.npy        # Training features
│   ├── X_test.npy         # Test features
│   ├── y_train.npy        # Training labels
│   ├── y_test.npy         # Test labels
│   ├── scaler.pkl         # StandardScaler
│   └── feature_names.pkl  # Feature list
└── raw/
    ├── hour.csv           # Raw hourly data
    └── day.csv            # Raw daily data
```

---

## 6. Experiment Tracking (MLflow)

### Why MLflow?
- Track parameters, metrics, and artifacts
- Compare different runs
- Model registry and versioning

### Start MLflow Server

```bash
# Local
mlflow server --host 0.0.0.0 --port 5000

# Or with Docker Compose
docker-compose up -d mlflow
# Access: http://localhost:5000
```

### Training with MLflow

```bash
# Train baseline model
python src/models/train.py --model dense --epochs 30

# Train other models
python src/models/train.py --model conv --epochs 30
python src/models/train.py --model lstm --epochs 30
```

### What Gets Logged

```python
# In src/models/train.py
with mlflow.start_run(run_name="dense_model"):
    # Parameters
    mlflow.log_param("model_type", "dense")
    mlflow.log_param("epochs", 30)
    mlflow.log_param("batch_size", 32)
    mlflow.log_param("learning_rate", 0.001)
    
    # Metrics
    mlflow.log_metric("test_rmse", rmse)
    mlflow.log_metric("test_mae", mae)
    mlflow.log_metric("test_r2", r2)
    
    # Artifacts
    mlflow.pytorch.log_model(model, "model")
    mlflow.log_figure(fig, "training_history.png")
```

### Viewing Experiments

![MLflow UI](mlflow_screenshot.png)

| Run | Model | Epochs | RMSE | MAE | R² |
|-----|-------|--------|------|-----|-----|
| dense_model | Dense | 30 | 95.2 | 65.1 | 0.82 |
| conv_model | Conv1D | 30 | 97.8 | 67.3 | 0.81 |
| lstm_model | LSTM | 30 | 99.1 | 68.5 | 0.80 |
| optuna_best | Dense | 30 | 92.4 | 62.8 | 0.84 |

---

## 7. MLOps Pipeline (ZenML)

### Why ZenML?
- Orchestrate ML pipelines
- Track pipeline runs
- Reproducible workflows

### Pipeline Structure

```
Data → Train → Evaluate → Export
```

### Run Pipeline

```bash
# Initialize ZenML
zenml init

# Run the training pipeline
python src/pipeline/train_pipeline.py
```

### Pipeline Code

```python
# src/pipeline/train_pipeline.py
from zenml import pipeline, step

@step
def load_data() -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Load preprocessed data"""
    X_train = np.load('data/processed/X_train.npy')
    X_test = np.load('data/processed/X_test.npy')
    y_train = np.load('data/processed/y_train.npy')
    y_test = np.load('data/processed/y_test.npy')
    return X_train, X_test, y_train, y_test

@step
def train_model_step(X_train, y_train, model_type, epochs, batch_size) -> str:
    """Train model and return model path"""
    # ... training logic ...
    return model_path

@step
def evaluate_model_step(model_path, X_test, y_test) -> Dict:
    """Evaluate model and return metrics"""
    # ... evaluation logic ...
    return {"rmse": rmse, "mae": mae, "r2": r2}

@pipeline
def training_pipeline(model_type="dense", epochs=20, batch_size=32):
    """Full training pipeline"""
    X_train, X_test, y_train, y_test = load_data()
    model_path = train_model_step(X_train, y_train, model_type, epochs, batch_size)
    metrics = evaluate_model_step(model_path, X_test, y_test)
    return metrics
```

### View Pipeline in ZenML Dashboard

```bash
# Start ZenML server
docker-compose up -d zenml
# Access: http://localhost:8080
# Login: admin / admin
```

---

## 8. Hyperparameter Optimization (Optuna)

### Why Optuna?
- Efficient hyperparameter search
- Pruning of unpromising trials
- Integration with MLflow

### Run Optimization

```bash
python src/models/optimize.py
```

### Hyperparameters Tuned

| Parameter | Search Space | Best Value |
|-----------|-------------|------------|
| `units` | 32, 64, 96, 128 | 96 |
| `dropout` | 0.1 - 0.5 | 0.15 |
| `learning_rate` | 1e-4 - 1e-2 (log) | 0.003 |
| `batch_size` | 16, 32, 64 | 32 |

### Optimization Code

```python
# src/models/optimize.py
def objective(trial):
    # Suggest hyperparameters
    units = trial.suggest_int('units', 32, 128, step=32)
    dropout = trial.suggest_float('dropout', 0.1, 0.5)
    learning_rate = trial.suggest_float('learning_rate', 1e-4, 1e-2, log=True)
    batch_size = trial.suggest_categorical('batch_size', [16, 32, 64])
    
    # Train and evaluate
    model = DenseModel(input_dim, units, dropout)
    # ... training ...
    
    return rmse  # Minimize RMSE

# Run study
study = optuna.create_study(direction='minimize')
study.optimize(objective, n_trials=10)

print(f"Best RMSE: {study.best_value}")
print(f"Best params: {study.best_params}")
```

### Results Comparison

```
┌─────────────────────────────────────────────────────────┐
│              Model Performance Comparison                │
├─────────────────────────────────────────────────────────┤
│  Model              │  RMSE   │  MAE    │  R²          │
├─────────────────────────────────────────────────────────┤
│  Baseline (Dense)   │  95.2   │  65.1   │  0.82        │
│  Conv1D             │  97.8   │  67.3   │  0.81        │
│  LSTM               │  99.1   │  68.5   │  0.80        │
│  Optuna Best ⭐     │  92.4   │  62.8   │  0.84        │
└─────────────────────────────────────────────────────────┘
```

---

## 9. Containerization (Docker)

### Docker Files

#### Dockerfile (Training)
```dockerfile
FROM python:3.10-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY src/ ./src/
CMD ["python", "src/models/train.py"]
```

#### Dockerfile.api (Serving)
```dockerfile
FROM python:3.10-slim
WORKDIR /app
RUN pip install torch==2.1.0 --index-url https://download.pytorch.org/whl/cpu
RUN pip install fastapi uvicorn pydantic numpy scikit-learn joblib
COPY src/api/ ./src/api/
EXPOSE 8000
CMD ["uvicorn", "src.api.app:app", "--host", "0.0.0.0", "--port", "8000"]
```

### Docker Compose

```yaml
# docker-compose.yml
services:
  api-v1:
    build:
      dockerfile: Dockerfile.api
    ports:
      - "8000:8000"
    environment:
      - MODEL_VERSION=v1
      - MODEL_PATH=/app/models/model_dense.pth

  api-v2:
    build:
      dockerfile: Dockerfile.api
    ports:
      - "8001:8001"
    environment:
      - MODEL_VERSION=v2
      - MODEL_PATH=/app/models/model_optuna_best.pth
    profiles:
      - v2

  mlflow:
    command: mlflow server --host 0.0.0.0 --port 5000
    ports:
      - "5000:5000"

  zenml:
    image: zenmldocker/zenml-server:latest
    ports:
      - "8080:8080"
```

### Commands

```bash
# Build images
docker-compose build

# Start all services
docker-compose up -d

# Start v2 (Blue/Green)
docker-compose --profile v2 up -d api-v2

# View logs
docker-compose logs -f api-v1
```

---

## 10. CI/CD (GitHub Actions)

### Pipeline Overview

```
┌─────────────┐    ┌─────────────┐    ┌─────────────┐    ┌─────────────┐
│  Lint/Test  │───▶│ Build/Push  │───▶│   Deploy    │    │ Smoke Test  │
│    (48s)    │    │   (1m30s)   │    │  (on tag)   │    │  (daily)    │
└─────────────┘    └─────────────┘    └─────────────┘    └─────────────┘
```

### Workflow File: `.github/workflows/ci-cd.yml`

```yaml
name: CI/CD Pipeline

on:
  push:
    branches: [main, dev]
    tags: ['v*']
  schedule:
    - cron: '0 2 * * *'  # Daily CT at 2 AM

jobs:
  lint-test:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4
      - uses: actions/setup-python@v5
      - run: pip install flake8 pytest
      - run: flake8 src/ --select=E9,F63,F7,F82
      - run: pytest tests/ -v

  build-push:
    needs: lint-test
    runs-on: ubuntu-latest
    steps:
      - uses: docker/build-push-action@v5
        with:
          push: true
          tags: ghcr.io/${{ github.repository }}-api:latest

  smoke-test:
    if: github.event_name == 'schedule'
    runs-on: ubuntu-latest
    steps:
      - run: python -c "# Train with epochs=1 on subset"

  deploy:
    needs: build-push
    if: startsWith(github.ref, 'refs/tags/v')
    runs-on: ubuntu-latest
    steps:
      - run: echo "Deploying ${{ github.ref_name }}"
```

### Triggering Deployments

```bash
# Create and push a release tag
git tag v1.0.0
git push origin v1.0.0

# This triggers:
# 1. Lint & Test
# 2. Build & Push Docker images
# 3. Deploy job
```

---

## 11. API & Deployment

### FastAPI Endpoints

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/` | GET | API info |
| `/health` | GET | Health check |
| `/predict` | POST | Single prediction |
| `/batch-predict` | POST | Batch predictions |
| `/model-info` | GET | Model details |

### Example Request

```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "season": 1,
    "yr": 0,
    "holiday": 0,
    "weekday": 6,
    "workingday": 0,
    "weathersit": 1,
    "temp": 0.24,
    "atemp": 0.29,
    "hum": 0.81,
    "windspeed": 0.0,
    "hr": 10,
    "mnth": 1
  }'
```

### Response

```json
{
  "prediction": 100.64,
  "model_version": "v1"
}
```

---

## 12. Demo: v1 → v2 Rollback

### Scenario
1. Deploy baseline model (v1)
2. Deploy optimized model (v2) alongside v1 (Blue/Green)
3. Compare predictions
4. Simulate issue → Rollback to v1

### Step-by-Step Demo

```bash
# STEP 1: Deploy API v1 (Baseline)
docker-compose up -d api-v1

# STEP 2: Test v1
curl http://localhost:8000/health
# → {"status": "healthy", "model_version": "v1"}

curl -X POST http://localhost:8000/predict -H "Content-Type: application/json" \
  -d '{"season":1,"yr":0,"holiday":0,"weekday":6,"workingday":0,"weathersit":1,"temp":0.24,"atemp":0.29,"hum":0.81,"windspeed":0.0,"hr":10,"mnth":1}'
# → {"prediction": 100.64, "model_version": "v1"}

# STEP 3: Deploy v2 (Blue/Green - both running)
docker run -d --name bike-api-v2 -p 8001:8000 \
  -v ./models:/app/models \
  -e MODEL_VERSION=v2 \
  -e MODEL_PATH=/app/models/model_optuna_best.pth \
  project_bike_mlops-api-v1

# STEP 4: Test v2
curl http://localhost:8001/health
# → {"status": "healthy", "model_version": "v2"}

curl -X POST http://localhost:8001/predict -H "Content-Type: application/json" \
  -d '{"season":1,"yr":0,"holiday":0,"weekday":6,"workingday":0,"weathersit":1,"temp":0.24,"atemp":0.29,"hum":0.81,"windspeed":0.0,"hr":10,"mnth":1}'
# → {"prediction": 98.45, "model_version": "v2"}

# STEP 5: Compare
# v1 prediction: 100.64 bikes
# v2 prediction: 98.45 bikes
# Both APIs running (Blue/Green deployment)

# STEP 6: ROLLBACK (simulate v2 issue)
docker stop bike-api-v2

# STEP 7: Verify v1 still serving
curl http://localhost:8000/health
# → {"status": "healthy", "model_version": "v1"}
# ✅ Rollback successful!
```

### Rollback Summary

| State | API v1 (8000) | API v2 (8001) |
|-------|---------------|---------------|
| Initial | ✅ Running | ❌ Not deployed |
| After v2 deploy | ✅ Running | ✅ Running |
| After rollback | ✅ Running | ⏹️ Stopped |

---

## 📁 Project Structure

```
project_bike_mlops/
├── .github/
│   └── workflows/
│       └── ci-cd.yml           # GitHub Actions pipeline
├── configs/                     # Configuration files
├── data/
│   ├── processed/              # Processed data (DVC tracked)
│   │   ├── X_train.npy
│   │   ├── X_test.npy
│   │   ├── y_train.npy
│   │   ├── y_test.npy
│   │   ├── scaler.pkl
│   │   └── feature_names.pkl
│   ├── raw/                    # Raw data
│   │   ├── hour.csv
│   │   └── day.csv
│   └── processed.dvc           # DVC tracking file
├── mlruns/                     # MLflow tracking data
├── models/
│   ├── model_dense.pth         # Baseline model (v1)
│   ├── model_conv.pth          # Conv1D model
│   ├── model_lstm.pth          # LSTM model
│   └── model_optuna_best.pth   # Optuna optimized (v2)
├── notebooks/                  # Jupyter notebooks
├── src/
│   ├── api/
│   │   └── app.py              # FastAPI application
│   ├── data/
│   │   └── prepare_data.py     # Data preprocessing
│   ├── models/
│   │   ├── train.py            # Training with MLflow
│   │   └── optimize.py         # Optuna optimization
│   └── pipeline/
│       └── train_pipeline.py   # ZenML pipeline
├── tests/
│   └── test_api.py             # Unit tests
├── docker-compose.yml          # Docker Compose config
├── Dockerfile                  # Training Dockerfile
├── Dockerfile.api              # API Dockerfile
├── requirements.txt            # Python dependencies
└── README.md                   # This file
```

---

## 🎓 Presentation Checklist

| Section | Requirement | Status |
|---------|-------------|--------|
| 3.1 | Dataset + Baseline + Metric (RMSE) | ✅ |
| 3.2 | Git (README, branches, tags) | ✅ |
| 3.3 | Docker / Docker Compose | ✅ |
| 3.4 | DVC (data versioning) | ✅ |
| 3.5 | MLflow (experiment tracking) | ✅ |
| 3.6 | ZenML (pipeline) | ✅ |
| 3.7 | Optuna (optimization) | ✅ |
| 3.8 | CI/CD (GitHub Actions) | ✅ |
| 3.9 | Deployment + v1→v2 + Rollback | ✅ |
| Bonus | Monitoring / Retrain | ⬜ Optional |

---

## 🚀 Live Demo Commands

```bash
# 1. Show DVC
dvc status
dvc pull

# 2. Show MLflow
docker-compose up -d mlflow
# Open http://localhost:5000

# 3. Run training
python src/models/train.py --model dense --epochs 10

# 4. Run Optuna
python src/models/optimize.py

# 5. Show ZenML
docker-compose up -d zenml
# Open http://localhost:8080

# 6. Deploy & Rollback demo
docker-compose up -d api-v1
curl http://localhost:8000/health
curl http://localhost:8000/predict -X POST -H "Content-Type: application/json" \
  -d '{"season":1,"yr":0,"holiday":0,"weekday":6,"workingday":0,"weathersit":1,"temp":0.24,"atemp":0.29,"hum":0.81,"windspeed":0.0,"hr":10,"mnth":1}'

# 7. Show CI/CD
# Open GitHub Actions tab in browser
```

---

## 📚 References

- [UCI Bike Sharing Dataset](https://archive.ics.uci.edu/ml/datasets/bike+sharing+dataset)
- [MLflow Documentation](https://mlflow.org/docs/latest/index.html)
- [ZenML Documentation](https://docs.zenml.io/)
- [Optuna Documentation](https://optuna.readthedocs.io/)
- [FastAPI Documentation](https://fastapi.tiangolo.com/)
- [DVC Documentation](https://dvc.org/doc)

---

## 👤 Author

**[Your Name]**  
Polytechnique - 5ème année  
MLOps Course 2025-26

---

*Last updated: January 2026*
