#  Heart Disease Prediction - End-to-End MLOps Pipeline

An end-to-end Machine Learning Operations (MLOps) pipeline for predicting the presence of heart disease using patient clinical data. This project demonstrates the complete lifecycle of a machine learning application including data preprocessing, model training, experiment tracking, API deployment, containerization, orchestration, monitoring, and CI automation.

---

## Project Overview

This project implements a production-ready machine learning pipeline capable of:

- Data preprocessing and cleaning
- Exploratory Data Analysis (EDA)
- Model training and evaluation
- MLflow experiment tracking
- REST API deployment using FastAPI
- Docker containerization
- Kubernetes deployment
- Prometheus monitoring
- Grafana dashboard visualization
- GitHub Actions Continuous Integration

---

## Project Architecture

```
                        GitHub Repository
                               │
                               ▼
                    GitHub Actions (CI/CD)
                               │
                               ▼
                     Data Preprocessing
                               │
                               ▼
                      Exploratory Analysis
                               │
                               ▼
                         Model Training
                               │
                               ▼
                    MLflow Experiment Tracking
                               │
                               ▼
                     Saved Trained Model
                               │
                               ▼
                    FastAPI Prediction API
                               │
                               ▼
                         Docker Container
                               │
                               ▼
                      Kubernetes Deployment
                               │
                               ▼
                  LoadBalancer Service (API)
                               │
              ┌────────────────┴───────────────┐
              ▼                                ▼
       Prometheus Monitoring          Swagger REST API
              │
              ▼
      Grafana Visualization
```

---

# Project Structure

```
Heart-Disease-MLOps-Pipeline
│
├── api/
│   └── FastAPI application
│
├── data/
│   ├── raw/
│   └── processed/
│
├── k8s/
│   ├── deployment.yaml
│   └── service.yaml
│
├── models/
│   ├── best_model.joblib
│   └── model_info.json
│
├── monitoring/
│   └── prometheus.yml
│
├── Reports/
│   ├── figures/
│   └── evaluation Reports
│
├── src/
│   ├── data_utils.py
│   ├── eda.py
│   ├── modeling.py
│   └── train.py
│
├── tests/
│
├── Dockerfile
├── requirements.txt
└── README.md
```

---

# Technology Stack

| Category | Technology |
|-----------|------------|
| Programming | Python 3.11 |
| ML Framework | Scikit-Learn |
| API | FastAPI |
| Experiment Tracking | MLflow |
| Containerization | Docker |
| Orchestration | Kubernetes |
| Monitoring | Prometheus |
| Visualization | Grafana |
| CI/CD | GitHub Actions |
| Testing | Pytest |
| Linting | Flake8 |

---

# Dataset

Heart Disease Dataset

Features include:

- Age
- Sex
- Chest Pain Type
- Resting Blood Pressure
- Cholesterol
- Fasting Blood Sugar
- Resting ECG
- Maximum Heart Rate
- Exercise Induced Angina
- ST Depression
- Slope
- Number of Major Vessels
- Thalassemia

Target:

- 0 → No Heart Disease
- 1 → Heart Disease

---

# Machine Learning Workflow

1. Load Dataset
2. Data Cleaning
3. Feature Engineering
4. Exploratory Data Analysis
5. Train/Test Split
6. Model Training
7. Hyperparameter Selection
8. Model Evaluation
9. Model Serialization
10. MLflow Logging

---

# Running the Project

## Clone Repository

```bash
git clone https://github.com/vignesh-bitswilp/Heart-Disease-MLOps-Pipeline.git
cd Heart-Disease-MLOps-Pipeline
```

---

## Install Dependencies

```bash
pip install -r requirements.txt
```

---

## Train Model

```bash
set MLFLOW_ALLOW_FILE_STORE=true
python -m src.train
```

---

## Start FastAPI

```bash
uvicorn api.main:app --reload
```

Swagger UI

```
http://localhost:8000/docs
```

---

# Docker

## Build Docker Image

```bash
docker build -t heart-disease-api .
```

## Run Container

```bash
docker run -p 8000:8000 heart-disease-api
```

---

# Kubernetes

Deploy

```bash
kubectl apply -f k8s/
```

Check Deployment

```bash
kubectl get deployments
```

Check Pods

```bash
kubectl get pods
```

Check Services

```bash
kubectl get svc
```

---

# API Example

POST

```
/predict
```

Example Request

```json
{
  "age": 63,
  "sex": 1,
  "cp": 3,
  "trestbps": 145,
  "chol": 233,
  "fbs": 1,
  "restecg": 0,
  "thalach": 150,
  "exang": 0,
  "oldpeak": 2.3,
  "slope": 0,
  "ca": 0,
  "thal": 1
}
```

Example Response

```json
{
  "prediction": 0,
  "confidence": 0.6177,
  "risk_probability": 0.3823
}
```

---

# MLflow

Start MLflow

```bash
set MLFLOW_ALLOW_FILE_STORE=true
mlflow ui --backend-store-uri ./mlruns
```

Open

```
http://localhost:5000
```

MLflow tracks:

- Experiments
- Parameters
- Metrics
- Trained Models
- Artifacts

---

# Monitoring

## Prometheus

```
http://localhost:9090
```

Metrics endpoint

```
http://localhost:8000/metrics
```

---

## Grafana

```
http://localhost:3000
```

Visualizes:

- API Availability
- Request Metrics
- Prometheus Targets
- System Monitoring

---

# Continuous Integration

GitHub Actions automatically performs:

- Dependency Installation
- Code Linting
- Unit Testing
- Data Processing
- EDA
- Model Training
- Artifact Upload

---

## Screenshots

### Swagger API

![Swagger API](Report/Swagger_API_main.png)

### MLflow

![MLflow](Report/mlfow_exp_page.png)

### Docker

![Docker](Report/docker_ps_for_all.png)

### Kubernetes

![Kubernetes](Report/Kubernetes_docker_UI.png)

### Prometheus

![Prometheus](Report/Prometheus_dashboard.png)

### Grafana

![Grafana](Report/Grafana_dashboard.png)

### GitHub Actions

![GitHub Actions](Report/github_action.png)
---


# Author

**Vignesh P S**

GitHub

https://github.com/vignesh-bitswilp

---