# Campus Connect – ML Service

A FastAPI-based machine learning service for the **Campus Connect** platform. It predicts a student's placement probability using academic and skill-related features.

The service supports single and batch predictions, model versioning, shadow-model evaluation, and prediction logging.

> **Disclaimer:** This project currently uses synthetic toy data for demonstration and experimentation. Its predictions are not trained or validated on real student placement records and should not be interpreted as reliable real-world placement outcomes.

## Tech Stack

- **Python 3.12** – Programming language
- **FastAPI** – REST API framework
- **Scikit-learn** – Machine learning algorithms
- **NumPy** – Numerical computation
- **Joblib** – Model serialization
- **Pydantic** – Request validation
- **Uvicorn** – ASGI server
- **Docker** – Containerization

## Features

- Single-student placement prediction
- Batch prediction (up to 1,000 students per request)
- Logistic Regression and Random Forest models
- Model version management
- Optional shadow-model inference
- Prediction logging
- Prediction latency tracking
- Model metadata endpoint
- Health check endpoint
- Input validation
- Automated API tests

## Machine Learning Pipeline

### Input Features

The model uses four student-related features:

| Feature | Description | Valid range |
|---|---|---|
| `cgpa` | Student CGPA | 0–10 |
| `internships` | Number of internships | 0–10 |
| `projects` | Number of projects | 0–20 |
| `coding_score` | Coding assessment score | 0–100 |

### Model Versions

The training pipeline generates two model versions:

| Version | Algorithm | Training samples |
|---|---|---:|
| v1 | Logistic Regression with StandardScaler | 2,000 |
| v2 | Random Forest (100 estimators) | 5,000 |

Both models are evaluated using the same held-out test dataset to allow fair comparison.

Evaluation metrics:
- Accuracy
- ROC-AUC

Model metadata also stores training information, feature distributions, and baseline prediction statistics.

### Prediction Output

The service returns:

- `placed_probability` – Predicted probability between 0 and 1
- `label` – `likely` or `unlikely`
- `model_version` – Version of the active model

The classification threshold is 0.5.

## Project Structure

```text
campus-connect-ml-service/
├── tests/
│   └── test_api.py
├── .env.example
├── Dockerfile
├── data.py
├── train.py
├── main.py
├── compare_batch.py
├── compare_shadow.py
├── drift_check.py
├── simulate_traffic.py
├── requirements.txt
├── requirements-dev.txt
└── pytest.ini
```

Generated model artifacts are stored in the `models/` directory and are excluded from Git.

## Prerequisites

- Python 3.12
- pip
- Git
- Docker (optional)

## Getting Started

### 1. Clone the repository

```bash
git clone https://github.com/arsh-grover/campus-connect-ml-service.git
cd campus-connect-ml-service
```

### 2. Create a virtual environment

macOS / Linux:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
pip install -r requirements-dev.txt
```

### 4. Configure environment variables

Create a local environment file:

```bash
cp .env.example .env
```

Available configuration:

| Variable | Description | Default |
|---|---|---|
| `MODEL_VERSION` | Active model version | `v1` |
| `SHADOW_VERSION` | Optional shadow model version | Empty |
| `PREDICTION_LOG` | Prediction log file path | `predictions.jsonl` |
| `CORS_ORIGINS` | Comma-separated allowed origins | `http://localhost:5173,http://localhost:8080` |

Example:

```env
MODEL_VERSION=v1
SHADOW_VERSION=
PREDICTION_LOG=predictions.jsonl
CORS_ORIGINS=http://localhost:5173,http://localhost:8080
```

### 5. Train the models

```bash
python train.py
```

This generates two model versions:

```text
models/
├── v1/
│   ├── model.joblib
│   └── meta.json
└── v2/
    ├── model.joblib
    └── meta.json
```

The models are generated locally and are not committed to Git.

### 6. Start the API server

```bash
uvicorn main:app --reload --host 0.0.0.0 --port 8000
```

The API will be available at:

```text
http://localhost:8000
```

Interactive API documentation:

```text
http://localhost:8000/docs
```

## API Documentation

Base URL:

```text
http://localhost:8000
```

### 1. Health Check

**GET `/health`**

Checks whether the service is running and reports the active model version.

Example response:

```json
{
  "status": "ok",
  "model_version": "v1"
}
```

### 2. Model Information

**GET `/model-info`**

Returns model metadata, including:

- Model version
- Algorithm
- Features
- Evaluation metrics
- Training information
- Shadow model version, if configured

### 3. Single Prediction

**POST `/predict`**

Request:

```json
{
  "cgpa": 8.2,
  "internships": 2,
  "projects": 4,
  "coding_score": 75
}
```

Example response:

```json
{
  "placed_probability": 0.9299,
  "label": "likely",
  "model_version": "v1"
}
```

The probability shown is an illustrative example; actual output depends on the trained model.

### 4. Batch Prediction

**POST `/predict/batch`**

Accepts between 1 and 1,000 students in one request.

Request:

```json
{
  "students": [
    {
      "cgpa": 8.2,
      "internships": 2,
      "projects": 4,
      "coding_score": 75
    },
    {
      "cgpa": 5.0,
      "internships": 0,
      "projects": 0,
      "coding_score": 20
    }
  ]
}
```

Response structure:

```json
{
  "model_version": "v1",
  "count": 2,
  "predictions": [
    {
      "placed_probability": 0.9299,
      "label": "likely",
      "model_version": "v1"
    },
    {
      "placed_probability": 0.1234,
      "label": "unlikely",
      "model_version": "v1"
    }
  ]
}
```

Probabilities in this example are illustrative.

## Model Versioning and Shadow Inference

The service supports two model configuration variables:

- `MODEL_VERSION` – Selects the active model used for predictions.
- `SHADOW_VERSION` – Optionally loads another model for parallel inference.

When a shadow model is enabled, it receives the same prediction inputs as the active model. Its predictions are logged for comparison but do not affect the response returned to users.

Example:

```env
MODEL_VERSION=v1
SHADOW_VERSION=v2
```

Both model versions must have been generated by the training script.

## Prediction Logging

Every prediction is recorded in JSON Lines format.

The log includes:

- Timestamp
- Active model version
- Input features
- Predicted probability
- Inference latency
- Shadow model prediction, when enabled

The service logs model inputs, not student names or email addresses.

The default log file is:

```text
predictions.jsonl
```

## Testing

Run the automated test suite:

```bash
pytest
```

The tests cover:

- Health endpoint
- Model information
- Single predictions
- Input validation
- Strong versus weak student prediction behavior
- Batch prediction
- Prediction logging
- Model quality checks using ROC-AUC

Both saved models must meet the minimum ROC-AUC threshold of 0.7.

## Docker Deployment

The ML service includes a Dockerfile that trains the models during image creation.

### Build the Docker image

```bash
docker build -t campus-connect-ml .
```

During the build:
1. Python dependencies are installed.
2. Application files are copied.
3. `train.py` generates the model artifacts.
4. The image is prepared to serve the FastAPI application.

### Run the container

```bash
docker run -d \
  --name campus-ml-service \
  -p 8000:8000 \
  -e MODEL_VERSION=v1 \
  -e PREDICTION_LOG=/tmp/predictions.jsonl \
  -e CORS_ORIGINS=http://localhost:5173,http://localhost:8080 \
  campus-connect-ml
```

Check the service:

```bash
curl http://localhost:8000/health
```

Open interactive API documentation:

```text
http://localhost:8000/docs
```

## Related Repositories

Campus Connect is organized into three independent repositories:

- [Frontend](https://github.com/arsh-grover/campus-connect-frontend)
- [Backend](https://github.com/arsh-grover/campus-connect-backend)
- [ML Service](https://github.com/arsh-grover/campus-connect-ml-service)

## License

This project is currently maintained as part of the Campus Connect project.
