# Mobile Price Classification — Production ML Service

A production-grade MLOps service that classifies mobile phones into 4 price tiers (`0 = low cost`, `1 = medium cost`, `2 = high cost`, `3 = very high cost`) from 20 hardware specifications, complete with a **FastAPI** inference API, **MLflow** experiment tracking & **promotion gate**, multi-stage non-root **Docker** packaging, **GitHub Actions CI/CD** (tests, Bandit, `pip-audit`, Trivy, GHCR image push), and **Minikube GitOps** deployment manifests.

## Architecture

```mermaid
flowchart LR
    Data["data/train.csv"] --> Train["python main.py train"]
    Train --> Gate["Promotion Gate\n(val_acc >= 0.90, macro_f1 >= 0.90)"]
    Train --> MLflow["MLflow Registry (@champion)"]
    Gate -->|PASS| Artifacts["artifacts/best_model.joblib\nmetrics.json + promotion_gate.json"]
    Artifacts --> API["FastAPI Service (src/mobile_price/api.py)"]
    API --> Docker["Multi-Stage Non-Root Docker Image"]
    Docker --> GHCR["GitHub Container Registry (ghcr.io)"]
    GHCR --> Minikube["Minikube Kubernetes + Argo CD GitOps (k8s/)"]
```

For the detailed system architecture, see [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

## Project Structure

```text
mobile_price_ml/
├── main.py                         CLI (train | predict | gate | serve | all)
├── pyproject.toml                  Pytest & Ruff configuration
├── requirements.txt                Full training, MLflow & API dependencies
├── requirements-serve.txt          Slim runtime dependencies for Docker
├── requirements-dev.txt            Test, lint, and security scan tools
├── Dockerfile                      Multi-stage, non-root (UID 10001) container
├── COST.md                         Resource sizing & monthly cost analysis
├── .github/workflows/ci.yml        CI/CD: Ruff, train+gate, 20 tests, Bandit, pip-audit, Trivy, GHCR push
├── docs/
│   ├── ARCHITECTURE.md             Architecture & component responsibilities
│   ├── PROPOSAL.md                 Problem statement, data source, and SLOs
│   └── RUNBOOK.md                  Operations, Minikube/Argo CD deploy & rollback
├── k8s/                            Kustomize manifests (Namespace, ConfigMap, Deployment, Service, HPA)
├── gitops/argocd-application.yaml  Argo CD GitOps Application manifest
├── data/
│   ├── train.csv                   2,000 labeled rows (balanced across 4 classes)
│   └── test.csv                    1,000 unlabeled rows
├── src/mobile_price/
│   ├── config.py                   Single source of truth for paths, seed, thresholds & MLflow URI
│   ├── data.py                     Data loading & stratified train/val split
│   ├── models.py                   5 candidate classifiers & GridSearchCV grids
│   ├── train.py                    Model comparison, tuning, refit & MLflow + gate integration
│   ├── gate.py                     Automated promotion gate & non-regression checks
│   ├── tracking.py                 MLflow run logging & @champion model registration
│   ├── reporting.py                Comparison, confusion matrix & feature importance plots
│   ├── predict.py                  Inference helpers (predict_one, predict_dataframe, predict_file)
│   └── api.py                      FastAPI service (/health, /ready, /model-info, /predict, /predict/batch, /metrics)
├── tests/
│   ├── test_pipeline.py            10 pipeline, data, prediction & promotion gate tests
│   └── test_api.py                 10 FastAPI endpoint, validation & telemetry tests
└── artifacts/
    ├── best_model.joblib           Promoted model bundle
    ├── metrics.json                Validation metrics & classification report
    ├── promotion_gate.json         Promotion gate verification report
    ├── model_comparison.csv        5-model CV & validation comparison
    ├── predictions.csv             Batch predictions on test.csv
    └── plots/                      Generated evaluation plots
```

## Quick Start (Local)

```bash
pip install -r requirements.txt -r requirements-dev.txt
python main.py train      # trains, logs to MLflow, evaluates promotion gate, saves artifacts
python main.py gate       # verifies promotion gate status
pytest -v tests           # runs 20 unit & API tests
python main.py serve      # starts FastAPI on http://localhost:8000
```

## FastAPI Endpoints

| Method | Path | Description |
| --- | --- | --- |
| `GET` | `/` | Service metadata & endpoint links |
| `GET` | `/health` | Liveness probe (`{"status": "ok"}`) |
| `GET` | `/ready` | Readiness probe (verifies model artifact is loaded) |
| `GET` | `/model-info` | Active model, features, label names, validation metrics & gate status |
| `POST` | `/predict` | Single-phone price tier prediction + class probabilities + latency |
| `POST` | `/predict/batch` | Batch prediction (1–1,000 phones) |
| `GET` | `/metrics` | Prometheus-formatted request, prediction & latency counters |

Example prediction request:

```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"battery_power":1043,"blue":1,"clock_speed":1.8,"dual_sim":1,"fc":14,"four_g":0,"int_memory":5,"m_dep":0.1,"mobile_wt":193,"n_cores":3,"pc":16,"px_height":226,"px_width":1412,"ram":3476,"sc_h":12,"sc_w":7,"talk_time":2,"three_g":0,"touch_screen":1,"wifi":0}'
```

## Docker & Minikube (GitOps)

```bash
# Build & run locally
docker build -t ghcr.io/shatnawio/mobile-price-ml:latest .
docker run -p 8000:8000 ghcr.io/shatnawio/mobile-price-ml:latest

# Deploy to Minikube
minikube start
minikube image load ghcr.io/shatnawio/mobile-price-ml:latest
kubectl apply -k k8s/
minikube service mobile-price-api -n mobile-price --url

# Or sync declaratively with Argo CD
kubectl apply -f gitops/argocd-application.yaml
```

See [docs/RUNBOOK.md](docs/RUNBOOK.md) for troubleshooting and rollback instructions, and [COST.md](COST.md) for resource sizing and cost analysis.

## Model Results

- **Best Model:** Logistic Regression (`C = 10`)
- **Validation Accuracy:** `97.5%` | **Macro F1:** `97.5%` | **5-Fold CV:** `96.31%`
- **Promotion Gate:** `PROMOTED` (`val_accuracy >= 0.90`, `val_macro_f1 >= 0.90`, per-class `F1 >= 0.85`)
