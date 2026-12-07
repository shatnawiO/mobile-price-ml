# Architecture & Design

## System Overview

The Mobile Price Classification platform separates **offline experimentation & promotion gating** from **stateless real-time inference** using GitOps delivery to Kubernetes (Minikube).

```mermaid
flowchart LR
    subgraph Training["Offline Training & Governance"]
        D["data/train.csv"] --> T["src/mobile_price/train.py"]
        T --> G["Promotion Gate\nsrc/mobile_price/gate.py"]
        T --> MLF["MLflow Tracking & Registry\nsqlite:///mlflow.db (@champion)"]
        G -->|Pass: val_acc >= 0.90| ART["artifacts/best_model.joblib\nmetrics.json + promotion_gate.json"]
        G -->|Fail| REJ["Reject & Block Promotion"]
    end

    subgraph CICD["GitHub Actions CI/CD"]
        GH["Git Push / PR (main)"] --> TEST["Lint (Ruff) + Train + Gate + Pytest (20 tests)"]
        TEST --> SEC["Security Scan\nBandit + pip-audit + Trivy"]
        SEC --> IMG["Build & Push Multi-Stage Image\nghcr.io/shatnawio/mobile-price-ml"]
    end

    subgraph Runtime["Minikube Kubernetes (GitOps via Argo CD)"]
        ARGO["Argo CD Application\ngitops/argocd-application.yaml"] -->|Syncs k8s/| K8S["Namespace: mobile-price\nDeployment (2-5 pods) + HPA"]
        IMG -->|Pulls image| K8S
        K8S --> SVC["Service (NodePort :30080)"]
        SVC --> CLIENT["Client / /predict / /predict/batch / /metrics"]
    end
```

## Key Components

| Component | Location | Responsibility |
| --- | --- | --- |
| Configuration | `src/mobile_price/config.py` | Single source of truth for file paths, seed, CV folds, thresholds, and MLflow URI |
| Data & Training | `src/mobile_price/data.py`, `models.py`, `train.py` | Stratified split, 5-model CV comparison, GridSearchCV tuning, refit |
| MLflow & Gate | `src/mobile_price/tracking.py`, `gate.py` | Logs params/metrics/plots, enforces accuracy/F1/non-regression gates, registers `@champion` |
| Inference API | `src/mobile_price/api.py`, `predict.py` | FastAPI service with Pydantic validation, `/health`, `/ready`, `/predict`, `/predict/batch`, `/metrics` |
| Container | `Dockerfile`, `.dockerignore` | Multi-stage slim Python image running as non-root UID `10001` with `HEALTHCHECK` |
| GitOps | `k8s/`, `gitops/argocd-application.yaml` | Kustomize manifests with securityContext, probes, HPA, and Argo CD auto-sync |
