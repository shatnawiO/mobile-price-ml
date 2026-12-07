# Project Proposal: Production-Grade Mobile Price Classification Service

## 1. Problem Statement
Hardware manufacturers, e-commerce platforms, and pricing analysts need a fast, consistent way to estimate the market price tier of a mobile device (`0 = low cost`, `1 = medium cost`, `2 = high cost`, `3 = very high cost`) from 20 technical specifications (RAM, battery capacity, screen resolution, processor cores, camera specs, connectivity). Manual pricing estimation is slow and inconsistent; an automated, versioned ML service enables instant single-device and batch price-tier predictions over HTTP.

## 2. Data Source
- **Dataset:** Kaggle *Mobile Price Classification* (`data/train.csv`: 2,000 labeled rows; `data/test.csv`: 1,000 unlabeled rows).
- **Features:** 20 numeric/binary hardware attributes with zero missing values and perfectly balanced classes (500 rows per tier).

## 3. Service Level Objectives (SLOs) & Quality Gates
- **Availability:** 99.9% uptime via Kubernetes multi-replica Deployment (`minReplicas: 2`, rolling updates with `maxUnavailable: 0`, startup/readiness/liveness probes).
- **Latency:** p95 inference latency `< 100 ms` per request.
- **Model Quality Gate:** Candidate models must achieve `val_accuracy >= 0.90`, `val_macro_f1 >= 0.90`, per-class `F1 >= 0.85`, and non-regression against the current baseline before promotion in MLflow (`@champion`).

## 4. Architecture & Automation Summary
- **Serving:** FastAPI + Pydantic v2 validation + Prometheus `/metrics`.
- **Tracking & Registry:** MLflow (`sqlite:///mlflow.db`) with automated promotion gate.
- **Packaging & Security:** Multi-stage non-root Dockerfile scanned with Bandit, `pip-audit`, and Trivy.
- **Delivery:** GitHub Actions CI/CD pushing to GHCR (`ghcr.io/shatnawio/mobile-price-ml`) + Kustomize & Argo CD manifests (`k8s/`, `gitops/`) targeting Minikube.
