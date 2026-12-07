# Operational Runbook (`RUNBOOK.md`)

## 1. Service Level Objectives (SLOs)

| Indicator (SLI) | Target (SLO) | Measurement |
| --- | --- | --- |
| API Availability | >= 99.9% | `/health` and `/ready` probe success rate |
| Prediction Latency (p95) | < 100 ms | `mobile_price_request_latency_seconds` at `/metrics` |
| Validation Accuracy | >= 90.0% (current: 97.5%) | `artifacts/metrics.json` & `artifacts/promotion_gate.json` |
| Macro F1 Score | >= 90.0% (current: 97.5%) | `artifacts/promotion_gate.json` |

---

## 2. Local Operations

### Train, Track in MLflow, and Run Promotion Gate
```bash
pip install -r requirements.txt -r requirements-dev.txt
python main.py train
python main.py gate
pytest -v tests
```

### Inspect MLflow UI
```bash
mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5000
```

### Run FastAPI Locally
```bash
python main.py serve --host 0.0.0.0 --port 8000
# Verify:
curl http://localhost:8000/health
curl http://localhost:8000/ready
curl http://localhost:8000/model-info
```

---

## 3. Docker Build & Local Verification

```bash
docker build -t ghcr.io/shatnawio/mobile-price-ml:latest .
docker run -d --name mobile-price-api -p 8000:8000 ghcr.io/shatnawio/mobile-price-ml:latest
curl http://localhost:8000/ready
docker stop mobile-price-api && docker rm mobile-price-api
```

---

## 4. Minikube & GitOps Deployment

### Option A: Direct Kustomize Deploy to Minikube
```bash
minikube start
minikube image load ghcr.io/shatnawio/mobile-price-ml:latest
kubectl apply -k k8s/
kubectl -n mobile-price rollout status deployment/mobile-price-api
minikube service mobile-price-api -n mobile-price --url
```

### Option B: GitOps via Argo CD on Minikube
```bash
kubectl create namespace argocd
kubectl apply -n argocd -f https://raw.githubusercontent.com/argoproj/argo-cd/stable/manifests/install.yaml
kubectl apply -f gitops/argocd-application.yaml
kubectl -n argocd get application mobile-price-api
```

---

## 5. Incident Response & Troubleshooting

### Symptom: `/ready` returns `503 Model artifact unavailable`
- **Cause:** `artifacts/best_model.joblib` was missing from the container or mounted path.
- **Fix:**
  1. Run `python main.py train` locally or verify CI `ml-artifacts` upload.
  2. Rebuild the Docker image ensuring `.dockerignore` does not exclude `artifacts/best_model.joblib`.
  3. Redeploy pods: `kubectl -n mobile-price rollout restart deployment/mobile-price-api`.

### Symptom: Promotion Gate (`python main.py gate`) fails with exit code `1`
- **Cause:** Candidate model `val_accuracy`, `val_macro_f1`, per-class F1, or non-regression check failed thresholds in `src/mobile_price/config.py`.
- **Fix:**
  1. Inspect `artifacts/promotion_gate.json` to see which check failed.
  2. Existing `artifacts/best_model.joblib` is preserved (not overwritten on failure).
  3. Fix feature/hyperparameter changes and re-run `python main.py train`.

### Symptom: Pod stuck in `CrashLoopBackOff` or `ImagePullBackOff`
- **Diagnostics:**
  ```bash
  kubectl -n mobile-price get pods
  kubectl -n mobile-price describe pod -l app=mobile-price-api
  kubectl -n mobile-price logs -l app=mobile-price-api --tail=100
  ```
- **Common Causes:**
  - `ImagePullBackOff`: Make sure the GHCR package is public or `imagePullSecret` is configured, OR load the local image into Minikube (`minikube image load ghcr.io/shatnawio/mobile-price-ml:latest`).
  - Permission denied on `/tmp`: Verify `tmp-dir` `emptyDir` volume is mounted at `/tmp` because `readOnlyRootFilesystem: true` is enabled.

### Rollback Procedure
```bash
# Kubernetes deployment rollback
kubectl -n mobile-price rollout undo deployment/mobile-price-api
kubectl -n mobile-price rollout status deployment/mobile-price-api

# GitOps rollback
git revert <bad-commit-sha>
git push origin main
```
