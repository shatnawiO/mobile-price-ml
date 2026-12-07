# Cost & Resource Estimation (`COST.md`)

## 1. Service Footprint & Resource Sizing

The Mobile Price Classification service runs a lightweight scikit-learn Logistic Regression pipeline wrapped in a FastAPI + Uvicorn ASGI container.

| Component | CPU Request | CPU Limit | Memory Request | Memory Limit | Replicas |
| --- | --- | --- | --- | --- | --- |
| `mobile-price-api` pod | `100m` (0.1 vCPU) | `500m` (0.5 vCPU) | `256 MiB` | `512 MiB` | 2 (HPA max 5) |
| **Total baseline (2 pods)** | **0.2 vCPU** | **1.0 vCPU** | **512 MiB** | **1024 MiB** | **2** |
| **Total peak (5 pods)** | **0.5 vCPU** | **2.5 vCPU** | **1280 MiB** | **2560 MiB** | **5** |

## 2. Environment Cost Breakdown

### A. Local / Academic Deployment (Minikube + GitHub Free)
- **Compute (Minikube on developer workstation):** \$0.00 / month (local Docker/VM driver).
- **CI/CD (GitHub Actions):** \$0.00 / month within GitHub Free tier (2,000 CI minutes/month for private repos; unlimited for public repos). Average pipeline duration: ~2–3 minutes per push.
- **Container Registry (GHCR):** \$0.00 / month within GitHub Free tier (500 MB package storage + 1 GB data transfer; slim multi-stage image is ~180–250 MB).
- **Experiment Tracking (Local MLflow SQLite + filesystem):** \$0.00 / month.

### B. Managed Cloud Equivalent Estimate (Monthly, 24/7 Production)
Assuming deployment to a standard managed Kubernetes cluster (e.g., GKE Autopilot or AWS EKS Fargate equivalents, 730 hours/month):

| Resource | Specification | Est. Unit Price | Monthly Cost (USD) |
| --- | --- | --- | --- |
| Pod Compute (2 baseline pods) | 0.2 vCPU + 0.5 GiB RAM total | ~\$0.0445 / vCPU-hr, ~\$0.0049 / GiB-hr | ~\$8.29 |
| HPA Burst Buffer (avg +1 pod 20% time) | 0.1 vCPU + 0.25 GiB RAM (146 hrs) | Same | ~\$0.83 |
| Load Balancer / Ingress | 1 managed L4/L7 LB | ~\$18.00 / month | ~\$18.00 |
| Artifact & MLflow Storage | 5 GiB object/block storage | ~\$0.10 / GiB-month | ~\$0.50 |
| Container Registry | < 1 GiB stored | ~\$0.10 / GiB-month | ~\$0.10 |
| **Total Estimated Cloud Cost** | | | **~\$27.72 / month** |

## 3. Training & Retraining Cost

- **Training Dataset:** 2,000 rows × 20 numeric features (~125 KB CSV).
- **Compute Time:** ~4–8 seconds on 2 CPU cores (no GPU required).
- **Weekly Retraining Cost (CI runner or cloud VM):** < \$0.05 / month.

## 4. Cost Optimization Levers Applied

1. **No GPU needed:** Tabular hardware specs are solved at 97.5% accuracy with standardized Logistic Regression rather than heavy deep neural networks.
2. **Multi-stage Docker build + split `requirements-serve.txt`:** Excludes `mlflow`, `matplotlib`, and test tooling from the runtime image, cutting image size and memory footprint.
3. **HPA scale-in (`minReplicas: 2`, `maxReplicas: 5`):** Maintains high availability without paying for peak capacity 24/7.
4. **Minikube `NodePort`:** Eliminates cloud LoadBalancer fees during development and academic demonstration.
