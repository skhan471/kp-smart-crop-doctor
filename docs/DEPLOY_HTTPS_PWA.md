# Portable HTTPS Deployment Guide: Mobile Farmer PWA (Google Cloud Run)

This repository cleanly separates two runtime interfaces:
1. **Mobile Farmer PWA + FastAPI Backend (`Dockerfile` -> `src/api/main.py` & `web/`):** Designed for portable HTTPS container deployment (Google Cloud Run or any OCI container host). HTTPS is required by Android/iOS browsers to activate the offline Service Worker (`web/sw.js`) outside `localhost`.
2. **Research & Agronomist Audit Console (`app.py`):** Kept exclusively on **Streamlit Cloud** (or local research workstation) for Grad-CAM heatmaps, audit metrics, and ARIA/UAP blind clinical reviews.

---

## 1. Container Runtime Configuration

The Docker image pre-bakes:
- Frozen vision checkpoint (`models/best_crop_model.pt`), class encoder, metadata JSON, and penultimate OOD centroids (`models/best_crop_model_centroids.npz`)
- Hybrid FAISS + BM25 knowledge store (`knowledge_base/vector_store/`)
- Multilingual embedder cache (`intfloat/multilingual-e5-small`) with `ALLOW_MODEL_DOWNLOAD=0`, `HF_HUB_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1` at runtime
- Zero-build-dependency Mobile PWA + Service Worker + Offline Safety Cards (`web/`)

| Environment Variable | Default in Image | Purpose |
|---|---|---|
| `PORT` | `8000` (Cloud Run sets `8080`) | HTTP listen port bound by Uvicorn |
| `FARM_JOURNAL_DB_PATH` | `/app/data/farm_journal.db` | SQLite database file path for Farmer Journal & Agronomist Audit logs |
| `ALLOW_MODEL_DOWNLOAD` | `0` | Locks offline cached SentenceTransformer loading at runtime |
| `LLM_PROVIDER` | `local_extractive` | Deterministic citation-grounded synthesis |

---

## 2. Local Docker Verification (When Docker CLI Is Available)

```bash
# Build portable image
docker build -t kp-smart-crop-doctor-pwa:latest .

# Run locally on port 8080 matching Cloud Run container contract
docker run --rm -p 8080:8080 \
  -e PORT=8080 \
  -e FARM_JOURNAL_DB_PATH=/app/data/farm_journal.db \
  kp-smart-crop-doctor-pwa:latest

# Verify health endpoint
curl http://localhost:8080/v1/health
```

---

## 3. Google Cloud Run HTTPS Deployment

```bash
# 1. Authenticate & set GCP project/region (example: asia-south1 / asia-southeast1)
gcloud config set project YOUR_GCP_PROJECT_ID
gcloud services enable run.googleapis.com cloudbuild.googleapis.com artifactregistry.googleapis.com

# 2. Build container remotely in Cloud Build (does not require local Docker daemon)
gcloud builds submit --tag gcr.io/YOUR_GCP_PROJECT_ID/kp-smart-crop-doctor-pwa:latest .

# 3. Deploy to Cloud Run with verified CPU/memory profile and port 8080
gcloud run deploy kp-smart-crop-doctor-pwa \
  --image gcr.io/YOUR_GCP_PROJECT_ID/kp-smart-crop-doctor-pwa:latest \
  --platform managed \
  --region asia-south1 \
  --allow-unauthenticated \
  --port 8080 \
  --memory 4Gi \
  --cpu 2 \
  --min-instances 0 \
  --max-instances 3 \
  --set-env-vars "ALLOW_MODEL_DOWNLOAD=0,HF_HUB_OFFLINE=1,TRANSFORMERS_OFFLINE=1,FARM_JOURNAL_DB_PATH=/app/data/farm_journal.db"
```

Cloud Run automatically provisions a managed TLS (`https://*.run.app`) endpoint so Android/iOS farmers can install the PWA and cache `web/sw.js` + `offline_emergency_cards.json` for zero-signal village use.

---

## 4. No-Credit-Card Option: Azure for Students (`$100` Credit) — Azure Container Apps

If you prefer not to attach a billing card for GCP, Microsoft Azure for Students (`$100` annual credit, no credit card required with an `.edu.pk` university email) deploys the same `Dockerfile` with built-in HTTPS:

```bash
# 1. Authenticate & register providers
az login
az provider register --namespace Microsoft.App --wait
az provider register --namespace Microsoft.ContainerRegistry --wait

# 2. Resource group & Azure Container Registry (Basic tier)
az group create --name rg-kp-crop-doctor --location centralindia
az acr create --resource-group rg-kp-crop-doctor --name kpcropdocacr --sku Basic --admin-enabled true

# 3. Build Docker image remotely in Azure (no local Docker daemon needed)
az acr build --registry kpcropdocacr --image kp-smart-crop-doctor-pwa:latest .

# 4. Create Container Apps environment & deploy HTTPS PWA (scale-to-zero, 2 vCPU / 4 GiB)
az containerapp env create \
  --name env-kp-crop-doctor \
  --resource-group rg-kp-crop-doctor \
  --location centralindia

az containerapp create \
  --name kp-smart-crop-doctor-pwa \
  --resource-group rg-kp-crop-doctor \
  --environment env-kp-crop-doctor \
  --image kpcropdocacr.azurecr.io/kp-smart-crop-doctor-pwa:latest \
  --registry-server kpcropdocacr.azurecr.io \
  --ingress external \
  --target-port 8000 \
  --cpu 2.0 \
  --memory 4.0Gi \
  --min-replicas 0 \
  --max-replicas 3 \
  --env-vars PORT=8000 ALLOW_MODEL_DOWNLOAD=0 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 FARM_JOURNAL_DB_PATH=/app/data/farm_journal.db
```

---

## 5. Immediate Local-to-Phone HTTPS Demo (Cloudflare Quick Tunnel)

For immediate live phone testing from your workstation with zero cloud provisioning:

```bash
# Terminal 1: Start local FastAPI PWA backend
uvicorn src.api.main:app --host 0.0.0.0 --port 8000

# Terminal 2: Expose temporary HTTPS URL for mobile browser + Service Worker testing
cloudflared tunnel --url http://localhost:8000
```

---

## 6. Important Ephemeral Storage & Persistence Limitation

> **Ephemeral SQLite Warning:** Both **Google Cloud Run** and **Azure Container Apps** container filesystems are **ephemeral and per-instance**. Any records saved to `FARM_JOURNAL_DB_PATH` (`/app/data/farm_journal.db`) inside a serverless container will **reset across cold starts, scale-to-zero events, or new revisions**.
>
> For persistent multi-farmer field journals in production, mount a persistent Cloud Storage FUSE / Azure Files volume to `/app/data` (single writer) or migrate `src/db/` to managed PostgreSQL.
