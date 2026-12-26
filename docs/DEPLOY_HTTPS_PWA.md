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

## 4. No-Credit-Card Option: Azure for Students (`$100` Credit) via GHCR + Azure Container Apps (`germanywestcentral`)

Azure for Students subscriptions prohibit remote registry task builds (`TasksOperationsNotAllowed` when running remote ACR task builds) and often restrict certain regions. Instead, let **GitHub Actions** ([`.github/workflows/docker-ghcr.yml`](../.github/workflows/docker-ghcr.yml)) build, smoke-test, and push the verified container image to **GitHub Container Registry (`ghcr.io`)**, and have **Azure Container Apps** in allowed region **`germanywestcentral`** pull directly from `ghcr.io`.

### Step A — Verify Container Build & Make GHCR Package Public (One-Time Setup)

1. Trigger or push to `main` (or tag `v*`) so **Build, Smoke Test, and Push PWA Image to GHCR** completes green in GitHub Actions (verifying `models/best_crop_model.pt` SHA-256 `cb8a1ae4da94034e3da9340c80600e93190b33ce9fd3a80fddb03fd2faae74db` and passing `/v1/health`, `/`, and `/sw.js` smoke checks on port `8080`).
2. Ensure the pushed package [`kp-smart-crop-doctor`](https://github.com/users/skhan471/packages/container/package/kp-smart-crop-doctor) visibility is set to **Public** under **Package settings -> Danger Zone -> Change package visibility -> Public** so Azure Container Apps can pull cleanly without storing a Personal Access Token (PAT).

### Step B — Deploy HTTPS Container App to `germanywestcentral`

```bash
# 1. Authenticate & register Microsoft.App namespace
az login
az provider register --namespace Microsoft.App --wait
az provider register --namespace Microsoft.OperationalInsights --wait

# 2. Create Resource Group in verified Azure for Students region (germanywestcentral)
az group create \
  --name rg-kp-crop-doctor \
  --location germanywestcentral

# 3. Create Azure Container Apps managed environment
az containerapp env create \
  --name env-kp-crop-doctor \
  --resource-group rg-kp-crop-doctor \
  --location germanywestcentral

# 4. Deploy public GHCR image with HTTPS external ingress, port 8080, 2 vCPU / 4 GiB RAM, scale-to-zero
az containerapp create \
  --name kp-smart-crop-doctor-pwa \
  --resource-group rg-kp-crop-doctor \
  --environment env-kp-crop-doctor \
  --image ghcr.io/skhan471/kp-smart-crop-doctor:latest \
  --ingress external \
  --target-port 8080 \
  --cpu 2.0 \
  --memory 4.0Gi \
  --min-replicas 0 \
  --max-replicas 2 \
  --env-vars PORT=8080 ALLOW_MODEL_DOWNLOAD=0 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 FARM_JOURNAL_DB_PATH=/app/data/farm_journal.db

# 5. Print public HTTPS URL for Android/iOS PWA install
az containerapp show \
  --name kp-smart-crop-doctor-pwa \
  --resource-group rg-kp-crop-doctor \
  --query properties.configuration.ingress.fqdn \
  --output tsv
```

> **Note on Updating Existing Deployments:** After subsequent GitHub Actions pushes, pull the updated image with:
> `az containerapp update --name kp-smart-crop-doctor-pwa --resource-group rg-kp-crop-doctor --image ghcr.io/skhan471/kp-smart-crop-doctor:latest`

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
