# Portable Production Image for KP Smart Crop Doctor FastAPI Mobile Farmer PWA
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HOME=/app/.cache/huggingface \
    PORT=8000 \
    HOST=0.0.0.0 \
    FARM_JOURNAL_DB_PATH=/app/data/farm_journal.db

RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

RUN groupadd --gid 10001 appgroup \
    && useradd --uid 10001 --gid 10001 --create-home --shell /bin/bash appuser

WORKDIR /app

# Install CPU-only PyTorch wheels first so PyPI does not pull CUDA multi-GB binaries
RUN pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu \
    torch>=2.2.0 torchvision>=0.17.0

# Install lean runtime dependencies for FastAPI, Vision inference, Grad-CAM, and Hybrid RAG
RUN pip install --no-cache-dir \
    fastapi>=0.115.0 \
    uvicorn[standard]>=0.30.0 \
    python-multipart>=0.0.9 \
    numpy>=1.24.0 \
    scipy>=1.11.0 \
    scikit-learn>=1.3.0 \
    pillow>=10.0.0 \
    opencv-python-headless>=4.8.0 \
    matplotlib>=3.8.0 \
    sentence-transformers>=2.3.0 \
    faiss-cpu>=1.7.4 \
    pypdf>=3.17.0 \
    pdfplumber>=0.11.0 \
    pydantic>=2.5.0 \
    pydantic-settings>=2.1.0 \
    pandas>=2.0.0 \
    python-dotenv>=1.0.1 \
    pyyaml>=6.0.1 \
    deep-translator>=1.11.4 \
    requests>=2.31.0 \
    huggingface-hub>=0.20.0

# Pre-cache intfloat/multilingual-e5-small into the image layer to prevent runtime HF SSL timeouts
RUN mkdir -p /app/.cache/huggingface \
    && ALLOW_MODEL_DOWNLOAD=1 python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('intfloat/multilingual-e5-small')"

# Lock offline runtime mode so container never attempts unrequested external model downloads
ENV ALLOW_MODEL_DOWNLOAD=0 \
    HF_HUB_OFFLINE=1 \
    TRANSFORMERS_OFFLINE=1

COPY src/ /app/src/
COPY web/ /app/web/
COPY models/best_crop_model.pt models/best_crop_model_centroids.npz models/best_crop_model_metadata.json models/label_encoder.json /app/models/
COPY knowledge_base/documents/ /app/knowledge_base/documents/
COPY knowledge_base/metadata/ /app/knowledge_base/metadata/
COPY knowledge_base/raw_sources/ /app/knowledge_base/raw_sources/
COPY knowledge_base/cache/ /app/knowledge_base/cache/

# Build deterministic FAISS + BM25 index into /app/knowledge_base/vector_store/ offline
RUN mkdir -p /app/knowledge_base/vector_store/ \
    && python -m src.rag.ingest --rebuild

RUN mkdir -p /app/data \
    && chown -R appuser:appgroup /app

USER appuser

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=10s --start-period=60s --retries=3 \
    CMD python -c "import os, urllib.request; urllib.request.urlopen('http://127.0.0.1:' + os.environ.get('PORT', '8000') + '/v1/health', timeout=5)"

CMD ["sh", "-c", "exec uvicorn src.api.main:app --host 0.0.0.0 --port ${PORT:-8000}"]
