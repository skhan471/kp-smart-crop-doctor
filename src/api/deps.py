"""Singleton service container, database wiring, and in-memory IP rate limiter."""

from collections import defaultdict, deque
import hashlib
import os
from pathlib import Path
import threading
import time
from typing import Deque, Dict, List, Optional
from fastapi import HTTPException, Request, status
import torch

from src import config
from src.utils import get_logger
from src.db.database import resolve_database_path
from src.db.repository import FarmJournalRepository
from src.vision.model import ensure_vision_checkpoint, load_vision_checkpoint
from src.vision.ood_detector import OODDetector
from src.rag.retriever import AgriculturalRetriever
from src.rag.translator import AgriculturalTranslator
from src.rag.generator import GroundedAdvisoryGenerator
from src.rag.ingest import get_kb_status_report

logger = get_logger(__name__)


class InMemoryRateLimiter:
    """Thread-safe per-IP sliding-window request rate limiter."""

    def __init__(self, max_requests: int = 60, window_seconds: int = 60):
        self.max_requests = int(max_requests)
        self.window_seconds = int(window_seconds)
        self._hits: Dict[str, Deque[float]] = defaultdict(deque)
        self._lock = threading.Lock()

    def configure(self, max_requests: int, window_seconds: int = 60) -> None:
        with self._lock:
            self.max_requests = int(max_requests)
            self.window_seconds = int(window_seconds)
            self._hits.clear()

    def reset(self) -> None:
        with self._lock:
            self._hits.clear()

    def check(self, client_ip: str) -> None:
        now = time.monotonic()
        cutoff = now - self.window_seconds
        with self._lock:
            q = self._hits[client_ip]
            while q and q[0] <= cutoff:
                q.popleft()
            if len(q) >= self.max_requests:
                retry_after = max(1, int(self.window_seconds - (now - q[0])))
                raise HTTPException(
                    status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                    detail={
                        "error": "rate_limit_exceeded",
                        "message": f"Too many requests from {client_ip}. Try again in {retry_after}s.",
                        "retry_after_seconds": retry_after,
                    },
                    headers={"Retry-After": str(retry_after)},
                )
            q.append(now)


class AppServices:
    """Singleton service holder initialized once during FastAPI lifespan."""

    def __init__(self, db_path: Optional[Path] = None):
        ckpt_path = ensure_vision_checkpoint(config.MODELS_DIR / "best_crop_model.pt")
        self.model_sha256 = hashlib.sha256(ckpt_path.read_bytes()).hexdigest()
        self.model, self.class_names, _, _ = load_vision_checkpoint(
            checkpoint_path=ckpt_path,
            device=torch.device("cpu"),
        )
        self.ood_detector = OODDetector()
        self.retriever = AgriculturalRetriever(min_similarity_threshold=0.45)
        self.translator = AgriculturalTranslator(enable_online=False)
        self.generator = GroundedAdvisoryGenerator(
            retriever=self.retriever,
            translator=self.translator,
        )
        self.kb_status = get_kb_status_report()
        self.repo = FarmJournalRepository(db_path=resolve_database_path(db_path))
        self.loaded = True
        logger.info(
            f"API services loaded cleanly (model_sha={self.model_sha256[:12]}, "
            f"embedder={self.retriever.embedder.model_name}, chunks={self.kb_status.get('chunk_count')})."
        )


_SERVICES_LOCK = threading.Lock()
_SERVICES_SINGLETON: Optional[AppServices] = None

rate_limiter = InMemoryRateLimiter(
    max_requests=int(os.getenv("API_RATE_LIMIT_MAX", "120")),
    window_seconds=int(os.getenv("API_RATE_LIMIT_WINDOW", "60")),
)


def get_services(request: Request) -> AppServices:
    """FastAPI dependency returning cached AppServices (initialized via lifespan or lazily)."""
    global _SERVICES_SINGLETON
    svc = getattr(request.app.state, "services", None)
    if svc is not None:
        return svc
    with _SERVICES_LOCK:
        if _SERVICES_SINGLETON is None:
            _SERVICES_SINGLETON = AppServices()
        request.app.state.services = _SERVICES_SINGLETON
        return _SERVICES_SINGLETON


def enforce_rate_limit(request: Request) -> None:
    """FastAPI dependency applying sliding-window IP rate limit."""
    forwarded = request.headers.get("x-forwarded-for")
    client_ip = (
        forwarded.split(",")[0].strip()
        if forwarded
        else (request.client.host if request.client else "unknown")
    )
    rate_limiter.check(client_ip)
