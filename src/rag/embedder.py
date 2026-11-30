"""Embedding generation module using sentence-transformers for agricultural text chunks.

Supports:
1. Configurable multilingual dense embeddings defaulting to `intfloat/multilingual-e5-small`
   with proper E5 asymmetric instruction prefixes (`passage: ` for indexed chunks,
   `query: ` for search queries).
2. Automatic offline/CI fallback to cached `FALLBACK_EMBEDDING_MODEL_NAME`
   (`sentence-transformers/all-MiniLM-L6-v2`) when primary model is not cached locally.
"""

import os
from typing import List, Optional, Union
import numpy as np
import torch
from sentence_transformers import SentenceTransformer

from src import config
from src.utils import get_logger

logger = get_logger(__name__)


def uses_e5_prefixes(model_name: str) -> bool:
    """Return True if the model family requires E5 'query: ' / 'passage: ' prefixes."""
    lower = (model_name or "").lower()
    return "e5-" in lower or "/e5" in lower or "multilingual-e5" in lower


class AgriculturalEmbedder:
    """Wrapper around SentenceTransformer generating L2-normalized dense embeddings."""

    def __init__(
        self,
        model_name: Optional[str] = None,
        device: Optional[Union[str, torch.device]] = None,
        fallback_model_name: Optional[str] = None,
        allow_remote_download: Optional[bool] = None,
    ):
        """Initialize embedder with primary model and clean cached/offline fallback."""
        requested_model = model_name or config.EMBEDDING_MODEL_NAME
        fallback_model = (
            fallback_model_name
            if fallback_model_name is not None
            else getattr(config, "FALLBACK_EMBEDDING_MODEL_NAME", None)
        )
        self.device = str(device) if device else ("cuda" if torch.cuda.is_available() else "cpu")

        offline_env = (
            os.getenv("HF_HUB_OFFLINE", "0") == "1"
            or os.getenv("TRANSFORMERS_OFFLINE", "0") == "1"
        )
        if allow_remote_download is None:
            allow_remote_download = (
                not offline_env and os.getenv("ALLOW_MODEL_DOWNLOAD", "0") == "1"
            )

        self.model, loaded_name = self._load_with_fallback(
            requested_model=requested_model,
            fallback_model=fallback_model,
            allow_remote_download=allow_remote_download,
        )
        self.model_name = loaded_name
        self.apply_e5_prefixes = uses_e5_prefixes(self.model_name)
        if hasattr(self.model, "get_embedding_dimension"):
            self.dimension = int(self.model.get_embedding_dimension())
        else:
            self.dimension = int(self.model.get_sentence_embedding_dimension())
        logger.info(
            f"Embedding model loaded: '{self.model_name}' "
            f"(dim={self.dimension}, e5_prefixes={self.apply_e5_prefixes})."
        )

    def _load_with_fallback(
        self,
        requested_model: str,
        fallback_model: Optional[str],
        allow_remote_download: bool,
    ):
        """Load requested model from local cache first, falling back cleanly if unavailable."""
        # 1. Always try zero-latency local cache / local path first
        try:
            logger.info(f"Checking local cache for embedding model '{requested_model}'...")
            return SentenceTransformer(requested_model, device=self.device, local_files_only=True), requested_model
        except Exception as cache_err:
            if allow_remote_download:
                try:
                    logger.info(f"Downloading embedding model '{requested_model}'...")
                    return SentenceTransformer(requested_model, device=self.device), requested_model
                except Exception as dl_err:
                    logger.warning(
                        f"Remote load failed for '{requested_model}' ({dl_err}); attempting fallback."
                    )
            else:
                logger.warning(
                    f"Embedding model '{requested_model}' not found in local cache ({cache_err}); "
                    "using offline fallback."
                )

        # 2. Try cached fallback model cleanly
        if fallback_model and fallback_model != requested_model:
            try:
                return SentenceTransformer(fallback_model, device=self.device, local_files_only=True), fallback_model
            except Exception:
                if allow_remote_download:
                    return SentenceTransformer(fallback_model, device=self.device), fallback_model
                raise RuntimeError(
                    f"Neither '{requested_model}' nor fallback '{fallback_model}' is available locally."
                )

        if allow_remote_download:
            return SentenceTransformer(requested_model, device=self.device), requested_model
        raise RuntimeError(f"Embedding model '{requested_model}' is unavailable offline.")

    def format_passage(self, text: str) -> str:
        """Apply model-appropriate passage instruction prefix when required."""
        cleaned = text.strip()
        if self.apply_e5_prefixes and not cleaned.startswith("passage:"):
            return f"passage: {cleaned}"
        return cleaned

    def format_query(self, query: str) -> str:
        """Apply model-appropriate query instruction prefix when required."""
        cleaned = query.strip()
        if self.apply_e5_prefixes and not cleaned.startswith("query:"):
            return f"query: {cleaned}"
        return cleaned

    def embed_texts(
        self,
        texts: List[str],
        batch_size: int = 32,
        show_progress: bool = False,
    ) -> np.ndarray:
        """Compute L2-normalized passage embeddings for knowledge base chunks."""
        if not texts:
            return np.empty((0, self.dimension), dtype=np.float32)

        formatted = [self.format_passage(t) for t in texts]
        embeddings = self.model.encode(
            formatted,
            batch_size=batch_size,
            show_progress_bar=show_progress,
            convert_to_numpy=True,
            normalize_embeddings=True,
        )
        return embeddings.astype(np.float32)

    def embed_query(self, query: str) -> np.ndarray:
        """Compute L2-normalized embedding for a single user query."""
        formatted_q = self.format_query(query)
        embedding = self.model.encode(
            [formatted_q],
            convert_to_numpy=True,
            normalize_embeddings=True,
        )[0]
        return embedding.astype(np.float32)
