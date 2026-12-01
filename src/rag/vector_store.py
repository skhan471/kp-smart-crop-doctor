"""Hybrid FAISS + BM25 vector store supporting metadata pre-filtering and RRF fusion.

Uses FAISS IndexFlatIP with normalized embeddings alongside a persistent pure-Python
BM25Okapi index. All crop, disease, zone, and topic constraints are applied strictly
BEFORE dense/lexical ranking and Reciprocal Rank Fusion (RRF).
"""

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import numpy as np
import faiss

from src import config
from src.utils import get_logger
from src.rag.bm25 import BM25Index, tokenize_agricultural_text

logger = get_logger(__name__)


class FAISSVectorStore:
    """Persistent FAISS dense index + BM25 lexical index with pre-filtered RRF fusion."""

    def __init__(
        self,
        dimension: int = 384,
        embedding_model_name: Optional[str] = None,
    ):
        """Initialize empty vector and lexical store with given embedding dimension."""
        self.dimension = int(dimension)
        self.embedding_model_name = embedding_model_name or config.EMBEDDING_MODEL_NAME
        self.index = faiss.IndexFlatIP(self.dimension)
        self.chunks_metadata: List[Dict[str, Any]] = []
        self.bm25: Optional[BM25Index] = None

    def add_embeddings(
        self,
        embeddings: np.ndarray,
        metadata_list: List[Dict[str, Any]],
    ) -> None:
        """Add dense vectors, metadata records, and rebuild aligned BM25 lexical index."""
        if embeddings.shape[0] != len(metadata_list):
            raise ValueError(
                f"Embedding count ({embeddings.shape[0]}) does not match "
                f"metadata count ({len(metadata_list)})."
            )

        if embeddings.shape[1] != self.dimension:
            raise ValueError(
                f"Embedding dimension ({embeddings.shape[1]}) does not match "
                f"index dimension ({self.dimension})."
            )

        vectors = embeddings.astype(np.float32)
        self.index.add(vectors)
        self.chunks_metadata.extend(metadata_list)
        self.bm25 = BM25Index.from_passages(
            [str(m.get("text", "")) for m in self.chunks_metadata]
        )
        logger.info(
            f"Added {len(metadata_list)} vectors + BM25 docs to hybrid store "
            f"(total={self.index.ntotal})."
        )

    def _dense_search_subset(
        self,
        query_vector: np.ndarray,
        top_k: int,
        allowed_indices: Optional[List[int]],
    ) -> List[Tuple[int, float]]:
        """Execute FAISS IndexFlatIP search strictly inside allowed_indices."""
        if self.index.ntotal == 0 or top_k <= 0:
            return []

        if query_vector.ndim == 1:
            q_vec = query_vector.reshape(1, -1).astype(np.float32)
        else:
            q_vec = query_vector.astype(np.float32)

        if allowed_indices is not None:
            valid_ids = [idx for idx in allowed_indices if 0 <= idx < self.index.ntotal]
            if not valid_ids:
                return []
            sel = faiss.IDSelectorArray(np.asarray(valid_ids, dtype=np.int64))
            params = faiss.SearchParameters(sel=sel)
            actual_k = min(top_k, len(valid_ids))
            distances, indices = self.index.search(q_vec, actual_k, params=params)
        else:
            actual_k = min(top_k, self.index.ntotal)
            distances, indices = self.index.search(q_vec, actual_k)

        out: List[Tuple[int, float]] = []
        for dist, idx in zip(distances[0], indices[0]):
            if int(idx) == -1:
                continue
            out.append((int(idx), float(dist)))
        return out

    def search(
        self,
        query_vector: np.ndarray,
        top_k: int = 5,
        allowed_indices: Optional[List[int]] = None,
    ) -> List[Tuple[Dict[str, Any], float]]:
        """Dense cosine search with optional hard pre-filtering via FAISS IDSelector."""
        if self.index.ntotal == 0:
            logger.warning("Search attempted on an empty FAISS index.")
            return []
        if allowed_indices is not None and len(allowed_indices) == 0:
            return []

        hits = self._dense_search_subset(
            query_vector=query_vector,
            top_k=top_k,
            allowed_indices=allowed_indices,
        )
        return [(self.chunks_metadata[idx], score) for idx, score in hits]

    def hybrid_search(
        self,
        query_vector: np.ndarray,
        query_text: str,
        top_k: int = 5,
        allowed_indices: Optional[List[int]] = None,
        rrf_k: int = config.RRF_K,
        dense_weight: float = 1.0,
        bm25_weight: float = 1.0,
    ) -> List[Tuple[Dict[str, Any], float, float, float]]:
        """Hybrid dense + BM25 search fused by Reciprocal Rank Fusion AFTER pre-filtering.

        Returns:
            List of `(metadata_dict, dense_similarity, rrf_score, bm25_score)` tuples.
        """
        if self.index.ntotal == 0 or top_k <= 0:
            return []

        if allowed_indices is not None:
            valid_ids = [idx for idx in allowed_indices if 0 <= idx < self.index.ntotal]
            if not valid_ids:
                return []
        else:
            valid_ids = list(range(self.index.ntotal))

        # 1. Dense ranking strictly inside pre-filtered candidates
        dense_hits = self._dense_search_subset(
            query_vector=query_vector,
            top_k=len(valid_ids),
            allowed_indices=valid_ids,
        )
        dense_score_map: Dict[int, float] = {}
        dense_rank_map: Dict[int, int] = {}
        for rank_idx, (doc_idx, score) in enumerate(dense_hits, start=1):
            dense_score_map[doc_idx] = score
            dense_rank_map[doc_idx] = rank_idx

        # 2. BM25 lexical ranking strictly inside pre-filtered candidates
        if self.bm25 is None:
            self.bm25 = BM25Index.from_passages(
                [str(m.get("text", "")) for m in self.chunks_metadata]
            )
        bm25_hits = self.bm25.score_indices(query_text, allowed_indices=valid_ids)
        bm25_score_map: Dict[int, float] = {}
        bm25_rank_map: Dict[int, int] = {}
        pos_rank = 1
        for doc_idx, b_score in bm25_hits:
            bm25_score_map[doc_idx] = b_score
            if b_score > 0.0:
                bm25_rank_map[doc_idx] = pos_rank
                pos_rank += 1

        # 3. Calibrated Reciprocal Rank Fusion + normalized score + BM25F header alignment
        max_bm25 = max(bm25_score_map.values(), default=0.0)
        d_vals = list(dense_score_map.values())
        min_dense = min(d_vals, default=0.0)
        max_dense = max(d_vals, default=0.0)

        header_stopwords = {
            "what", "are", "how", "why", "when", "where", "which", "who", "for", "and",
            "the", "in", "of", "on", "to", "with", "is", "by", "or", "from", "into",
            "during", "kp", "khyber", "pakhtunkhwa", "disease", "control", "management",
            "advisory", "plant", "plants", "leaf", "leaves", "crop", "crops",
            "apple", "maize", "corn", "potato", "wheat", "sugarcane", "tobacco",
            "tomato", "onion", "citrus", "peach", "plum", "general",
        }
        q_content_tokens = {
            tok
            for tok in tokenize_agricultural_text(query_text)
            if len(tok) >= 3 and tok not in header_stopwords and tok.isascii()
        }

        fused: List[Tuple[int, float, float, float]] = []
        for doc_idx in valid_ids:
            d_score = dense_score_map.get(doc_idx, 0.0)
            b_score = bm25_score_map.get(doc_idx, 0.0)
            r_d = dense_rank_map.get(doc_idx)
            r_b = bm25_rank_map.get(doc_idx)

            rrf_base = 0.0
            if r_d is not None:
                rrf_base += dense_weight / (rrf_k + r_d)
            if r_b is not None:
                rrf_base += bm25_weight / (rrf_k + r_b)

            norm_d = (
                (d_score - min_dense) / (max_dense - min_dense)
                if max_dense > min_dense
                else (1.0 if d_score > 0 else 0.0)
            )
            norm_b = (b_score / max_bm25) if max_bm25 > 0.0 else 0.0

            header_ratio = 0.0
            if q_content_tokens:
                meta = self.chunks_metadata[doc_idx]
                header_str = (
                    f"{meta.get('disease', '')} {meta.get('title', '')} {meta.get('section_title', '')}"
                )
                header_tokens = set(tokenize_agricultural_text(header_str)) - header_stopwords
                if header_tokens:
                    overlap_cnt = len(q_content_tokens & header_tokens)
                    header_ratio = min(1.0, overlap_cnt / len(q_content_tokens))

            rrf_val = rrf_base + 0.012 * (0.35 * norm_d + 0.65 * norm_b) + 0.015 * header_ratio
            fused.append((doc_idx, d_score, float(rrf_val), b_score))

        fused.sort(key=lambda item: (item[2], item[3], item[1]), reverse=True)
        return [
            (self.chunks_metadata[idx], d_score, rrf_val, b_score)
            for idx, d_score, rrf_val, b_score in fused[:top_k]
        ]

    def save(
        self,
        index_file: Optional[Path] = None,
        metadata_file: Optional[Path] = None,
    ) -> None:
        """Serialize FAISS index binary, chunk metadata, BM25 index, and manifest JSON."""
        idx_path = index_file or (config.KB_VECTOR_STORE_DIR / "faiss_index.bin")
        meta_path = metadata_file or (config.KB_VECTOR_STORE_DIR / "chunks_metadata.json")
        store_dir = idx_path.parent
        bm25_path = store_dir / "bm25_index.json"
        manifest_path = store_dir / "index_manifest.json"

        store_dir.mkdir(parents=True, exist_ok=True)
        meta_path.parent.mkdir(parents=True, exist_ok=True)

        faiss.write_index(self.index, str(idx_path))
        with open(meta_path, "w", encoding="utf-8") as f:
            json.dump(self.chunks_metadata, f, indent=2, ensure_ascii=False)

        if self.bm25 is None and self.chunks_metadata:
            self.bm25 = BM25Index.from_passages(
                [str(m.get("text", "")) for m in self.chunks_metadata]
            )
        if self.bm25 is not None:
            self.bm25.save(bm25_path)

        manifest = {
            "dimension": self.dimension,
            "total_chunks": self.index.ntotal,
            "embedding_model_name": self.embedding_model_name,
            "bm25_index": bm25_path.name,
        }
        with open(manifest_path, "w", encoding="utf-8") as f:
            json.dump(manifest, f, indent=2)

        logger.info(
            f"Saved hybrid vector store ({self.index.ntotal} chunks, model={self.embedding_model_name}) to {store_dir}"
        )

    @classmethod
    def load(
        cls,
        index_file: Optional[Path] = None,
        metadata_file: Optional[Path] = None,
    ) -> "FAISSVectorStore":
        """Load persistent FAISS index, chunk metadata, BM25 index, and manifest."""
        idx_path = index_file or (config.KB_VECTOR_STORE_DIR / "faiss_index.bin")
        meta_path = metadata_file or (config.KB_VECTOR_STORE_DIR / "chunks_metadata.json")
        store_dir = idx_path.parent
        bm25_path = store_dir / "bm25_index.json"
        manifest_path = store_dir / "index_manifest.json"

        if not idx_path.exists():
            raise FileNotFoundError(f"FAISS index not found at: {idx_path}")
        if not meta_path.exists():
            raise FileNotFoundError(f"Chunks metadata not found at: {meta_path}")

        index = faiss.read_index(str(idx_path))
        with open(meta_path, "r", encoding="utf-8") as f:
            metadata = json.load(f)

        model_name = getattr(config, "FALLBACK_EMBEDDING_MODEL_NAME", "sentence-transformers/all-MiniLM-L6-v2")
        if manifest_path.exists():
            try:
                manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
                model_name = str(manifest.get("embedding_model_name", model_name))
            except Exception as e:
                logger.warning(f"Could not read index_manifest.json ({e}); using fallback model metadata.")

        store = cls(dimension=index.d, embedding_model_name=model_name)
        store.index = index
        store.chunks_metadata = metadata

        if bm25_path.exists():
            store.bm25 = BM25Index.load(bm25_path)
        elif metadata:
            store.bm25 = BM25Index.from_passages(
                [str(m.get("text", "")) for m in metadata]
            )

        logger.info(
            f"Loaded hybrid vector store ({store.index.ntotal} FAISS vectors, "
            f"BM25={store.bm25 is not None}, index_model={store.embedding_model_name})."
        )
        return store
