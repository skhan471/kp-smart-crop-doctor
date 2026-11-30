"""Lightweight pure-Python BM25Okapi lexical index with JSON persistence.

Supports English, Roman Urdu, Urdu script, Pashto, and hyphenated/alphanumeric
agronomic tokens (e.g. cultivar names and FRAC codes) without native build deps.
"""

import json
import math
import re
from collections import Counter
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple


_TOKEN_RE = re.compile(r"[a-zA-Z0-9\u0600-\u06FF]+(?:[-_/][a-zA-Z0-9\u0600-\u06FF]+)*")


def tokenize_agricultural_text(text: str) -> List[str]:
    """Tokenize multilingual text preserving both compound codes and split parts."""
    if not text:
        return []
    tokens: List[str] = []
    for raw_tok in _TOKEN_RE.findall(text.lower()):
        tokens.append(raw_tok)
        if any(sep in raw_tok for sep in ("-", "_", "/")):
            sub_parts = [p for p in re.split(r"[-_/]+", raw_tok) if len(p) >= 2]
            tokens.extend(sub_parts)
    return tokens


class BM25Index:
    """Persistent BM25Okapi lexical scorer supporting candidate subset pre-filtering."""

    def __init__(
        self,
        k1: float = 1.5,
        b: float = 0.75,
    ):
        self.k1 = float(k1)
        self.b = float(b)
        self.num_docs: int = 0
        self.avgdl: float = 0.0
        self.idf: Dict[str, float] = {}
        self.doc_len: List[int] = []
        self.doc_tf: List[Dict[str, int]] = []

    @classmethod
    def from_passages(
        cls,
        passages: List[str],
        k1: float = 1.5,
        b: float = 0.75,
    ) -> "BM25Index":
        """Build BM25Okapi statistics over ordered passage strings."""
        obj = cls(k1=k1, b=b)
        obj.num_docs = len(passages)
        if obj.num_docs == 0:
            return obj

        doc_freqs: Counter[str] = Counter()
        total_len = 0

        for text in passages:
            toks = tokenize_agricultural_text(text)
            tf = dict(Counter(toks))
            dlen = len(toks)
            obj.doc_tf.append(tf)
            obj.doc_len.append(dlen)
            total_len += dlen
            for term in tf.keys():
                doc_freqs[term] += 1

        obj.avgdl = (total_len / obj.num_docs) if obj.num_docs > 0 else 0.0
        for term, df in doc_freqs.items():
            # Robertson-Sparck Jones smoothed IDF guaranteeing non-negative weights
            obj.idf[term] = math.log((obj.num_docs - df + 0.5) / (df + 0.5) + 1.0)
        return obj

    def score_indices(
        self,
        query: str,
        allowed_indices: Optional[Iterable[int]] = None,
    ) -> List[Tuple[int, float]]:
        """Score ONLY documents inside `allowed_indices`, returning sorted (idx, score) pairs."""
        if self.num_docs == 0:
            return []

        q_tokens = tokenize_agricultural_text(query)
        if not q_tokens:
            return []

        candidate_ids = (
            list(range(self.num_docs))
            if allowed_indices is None
            else [idx for idx in allowed_indices if 0 <= idx < self.num_docs]
        )
        if not candidate_ids:
            return []

        avgdl = self.avgdl if self.avgdl > 0 else 1.0
        scored: List[Tuple[int, float]] = []

        # Deduplicate query tokens while respecting multiple occurrences via weight
        q_counts = Counter(q_tokens)
        for idx in candidate_ids:
            tf_map = self.doc_tf[idx]
            dlen = self.doc_len[idx]
            norm_denom_base = self.k1 * (1.0 - self.b + self.b * (dlen / avgdl))
            doc_score = 0.0
            for term, q_wt in q_counts.items():
                tf = tf_map.get(term, 0)
                if tf == 0:
                    continue
                idf_val = self.idf.get(term, 0.0)
                if idf_val <= 0.0:
                    continue
                numer = tf * (self.k1 + 1.0)
                denom = tf + norm_denom_base
                doc_score += q_wt * idf_val * (numer / denom)
            scored.append((idx, float(doc_score)))

        scored.sort(key=lambda item: item[1], reverse=True)
        return scored

    def to_dict(self) -> Dict[str, Any]:
        return {
            "k1": self.k1,
            "b": self.b,
            "num_docs": self.num_docs,
            "avgdl": self.avgdl,
            "idf": self.idf,
            "doc_len": self.doc_len,
            "doc_tf": self.doc_tf,
        }

    @classmethod
    def from_dict(cls, payload: Dict[str, Any]) -> "BM25Index":
        obj = cls(k1=float(payload.get("k1", 1.5)), b=float(payload.get("b", 0.75)))
        obj.num_docs = int(payload.get("num_docs", 0))
        obj.avgdl = float(payload.get("avgdl", 0.0))
        obj.idf = {str(k): float(v) for k, v in payload.get("idf", {}).items()}
        obj.doc_len = [int(x) for x in payload.get("doc_len", [])]
        obj.doc_tf = [{str(tk): int(tv) for tk, tv in d.items()} for d in payload.get("doc_tf", [])]
        return obj

    def save(self, file_path: Path) -> None:
        file_path.parent.mkdir(parents=True, exist_ok=True)
        with open(file_path, "w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, ensure_ascii=False)

    @classmethod
    def load(cls, file_path: Path) -> "BM25Index":
        with open(file_path, "r", encoding="utf-8") as f:
            payload = json.load(f)
        return cls.from_dict(payload)
