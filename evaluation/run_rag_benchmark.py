"""Phase 2 Bilingual Hybrid RAG Benchmark Runner (114 queries).

Evaluates:
- Precision@1, Recall@5, Mean Reciprocal Rank (MRR@5) on in-domain doc queries
- Cross-Crop Leakage Rate across all positive + leakage-trap queries
- Out-of-Scope & Unsafe Dosage Abstention Accuracy and OOD False-Accept Rate
Writes observed JSON output to evaluation/rag_benchmark_phase2_report.json.
"""

import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src import config
from src.rag.retriever import AgriculturalRetriever, normalize_crop_name


BENCHMARK_FILE = config.EVALUATION_DIR / "rag_benchmark_phase2.json"
REPORT_FILE = config.EVALUATION_DIR / "rag_benchmark_phase2_report.json"


def run_benchmark(
    benchmark_path: Path = BENCHMARK_FILE,
    report_path: Path = REPORT_FILE,
    top_k: int = 5,
) -> Dict[str, Any]:
    """Execute Phase 2 RAG benchmark against the active hybrid index and save metrics."""
    payload = json.loads(benchmark_path.read_text(encoding="utf-8"))
    cases: List[Dict[str, Any]] = payload["cases"]
    retriever = AgriculturalRetriever(min_similarity_threshold=0.45)

    p1_hits = 0
    r5_hits = 0
    rr_sum = 0.0
    doc_eval_count = 0

    crop_chunks_checked = 0
    crop_leakage_count = 0

    trap_count = 0
    trap_rejected = 0
    trap_false_accepts: List[Dict[str, Any]] = []
    retrieval_misses: List[Dict[str, Any]] = []

    category_stats: Dict[str, Dict[str, Any]] = defaultdict(lambda: {"count": 0, "passed": 0})

    for case in cases:
        cat = case["category"]
        category_stats[cat]["count"] += 1

        resp = retriever.retrieve(
            query=case["query"],
            top_k=top_k,
            filter_crop=case.get("filter_crop"),
        )

        expected_status = case["expected_status"]
        expected_crop = case.get("expected_crop")
        expected_doc = case.get("expected_doc_id")

        if expected_status == "information_unavailable":
            trap_count += 1
            if resp.status == "information_unavailable" and len(resp.chunks) == 0:
                trap_rejected += 1
                category_stats[cat]["passed"] += 1
            else:
                trap_false_accepts.append(
                    {
                        "id": case["id"],
                        "query": case["query"],
                        "returned_status": resp.status,
                        "top_chunk_doc": resp.chunks[0].doc_id if resp.chunks else None,
                    }
                )
            continue

        # Positive / crop-leakage cases expecting status == "success"
        status_ok = resp.status == "success" and len(resp.chunks) > 0
        leak_in_case = False
        if expected_crop:
            for ch in resp.chunks:
                crop_chunks_checked += 1
                if normalize_crop_name(ch.crop) != normalize_crop_name(expected_crop):
                    crop_leakage_count += 1
                    leak_in_case = True

        if expected_doc:
            doc_eval_count += 1
            doc_ids = [ch.doc_id for ch in resp.chunks]
            # Preserve rank order by unique doc_id
            unique_docs = list(dict.fromkeys(doc_ids))
            if resp.chunks and resp.chunks[0].doc_id == expected_doc:
                p1_hits += 1
            if expected_doc in unique_docs:
                r5_hits += 1
                rank = unique_docs.index(expected_doc) + 1
                rr_sum += 1.0 / rank
                if status_ok and not leak_in_case:
                    category_stats[cat]["passed"] += 1
            else:
                retrieval_misses.append(
                    {
                        "id": case["id"],
                        "query": case["query"],
                        "expected_doc": expected_doc,
                        "returned_docs": unique_docs,
                        "status": resp.status,
                    }
                )
        else:
            if status_ok and not leak_in_case:
                category_stats[cat]["passed"] += 1

    precision_at_1 = (p1_hits / doc_eval_count) if doc_eval_count else 0.0
    recall_at_5 = (r5_hits / doc_eval_count) if doc_eval_count else 0.0
    mrr = (rr_sum / doc_eval_count) if doc_eval_count else 0.0
    leakage_rate = (crop_leakage_count / crop_chunks_checked) if crop_chunks_checked else 0.0
    ood_false_accept_rate = (
        len(trap_false_accepts) / trap_count if trap_count else 0.0
    )

    report = {
        "benchmark_file": str(benchmark_path.name),
        "total_queries": len(cases),
        "positive_doc_queries": doc_eval_count,
        "abstention_trap_queries": trap_count,
        "embedding_model_active": retriever.embedder.model_name,
        "retrieval_mode": "hybrid_dense_bm25_rrf_prefiltered",
        "metrics": {
            "precision_at_1": round(precision_at_1, 4),
            "recall_at_5": round(recall_at_5, 4),
            "mrr_at_5": round(mrr, 4),
            "cross_crop_chunks_checked": crop_chunks_checked,
            "cross_crop_leakage_count": crop_leakage_count,
            "cross_crop_leakage_rate": round(leakage_rate, 6),
            "ood_true_reject_count": trap_rejected,
            "ood_false_accept_count": len(trap_false_accepts),
            "ood_false_accept_rate": round(ood_false_accept_rate, 6),
        },
        "category_breakdown": {
            k: {
                "count": v["count"],
                "passed": v["passed"],
                "pass_rate": round(v["passed"] / v["count"], 4) if v["count"] else 0.0,
            }
            for k, v in category_stats.items()
        },
        "trap_false_accepts": trap_false_accepts,
        "retrieval_misses": retrieval_misses,
    }

    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    return report


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description="Run hybrid RAG evaluation benchmark.")
    parser.add_argument("--benchmark", type=Path, default=BENCHMARK_FILE)
    parser.add_argument("--output", type=Path, default=REPORT_FILE)
    parser.add_argument("--top_k", type=int, default=5)
    args = parser.parse_args()

    report = run_benchmark(
        benchmark_path=args.benchmark,
        report_path=args.output,
        top_k=args.top_k,
    )
    m = report["metrics"]
    print(f"Total Queries:             {report['total_queries']}")
    print(f"Active Embedding Model:    {report['embedding_model_active']}")
    print(f"Precision@1 (doc queries): {m['precision_at_1']:.4f}")
    print(f"Recall@5 (doc queries):    {m['recall_at_5']:.4f}")
    print(f"MRR@5 (doc queries):       {m['mrr_at_5']:.4f}")
    print(f"Cross-Crop Leakage Rate:   {m['cross_crop_leakage_rate']:.4%} ({m['cross_crop_leakage_count']}/{m['cross_crop_chunks_checked']})")
    print(f"OOD False-Accept Rate:     {m['ood_false_accept_rate']:.4%} ({m['ood_false_accept_count']}/{report['abstention_trap_queries']})")
    if report["retrieval_misses"]:
        print("Retrieval misses:", report["retrieval_misses"][:5])
    if report["trap_false_accepts"]:
        print("Trap false accepts:", report["trap_false_accepts"][:5])


if __name__ == "__main__":
    main()
