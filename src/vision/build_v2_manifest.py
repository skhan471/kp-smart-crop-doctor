"""Build portable combined PlantVillage + Curated PlantDoc v2 training and validation manifests.

Combines:
1. Existing leak-free PlantVillage `data/splits/train.csv` and `val.csv` across all 11 classes
   (preserving Apple___Black_rot, Corn_(maize)___healthy, and Potato___healthy).
2. Curated `data/splits/plantdoc_train_curated.csv` partitioned 85/15 stratified by class.

Verifies zero overlap against `data/splits/test.csv` and `data/external_plantdoc/test/`.
"""

import argparse
from collections import defaultdict
import json
from pathlib import Path
import random
import sys
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src import config
from src.vision.crop_triage import extract_crop_from_class_label

DEFAULT_PLANTDOC_WEIGHT = 3.0


def _norm_rel_path(row: Dict[str, Any]) -> str:
    rel = row.get("relative_path")
    if rel is not None and str(rel).strip() and str(rel).strip().lower() != "nan":
        return str(rel).replace("\\", "/").strip()
    fp = str(row.get("file_path", "")).replace("\\", "/").strip()
    # Strip leading local workspace prefix if file_path contains /data/raw/ or /data/external_plantdoc/
    for marker in ("data/raw/", "data/external_plantdoc/"):
        idx = fp.find(marker)
        if idx != -1:
            return fp[idx:]
    return fp


def _stratified_85_15_split(
    pd_df: pd.DataFrame,
    train_ratio: float = 0.85,
    random_seed: int = 42,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Stratified 85/15 train/val split of already-deduplicated PlantDoc curated images."""
    rng = random.Random(random_seed)
    by_class: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for _, row in pd_df.iterrows():
        by_class[str(row["class_name"])].append(dict(row))

    train_rows: List[Dict[str, Any]] = []
    val_rows: List[Dict[str, Any]] = []

    for cls_name in sorted(by_class.keys()):
        items = list(by_class[cls_name])
        rng.shuffle(items)
        n_total = len(items)
        if n_total == 1:
            train_rows.extend(items)
            continue
        n_val = max(1, int(round(n_total * (1.0 - train_ratio))))
        if n_val >= n_total:
            n_val = max(1, n_total - 1)
        val_rows.extend(items[:n_val])
        train_rows.extend(items[n_val:])

    return train_rows, val_rows


def build_combined_v2_manifests(
    pv_train_csv: Path = config.SPLITS_DATA_DIR / "train.csv",
    pv_val_csv: Path = config.SPLITS_DATA_DIR / "val.csv",
    pv_test_csv: Path = config.SPLITS_DATA_DIR / "test.csv",
    plantdoc_curated_csv: Path = config.SPLITS_DATA_DIR / "plantdoc_train_curated.csv",
    out_train_csv: Path = config.SPLITS_DATA_DIR / "v2_combined_train.csv",
    out_val_csv: Path = config.SPLITS_DATA_DIR / "v2_combined_val.csv",
    plantdoc_weight: float = DEFAULT_PLANTDOC_WEIGHT,
    plantdoc_train_ratio: float = 0.85,
    random_seed: int = 42,
) -> Dict[str, Any]:
    """Build combined portable CSVs and verify zero contamination against test sets."""
    pv_train = pd.read_csv(pv_train_csv)
    pv_val = pd.read_csv(pv_val_csv)
    pv_test = pd.read_csv(pv_test_csv) if pv_test_csv.exists() else pd.DataFrame()
    pd_curated = pd.read_csv(plantdoc_curated_csv)

    pd_train_raw, pd_val_raw = _stratified_85_15_split(
        pd_curated,
        train_ratio=plantdoc_train_ratio,
        random_seed=random_seed,
    )

    def _format_pv_df(df: pd.DataFrame, split_label: str) -> List[Dict[str, Any]]:
        out: List[Dict[str, Any]] = []
        for _, r in df.iterrows():
            d = dict(r)
            cls_name = str(d["class_name"])
            rel = _norm_rel_path(d)
            out.append(
                {
                    "relative_path": rel,
                    "filename": str(d.get("filename") or Path(rel).name),
                    "class_name": cls_name,
                    "crop": extract_crop_from_class_label(cls_name),
                    "domain_source": "plantvillage",
                    "sample_weight": 1.0,
                    "group_id": str(d.get("leaf_id") or Path(rel).stem),
                    "sha256": str(d.get("sha256", "")),
                    "split": split_label,
                }
            )
        return out

    def _format_pd_rows(rows: List[Dict[str, Any]], split_label: str) -> List[Dict[str, Any]]:
        out: List[Dict[str, Any]] = []
        for r in rows:
            cls_name = str(r["class_name"])
            rel = _norm_rel_path(r)
            out.append(
                {
                    "relative_path": rel,
                    "filename": str(r.get("filename") or Path(rel).name),
                    "class_name": cls_name,
                    "crop": extract_crop_from_class_label(cls_name),
                    "domain_source": "plantdoc",
                    "sample_weight": float(plantdoc_weight),
                    "group_id": f"pd_{r.get('sha256', Path(rel).stem)[:16]}",
                    "sha256": str(r.get("sha256", "")),
                    "split": split_label,
                }
            )
        return out

    combined_train_rows = _format_pv_df(pv_train, "train") + _format_pd_rows(pd_train_raw, "train")
    combined_val_rows = _format_pv_df(pv_val, "val") + _format_pd_rows(pd_val_raw, "val")

    # Safety assertions: zero PlantVillage test leakage and zero train<->val overlap
    train_paths = {r["relative_path"] for r in combined_train_rows}
    val_paths = {r["relative_path"] for r in combined_val_rows}
    assert train_paths.isdisjoint(val_paths), "Overlap detected between combined train and val paths!"
    assert not any("external_plantdoc/test/" in p for p in (train_paths | val_paths)), (
        "PlantDoc test/ path leaked into v2 combined train/val!"
    )

    if not pv_test.empty:
        pv_test_paths = {_norm_rel_path(dict(r)) for _, r in pv_test.iterrows()}
        pv_test_leaves = {str(r.get("leaf_id", "")) for _, r in pv_test.iterrows() if pd.notna(r.get("leaf_id"))}
        assert train_paths.isdisjoint(pv_test_paths), "PlantVillage test path leaked into v2 train!"
        assert val_paths.isdisjoint(pv_test_paths), "PlantVillage test path leaked into v2 val!"
        pv_train_leaves = {r["group_id"] for r in combined_train_rows if r["domain_source"] == "plantvillage"}
        pv_val_leaves = {r["group_id"] for r in combined_val_rows if r["domain_source"] == "plantvillage"}
        assert pv_train_leaves.isdisjoint(pv_test_leaves), "PlantVillage test leaf_id leaked into train!"
        assert pv_val_leaves.isdisjoint(pv_test_leaves), "PlantVillage test leaf_id leaked into val!"

    out_train_csv.parent.mkdir(parents=True, exist_ok=True)
    df_tr = pd.DataFrame(combined_train_rows)
    df_va = pd.DataFrame(combined_val_rows)
    df_tr.to_csv(out_train_csv, index=False)
    df_va.to_csv(out_val_csv, index=False)

    return {
        "out_train_csv": str(out_train_csv),
        "out_val_csv": str(out_val_csv),
        "train_total": len(df_tr),
        "val_total": len(df_va),
        "train_domain_counts": df_tr["domain_source"].value_counts().to_dict(),
        "val_domain_counts": df_va["domain_source"].value_counts().to_dict(),
        "train_classes": sorted(df_tr["class_name"].unique().tolist()),
        "val_classes": sorted(df_va["class_name"].unique().tolist()),
        "plantdoc_weight": plantdoc_weight,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Build combined v2 train/val manifests.")
    parser.add_argument("--plantdoc-curated-csv", type=Path, default=config.SPLITS_DATA_DIR / "plantdoc_train_curated.csv")
    parser.add_argument("--out-train-csv", type=Path, default=config.SPLITS_DATA_DIR / "v2_combined_train.csv")
    parser.add_argument("--out-val-csv", type=Path, default=config.SPLITS_DATA_DIR / "v2_combined_val.csv")
    parser.add_argument("--plantdoc-weight", type=float, default=DEFAULT_PLANTDOC_WEIGHT)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    summary = build_combined_v2_manifests(
        plantdoc_curated_csv=args.plantdoc_curated_csv,
        out_train_csv=args.out_train_csv,
        out_val_csv=args.out_val_csv,
        plantdoc_weight=args.plantdoc_weight,
        random_seed=args.seed,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
