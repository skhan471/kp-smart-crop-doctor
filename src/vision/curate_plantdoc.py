"""Leak-free PlantDoc-Dataset training curation and dHash deduplication pipeline.

Audits the 8 overlapping PlantDoc `train/` folders against strict criteria:
1. Corrupt/unreadable image exclusion.
2. Filename-contradicting biological/crop label exclusion (e.g., GLS/SCLB inside NLB,
   Southern/Stripe rust inside Corn rust, Phytophthora/Tomato inside Potato Early Blight).
3. Quality-gate exclusion (< 128px thumbnails, severe blur, underexposure, severe
   overexposed white-background studio cutouts via `src/vision/quality_gate.py`).
4. Cross-split dHash near-duplicate removal (Hamming distance <= 6 against ALL images in
   `data/external_plantdoc/test/`, guaranteeing zero train-to-test leakage) plus intra-train
   near-duplicate deduplication (Hamming distance <= 6).

Outputs:
- `data/splits/plantdoc_train_curated.csv` (portable relative paths)
- `docs/PLANTDOC_CURATION_AUDIT.md` (before/after table & complete exclusion log)
"""

import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import sys
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from evaluation.plantdoc_baseline import PLANTDOC_TO_TARGET_CLASS
from src import config
from src.data.profiling import compute_dhash, compute_file_hash
from src.vision.crop_triage import extract_crop_from_class_label
from src.vision.preprocessing import coerce_rgb_pil
from src.vision.quality_gate import assess_image_quality

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
DEFAULT_DHASH_MAX_HAMMING = 6

_FILENAME_CONTRADICTIONS: Dict[str, Tuple[str, ...]] = {
    "Apple Scab Leaf": (
        "rust",
        "cedar",
        "black_rot",
        "black-rot",
        "frogeye",
        "tomato",
        "potato",
        "corn",
        "wallpaper",
    ),
    "Apple rust leaf": (
        "scab",
        "venturia",
        "black_rot",
        "black-rot",
        "frogeye",
        "tomato",
        "potato",
        "corn",
        "wallpaper",
    ),
    "Apple leaf": (
        "scab",
        "rust",
        "black_rot",
        "black-rot",
        "frogeye",
        "blight",
        "diseas",
        "lesion",
        "wallpaper",
        "tomato",
        "potato",
    ),
    "Corn Gray leaf spot": (
        "northern",
        "nclb",
        "nlb",
        "turcicum",
        "exserohilum",
        "southern",
        "sclb",
        "maydis",
        "rust",
        "puccinia",
        "common",
        "stripe",
        "polysora",
        "streak",
        "wallpaper",
    ),
    "Corn leaf blight": (
        "gray",
        "grey",
        "gls",
        "cercospora",
        "sclb",
        "southern",
        "maydis",
        "rust",
        "puccinia",
        "stripe",
        "polysora",
        "streak",
        "wallpaper",
    ),
    "Corn rust leaf": (
        "southern",
        "southrust",
        "srust",
        "polysora",
        "stripe",
        "striprust",
        "gray",
        "grey",
        "gls",
        "blight",
        "nlb",
        "nclb",
        "sclb",
        "streak",
        "wallpaper",
    ),
    "Potato leaf early blight": (
        "phytophthora",
        "late",
        "tomato",
        "septoria",
        "rust",
        "wallpaper",
    ),
    "Potato leaf late blight": (
        "early",
        "alternaria",
        "tomato",
        "septoria",
        "rust",
        "wallpaper",
    ),
}


def dhash_hamming_distance(hex_a: str, hex_b: str) -> int:
    """Compute bitwise Hamming distance between two 64-bit hex dHash strings."""
    return (int(hex_a, 16) ^ int(hex_b, 16)).bit_count()


def check_filename_contradiction(
    plantdoc_folder: str,
    orig_filename: str,
    current_filename: str = "",
) -> Optional[str]:
    """Return matching contradiction keyword if filename contradicts target folder label."""
    rules = _FILENAME_CONTRADICTIONS.get(plantdoc_folder, ())
    combined = f"{orig_filename} {current_filename}".lower()
    for kw in rules:
        if kw in combined:
            return kw
    return None


def _compute_dir_dhashes(root_dir: Path) -> List[Tuple[int, str]]:
    """Compute (int_dhash, relative_label) for every readable image under `root_dir`."""
    results: List[Tuple[int, str]] = []
    if not root_dir.exists():
        return results
    for folder in sorted(root_dir.iterdir()):
        if not folder.is_dir():
            continue
        for fpath in sorted(folder.iterdir()):
            if not fpath.is_file() or fpath.suffix.lower() not in IMAGE_EXTENSIONS:
                continue
            try:
                with Image.open(fpath) as im:
                    im.verify()
                pil_rgb = coerce_rgb_pil(fpath)
                d_hex = compute_dhash(pil_rgb)
                results.append((int(d_hex, 16), f"{folder.name}/{fpath.name}"))
            except Exception:
                continue
    return results


def _to_portable_relative_path(path: Path, project_root: Path = config.PROJECT_ROOT) -> str:
    try:
        return path.resolve().relative_to(project_root.resolve()).as_posix()
    except ValueError:
        return path.as_posix()


def curate_plantdoc_dataset(
    plantdoc_root: Path = config.DATA_DIR / "external_plantdoc",
    output_csv: Path = config.SPLITS_DATA_DIR / "plantdoc_train_curated.csv",
    audit_md: Path = config.PROJECT_ROOT / "docs" / "PLANTDOC_CURATION_AUDIT.md",
    dhash_max_hamming: int = DEFAULT_DHASH_MAX_HAMMING,
    project_root: Path = config.PROJECT_ROOT,
) -> Dict[str, Any]:
    """Filter overlapping PlantDoc `train/` folders and write curated CSV + Markdown audit."""
    train_dir = Path(plantdoc_root) / "train"
    test_dir = Path(plantdoc_root) / "test"
    if not train_dir.exists():
        raise FileNotFoundError(f"PlantDoc train directory not found: {train_dir}")

    source_manifest: Dict[str, Dict[str, str]] = {}
    manifest_file = Path(plantdoc_root) / "train_source_manifest.json"
    if manifest_file.exists():
        source_manifest = json.loads(manifest_file.read_text(encoding="utf-8"))

    # Precompute test dHashes across ALL PlantDoc test folders for zero leakage
    test_hashes = _compute_dir_dhashes(test_dir)
    accepted_train_hashes: List[Tuple[int, str]] = []
    seen_sha256: set[str] = set()

    kept_rows: List[Dict[str, Any]] = []
    excluded_rows: List[Dict[str, Any]] = []
    per_folder_counts: Dict[str, Dict[str, int]] = {}
    reason_totals: Counter[str] = Counter()

    for pd_folder, target_class in sorted(PLANTDOC_TO_TARGET_CLASS.items()):
        folder_dir = train_dir / pd_folder
        stats = {
            "raw_count": 0,
            "kept_count": 0,
            "excluded_count": 0,
            "excluded_corrupt": 0,
            "excluded_contradiction": 0,
            "excluded_quality": 0,
            "excluded_test_dhash_leak": 0,
            "excluded_intra_train_dup": 0,
        }
        if not folder_dir.exists():
            per_folder_counts[pd_folder] = stats
            continue

        crop_name = extract_crop_from_class_label(target_class)
        files = sorted(f for f in folder_dir.iterdir() if f.is_file())
        stats["raw_count"] = len(files)

        for img_path in files:
            rel_key = f"train/{pd_folder}/{img_path.name}"
            meta_info = source_manifest.get(rel_key, {})
            orig_git_path = meta_info.get("orig_git_path", rel_key)
            orig_name = Path(orig_git_path).name

            def _record_exclude(category_key: str, detail: str) -> None:
                stats["excluded_count"] += 1
                stats[category_key] += 1
                reason_totals[category_key] += 1
                excluded_rows.append(
                    {
                        "plantdoc_folder": pd_folder,
                        "target_class": target_class,
                        "filename": img_path.name,
                        "orig_name": orig_name,
                        "reason_category": category_key,
                        "reason_detail": detail,
                    }
                )

            # 1. Corrupt / unreadable check
            try:
                with Image.open(img_path) as probe_im:
                    probe_im.verify()
                pil_rgb = coerce_rgb_pil(img_path)
            except Exception as err:
                _record_exclude("excluded_corrupt", f"Unreadable/corrupt image ({err})")
                continue

            # 2. Filename label contradiction check (using full orig_name + current filename)
            contradiction = check_filename_contradiction(
                plantdoc_folder=pd_folder,
                orig_filename=orig_name,
                current_filename=img_path.name,
            )
            if contradiction is not None:
                _record_exclude(
                    "excluded_contradiction",
                    f"Filename contains contradicting token '{contradiction}'",
                )
                continue

            # 3. Quality gate check (<128px, blurry, dark, severe white-background overexposure)
            q_res = assess_image_quality(pil_rgb)
            if not q_res.passed:
                _record_exclude(
                    "excluded_quality",
                    f"quality_gate={','.join(q_res.reasons)} (size={int(q_res.metrics['width'])}x{int(q_res.metrics['height'])}, bright={q_res.metrics['mean_brightness']})",
                )
                continue

            # 4. Exact SHA-256 + cross-split test/ dHash deduplication (Hamming <= 6)
            sha256_hex = compute_file_hash(img_path, "sha256")
            dhash_hex = compute_dhash(pil_rgb)
            dhash_int = int(dhash_hex, 16)

            test_leak_match: Optional[Tuple[int, str]] = None
            for test_int, test_name in test_hashes:
                dist = (dhash_int ^ test_int).bit_count()
                if dist <= dhash_max_hamming:
                    test_leak_match = (dist, test_name)
                    break

            if test_leak_match is not None:
                _record_exclude(
                    "excluded_test_dhash_leak",
                    f"Near-duplicate of test image '{test_leak_match[1]}' (dHash Hamming={test_leak_match[0]})",
                )
                continue

            # 5. Intra-train exact/near-duplicate deduplication
            if sha256_hex in seen_sha256:
                _record_exclude("excluded_intra_train_dup", f"Exact SHA-256 duplicate ({sha256_hex[:12]})")
                continue

            train_dup_match: Optional[Tuple[int, str]] = None
            for tr_int, tr_name in accepted_train_hashes:
                dist = (dhash_int ^ tr_int).bit_count()
                if dist <= dhash_max_hamming:
                    train_dup_match = (dist, tr_name)
                    break

            if train_dup_match is not None:
                _record_exclude(
                    "excluded_intra_train_dup",
                    f"Intra-train near-duplicate of '{train_dup_match[1]}' (dHash Hamming={train_dup_match[0]})",
                )
                continue

            # Accepted clean curated PlantDoc training image
            seen_sha256.add(sha256_hex)
            accepted_train_hashes.append((dhash_int, rel_key))
            stats["kept_count"] += 1
            kept_rows.append(
                {
                    "relative_path": _to_portable_relative_path(img_path, project_root),
                    "filename": img_path.name,
                    "class_name": target_class,
                    "crop": crop_name,
                    "domain_source": "plantdoc",
                    "plantdoc_folder": pd_folder,
                    "orig_git_path": orig_git_path,
                    "dhash": dhash_hex,
                    "sha256": sha256_hex,
                    "width": pil_rgb.width,
                    "height": pil_rgb.height,
                }
            )

        per_folder_counts[pd_folder] = stats

    output_csv.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(kept_rows).to_csv(output_csv, index=False)

    summary = {
        "plantdoc_root": str(plantdoc_root),
        "output_csv": str(output_csv),
        "test_dhash_reference_count": len(test_hashes),
        "dhash_max_hamming": dhash_max_hamming,
        "total_raw_overlapping_train": sum(s["raw_count"] for s in per_folder_counts.values()),
        "total_kept_curated": len(kept_rows),
        "total_excluded": len(excluded_rows),
        "reason_totals": dict(reason_totals),
        "per_folder_counts": per_folder_counts,
        "excluded_records": excluded_rows,
    }
    _write_curation_audit_md(summary, audit_md)
    return summary


def _write_curation_audit_md(summary: Dict[str, Any], audit_md: Path) -> None:
    lines = [
        "# PlantDoc-Dataset Training Curation & Leakage Audit",
        "",
        f"- **Curated Output Manifest:** `{summary['output_csv']}`",
        f"- **Held-Out `PlantDoc test/` Reference Pool Hashed:** `{summary['test_dhash_reference_count']}` images (`data/external_plantdoc/test/` kept 100% untouched)",
        f"- **dHash Leakage / Deduplication Cutoff:** Hamming distance `<= {summary['dhash_max_hamming']}`",
        f"- **Total Overlapping Raw `train/` Images:** `{summary['total_raw_overlapping_train']}`",
        f"- **Total Curated Kept:** **`{summary['total_kept_curated']}`**",
        f"- **Total Excluded:** **`{summary['total_excluded']}`**",
        "",
        "## Per-Class Before vs. After Curation Counts",
        "",
        "| PlantDoc Folder | Mapped Target Class | Raw | Kept | Excluded | Contradiction | Quality | Cross-Split `test/` dHash | Intra-Train Dup | Corrupt |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for folder, s in summary["per_folder_counts"].items():
        target = PLANTDOC_TO_TARGET_CLASS.get(folder, "")
        lines.append(
            f"| `{folder}` | `{target}` | {s['raw_count']} | **{s['kept_count']}** | {s['excluded_count']} | "
            f"{s['excluded_contradiction']} | {s['excluded_quality']} | "
            f"{s['excluded_test_dhash_leak']} | {s['excluded_intra_train_dup']} | {s['excluded_corrupt']} |"
        )

    lines.extend(
        [
            "",
            "## Complete Excluded Image Audit Log",
            "",
            "| Folder | Current Filename | Upstream Original Name | Category | Reason |",
            "|---|---|---|---|---|",
        ]
    )
    for ex in summary["excluded_records"]:
        orig_clean = str(ex["orig_name"]).replace("|", "_")
        det_clean = str(ex["reason_detail"]).replace("|", "/")
        lines.append(
            f"| `{ex['plantdoc_folder']}` | `{ex['filename']}` | `{orig_clean}` | `{ex['reason_category']}` | {det_clean} |"
        )

    audit_md.parent.mkdir(parents=True, exist_ok=True)
    audit_md.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Curate leak-free PlantDoc training manifest.")
    parser.add_argument("--plantdoc-dir", type=Path, default=config.DATA_DIR / "external_plantdoc")
    parser.add_argument("--output-csv", type=Path, default=config.SPLITS_DATA_DIR / "plantdoc_train_curated.csv")
    parser.add_argument("--audit-md", type=Path, default=config.PROJECT_ROOT / "docs" / "PLANTDOC_CURATION_AUDIT.md")
    parser.add_argument("--dhash-cutoff", type=int, default=DEFAULT_DHASH_MAX_HAMMING)
    args = parser.parse_args()

    res = curate_plantdoc_dataset(
        plantdoc_root=args.plantdoc_dir,
        output_csv=args.output_csv,
        audit_md=args.audit_md,
        dhash_max_hamming=args.dhash_cutoff,
    )
    print(
        json.dumps(
            {
                "total_raw_overlapping_train": res["total_raw_overlapping_train"],
                "total_kept_curated": res["total_kept_curated"],
                "total_excluded": res["total_excluded"],
                "reason_totals": res["reason_totals"],
                "per_folder_counts": res["per_folder_counts"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
