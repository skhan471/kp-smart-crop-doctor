"""Package reproducible dataset manifests and images into a single Colab Google Drive upload bundle."""

import argparse
import json
from pathlib import Path
import sys
from typing import Any, Dict, List
import zipfile

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src import config


def collect_colab_bundle_paths(
    project_root: Path = config.PROJECT_ROOT,
    include_social_field: bool = False,
) -> Dict[str, Any]:
    """Collect exact required paths and byte sizes for Google Colab GPU v2 training & eval."""
    required_targets: List[Path] = [
        project_root / "data" / "splits" / "train.csv",
        project_root / "data" / "splits" / "val.csv",
        project_root / "data" / "splits" / "test.csv",
        project_root / "data" / "splits" / "plantdoc_train_curated.csv",
        project_root / "data" / "splits" / "v2_combined_train.csv",
        project_root / "data" / "splits" / "v2_combined_val.csv",
        project_root / "data" / "raw",
        project_root / "data" / "external_plantdoc" / "train",
        project_root / "data" / "external_plantdoc" / "test",
        project_root / "data" / "external_plantdoc" / "train_source_manifest.json",
    ]
    if include_social_field:
        required_targets.append(project_root / "social_field_images")

    files_to_pack: List[Path] = []
    missing_targets: List[str] = []
    breakdown: Dict[str, Dict[str, Any]] = {}

    for target in required_targets:
        rel_target = target.relative_to(project_root).as_posix()
        if not target.exists():
            missing_targets.append(rel_target)
            breakdown[rel_target] = {"exists": False, "file_count": 0, "size_mb": 0.0}
            continue
        if target.is_file():
            sz = target.stat().st_size
            files_to_pack.append(target)
            breakdown[rel_target] = {"exists": True, "file_count": 1, "size_mb": round(sz / (1024 * 1024), 2)}
        else:
            dir_files = sorted(f for f in target.rglob("*") if f.is_file())
            sz = sum(f.stat().st_size for f in dir_files)
            files_to_pack.extend(dir_files)
            breakdown[rel_target] = {
                "exists": True,
                "file_count": len(dir_files),
                "size_mb": round(sz / (1024 * 1024), 2),
            }

    total_bytes = sum(f.stat().st_size for f in files_to_pack)
    return {
        "project_root": str(project_root),
        "total_files": len(files_to_pack),
        "total_uncompressed_mb": round(total_bytes / (1024 * 1024), 2),
        "missing_targets": missing_targets,
        "breakdown": breakdown,
        "files": files_to_pack,
    }


def create_colab_bundle_zip(
    output_zip: Path,
    project_root: Path = config.PROJECT_ROOT,
    include_social_field: bool = False,
) -> Dict[str, Any]:
    """Write portable ZIP archive preserving project-relative POSIX paths."""
    inventory = collect_colab_bundle_paths(project_root=project_root, include_social_field=include_social_field)
    if inventory["missing_targets"]:
        raise FileNotFoundError(f"Missing required Colab bundle targets: {inventory['missing_targets']}")

    output_zip.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(output_zip, "w", compression=zipfile.ZIP_STORED) as zf:
        for fpath in inventory["files"]:
            arcname = fpath.relative_to(project_root).as_posix()
            zf.write(fpath, arcname=arcname)

    return {
        "output_zip": str(output_zip),
        "zip_size_mb": round(output_zip.stat().st_size / (1024 * 1024), 2),
        "total_files": inventory["total_files"],
        "breakdown": inventory["breakdown"],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Package Colab Pro GPU v2 data bundle.")
    parser.add_argument("--dry-run", action="store_true", help="Inspect file counts and sizes without writing ZIP.")
    parser.add_argument("--output-zip", type=Path, default=config.DATA_DIR / "kp_v2_colab_data.zip")
    parser.add_argument("--include-social-field", action="store_true")
    args = parser.parse_args()

    if args.dry_run:
        inv = collect_colab_bundle_paths(include_social_field=args.include_social_field)
        inv_print = {k: v for k, v in inv.items() if k != "files"}
        print(json.dumps(inv_print, indent=2))
        return

    res = create_colab_bundle_zip(
        output_zip=args.output_zip,
        include_social_field=args.include_social_field,
    )
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
