"""Diagnostic calibration analyzer for field_probe.py CSV outputs (Task 2).

Reads a field probe CSV produced by `evaluation/field_probe.py`, maps folder labels
to canonical calibration cohorts (`in_domain_field`, `unsupported_crop`, `non_leaf_negative`),
computes per-group summary distributions (min, median, p90, p95, max), safety trigger rates,
and an empirical Risk-Coverage table across candidate OOD thresholds.

Strictly diagnostic: does NOT auto-modify production thresholds in ood_detector.py.

Usage:
    python -m evaluation.analyze_field_probe --input_csv evaluation/field_probe_results.csv \
        [--label_map field_samples/label_map.json] \
        [--output_json evaluation/field_probe_summary.json] \
        [--output_md evaluation/field_probe_summary.md]
"""

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src import config


CANONICAL_COHORTS = ("in_domain_field", "unsupported_crop", "non_leaf_negative", "unlabeled_field_audit")

# Default 11 trained class folder identifiers for heuristic fallback when no --label_map given
KNOWN_IN_DOMAIN_FOLDERS = {
    "apple___apple_scab",
    "apple___black_rot",
    "apple___cedar_apple_rust",
    "apple___healthy",
    "corn_(maize)___cercospora_leaf_spot gray_leaf_spot",
    "corn_(maize)___common_rust_",
    "corn_(maize)___northern_leaf_blight",
    "corn_(maize)___healthy",
    "potato___early_blight",
    "potato___late_blight",
    "potato___healthy",
}

NUMERIC_PROBE_COLUMNS = [
    "blur_laplacian_var",
    "brightness",
    "cos_dist",
    "energy",
    "top1_prob",
    "margin",
]

CANDIDATE_COS_DIST_THRESHOLDS = [0.35, 0.40, 0.45, 0.50, 0.52, 0.55, 0.60, 0.70]
CANDIDATE_CONF_THRESHOLDS = [0.50, 0.60, 0.70, 0.80, 0.90]


def load_label_map(label_map_path: Optional[Path]) -> Dict[str, str]:
    """Load folder_label -> cohort mapping JSON/YAML file."""
    if label_map_path is None:
        return {}
    if not label_map_path.exists():
        raise FileNotFoundError(f"Label map file not found: {label_map_path}")

    raw_txt = label_map_path.read_text(encoding="utf-8")
    if label_map_path.suffix.lower() in {".yaml", ".yml"}:
        import yaml
        data = yaml.safe_load(raw_txt) or {}
    else:
        data = json.loads(raw_txt)

    if not isinstance(data, dict):
        raise ValueError("label_map must map folder_label strings to cohort names.")

    normalized: Dict[str, str] = {}
    for folder, cohort in data.items():
        cohort_str = str(cohort).strip().lower()
        if cohort_str not in CANONICAL_COHORTS:
            raise ValueError(
                f"Invalid cohort '{cohort}' for folder '{folder}'. Must be one of {CANONICAL_COHORTS}."
            )
        normalized[str(folder).strip()] = cohort_str
    return normalized


def load_cohort_csv(cohort_csv_path: Optional[Path]) -> Dict[str, str]:
    """Load filename/relative_path -> cohort mapping from CSV."""
    if cohort_csv_path is None:
        return {}
    if not cohort_csv_path.exists():
        raise FileNotFoundError(f"Cohort CSV file not found: {cohort_csv_path}")

    cdf = pd.read_csv(cohort_csv_path)
    out: Dict[str, str] = {}
    for _, r in cdf.iterrows():
        key = str(r.get("relative_path") or r.get("filename") or r.get("folder_label") or "").strip()
        cohort_str = str(r.get("cohort", "")).strip().lower()
        if not key or not cohort_str:
            continue
        if cohort_str not in CANONICAL_COHORTS:
            raise ValueError(
                f"Invalid cohort '{cohort_str}' for key '{key}'. Must be one of {CANONICAL_COHORTS}."
            )
        out[key] = cohort_str
    return out


def assign_cohort(
    folder_label: Any,
    label_map: Dict[str, str],
    filename: Any = None,
    relative_path: Any = None,
    explicit_cohort: Any = None,
) -> str:
    """Resolve image cohort using explicit CSV cohort -> filename/relpath map -> folder_label."""
    exp_str = str(explicit_cohort or "").strip().lower()
    if exp_str in CANONICAL_COHORTS:
        return exp_str

    for candidate in (
        str(relative_path or "").strip(),
        str(relative_path or "").replace("\\", "/").strip(),
        str(filename or "").strip(),
        str(folder_label or "").strip(),
    ):
        if candidate and candidate in label_map:
            return label_map[candidate]

    label_str = str(folder_label or "").strip()
    lower = label_str.lower()
    if lower in KNOWN_IN_DOMAIN_FOLDERS or lower.startswith("in_domain"):
        return "in_domain_field"
    if any(k in lower for k in ("noise", "negative", "non_leaf", "non-leaf", "background")):
        return "non_leaf_negative"
    if lower in {"", "unlabeled", "unknown", "nan"}:
        return "unlabeled"
    return "unsupported_crop"


def _as_bool_series(series: pd.Series) -> pd.Series:
    return (
        series.astype(str)
        .str.strip()
        .str.lower()
        .isin({"true", "1", "yes"})
    )


def _compute_numeric_stats(df: pd.DataFrame, col: str) -> Optional[Dict[str, float]]:
    if col not in df.columns:
        return None
    vals = pd.to_numeric(df[col], errors="coerce").dropna().to_numpy(dtype=np.float64)
    if vals.size == 0:
        return None
    return {
        "count": int(vals.size),
        "min": round(float(np.min(vals)), 4),
        "median": round(float(np.median(vals)), 4),
        "p90": round(float(np.percentile(vals, 90)), 4),
        "p95": round(float(np.percentile(vals, 95)), 4),
        "max": round(float(np.max(vals)), 4),
    }


def _compute_group_metrics(group_df: pd.DataFrame) -> Dict[str, Any]:
    n_total = len(group_df)
    q_pass = _as_bool_series(group_df["quality_pass"]) if "quality_pass" in group_df else pd.Series([False] * n_total)
    ood_flag = _as_bool_series(group_df["ood_flagged"]) if "ood_flagged" in group_df else pd.Series([False] * n_total)
    late_flag = _as_bool_series(group_df["late_blight_alert_triggered"]) if "late_blight_alert_triggered" in group_df else pd.Series([False] * n_total)
    diff_flag = _as_bool_series(group_df["differential_triggered"]) if "differential_triggered" in group_df else pd.Series([False] * n_total)

    valid_ood_mask = group_df["ood_flagged"].astype(str).str.strip().str.lower().isin({"true", "false", "1", "0"}) if "ood_flagged" in group_df else pd.Series([False] * n_total)
    n_ood_eval = int(valid_ood_mask.sum())
    n_ood_flagged = int((ood_flag & valid_ood_mask).sum())

    distributions = {}
    for col in NUMERIC_PROBE_COLUMNS:
        stats = _compute_numeric_stats(group_df, col)
        if stats is not None:
            distributions[col] = stats

    return {
        "total_images": int(n_total),
        "quality_pass_count": int(q_pass.sum()),
        "quality_rejection_count": int(n_total - q_pass.sum()),
        "quality_rejection_rate": round(float((n_total - q_pass.sum()) / n_total), 4) if n_total else 0.0,
        "ood_evaluated_count": n_ood_eval,
        "ood_flagged_count": n_ood_flagged,
        "ood_flagged_rate": round(float(n_ood_flagged / n_ood_eval), 4) if n_ood_eval else None,
        "late_blight_escalation_rate": round(float(late_flag.sum() / n_total), 4) if n_total else 0.0,
        "differential_trigger_rate": round(float(diff_flag.sum() / n_total), 4) if n_total else 0.0,
        "distributions": distributions,
    }


def compute_risk_coverage_table(
    df: pd.DataFrame,
    cos_thresholds: Optional[List[float]] = None,
    conf_thresholds: Optional[List[float]] = None,
) -> Dict[str, List[Dict[str, Any]]]:
    """Compute diagnostic Risk-Coverage trade-offs without altering production thresholds."""
    cos_cuts = cos_thresholds or CANDIDATE_COS_DIST_THRESHOLDS
    conf_cuts = conf_thresholds or CANDIDATE_CONF_THRESHOLDS

    work = df.copy()
    work["top1_prob_num"] = pd.to_numeric(work.get("top1_prob"), errors="coerce")
    work["cos_dist_num"] = pd.to_numeric(work.get("cos_dist"), errors="coerce")
    work["q_pass_bool"] = _as_bool_series(work["quality_pass"]) if "quality_pass" in work else False

    usable = work[work["q_pass_bool"] & work["top1_prob_num"].notna()].copy()
    in_dom = usable[usable["cohort"] == "in_domain_field"].copy()
    ood_pool = usable[usable["cohort"].isin(["unsupported_crop", "non_leaf_negative"])].copy()

    # Exact class correctness where ground_truth_class or folder_label stores known class name
    gt_col = in_dom.get("ground_truth_class", pd.Series([""] * len(in_dom))).fillna("").astype(str).str.strip()
    fl_col = in_dom.get("folder_label", pd.Series([""] * len(in_dom))).fillna("").astype(str).str.strip()
    resolved_gt = gt_col.where(gt_col != "", fl_col).str.lower()
    in_dom_match = (
        in_dom["predicted_class"].astype(str).str.strip().str.lower() == resolved_gt
    )
    in_dom["has_exact_label"] = resolved_gt.isin(KNOWN_IN_DOMAIN_FOLDERS)
    in_dom["correct"] = in_dom_match & in_dom["has_exact_label"]

    def _summarize_mask(mask_in: pd.Series, mask_ood: pd.Series, thr_name: str, thr_val: float) -> Dict[str, Any]:
        cov = float(mask_in.mean()) if len(in_dom) > 0 else None
        accepted_in = in_dom[mask_in & in_dom["has_exact_label"]]
        sel_acc = float(accepted_in["correct"].mean()) if len(accepted_in) > 0 else None
        sel_risk = (1.0 - sel_acc) if sel_acc is not None else None
        ood_leak = float(mask_ood.mean()) if len(ood_pool) > 0 else None
        ood_reject = (1.0 - ood_leak) if ood_leak is not None else None
        return {
            "threshold_type": thr_name,
            "threshold_value": thr_val,
            "in_domain_usable_count": int(len(in_dom)),
            "in_domain_accepted_count": int(mask_in.sum()) if len(in_dom) > 0 else 0,
            "coverage": round(cov, 4) if cov is not None else None,
            "selective_accuracy": round(sel_acc, 4) if sel_acc is not None else None,
            "selective_risk": round(sel_risk, 4) if sel_risk is not None else None,
            "ood_usable_count": int(len(ood_pool)),
            "ood_true_rejection_rate": round(ood_reject, 4) if ood_reject is not None else None,
            "ood_false_accept_leak_rate": round(ood_leak, 4) if ood_leak is not None else None,
        }

    cos_rows: List[Dict[str, Any]] = []
    if usable["cos_dist_num"].notna().any():
        for cut in cos_cuts:
            m_in = in_dom["cos_dist_num"].fillna(999.0) <= cut
            m_ood = ood_pool["cos_dist_num"].fillna(999.0) <= cut
            cos_rows.append(_summarize_mask(m_in, m_ood, "max_cos_dist", cut))

    conf_rows: List[Dict[str, Any]] = []
    for cut in conf_cuts:
        m_in = in_dom["top1_prob_num"].fillna(0.0) >= cut
        m_ood = ood_pool["top1_prob_num"].fillna(0.0) >= cut
        conf_rows.append(_summarize_mask(m_in, m_ood, "min_top1_prob", cut))

    return {
        "by_max_centroid_distance": cos_rows,
        "by_min_confidence": conf_rows,
    }


def analyze_field_probe_csv(
    input_csv: Path,
    label_map: Optional[Dict[str, str]] = None,
    cohort_csv: Optional[Path] = None,
    output_json: Optional[Path] = None,
    output_md: Optional[Path] = None,
) -> Dict[str, Any]:
    """Run complete diagnostic calibration summary over field_probe.py CSV."""
    if not input_csv.exists():
        raise FileNotFoundError(f"Field probe CSV not found: {input_csv}")

    df = pd.read_csv(input_csv)
    if df.empty:
        raise ValueError(f"Field probe CSV is empty: {input_csv}")

    lmap: Dict[str, str] = {}
    if cohort_csv is not None:
        lmap.update(load_cohort_csv(cohort_csv))
    if label_map:
        lmap.update(label_map)

    df["cohort"] = [
        assign_cohort(
            folder_label=row.get("folder_label"),
            label_map=lmap,
            filename=row.get("filename"),
            relative_path=row.get("relative_path"),
            explicit_cohort=row.get("cohort"),
        )
        for _, row in df.iterrows()
    ]

    overall_metrics = _compute_group_metrics(df)

    per_cohort: Dict[str, Any] = {}
    for cohort_name, gdf in df.groupby("cohort", sort=True):
        per_cohort[str(cohort_name)] = _compute_group_metrics(gdf)

    # Compute OOD false-rejection (in-domain flagged OOD) vs true-rejection (OOD cohorts flagged)
    in_dom_m = per_cohort.get("in_domain_field", {})
    ood_true_frames = df[df["cohort"].isin(["unsupported_crop", "non_leaf_negative"])]
    ood_true_m = _compute_group_metrics(ood_true_frames) if not ood_true_frames.empty else {}

    ood_summary = {
        "in_domain_false_rejection_rate": in_dom_m.get("ood_flagged_rate"),
        "ood_combined_true_rejection_rate": ood_true_m.get("ood_flagged_rate"),
        "unsupported_crop_true_rejection_rate": per_cohort.get("unsupported_crop", {}).get("ood_flagged_rate"),
        "non_leaf_negative_true_rejection_rate": per_cohort.get("non_leaf_negative", {}).get("ood_flagged_rate"),
    }

    risk_coverage = compute_risk_coverage_table(df)

    summary = {
        "source_csv": str(input_csv),
        "total_rows": int(len(df)),
        "diagnostic_only": True,
        "overall": overall_metrics,
        "ood_rates": ood_summary,
        "per_cohort": per_cohort,
        "risk_coverage_table": risk_coverage,
    }

    if output_json is not None:
        output_json.parent.mkdir(parents=True, exist_ok=True)
        output_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    if output_md is not None:
        output_md.parent.mkdir(parents=True, exist_ok=True)
        output_md.write_text(render_markdown_summary(summary), encoding="utf-8")

    return summary


def render_markdown_summary(summary: Dict[str, Any]) -> str:
    """Render concise Markdown diagnostic summary from probe statistics."""
    ov = summary["overall"]
    ood = summary["ood_rates"]
    lines = [
        "# Field Calibration Probe Summary",
        "",
        f"- **Source CSV:** `{summary['source_csv']}`",
        f"- **Total Images Evaluated:** `{summary['total_rows']}`",
        f"- **Overall Quality Rejection Rate:** `{ov['quality_rejection_rate']}` ({ov['quality_rejection_count']}/{ov['total_images']})",
        f"- **Overall OOD Flagged Rate:** `{ov['ood_flagged_rate']}` ({ov['ood_flagged_count']}/{ov['ood_evaluated_count']})",
        f"- **Late Blight Escalation Rate:** `{ov['late_blight_escalation_rate']}`",
        f"- **Differential Diagnosis Trigger Rate:** `{ov['differential_trigger_rate']}`",
        f"- **In-Domain OOD False-Rejection Rate:** `{ood.get('in_domain_false_rejection_rate')}`",
        f"- **Out-of-Domain OOD True-Rejection Rate:** `{ood.get('ood_combined_true_rejection_rate')}`",
        "",
        "## Per-Cohort Telemetry Distributions",
        "",
        "| Cohort | Images | Quality Reject Rate | OOD Flag Rate | Blur p50 | CosDist p50 / p95 | Top1 Prob p50 |",
        "| :--- | ---: | ---: | ---: | ---: | :---: | ---: |",
    ]

    for cohort, m in summary["per_cohort"].items():
        d = m["distributions"]
        blur_med = d.get("blur_laplacian_var", {}).get("median", "N/A")
        cos_med = d.get("cos_dist", {}).get("median", "N/A")
        cos_p95 = d.get("cos_dist", {}).get("p95", "N/A")
        prob_med = d.get("top1_prob", {}).get("median", "N/A")
        lines.append(
            f"| `{cohort}` | {m['total_images']} | {m['quality_rejection_rate']} | "
            f"{m['ood_flagged_rate']} | {blur_med} | {cos_med} / {cos_p95} | {prob_med} |"
        )

    lines.extend(
        [
            "",
            "## Diagnostic Risk-Coverage Sweep (No Production Threshold Changes)",
            "",
            "| Cutoff Type | Threshold | Coverage (In-Domain) | Selective Accuracy | OOD True-Rejection Rate |",
            "| :--- | ---: | ---: | ---: | ---: |",
        ]
    )
    for row in summary["risk_coverage_table"].get("by_max_centroid_distance", []):
        lines.append(
            f"| `{row['threshold_type']}` | {row['threshold_value']} | {row['coverage']} | "
            f"{row['selective_accuracy']} | {row['ood_true_rejection_rate']} |"
        )
    for row in summary["risk_coverage_table"].get("by_min_confidence", []):
        lines.append(
            f"| `{row['threshold_type']}` | {row['threshold_value']} | {row['coverage']} | "
            f"{row['selective_accuracy']} | {row['ood_true_rejection_rate']} |"
        )

    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyze field_probe CSV telemetry and Risk-Coverage curves.")
    parser.add_argument("--input_csv", type=Path, required=True, help="Input CSV produced by evaluation/field_probe.py.")
    parser.add_argument("--label_map", type=Path, default=None, help="Optional JSON/YAML mapping filename/folder_label -> cohort.")
    parser.add_argument("--cohort_csv", type=Path, default=None, help="Optional CSV mapping filename/relative_path -> cohort.")
    parser.add_argument("--output_json", type=Path, default=config.EVALUATION_DIR / "field_probe_summary.json")
    parser.add_argument("--output_md", type=Path, default=config.EVALUATION_DIR / "field_probe_summary.md")
    args = parser.parse_args()

    lmap = load_label_map(args.label_map)
    summary = analyze_field_probe_csv(
        input_csv=args.input_csv,
        label_map=lmap,
        cohort_csv=args.cohort_csv,
        output_json=args.output_json,
        output_md=args.output_md,
    )
    print(
        f"Field probe analysis complete ({summary['total_rows']} rows): "
        f"JSON -> {args.output_json}, Markdown -> {args.output_md}"
    )


if __name__ == "__main__":
    main()
