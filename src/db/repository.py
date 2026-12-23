"""Repository methods for CRUD, chronological field timelines, and scan comparisons."""

from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any, Dict, List, Optional
import uuid

from src import config
from src.db.database import get_connection, init_db, resolve_database_path
from src.db.models import (
    AgronomistReviewCreateSchema,
    FarmerCreateSchema,
    FieldCreateSchema,
    TreatmentLogCreateSchema,
)
from src.rag.retriever import normalize_crop_name


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _row_to_scan_dict(row: Any) -> Dict[str, Any]:
    d = dict(row)
    d["quality_pass"] = bool(d["quality_pass"])
    d["ood_flagged"] = bool(d["ood_flagged"])
    d["differential_triggered"] = bool(d["differential_triggered"])
    d["late_blight_alert"] = bool(d["late_blight_alert"])
    try:
        d["advisory_doc_ids"] = json.loads(d.get("advisory_doc_ids_json") or "[]")
    except json.JSONDecodeError:
        d["advisory_doc_ids"] = []
    return d


class FarmJournalRepository:
    """Thread-safe SQLite repository backing farmer profiles, fields, scans, and treatments."""

    def __init__(self, db_path: Optional[Path] = None):
        self.db_path = init_db(resolve_database_path(db_path))

    def create_farmer(
        self,
        display_name: str,
        preferred_language: str = "en",
        kp_agro_zone: str = "all_kp",
        farmer_id: Optional[str] = None,
        created_at: Optional[str] = None,
    ) -> Dict[str, Any]:
        payload = FarmerCreateSchema(
            display_name=display_name,
            preferred_language=preferred_language,
            kp_agro_zone=kp_agro_zone,
        )
        fid = farmer_id or f"frm_{uuid.uuid4().hex[:12]}"
        ts = created_at or _utc_now_iso()

        with get_connection(self.db_path) as conn:
            conn.execute(
                """
                INSERT INTO farmers (farmer_id, display_name, preferred_language, kp_agro_zone, created_at)
                VALUES (?, ?, ?, ?, ?)
                """,
                (
                    fid,
                    payload.display_name,
                    payload.preferred_language.value,
                    payload.kp_agro_zone.value,
                    ts,
                ),
            )
            conn.commit()
            row = conn.execute("SELECT * FROM farmers WHERE farmer_id = ?", (fid,)).fetchone()
        return dict(row)

    def get_farmer(self, farmer_id: str) -> Optional[Dict[str, Any]]:
        with get_connection(self.db_path) as conn:
            row = conn.execute("SELECT * FROM farmers WHERE farmer_id = ?", (farmer_id,)).fetchone()
        return dict(row) if row is not None else None

    def create_field(
        self,
        farmer_id: str,
        field_name: str,
        crop: str,
        sowing_date: Optional[str] = None,
        area_kanal: Optional[float] = None,
        notes: Optional[str] = None,
        field_id: Optional[str] = None,
        created_at: Optional[str] = None,
    ) -> Dict[str, Any]:
        if self.get_farmer(farmer_id) is None:
            raise ValueError(f"Farmer '{farmer_id}' does not exist.")

        canonical_crop = normalize_crop_name(crop) or crop
        payload = FieldCreateSchema(
            farmer_id=farmer_id,
            field_name=field_name,
            crop=canonical_crop,
            sowing_date=sowing_date,
            area_kanal=area_kanal,
            notes=notes,
        )
        fl_id = field_id or f"fld_{uuid.uuid4().hex[:12]}"
        ts = created_at or _utc_now_iso()

        with get_connection(self.db_path) as conn:
            conn.execute(
                """
                INSERT INTO fields (field_id, farmer_id, field_name, crop, sowing_date, area_kanal, notes, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    fl_id,
                    payload.farmer_id,
                    payload.field_name,
                    payload.crop.value,
                    payload.sowing_date,
                    payload.area_kanal,
                    payload.notes,
                    ts,
                ),
            )
            conn.commit()
            row = conn.execute("SELECT * FROM fields WHERE field_id = ?", (fl_id,)).fetchone()
        return dict(row)

    def get_field(self, field_id: str) -> Optional[Dict[str, Any]]:
        with get_connection(self.db_path) as conn:
            row = conn.execute("SELECT * FROM fields WHERE field_id = ?", (field_id,)).fetchone()
        return dict(row) if row is not None else None

    def list_fields_for_farmer(self, farmer_id: str) -> List[Dict[str, Any]]:
        with get_connection(self.db_path) as conn:
            rows = conn.execute(
                "SELECT * FROM fields WHERE farmer_id = ? ORDER BY created_at DESC",
                (farmer_id,),
            ).fetchall()
        return [dict(r) for r in rows]

    def create_scan_record(
        self,
        field_id: str,
        image_sha256: str,
        quality_pass: bool,
        ood_flagged: bool,
        predicted_class: Optional[str] = None,
        top1_prob: Optional[float] = None,
        margin: Optional[float] = None,
        differential_triggered: bool = False,
        late_blight_alert: bool = False,
        advisory_doc_ids: Optional[List[str]] = None,
        verification_status: str = "needs_official_source_verification",
        farmer_notes: Optional[str] = None,
        scan_id: Optional[str] = None,
        timestamp: Optional[str] = None,
    ) -> Dict[str, Any]:
        if self.get_field(field_id) is None:
            raise ValueError(f"Field '{field_id}' does not exist.")

        sid = scan_id or f"scn_{uuid.uuid4().hex[:12]}"
        ts = timestamp or _utc_now_iso()
        doc_ids_json = json.dumps(list(advisory_doc_ids or []))

        with get_connection(self.db_path) as conn:
            conn.execute(
                """
                INSERT INTO scan_records (
                    scan_id, field_id, timestamp, image_sha256, quality_pass, ood_flagged,
                    predicted_class, top1_prob, margin, differential_triggered,
                    late_blight_alert, advisory_doc_ids_json, verification_status, farmer_notes
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    sid,
                    field_id,
                    ts,
                    image_sha256,
                    int(bool(quality_pass)),
                    int(bool(ood_flagged)),
                    predicted_class,
                    top1_prob,
                    margin,
                    int(bool(differential_triggered)),
                    int(bool(late_blight_alert)),
                    doc_ids_json,
                    verification_status,
                    farmer_notes,
                ),
            )
            conn.commit()
            row = conn.execute("SELECT * FROM scan_records WHERE scan_id = ?", (sid,)).fetchone()
        return _row_to_scan_dict(row)

    def get_scan_record(self, scan_id: str) -> Optional[Dict[str, Any]]:
        with get_connection(self.db_path) as conn:
            row = conn.execute("SELECT * FROM scan_records WHERE scan_id = ?", (scan_id,)).fetchone()
        return _row_to_scan_dict(row) if row is not None else None

    def log_treatment(
        self,
        field_id: str,
        action_type: str,
        notes: str,
        scan_id: Optional[str] = None,
        next_reminder_date: Optional[str] = None,
        log_id: Optional[str] = None,
        logged_at: Optional[str] = None,
    ) -> Dict[str, Any]:
        if self.get_field(field_id) is None:
            raise ValueError(f"Field '{field_id}' does not exist.")
        if scan_id is not None and self.get_scan_record(scan_id) is None:
            raise ValueError(f"Referenced scan_id '{scan_id}' does not exist.")

        payload = TreatmentLogCreateSchema(
            field_id=field_id,
            scan_id=scan_id,
            action_type=action_type,
            notes=notes,
            next_reminder_date=next_reminder_date,
        )
        lid = log_id or f"trt_{uuid.uuid4().hex[:12]}"
        ts = logged_at or _utc_now_iso()

        with get_connection(self.db_path) as conn:
            conn.execute(
                """
                INSERT INTO treatment_logs (log_id, field_id, scan_id, action_type, notes, logged_at, next_reminder_date)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    lid,
                    payload.field_id,
                    payload.scan_id,
                    payload.action_type.value,
                    payload.notes,
                    ts,
                    payload.next_reminder_date,
                ),
            )
            conn.commit()
            row = conn.execute("SELECT * FROM treatment_logs WHERE log_id = ?", (lid,)).fetchone()
        return dict(row)

    def get_field_timeline(
        self,
        field_id: str,
        descending: bool = True,
    ) -> List[Dict[str, Any]]:
        """Return chronologically merged scan_records and treatment_logs for a field."""
        if self.get_field(field_id) is None:
            raise ValueError(f"Field '{field_id}' does not exist.")

        with get_connection(self.db_path) as conn:
            scans = conn.execute(
                "SELECT *, rowid AS _rowid FROM scan_records WHERE field_id = ?",
                (field_id,),
            ).fetchall()
            treatments = conn.execute(
                "SELECT *, rowid AS _rowid FROM treatment_logs WHERE field_id = ?",
                (field_id,),
            ).fetchall()

        events: List[Dict[str, Any]] = []
        for s in scans:
            item = _row_to_scan_dict(s)
            rid = item.pop("_rowid", 0)
            events.append(
                {
                    "entry_type": "scan",
                    "event_time": item["timestamp"],
                    "_order_hint": (item["timestamp"], 0, rid),
                    "record": item,
                }
            )
        for t in treatments:
            item = dict(t)
            rid = item.pop("_rowid", 0)
            events.append(
                {
                    "entry_type": "treatment",
                    "event_time": item["logged_at"],
                    "_order_hint": (item["logged_at"], 1, rid),
                    "record": item,
                }
            )

        events.sort(key=lambda e: e["_order_hint"], reverse=descending)
        for e in events:
            e.pop("_order_hint", None)
        return events

    def compare_scans(
        self,
        scan_id_before: str,
        scan_id_after: str,
    ) -> Dict[str, Any]:
        """Compare two scan records to summarize health progression & interim actions."""
        before = self.get_scan_record(scan_id_before)
        after = self.get_scan_record(scan_id_after)
        if before is None:
            raise ValueError(f"Before scan '{scan_id_before}' not found.")
        if after is None:
            raise ValueError(f"After scan '{scan_id_after}' not found.")
        if before["field_id"] != after["field_id"]:
            raise ValueError("Cannot compare scans belonging to different fields.")

        prob_b = before.get("top1_prob")
        prob_a = after.get("top1_prob")
        conf_delta = (
            round(float(prob_a) - float(prob_b), 4)
            if (prob_a is not None and prob_b is not None)
            else None
        )

        m_b = before.get("margin")
        m_a = after.get("margin")
        margin_delta = (
            round(float(m_a) - float(m_b), 4)
            if (m_a is not None and m_b is not None)
            else None
        )

        cls_b = before.get("predicted_class") or ""
        cls_a = after.get("predicted_class") or ""

        if (not before["quality_pass"] or not after["quality_pass"]) or (
            before["ood_flagged"] or after["ood_flagged"]
        ):
            progression = "uncomparable_quality_or_ood"
        elif not cls_b.endswith("___healthy") and cls_a.endswith("___healthy"):
            progression = "transitioned_to_healthy"
        elif cls_b.endswith("___healthy") and not cls_a.endswith("___healthy"):
            progression = "new_disease_detected"
        elif cls_b == cls_a and cls_a.endswith("___healthy"):
            progression = "maintained_healthy"
        elif cls_b == cls_a:
            progression = "persistent_condition"
        else:
            progression = "condition_changed"

        lb_b = bool(before.get("late_blight_alert"))
        lb_a = bool(after.get("late_blight_alert"))
        if not lb_b and lb_a:
            lb_status = "escalated"
        elif lb_b and not lb_a:
            lb_status = "cleared"
        elif lb_b and lb_a:
            lb_status = "unchanged_alert"
        else:
            lb_status = "unchanged_clear"

        with get_connection(self.db_path) as conn:
            t_rows = conn.execute(
                """
                SELECT * FROM treatment_logs
                WHERE field_id = ? AND logged_at >= ? AND logged_at <= ?
                ORDER BY logged_at ASC
                """,
                (before["field_id"], before["timestamp"], after["timestamp"]),
            ).fetchall()

        return {
            "field_id": before["field_id"],
            "scan_id_before": scan_id_before,
            "scan_id_after": scan_id_after,
            "timestamp_before": before["timestamp"],
            "timestamp_after": after["timestamp"],
            "predicted_class_before": before.get("predicted_class"),
            "predicted_class_after": after.get("predicted_class"),
            "top1_prob_before": prob_b,
            "top1_prob_after": prob_a,
            "confidence_delta": conf_delta,
            "margin_delta": margin_delta,
            "quality_pass_before": before["quality_pass"],
            "quality_pass_after": after["quality_pass"],
            "ood_flagged_before": before["ood_flagged"],
            "ood_flagged_after": after["ood_flagged"],
            "late_blight_risk_change": lb_status,
            "progression_status": progression,
            "interim_treatments": [dict(r) for r in t_rows],
        }

    # -------------------------------------------------------------------------
    # Agronomist Clinical Validation Reviews (Phase 4B)
    # -------------------------------------------------------------------------

    def create_agronomist_review(
        self,
        case_label: str,
        reviewer_name: str,
        reviewer_affiliation: str,
        diagnosis_accurate: int,
        ipm_safety_safe: bool,
        kp_zone_appropriate: bool,
        language_clarity: int,
        correction_notes: Optional[str] = None,
        scan_id: Optional[str] = None,
        review_id: Optional[str] = None,
        reviewed_at: Optional[str] = None,
    ) -> Dict[str, Any]:
        if scan_id is not None and self.get_scan_record(scan_id) is None:
            raise ValueError(f"Referenced scan_id '{scan_id}' does not exist.")

        payload = AgronomistReviewCreateSchema(
            scan_id=scan_id,
            case_label=case_label,
            reviewer_name=reviewer_name,
            reviewer_affiliation=reviewer_affiliation,
            diagnosis_accurate=diagnosis_accurate,
            ipm_safety_safe=ipm_safety_safe,
            kp_zone_appropriate=kp_zone_appropriate,
            language_clarity=language_clarity,
            correction_notes=correction_notes,
        )
        rid = review_id or f"rev_{uuid.uuid4().hex[:12]}"
        ts = reviewed_at or _utc_now_iso()

        with get_connection(self.db_path) as conn:
            conn.execute(
                """
                INSERT INTO agronomist_reviews (
                    review_id, scan_id, case_label, reviewer_name, reviewer_affiliation,
                    diagnosis_accurate, ipm_safety_safe, kp_zone_appropriate,
                    language_clarity, correction_notes, reviewed_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    rid,
                    payload.scan_id,
                    payload.case_label,
                    payload.reviewer_name,
                    payload.reviewer_affiliation,
                    int(payload.diagnosis_accurate),
                    int(bool(payload.ipm_safety_safe)),
                    int(bool(payload.kp_zone_appropriate)),
                    int(payload.language_clarity),
                    payload.correction_notes,
                    ts,
                ),
            )
            conn.commit()
            row = conn.execute("SELECT * FROM agronomist_reviews WHERE review_id = ?", (rid,)).fetchone()
        out = dict(row)
        out["ipm_safety_safe"] = bool(out["ipm_safety_safe"])
        out["kp_zone_appropriate"] = bool(out["kp_zone_appropriate"])
        return out

    def list_agronomist_reviews(self) -> List[Dict[str, Any]]:
        with get_connection(self.db_path) as conn:
            rows = conn.execute(
                "SELECT * FROM agronomist_reviews ORDER BY reviewed_at DESC, rowid DESC"
            ).fetchall()
        results: List[Dict[str, Any]] = []
        for r in rows:
            d = dict(r)
            d["ipm_safety_safe"] = bool(d["ipm_safety_safe"])
            d["kp_zone_appropriate"] = bool(d["kp_zone_appropriate"])
            results.append(d)
        return results

    def get_agronomist_summary(self) -> Dict[str, Any]:
        """Return aggregate agronomist clinical validation metrics (honest zeros when empty)."""
        reviews = self.list_agronomist_reviews()
        n = len(reviews)
        if n == 0:
            return {
                "total_reviews": 0,
                "mean_diagnosis_accuracy": 0.0,
                "mean_language_clarity": 0.0,
                "ipm_safety_pass_rate": 0.0,
                "kp_zone_appropriate_rate": 0.0,
                "unique_reviewers": 0,
                "affiliations": [],
            }

        mean_diag = round(sum(r["diagnosis_accurate"] for r in reviews) / n, 4)
        mean_lang = round(sum(r["language_clarity"] for r in reviews) / n, 4)
        ipm_rate = round(sum(1 for r in reviews if r["ipm_safety_safe"]) / n, 4)
        zone_rate = round(sum(1 for r in reviews if r["kp_zone_appropriate"]) / n, 4)
        reviewers = sorted({r["reviewer_name"] for r in reviews})
        affiliations = sorted({r["reviewer_affiliation"] for r in reviews})
        return {
            "total_reviews": n,
            "mean_diagnosis_accuracy": mean_diag,
            "mean_language_clarity": mean_lang,
            "ipm_safety_pass_rate": ipm_rate,
            "kp_zone_appropriate_rate": zone_rate,
            "unique_reviewers": len(reviewers),
            "affiliations": affiliations,
        }

    def export_agronomist_report(
        self,
        output_md: Path,
        output_csv: Optional[Path] = None,
    ) -> Dict[str, Any]:
        """Export human clinical audit summary Markdown report and optional CSV log."""
        import csv as _csv

        reviews = self.list_agronomist_reviews()
        summary = self.get_agronomist_summary()

        output_md.parent.mkdir(parents=True, exist_ok=True)
        lines = [
            "# Agronomist Clinical Validation Report",
            "",
            f"- **Total Human Reviews Logged:** {summary['total_reviews']}",
            f"- **Unique Reviewers:** {summary['unique_reviewers']}",
            f"- **Affiliations:** {', '.join(summary['affiliations']) if summary['affiliations'] else 'None recorded yet'}",
            f"- **Mean Diagnosis Accuracy (1-5):** {summary['mean_diagnosis_accuracy']}",
            f"- **Mean Language Clarity (1-5):** {summary['mean_language_clarity']}",
            f"- **IPM Safety Pass Rate:** {summary['ipm_safety_pass_rate']:.2%}",
            f"- **KP Zone Appropriateness Rate:** {summary['kp_zone_appropriate_rate']:.2%}",
            "",
            "## Review Log",
            "",
        ]
        if not reviews:
            lines.append("_No human agronomist blind reviews have been recorded yet._")
        else:
            lines.append("| Review ID | Case Label | Reviewer | Affiliation | Diag (1-5) | IPM Safe | KP Zone OK | Clarity (1-5) | Notes | Timestamp |")
            lines.append("|---|---|---|---|---:|:---:|:---:|---:|---|---|")
            for r in reviews:
                notes_clean = (r.get("correction_notes") or "").replace("|", "/").replace("\n", " ")
                lines.append(
                    f"| `{r['review_id']}` | {r['case_label']} | {r['reviewer_name']} | "
                    f"{r['reviewer_affiliation']} | {r['diagnosis_accurate']} | "
                    f"{'Yes' if r['ipm_safety_safe'] else 'No'} | "
                    f"{'Yes' if r['kp_zone_appropriate'] else 'No'} | "
                    f"{r['language_clarity']} | {notes_clean} | {r['reviewed_at']} |"
                )

        output_md.write_text("\n".join(lines) + "\n", encoding="utf-8")

        if output_csv is not None:
            output_csv.parent.mkdir(parents=True, exist_ok=True)
            fieldnames = [
                "review_id",
                "scan_id",
                "case_label",
                "reviewer_name",
                "reviewer_affiliation",
                "diagnosis_accurate",
                "ipm_safety_safe",
                "kp_zone_appropriate",
                "language_clarity",
                "correction_notes",
                "reviewed_at",
            ]
            with open(output_csv, "w", newline="", encoding="utf-8") as f:
                writer = _csv.DictWriter(f, fieldnames=fieldnames)
                writer.writeheader()
                writer.writerows(reviews)

        return summary
