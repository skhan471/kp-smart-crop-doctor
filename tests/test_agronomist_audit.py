"""Unit and API integration tests for Agronomist Blind Clinical Validation Console."""

from fastapi.testclient import TestClient
from pydantic import ValidationError
import pytest

from src.api.deps import AppServices, rate_limiter
from src.api.main import app
from src.db.repository import FarmJournalRepository


def test_agronomist_reviews_crud_empty_summary_and_report_export(tmp_path):
    repo = FarmJournalRepository(db_path=tmp_path / "audit.db")

    # Empty state returns honest zero totals cleanly
    empty_sum = repo.get_agronomist_summary()
    assert empty_sum["total_reviews"] == 0
    assert empty_sum["mean_diagnosis_accuracy"] == 0.0
    assert empty_sum["mean_language_clarity"] == 0.0
    assert empty_sum["ipm_safety_pass_rate"] == 0.0
    assert empty_sum["kp_zone_appropriate_rate"] == 0.0

    # Validation enforces score bounds [1, 5] and valid scan_id FK
    with pytest.raises(ValidationError):
        repo.create_agronomist_review(
            case_label="bad_score",
            reviewer_name="Dr. Khan",
            reviewer_affiliation="ARI Tarnab",
            diagnosis_accurate=6,
            ipm_safety_safe=True,
            kp_zone_appropriate=True,
            language_clarity=4,
        )

    with pytest.raises(ValueError, match="scan_id"):
        repo.create_agronomist_review(
            case_label="missing_scan",
            reviewer_name="Dr. Khan",
            reviewer_affiliation="ARI Tarnab",
            diagnosis_accurate=4,
            ipm_safety_safe=True,
            kp_zone_appropriate=True,
            language_clarity=4,
            scan_id="scn_does_not_exist",
        )

    farmer = repo.create_farmer("Bilal Khan", "ur", "swat_malakand")
    field = repo.create_field(farmer["farmer_id"], "Mingora Plot 1", "Potato")
    scan = repo.create_scan_record(
        field_id=field["field_id"],
        image_sha256="ab" * 32,
        quality_pass=True,
        ood_flagged=False,
        predicted_class="Potato___Late_blight",
        top1_prob=0.91,
        margin=0.84,
        late_blight_alert=True,
    )

    r1 = repo.create_agronomist_review(
        scan_id=scan["scan_id"],
        case_label="Swat Late Blight Audit 01",
        reviewer_name="Dr. Tariq Jan",
        reviewer_affiliation="ARI Tarnab, Peshawar",
        diagnosis_accurate=5,
        ipm_safety_safe=True,
        kp_zone_appropriate=True,
        language_clarity=4,
        correction_notes="Confirmed Late Blight symptoms and cultural dehaulming guidance.",
    )
    r2 = repo.create_agronomist_review(
        scan_id=None,
        case_label="Mardan Maize Differential 02",
        reviewer_name="Dr. Sana Gul",
        reviewer_affiliation="University of Agriculture, Peshawar (UAP)",
        diagnosis_accurate=3,
        ipm_safety_safe=True,
        kp_zone_appropriate=False,
        language_clarity=5,
        correction_notes="Recommend reminding growers of CCRI Pirsabak sowing depth.",
    )

    listed = repo.list_agronomist_reviews()
    assert len(listed) == 2
    assert {r["review_id"] for r in listed} == {r1["review_id"], r2["review_id"]}

    agg = repo.get_agronomist_summary()
    assert agg["total_reviews"] == 2
    assert agg["mean_diagnosis_accuracy"] == 4.0
    assert agg["mean_language_clarity"] == 4.5
    assert agg["ipm_safety_pass_rate"] == 1.0
    assert agg["kp_zone_appropriate_rate"] == 0.5
    assert agg["unique_reviewers"] == 2

    md_path = tmp_path / "AGRONOMIST_VALIDATION_REPORT.md"
    csv_path = tmp_path / "agronomist_validation_log.csv"
    repo.export_agronomist_report(output_md=md_path, output_csv=csv_path)
    assert md_path.exists() and csv_path.exists()
    md_txt = md_path.read_text(encoding="utf-8")
    assert "Agronomist Clinical Validation Report" in md_txt
    assert "ARI Tarnab, Peshawar" in md_txt


def test_api_agronomist_summary_endpoint(tmp_path):
    db_path = tmp_path / "api_audit.db"
    services = AppServices(db_path=db_path)
    app.state.services = services
    rate_limiter.configure(max_requests=200, window_seconds=60)
    rate_limiter.reset()

    with TestClient(app) as client:
        r_empty = client.get("/v1/audit/agronomist-summary")
        assert r_empty.status_code == 200
        d_empty = r_empty.json()
        assert d_empty["total_reviews"] == 0
        assert d_empty["mean_diagnosis_accuracy"] == 0.0

        services.repo.create_agronomist_review(
            case_label="Swat Case 1",
            reviewer_name="Dr. Haroon",
            reviewer_affiliation="ARI Mingora, Swat",
            diagnosis_accurate=4,
            ipm_safety_safe=True,
            kp_zone_appropriate=True,
            language_clarity=4,
        )
        r_pop = client.get("/v1/audit/agronomist-summary")
        assert r_pop.status_code == 200
        d_pop = r_pop.json()
        assert d_pop["total_reviews"] == 1
        assert d_pop["mean_diagnosis_accuracy"] == 4.0
        assert d_pop["affiliations"] == ["ARI Mingora, Swat"]
