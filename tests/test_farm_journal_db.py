"""Unit and integration tests for SQLite Farm & Crop Health Journal (src/db/)."""

import pytest

from src.db.database import init_db
from src.db.repository import FarmJournalRepository


@pytest.fixture
def isolated_repo(tmp_path):
    """Provide an isolated temporary SQLite FarmJournalRepository."""
    db_path = tmp_path / "test_farm_journal.sqlite3"
    init_db(db_path)
    return FarmJournalRepository(db_path=db_path)


def test_farmer_field_crud_and_validation(isolated_repo):
    """Verify CRUD for farmers and fields including crop alias normalization and foreign key enforcement."""
    farmer = isolated_repo.create_farmer(
        display_name="Haji Tariq Khan",
        preferred_language="ps",
        kp_agro_zone="swat_malakand",
    )
    assert farmer["farmer_id"].startswith("frm_")
    assert farmer["preferred_language"] == "ps"
    assert isolated_repo.get_farmer(farmer["farmer_id"])["display_name"] == "Haji Tariq Khan"

    field = isolated_repo.create_field(
        farmer_id=farmer["farmer_id"],
        field_name="Kalam Upper Terrace",
        crop="Potato",
        sowing_date="2026-04-15",
        area_kanal=8.5,
        notes="Certified seed potato plot",
    )
    assert field["crop"] == "Potato"
    assert field["area_kanal"] == 8.5

    # Corn alias normalizes to Maize canonically
    maize_field = isolated_repo.create_field(
        farmer_id=farmer["farmer_id"],
        field_name="Charsadda Maize Block",
        crop="Corn_(maize)",
    )
    assert maize_field["crop"] == "Maize"

    fields = isolated_repo.list_fields_for_farmer(farmer["farmer_id"])
    assert len(fields) == 2

    # Invalid farmer_id or invalid language raises cleanly
    with pytest.raises(ValueError):
        isolated_repo.create_field(farmer_id="frm_missing", field_name="Plot X", crop="Potato")
    with pytest.raises(Exception):
        isolated_repo.create_farmer(display_name="X", preferred_language="fr")


def test_chronological_timeline_and_scan_comparison(isolated_repo):
    """Verify scan_records + treatment_logs merge chronologically and compare_scans tracks progression."""
    farmer = isolated_repo.create_farmer("Ayesha Bibi", preferred_language="ur", kp_agro_zone="peshawar_valley")
    field = isolated_repo.create_field(farmer["farmer_id"], "Nowshera Plot 2", crop="Potato")

    # 1. Early scan shows Late Blight alert
    scan_before = isolated_repo.create_scan_record(
        field_id=field["field_id"],
        image_sha256="a" * 64,
        quality_pass=True,
        ood_flagged=False,
        predicted_class="Potato___Late_blight",
        top1_prob=0.92,
        margin=0.85,
        differential_triggered=False,
        late_blight_alert=True,
        advisory_doc_ids=["KP-AGRI-POT-002"],
        verification_status="needs_official_source_verification",
        farmer_notes="Found lesions after morning fog",
        timestamp="2026-11-01T08:00:00+00:00",
    )

    # 2. Interim treatment logged
    trt1 = isolated_repo.log_treatment(
        field_id=field["field_id"],
        scan_id=scan_before["scan_id"],
        action_type="ipm_cultural",
        notes="Rogued heavily infected lower leaves and paused evening sprinklers.",
        next_reminder_date="2026-11-04",
        logged_at="2026-11-01T14:00:00+00:00",
    )
    assert trt1["action_type"] == "ipm_cultural"

    # 3. Follow-up check scan shows recovery toward Healthy
    scan_after = isolated_repo.create_scan_record(
        field_id=field["field_id"],
        image_sha256="b" * 64,
        quality_pass=True,
        ood_flagged=False,
        predicted_class="Potato___healthy",
        top1_prob=0.97,
        margin=0.95,
        differential_triggered=False,
        late_blight_alert=False,
        advisory_doc_ids=["KP-AGRI-POT-003"],
        verification_status="needs_official_source_verification",
        farmer_notes="New upper canopy clean",
        timestamp="2026-11-08T09:30:00+00:00",
    )

    timeline_desc = isolated_repo.get_field_timeline(field["field_id"], descending=True)
    assert len(timeline_desc) == 3
    assert timeline_desc[0]["entry_type"] == "scan"
    assert timeline_desc[0]["record"]["scan_id"] == scan_after["scan_id"]
    assert timeline_desc[1]["entry_type"] == "treatment"
    assert timeline_desc[2]["record"]["scan_id"] == scan_before["scan_id"]

    timeline_asc = isolated_repo.get_field_timeline(field["field_id"], descending=False)
    assert timeline_asc[0]["record"]["scan_id"] == scan_before["scan_id"]

    cmp = isolated_repo.compare_scans(scan_before["scan_id"], scan_after["scan_id"])
    assert cmp["progression_status"] == "transitioned_to_healthy"
    assert cmp["late_blight_risk_change"] == "cleared"
    assert cmp["confidence_delta"] == pytest.approx(0.05, abs=1e-4)
    assert len(cmp["interim_treatments"]) == 1
    assert cmp["interim_treatments"][0]["log_id"] == trt1["log_id"]


def test_compare_scans_rejects_cross_field_or_bad_action(isolated_repo):
    farmer = isolated_repo.create_farmer("Bilal Khan")
    f1 = isolated_repo.create_field(farmer["farmer_id"], "Field A", crop="Apple")
    f2 = isolated_repo.create_field(farmer["farmer_id"], "Field B", crop="Apple")

    s1 = isolated_repo.create_scan_record(f1["field_id"], "1" * 64, True, False, predicted_class="Apple___healthy", top1_prob=0.98)
    s2 = isolated_repo.create_scan_record(f2["field_id"], "2" * 64, True, False, predicted_class="Apple___Apple_scab", top1_prob=0.91)

    with pytest.raises(ValueError):
        isolated_repo.compare_scans(s1["scan_id"], s2["scan_id"])

    with pytest.raises(Exception):
        isolated_repo.log_treatment(f1["field_id"], action_type="arbitrary_dosage", notes="Invalid enum")
