"""Phase 6A verification tests: release model SHA-256 bootstrap, GHCR CI workflow, and Azure deploy docs."""

import hashlib
import json
from pathlib import Path
import subprocess
import sys

import pytest
import yaml

from src import config
from src.vision.model import ensure_vision_checkpoint


class _FakeStreamResponse:
    def __init__(self, payload: bytes, status_code: int = 200):
        self._payload = payload
        self.status_code = status_code

    def raise_for_status(self) -> None:
        if self.status_code >= 400:
            raise RuntimeError(f"HTTP {self.status_code}")

    def iter_content(self, chunk_size: int = 65536):
        for i in range(0, len(self._payload), chunk_size):
            yield self._payload[i : i + chunk_size]

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        return False


def test_ensure_vision_checkpoint_skips_network_when_local_exists(monkeypatch, tmp_path):
    """Existing local checkpoints must never trigger external HTTP requests."""
    monkeypatch.setattr(
        "src.vision.model.requests.get",
        lambda *a, **kw: (_ for _ in ()).throw(AssertionError("Network call disallowed when file exists")),
    )

    prod_ckpt = config.MODELS_DIR / "best_crop_model.pt"
    assert prod_ckpt.exists()
    assert ensure_vision_checkpoint(prod_ckpt) == prod_ckpt

    custom_ckpt = tmp_path / "existing.pt"
    custom_ckpt.write_bytes(b"already-present")
    assert ensure_vision_checkpoint(custom_ckpt) == custom_ckpt


def test_ensure_vision_checkpoint_rejects_corrupted_sha256_atomically(monkeypatch, tmp_path):
    """Checksum mismatches must raise ValueError, avoid partial writes, and clean temp files."""
    ckpt = tmp_path / "best_crop_model.pt"
    meta = tmp_path / "best_crop_model_metadata.json"
    expected_sha = hashlib.sha256(b"trusted-model-weights").hexdigest()
    meta.write_text(
        json.dumps(
            {
                "checkpoint_sha256": expected_sha,
                "release_asset_url": "https://example.org/best_crop_model.pt",
            }
        ),
        encoding="utf-8",
    )

    monkeypatch.setattr(
        "src.vision.model.requests.get",
        lambda url, stream=True, timeout=120: _FakeStreamResponse(b"corrupted-payload"),
    )

    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        ensure_vision_checkpoint(ckpt, metadata_path=meta)

    assert not ckpt.exists()
    leftovers = list(tmp_path.glob("*.tmp"))
    assert leftovers == []


def test_ensure_vision_checkpoint_downloads_valid_sha256_atomically(monkeypatch, tmp_path):
    """Missing checkpoint streams cleanly to temp file, verifies SHA-256, and renames atomically."""
    payload = b"valid-mobilenetv3-state-dict-bytes" * 16
    expected_sha = hashlib.sha256(payload).hexdigest()

    ckpt = tmp_path / "downloaded_model.pt"
    meta = tmp_path / "downloaded_model_metadata.json"
    meta.write_text(
        json.dumps(
            {
                "checkpoint_sha256": expected_sha,
                "release_asset_url": "https://github.com/skhan471/kp-smart-crop-doctor/releases/download/v2.0-field-320/best_crop_model.pt",
            }
        ),
        encoding="utf-8",
    )

    called_urls = []

    def _fake_get(url, stream=True, timeout=120):
        called_urls.append(url)
        return _FakeStreamResponse(payload)

    monkeypatch.setattr("src.vision.model.requests.get", _fake_get)
    monkeypatch.delenv("MODEL_DOWNLOAD_URL", raising=False)

    out_path = ensure_vision_checkpoint(ckpt, metadata_path=meta)
    assert out_path == ckpt
    assert ckpt.exists()
    assert ckpt.read_bytes() == payload
    assert called_urls == [
        "https://github.com/skhan471/kp-smart-crop-doctor/releases/download/v2.0-field-320/best_crop_model.pt"
    ]
    assert list(tmp_path.glob("*.tmp")) == []


def test_metadata_release_asset_url_matches_v2_tag():
    """Promoted v2 metadata must expose exact GitHub Release asset URL and SHA-256."""
    meta = json.loads(
        (config.MODELS_DIR / "best_crop_model_metadata.json").read_text(encoding="utf-8")
    )
    assert meta["checkpoint_sha256"] == "cb8a1ae4da94034e3da9340c80600e93190b33ce9fd3a80fddb03fd2faae74db"
    assert meta["release_asset_url"] == (
        "https://github.com/skhan471/kp-smart-crop-doctor/releases/download/v2.0-field-320/best_crop_model.pt"
    )


def test_github_actions_ghcr_workflow_structure():
    """Verify .github/workflows/docker-ghcr.yml builds, SHA-checks, smoke-tests on :8080, then pushes."""
    wf_path = config.PROJECT_ROOT / ".github" / "workflows" / "docker-ghcr.yml"
    assert wf_path.exists()
    wf = yaml.safe_load(wf_path.read_text(encoding="utf-8"))

    # PyYAML parses top-level `on:` key under YAML 1.1 as boolean True
    triggers = wf.get("on") or wf.get(True)
    assert "workflow_dispatch" in triggers
    assert "main" in triggers["push"]["branches"]
    assert "v*" in triggers["push"]["tags"]

    perms = wf["permissions"]
    assert perms["contents"] == "read"
    assert perms["packages"] == "write"

    job = wf["jobs"]["build-smoke-and-push"]
    assert job["runs-on"] == "ubuntu-latest"

    step_names = [s.get("name", "") for s in job["steps"]]
    all_runs = "\n".join(str(s.get("run", "")) for s in job["steps"])

    assert "sha256sum -c -" in all_runs
    assert "best_crop_model_metadata.json" in all_runs
    assert "active_embedder" in all_runs
    assert "intfloat/multilingual-e5-small" in all_runs
    assert "http://127.0.0.1:8080/v1/health" in all_runs
    assert "http://127.0.0.1:8080/sw.js" in all_runs
    assert "ghcr.io" in wf["env"]["REGISTRY"]

    smoke_idx = next(i for i, n in enumerate(step_names) if "smoke" in n.lower())
    push_idx = next(i for i, n in enumerate(step_names) if "push" in n.lower())
    assert smoke_idx < push_idx, "Container /v1/health smoke test must precede GHCR push"


def test_deploy_guide_uses_germanywestcentral_ghcr_and_no_acr_build():
    """Verify Azure Students deploy guide uses GHCR + germanywestcentral without blocked ACR tasks."""
    guide_text = (config.PROJECT_ROOT / "docs" / "DEPLOY_HTTPS_PWA.md").read_text(encoding="utf-8")
    assert "germanywestcentral" in guide_text
    assert "TasksOperationsNotAllowed" in guide_text
    assert "ghcr.io/skhan471/kp-smart-crop-doctor:latest" in guide_text
    assert "--target-port 8080" in guide_text
    assert "--cpu 2.0" in guide_text
    assert "--memory 4.0Gi" in guide_text
    assert "az acr build" not in guide_text


def test_dockerfile_rebuilds_kb_offline_and_preserves_glossary():
    """Fresh CI Docker build copies KB sources + metadata and rebuilds vector_store offline."""
    dockerfile = (config.PROJECT_ROOT / "Dockerfile").read_text(encoding="utf-8")
    dockerignore = (config.PROJECT_ROOT / ".dockerignore").read_text(encoding="utf-8")

    assert "COPY knowledge_base/documents/ /app/knowledge_base/documents/" in dockerfile
    assert "COPY knowledge_base/metadata/ /app/knowledge_base/metadata/" in dockerfile
    assert "COPY knowledge_base/raw_sources/ /app/knowledge_base/raw_sources/" in dockerfile
    assert "python -m src.rag.ingest --rebuild" in dockerfile

    for line in dockerignore.splitlines():
        stripped = line.strip()
        assert stripped not in {
            "knowledge_base/documents/",
            "knowledge_base/metadata/",
            "knowledge_base/raw_sources/",
        }


def test_container_runtime_imports_succeed_without_evaluation():
    """Simulate production Docker image where `evaluation/`, `tests/`, and `scripts/` are absent."""
    script = """
import sys

class _BlockDevDirs:
    def find_spec(self, fullname, path=None, target=None):
        top = fullname.split(".")[0]
        if top in {"evaluation", "tests", "scripts"}:
            raise ModuleNotFoundError(f"No module named '{fullname}'", name=fullname)
        return None

sys.meta_path.insert(0, _BlockDevDirs())

import src.rag.ingest
import src.api.main
import src.vision
from src.vision import (
    ensure_vision_checkpoint,
    load_vision_checkpoint,
    get_transforms_for_model,
)
from src.vision.safety_rules import IPM_SAFETY_NOTICE_EN, evaluate_asymmetric_safety_alerts

assert "evaluation" not in sys.modules
assert "src.vision.train" not in sys.modules
print("CONTAINER_RUNTIME_IMPORTS_OK")
"""
    proc = subprocess.run(
        [sys.executable, "-c", script],
        cwd=str(config.PROJECT_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    assert "CONTAINER_RUNTIME_IMPORTS_OK" in proc.stdout


def test_vision_lazy_training_exports_still_work_when_evaluation_available():
    """Verify PEP 562 lazy exports keep full compatibility for training callers."""
    from src.vision import evaluate_model, run_training_experiment
    from src.vision.train import (
        evaluate_model as direct_eval,
        run_training_experiment as direct_train,
    )

    assert callable(run_training_experiment)
    assert callable(evaluate_model)
    assert run_training_experiment is direct_train
    assert evaluate_model is direct_eval
