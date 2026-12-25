"""Smoke tests for dinov3.mri scaffolding, PyTorch SDPA, and the license gate."""

from __future__ import annotations

from torch.nn import functional

import dinov3.mri as dinov3_mri
from scripts.license_gate import MISSING_LICENSE_LABEL, classify_license


def test_import_mri_package() -> None:
    """Test that the dinov3.mri package exposes its public API surface."""
    assert len(dinov3_mri.__all__) > 0
    for symbol_name in dinov3_mri.__all__:
        assert hasattr(dinov3_mri, symbol_name)


def test_sdpa_is_available() -> None:
    """Test that PyTorch exposes native scaled_dot_product_attention."""
    assert callable(functional.scaled_dot_product_attention)


def test_license_gate_accepts_mit() -> None:
    """Test that the license gate accepts permissive MIT declarations."""
    status, _reason = classify_license("MIT")
    assert status == "PASS"


def test_license_gate_refuses_missing_license() -> None:
    """Test that the license gate refuses absent license metadata."""
    status, reason = classify_license(MISSING_LICENSE_LABEL)
    assert status == "FAIL"
    assert reason == "license metadata is absent"


def test_license_gate_refuses_gpl() -> None:
    """Test that the license gate refuses strong copyleft GPL declarations."""
    status, reason = classify_license("GPL-3.0-only")
    assert status == "FAIL"
    assert "strong copyleft" in reason
