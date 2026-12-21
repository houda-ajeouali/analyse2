"""Tests for explicit source-file fingerprint verification."""

from __future__ import annotations

import hashlib

from src.reconstruction.provenance import verify_original_dataset_immutability


def test_immutability_verification_accepts_an_explicit_archived_fingerprint(tmp_path) -> None:
    source = tmp_path / "archived.csv"
    payload = b"Date,Value\n2020-01,10\n"
    source.write_bytes(payload)
    expected = hashlib.sha256(payload).hexdigest()

    result = verify_original_dataset_immutability(source, expected_sha256=expected)

    assert result["immutable"] is True
    assert result["expected_sha256"] == expected
    assert result["actual_sha256"] == expected


def test_immutability_verification_rejects_changed_file_for_same_fingerprint(tmp_path) -> None:
    source = tmp_path / "archived.csv"
    source.write_bytes(b"Date,Value\n2020-01,10\n")
    expected = hashlib.sha256(source.read_bytes()).hexdigest()
    source.write_bytes(b"Date,Value\n2020-01,11\n")

    result = verify_original_dataset_immutability(source, expected_sha256=expected)

    assert result["immutable"] is False
