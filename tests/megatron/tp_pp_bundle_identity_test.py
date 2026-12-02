# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

import json

import pytest
from tp_pp_bundle_identity import bundle_identity, validate_bundle_identity


@pytest.fixture
def bundle(tmp_path):
    (tmp_path / "pp00").mkdir()
    (tmp_path / "pp00/a.pt").write_bytes(b"model and Adam")
    (tmp_path / "manifest.json").write_text(
        json.dumps(
            {
                "format": "cosmos_tp_pp_canonical",
                "complete": True,
                "parameters": {"x": {"shards": [{"path": "pp00/a.pt"}]}},
            }
        )
    )
    return tmp_path


def test_identity_binds_shard_bytes_and_manifest(bundle):
    original = bundle_identity(bundle)
    assert original == bundle_identity(bundle)
    (bundle / "pp00/a.pt").write_bytes(b"changed bytes!")
    assert original != bundle_identity(bundle)
    (bundle / "pp00/a.pt").write_bytes(b"model and Adam")
    (bundle / "manifest.json").write_text((bundle / "manifest.json").read_text() + " ")
    assert original != bundle_identity(bundle)


def test_reference_must_bind_identical_bundle(bundle):
    identity = bundle_identity(bundle)
    validate_bundle_identity({"canonical_bundle_identity": identity}, identity)
    for reference in ({}, {"canonical_bundle_identity": {**identity, "sha256": "0" * 64}}):
        with pytest.raises(ValueError, match="identities do not match"):
            validate_bundle_identity(reference, identity)
    with pytest.raises(ValueError, match="identities do not match"):
        validate_bundle_identity({}, None)


def test_missing_shard_rejected(bundle):
    (bundle / "pp00/a.pt").unlink()
    with pytest.raises(FileNotFoundError):
        bundle_identity(bundle)


@pytest.mark.parametrize("path", ["../outside", "/tmp/outside"])
def test_shard_path_escape_rejected(bundle, path):
    manifest_path = bundle / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["parameters"]["x"]["shards"][0]["path"] = path
    manifest_path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="Invalid canonical shard path"):
        bundle_identity(bundle)


def test_escaping_symlink_rejected(bundle, tmp_path):
    outside = tmp_path.parent / f"{tmp_path.name}-outside"
    outside.write_bytes(b"outside")
    (bundle / "pp00/a.pt").unlink()
    (bundle / "pp00/a.pt").symlink_to(outside)
    with pytest.raises(ValueError, match="escapes bundle"):
        bundle_identity(bundle)
