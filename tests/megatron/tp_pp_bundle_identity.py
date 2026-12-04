# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Content identity for the canonical model and optimizer inputs to a replay."""

import hashlib
import json
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path


def _file_digest(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        initial = os.fstat(stream.fileno())
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
        final = os.fstat(stream.fileno())
    if (initial.st_dev, initial.st_ino, initial.st_size, initial.st_mtime_ns, initial.st_ctime_ns) != (
        final.st_dev,
        final.st_ino,
        final.st_size,
        final.st_mtime_ns,
        final.st_ctime_ns,
    ):
        raise ValueError(f"Bundle file changed while hashing: {path}")
    return digest.hexdigest()


def bundle_identity(root):
    """Hash the manifest and every referenced parameter shard, in path order.

    This binds the current canonical files, not their historical DCP origin.
    The caller must repeat the scan after use and protect the files from writes.
    """
    root = Path(root).resolve(strict=True)
    manifest_path = root / "manifest.json"
    manifest_hash = _file_digest(manifest_path)
    manifest = json.loads(manifest_path.read_bytes())
    if manifest.get("format") != "cosmos_tp_pp_canonical" or manifest.get("complete") is not True:
        raise ValueError("Expected a complete canonical bundle")
    parameters = manifest.get("parameters")
    if not isinstance(parameters, dict) or not parameters:
        raise ValueError("Canonical bundle has no parameters")
    paths = set()
    for entry in parameters.values():
        shards = entry.get("shards")
        if not isinstance(shards, list) or not shards:
            raise ValueError("Parameter is missing canonical shards")
        for shard in shards:
            relative = Path(shard["path"])
            if relative.is_absolute() or ".." in relative.parts:
                raise ValueError("Invalid canonical shard path")
            path = (root / relative).resolve(strict=True)
            if not path.is_relative_to(root) or not path.is_file():
                raise ValueError("Canonical shard escapes bundle or is not a file")
            paths.add(relative.as_posix())
    ordered_paths = sorted(paths)
    # Hash independent shards concurrently, preserving the canonical digest order.
    with ThreadPoolExecutor(max_workers=4) as workers:
        digests = workers.map(_file_digest, (root / name for name in ordered_paths))
        entries = list(zip(ordered_paths, digests, strict=True))
    if _file_digest(manifest_path) != manifest_hash:
        raise ValueError("Canonical manifest changed while hashing")
    payload = json.dumps({"manifest_sha256": manifest_hash, "shards": entries}, separators=(",", ":"))
    return {"version": 1, "sha256": hashlib.sha256(payload.encode()).hexdigest(), "shard_count": len(entries)}


def validate_bundle_identity(reference, actual):
    if not isinstance(actual, dict) or reference.get("canonical_bundle_identity") != actual:
        raise ValueError("Native reference and TP canonical bundle content identities do not match")
