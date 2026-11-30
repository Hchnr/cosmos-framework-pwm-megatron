# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

import copy
import json
from pathlib import Path

import pytest

from tools import run_tp_pp_original_capacity_reference_coordinator as coordinator
from tools.run_tp_pp_untraced_capacity_math import validate_contract


@pytest.fixture
def gates():
    streamed = {
        "streamed_native": {"returncode": 0, "gate": {"passed": True}},
        "streamed_compare": {"returncode": 0, "gate": {"passed": True}},
    }
    case = {"passed": True, "returncode": 0, "gate": {"passed": True}}
    qualification = {"completed": True, "failure": None, "cases": {"checkpointed_chunk": case, "nested_memory": case}}
    return streamed, qualification


def test_all_three_prerequisites_are_mandatory(gates):
    streamed, qualification = gates
    coordinator.require_gates(streamed, qualification)
    for key in ("streamed_native", "streamed_compare"):
        failed = copy.deepcopy(streamed)
        failed[key]["gate"]["passed"] = False
        with pytest.raises(ValueError):
            coordinator.require_gates(failed, qualification)
    for key in ("checkpointed_chunk", "nested_memory"):
        failed = copy.deepcopy(qualification)
        failed["cases"][key]["gate"]["passed"] = False
        with pytest.raises(ValueError):
            coordinator.require_gates(streamed, failed)


@pytest.mark.parametrize("mode,tp", [("native", None), ("tp", 2), ("tp", 4)])
def test_generated_commands_use_original_capacity_and_continuous_trajectory(mode, tp):
    command = coordinator.command(Path("/tmp/work"), Path("/tmp/out.json"), Path("/tmp/reference"), mode, tp)
    marker = command.index("--mode")
    runner_args = command[marker:]
    assert validate_contract(runner_args, None if mode == "native" else Path("/tmp/order"), 4096) == mode
    assert "--original-capacity" in command and "--replay-native-state" not in command
    assert command[command.index("--prepared-dir") + 1] == str(coordinator.INPUTS)
    assert command[command.index("--reference-dir") + 1] == "/tmp/reference"
    assert command[command.index("--seed") + 1] == str(coordinator.DIAGNOSTIC_SEED)


@pytest.mark.parametrize("seed", [None, True, 41, "42"])
def test_native_reference_gate_rejects_missing_or_wrong_seed(tmp_path, seed):
    (tmp_path / "manifest.json").write_text(json.dumps({"passed": True, "seed": seed}))
    with pytest.raises(ValueError, match="Incomplete or incorrect"):
        coordinator.reference_gate(tmp_path, {"returncode": 0})


def test_snapshot_builds_v3_from_current_source_and_rejects_legacy(tmp_path, monkeypatch):
    root = tmp_path / "root"
    actual_root = Path(coordinator.__file__).resolve().parents[1]
    for base in ("tools", "tests", "cosmos_framework"):
        (root / base).mkdir(parents=True)
    paths = (
        "tests/megatron/tp_pp_full_source_math.py",
        "cosmos_framework/training_backends/megatron_tp_pp/planning.py",
        "tools/build_tp_pp_original_capacity_helper.py",
        "tools/build_tp_pp_streamed_reference_helper.py",
    )
    for name in paths:
        target = root / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes((actual_root / name).read_bytes())
    monkeypatch.setattr(coordinator, "ROOT", root)
    snapshot = tmp_path / "snapshot"
    coordinator.snapshot_copy(snapshot)
    generated = snapshot / "tests/megatron/tp_pp_full_source_math_capacity_v3.py"
    text = generated.read_text()
    assert '"fingerprint_version": 3' in text
    assert '"fingerprint_profile": "full"' in text
    assert "input_hashes = [batch_fingerprint(s, version=fingerprint_version) for s in inputs]" in text
    assert '"gradient_streaming_candidate": streamer is not None' in text
    assert (snapshot / paths[1]).read_bytes() == (root / paths[1]).read_bytes()
    provenance = json.loads((snapshot / "capacity_v3_provenance.json").read_text())
    import hashlib

    assert provenance["helper_sha256"] == hashlib.sha256(generated.read_bytes()).hexdigest()
    assert set(provenance["inputs"]) == set(paths)
    original_copytree = coordinator.shutil.copytree

    def change_during_copy(src, dst, *args, **kwargs):
        result = original_copytree(src, dst, *args, **kwargs)
        if Path(src).name == "tests":
            source = root / paths[0]
            source.write_text(source.read_text() + "\n# changed during copy\n")
        return result

    monkeypatch.setattr(coordinator.shutil, "copytree", change_during_copy)
    with pytest.raises(ValueError, match="changed while snapshotting"):
        coordinator.snapshot_copy(tmp_path / "race")
    monkeypatch.setattr(coordinator.shutil, "copytree", original_copytree)

    def add_during_copy(src, dst, *args, **kwargs):
        result = original_copytree(src, dst, *args, **kwargs)
        if Path(src) == root / "tests":
            (root / "tests/added_during_copy.py").write_text("changed = True\n")
        return result

    monkeypatch.setattr(coordinator.shutil, "copytree", add_during_copy)
    with pytest.raises(ValueError, match="path set changed"):
        coordinator.snapshot_copy(tmp_path / "added")
    monkeypatch.setattr(coordinator.shutil, "copytree", original_copytree)
    planning = root / paths[1]
    planning.write_text(planning.read_text().replace("BATCH_FINGERPRINT_VERSION = 3", "BATCH_FINGERPRINT_VERSION = 2"))
    with pytest.raises(ValueError, match="legacy snapshots"):
        coordinator.snapshot_copy(tmp_path / "legacy")
    assert (tmp_path / "legacy").is_dir()
    assert not (tmp_path / "legacy/tests/megatron/tp_pp_full_source_math_capacity_v3.py").exists()
    assert not (tmp_path / "legacy/capacity_v3_provenance.json").exists()


@pytest.mark.parametrize(
    "field,value",
    [
        ("fingerprint_version", None),
        ("fingerprint_version", 2),
        ("fingerprint_version", True),
        ("fingerprint_profile", None),
        ("fingerprint_profile", "raw_loader"),
    ],
)
def test_native_reference_gate_requires_v3_full(tmp_path, monkeypatch, field, value):
    manifest = {
        "passed": True,
        "seed": coordinator.DIAGNOSTIC_SEED,
        "original_capacity": True,
        "gradient_streaming_candidate": True,
        "clipping_implementation": "streamed_cuda_norm_and_clip_candidate",
        "gpu_leaf_reference": True,
        "preserve_saved_tensor_dense_layout": True,
        "native_optimizer": "native_cuda",
        "deterministic_algorithms": True,
        "attention_backend": "flex",
        "objective": "native_rf",
        "names": [f"p{i}" for i in range(811)],
        "input_hashes": ["a", "b"],
        "fingerprint_version": 3,
        "fingerprint_profile": "full",
    }
    (tmp_path / "outputs.pt").touch()
    log = tmp_path / "log"
    log.write_text("".join(json.dumps({"native_completed_update": i}) + "\n" for i in range(3)))
    monkeypatch.setattr(Path, "glob", lambda self, pattern: iter([self / "dummy"] * (811 * 3)))
    (tmp_path / "manifest.json").write_text(json.dumps(manifest))
    assert coordinator.reference_gate(tmp_path, {"returncode": 0, "log": str(log)})["passed"]
    manifest[field] = value
    (tmp_path / "manifest.json").write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="Incomplete or incorrect"):
        coordinator.reference_gate(tmp_path, {"returncode": 0, "log": str(log)})
