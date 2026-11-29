# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Streaming and preflight preserve native inputs, RNG and loss denominators."""

import copy
from contextlib import nullcontext
from types import SimpleNamespace

import pytest
import torch

from cosmos_framework.callbacks.cosmos_dataloader_state import JointCosmosDataLoaderStateCallback
from cosmos_framework.data.generator.sequence_packing import PackedSequence
from cosmos_framework.data.test.shared_prefetch_test import _build, _Processor
from cosmos_framework.training_backends.megatron_tp_pp import planning
from cosmos_framework.training_backends.megatron_tp_pp.batch import logical_slots
from cosmos_framework.training_backends.megatron_tp_pp.config import ModelParallelConfig
from cosmos_framework.training_backends.megatron_tp_pp.logical_loader import LogicalDataLoader


class StaticPacker:
    def __init__(self, collator):
        self.collator = collator

    def collate(self, samples):
        batch = self.collator.collate(samples)
        batch["packed_sequence"] = PackedSequence(sample_lens=[2] * len(samples))
        return batch


def native(rank):
    loader = _build(workers=0, logical=(0, 0), processor=_Processor(stochastic=True), n=37)
    for stream in loader._loaders:
        stream.dataset._dp_rank, stream.dataset._dp_world_size = rank, 2
        stream.dataset._collator = StaticPacker(stream.dataset._collator)
    loader._base_seeds = [4000 + rank * 10 + index for index in range(2)]
    loader._preserve_resume_rng = True
    return loader


def test_preflight_then_replay_keeps_samples_augmentations_and_weights(monkeypatch):
    states = {}
    for rank in (0, 1):
        reference = native(rank)
        callback = JointCosmosDataLoaderStateCallback(reference)
        callback._update_state_from_batch(next(reference))
        states[rank] = callback.state_dict()
        reference.close()
    loader = LogicalDataLoader(native(0), states, num_workers=0, max_live_streams=1)
    topology = ModelParallelConfig(global_packed_microbatches_per_update=6, logical_data_parallel_size=2)
    slots = logical_slots(topology, update=1200, data_parallel_size=1, data_parallel_rank=0)
    preparation = SimpleNamespace(
        is_image_batch=lambda raw: raw["dataset_name"] == "source_0",
        config=SimpleNamespace(
            vision_gen=True, rectified_flow_training_config=SimpleNamespace(sample_level_loss_averaging=True)
        ),
    )
    prepared_logical_ranks = []

    def prepare(raw, iteration, *, logical_rank=None):
        prepared_logical_ranks.append(logical_rank)
        return {
            "sample_count": len(raw["packed_sequence"].sample_lens),
            "packed_sequence": raw["packed_sequence"],
            "loss_inputs": {"is_image_batch": preparation.is_image_batch(raw)},
        }

    preparation.prepare = prepare
    original_zeros, original_empty = torch.zeros, torch.empty
    monkeypatch.setattr(planning.torch, "zeros", lambda *a, **kw: original_zeros(*a, **{**kw, "device": "cpu"}))
    monkeypatch.setattr(planning.torch, "empty", lambda *a, **kw: original_empty(*a, **{**kw, "device": "cpu"}))
    original_tensor = torch.tensor
    monkeypatch.setattr(planning.torch, "tensor", lambda *a, **kw: original_tensor(*a, **{**kw, "device": "cpu"}))
    monkeypatch.setattr(planning.dist, "broadcast", lambda *a, **kw: None)
    monkeypatch.setattr(planning.dist, "all_reduce", lambda *a, **kw: None)
    replay, records, totals = planning.preflight_update(
        loader, slots, topology, preparation, owner=True, model_group=None, source_rank=0, dp_group=None
    )
    try:
        assert sum(sum(row) for row in totals["samples"]) == sum(record["samples"] for record in records)
        for slot, record in zip(slots, records, strict=True):
            result = planning.prepare_slot(
                replay,
                slot,
                record,
                totals,
                topology,
                preparation,
                SimpleNamespace(activate=lambda rank: nullcontext()),
            )
            assert result["weight"] == 1.0  # Both native logical ranks have equal packed sizes.
            assert result["slot_id"] == (1200, slot.micro_step, slot.logical_rank)
        assert prepared_logical_ranks == [slot.logical_rank for slot in slots]
        assert all(state["global_id"] == 4 for state in replay.logical_state_dict().values())
    finally:
        replay.close()


def test_raw_fingerprint_ignores_timing_but_detects_changed_pixels():
    raw = {"video": torch.arange(12, dtype=torch.uint8), "_worker_batch_time": 0.1, "_cosmos_loader": {"timing": 1}}
    same = copy.deepcopy(raw)
    same["_worker_batch_time"] = 9.0
    same["_cosmos_loader"]["timing"] = 20
    assert planning.batch_fingerprint(raw, profile="raw_loader") == planning.batch_fingerprint(
        same, profile="raw_loader"
    )
    same["video"][0] = 255
    assert planning.batch_fingerprint(raw, profile="raw_loader") != planning.batch_fingerprint(
        same, profile="raw_loader"
    )
    with pytest.raises(TypeError, match="fingerprint"):
        planning.batch_fingerprint({"opaque": object()})


@pytest.mark.parametrize("workers", [0, 2])
def test_single_pass_matches_double_pass_inputs_and_committed_loader_rng(monkeypatch, workers):
    states = {}
    for rank in (0, 1):
        loader = native(rank)
        callback = JointCosmosDataLoaderStateCallback(loader)
        callback._update_state_from_batch(next(loader))
        states[rank] = callback.state_dict()
        loader.close()
    topology = ModelParallelConfig(global_packed_microbatches_per_update=6, logical_data_parallel_size=2)
    slots = logical_slots(topology, update=1200, data_parallel_size=1, data_parallel_rank=0)
    preparation = SimpleNamespace(
        is_image_batch=lambda raw: raw["dataset_name"] == "source_0",
        config=SimpleNamespace(
            vision_gen=True, rectified_flow_training_config=SimpleNamespace(sample_level_loss_averaging=False)
        ),
    )
    preparation.prepare = lambda raw, step, *, logical_rank=None: {
        "sample_count": len(raw["packed_sequence"].sample_lens),
        "loss_inputs": {"is_image_batch": preparation.is_image_batch(raw)},
    }
    for name in ("zeros", "empty", "tensor"):
        original = getattr(torch, name)
        monkeypatch.setattr(
            planning.torch, name, lambda *a, _original=original, **kw: _original(*a, **{**kw, "device": "cpu"})
        )
    monkeypatch.setattr(planning.dist, "broadcast", lambda *a, **kw: None)
    monkeypatch.setattr(planning.dist, "all_reduce", lambda *a, **kw: None)
    observations = []
    fingerprints = []
    for mode in ("preflight", "hashed", "unhashed"):
        preflight = mode == "preflight"
        loader = LogicalDataLoader(native(0), copy.deepcopy(states), num_workers=workers, max_live_streams=1)
        if mode == "unhashed":

            def unexpected_hash(raw):
                raise AssertionError("Normal streaming must not scan raw media for a fingerprint")

            loader.fingerprint_batch = unexpected_hash
        updates = []
        update_hashes = []
        try:
            for update in (1200, 1201):
                slots = logical_slots(topology, update=update, data_parallel_size=1, data_parallel_rank=0)
                if preflight:
                    loader, records, totals = planning.preflight_update(
                        loader, slots, topology, preparation, owner=True, model_group=None, source_rank=0, dp_group=None
                    )
                else:
                    records, totals = [{} for _ in slots], None
                for slot, record in zip(slots, records, strict=True):
                    result = planning.prepare_slot(
                        loader,
                        slot,
                        record,
                        totals,
                        topology,
                        preparation,
                        SimpleNamespace(activate=lambda _: nullcontext()),
                        hash_raw=mode != "unhashed",
                    )
                    assert "weight" not in result
                actual_totals = planning.completed_sample_totals(
                    records, topology, owner=True, model_group=None, source_rank=0, dp_group=None
                )
                if totals is not None:
                    assert actual_totals == totals["samples"]
                updates.append(
                    (
                        [
                            {k: v for k, v in record.items() if k not in ("host_seconds", "sha256")}
                            for record in records
                        ],
                        actual_totals,
                        planning.batch_fingerprint(loader.logical_state_dict()),
                    )
                )
                update_hashes.append([record["sha256"] for record in records])
            observations.append(updates)
            fingerprints.append(update_hashes)
        finally:
            loader.close()
    assert observations[0] == observations[1] == observations[2]
    assert fingerprints[0] == fingerprints[1]
    assert all(value is None for update in fingerprints[2] for value in update)


def test_batch_fingerprint_v2_frames_nested_containers_and_preserves_legacy_explicitly():
    left = {"a": {"b": 1}, "c": 2}
    right = {"a": {"b": 1, "c": 2}}
    assert (
        planning.batch_fingerprint(left, version=1)
        == "70a60a459ed021a148f2bcac27a44be8ea7331314b9669537b57954fca0611a4"
    )
    assert planning.batch_fingerprint(left, version=1) == planning.batch_fingerprint(right, version=1)
    assert planning.batch_fingerprint(left) != planning.batch_fingerprint(right)
    assert planning.batch_fingerprint({"a": 1, "b": 2}) == planning.batch_fingerprint({"b": 2, "a": 1})
    assert planning.batch_fingerprint([1, 2]) != planning.batch_fingerprint((1, 2))
    assert planning.batch_fingerprint({}) != planning.batch_fingerprint([])
    assert planning.batch_fingerprint({"a": 1}) != planning.batch_fingerprint({"a": True})
    assert planning.batch_fingerprint(left, version=1) != planning.batch_fingerprint(left)
    with pytest.raises(ValueError, match="Unsupported batch fingerprint version"):
        planning.batch_fingerprint(left, version=4)


def test_batch_fingerprint_v2_includes_tensor_type_shape_and_bytes():
    values = torch.tensor([1, 2], dtype=torch.int32)
    assert planning.batch_fingerprint(values) != planning.batch_fingerprint(values.reshape(1, 2))
    assert planning.batch_fingerprint(values) != planning.batch_fingerprint(values.to(torch.int64))
    assert planning.batch_fingerprint(values) != planning.batch_fingerprint(torch.tensor([1, 3], dtype=torch.int32))
    assert planning.batch_fingerprint(
        {"_worker_batch_time": 1, "value": values}, profile="raw_loader"
    ) == planning.batch_fingerprint({"_worker_batch_time": 2, "value": values}, profile="raw_loader")


def test_batch_fingerprint_v3_scopes_timing_exemptions_and_keeps_v2():
    left = {"_cosmos_loader": {"timing": {"seconds": 1}, "source": 7}, "payload": {"timing": "first", "_worker_id": 1}}
    right = {
        "_cosmos_loader": {"timing": {"seconds": 2}, "source": 7},
        "payload": {"timing": "second", "_worker_id": 1},
    }
    assert planning.batch_fingerprint(left, version=2) == planning.batch_fingerprint(right, version=2)
    assert planning.batch_fingerprint(left, version=3, profile="raw_loader") != planning.batch_fingerprint(
        right, version=3, profile="raw_loader"
    )
    right["payload"]["timing"] = "first"
    assert planning.batch_fingerprint(left, version=3, profile="raw_loader") == planning.batch_fingerprint(
        right, version=3, profile="raw_loader"
    )
    right["payload"]["_worker_id"] = 2
    assert planning.batch_fingerprint(left, version=3, profile="raw_loader") != planning.batch_fingerprint(
        right, version=3, profile="raw_loader"
    )
    assert (
        planning.batch_fingerprint({"payload": {"timing": "alpha", "value": 1}}, version=2)
        == "b39e9af099babcf56e11b3df8677481c965a7bd88d15cc795b806233869fdec9"
    )


def test_v3_full_profile_never_drops_fields_and_is_domain_separated():
    first = {"timing": 1, "_cosmos_loader": {"timing": 2}, "payload": 3}
    changed = {"timing": 4, "_cosmos_loader": {"timing": 5}, "payload": 3}
    assert planning.batch_fingerprint(first) != planning.batch_fingerprint(changed)
    assert planning.batch_fingerprint(first, profile="raw_loader") != planning.batch_fingerprint(
        changed, profile="raw_loader"
    )
    first.pop("timing")
    changed.pop("timing")
    assert planning.batch_fingerprint(first, profile="raw_loader") == planning.batch_fingerprint(
        changed, profile="raw_loader"
    )
    assert planning.batch_fingerprint({"payload": 3}) != planning.batch_fingerprint(
        {"payload": 3}, profile="raw_loader"
    )


def test_prepare_slot_no_preflight_records_v3_raw_profile_and_rejects_wrong_profile():
    from cosmos_framework.training_backends.megatron_tp_pp.batch import LogicalSlot

    raw = {"logical_data_rank": 0, "dataset_name": "tiny", "packed_sequence": PackedSequence(sample_lens=[1])}
    slot = LogicalSlot(update=0, micro_step=0, logical_rank=0)
    preparation = SimpleNamespace(
        config=SimpleNamespace(
            vision_gen=False, rectified_flow_training_config=SimpleNamespace(sample_level_loss_averaging=False)
        ),
        is_image_batch=lambda _: False,
        prepare=lambda raw, iteration, *, logical_rank: {"sample_count": 1, "loss_inputs": {"is_image_batch": False}},
    )
    rng = SimpleNamespace(activate=lambda _: nullcontext())

    class Loader:
        def __init__(self):
            self.committed = False

        def __next__(self):
            return copy.deepcopy(raw)

        def fingerprint_batch(self, batch):
            return batch

        def commit_batch(self, batch):
            self.committed = True

    record = {}
    loader = Loader()
    planning.prepare_slot(loader, slot, record, None, None, preparation, rng)
    assert loader.committed
    assert record["fingerprint_version"] == 3
    assert record["fingerprint_profile"] == "raw_loader"
    assert record["sha256"] == planning.batch_fingerprint(raw, profile="raw_loader")

    for profile in (None, "full"):
        bad = dict(record)
        if profile is None:
            bad.pop("fingerprint_profile")
        else:
            bad["fingerprint_profile"] = profile
        loader = Loader()
        with pytest.raises(ValueError, match="Native replay changed"):
            planning.prepare_slot(loader, slot, bad, None, None, preparation, rng)
        assert not loader.committed
