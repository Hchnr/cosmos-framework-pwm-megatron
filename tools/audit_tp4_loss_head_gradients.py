# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Recompute the video and action loss gradients at the two cropped output heads.

Run from the repository with PYTHONPATH=tests/megatron:. and the same TOML
environment as the FP32 trace. Prepared files are trusted training fixtures.
"""

import argparse
import hashlib
import json
from pathlib import Path

import torch


def read_boundary(directory: Path, module: str, rank: int) -> tuple[torch.Tensor, torch.Tensor]:
    key = hashlib.sha256(f"{module}\0output".encode()).hexdigest()[:20]
    values = []
    events = []
    for kind in ("value", "dgrad"):
        [path] = directory.glob(f"outer.*.{key}.{kind}.rank{rank}.pt")
        record = torch.load(path, map_location="cpu", weights_only=True)
        if (record["module"], record["path"], record["kind"], record["rank"]) != (module, "output", kind, rank):
            raise ValueError(f"Unexpected output capture metadata: {path}")
        values.append(record["value"])
        events.append(record["event"])
    if events[0] != events[1] or values[0].shape != values[1].shape:
        raise ValueError("The output and its gradient must refer to the same head call")
    return values[0], values[1]


def predict_video_gradient(head, batch, rf, microbatches, *, reference_predictions=None):
    """Differentiate the masked mean in FP64, including the patch permutation."""
    vision = batch["packed_sequence"].vision
    targets = batch["loss_inputs"]["gen_data_noised"].vt_target_vision
    sample_count = len(targets)
    loss_scale = float(rf.loss_scale)
    if batch["loss_inputs"]["is_image_batch"] and rf.image_loss_scale is not None:
        loss_scale = float(rf.image_loss_scale)
    # In the full-source diagnostic each of the two cropped logical slots has
    # the same item count and sample-level scaling (when enabled) is 1.0.
    divisor = sample_count * microbatches
    offset = 0
    derivatives = []
    counts = []
    for index, (target, (frames, h_patches, w_patches), noisy, condition) in enumerate(
        zip(targets, vision.token_shapes, vision.noisy_frame_indexes, vision.condition_mask, strict=True)
    ):
        if target.ndim == 5 and target.shape[0] == 1:
            target = target.squeeze(0)
        channels, t, h, w = target.shape
        patch = h // h_patches
        if (t, h, w, head.shape[1]) != (frames, h_patches * patch, w_patches * patch, channels * patch**2):
            raise ValueError("Expected complete, unpadded video patches in the diagnostic crop")
        noisy_count = noisy.numel()
        row_count = noisy_count * h_patches * w_patches
        block = head[offset : offset + row_count].double()
        prediction = torch.zeros_like(target, dtype=torch.float64)
        prediction[:, noisy] = (
            block.reshape(noisy_count, h_patches, w_patches, patch, patch, channels)
            .permute(5, 0, 1, 3, 2, 4)
            .reshape(channels, noisy_count, h, w)
        )
        if reference_predictions is not None and not torch.equal(prediction[None], reference_predictions[index]):
            raise ValueError("The head rows do not reconstruct the saved native decoded pixels")
        mask = (1 - condition.double()).expand_as(prediction)
        valid = vision.loss_valid_mask
        if valid is not None:
            mask = mask * valid[index].bool()
        denominator = max(float(mask.sum()), 1.0) if valid is not None or rf.normalize_loss_by_active else mask.numel()
        counts.append(dict(elements=mask.numel(), active=int(mask.sum()), denominator=denominator))
        dense_gradient = (prediction - target.double()) * mask * (2 * loss_scale / (divisor * denominator))
        derivatives.append(
            dense_gradient[:, noisy]
            .reshape(channels, noisy_count, h_patches, patch, w_patches, patch)
            .permute(1, 2, 4, 3, 5, 0)
            .reshape(row_count, head.shape[1])
        )
        offset += row_count
    if offset != head.shape[0]:
        raise ValueError("The batch did not account for all projected video rows")
    return torch.cat(derivatives), counts


def predict_action_gradient(head, batch, rf, microbatches, *, reference_predictions=None):
    """Differentiate the masked mean and map the dense result to noisy head rows."""
    action = batch["packed_sequence"].action
    targets = batch["loss_inputs"]["gen_data_noised"].vt_target_action
    divisor = len(targets) * microbatches
    noisy_blocks = head.double().split([indexes.numel() for indexes in action.noisy_frame_indexes])
    derivatives = []
    counts = []
    for index, (target, block, noisy, condition) in enumerate(
        zip(targets, noisy_blocks, action.noisy_frame_indexes, action.condition_mask, strict=True)
    ):
        prediction = torch.zeros_like(target, dtype=torch.float64)
        prediction[noisy] = block
        if reference_predictions is not None and not torch.equal(prediction, reference_predictions[index]):
            raise ValueError("The head rows do not reconstruct the saved native actions")
        mask = (1 - condition.double()).expand_as(prediction)
        if action.loss_valid_mask is not None:
            mask = mask * action.loss_valid_mask[index].bool()
        elif action.raw_action_dim is not None and action.raw_action_dim[index] is not None:
            mask = mask[:, : action.raw_action_dim[index]]
        denominator = (
            max(float(mask.sum()), 1.0)
            if action.loss_valid_mask is not None or rf.normalize_loss_by_active
            else mask.numel()
        )
        counts.append(dict(elements=mask.numel(), active=int(mask.sum()), denominator=denominator))
        residual = (prediction - target.double())[:, : mask.shape[-1]]
        derivative = torch.zeros_like(prediction)
        derivative[:, : mask.shape[-1]] = residual * mask * (2 * rf.action_loss_weight / (divisor * denominator))
        derivatives.append(derivative[noisy])
    return torch.cat(derivatives), counts


def comparison(expected, observed):
    difference = observed.double() - expected.double()
    return {
        "relative_l2": (difference.norm() / expected.double().norm()).item(),
        "max_absolute": difference.abs().max().item(),
    }


def check_head(capture, directory, module, oracle, batch, config, microbatches, saved_predictions):
    native_head, native_gradient = read_boundary(capture / "native" / directory, module, 0)
    replicas = [
        read_boundary(capture / "tp" / f"rank{rank}" / directory, f"output_adapter.{module}", rank) for rank in range(4)
    ]
    tp_head, tp_gradient = replicas[0]
    if any(not torch.equal(head, tp_head) or not torch.equal(grad, tp_gradient) for head, grad in replicas[1:]):
        raise ValueError(f"Replicated output or gradient differs across ranks for {module}")
    expected_native, counts = oracle(native_head, batch, config, microbatches, reference_predictions=saved_predictions)
    expected_tp, _ = oracle(tp_head, batch, config, microbatches)
    return dict(
        mask_counts=counts,
        native_vs_oracle=comparison(expected_native, native_gradient),
        tp_vs_oracle=comparison(expected_tp, tp_gradient),
        measured_cross_framework=comparison(native_gradient, tp_gradient),
        predicted_cross_framework=comparison(expected_native, expected_tp),
        cross_framework_delta_residual=comparison(
            expected_tp - expected_native, tp_gradient.double() - native_gradient.double()
        ),
    )


def main():
    from tp_pp_real_rf_crop import full_text_rf_crop

    from cosmos_framework.configs.toml_config.sft_config import load_experiment_from_toml

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--capture", type=Path, required=True)
    parser.add_argument("--prepared", type=Path, required=True)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--toml", type=Path, required=True)
    args = parser.parse_args()
    config = load_experiment_from_toml(str(args.toml)).model.config
    rf = config.rectified_flow_training_config
    if rf.train_time_weight not in ("uniform", "reweighting"):
        raise ValueError("The formula requires uniform per-frame weights")
    if not (config.vision_gen and config.action_gen) or config.sound_gen or config.predict_text_tokens:
        raise ValueError("Expected the cropped video and action diagnostic")
    records = torch.load(args.reference / "outputs.pt", map_location="cpu", weights_only=True)[0]["outputs"]
    results = []
    for slot, saved in enumerate(records):
        directory = f"forward{slot:02d}"
        batch = full_text_rf_crop(args.prepared / f"rank{slot}.micro0.pt")
        heads = (
            ("vision", "llm2vae", predict_video_gradient),
            ("action", "llm2action", predict_action_gradient),
        )
        result = {"microbatch": slot + 1}
        for modality, module, oracle in heads:
            result[modality] = check_head(
                args.capture, directory, module, oracle, batch, rf, len(records), saved[f"preds_{modality}"]
            )
        results.append(result)
    print(json.dumps(results, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
