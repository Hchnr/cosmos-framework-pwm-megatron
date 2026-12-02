# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Single-GPU TP1/PP1 real-layer forward, gradient and Adam step comparison.

This uses actual layer-0 masters and nonzero moments with fixed synthetic packed
inputs. It stops at the first non-bitwise boundary; full-model acceptance and
the real data loader remain separate.
"""

import argparse
import copy
import json
import os
import random
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np
import torch
import torch.distributed as dist
from torch.nn.attention import SDPBackend, sdpa_kernel
from tp_pp_single_gpu_layer_exact import exact, restore_rng, rng_equal, save_rng, sha256
from tp_pp_source_layer_smoke import make_inputs

from cosmos_framework.callbacks.grad_clip import _clip_grads_with_global_norm, _total_norm_by_mesh
from cosmos_framework.model.generator.megatron_tp_pp.factory import nano_layer_factory
from cosmos_framework.model.generator.megatron_tp_pp.payload import PayloadLayout
from cosmos_framework.model.generator.megatron_tp_pp.stage import PipelineStage
from cosmos_framework.model.generator.reasoner.qwen3_vl.configuration_qwen3_vl import Qwen3VLTextConfig
from cosmos_framework.training_backends.megatron_tp_pp.config import ModelParallelConfig
from cosmos_framework.training_backends.megatron_tp_pp.driver import ModelParallelDriver
from cosmos_framework.training_backends.megatron_tp_pp.optimizer import adam_parameter_states, initialize_adam_state
from cosmos_framework.training_backends.megatron_tp_pp.parameter_map import stage_parameter_manifest
from cosmos_framework.training_backends.megatron_tp_pp.planning import batch_fingerprint
from cosmos_framework.training_backends.megatron_tp_pp.runtime import initialize, transformer_config
from cosmos_framework.utils.generator.fused_adam import FusedAdam


def main():
    from megatron.core.optimizer import OptimizerConfig

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--updates", type=int, default=3)
    parser.add_argument("--clip-grad", type=float, default=0.3)
    args = parser.parse_args()
    if args.updates < 1 or args.clip_grad <= 0 or os.environ.get("CUBLAS_WORKSPACE_CONFIG") not in (":4096:8", ":16:8"):
        parser.error("Positive updates and deterministic CUBLAS_WORKSPACE_CONFIG are required")
    args.output.mkdir(parents=True, exist_ok=False)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.cuda.set_device(0)
    dist.init_process_group("nccl")
    topology = ModelParallelConfig(
        tensor_model_parallel_size=1,
        pipeline_model_parallel_size=1,
        global_packed_microbatches_per_update=1,
        logical_data_parallel_size=1,
        reference_micro_steps_per_update=1,
    )
    initialize(topology, seed=args.seed)
    config = Qwen3VLTextConfig(
        hidden_size=4096,
        intermediate_size=12288,
        num_hidden_layers=36,
        num_attention_heads=32,
        num_key_value_heads=8,
        head_dim=128,
        rms_norm_eps=1e-6,
    )
    factory = nano_layer_factory(config)
    native = factory(0).to_empty(device="cuda")
    layout = PayloadLayout(((8, 4096), (12, 4096), (6, 1280)))
    stage = PipelineStage(
        transformer_config(topology, num_layers=1, hidden_size=4096, num_attention_heads=32), factory, layout=layout
    ).to_empty(device="cuda")
    stage_manifest = stage_parameter_manifest(stage)
    manifest_path = args.bundle / "manifest.json"
    manifest_sha = sha256(manifest_path)
    manifest = json.loads(manifest_path.read_text())["parameters"]
    source_hashes, source_states = {}, {}
    with torch.no_grad():
        for name, parameter in native.named_parameters():
            entry = manifest["net.language_model.model.layers.0." + name]
            pieces = []
            for shard in entry["shards"]:
                path = args.bundle / shard["path"]
                source_hashes[str(path)] = sha256(path)
                pieces.append(torch.load(path, map_location="cpu", weights_only=False, mmap=True))
            state = {
                key: values[0] if entry["axis"] is None else torch.cat(values, dim=entry["axis"])
                for key in pieces[0]["state"]
                for values in ([piece["state"][key] for piece in pieces],)
            }
            parameter.copy_(state["master_param"] if parameter.requires_grad else state["model"])
            if parameter.requires_grad:
                source_states[name] = (state, int(pieces[0]["hyperparameters"]["step"].item()))
        reference_parameters = dict(native.named_parameters())
        for name, parameter in stage.named_parameters():
            parameter.copy_(stage_manifest[name].select(reference_parameters[name.removeprefix("layers.0.")]))
    if not all(
        exact(parameter, reference_parameters[name.removeprefix("layers.0.")])
        for name, parameter in stage.named_parameters()
    ):
        raise ValueError("Initial model parameters differ")
    # Explicit shared hyperparameters isolate arithmetic from parameter-group policy.
    optimizer_config = OptimizerConfig(
        lr=1e-4,
        weight_decay=0.05,
        adam_beta1=0.9,
        adam_beta2=0.99,
        adam_eps=1e-8,
        clip_grad=args.clip_grad,
        use_distributed_optimizer=True,
    )
    driver = ModelParallelDriver(stage, topology, optimizer_config)
    for group in driver.optimizer.param_groups:
        group["weight_decay"] = 0.05
    native_optimizer = FusedAdam(
        [p for p in native.parameters() if p.requires_grad],
        lr=1e-4,
        betas=(0.9, 0.99),
        eps=1e-8,
        weight_decay=0.05,
        capturable=True,
        master_weights=False,
    )
    steps = {step for _, step in source_states.values()}
    if len(steps) != 1:
        raise ValueError("This fixed-group diagnostic requires a single source Adam step")
    native_optimizer.param_groups[0]["step"] = torch.tensor([steps.pop()], dtype=torch.int32, device="cuda")
    for name, parameter in native.named_parameters():
        if parameter.requires_grad:
            state, _ = source_states[name]
            native_optimizer.state[parameter] = {key: state[key].cuda().clone() for key in ("exp_avg", "exp_avg_sq")}
    for entry in adam_parameter_states(stage, driver.optimizer):
        name = entry.name.removeprefix("layers.0.")
        state, step = source_states[name]
        initialize_adam_state(
            entry,
            step=step,
            master=state["master_param"].cuda(),
            exp_avg=state["exp_avg"].cuda(),
            exp_avg_sq=state["exp_avg_sq"].cuda(),
        )
    del source_states
    report = {
        "scope": "single real Nano layer, TP1/PP1, fixed synthetic packed inputs and source Adam moments",
        "seed": args.seed,
        "clip_grad": args.clip_grad,
        "training_acceptance": False,
        "source_manifest_sha256": manifest_sha,
        "source_shard_sha256": source_hashes,
        "updates": [],
    }

    def publish():
        (args.output / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")

    for update in range(args.updates):
        torch.manual_seed(args.seed + update + 1)
        pack = make_inputs(2)
        input_hash = batch_fingerprint(pack, allow_cuda=True)
        input_path = args.output / f"update{update}.input.pt"
        torch.save(pack, input_path)
        if batch_fingerprint(torch.load(input_path, map_location="cpu", weights_only=False)) != input_hash:
            raise ValueError("Saved input differs from the actual packed input")
        source_rng = save_rng()
        native_optimizer.zero_grad(set_to_none=True)
        native_pack = copy.deepcopy(pack)
        with sdpa_kernel(SDPBackend.MATH):
            restore_rng(source_rng)
            expected = native(native_pack, None, None)[0]
            native_loss = (expected["full_only_seq"].square().mean() + expected["action_seq"].square().mean()) / 2
            native_loss.backward()
            native_rng = save_rng()
            actual_outputs = {}
            actual_losses = []

            def loss_fn(output, batch):
                actual_outputs.update({key: value.detach().clone() for key, value in layout.unpack(output).items()})
                actual = layout.unpack(output)
                loss = (actual["full_only_seq"].square().mean() + actual["action_seq"].square().mean()) / 2
                actual_losses.append(loss.detach().clone())
                return loss, {"loss": loss.detach()}

            restore_rng(source_rng)
            driver.forward_backward([{"pack": copy.deepcopy(pack)}], loss_fn)
            parallel_rng = save_rng()
        outputs_exact = {key: exact(expected[key], actual_outputs[key]) for key in layout.keys}
        grad_checks = []
        for index, entry in enumerate(adam_parameter_states(stage, driver.optimizer)):
            name = entry.name.removeprefix("layers.0.")
            ref = reference_parameters[name]
            expected_grad = None if ref.grad is None else entry.select(ref.grad)
            observed_grad = (
                None if entry.model_parameter not in driver._used else entry.select(entry.model_parameter.main_grad)
            )
            artifact = args.output / f"update{update}.gradient{index:03d}.pt"
            torch.save(
                {
                    "name": name,
                    "native": None if expected_grad is None else expected_grad.detach().cpu(),
                    "megatron": None if observed_grad is None else observed_grad.detach().cpu(),
                },
                artifact,
            )
            grad_checks.append(
                {
                    "name": name,
                    "bitwise_equal": exact(expected_grad, observed_grad),
                    "artifact_sha256": sha256(artifact),
                }
            )
        row = {
            "update": update,
            "input_fingerprint_v3_full": input_hash,
            "input_file_sha256": sha256(input_path),
            "outputs_exact": outputs_exact,
            "loss_exact": len(actual_losses) == 1 and exact(native_loss, actual_losses[0]),
            "rng_after_exact": rng_equal(native_rng, parallel_rng),
            "gradient_checks": grad_checks,
        }
        report["updates"].append(row)
        publish()
        if (
            not all(outputs_exact.values())
            or not row["loss_exact"]
            or not row["rng_after_exact"]
            or not all(x["bitwise_equal"] for x in grad_checks)
        ):
            row["first_failed_boundary"] = "forward_or_preclip_gradient_or_rng"
            publish()
            break
        parameters = [p for p in native.parameters() if p.grad is not None]
        grouped = {"default": parameters}
        native_norm, _ = _total_norm_by_mesh(grouped, error_if_nonfinite=True)
        _clip_grads_with_global_norm(grouped, args.clip_grad, native_norm)
        native_optimizer.step()
        success, parallel_norm, _ = driver.step()
        driver.model.start_param_sync(force_sync=True)
        state_checks = []
        for index, entry in enumerate(adam_parameter_states(stage, driver.optimizer)):
            name = entry.name.removeprefix("layers.0.")
            ref = reference_parameters[name]
            artifact = args.output / f"update{update}.state{index:03d}.pt"
            torch.save(
                {
                    "name": name,
                    "native_master": entry.select(ref).detach().cpu(),
                    "megatron_master": entry.master.detach().cpu(),
                    "native_exp_avg": entry.select(native_optimizer.state[ref]["exp_avg"]).detach().cpu(),
                    "megatron_exp_avg": entry.state["exp_avg"].detach().cpu(),
                    "native_exp_avg_sq": entry.select(native_optimizer.state[ref]["exp_avg_sq"]).detach().cpu(),
                    "megatron_exp_avg_sq": entry.state["exp_avg_sq"].detach().cpu(),
                },
                artifact,
            )
            state_checks.append(
                {
                    "name": name,
                    "artifact_sha256": sha256(artifact),
                    "master": exact(entry.master, entry.select(ref)),
                    "exp_avg": exact(entry.state["exp_avg"], entry.select(native_optimizer.state[ref]["exp_avg"])),
                    "exp_avg_sq": exact(
                        entry.state["exp_avg_sq"], entry.select(native_optimizer.state[ref]["exp_avg_sq"])
                    ),
                    "step": entry.step == int(native_optimizer.param_groups[0]["step"].item()),
                    "clipped_gradient": exact(entry.master.grad, entry.select(ref.grad))
                    if ref.grad is not None
                    else True,
                }
            )
        row.update(
            optimizer_success=success,
            native_norm=float(native_norm.item()),
            parallel_norm=parallel_norm,
            norm_after_fp32_cast_bitwise_equal=parallel_norm is not None
            and exact(native_norm, torch.tensor(parallel_norm, device="cuda", dtype=torch.float32)),
            state_checks=state_checks,
        )
        publish()
        if (
            not success
            or not row["norm_after_fp32_cast_bitwise_equal"]
            or not all(all(v for k, v in x.items() if k not in ("name", "artifact_sha256")) for x in state_checks)
        ):
            row["first_failed_boundary"] = "norm_clip_or_optimizer"
            publish()
            break
        print(json.dumps({"completed_update": update, "bitwise_equal": True}), flush=True)
    if sha256(manifest_path) != manifest_sha or any(
        sha256(Path(path)) != digest for path, digest in source_hashes.items()
    ):
        raise RuntimeError("Layer source changed during diagnostic")
    report["source_postcheck_passed"] = True
    report["completed_all_updates"] = len(report["updates"]) == args.updates and all(
        "first_failed_boundary" not in row for row in report["updates"]
    )
    publish()
    dist.destroy_process_group()
    if not report["completed_all_updates"]:
        raise SystemExit("Single-GPU layer differs; inspect report.json")


if __name__ == "__main__":
    main()
