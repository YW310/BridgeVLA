'''
Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
Adapted from https://github.com/NVlabs/RVT/blob/master/rvt/train.py
Therefore, the code is also under the NVIDIA Source Code License

Author: Peiyan Li
Email: peiyan.li@cripac.ia.ac.cn
'''
import os
import random
import subprocess
import time
import tqdm
import yaml
import argparse
import pickle
from collections import defaultdict
from contextlib import nullcontext, redirect_stdout
from pathlib import Path
import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
os.environ["BITSANDBYTES_NOWELCOME"] = "1"
import bridgevla.config as exp_cfg_mod
import bridgevla.models.bridgevla_agent as bridgevla_agent
import bridgevla.mvt.config as mvt_cfg_mod

from bridgevla.mvt.mvt import MVT
from bridgevla.models.oracle_prior import resolve_object_prior_mode
from bridgevla.utils.checkpoint_compat import remap_paligemma_state_dict
from utils.get_dataset import get_dataset
from bridgevla.utils.rvt_utils import (
    get_num_feat,
    strip_deprecated_oracle_fusion_state,
    RLBENCH_TASKS,
)
from utils.peract_utils_rlbench import (
    CAMERAS,
    SCENE_BOUNDS,
    IMAGE_SIZE,
    DATA_FOLDER,
    TRAIN_REPLAY_STORAGE_DIR,
)
from training_utils import (
    build_batch_plan,
    freeze_for_oracle_adaptation,
    report_training_progress,
    optimizer_steps_per_epoch,
    resolve_training_epochs,
    should_disable_rgc_loss,
    validate_rlbench_backbone,
)
from training_visualization import (
    record_training_visualization,
    visualization_due,
)
from utils.semantic_contract import (
    build_semantic_contract,
    validate_semantic_contract,
    validate_semantic_validation_report,
)


def _validate_semantic_replay_schema(
    replay_root, contract_cfg=None, num_points=None,
):
    root = Path(replay_root)
    directories = [root] if next(root.glob('*.replay'), None) else [
        path for path in root.iterdir()
        if path.is_dir() and next(path.glob('*.replay'), None) is not None
    ]
    samples = []
    for directory in directories:
        fallback = None
        for candidate in sorted(directory.glob('*.replay')):
            with candidate.open('rb') as stream:
                transition = pickle.load(stream)
            fallback = fallback or (candidate, transition)
            phase_values = np.asarray(
                transition.get('oracle_phase_source', ())).reshape(-1)
            if phase_values.size == 1 and str(phase_values[0]):
                samples.append((candidate, transition))
                break
        else:
            if fallback is not None:
                samples.append(fallback)
    if not samples:
        raise FileNotFoundError(
            f'No replay files found under semantic replay root: {root}'
        )
    required = {
        'oracle_role_schema_version', 'oracle_phase_source', 'oracle_phase_id',
        'oracle_target_name', 'oracle_reference_name',
        'oracle_target_kind', 'oracle_reference_kind',
        'oracle_target_handles', 'oracle_reference_handles',
        'oracle_target_role_valid', 'oracle_reference_role_valid',
        'oracle_target_geometry_source',
        'oracle_reference_geometry_source',
    }
    enforce = bool(contract_cfg is not None and contract_cfg.enforce)
    expected_contract = None
    if enforce:
        required.add('oracle_role_config_sha256')
        if not contract_cfg.required_phase_source or not contract_cfg.role_config:
            raise ValueError(
                'Enforced semantic contract requires phase source and role config')
        expected_contract = build_semantic_contract(
            contract_cfg.role_config,
            contract_cfg.required_phase_source,
            num_points,
        )
        configured_digest = str(contract_cfg.role_config_sha256)
        if configured_digest and (
            configured_digest != expected_contract['role_config_sha256']
        ):
            raise ValueError(
                'Configured semantic role digest no longer matches the role YAML')
        for directory in directories:
            report_path = directory / 'semantic_role_validation.json'
            if not report_path.is_file():
                raise ValueError(
                    'Enforced semantic contract requires a full validation '
                    f'report for every task: missing {report_path}. Run the '
                    'semantic rewriter with --validate-output --validate-every 1.'
                )
            with report_path.open('r', encoding='utf-8') as stream:
                report = yaml.safe_load(stream)
            validate_semantic_validation_report(
                report, expected_contract, source=str(report_path))
    for candidate, transition in samples:
        missing = sorted(required.difference(transition))
        if missing:
            raise ValueError(
                'oracle_semantic_audit=True requires a semantic-GT replay; '
                f'{candidate} is missing {missing}'
            )
        schema = str(
            np.asarray(transition['oracle_role_schema_version']).reshape(-1)[0]
        )
        if schema != 'rlbench_o2_semantic_roles_v2':
            raise ValueError(
                f'Unsupported semantic role schema {schema!r} in {candidate}'
            )
        if enforce:
            actual = dict(expected_contract)
            actual['phase_source'] = str(np.asarray(
                transition['oracle_phase_source']).reshape(-1)[0])
            actual['role_config_sha256'] = str(np.asarray(
                transition['oracle_role_config_sha256']).reshape(-1)[0])
            points = np.asarray(transition['oracle_object_points'])
            actual['num_points'] = int(points.shape[-2])
            validate_semantic_contract(
                actual, expected_contract, source=str(candidate))
    return expected_contract


def _validate_predicted_replay_schema(replay_root, num_points):
    root = Path(replay_root)
    candidates = []
    direct = next(root.glob('*.replay'), None)
    if direct is not None:
        candidates.append(direct)
    else:
        for task_dir in root.iterdir():
            if task_dir.is_dir():
                candidate = next(task_dir.glob('*.replay'), None)
                if candidate is not None:
                    candidates.append(candidate)
    if not candidates:
        raise FileNotFoundError(
            f'No replay files found under predicted-object replay root: {root}'
        )
    required = {
        f'predicted_{role}_{suffix}'
        for role in ('target', 'reference')
        for suffix in (
            'object_points', 'object_valid', 'present', 'confidence',
        )
    }
    for candidate in candidates:
        with candidate.open('rb') as stream:
            transition = pickle.load(stream)
        missing = sorted(required.difference(transition))
        if missing:
            raise ValueError(
                'Predicted-object replay is missing required fields in '
                f'{candidate}: {missing}'
            )
        for role in ('target', 'reference'):
            shape = np.asarray(
                transition[f'predicted_{role}_object_points']
            ).shape
            if shape != (num_points, 3):
                raise ValueError(
                    f'{candidate}: predicted_{role}_object_points has shape '
                    f'{shape}, expected {(num_points, 3)}'
                )

def _scalar_metrics(values):
    metrics = {}
    for key, value in values.items():
        if isinstance(value, torch.Tensor):
            if value.numel() != 1:
                continue
            value = value.detach().item()
        if isinstance(value, (int, float)):
            metrics[key] = float(value)
    return metrics


def _first_sample_text(value):
    if isinstance(value, (list, tuple, np.ndarray)):
        return str(value[0]) if len(value) else ""
    return str(value)


def train(
    agent,
    dataset,
    training_iterations,
    epoch,
    rank=0,
    writer=None,
    wandb_run=None,
    loss_print_interval=10,
    visualization_enabled=False,
    visualization_interval=500,
    visualization_output_dir=None,
    visualization_save_png=True,
    visualization_tensorboard=True,
):
    agent.train()
    log = defaultdict(list)

    data_iter = iter(dataset)
    iter_command = range(training_iterations)

    progress = tqdm.tqdm(
        iter_command, disable=(rank != 0), position=0, leave=True, desc='train', dynamic_ncols=True
    )
    for iteration in progress:

        raw_batch = next(data_iter)
        step = epoch * training_iterations + iteration
        capture_visualization = (
            rank == 0
            and visualization_due(
                visualization_enabled,
                visualization_interval,
                step,
            )
        )
        dist.barrier()
        batch = {
            k: v.to(agent._device)
            for k, v in raw_batch.items()
            if type(v) == torch.Tensor
        }
        batch["tasks"] = raw_batch["tasks"]
        batch["lang_goal"] = raw_batch["lang_goal"]
        update_args={
                "replay_sample": batch,
                "backprop": True,
                "reset_log": (iteration == 0),
                "return_visualization": capture_visualization,
            }
        out=agent.update(**update_args)
        dist.barrier()
        if rank == 0:
            metrics = _scalar_metrics(out)
            if writer is not None:
                for key, value in metrics.items():
                    writer.add_scalar(f'train/{key}', value, step)
                writer.add_scalar(
                    'train/learning_rate',
                    agent._optimizer.param_groups[0]['lr'],
                    step,
                )
            if capture_visualization:
                record_training_visualization(
                    out["train_visualization"],
                    step=step,
                    output_dir=Path(visualization_output_dir),
                    task=_first_sample_text(raw_batch["tasks"]),
                    language_goal=_first_sample_text(raw_batch["lang_goal"]),
                    save_png=visualization_save_png,
                    writer=writer,
                    write_tensorboard=visualization_tensorboard,
                )
            if wandb_run is not None:
                wandb_metrics = {
                    f'train/{key}': value
                    for key, value in metrics.items()
                }
                wandb_metrics['train/learning_rate'] = (
                    agent._optimizer.param_groups[0]['lr']
                )
                wandb_run.log(wandb_metrics, step=step)

            report_training_progress(progress, metrics, step=step, epoch=epoch,
                iteration=iteration, learning_rate=agent._optimizer.param_groups[0]['lr'],
                print_line=(loss_print_interval > 0 and (
                    iteration % loss_print_interval == 0 or iteration == training_iterations - 1)))
    return log


def train_with_accumulation(
    agent,
    dataset,
    optimizer_steps,
    epoch,
    gradient_accumulation_steps,
    global_step_offset=0,
    rank=0,
    writer=None,
    wandb_run=None,
    loss_print_interval=10,
    visualization_enabled=False,
    visualization_interval=500,
    visualization_output_dir=None,
    visualization_save_png=True,
    visualization_tensorboard=True,
):
    agent.train()
    data_iter = iter(dataset)
    progress = tqdm.tqdm(
        range(optimizer_steps), disable=(rank != 0), position=0, leave=True, desc='train', dynamic_ncols=True
    )

    for optimizer_step_index in progress:
        agent.zero_grad()
        metric_totals = defaultdict(float)
        metric_counts = defaultdict(int)
        global_step = global_step_offset + optimizer_step_index
        capture_visualization = (
            rank == 0
            and visualization_due(
                visualization_enabled,
                visualization_interval,
                global_step,
            )
        )
        visualization_payload = None
        visualization_batch = None

        for micro_step in range(gradient_accumulation_steps):
            raw_batch = next(data_iter)
            batch = {
                key: value.to(agent._device)
                for key, value in raw_batch.items()
                if type(value) == torch.Tensor
            }
            batch['tasks'] = raw_batch['tasks']
            batch['lang_goal'] = raw_batch['lang_goal']

            synchronize = micro_step == gradient_accumulation_steps - 1
            if isinstance(agent._network, DDP) and not synchronize:
                sync_context = agent._network.no_sync()
            else:
                sync_context = nullcontext()

            with sync_context:
                out = agent.update(
                    replay_sample=batch,
                    backprop=True,
                    reset_log=(optimizer_step_index == 0 and micro_step == 0),
                    loss_scale=1.0 / gradient_accumulation_steps,
                    reset_gradients=False,
                    step_optimizer=False,
                    return_visualization=(
                        capture_visualization
                        and micro_step == gradient_accumulation_steps - 1
                    ),
                )
            if "train_visualization" in out:
                visualization_payload = out["train_visualization"]
                visualization_batch = raw_batch

            for key, value in _scalar_metrics(out).items():
                metric_totals[key] += value
                metric_counts[key] += 1

        agent.optimizer_step()
        metrics = {
            key: total / metric_counts[key]
            for key, total in metric_totals.items()
        }
        if rank == 0:
            if writer is not None:
                for key, value in metrics.items():
                    writer.add_scalar(f'train/{key}', value, global_step)
                writer.add_scalar(
                    'train/learning_rate',
                    agent._optimizer.param_groups[0]['lr'],
                    global_step,
                )
                writer.add_scalar(
                    'system/max_memory_allocated_gib',
                    torch.cuda.max_memory_allocated(agent._device) / (1024 ** 3),
                    global_step,
                )
            if capture_visualization:
                if visualization_payload is None or visualization_batch is None:
                    raise RuntimeError(
                        "Training visualization was requested but not returned"
                    )
                record_training_visualization(
                    visualization_payload,
                    step=global_step,
                    output_dir=Path(visualization_output_dir),
                    task=_first_sample_text(visualization_batch["tasks"]),
                    language_goal=_first_sample_text(
                        visualization_batch["lang_goal"]
                    ),
                    save_png=visualization_save_png,
                    writer=writer,
                    write_tensorboard=visualization_tensorboard,
                )
            if wandb_run is not None:
                wandb_metrics = {
                    f'train/{key}': value for key, value in metrics.items()
                }
                wandb_metrics['train/learning_rate'] = (
                    agent._optimizer.param_groups[0]['lr']
                )
                wandb_metrics['system/max_memory_allocated_gib'] = (
                    torch.cuda.max_memory_allocated(agent._device) / (1024 ** 3)
                )
                wandb_run.log(wandb_metrics, step=global_step)

            report_training_progress(progress, metrics, step=global_step, epoch=epoch,
                iteration=optimizer_step_index, learning_rate=agent._optimizer.param_groups[0]['lr'],
                print_line=(loss_print_interval > 0 and (
                    global_step % loss_print_interval == 0 or optimizer_step_index == optimizer_steps - 1)))

    return global_step_offset + optimizer_steps

def save_agent(
    agent, path, epoch, optimizer_step=None, include_optimizer=False,
    semantic_contract=None,
):
    model = agent._network

    if isinstance(model, DDP):
        model_state = model.module.state_dict()
    else:
        model_state = model.state_dict()

    checkpoint = {
        "epoch": epoch,
        "model_state": model_state,
    }
    conditioning_model = model.module if isinstance(model, DDP) else model
    checkpoint['object_predictor_type'] = str(getattr(
        conditioning_model, 'object_slot_predictor_type', 'slots',
    ))
    checkpoint['object_conditioning'] = {
        'shared_action_features': bool(getattr(conditioning_model, 'object_conditioning_shared_action_features', False)),
        'use_context': bool(getattr(conditioning_model, 'object_conditioning_use_context', False)),
        'supervise_mixed_role_maps': bool(getattr(conditioning_model, 'object_conditioning_supervise_mixed_role_maps', False)),
        'inherit_coarse_roles': bool(getattr(conditioning_model, 'object_conditioning_inherit_coarse_roles', False)),
        'preserve_role_tokens': bool(getattr(conditioning_model, 'object_conditioning_preserve_role_tokens', False)),
        'refine_role_masks': bool(getattr(conditioning_model, 'object_conditioning_refine_role_masks', False)),
        'refine_local_query': bool(getattr(conditioning_model, 'object_conditioning_refine_local_query', False)),
        'refine_heatmap_residual': bool(getattr(conditioning_model, 'object_conditioning_refine_heatmap_residual', False)),
        'refine_relocalize': bool(getattr(conditioning_model, 'object_conditioning_refine_relocalize', False)),
        'soft_coarse_queries': bool(getattr(conditioning_model, 'object_conditioning_soft_coarse_queries', False)),
        'soft_coarse_null_renorm': bool(getattr(conditioning_model, 'object_conditioning_soft_coarse_null_renorm', False)),
        'refine_mask_detach': bool(getattr(conditioning_model, 'object_conditioning_refine_mask_detach', False)),
    }
    if checkpoint['object_conditioning']['refine_heatmap_residual']:
        from bridgevla.models.refine_role_masks import HEATMAP_FUSION_VERSION
        checkpoint['object_conditioning']['refine_heatmap_fusion'] = HEATMAP_FUSION_VERSION
    if semantic_contract is not None:
        checkpoint['semantic_contract'] = dict(semantic_contract)
    if optimizer_step is not None:
        checkpoint['optimizer_step'] = int(optimizer_step)
    if include_optimizer:
        checkpoint["optimizer_state"] = agent._optimizer.state_dict()

    # Keep the previous checkpoint intact if the process is interrupted while
    # writing the new one.
    tmp_path = f"{path}.tmp"
    torch.save(checkpoint, tmp_path)
    os.replace(tmp_path, path)


def load_training_checkpoint(agent, path, semantic_contract=None):
    checkpoint = torch.load(path, map_location="cpu")
    model = agent._network

    if isinstance(model, DDP):
        model = model.module

    expected_predictor_type = str(getattr(model, 'object_slot_predictor_type', 'slots'))
    stored_predictor_type = str(checkpoint.get('object_predictor_type', 'slots'))
    if stored_predictor_type != expected_predictor_type:
        raise RuntimeError(
            'Object predictor type changed from '
            f'{stored_predictor_type!r} to {expected_predictor_type!r}; '
            'initialize with --init_checkpoint instead of restoring an '
            'incompatible optimizer with --resume_checkpoint.'
        )

    expected_conditioning = {
        'shared_action_features': bool(getattr(model, 'object_conditioning_shared_action_features', False)),
        'use_context': bool(getattr(model, 'object_conditioning_use_context', False)),
        'supervise_mixed_role_maps': bool(getattr(model, 'object_conditioning_supervise_mixed_role_maps', False)),
        'inherit_coarse_roles': bool(getattr(model, 'object_conditioning_inherit_coarse_roles', False)),
        'preserve_role_tokens': bool(getattr(model, 'object_conditioning_preserve_role_tokens', False)),
        'refine_role_masks': bool(getattr(model, 'object_conditioning_refine_role_masks', False)),
        'refine_local_query': bool(getattr(model, 'object_conditioning_refine_local_query', False)),
        'refine_heatmap_residual': bool(getattr(model, 'object_conditioning_refine_heatmap_residual', False)),
        'refine_relocalize': bool(getattr(model, 'object_conditioning_refine_relocalize', False)),
        'soft_coarse_queries': bool(getattr(model, 'object_conditioning_soft_coarse_queries', False)),
        'soft_coarse_null_renorm': bool(getattr(model, 'object_conditioning_soft_coarse_null_renorm', False)),
        'refine_mask_detach': bool(getattr(model, 'object_conditioning_refine_mask_detach', False)),
    }
    stored_conditioning = checkpoint.get('object_conditioning', {})
    if not isinstance(stored_conditioning, dict):
        raise RuntimeError('Invalid checkpoint object_conditioning metadata.')
    # New keys absent from an older checkpoint mean the historical False path.
    # Mixed-map supervision changes only the objective, not routing/parameters;
    # it may be toggled while resuming an otherwise compatible optimizer.
    routing_keys = (
        'shared_action_features', 'use_context',
        'inherit_coarse_roles', 'preserve_role_tokens',
        'refine_role_masks', 'refine_local_query', 'refine_heatmap_residual', 'refine_relocalize',
        'soft_coarse_queries', 'soft_coarse_null_renorm',
    )
    routing_changed = any(
        bool(stored_conditioning.get(key, False)) != expected_conditioning[key]
        for key in routing_keys
    )
    if expected_conditioning['refine_heatmap_residual']:
        from bridgevla.models.refine_role_masks import HEATMAP_FUSION_VERSION
        routing_changed |= stored_conditioning.get('refine_heatmap_fusion') != HEATMAP_FUSION_VERSION
    if routing_changed:
        raise RuntimeError(
            'Object conditioning changed; initialize with --init_checkpoint '
            'instead of restoring an incompatible optimizer with --resume_checkpoint.'
        )
    if semantic_contract is not None:
        validate_semantic_contract(
            checkpoint.get('semantic_contract'), semantic_contract,
            source=path,
        )

    model_state, removed_fusion_keys = strip_deprecated_oracle_fusion_state(
        checkpoint["model_state"]
    )
    if removed_fusion_keys:
        raise RuntimeError(
            'This checkpoint contains removed post-hoc Oracle fusion weights '
            'and its optimizer state no longer matches the adapter-only model. '
            'Load it with --init_checkpoint instead of --resume_checkpoint.'
        )
    model.load_state_dict(model_state)

    optimizer_state = checkpoint.get("optimizer_state")
    if optimizer_state is None:
        print(
            "WARNING: the checkpoint has no optimizer state; "
            "model weights were restored but the optimizer starts fresh.",
            flush=True,
        )
    else:
        agent._optimizer.load_state_dict(optimizer_state)

    checkpoint_epoch = int(checkpoint["epoch"])
    print(f"Resumed training from {path} (completed epoch {checkpoint_epoch}).", flush=True)
    optimizer_step = checkpoint.get('optimizer_step')
    return checkpoint_epoch + 1, optimizer_step


def load_initial_model_checkpoint(agent, path):
    """Initialize O2 from a baseline model without restoring its optimizer."""
    checkpoint = torch.load(path, map_location='cpu')
    model = agent._network
    if isinstance(model, DDP):
        model = model.module
    model_state, removed_fusion_keys = strip_deprecated_oracle_fusion_state(
        checkpoint['model_state']
    )
    stored_predictor_type = str(checkpoint.get('object_predictor_type', 'slots'))
    target_predictor_type = str(getattr(model, 'object_slot_predictor_type', 'slots'))
    if stored_predictor_type != target_predictor_type:
        # Role-query and unordered-slot heads have incompatible query/head
        # semantics, while the adapter consumes those different role tokens.
        # Retain BridgeVLA backbone/action weights, but reinitialize both
        # object components together. strict=False cannot load shape-mismatched
        # tensors sharing the same key, so remove them before loading.
        predictor_keys = [key for key in model_state
                          if 'object_slot_predictor' in key or 'refine_role_mask_head' in key]
        adapter_keys = [key for key in model_state if 'oracle_prior_feature_adapter' in key]
        model_state = {
            key: value for key, value in model_state.items()
            if key not in predictor_keys and key not in adapter_keys
        }
        print(
            'WARNING: object predictor architecture changed '
            f'{stored_predictor_type!r} -> {target_predictor_type!r}; '
            f'reinitialized {len(predictor_keys)} predictor and '
            f'{len(adapter_keys)} adapter tensors while retaining BridgeVLA '
            'backbone/action weights.',
            flush=True,
        )
    model_state, renamed_keys = remap_paligemma_state_dict(model_state, model.state_dict())
    if renamed_keys:
        print(f'PaliGemma initialization compatibility: remapped {len(renamed_keys)} parameter keys '
              '(tensor values unchanged; optimizer not loaded).', flush=True)
    incompatible = model.load_state_dict(model_state, strict=False)
    unexpected = list(incompatible.unexpected_keys)
    disallowed_missing = [
        key for key in incompatible.missing_keys
        if 'oracle_prior_' not in key
        and 'object_slot_predictor' not in key
        and 'refine_role_mask_head' not in key
        and not key.endswith('language_model.lm_head.weight')
    ]
    if unexpected or disallowed_missing:
        raise RuntimeError(
            'Baseline checkpoint is incompatible with O2 initialization: '
            f'missing={disallowed_missing}, unexpected={unexpected}'
        )
    if removed_fusion_keys:
        print(
            'WARNING: ignored deprecated post-hoc Oracle fusion weights '
            f'({len(removed_fusion_keys)} tensors).',
            flush=True,
        )
    print(
        f'Initialized model weights from baseline checkpoint: {path}',
        flush=True,
    )



def get_tasks(exp_cfg):
    parsed_tasks = exp_cfg.tasks.split(",")
    if parsed_tasks[0] == "all":
        tasks = RLBENCH_TASKS
    else:
        tasks = parsed_tasks
    return tasks



def get_time():
    import datetime
    now = datetime.datetime.now()
    month = now.month
    day = now.day
    hour = now.hour
    minute = now.minute
    #  'MM-DD-HH-MM'
    folder_name = f"{month:02d}_{day:02d}_{hour:02d}_{minute:02d}"
    return folder_name


def get_logdir(cmd_args, exp_cfg,dist):
    if cmd_args.resume_checkpoint:
        log_dir = os.path.dirname(os.path.abspath(cmd_args.resume_checkpoint))
        if dist.get_rank() == 0:
            os.makedirs(log_dir, exist_ok=True)
        return log_dir

    log_dir = os.path.join(cmd_args.log_dir,"train" ,exp_cfg.exp_id,cmd_args.exp_note)
    if cmd_args.debug==True:
        log_dir = os.path.join(log_dir,"debug")

    if dist.get_rank() == 0:
        os.makedirs(log_dir, exist_ok=True)
    trial_time=get_time()
    log_dir = os.path.join(log_dir,f"{trial_time}")
    if dist.get_rank() == 0:
        os.makedirs(log_dir, exist_ok=True)
    return log_dir


def dump_log(exp_cfg, mvt_cfg, cmd_args, log_dir):
    with open(f"{log_dir}/exp_cfg.yaml", "w") as yaml_file:
        with redirect_stdout(yaml_file):
            print(exp_cfg.dump())

    with open(f"{log_dir}/mvt_cfg.yaml", "w") as yaml_file:
        with redirect_stdout(yaml_file):
            print(mvt_cfg.dump())

    args = cmd_args.__dict__
    with open(f"{log_dir}/args.yaml", "w") as yaml_file:
        yaml.dump(args, yaml_file)



def setup_distributed(backend="nccl", port=None):
    """Initialize distributed training environment.
    support both slurm and torch.distributed.launch
    see torch.distributed.init_process_group() for more details
    """
    num_gpus = torch.cuda.device_count()

    if "SLURM_JOB_ID" in os.environ:
        rank = int(os.environ["SLURM_PROCID"])
        world_size = int(os.environ["SLURM_NTASKS"])
        node_list = os.environ["SLURM_NODELIST"]
        addr = subprocess.getoutput(f"scontrol show hostname {node_list} | head -n1")
        # specify master port
        if port is not None:
            os.environ["MASTER_PORT"] = str(port)
        elif "MASTER_PORT" not in os.environ:
            # os.environ["MASTER_PORT"] = "29566"
            os.environ["MASTER_PORT"] = str(29567 + num_gpus)
        if "MASTER_ADDR" not in os.environ:
            os.environ["MASTER_ADDR"] = addr
        os.environ["WORLD_SIZE"] = str(world_size)
        os.environ["LOCAL_RANK"] = str(rank % num_gpus)
        os.environ["RANK"] = str(rank)
    else:
        if os.getenv('DEBUG', 'false').lower() == 'true':
            print("Can not find RANK and WORLD_SIZE, Debug Mode")
            os.environ["RANK"] = "0"
            os.environ["WORLD_SIZE"] = "1"
            os.environ["MASTER_ADDR"] = "127.0.0.1"
            os.environ["MASTER_PORT"] = "9001"
            os.environ["LOCAL_RANK"] = "0"
            rank = int(os.environ["RANK"])
            world_size = int(os.environ["WORLD_SIZE"])
        else:
            rank = int(os.environ["RANK"])
            world_size = int(os.environ["WORLD_SIZE"])
    
    dist.init_process_group(
        backend=backend,
        world_size=world_size,
        rank=rank,
    )



def set_training_seed(seed, rank):
    rank_seed = int(seed) + int(rank)
    random.seed(rank_seed)
    np.random.seed(rank_seed)
    torch.manual_seed(rank_seed)
    torch.cuda.manual_seed_all(rank_seed)


def freeze_backbone_modules(
    backbone, freeze_vision_tower, freeze_language_model=False,
    freeze_gemma_prefix_layers=0, freeze_multimodal_projector=False, *,
    freeze_backbone_prefix_layers=0,
):
    if getattr(backbone.mvt1, 'backbone_type', 'paligemma') == 'smolvlm2':
        from bridgevla.mvt.smolvlm import freeze_modules

        trainable_before = sum(parameter.numel() for parameter in backbone.parameters() if parameter.requires_grad)
        freeze_modules(backbone.mvt1.model, vision=freeze_vision_tower, language=freeze_language_model,
                       projector=freeze_multimodal_projector, prefix_layers=freeze_backbone_prefix_layers)
        trainable_after = sum(parameter.numel() for parameter in backbone.parameters() if parameter.requires_grad)
        return trainable_before - trainable_after

    from bridgevla.utils.paligemma_compat import gemma_decoder, paligemma_component
    freeze_names = ['lm_head', 'embed_tokens']
    if freeze_vision_tower:
        freeze_names.append('vision_tower')
    if freeze_language_model:
        freeze_names.append('language_model')

    frozen = 0
    for name, parameter in backbone.named_parameters():
        if any(freeze_name in name for freeze_name in freeze_names):
            if parameter.requires_grad:
                parameter.requires_grad = False
                frozen += parameter.numel()

    gemma_layers = gemma_decoder(backbone.mvt1.model).layers
    prefix_layers = int(freeze_gemma_prefix_layers)
    if not 0 <= prefix_layers <= len(gemma_layers):
        raise ValueError(
            'freeze_gemma_prefix_layers must be between 0 and '
            f'{len(gemma_layers)}, got {prefix_layers}'
        )
    for layer in gemma_layers[:prefix_layers]:
        for parameter in layer.parameters():
            if parameter.requires_grad:
                parameter.requires_grad = False
                frozen += parameter.numel()
    if freeze_multimodal_projector:
        for parameter in paligemma_component(backbone.mvt1.model, 'multi_modal_projector').parameters():
            if parameter.requires_grad:
                parameter.requires_grad = False
                frozen += parameter.numel()
    return frozen


def experiment(cmd_args):
    if cmd_args.loss_print_interval < 0:
        raise ValueError('--loss_print_interval must be >= 0')
    if cmd_args.tensorboard_flush_secs <= 0:
        raise ValueError('--tensorboard_flush_secs must be > 0')
    if cmd_args.init_checkpoint and cmd_args.resume_checkpoint:
        raise ValueError(
            '--init_checkpoint and --resume_checkpoint are mutually exclusive.'
        )
    if (
        cmd_args.train_oracle_adapter_only
        and not (cmd_args.init_checkpoint or cmd_args.resume_checkpoint)
    ):
        raise ValueError(
            'Oracle-only training requires --init_checkpoint with a trained '
            'baseline, or --resume_checkpoint with an O2 checkpoint.'
        )

    setup_distributed()
    local_rank = int(os.environ["LOCAL_RANK"])
    device_id = f"cuda:{local_rank}"
    torch.cuda.set_device(device_id)
    exp_cfg = exp_cfg_mod.get_cfg_defaults()

    if cmd_args.exp_cfg_path != "":
        exp_cfg.merge_from_file(cmd_args.exp_cfg_path)
    if cmd_args.exp_cfg_opts != "":
        exp_cfg.merge_from_list(cmd_args.exp_cfg_opts.split(" "))

    mvt_cfg = mvt_cfg_mod.get_cfg_defaults()
    if cmd_args.mvt_cfg_path != "":
        mvt_cfg.merge_from_file(cmd_args.mvt_cfg_path)
    if cmd_args.mvt_cfg_opts != "":
        mvt_cfg.merge_from_list(cmd_args.mvt_cfg_opts.split(" "))
    smolvlm2 = validate_rlbench_backbone(exp_cfg, mvt_cfg) == 'smolvlm2'

    exp_cfg.epochs = resolve_training_epochs(exp_cfg.epochs, cmd_args.epochs)
    cmd_args.epochs = exp_cfg.epochs

    cmd_args.freeze_vision_tower = (
        cmd_args.freeze_vision_tower or exp_cfg.freeze_vision_tower
    )
    ddp = int(os.environ['WORLD_SIZE']) > 1
    print(f"Total devices: {dist.get_world_size()}")
    if ddp:
        print(f"Running DDP on rank {dist.get_rank()}.")

    old_exp_cfg_peract_lr = exp_cfg.peract.lr
    old_exp_cfg_exp_id = exp_cfg.exp_id
    
    if cmd_args.exp_cfg_opts != "":
        exp_cfg.exp_id += f"_{cmd_args.exp_cfg_opts}"
    if cmd_args.mvt_cfg_opts != "":
        exp_cfg.exp_id += f"_{cmd_args.mvt_cfg_opts}"
    object_prior_mode = resolve_object_prior_mode(
        exp_cfg.rvt.object_prior_mode,
        exp_cfg.rvt.oracle_prior_mode,
    )
    if exp_cfg.use_oracle_objects and exp_cfg.use_predicted_objects:
        raise ValueError(
            'use_oracle_objects and use_predicted_objects are mutually exclusive'
        )
    if object_prior_mode == 'o2_gt_instance' and not exp_cfg.use_oracle_objects:
        raise ValueError('GT object mode requires use_oracle_objects=True')
    if object_prior_mode == 'o2_internal_slots':
        if not exp_cfg.use_oracle_objects:
            raise ValueError(
                'Internal slot training requires Oracle objects as labels'
            )
        if exp_cfg.use_predicted_objects:
            raise ValueError('Internal slots do not consume predicted replay fields')
        if not exp_cfg.object_slots.enabled:
            raise ValueError('Internal slot mode requires object_slots.enabled=True')
        if not exp_cfg.rvt.oracle_prior_relation:
            raise ValueError('Internal slots require oracle_prior_relation=True')
        if not exp_cfg.oracle_relation_gated_adapter:
            raise ValueError('Internal slots require the relation-gated adapter')
        if exp_cfg.oracle_prior_adapter_rank <= 0:
            raise ValueError('Internal slots require adapter rank > 0')
    elif exp_cfg.object_slots.enabled:
        raise ValueError(
            'object_slots.enabled=True requires object_prior_mode=o2_internal_slots'
        )
    if (
        object_prior_mode == 'o2_predicted_relation'
        and not exp_cfg.use_predicted_objects
    ):
        raise ValueError(
            'Predicted relation mode requires use_predicted_objects=True'
        )
    if (
        object_prior_mode == 'o2_predicted_relation'
        and not exp_cfg.rvt.oracle_prior_relation
    ):
        raise ValueError(
            'Predicted Target/Reference mode requires oracle_prior_relation=True'
        )
    if object_prior_mode == 'none' and (
        exp_cfg.use_oracle_objects or exp_cfg.use_predicted_objects
    ):
        raise ValueError('Object replay fields are enabled but object mode is none')
    uses_object_replay = (
        exp_cfg.use_oracle_objects or exp_cfg.use_predicted_objects
    )
    if uses_object_replay and not cmd_args.train_replay_storage_dir:
        raise ValueError(
            'Object-prior training requires an explicit '
            '--train_replay_storage_dir pointing to the augmented replay root'
        )
    train_replay_storage_dir = os.path.abspath(
        os.path.expanduser(
            cmd_args.train_replay_storage_dir or TRAIN_REPLAY_STORAGE_DIR
        )
    )
    if (
        uses_object_replay
        and not os.path.isdir(train_replay_storage_dir)
    ):
        raise FileNotFoundError(
            'Object replay root does not exist: '
            f'{train_replay_storage_dir}'
        )
    semantic_contract = None
    if exp_cfg.oracle_semantic_audit:
        if not exp_cfg.use_oracle_objects:
            raise ValueError('oracle_semantic_audit requires Oracle GT input')
        if not exp_cfg.oracle_semantic_contract.enforce:
            raise ValueError(
                'oracle_semantic_audit requires '
                'oracle_semantic_contract.enforce=True; legacy semantic '
                'configs cannot guarantee matched train/eval inputs.'
            )
        semantic_contract = _validate_semantic_replay_schema(
            train_replay_storage_dir,
            exp_cfg.oracle_semantic_contract,
            exp_cfg.oracle_num_points,
        )
        if semantic_contract is not None:
            exp_cfg.oracle_semantic_contract.role_config_sha256 = (
                semantic_contract['role_config_sha256']
            )
            print(
                'Verified semantic train/eval contract: '
                f"phase={semantic_contract['phase_source']}, "
                f"points={semantic_contract['num_points']}, "
                f"role_sha256={semantic_contract['role_config_sha256'][:12]}",
                flush=True,
            )
    if exp_cfg.use_predicted_objects:
        if cmd_args.refresh_replay:
            raise ValueError(
                'Predicted-object replay is produced externally; do not use '
                '--refresh_replay'
            )
        _validate_predicted_replay_schema(
            train_replay_storage_dir, exp_cfg.predicted_object_num_points,
        )
    reduced_hardware_mode = exp_cfg.global_batch_size > 0
    if reduced_hardware_mode and exp_cfg.checkpoint_every_epochs <= 0:
        raise ValueError('checkpoint_every_epochs must be > 0')
    visualization_cfg = exp_cfg.train_visualization
    if visualization_cfg.enabled:
        if visualization_cfg.interval <= 0:
            raise ValueError('train_visualization.interval must be > 0')
        if not (
            visualization_cfg.save_png
            or visualization_cfg.tensorboard
        ):
            raise ValueError(
                'Training visualization requires save_png or tensorboard'
            )
        if (
            visualization_cfg.tensorboard
            and cmd_args.log_backend != 'tensorboard'
        ):
            raise ValueError(
                'train_visualization.tensorboard=True requires '
                '--log_backend tensorboard'
            )
    if should_disable_rgc_loss(
        cmd_args.train_oracle_adapter_only,
        exp_cfg.oracle_adapter_translation_only,
    ):
        exp_cfg.peract.add_rgc_loss = False
        if local_rank == 0:
            print(
                'Disable R/G/C losses: Oracle-only trainable modules affect '
                'translation only.',
                flush=True,
            )
    elif (
        cmd_args.train_oracle_adapter_only
        and exp_cfg.peract.add_rgc_loss
        and not exp_cfg.oracle_adapter_translation_only
        and local_rank == 0
    ):
        print(
            'Enable joint Oracle action losses: translation, rotation, '
            'gripper, and collision update the Adapter; original action '
            'heads remain frozen.',
            flush=True,
        )
    exp_cfg.freeze()
    if reduced_hardware_mode:
        set_training_seed(exp_cfg.seed, dist.get_rank())

    BATCH_SIZE_TRAIN = exp_cfg.bs
    batch_plan = build_batch_plan(
        per_device_batch_size=exp_cfg.bs,
        world_size=dist.get_world_size(),
        target_global_batch_size=exp_cfg.global_batch_size,
    )
    OPTIMIZER_STEPS_PER_EPOCH = optimizer_steps_per_epoch(
        exp_cfg.train_iter, batch_plan.target_global_batch_size
    )
    if local_rank == 0:
        print(f"dict(exp_cfg)={dict(exp_cfg)}")
        if object_prior_mode == 'o2_internal_slots' and exp_cfg.object_slots.predictor_type == 'role_queries':
            print(
                'T/R separation: visibility-checked cross-role BCE; '
                f'coarse_weight={exp_cfg.rvt.object_slot_diversity_loss_weight}; '
                f'refine_weight={exp_cfg.rvt.object_refine_diversity_loss_weight}; '
                f'refine_head={exp_cfg.object_conditioning.refine_role_masks}. '
                f'heatmap_residual={exp_cfg.object_conditioning.refine_heatmap_residual}. '
                'One visible role can supervise the other known role; '
                'no exclusive visible anchors => zero loss.',
                flush=True,
            )
        print(f"BATCH_SIZE_TRAIN={BATCH_SIZE_TRAIN}")
        print(
            "Batch plan: "
            f"micro_global={batch_plan.micro_global_batch_size}, "
            f"target_global={batch_plan.target_global_batch_size}, "
            "gradient_accumulation_steps="
            f"{batch_plan.gradient_accumulation_steps}, "
            f"optimizer_steps_per_epoch={OPTIMIZER_STEPS_PER_EPOCH}"
        )

    NUM_TRAIN = 100

    EPOCHS = exp_cfg.epochs

    data_folder=DATA_FOLDER        
    log_dir = get_logdir(cmd_args, exp_cfg,dist)
    visualization_output_dir = Path(visualization_cfg.output_dir)
    if not visualization_output_dir.is_absolute():
        visualization_output_dir = Path(log_dir) / visualization_output_dir
    visualization_kwargs = {
        'visualization_enabled': visualization_cfg.enabled,
        'visualization_interval': visualization_cfg.interval,
        'visualization_output_dir': visualization_output_dir,
        'visualization_save_png': visualization_cfg.save_png,
        'visualization_tensorboard': visualization_cfg.tensorboard,
    }
    if local_rank == 0 and visualization_cfg.enabled:
        print(
            'Training visualization: '
            f'every {visualization_cfg.interval} optimizer steps; '
            f'png={visualization_cfg.save_png}; '
            f'tensorboard={visualization_cfg.tensorboard}; '
            f'output={visualization_output_dir}',
            flush=True,
        )
    tasks = get_tasks(exp_cfg)
    if local_rank == 0:
        print(
            f'Train replay storage: {train_replay_storage_dir}',
            flush=True,
        )
        print(
            f'DataLoader: num_workers={exp_cfg.num_workers}, '
            f'pin_memory={exp_cfg.pin_memory}',
            flush=True,
        )
    print("Training on {} tasks: {}".format(len(tasks), tasks))
    t_start = time.time()
    get_dataset_func = lambda: get_dataset(
        tasks,
        BATCH_SIZE_TRAIN,
        None,
        train_replay_storage_dir,
        None,
        data_folder,
        NUM_TRAIN,
        None,
        cmd_args.refresh_replay,
        device_id,
        num_workers=exp_cfg.num_workers,
        pin_memory=exp_cfg.pin_memory,
        only_train=True,
        sample_distribution_mode=exp_cfg.sample_distribution_mode,
        use_oracle_objects=exp_cfg.use_oracle_objects,
        oracle_max_objects=exp_cfg.oracle_max_objects,
        oracle_num_points=exp_cfg.oracle_num_points,
        use_predicted_objects=exp_cfg.use_predicted_objects,
        predicted_object_num_points=exp_cfg.predicted_object_num_points,
    )
    train_dataset, _ = get_dataset_func()
    t_end = time.time()
    if local_rank== 0:
        print("Created Dataset. Time Cost: {} minutes".format((t_end - t_start) / 60.0))

    mvt_cfg.feat_dim = get_num_feat(exp_cfg.peract)
    mvt_cfg.freeze()

    # for maintaining backward compatibility
    assert mvt_cfg.num_rot == exp_cfg.peract.num_rotation_classes, print(
        mvt_cfg.num_rot, exp_cfg.peract.num_rotation_classes
    )

    backbone = MVT(
        renderer_device=device_id,
        load_pretrain=cmd_args.load_pretrain,
        pretrain_path=cmd_args.pretrain_path,
        flash_attention_2=exp_cfg.flash_attention_2,
        oracle_prior_adapter_rank=exp_cfg.oracle_prior_adapter_rank,
        oracle_prior_relation=exp_cfg.rvt.oracle_prior_relation,
        oracle_relation_gated_adapter=exp_cfg.oracle_relation_gated_adapter,
        oracle_adapter_translation_only=(
            exp_cfg.oracle_adapter_translation_only
        ),
        oracle_relation_anchor_rank=exp_cfg.oracle_relation_anchor_rank,
        object_conditioning_shared_action_features=exp_cfg.object_conditioning.shared_action_features,
        object_conditioning_use_context=exp_cfg.object_conditioning.use_context,
        object_conditioning_supervise_mixed_role_maps=exp_cfg.object_conditioning.supervise_mixed_role_maps,
        object_conditioning_inherit_coarse_roles=exp_cfg.object_conditioning.inherit_coarse_roles,
        object_conditioning_preserve_role_tokens=exp_cfg.object_conditioning.preserve_role_tokens,
        object_conditioning_refine_role_masks=exp_cfg.object_conditioning.refine_role_masks,
        object_conditioning_refine_local_query=exp_cfg.object_conditioning.refine_local_query,
        object_conditioning_refine_heatmap_residual=exp_cfg.object_conditioning.refine_heatmap_residual,
        object_conditioning_refine_relocalize=exp_cfg.object_conditioning.refine_relocalize,
        object_conditioning_refine_hint_dropout=exp_cfg.object_conditioning.refine_hint_dropout,
        object_conditioning_soft_coarse_queries=exp_cfg.object_conditioning.soft_coarse_queries,
        object_conditioning_soft_coarse_null_renorm=exp_cfg.object_conditioning.soft_coarse_null_renorm,
        object_conditioning_refine_mask_detach=exp_cfg.object_conditioning.refine_mask_detach,
        object_slots_enabled=exp_cfg.object_slots.enabled,
        object_slot_num_slots=exp_cfg.object_slots.num_slots,
        object_slot_predictor_type=exp_cfg.object_slots.predictor_type,
        object_slot_dim=exp_cfg.object_slots.slot_dim,
        object_slot_decoder_layers=exp_cfg.object_slots.decoder_layers,
        object_slot_num_heads=exp_cfg.object_slots.num_heads,
        object_slot_point_samples=exp_cfg.object_slots.point_samples,
        object_slot_confidence_threshold=(
            exp_cfg.rvt.object_prediction_confidence_threshold
        ),
        **mvt_cfg,
    )
    expected_oracle_params = None
    if cmd_args.train_oracle_adapter_only:
        if object_prior_mode == 'none':
            raise ValueError(
                '--train_object_adapter_only requires an object-prior mode.'
            )
        if exp_cfg.oracle_prior_adapter_rank <= 0:
            raise ValueError(
                '--train_oracle_adapter_only requires adapter rank > 0.'
            )
        oracle_params = freeze_for_oracle_adaptation(backbone)
        expected_oracle_params = oracle_params
        print(
            'Freeze original BridgeVLA; train configured object modules: '
            f'{oracle_params:,} parameters ({oracle_params / 1e6:.3f}M)'
        )
    if exp_cfg.efficient_paligemma_forward:
        backbone.mvt1.enable_efficient_paligemma_forward()
    if exp_cfg.gpu_paligemma_preprocessing:
        backbone.mvt1.enable_gpu_paligemma_preprocessing()
    if exp_cfg.gradient_checkpointing:
        backbone.mvt1.enable_gradient_checkpointing()
    if reduced_hardware_mode or smolvlm2:
        frozen_params = freeze_backbone_modules(
            backbone, cmd_args.freeze_vision_tower,
            cmd_args.freeze_language_model,
            exp_cfg.freeze_gemma_prefix_layers,
            exp_cfg.freeze_multimodal_projector,
            freeze_backbone_prefix_layers=exp_cfg.freeze_backbone_prefix_layers,
        )
        prefix_layers = exp_cfg.freeze_backbone_prefix_layers if smolvlm2 else exp_cfg.freeze_gemma_prefix_layers
        language_name = 'SmolVLM2' if smolvlm2 else 'Gemma'
        if prefix_layers:
            print(f'Freeze first {prefix_layers} {language_name} layers')
        if exp_cfg.freeze_multimodal_projector:
            print('Freeze multimodal projector weights')
        if cmd_args.freeze_language_model:
            print(f'Freeze {language_name} language model')
        if cmd_args.freeze_vision_tower:
            print("Freeze vision tower")
        print(f"Frozen parameters: {frozen_params / 1e9:.2f} billion")
    backbone=backbone.to(local_rank)
    # if ddp:
    backbone = DDP(backbone, device_ids=[local_rank],find_unused_parameters=True)

    agent = bridgevla_agent.RVTAgent(
        network=backbone,
        image_resolution=[IMAGE_SIZE, IMAGE_SIZE],
        stage_two=mvt_cfg.stage_two,
        rot_ver=mvt_cfg.rot_ver,
        scene_bounds=SCENE_BOUNDS,
        cameras=CAMERAS,
        log_dir=f"{log_dir}/test_run/",
        **exp_cfg.peract,
        **exp_cfg.rvt,
    )

    if not (reduced_hardware_mode or smolvlm2):
        freeze_names = ["lm_head", "embed_tokens"]
        if cmd_args.freeze_vision_tower:
            freeze_names.append("vision_tower")
            print("Freeze vision tower")
        if cmd_args.freeze_language_model:
            freeze_names.append('language_model')
            print('Freeze Gemma language model')
        for name, module in agent._network.named_modules():
            for freeze_name in freeze_names:
                if freeze_name in name:
                    for param in module.parameters():
                        param.requires_grad = False
                    break

    total_params = sum(p.numel() for p in agent._network.parameters() if p.requires_grad)
    if (
        expected_oracle_params is not None
        and total_params != expected_oracle_params
    ):
        raise RuntimeError(
            'Oracle-only freeze changed unexpectedly: expected '
            f'{expected_oracle_params:,}, found {total_params:,} trainable.'
        )
    total_params_billion = total_params / 1e9
    print(
        f'Total trainable parameters: {total_params:,} '
        f'({total_params_billion:.6f} billion)'
    )


    agent.build(training=True, device=device_id)
    if cmd_args.init_checkpoint:
        if not os.path.isfile(cmd_args.init_checkpoint):
            raise FileNotFoundError(
                f'Initial checkpoint does not exist: {cmd_args.init_checkpoint}'
            )
        load_initial_model_checkpoint(agent, cmd_args.init_checkpoint)
    start_epoch = 0
    start_optimizer_step = 0
    if (
        dist.get_rank() == 0
        and reduced_hardware_mode
        and cmd_args.save_initial_checkpoint
        and not cmd_args.resume_checkpoint
    ):
        save_agent(
            agent,
            f'{log_dir}/model_step_0.pth',
            epoch=-1,
            optimizer_step=0,
            include_optimizer=cmd_args.save_optimizer_state,
            semantic_contract=semantic_contract,
        )
    dist.barrier()
    if cmd_args.resume_checkpoint:
        if not os.path.isfile(cmd_args.resume_checkpoint):
            raise FileNotFoundError(
                f"Resume checkpoint does not exist: {cmd_args.resume_checkpoint}"
            )
        start_epoch, checkpoint_step = load_training_checkpoint(
            agent, cmd_args.resume_checkpoint,
            semantic_contract=semantic_contract,
        )
        start_optimizer_step = (
            checkpoint_step
            if checkpoint_step is not None
            else start_epoch * OPTIMIZER_STEPS_PER_EPOCH
        )
    end_epoch = EPOCHS
    target_optimizer_steps = (
        exp_cfg.max_optimizer_steps
        if exp_cfg.max_optimizer_steps > 0
        else EPOCHS * OPTIMIZER_STEPS_PER_EPOCH
    )
    if start_optimizer_step >= target_optimizer_steps:
        raise ValueError(
            "Checkpoint has already reached the configured optimizer-step target: "
            f"{start_optimizer_step} >= {target_optimizer_steps}"
        )

    if dist.get_rank() == 0:
        ## logging unchanged values to reproduce the same setting
        temp1 = exp_cfg.peract.lr
        temp2 = exp_cfg.exp_id
        exp_cfg.defrost()
        exp_cfg.peract.lr = old_exp_cfg_peract_lr
        exp_cfg.exp_id = old_exp_cfg_exp_id
        dump_log(exp_cfg, mvt_cfg, cmd_args, log_dir)
        exp_cfg.peract.lr = temp1
        exp_cfg.exp_id = temp2
        exp_cfg.freeze()
    # Logging is rank-0 only. Backends are imported lazily so selecting one
    # backend does not require the other package.
    writer = None
    wandb_run = None
    if dist.get_rank() == 0:
        if cmd_args.log_backend == 'tensorboard':
            try:
                from torch.utils.tensorboard import SummaryWriter
            except ImportError as exc:
                raise RuntimeError(
                    'TensorBoard logging was selected but tensorboard is not '
                    'installed. Run: pip install tensorboard'
                ) from exc
            tensorboard_dir = os.path.join(log_dir, 'tensorboard')
            writer = SummaryWriter(
                log_dir=tensorboard_dir,
                flush_secs=cmd_args.tensorboard_flush_secs,
            )
            print(f'TensorBoard logs: {tensorboard_dir}', flush=True)
        elif cmd_args.log_backend == 'wandb':
            try:
                import wandb
            except ImportError as exc:
                raise RuntimeError(
                    'W&B logging was selected but wandb is not installed. '
                    'Run: pip install wandb'
                ) from exc
            wandb_kwargs = {
                'project': cmd_args.wandb_project,
                'name': os.path.basename(log_dir),
                'dir': log_dir,
                'mode': cmd_args.wandb_mode,
                'config': {
                    'exp_cfg': yaml.safe_load(exp_cfg.dump()),
                    'mvt_cfg': yaml.safe_load(mvt_cfg.dump()),
                },
            }
            if cmd_args.wandb_entity:
                wandb_kwargs['entity'] = cmd_args.wandb_entity
            wandb_run = wandb.init(**wandb_kwargs)
            print(
                f'W&B logging: project={cmd_args.wandb_project} '
                f'mode={cmd_args.wandb_mode}',
                flush=True,
            )
        else:
            print('Metric backend disabled; tqdm/text loss remains enabled.')

    print(
        f"Start training at optimizer step {start_optimizer_step}; "
        f"target={target_optimizer_steps}",
        flush=True,
    )
    i = start_epoch
    global_optimizer_step = start_optimizer_step
    while i < end_epoch and global_optimizer_step < target_optimizer_steps:

        print(f"Rank [{dist.get_rank()}], Epoch [{i}]: Training on train dataset")

        steps_this_epoch = min(
            OPTIMIZER_STEPS_PER_EPOCH,
            target_optimizer_steps - global_optimizer_step,
        )
        if reduced_hardware_mode:
            global_optimizer_step = train_with_accumulation(
                agent,
                train_dataset,
                steps_this_epoch,
                epoch=i,
                gradient_accumulation_steps=(
                    batch_plan.gradient_accumulation_steps
                ),
                global_step_offset=global_optimizer_step,
                rank=dist.get_rank(),
                writer=writer,
                wandb_run=wandb_run,
                loss_print_interval=cmd_args.loss_print_interval,
                **visualization_kwargs,
            )
        else:
            train(
                agent,
                train_dataset,
                steps_this_epoch,
                epoch=i,
                rank=dist.get_rank(),
                writer=writer,
                wandb_run=wandb_run,
                loss_print_interval=cmd_args.loss_print_interval,
                **visualization_kwargs,
            )
            global_optimizer_step += steps_this_epoch

        if reduced_hardware_mode:
            should_save = (
                (i + 1) % exp_cfg.checkpoint_every_epochs == 0
                or i == end_epoch - 1
                or global_optimizer_step == target_optimizer_steps
            )
        else:
            should_save = i % 10 == 0 or i == end_epoch - 1
        if dist.get_rank() == 0 and should_save:
            save_agent(
                agent,
                f"{log_dir}/model_{i}.pth",
                i,
                optimizer_step=(
                    global_optimizer_step if reduced_hardware_mode else None
                ),
                include_optimizer=cmd_args.save_optimizer_state,
                semantic_contract=semantic_contract,
            )
            save_agent(
                agent,
                f"{log_dir}/model_last.pth",
                i,
                optimizer_step=(
                    global_optimizer_step if reduced_hardware_mode else None
                ),
                include_optimizer=cmd_args.save_optimizer_state,
                semantic_contract=semantic_contract,
            )
        i += 1
        dist.barrier()

    dist.barrier()
    if dist.get_rank() == 0:
        if writer is not None:
            writer.close()
        if wandb_run is not None:
            wandb_run.finish()
        print("[Finish]")
    dist.destroy_process_group()



if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        '--freeze_language_model', action='store_true',
        help='Freeze Gemma language-model parameters while training other heads.',
    )
    parser.add_argument(
        '--train_object_adapter_only', '--train_oracle_adapter_only',
        dest='train_oracle_adapter_only', action='store_true',
        help=(
            'Freeze original BridgeVLA and train object slots plus adapters.'
        ),
    )
    parser.add_argument(
        '--train_replay_storage_dir',
        '--train-replay-storage-dir',
        dest='train_replay_storage_dir',
        type=str,
        default=None,
        help=(
            'Training replay root. Required explicitly when '
            'use_oracle_objects/use_predicted_objects=True; otherwise defaults '
            'to the legacy '
            'TRAIN_REPLAY_STORAGE_DIR.'
        ),
    )
    parser.set_defaults(entry=lambda cmd_args: parser.print_help())
    parser.add_argument("--refresh_replay", action="store_true", default=False)
    parser.add_argument("--mvt_cfg_path", type=str, default="../bridgevla/mvt/configs/rvt2.yaml")
    parser.add_argument("--exp_cfg_path", type=str, default="configs/rlbench_config.yaml")
    parser.add_argument("--mvt_cfg_opts", type=str, default="")
    parser.add_argument("--exp_cfg_opts", type=str, default="")
    parser.add_argument("--exp_note", type=str, default="")
    parser.add_argument("--log_dir", type=str, default="")
    parser.add_argument("--debug", action="store_true")
    parser.add_argument(
        "--epochs", type=int, default=None,
        help="Override configured epochs; otherwise use the YAML/exp_cfg_opts value.",
    )
    parser.add_argument("--freeze_vision_tower", action="store_true")
    parser.add_argument("--load_pretrain", action="store_true")
    parser.add_argument("--pretrain_path", type=str, default=None)
    parser.add_argument(
        '--log_backend',
        choices=('tensorboard', 'wandb', 'none'),
        default='tensorboard',
        help='Metric logging backend. Live tqdm/text loss is always available.',
    )
    parser.add_argument(
        '--wandb_project',
        type=str,
        default='BridgeVLA',
        help='W&B project used when --log_backend wandb.',
    )
    parser.add_argument(
        '--wandb_entity',
        type=str,
        default='',
        help='Optional W&B entity used when --log_backend wandb.',
    )
    parser.add_argument(
        '--wandb_mode',
        choices=('online', 'offline', 'disabled'),
        default='online',
        help='W&B mode used when --log_backend wandb.',
    )
    parser.add_argument(
        '--loss_print_interval',
        '--loss-print-interval',
        type=int,
        default=10,
        help='Print scalar losses every N iterations; 0 disables text output.',
    )
    parser.add_argument(
        '--tensorboard_flush_secs',
        type=int,
        default=10,
        help='How often TensorBoard event data is flushed to disk.',
    )
    parser.add_argument(
        '--init_checkpoint',
        type=str,
        default=None,
        help=(
            'Initialize model weights from a baseline checkpoint without '
            'restoring epoch or optimizer state.'
        ),
    )
    parser.add_argument(
        "--resume",
        "--resume_checkpoint",
        dest="resume_checkpoint",
        type=str,
        default=None,
        help=(
            "Resume from a training checkpoint. --epochs remains the total target "
            "epoch count, not the number of additional epochs."
        ),
    )
    parser.add_argument(
        "--save_optimizer_state",
        action="store_true",
        help=(
            "Include optimizer state for optimizer-continuous training resume. "
            "Disabled by default to keep evaluation/inference checkpoints small."
        ),
    )
    parser.add_argument(
        '--save_initial_checkpoint',
        action='store_true',
        help='Save the initialized RLBench policy before optimizer step 1.',
    )
    cmd_args = parser.parse_args()
    experiment(cmd_args)
