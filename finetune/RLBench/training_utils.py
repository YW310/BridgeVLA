"""Dependency-free training helpers shared by RLBench and OHT."""

from dataclasses import dataclass
from numbers import Real


def validate_rlbench_backbone(exp_cfg, mvt_cfg):
    from bridgevla.mvt.backbone_config import backbone_settings

    backbone = backbone_settings(mvt_cfg)
    prefix = exp_cfg.freeze_backbone_prefix_layers
    if backbone['type'] == 'paligemma':
        if prefix:
            raise ValueError('PaliGemma uses freeze_gemma_prefix_layers')
        return backbone['type']

    if prefix < 0 or (backbone['num_layers'] and prefix > backbone['num_layers']):
        raise ValueError('freeze_backbone_prefix_layers must be between zero and the retained SmolVLM2 layer count')
    for name in ('freeze_gemma_prefix_layers', 'efficient_paligemma_forward', 'gpu_paligemma_preprocessing'):
        if exp_cfg[name]:
            raise ValueError(f'SmolVLM2 requires {name} to be disabled')
    if exp_cfg.peract.gemma_lr:
        raise ValueError('SmolVLM2 uses peract.lr. Set peract.gemma_lr to zero')
    return backbone['type']


def format_training_metrics(metrics) -> str:
    """Keep small losses, support counts and physical errors visible in text."""
    return ' '.join(
        f'{key}={value:.6g}'
        for key, value in metrics.items()
        if isinstance(value, Real) and (
            'loss' in key or '_diversity_' in key or key.endswith('_error_m')
            or key.endswith(('_error_degrees', '_max_degrees', '_accuracy'))
            or key.endswith(('_valid_rate', '_empty_rate', '_confidence', '_coverage', '_gate'))
        )
    )


def training_metric_postfix(metrics, learning_rate=None):
    """Short live summary; detailed lines retain original metric names/units."""
    keys = ('total_loss', 'total_loss_base', 'total_loss_gain', 'total_loss_gain_pct',
            'trans_loss', 'trans_loss_base', 'trans_loss_valid', 'trans_loss_base_valid',
            'oracle_prior_coverage', 'rot_loss_x', 'rot_loss_y', 'rot_loss_z',
            'grip_loss', 'collision_loss', 'chunk_total_loss', 'chunk_position_loss',
            'object_slot_diversity_loss', 'object_refine_diversity_loss')
    visible = {key: f'{metrics[key]:.4g}' for key in keys if key in metrics}
    for source, label in (
        ('chunk_position_error_m', 'pos_mm'),
        ('chunk_prefix_1_position_error_m', 'prefix1_mm'),
    ):
        if source in metrics:
            visible[label] = f'{metrics[source] * 1000:.3g}'
    if learning_rate is not None:
        visible['lr'] = f'{learning_rate:.3g}'
    if 'chunk_rotation_error_degrees' in metrics:
        visible['rot_deg'] = f'{metrics["chunk_rotation_error_degrees"]:.3g}'
    if 'chunk_gripper_accuracy' in metrics:
        visible['grip_acc'] = f'{metrics["chunk_gripper_accuracy"]:.3g}'
    return visible


def report_training_progress(progress, metrics, *, step, epoch=None, iteration=None,
                             learning_rate=None, print_line=False):
    """One terminal format for ordinary, accumulated and chunk training."""
    progress.set_postfix(training_metric_postfix(metrics, learning_rate), refresh=False)
    if print_line:
        fields = ['[train]']
        if epoch is not None:
            fields.append(f'epoch={epoch}')
        if iteration is not None:
            fields.append(f'iter={iteration}')
        fields.append(f'step={step}')
        if learning_rate is not None:
            fields.append(f'lr={learning_rate:.6g}')
        fields.append(format_training_metrics(metrics))
        progress.write(' '.join(fields).rstrip())


@dataclass(frozen=True)
class BatchPlan:
    per_device_batch_size: int
    world_size: int
    micro_global_batch_size: int
    target_global_batch_size: int
    gradient_accumulation_steps: int


def build_batch_plan(
    per_device_batch_size: int,
    world_size: int,
    target_global_batch_size: int = 0,
) -> BatchPlan:
    """Resolve an exact gradient-accumulation plan.

    A target of zero preserves the historical behavior: one optimizer update
    for every distributed micro-batch.
    """
    if per_device_batch_size <= 0:
        raise ValueError("per_device_batch_size must be > 0")
    if world_size <= 0:
        raise ValueError("world_size must be > 0")
    if target_global_batch_size < 0:
        raise ValueError("target_global_batch_size must be >= 0")

    micro_global_batch_size = per_device_batch_size * world_size
    target = target_global_batch_size or micro_global_batch_size
    if target < micro_global_batch_size:
        raise ValueError(
            "target_global_batch_size cannot be smaller than "
            f"bs * world_size ({micro_global_batch_size})"
        )
    if target % micro_global_batch_size != 0:
        raise ValueError(
            "target_global_batch_size must be divisible by bs * world_size: "
            f"{target} % {micro_global_batch_size} != 0"
        )

    return BatchPlan(
        per_device_batch_size=per_device_batch_size,
        world_size=world_size,
        micro_global_batch_size=micro_global_batch_size,
        target_global_batch_size=target,
        gradient_accumulation_steps=target // micro_global_batch_size,
    )


def resolve_training_epochs(configured_epochs: int, cli_epochs=None) -> int:
    """Honor YAML/overrides unless --epochs is explicitly supplied."""
    epochs = configured_epochs if cli_epochs is None else cli_epochs
    if epochs <= 0:
        raise ValueError('epochs must be > 0')
    return epochs


def optimizer_steps_per_epoch(train_samples: int, global_batch_size: int) -> int:
    """Return complete optimizer updates in an epoch-sized sample budget."""
    if train_samples <= 0:
        raise ValueError("train_samples must be > 0")
    if global_batch_size <= 0:
        raise ValueError("global_batch_size must be > 0")
    steps = train_samples // global_batch_size
    if steps == 0:
        raise ValueError(
            "train_samples must contain at least one complete global batch"
        )
    return steps


def should_disable_rgc_loss(
    train_oracle_adapter_only: bool,
    oracle_adapter_translation_only: bool,
) -> bool:
    '''Return whether frozen Oracle-only training has no R/G/C gradient path.'''
    return bool(
        train_oracle_adapter_only
        and oracle_adapter_translation_only
    )


def freeze_for_oracle_adaptation(backbone) -> int:
    for parameter in backbone.parameters():
        parameter.requires_grad = False
    trainable = 0
    for name, parameter in backbone.named_parameters():
        if (
            'oracle_prior_feature_adapter' in name
            or 'object_slot_predictor' in name
            or 'refine_role_mask_head' in name
        ):
            parameter.requires_grad = True
            trainable += parameter.numel()
    if trainable == 0:
        raise ValueError('No object adaptation parameters were created.')
    return trainable
