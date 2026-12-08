"""Construct the existing BridgeVLA architecture for OHT modes."""
from . import bootstrap  # noqa: F401
from .data.common import digest
from .action_modes import resolve_action, action_options
from ..bridgevla.mvt.backbone_config import backbone_settings


def build_agent(config, contract, device, pretrain_path=None, training=True, distributed=False):
    if config.get('chunk_policy', {}).get('enabled'):
        from .chunk_model import build_chunk_agent
        return build_chunk_agent(config, contract, device, pretrain_path, training, distributed)
    import torch
    from bridgevla.mvt.config import get_cfg_defaults
    from bridgevla.mvt.mvt import MVT
    from bridgevla.models.bridgevla_agent import RVTAgent
    data = contract["data_config"]
    classes = int(data.get("rotation_classes", 72))
    mvt = get_cfg_defaults()
    mvt.merge_from_other_cfg(type(mvt)(config.get("mvt", {})))
    if mvt.num_rot != classes:
        raise ValueError("Replay rotation classes and mvt.num_rot differ")
    mvt.feat_dim = classes * 3 + 4
    mode = config["mode"]
    assisted = mode != "baseline"
    internal = mode == "role_queries"
    object_config = config.get("object", {})
    kwargs = dict(
        oracle_prior_adapter_rank=object_config.get("rank", 16) if assisted else 0,
        oracle_prior_relation=assisted, oracle_relation_gated_adapter=assisted,
        oracle_relation_anchor_rank=object_config.get("anchor_rank", 16) if assisted else 0,
        object_conditioning_shared_action_features=assisted,
        object_conditioning_use_context=assisted,
        object_conditioning_inherit_coarse_roles=internal,
        object_conditioning_preserve_role_tokens=internal,
        object_conditioning_refine_role_masks=object_config.get("refine_role_masks", False),
        object_conditioning_refine_local_query=object_config.get("refine_local_query", False),
        object_conditioning_refine_heatmap_residual=object_config.get("refine_heatmap_residual", False),
        object_conditioning_refine_mask_detach=object_config.get("refine_mask_detach", False),
        object_slots_enabled=internal,
        object_slot_predictor_type="role_queries" if internal else "slots",
        object_slot_num_slots=2 if internal else 6,
        object_slot_dim=object_config.get("slot_dim", 128),
        object_slot_point_samples=object_config.get("point_samples", 128),
        object_slot_confidence_threshold=object_config.get("confidence_threshold", .25),
    )
    action = resolve_action(config)
    if action["mode"] != "eef" and config.get("agent", {}).get("transform_augmentation"):
        raise ValueError("Vector actions require transform_augmentation=false")
    network_class, action_kwargs = MVT, {}
    if action["mode"] != "eef":
        from .action_model import action_network_class
        network_class = action_network_class(MVT)
        action_kwargs["oht_action_config"] = action
    if "flash_attention_2" in config:
        action_kwargs["flash_attention_2"] = config["flash_attention_2"]
    backbone = network_class(renderer_device=str(device), load_pretrain=bool(pretrain_path),
                   pretrain_path=pretrain_path, **kwargs, **dict(mvt), **action_kwargs)
    if config.get("efficient_paligemma_forward"):
        backbone.mvt1.enable_efficient_paligemma_forward()
    if config.get("gpu_paligemma_preprocessing"):
        backbone.mvt1.enable_gpu_paligemma_preprocessing()
    if training and config.get("gradient_checkpointing"):
        backbone.mvt1.enable_gradient_checkpointing()
    prefix_layers = config.get('freeze_backbone_prefix_layers', config.get("freeze_gemma_prefix_layers", 0))
    identity = backbone_settings(config.get('mvt', {}))
    if identity['type'] == 'smolvlm2':
        from bridgevla.mvt.smolvlm import freeze_modules
        freeze_modules(backbone.mvt1.model, vision=config.get('freeze_vision_tower', False),
                       projector=config.get('freeze_multimodal_projector', False),
                       language=config.get('freeze_language_model', False), prefix_layers=prefix_layers)
    for name, parameter in backbone.named_parameters():
        if config.get("freeze_vision_tower") and "vision_tower" in name:
            parameter.requires_grad = False
        if config.get("freeze_multimodal_projector") and "multi_modal_projector" in name:
            parameter.requires_grad = False
        if config.get("freeze_language_model") and "language_model" in name:
            parameter.requires_grad = False
        if "language_model" in name and ".layers." in name:
            layer = name.split(".layers.", 1)[1].split(".", 1)[0]
            if layer.isdigit() and int(layer) < prefix_layers:
                parameter.requires_grad = False
        if "lm_head" in name or "embed_tokens" in name:
            parameter.requires_grad = False
    if config.get("keypoint_output_layers_only"):
        output_layers = ("mvt1.up0.net_out.4.", "mvt1.up0.net_mask.2.",
                         "mvt1.feat_fc_ex_rot.4.", "mvt1.feat_fc_x.4.", "mvt1.feat_fc_y.4.", "mvt1.feat_fc_z.4.")
        parameter_names = tuple(name for name, _ in backbone.named_parameters())
        if (mode != "baseline" or action["mode"] != "eef"
                or any(not any(name.startswith(layer) for name in parameter_names) for layer in output_layers)):
            raise ValueError("keypoint_output_layers_only requires the baseline EEF convex-upsample and rotation heads")
        for name, parameter in backbone.named_parameters():
            if not name.startswith(output_layers):
                parameter.requires_grad_(False)
    if config.get("adapter_only"):
        if not assisted:
            raise ValueError("adapter_only requires object assistance")
        for name, parameter in backbone.named_parameters():
            parameter.requires_grad = any(part in name for part in ("oracle_prior_feature_adapter", "object_slot_predictor", "refine_role_mask_head", "oht_action_head"))
        if not any(p.requires_grad for p in backbone.parameters()):
            raise ValueError("No object module parameters selected")
    if action["mode"] != "eef":
        for name, parameter in backbone.named_parameters():
            if name.startswith("mvt1.feat_fc"):
                parameter.requires_grad = False
    backbone = backbone.to(device)
    if distributed:
        backbone = torch.nn.parallel.DistributedDataParallel(
            backbone, device_ids=[device.index], find_unused_parameters=True)
    model_mode = {"baseline": "none", "role_queries": "o2_internal_slots",
                  "predicted_external": "o2_predicted_relation"}[mode]
    options = dict(config["agent"])
    role_loss = config.get("role_loss", {})
    options.update(num_rotation_classes=classes, stage_two=mvt.stage_two, rot_ver=mvt.rot_ver,
                   scene_bounds=data["scene_bounds"], cameras=list(data["cameras"]),
                   image_resolution=data["image_size"], lr=config["learning_rate"],
                   object_prior_mode=model_mode, oracle_prior_mode="none",
                   oracle_prior_relation=assisted, oracle_prior_strict=True,
                   object_prediction_confidence_threshold=object_config.get("confidence_threshold", .25),
                   object_slot_mask_loss_weight=role_loss.get("map", 1),
                   object_slot_null_loss_weight=role_loss.get("reference_null", .25),
                   object_refine_mask_loss_weight=role_loss.get("refine_map", 1),
                   object_slot_diversity_loss_weight=role_loss.get('diversity', 0),
                   object_refine_diversity_loss_weight=role_loss.get('refine_diversity', 0))
    agent_class, extra = RVTAgent, {}
    if action["mode"] != "eef":
        from .action_model import VectorActionAgent
        agent_class, extra = VectorActionAgent, dict(oht_action_config=action)
    agent = agent_class(network=backbone, **options, **extra)
    agent.oht_action_config = action
    agent.oht_backbone_config = identity
    agent.build(training=training, device=device)
    backbone.train(training)
    return agent


def model_state(agent):
    return agent._net_mod.state_dict()


def read_checkpoint(path):
    """Map modern Torch archives so weight-only consumers don't read optimizer tensors."""
    import os
    import zipfile
    import torch
    mmap = False
    if isinstance(path, (str, bytes, os.PathLike)):
        path = os.fsdecode(path)
        mmap = zipfile.is_zipfile(path)
    return torch.load(path, map_location="cpu", weights_only=False, mmap=mmap)


def load_weights(agent, checkpoint, initialize=False):
    if isinstance(checkpoint, (str, bytes)) or hasattr(checkpoint, "__fspath__"):
        checkpoint = read_checkpoint(checkpoint)
    if getattr(agent, 'is_chunk_agent', False):
        from .chunk_model import load_chunk_weights
        return load_chunk_weights(agent, checkpoint, initialize)
    validate_checkpoint_backbone(agent, checkpoint)
    state = checkpoint["model_state"]
    state = {key.removeprefix("module."): value for key, value in state.items()}
    current_action = action_options(getattr(agent, "oht_action_config", None))
    saved_action = resolve_action(checkpoint.get("config", {}))
    if not initialize and current_action != saved_action:
        raise ValueError("Checkpoint action configuration mismatch; changing action_mode requires training a new head")
    if initialize and current_action != saved_action:
        state = {key: value for key, value in state.items() if "oht_action_head" not in key}
    if not initialize:
        agent._net_mod.load_state_dict(state, strict=True)
        return checkpoint
    current = agent._net_mod.state_dict()
    allowed = ("oracle_prior_feature_adapter", "object_slot_predictor", "refine_role_mask_head", "oht_action_head")
    if current_action["mode"] != "eef":
        # Vector policies freeze these unused legacy classifiers. Allow their
        # size to differ when initializing a corrected VLM-width configuration.
        allowed += ("mvt1.feat_fc",)
    unexpected = [key for key in state if key not in current and not any(part in key for part in allowed)]
    missing = [key for key in current if key not in state and not any(part in key for part in allowed)]
    incompatible = [key for key in current if key in state and current[key].shape != state[key].shape
                    and not any(part in key for part in allowed)]
    if unexpected or missing or incompatible:
        raise ValueError(f"Incompatible initialization: missing={missing[:5]}, unexpected={unexpected[:5]}, shapes={incompatible[:5]}")
    compatible = {key: value for key, value in state.items()
                  if key in current and current[key].shape == value.shape}
    agent._net_mod.load_state_dict(compatible, strict=False)
    return checkpoint


def validate_checkpoint_backbone(agent, checkpoint):
    current = getattr(agent, 'oht_backbone_config', backbone_settings({}))
    saved = backbone_settings(checkpoint.get('config', {}).get('mvt', {}))
    if current != saved:
        raise ValueError('Checkpoint backbone mismatch; start a new run from the selected HF backbone. '
                         'Cross-backbone initialization/resume is not supported')


def resume_fingerprint(config, contract, cache_hash, world_size):
    # Budget increases and logging changes do not alter optimizer continuity.
    settings = {k: v for k, v in config.items() if k not in (
        "optimizer_steps", "checkpoint_interval", "num_workers", "train_visualization")}
    if config.get("epochs") is not None:
        # Extending the epoch/cap budget and changing save cadence preserve the
        # sample sequence. Keep the legacy step-mode signature unchanged.
        for key in ("epochs", "max_optimizer_steps", "checkpoint_every_epochs"):
            settings.pop(key, None)
    action = resolve_action(config)
    if action == action_options():
        # Preserve the pre-action-mode EEF resume signature when adding only
        # explicit defaults. Nondefault action settings remain signature-bound.
        settings.pop("action", None)
        settings.pop("action_mode", None)
    else:
        settings["action_mode"], settings["action"] = action["mode"], action
    return digest(dict(config=settings, replay=contract["sha256"], cache=cache_hash, world_size=world_size))
