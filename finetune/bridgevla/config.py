# Adapted from https://github.com/NVlabs/RVT/blob/master/rvt/config.py
from yacs.config import CfgNode as CN

_C = CN()

_C.agent = "our"
_C.tasks = "insert_onto_square_peg,open_drawer,place_wine_at_rack_location,light_bulb_in"
_C.exp_id = "def"
# bs per device, effective bs is scaled by num device
_C.bs = 4
_C.epochs = 100
# number of dataloader workers, >= 0
_C.num_workers = 0
# Preserve historical transfer behavior unless a profile opts out of host pinning.
_C.pin_memory = True
# 'transition_uniform' or 'task_uniform'
_C.sample_distribution_mode = 'transition_uniform'
_C.train_iter = 16 * 10000
_C.use_scheduler = True
# Effective batch across all ranks and gradient-accumulation micro-steps.
# Zero keeps the historical one-update-per-DDP-batch behavior.
_C.global_batch_size = 0
# Optional optimizer-step cap. Zero means epochs * steps_per_epoch.
_C.max_optimizer_steps = 0
_C.gradient_checkpointing = False
_C.efficient_paligemma_forward = False
_C.gpu_paligemma_preprocessing = False
_C.flash_attention_2 = False
# Number of leading Gemma decoder layers whose weights are frozen.
_C.freeze_gemma_prefix_layers = 0
# Number of leading SmolVLM2 decoder layers whose weights are frozen.
_C.freeze_backbone_prefix_layers = 0
# Freeze weights only; the projector always remains in the forward path.
_C.freeze_multimodal_projector = False
_C.freeze_vision_tower = False
_C.seed = 0
_C.checkpoint_every_epochs = 10
# Optional rank-0 training sample visualization. Images are collected only on
# matching optimizer steps, so the disabled default has no training overhead.
_C.train_visualization = CN()
_C.train_visualization.enabled = False
_C.train_visualization.interval = 500
_C.train_visualization.save_png = True
_C.train_visualization.tensorboard = True
_C.train_visualization.output_dir = "train_visualizations"
# Oracle object experiment: opt in only when loading an augmented replay copy.
_C.use_oracle_objects = False
# Consume Target/Reference point sets produced by an external object predictor.
# This is mutually exclusive with use_oracle_objects.
_C.use_predicted_objects = False
# Opt-in semantic-role provenance checks during training startup. Shipped
# semantic profiles also default to non-strict; set both audit/enforce True to
# require full validation reports and matching role-YAML provenance. The fields
# remain in replay files for inspection and are intentionally excluded from
# sampled network batches. Derived numeric presence labels reach losses only.
_C.oracle_semantic_audit = False
# Opt-in fail-closed contract for semantic-GT training and online Oracle eval.
# Only when enabled, train.py fills the verified role digest and saves it with
# the checkpoint. Non-strict runs do not claim verified training provenance.
_C.oracle_semantic_contract = CN()
_C.oracle_semantic_contract.enforce = False
_C.oracle_semantic_contract.required_phase_source = ''
_C.oracle_semantic_contract.role_config = ''
_C.oracle_semantic_contract.role_config_sha256 = ''
_C.oracle_max_objects = 32
_C.oracle_num_points = 512
_C.predicted_object_num_points = 512
_C.oracle_prior_adapter_rank = 0
_C.oracle_relation_gated_adapter = False
# If true, keep Oracle feature residuals out of R/G/C branches.
_C.oracle_adapter_translation_only = False
# Optional translation-only implicit anchor on top of the relation adapter.
_C.oracle_relation_anchor_rank = 0
# Opt-in full-action conditioning; defaults preserve existing checkpoints.
_C.object_conditioning = CN()
_C.object_conditioning.shared_action_features = False
_C.object_conditioning.use_context = False
# Optional role-map supervision and coarse-to-refine role consistency.
# Keeping all three disabled preserves historical policy/checkpoint behavior.
# Mixed supervision also masks matched-slot losses with stage/view teacher support.
_C.object_conditioning.supervise_mixed_role_maps = False
_C.object_conditioning.inherit_coarse_roles = False
_C.object_conditioning.preserve_role_tokens = False
# Local readout of inherited roles; old configs keep point reprojection.
_C.object_conditioning.refine_role_masks = False
_C.object_conditioning.refine_local_query = False
_C.object_conditioning.refine_heatmap_residual = False
_C.object_conditioning.refine_relocalize = False  # Independent local prediction; soft coarse spatial hints.
_C.object_conditioning.refine_hint_dropout = 0.0  # Training-only per-role spatial-prior dropout.
# Independent unordered refine slots receive zero-init soft coarse token hints.
_C.object_conditioning.soft_coarse_queries = False
# Renormalize coarse role attention when Reference is NULL (opt-in; needs soft_coarse_queries).
_C.object_conditioning.soft_coarse_null_renorm = False
_C.object_conditioning.refine_mask_detach = False
# Internal object-slot predictor. In o2_internal_slots mode Oracle objects are
# supervision labels only and are never passed into the policy adapter.
_C.object_slots = CN()
_C.object_slots.enabled = False
_C.object_slots.predictor_type = 'slots'
_C.object_slots.num_slots = 6
_C.object_slots.slot_dim = 128
_C.object_slots.decoder_layers = 2
_C.object_slots.num_heads = 4
_C.object_slots.point_samples = 128
# arguments present in both peract and rvt
# some of them donot support every possible combination in peract
_C.peract = CN()
_C.peract.lambda_weight_l2 = 1e-6
# lr should be thought on per sample basis
# effective lr is multiplied by bs * num_devices
_C.peract.lr = 2.5e-5
# Zero preserves the historical single-learning-rate optimizer.
_C.peract.gemma_lr = 0.0
_C.peract.gemma_layer_lr_decay = 1.0
_C.peract.optimizer_type =  "adam" # "lamb"
_C.peract.add_rgc_loss = True
_C.peract.collision_loss_weight = 1.0
_C.peract.num_rotation_classes = 72
_C.peract.transform_augmentation = True
_C.peract.transform_augmentation_xyz = [0.1, 0.1, 0.1]
_C.peract.transform_augmentation_rpy = [0.0, 0.0, 20.0]

# arguments present in only rvt and not peract
_C.rvt = CN()
# Default off. Explicit experiment profiles select offline or online inference.
_C.rvt.enable_slot_guided_sam3 = False
_C.rvt.slot_guided_sam3_execution_mode = 'reviewed'
_C.rvt.gt_hm_sigma = 1.5
_C.rvt.img_aug = 0.1
_C.rvt.place_with_mean = True
_C.rvt.move_pc_in_bound = True
# Optional privileged O2 prior. Defaults preserve the historical forward path.
_C.rvt.oracle_prior_mode = 'none'
# Generic source selector for new experiments. none preserves the legacy
# oracle_prior_mode setting; predicted configs set o2_predicted_relation.
_C.rvt.object_prior_mode = 'none'
_C.rvt.object_prediction_confidence_threshold = 0.25
_C.rvt.object_slot_mask_loss_weight = 1.0
_C.rvt.object_slot_mixed_role_loss_weight = 1.0
_C.rvt.object_refine_mask_loss_weight = 1.0
_C.rvt.object_refine_center_loss_weight = 0.0  # Visible local-cube centroid L1; opt-in.
_C.rvt.object_refine_diversity_loss_weight = 0.0
_C.rvt.object_slot_null_loss_weight = 0.0
_C.rvt.object_slot_diversity_loss_weight = 0.01
_C.rvt.oracle_prior_sigma = 2.0
# Used only by the legacy single-prior path.
_C.rvt.oracle_prior_active_role = 'auto'
_C.rvt.oracle_prior_strict = False
_C.rvt.oracle_prior_relation = False
_C.rvt.oracle_log_base_loss = False
# Normalize translation loss over complete Oracle relation samples only.
_C.rvt.oracle_valid_only_loss = False

# Runtime-only settings: never enter MVT kwargs or change checkpoint keys.
_C.slot_guided_sam3 = CN()
_C.slot_guided_sam3.task_repo = '../TASK_Relevant_object-main'
_C.slot_guided_sam3.sam3_checkpoint = 'checkpoints/sam3.pt'
_C.slot_guided_sam3.perception_config = 'configs/slot_guided_offline.json'
_C.slot_guided_sam3.sam3_device = ''
_C.slot_guided_sam3.prompt_mode = 'point+box'
_C.slot_guided_sam3.fallback = 'baseline'
_C.slot_guided_sam3.diagnostics_dir = ''
_C.slot_guided_sam3.stage = 'action'  # prompts: no SAM3; segmentation: masks + baseline action.
_C.slot_guided_sam3.guidance_stage = 'coarse'  # refine: prefer supported local mask-head points per role.
_C.slot_guided_sam3.guidance_source = 'predicted_coarse_slot'  # oracle_gt: explicit Slot-free Oracle experiment.

# arguments present in peract official
_C.peract_official = CN()
_C.peract_official.cfg_path = "configs/peract_official_config.yaml"


def get_cfg_defaults():
    """Get a yacs CfgNode object with default values for my_project."""
    return _C.clone()


def load_rlbench_configs(exp_path, mvt_path=None, *, fallback_mvt_path=None):
    """Resolve the experiment, MVT settings, and their model-config source."""
    from .mvt.config import get_cfg_defaults as get_mvt_defaults

    exp_cfg = get_cfg_defaults()
    inline_mvt = None
    if exp_path:
        with open(exp_path, encoding='utf-8') as stream:
            overrides = CN.load_cfg(stream)
        inline_mvt = overrides.pop('mvt', None)
        if inline_mvt is not None and not isinstance(inline_mvt, CN):
            raise ValueError('The RLBench mvt section must be a mapping')
        exp_cfg.merge_from_other_cfg(overrides)

    mvt_cfg = get_mvt_defaults()
    if mvt_path is None and inline_mvt is not None:
        mvt_cfg.merge_from_other_cfg(inline_mvt)
        return exp_cfg, mvt_cfg, exp_path
    source = fallback_mvt_path if mvt_path is None else mvt_path
    if source:
        mvt_cfg.merge_from_file(str(source))
    return exp_cfg, mvt_cfg, source
