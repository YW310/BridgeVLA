"""Train a SmolVLM2 object heatmap checkpoint on RoboPoint for BridgeVLA fine-tuning."""

import argparse
from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np
from PIL import Image
import torch
from torch import nn
from torch.nn import functional as F
from transformers import Trainer, TrainingArguments, set_seed

from finetune.OHT import bootstrap  # noqa: F401
from finetune.OHT.config import load
from bridgevla.mvt.backbone_config import backbone_settings
from bridgevla.mvt.config import get_cfg_defaults
from bridgevla.mvt.heatmap_pretrain import MANIFEST_NAME, heatmap_spec, read_heatmap_spec
from bridgevla.mvt.raft_utils import ConvexUpSample
from bridgevla.mvt.smolvlm import freeze_modules, load_smolvlm, prepare_inputs, spatial_features

from .robopoint import RoboPointDataset, object_heatmap_target


DEFAULT_CONFIG = Path(__file__).resolve().parents[1] / 'finetune/OHT/configs/oht_chunk_v4_smolvlm2_500m.yaml'


def load_pretraining_config(config_path, mvt_config_path=None, *, rlbench=False):
    if not rlbench and mvt_config_path is None:
        return load(config_path or DEFAULT_CONFIG)

    from bridgevla.config import load_rlbench_configs
    from finetune.RLBench.training_utils import validate_rlbench_backbone

    exp_cfg, mvt_cfg, _ = load_rlbench_configs(config_path, mvt_config_path)
    validate_rlbench_backbone(exp_cfg, mvt_cfg)
    return dict(exp_cfg, mvt=mvt_cfg)


@dataclass
class ObjectHeatmapCollator:
    image_size: int

    def __call__(self, samples):
        size = (self.image_size, self.image_size)
        return dict(
            prompts=[sample['text'] for sample in samples],
            images=[[sample['image'].resize(size, Image.Resampling.BILINEAR)] for sample in samples],
            targets=torch.stack([
                object_heatmap_target(sample['raw_label'], sample['flag'], self.image_size) for sample in samples
            ]),
        )


class SmolVLM2ObjectHeatmap(nn.Module):
    def __init__(self, config, device):
        super().__init__()
        mvt = config['mvt']
        backbone = backbone_settings(mvt)
        if backbone['type'] != 'smolvlm2':
            raise ValueError('Object heatmap pretraining requires a SmolVLM2 configuration')
        defaults = get_cfg_defaults()
        self.model, self.processor = load_smolvlm(
            backbone['model_id'], backbone['num_layers'], device,
            config.get('flash_attention_2', False), backbone.get('assets_id', ''))
        # Keep FP32 master weights for the optimizer when training with BF16 autocast.
        self.model.float()
        text_embeddings = self.model.get_input_embeddings()
        # SmolVLM assigns projected image tokens into the text embedding tensor.
        # Its indexed assignment requires matching dtypes under autocast.
        self.model.model.connector.register_forward_hook(
            lambda _module, _inputs, image_features: image_features.to(dtype=text_embeddings.weight.dtype)
        )
        freeze_modules(self.model, vision=config.get('freeze_vision_tower', False),
                       projector=config.get('freeze_multimodal_projector', False),
                       language=config.get('freeze_language_model', False),
                       prefix_layers=config.get('freeze_backbone_prefix_layers', 0))
        if config.get('gradient_checkpointing'):
            self.model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
        self.spec = heatmap_spec(backbone, self.model, mvt.get('img_size', defaults.img_size),
                                 mvt.get('img_patch_size', defaults.img_patch_size))
        self.up0 = ConvexUpSample(in_dim=self.spec['vlm_dim'], out_dim=1, up_ratio=self.spec['img_patch_size'])

    def forward(self, prompts, images, targets):
        inputs = prepare_inputs(self.processor, self.model, prompts, images)
        features, _ = spatial_features(self.model, self.processor, inputs, num_views=1)
        logits = self.up0(features[:, :, 0].float())
        return {'loss': F.cross_entropy(logits.float().flatten(1), targets.flatten(1))}


class ObjectHeatmapTrainer(Trainer):
    def _load_rng_state(self, checkpoint):
        # Transformers 4.51.3 only applies its NumPy allowlist on Torch 2.6+,
        # although it uses weights_only=True for the RNG file on Torch 2.5 as well.
        numpy_core = np._core if hasattr(np, '_core') else np.core
        rng_types = [numpy_core.multiarray._reconstruct, np.ndarray, np.dtype, type(np.dtype(np.uint32))]
        with torch.serialization.safe_globals(rng_types):
            super()._load_rng_state(checkpoint)

    def _save(self, output_dir=None, state_dict=None):
        output_dir = Path(output_dir or self.args.output_dir)
        model = self.model.model
        if model.get_output_embeddings().weight is model.get_input_embeddings().weight:
            # This wrapper is a plain nn.Module. Retain both keys for strict OHT loading.
            state_dict = dict(self.model.state_dict() if state_dict is None else state_dict)
            state_dict['model.lm_head.weight'] = state_dict['model.lm_head.weight'].clone()
        super()._save(str(output_dir), state_dict)
        manifest = output_dir / MANIFEST_NAME
        temporary = manifest.with_suffix('.tmp')
        temporary.write_text(json.dumps(self.model.spec, indent=2) + '\n', encoding='utf-8')
        temporary.replace(manifest)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, help='OHT SmolVLM2 YAML or RLBench experiment YAML')
    parser.add_argument('--rlbench', action='store_true', help='Read --config as an RLBench experiment YAML')
    parser.add_argument('--mvt-config', type=Path, help='Optional separate RLBench MVT YAML override')
    parser.add_argument('--json-detection-path', type=Path, required=True)
    parser.add_argument('--image-folder', type=Path, required=True, help='Root of image paths in the detection JSON')
    parser.add_argument('--output', type=Path, required=True, help='Heatmap checkpoint directory for fine-tuning')
    parser.add_argument('--epochs', type=float, default=8)
    parser.add_argument('--batch-size', type=int, default=4, help='Per-device batch size')
    parser.add_argument('--grad-accum', type=int, default=1)
    parser.add_argument('--learning-rate', type=float, default=5e-5)
    parser.add_argument('--workers', type=int, default=0)
    parser.add_argument('--save-steps', type=int, default=1000)
    parser.add_argument('--max-steps', type=int, default=-1, help='Positive values override the epoch budget')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--resume', type=Path, help='Continue from an intermediate checkpoint-N directory')
    parser.add_argument('--cpu', action='store_true', help='Use the CPU for a small smoke test')
    args = parser.parse_args(argv)
    if (args.rlbench or args.mvt_config is not None) and args.config is None:
        parser.error('RLBench pretraining requires an experiment YAML in --config')
    if not args.cpu and not torch.cuda.is_available():
        parser.error('CUDA is required for training. Use --cpu for a smoke test.')
    if args.batch_size < 1 or args.grad_accum < 1 or args.epochs <= 0 or args.save_steps < 1:
        parser.error('Batch size, gradient accumulation, epochs and save steps must be positive')
    if not args.json_detection_path.is_file():
        parser.error(f'Missing detection JSON at {args.json_detection_path}')
    if not args.image_folder.is_dir():
        parser.error(f'Missing image folder at {args.image_folder}')

    config = load_pretraining_config(args.config, args.mvt_config, rlbench=args.rlbench)
    training_args = TrainingArguments(
        output_dir=str(args.output), num_train_epochs=args.epochs, max_steps=args.max_steps,
        per_device_train_batch_size=args.batch_size, gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.learning_rate, warmup_ratio=0.03, optim='adamw_torch',
        use_cpu=args.cpu, bf16=not args.cpu and torch.cuda.is_bf16_supported(),
        dataloader_num_workers=args.workers, dataloader_pin_memory=not args.cpu,
        save_steps=args.save_steps, save_total_limit=2, save_safetensors=True,
        logging_steps=25, logging_first_step=True, report_to=[], seed=args.seed,
        remove_unused_columns=False, ddp_find_unused_parameters=False,
    )
    if training_args.n_gpu > 1:
        parser.error('Launch with torchrun to use one process per GPU for image batches')
    if (training_args.should_save and args.resume is None
            and args.output.is_dir() and any(args.output.iterdir())):
        parser.error('Output directory is nonempty. Choose a new directory or use --resume.')

    dataset = RoboPointDataset(args.image_folder, args.json_detection_path)
    if not len(dataset):
        parser.error('The detection JSON has no RoboPoint box annotations')
    set_seed(args.seed)
    model = SmolVLM2ObjectHeatmap(config, training_args.device)
    if args.resume:
        if not (args.resume / 'trainer_state.json').is_file():
            parser.error('--resume requires an intermediate checkpoint-N with Trainer state')
        if read_heatmap_spec(args.resume, model.spec['backbone']) != model.spec:
            parser.error('--resume requires the same heatmap geometry as the saved checkpoint')
    trainer = ObjectHeatmapTrainer(
        model=model, args=training_args, train_dataset=dataset,
        data_collator=ObjectHeatmapCollator(model.spec['img_size']),
    )
    trainer.train(resume_from_checkpoint=str(args.resume) if args.resume else None)
    trainer.save_model()
    if trainer.is_world_process_zero():
        print(f'SmolVLM2 object heatmap checkpoint saved to {args.output}')


if __name__ == '__main__':
    main()
