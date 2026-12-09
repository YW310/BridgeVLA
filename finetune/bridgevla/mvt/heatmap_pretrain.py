"""Checkpoint contract shared by SmolVLM2 object pretraining and MVT."""

import json
from pathlib import Path

from safetensors import safe_open

from .smolvlm import spatial_shape


MANIFEST_NAME = 'heatmap_pretrain.json'
WEIGHTS_NAME = 'model.safetensors'
SCHEMA = 'bridgevla_smolvlm2_object_heatmap_v1'


def heatmap_spec(backbone, model, img_size, img_patch_size):
    width, grid = spatial_shape(model)
    if (type(img_size) is not int or type(img_patch_size) is not int
            or img_patch_size <= 0 or img_size != grid * img_patch_size):
        raise ValueError('SmolVLM2 img_patch_size must equal rendered img_size / native token grid side')
    return dict(schema=SCHEMA, backbone=backbone, img_size=img_size, img_patch_size=img_patch_size,
                vlm_dim=width, grid_size=grid, vision_size=model.config.vision_config.image_size,
                text_layers=model.config.text_config.num_hidden_layers)


def read_heatmap_spec(directory, backbone):
    directory = Path(directory)
    manifest = directory / MANIFEST_NAME
    if not manifest.is_file():
        raise ValueError(f'{directory} is missing {MANIFEST_NAME}. Provide a SmolVLM2 object heatmap '
                         'checkpoint for this backbone. Use the PaliGemma backbone for PaliGemma heatmap pretraining.')
    spec = json.loads(manifest.read_text(encoding='utf-8'))
    if not isinstance(spec, dict) or spec.get('schema') != SCHEMA:
        raise ValueError('Unsupported SmolVLM2 object heatmap checkpoint format')
    if spec.get('backbone') != backbone:
        raise ValueError('Object heatmap checkpoint backbone mismatch. Use the same mvt backbone source, '
                         'assets and layer settings in pretraining and fine-tuning')
    if not (directory / WEIGHTS_NAME).is_file():
        raise ValueError(f'Object heatmap checkpoint is missing {directory / WEIGHTS_NAME}')
    return spec


def load_heatmap_checkpoint(directory, saved_spec, spec, model, up0):
    if saved_spec != spec:
        differences = sorted(key for key in set(saved_spec) | set(spec) if saved_spec.get(key) != spec.get(key))
        raise ValueError(f'Object heatmap checkpoint geometry/configuration mismatch in {differences}')

    modules = {'model.': model, 'up0.': up0}
    expected = {prefix + name: tuple(tensor.shape) for prefix, module in modules.items()
                for name, tensor in module.state_dict().items()}
    with safe_open(str(Path(directory) / WEIGHTS_NAME), framework='pt', device='cpu') as weights:
        keys = set(weights.keys())
        missing = sorted(expected.keys() - keys)
        extra = sorted(keys - expected.keys())
        bad_shapes = [key for key in sorted(expected.keys() & keys)
                      if tuple(weights.get_slice(key).get_shape()) != expected[key]]
        if missing or extra or bad_shapes:
            raise ValueError('Invalid object heatmap checkpoint tensors '
                             f'(missing={missing[:4]}, unexpected={extra[:4]}, shapes={bad_shapes[:4]})')

        for prefix, module in modules.items():
            state = {key.removeprefix(prefix): weights.get_tensor(key) for key in expected if key.startswith(prefix)}
            module.load_state_dict(state, strict=True)
