"""SmolVLM2 spatial features without text generation or image tiling.

Instructions precede images: unlike PaliGemma's prefix attention, SmolVLM's
causal image tokens cannot attend to instructions placed after them.
"""
from pathlib import Path

import torch
from torch import nn


_SMOLVLA_VLM_PREFIX = 'model.vlm_with_expert.vlm.'
_TEXT_LAYER_PREFIX = 'model.text_model.layers.'


def spatial_shape(model):
    config = model.config
    side = config.vision_config.image_size
    stride = config.vision_config.patch_size * config.scale_factor
    if type(side) is not int or side % stride:
        raise ValueError('SmolVLM requires a square image grid divisible by patch_size * scale_factor')
    return config.text_config.hidden_size, side // stride


def truncate_text_layers(model, count):
    decoder = model.model.text_model
    if type(count) is not int or count < 0 or count > len(decoder.layers):
        raise ValueError(f'backbone_num_layers must be between 0 and {len(decoder.layers)}')
    if count:
        decoder.layers = nn.ModuleList(list(decoder.layers[:count]))
        decoder.config.num_hidden_layers = count
        model.config.text_config.num_hidden_layers = count


def configure_processor(processor, model):
    _, grid = spatial_shape(model)
    side = model.config.vision_config.image_size
    # One square global image per rendered view, in its original view order.
    # Tiling would break both the spatial-token count and the geometry alignment.
    processor.do_image_splitting = False
    processor.image_processor.do_image_splitting = False
    processor.image_size = {'longest_edge': side}
    processor.image_processor.size = {'longest_edge': side}
    processor.image_processor.max_image_size = {'longest_edge': side}
    if processor.image_seq_len != grid * grid:
        raise ValueError('SmolVLM processor image_seq_len does not match the model spatial grid')
    if processor.tokenizer.convert_tokens_to_ids(processor.image_token) != model.config.image_token_id:
        raise ValueError('SmolVLM processor/model image token IDs differ')


def _load_smolvlm_processor(source, **options):
    from transformers import SmolVLMProcessor
    from transformers.utils import is_num2words_available

    if not is_num2words_available():
        raise ImportError('SmolVLM2 preprocessing requires num2words. Install it with '
                          'python -m pip install "num2words>=0.5.14"')
    try:
        processor = SmolVLMProcessor.from_pretrained(source, **options)
    except (OSError, ValueError) as error:
        raise ValueError(f'Cannot load SmolVLM2 processor assets from {source!r}. Use a snapshot with '
                         'the image processor configuration, tokenizer, and chat template.') from error
    if not processor.chat_template:
        raise ValueError(f'Missing SmolVLM2 chat template in {source!r}. Use a complete snapshot.')
    return processor


def _load_smolvla_backbone(model_id, policy_config, num_layers, options, assets_id):
    from safetensors import safe_open
    from transformers import AutoConfig, SmolVLMForConditionalGeneration
    from transformers.utils import SAFE_WEIGHTS_NAME, cached_file

    assets_id = assets_id or policy_config.get('vlm_model_name')
    if not isinstance(assets_id, str) or not assets_id.strip():
        raise ValueError('SmolVLA requires vlm_model_name or a backbone_assets_id with SmolVLM2 assets')
    asset_options = {}
    if '@' in assets_id and not Path(assets_id).is_dir():
        assets_id, revision = assets_id.rsplit('@', 1)
        asset_options['revision'] = revision

    config = AutoConfig.from_pretrained(assets_id, **asset_options)
    if config.model_type != 'smolvlm':
        raise ValueError('SmolVLA backbone assets must provide a Transformers SmolVLM config')
    total_layers = config.text_config.num_hidden_layers
    stored_layers = policy_config.get('num_vlm_layers', 0)
    if type(stored_layers) is not int or stored_layers > total_layers:
        raise ValueError('SmolVLA num_vlm_layers is incompatible with its SmolVLM config')
    available_layers = stored_layers if stored_layers > 0 else total_layers
    if type(num_layers) is not int or not 0 <= num_layers <= available_layers:
        raise ValueError(f'backbone_num_layers must be between 0 and {available_layers} for this SmolVLA checkpoint')
    config.text_config.num_hidden_layers = num_layers or available_layers

    processor = _load_smolvlm_processor(assets_id, **asset_options)
    weights_path = cached_file(model_id, SAFE_WEIGHTS_NAME, _commit_hash=policy_config.get('_commit_hash'))
    with safe_open(weights_path, framework='pt', device='cpu') as weights:
        state = {}
        for source_key in weights.keys():
            if not source_key.startswith(_SMOLVLA_VLM_PREFIX):
                continue
            key = source_key.removeprefix(_SMOLVLA_VLM_PREFIX)
            if key.startswith(_TEXT_LAYER_PREFIX):
                index = int(key.removeprefix(_TEXT_LAYER_PREFIX).split('.', 1)[0])
                if index >= config.text_config.num_hidden_layers:
                    continue
            state[key] = weights.get_tensor(source_key)
        if not state:
            raise ValueError('No SmolVLM weights found inside the SmolVLA checkpoint')

        # The checkpoint provides all retained weights. Only the config and
        # processor come from the original SmolVLM2 assets.
        model, report = SmolVLMForConditionalGeneration.from_pretrained(
            None, config=config, state_dict=state, output_loading_info=True, **options)
    errors = {name: items[:4] for name, items in report.items() if items}
    if errors:
        raise ValueError(f'Incompatible SmolVLA backbone weights: {errors}')
    return model, processor


def load_smolvlm(model_id, num_layers, renderer_device, flash_attention_2=False, assets_id=''):
    from transformers import PretrainedConfig, SmolVLMForConditionalGeneration
    options = dict(torch_dtype=torch.bfloat16)
    if flash_attention_2:
        device = torch.device(renderer_device)
        if device.type != 'cuda':
            raise ValueError('FlashAttention 2 requires a CUDA renderer_device')
        options.update(attn_implementation='flash_attention_2', device_map={'': str(device)})
    source_config, _ = PretrainedConfig.get_config_dict(model_id)
    if source_config.get('type') == 'smolvla':
        model, processor = _load_smolvla_backbone(model_id, source_config, num_layers, options, assets_id)
    elif source_config.get('model_type') == 'smolvlm':
        if assets_id:
            raise ValueError('backbone_assets_id requires a LeRobot SmolVLA checkpoint')
        processor = _load_smolvlm_processor(model_id)
        model = SmolVLMForConditionalGeneration.from_pretrained(model_id, **options)
        truncate_text_layers(model, num_layers)
    else:
        raise ValueError('Select a Transformers SmolVLM2 model or a LeRobot SmolVLA checkpoint')
    model.config.use_cache = False
    configure_processor(processor, model)
    return model, processor


def prepare_inputs(processor, model, prompts, images):
    if not prompts or len(prompts) != len(images) or not images[0]:
        raise ValueError('SmolVLM requires matching nonempty prompt/image batches')
    views = len(images[0])
    if any(len(sample) != views for sample in images):
        raise ValueError('SmolVLM requires the same number of views per sample')
    texts = []
    for prompt in prompts:
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError('SmolVLM requires nonempty task instruction text')
        # Reject special image placeholders in task text instead of silently
        # treating them as extra camera views.
        if processor.image_token in prompt:
            raise ValueError('Task instructions must not contain the SmolVLM image token')
        messages = [dict(role='user', content=[dict(type='text', text=prompt + '\n')] +
                         [dict(type='image') for _ in range(views)])]
        texts.append(processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=False))
    inputs = processor(text=texts, images=images, padding='longest', return_tensors='pt',
                       truncation=False, return_token_type_ids=False)
    # Preserve integer token IDs and bool pixel masks under BF16 loading.
    inputs = {key: value.to(device=model.device, dtype=model.dtype if value.is_floating_point() else value.dtype)
              for key, value in inputs.items()}
    if 'pixel_attention_mask' in inputs:
        inputs['pixel_attention_mask'] = inputs['pixel_attention_mask'].bool()
    side = model.config.vision_config.image_size
    if tuple(inputs['pixel_values'].shape) != (len(prompts), views, 3, side, side):
        raise ValueError('SmolVLM preprocessing must produce one square global image per rendered view')
    if inputs['input_ids'].shape[1] > model.config.text_config.max_position_embeddings:
        raise ValueError('SmolVLM instruction and views exceed the text context length')
    _, grid = spatial_shape(model)
    mask = inputs['input_ids'].eq(model.config.image_token_id)
    if not (mask.sum(-1) == views * grid * grid).all():
        raise ValueError('SmolVLM image-token count does not match the rendered views')
    if not inputs['attention_mask'][mask].bool().all():
        raise ValueError('SmolVLM image tokens must not be masked as padding')
    # Every image token must be able to attend to non-special instruction text.
    excluded = set(processor.tokenizer.all_special_ids) | {model.config.image_token_id}
    text_mask = inputs['attention_mask'].bool() & ~mask
    for token in excluded:
        text_mask &= inputs['input_ids'].ne(token)
    first_image = mask.long().argmax(-1)
    positions = torch.arange(mask.shape[1], device=mask.device)
    if not (text_mask & (positions[None] < first_image[:, None])).any(-1).all():
        raise ValueError('SmolVLM requires instruction text before the first image token')
    return inputs


def spatial_features(model, processor, inputs, num_views, with_context=False):
    width, grid = spatial_shape(model)
    # Call the multimodal core directly: no vocabulary logits, generation cache,
    # or tuple retaining every decoder layer's activations.
    core = model.model

    def encode():
        return core(**inputs, use_cache=False, output_hidden_states=False,
                    return_dict=True).last_hidden_state

    if torch.is_grad_enabled() and not core.training and model.is_gradient_checkpointing:
        # Joint chunk training uses prediction-mode crops and still needs
        # gradients. Transformers' built-in checkpointing only runs in train mode.
        from torch.utils.checkpoint import checkpoint
        hidden = checkpoint(encode, use_reentrant=False)
    else:
        hidden = encode()
    image_mask = inputs['input_ids'].eq(model.config.image_token_id)
    expected = num_views * grid * grid
    if not (image_mask.sum(-1) == expected).all():
        raise ValueError('SmolVLM image-token count does not match the requested spatial grid')
    tokens = hidden[image_mask].reshape(len(hidden), num_views, grid, grid, width)
    context = None
    if with_context:
        mask = inputs['attention_mask'].bool() & ~image_mask
        for token in processor.tokenizer.all_special_ids:
            mask &= inputs['input_ids'].ne(token)
        weights = mask.to(hidden.dtype)
        if not mask.any(-1).all():
            raise ValueError('SmolVLM requires nonempty instruction tokens')
        context = ((hidden.float() * weights[..., None]).sum(1) / weights.sum(1, keepdim=True)).float()
    # Same [B,D,views,H,W] layout as the existing PaliGemma path.
    return tokens.permute(0, 4, 1, 2, 3).contiguous(), context


def freeze_modules(model, *, vision=False, projector=False, language=False, prefix_layers=0):
    core = model.model
    decoder = core.text_model
    if type(prefix_layers) is not int or not 0 <= prefix_layers <= len(decoder.layers):
        raise ValueError('freeze_backbone_prefix_layers exceeds the retained SmolVLM layers')
    if vision:
        core.vision_model.requires_grad_(False)
    if projector:
        core.connector.requires_grad_(False)
    if language:
        decoder.requires_grad_(False)
    for layer in decoder.layers[:prefix_layers]:
        layer.requires_grad_(False)
    decoder.embed_tokens.requires_grad_(False)
    model.lm_head.requires_grad_(False)
