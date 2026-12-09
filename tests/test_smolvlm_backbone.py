"""Real tiny SmolVLM forwards; no network, pretrained weights or CUDA needed."""
import copy
import inspect
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
from PIL import Image
import pytest
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'finetune'))

from bridgevla.mvt.backbone_config import backbone_settings
from bridgevla.mvt.smolvlm import (
    configure_processor, freeze_modules, prepare_inputs, spatial_features,
    spatial_shape, truncate_text_layers,
)
from finetune.OHT.config import load
from finetune.OHT.model import load_weights, resume_fingerprint


@pytest.fixture
def tiny():
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import (
        PreTrainedTokenizerFast, SmolVLMConfig, SmolVLMForConditionalGeneration,
        SmolVLMImageProcessor, SmolVLMProcessor,
    )
    words = ['<pad>', '<unk>', '<s>', '</s>', '<image>', '<fake_token_around_image>',
             '<global-img>', '<end_of_utterance>', 'move', 'red', 'blue', 'left', 'right', 'target']
    tokenizer = Tokenizer(models.WordLevel(dict(zip(words, range(len(words)))), unk_token='<unk>'))
    tokenizer.pre_tokenizer = pre_tokenizers.Whitespace()
    tokenizer = PreTrainedTokenizerFast(tokenizer_object=tokenizer, pad_token='<pad>',
        unk_token='<unk>', bos_token='<s>', eos_token='</s>',
        additional_special_tokens=words[4:8])
    config = SmolVLMConfig(image_token_id=4, pad_token_id=0, scale_factor=2,
        vision_config=dict(hidden_size=8, intermediate_size=16, num_hidden_layers=1,
                           num_attention_heads=2, image_size=16, patch_size=4),
        text_config=dict(model_type='llama', vocab_size=32, hidden_size=16,
            intermediate_size=32, num_hidden_layers=3, num_attention_heads=2,
            num_key_value_heads=1, head_dim=8, pad_token_id=0, max_position_embeddings=128))
    config._attn_implementation = 'eager'
    model = SmolVLMForConditionalGeneration(config).eval()
    processor = SmolVLMProcessor(SmolVLMImageProcessor(
        size={'longest_edge': 64}, max_image_size={'longest_edge': 16},
        video_sampling=dict(video_size={'longest_edge': 16}, fps=1, max_frames=1)), tokenizer,
        image_seq_len=4, chat_template=(
            "{% for m in messages %}{% for c in m['content'] %}"
            "{% if c['type'] == 'text' %}{{ c['text'] }}{% else %}{{ '<image>' }}{% endif %}"
            "{% endfor %}{{ '<end_of_utterance>' }}{% endfor %}"))
    configure_processor(processor, model)
    return model, processor


def images(batch=2, views=3):
    rng = np.random.default_rng(7)
    return [[Image.fromarray(rng.integers(0, 256, (16, 16, 3), dtype=np.uint8))
             for _ in range(views)] for _ in range(batch)]


def test_real_processor_and_core_preserve_padding_view_order_and_skip_lm_head(tiny, monkeypatch):
    model, processor = tiny
    frames = images()
    prompts = ['move red target left', 'move blue']
    inputs = prepare_inputs(processor, model, prompts, frames)
    assert inputs['input_ids'].dtype == torch.long
    assert inputs['pixel_attention_mask'].dtype == torch.bool
    assert inputs['pixel_values'].shape == (2, 3, 3, 16, 16)
    assert not processor.do_image_splitting
    def no_logits(*args, **kwargs):
        raise AssertionError('Spatial extraction must not compute vocabulary logits')
    monkeypatch.setattr(model.lm_head, 'forward', no_logits)
    features, context = spatial_features(model, processor, inputs, 3, with_context=True)
    assert features.shape == (2, 16, 3, 2, 2) and context.shape == (2, 16)
    for index in range(2):
        single = prepare_inputs(processor, model, [prompts[index]], [frames[index]])
        expected, expected_context = spatial_features(model, processor, single, 3, True)
        torch.testing.assert_close(features[index:index + 1], expected, atol=1e-6, rtol=1e-5)
        torch.testing.assert_close(context[index:index + 1], expected_context, atol=1e-6, rtol=1e-5)
    # First view cannot depend on later views under causal attention. This also
    # checks that camera order is retained instead of interleaving batch rows.
    first_view = prepare_inputs(processor, model, [prompts[0]], [[frames[0][0]]])
    expected, _ = spatial_features(model, processor, first_view, 1)
    torch.testing.assert_close(features[0:1, :, :1], expected, atol=1e-6, rtol=1e-5)


def test_spatial_tokens_depend_on_instruction_and_backpropagate(tiny):
    model, processor = tiny
    freeze_modules(model, vision=True, projector=True, prefix_layers=1)
    frames = images(1) * 2
    inputs = prepare_inputs(processor, model, ['move red left', 'move blue right'], frames)
    features, _ = spatial_features(model, processor, inputs, 3)
    assert not torch.allclose(features[0], features[1], atol=1e-6, rtol=1e-5)
    features.square().mean().backward()
    assert all(p.grad is None for p in model.model.vision_model.parameters())
    assert all(p.grad is None for p in model.model.connector.parameters())
    assert all(p.grad is None for p in model.model.text_model.layers[0].parameters())
    assert model.model.text_model.layers[1].self_attn.q_proj.weight.grad.abs().sum() > 0
    assert model.lm_head.weight.grad is None


def test_pixel_shuffle_keeps_row_major_geometry_cells(tiny):
    from bridgevla.mvt.chunk_geometry import pool_chunk_geometry
    model, _ = tiny
    values = torch.arange(16.).reshape(1, 16, 1)
    shuffled = model.model.connector.pixel_shuffle(values, scale_factor=2)
    expected = torch.tensor([[[0., 1., 4., 5.], [2., 3., 6., 7.],
                              [8., 9., 12., 13.], [10., 11., 14., 15.]]])
    torch.testing.assert_close(shuffled, expected)
    xyz = values.reshape(1, 1, 1, 4, 4).expand(-1, -1, 3, -1, -1)
    points, valid = pool_chunk_geometry(xyz, torch.ones(1, 1, 1, 4, 4), (1, 2, 2))
    torch.testing.assert_close(points[0, :, 0], expected.mean(-1)[0])
    assert valid.all()


def test_layer_pruning_and_freezing_use_real_smol_components(tiny):
    model, _ = tiny
    truncate_text_layers(model, 2)
    assert len(model.model.text_model.layers) == model.config.text_config.num_hidden_layers == 2
    freeze_modules(model, vision=True, projector=True, prefix_layers=1)
    assert not any(p.requires_grad for p in model.model.vision_model.parameters())
    assert not any(p.requires_grad for p in model.model.connector.parameters())
    assert not any(p.requires_grad for p in model.model.text_model.layers[0].parameters())
    assert all(p.requires_grad for p in model.model.text_model.layers[1].parameters())
    assert not model.get_input_embeddings().weight.requires_grad
    assert not any('.layers.2.' in name for name in model.state_dict())
    with pytest.raises(ValueError, match='backbone_num_layers'):
        truncate_text_layers(model, 3)
    with pytest.raises(ValueError, match='freeze_backbone_prefix_layers'):
        freeze_modules(model, prefix_layers=3)


def single_policy(tiny, monkeypatch):
    from bridgevla.mvt import smolvlm
    from bridgevla.mvt.mvt_single import MVT
    from bridgevla.mvt.config import get_cfg_defaults
    model, processor = tiny
    monkeypatch.setattr(smolvlm, 'load_smolvlm', lambda *args: (model, processor))
    # Only the renderer's waypoint sampler is stubbed; the processor, VLM,
    # heatmap upsampler and action classifiers are the real implementations.
    sampler = SimpleNamespace(select_feat_from_hm=lambda points, feat: (feat.mean((-2, -1)),))
    monkeypatch.setitem(sys.modules, 'bridgevla.mvt.renderer', sampler)
    settings = dict(get_cfg_defaults())
    settings.update(img_size=16, img_patch_size=8, final_dim=16, cvx_up=True,
        inp_pre_con=False, backbone_type='smolvlm2', backbone_num_layers=0, wpt_img_aug=0.)
    kwargs = {key: settings[key] for key in inspect.signature(MVT).parameters if key in settings}
    renderer = SimpleNamespace(num_img=3,
        get_pt_loc_on_img=lambda points, **kwargs: points[:, :, None, :2].expand(-1, -1, 3, -1))
    return MVT(**kwargs, renderer=renderer, renderer_device='cpu')


def test_real_mvt_heatmap_action_chunk_gradients_and_checkpoint_roundtrip(tiny, monkeypatch, tmp_path):
    single = single_policy(tiny, monkeypatch)
    single.train()
    single.oht_return_chunk_tokens = True
    frame = torch.rand(2, 3, 6, 16, 16)
    options = dict(img=frame, language_goal=[[['move red left']], [['move blue']]],
                   wpt_local=torch.zeros(2, 3))
    output = single(**options)
    assert output['trans'].shape == (2, 3, 16, 16)
    assert output['feat'].shape == (2, 220)
    assert output['oht_chunk_tokens'].shape == (2, 12, 16)
    assert output['oht_chunk_grid_shape'] == (3, 2, 2)
    from finetune.OHT.chunk_model import ChunkDecoder
    from finetune.OHT.chunk_config import chunk_settings
    settings = chunk_settings(load(ROOT / 'finetune/OHT/configs/oht_chunk_v4_8x40.yaml'))
    settings.update(hidden_dim=8, layers=1, heads=2, horizon=2)
    decoder = ChunkDecoder(single.vlm_dim, settings)
    state = torch.zeros(2, 14)
    state[:, 6] = 1
    goal = torch.zeros(2, 8)
    goal[:, 6] = 1
    position, rotation, grip = decoder(output['oht_chunk_tokens'], output['oht_chunk_tokens'], state, goal)
    loss = output['trans'].square().mean() + output['feat'].square().mean() + position.square().mean() + grip.square().mean()
    optimizer = torch.optim.Adam(single.parameters(), lr=1e-3)
    loss.backward()
    assert single.model.model.connector.modality_projection.proj.weight.grad.abs().sum() > 0
    assert single.up0.net_out[0].weight.grad.abs().sum() > 0
    assert decoder.visual.weight.grad.abs().sum() > 0
    optimizer.step()
    # Token-only TCP encoding must skip heatmap/action heads and keep gradients.
    expected = single(**options)['oht_chunk_tokens']
    with monkeypatch.context() as patch:
        patch.setattr(single.up0, 'forward', lambda *args: pytest.fail('TCP branch ran a heatmap head'))
        local = single(**options, forward_no_feat=True, chunk_tokens_only=True)
        torch.testing.assert_close(local['oht_chunk_tokens'], expected)
    config = dict(mvt=dict(backbone_type='smolvlm2'))
    checkpoint = dict(model_state=single.state_dict(), config=config)
    path = tmp_path / 'smol.pth'
    torch.save(checkpoint, path)
    restored = copy.deepcopy(single)
    restored.model.model.text_model.layers[0].self_attn.q_proj.weight.data.zero_()
    agent = SimpleNamespace(_net_mod=restored, oht_backbone_config=backbone_settings(config['mvt']))
    load_weights(agent, path)
    actual = restored(**options)
    for name in ('trans', 'feat', 'oht_chunk_tokens'):
        torch.testing.assert_close(actual[name], single(**options)[name], atol=0, rtol=0)


@pytest.mark.parametrize('training', [False, True])
def test_waypoint_features_cover_edge_pixels_and_mask_outside_views(tiny, monkeypatch, training):
    from bridgevla.mvt import mvt_single

    single = single_policy(tiny, monkeypatch).train(training)
    monkeypatch.syspath_prepend(str(ROOT / 'finetune/bridgevla/libs/point-renderer'))
    from point_renderer.rvt_ops import select_feat_from_hm

    monkeypatch.setattr(mvt_single, 'select_feat_from_hm', select_feat_from_hm)
    monkeypatch.setattr(single, 'get_wpt', lambda **kwargs: torch.zeros(1, 3))
    projected = torch.tensor([[[[15., 15.], [12., 4.], [16., 12.]]]])
    monkeypatch.setattr(single, 'get_pt_loc_on_img', lambda *args, **kwargs: projected)
    single.oht_return_action_features = single.oht_return_chunk_tokens = True
    output = single(img=torch.rand(1, 3, 6, 16, 16), language_goal=[[['move red']]],
                    wpt_local=torch.zeros(1, 3))
    tokens = output['oht_chunk_tokens'].reshape(3, 2, 2, single.vlm_dim)
    local_features = output['oht_action_features'][0, 3 * single.vlm_dim:].reshape(3, -1)
    expected = torch.stack((tokens[0, 1, 1], tokens[1, 0, 1], torch.zeros_like(tokens[0, 0, 0])))
    torch.testing.assert_close(local_features, expected)


def test_smolvlm_rgb_conversion_saturates_augmentation_outliers(tiny, monkeypatch):
    from bridgevla.mvt import smolvlm

    single = single_policy(tiny, monkeypatch)
    frame = torch.zeros(1, 3, 6, 16, 16)
    frame[:, :, 3:6] = torch.tensor([-.04, .5, 1.04])[None, None, :, None, None]
    actual_prepare = smolvlm.prepare_inputs

    def check_pixels(processor, model, prompts, frames):
        assert frames[0][0].getpixel((0, 0)) == (0, 127, 255)
        return actual_prepare(processor, model, prompts, frames)

    monkeypatch.setattr(smolvlm, 'prepare_inputs', check_pixels)
    single(img=frame, language_goal=[[['move red']]], chunk_tokens_only=True)


def test_prediction_branch_checkpoints_smolvlm_without_switching_to_training(tiny):
    model, processor = tiny
    model.eval()
    inputs = prepare_inputs(processor, model, ['move red'], images(1))
    projection = model.model.text_model.layers[-1].self_attn.q_proj.weight
    expected, _ = spatial_features(model, processor, inputs, 3)
    expected.square().mean().backward()
    expected_grad = projection.grad.clone()
    model.zero_grad(set_to_none=True)

    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
    calls = []
    handle = model.model.register_forward_pre_hook(lambda module, args: calls.append(module.training))
    try:
        actual, _ = spatial_features(model, processor, inputs, 3)
        actual.square().mean().backward()
        assert calls == [False, False]
        torch.testing.assert_close(actual, expected)
        torch.testing.assert_close(projection.grad, expected_grad)
        calls.clear()
        with torch.no_grad():
            spatial_features(model, processor, inputs, 3)
        assert calls == [False]
    finally:
        handle.remove()


@pytest.mark.parametrize('name', ['oht_smolvlm2_500m', 'oht_chunk_v4_smolvlm2_500m'])
def test_light_presets_and_checkpoint_identity(name):
    config = load(ROOT / f'finetune/OHT/configs/{name}.yaml')
    identity = backbone_settings(config['mvt'])
    assert identity['type'] == 'smolvlm2' and identity['num_layers'] == 16
    assert identity['model_id'] == 'HuggingFaceTB/SmolVLM2-500M-Video-Instruct'
    assert 'assets_id' not in identity
    assert config['mvt']['img_patch_size'] == 28 and config['mvt']['final_dim'] == 960
    assert config['freeze_backbone_prefix_layers'] == 8
    assert not config['efficient_paligemma_forward'] and config['gradient_checkpointing']
    contract = dict(sha256='a' * 64)
    other = copy.deepcopy(config)
    other['mvt']['backbone_num_layers'] = 12
    assert resume_fingerprint(config, contract, None, 1) != resume_fingerprint(other, contract, None, 1)
    agent = SimpleNamespace(oht_backbone_config=identity)
    for initialize in (False, True):
        with pytest.raises(ValueError, match='backbone mismatch'):
            load_weights(agent, dict(config={}, model_state={}), initialize=initialize)
        with pytest.raises(ValueError, match='backbone mismatch'):
            load_weights(agent, dict(config=other, model_state={}), initialize=initialize)


@pytest.mark.parametrize('change', [dict(efficient_paligemma_forward=True),
    dict(gpu_paligemma_preprocessing=True), dict(freeze_gemma_prefix_layers=1),
    dict(freeze_backbone_prefix_layers=17)])
def test_invalid_smol_settings_fail_before_model_loading(change, tmp_path):
    import yaml
    config = load(ROOT / 'finetune/OHT/configs/oht_smolvlm2_500m.yaml')
    config.update(change)
    path = tmp_path / 'invalid.yaml'
    path.write_text(yaml.safe_dump(config), encoding='utf-8')
    with pytest.raises(ValueError):
        load(path)


def test_bad_image_count_tiling_and_processor_grid_fail_explicitly(tiny):
    model, processor = tiny
    with pytest.raises(ValueError, match='image token'):
        prepare_inputs(processor, model, ['move <image>'], images(1))
    processor.image_seq_len = 16
    with pytest.raises(ValueError, match='image_seq_len'):
        configure_processor(processor, model)
    processor.image_seq_len = 4
    inputs = prepare_inputs(processor, model, ['move red'], images(1))
    with pytest.raises(ValueError, match='image-token count'):
        spatial_features(model, processor, inputs, 2)


def save_smolvla_checkpoint(model, directory, vlm_model_name, omit=None):
    from safetensors.torch import save_file

    directory.mkdir(parents=True, exist_ok=True)
    (directory / 'config.json').write_text(json.dumps(dict(
        type='smolvla', vlm_model_name=vlm_model_name, num_vlm_layers=2)), encoding='utf-8')
    truncated = copy.deepcopy(model)
    truncate_text_layers(truncated, 2)
    state = {'model.vlm_with_expert.vlm.' + name: value.to(torch.bfloat16).contiguous()
             for name, value in truncated.state_dict().items() if name != omit}
    state['model.vlm_with_expert.lm_expert.layers.0.self_attn.q_proj.weight'] = torch.ones(4, 4)
    save_file(state, directory / 'model.safetensors')
    return truncated


def test_lerobot_hub_checkpoint_uses_bundled_vlm_weights_from_cache(tiny, monkeypatch, tmp_path):
    from transformers.utils import hub
    from bridgevla.mvt.smolvlm import load_smolvlm

    def snapshot(repo_id, revision):
        directory = tmp_path / ('models--' + repo_id.replace('/', '--'))
        (directory / 'refs').mkdir(parents=True)
        (directory / 'refs' / 'main').write_text(revision, encoding='utf-8')
        return directory / 'snapshots' / revision

    monkeypatch.setattr(hub, 'TRANSFORMERS_CACHE', str(tmp_path))
    monkeypatch.setattr(hub, '_is_offline_mode', True)
    model, processor = tiny
    assets_id = 'HuggingFaceTB/SmolVLM2-500M-Video-Instruct'
    assets = snapshot(assets_id, '1' * 40)
    model.config.save_pretrained(assets)
    processor.save_pretrained(assets)
    policy_id = 'lerobot/smolvla_base'
    expected = save_smolvla_checkpoint(model, snapshot(policy_id, '2' * 40), assets_id)

    # The underlying SmolVLM2 cache contains only its config/processor.
    actual, actual_processor = load_smolvlm(policy_id, 0, 'cpu')
    assert actual.dtype == torch.bfloat16
    assert actual.state_dict().keys() == expected.state_dict().keys()
    for name, value in actual.state_dict().items():
        torch.testing.assert_close(value, expected.state_dict()[name].to(value.dtype), rtol=0, atol=0)
    inputs = prepare_inputs(actual_processor, actual, ['move red'], images(1))
    tokens, _ = spatial_features(actual, actual_processor, inputs, 3)
    assert tokens.shape == (1, 16, 3, 2, 2) and torch.isfinite(tokens).all()
    with pytest.raises(ValueError, match='between 0 and 2'):
        load_smolvlm(policy_id, 3, 'cpu')


def test_lerobot_checkpoint_rejects_missing_vlm_weights(tiny, tmp_path):
    from bridgevla.mvt.smolvlm import load_smolvlm

    model, processor = tiny
    assets = tmp_path / 'smolvlm2'
    model.config.save_pretrained(assets)
    processor.save_pretrained(assets)
    checkpoint = tmp_path / 'smolvla'
    save_smolvla_checkpoint(model, checkpoint, str(assets), omit='model.vision_model.embeddings.patch_embedding.weight')
    with pytest.raises(ValueError, match='Incompatible SmolVLA backbone weights.*patch_embedding.weight'):
        load_smolvlm(str(checkpoint), 2, 'cpu')


@pytest.mark.parametrize('missing', ['processor assets', 'num2words'])
def test_lerobot_reports_processor_setup_errors_before_loading_weights(tiny, monkeypatch, tmp_path, missing):
    from bridgevla.mvt.smolvlm import load_smolvlm
    from transformers import utils

    model, processor = tiny
    assets = tmp_path / 'smolvlm2'
    model.config.save_pretrained(assets)
    policy = tmp_path / 'smolvla_base_org'
    policy.mkdir()
    (policy / 'config.json').write_text(json.dumps(dict(
        type='smolvla', vlm_model_name=str(assets), num_vlm_layers=2)), encoding='utf-8')
    if missing == 'num2words':
        processor.save_pretrained(assets)
        monkeypatch.setattr(utils, 'is_num2words_available', lambda: False)
        with pytest.raises(ImportError, match='python -m pip install.*num2words'):
            load_smolvlm(str(policy), 2, 'cpu')
    else:
        with pytest.raises(ValueError, match=r'Cannot load SmolVLM2 processor.*smolvlm2'):
            load_smolvlm(str(policy), 2, 'cpu')


@pytest.mark.parametrize('checkpoint_format', ['smolvlm', 'smolvla'])
def test_local_pretrained_loader_and_oht_construction_use_smol_freezing(tiny, monkeypatch, tmp_path, checkpoint_format):
    from bridgevla.mvt.smolvlm import load_smolvlm
    from finetune.OHT.model import build_agent
    model, processor = tiny
    assets_dir = tmp_path / 'smolvlm2'
    processor.save_pretrained(assets_dir)
    if checkpoint_format == 'smolvla':
        model.config.save_pretrained(assets_dir)
        source_dir = tmp_path / 'smolvla_base_org'
        save_smolvla_checkpoint(model, source_dir, 'HuggingFaceTB/SmolVLM2-500M-Video-Instruct')
        assets_id = str(assets_dir)
    else:
        model.save_pretrained(assets_dir)
        source_dir, assets_id = assets_dir, ''
    loaded, actual_processor = load_smolvlm(str(source_dir), 2, 'cpu', assets_id=assets_id)
    assert loaded.dtype == torch.bfloat16
    assert len(loaded.model.text_model.layers) == 2
    assert spatial_shape(loaded) == (16, 2)
    inputs = prepare_inputs(actual_processor, loaded, ['move red'], images(1))
    tokens, _ = spatial_features(loaded, actual_processor, inputs, 3)
    assert tokens.dtype == torch.bfloat16 and torch.isfinite(tokens).all()
    # Exercise build_agent -> outer MVT -> single MVT -> actual local HF loader.
    # The CUDA point renderer is the only replaced production component.
    monkeypatch.setitem(sys.modules, 'point_renderer.rvt_renderer',
                        SimpleNamespace(RVTBoxRenderer=lambda **kwargs: SimpleNamespace(num_img=3,
                            get_pt_loc_on_img=lambda points, **opts:
                                points[:, :, None, :2].expand(-1, -1, 3, -1))))
    monkeypatch.setitem(sys.modules, 'point_renderer.rvt_ops',
                        SimpleNamespace(select_feat_from_hm=lambda points, feat: (feat.mean((-2, -1)),)))
    config = load(ROOT / 'finetune/OHT/configs/oht_smolvlm2_500m.yaml')
    config['mvt'].update(backbone_model_id=str(source_dir), backbone_assets_id=assets_id, backbone_num_layers=2,
                         img_size=16, img_patch_size=8, final_dim=16,
                         use_point_renderer=True, cvx_up=True, inp_pre_con=False)
    config.update(freeze_backbone_prefix_layers=1, freeze_multimodal_projector=True)
    contract = dict(data_config=dict(rotation_classes=72, scene_bounds=[-1., -1., -1., 1., 1., 1.],
                                    cameras=['front'], image_size=[16, 16]))
    agent = build_agent(config, contract, torch.device('cpu'))
    single = agent._net_mod.mvt1
    assert single.backbone_type == 'smolvlm2' and single.vlm_dim == 16 and single.num_pat_img == 2
    assert single.model.model.text_model.gradient_checkpointing
    core = single.model.model
    assert not any(p.requires_grad for p in core.vision_model.parameters())
    assert not any(p.requires_grad for p in core.connector.parameters())
    assert not any(p.requires_grad for p in core.text_model.layers[0].parameters())
    assert all(p.requires_grad for p in core.text_model.layers[1].parameters())
    assert single.up0.net_out[0].weight.requires_grad
    out = single(img=torch.rand(1, 3, 6, 16, 16), language_goal=[[['move red']]],
                 wpt_local=torch.zeros(1, 3))
    out['trans'].square().mean().backward()
    assert core.text_model.layers[1].self_attn.q_proj.weight.grad.abs().sum() > 0
    trainable = {id(p) for group in agent._optimizer.param_groups for p in group['params']}
    assert id(core.connector.modality_projection.proj.weight) not in trainable
    assert id(core.text_model.layers[1].self_attn.q_proj.weight) in trainable
    with pytest.raises(ValueError, match='PaliGemma heatmap pretraining'):
        build_agent(config, contract, torch.device('cpu'), pretrain_path='unused-paligemma-weights')


def test_robopoint_smolvlm_pretraining_initializes_v4(tiny, monkeypatch, tmp_path):
    pytest.importorskip('accelerate')
    import yaml
    from safetensors.torch import load_file, save_file
    from bridgevla.mvt.heatmap_pretrain import MANIFEST_NAME, WEIGHTS_NAME
    from finetune.OHT.model import build_agent
    from pretrain.pretrain_smolvlm2 import ObjectHeatmapCollator, SmolVLM2ObjectHeatmap, main
    from pretrain.robopoint import RoboPointDataset

    model, processor = tiny
    snapshot = tmp_path / 'smolvlm2'
    model.save_pretrained(snapshot)
    processor.save_pretrained(snapshot)
    config = load(ROOT / 'finetune/OHT/configs/oht_chunk_v4_smolvlm2_500m.yaml')
    config['mvt'].update(backbone_model_id=str(snapshot), backbone_num_layers=2,
                         img_size=16, img_patch_size=8, final_dim=16)
    config['chunk_policy'].update(hidden_dim=16, heads=2, layers=1, action_position_scale=.1,
                                  proprio_center=[0.] * 7, proprio_scale=[1.] * 7)
    config['freeze_backbone_prefix_layers'] = 1
    config_path = tmp_path / 'smol-v4.yaml'
    config_path.write_text(yaml.safe_dump(config), encoding='utf-8')

    frame = images(batch=1, views=1)[0][0].resize((32, 24))
    frame.save(tmp_path / 'frame.png')
    detection = tmp_path / 'detection_data.json'
    detection.write_text(json.dumps([dict(image='frame.png', conversations=[
        dict(value='<image>\nPlease provide the bounding box coordinate of the region this sentence describes: red target'),
        dict(value='[0.125, 0.125, 0.375, 0.375]'),
        dict(value='Find blue target. Format the result as a list of tuples, i.e. [(x1, y1, w1, h1), (x2, y2, w2, h2), ...], '
                   'where x and y are the normalized pixel locations of the object centers, and w and h are the '
                   'normalized object widths and heights. All values of x, y, w, and h should be between 0 and 1.'),
        dict(value='[(0.25, 0.25, 0.1, 0.1), (0.75, 0.75, 0.1, 0.1)]'),
        dict(value='Is a target present?'), dict(value='Yes'),
    ])]), encoding='utf-8')
    dataset = RoboPointDataset(tmp_path, detection)
    assert len(dataset) == 2
    batch = ObjectHeatmapCollator(16)([dataset[0], dataset[1]])
    assert batch['prompts'] == ['red target', 'Find blue target.']
    assert batch['images'][0][0].size == (16, 16)
    targets = batch['targets']
    torch.testing.assert_close(targets.sum((1, 2, 3)), torch.ones(2))
    assert targets[0, 0].argmax().item() == 4 * 16 + 4
    assert targets[1, 0, 4, 4] == targets[1, 0, :8, :8].max()
    assert targets[1, 0, 12, 12] == targets[1, 0, 8:, 8:].max()
    assert targets[1, 0, 0, 15] == 0

    torch.manual_seed(42)
    before = SmolVLM2ObjectHeatmap(config, 'cpu')
    before.train()
    with torch.autocast('cpu', dtype=torch.bfloat16):
        loss = before(**batch)['loss']
    assert torch.isfinite(loss)
    loss.backward()
    assert before.model.model.connector.modality_projection.proj.weight.grad.abs().sum() > 0

    output = tmp_path / 'object-heatmap'
    train_args = ['--config', str(config_path), '--json-detection-path', str(detection),
                  '--image-folder', str(tmp_path), '--cpu',
                  '--batch-size', '2', '--max-steps', '2', '--save-steps', '1', '--learning-rate', '0.01']
    main([*train_args, '--output', str(output)])
    weights = load_file(str(output / WEIGHTS_NAME))
    assert (output / MANIFEST_NAME).is_file()
    resumed = tmp_path / 'resumed-object-heatmap'
    main([*train_args, '--output', str(resumed), '--resume', str(output / 'checkpoint-1')])
    for name, value in load_file(str(resumed / WEIGHTS_NAME)).items():
        torch.testing.assert_close(value, weights[name], atol=0, rtol=0)
    initial = before.state_dict()
    assert weights.keys() == initial.keys()
    for name in ('up0.net_out.0.weight', 'model.model.text_model.layers.1.self_attn.q_proj.weight',
                 'model.model.connector.modality_projection.proj.weight'):
        assert not torch.equal(weights[name], initial[name])
    frozen = 'model.model.text_model.layers.0.self_attn.q_proj.weight'
    torch.testing.assert_close(weights[frozen], initial[frozen], atol=0, rtol=0)

    monkeypatch.setitem(sys.modules, 'point_renderer.rvt_renderer',
                        SimpleNamespace(RVTBoxRenderer=lambda **kwargs: SimpleNamespace(num_img=3)))
    monkeypatch.setitem(sys.modules, 'point_renderer.rvt_ops',
                        SimpleNamespace(select_feat_from_hm=lambda points, feat: (feat.mean((-2, -1)),)))
    contract = dict(schema='oht_bridgevla_v4', chunk=dict(action_dt=.02, horizon=16),
                    data_config=dict(rotation_classes=72, scene_bounds=[-1.] * 3 + [1.] * 3,
                                     cameras=['front'], image_size=[16, 16]))
    agent = build_agent(config, contract, torch.device('cpu'), pretrain_path=output)
    single = agent.base._net_mod.mvt1
    state = single.state_dict()
    for name, value in weights.items():
        torch.testing.assert_close(state[name], value.to(state[name].dtype), atol=0, rtol=0)
    out = single(img=torch.rand(1, 3, 6, 16, 16), language_goal=[[['red target']]], forward_no_feat=True)
    assert out['trans'].shape == (1, 3, 16, 16) and torch.isfinite(out['trans']).all()

    changed = copy.deepcopy(config)
    changed['mvt'].update(img_size=20, img_patch_size=10)
    with pytest.raises(ValueError, match='geometry/configuration mismatch'):
        build_agent(changed, contract, torch.device('cpu'), pretrain_path=output)
    changed['mvt']['backbone_model_id'] = 'different-backbone'
    with pytest.raises(ValueError, match='backbone mismatch'):
        build_agent(changed, contract, torch.device('cpu'), pretrain_path=output)

    incomplete = tmp_path / 'incomplete'
    incomplete.mkdir()
    (incomplete / MANIFEST_NAME).write_bytes((output / MANIFEST_NAME).read_bytes())
    del weights['up0.net_out.0.weight']
    save_file(weights, str(incomplete / WEIGHTS_NAME))
    with pytest.raises(ValueError, match='checkpoint tensors.*up0.net_out.0.weight'):
        build_agent(config, contract, torch.device('cpu'), pretrain_path=incomplete)


def test_rlbench_smolvlm_heatmap_handoff_and_two_stage_training(tiny, monkeypatch, tmp_path):
    pytest.importorskip('accelerate')
    import yaml
    from safetensors.torch import load_file
    from bridgevla.models.bridgevla_agent import RVTAgent
    from bridgevla.mvt.mvt import MVT
    from pretrain.pretrain_smolvlm2 import load_pretraining_config, main
    from test_paligemma_runtime_compat import actual_function

    model, processor = tiny
    snapshot = tmp_path / 'smolvlm2'
    model.save_pretrained(snapshot)
    processor.save_pretrained(snapshot)
    preset = ROOT / 'finetune/RLBench/configs/rlbench_smolvlm2_500m.yaml'
    exp_cfg = yaml.safe_load(preset.read_text(encoding='utf-8'))
    identity = backbone_settings(exp_cfg['mvt'])
    assert identity == dict(type='smolvlm2', model_id='HuggingFaceTB/SmolVLM2-500M-Video-Instruct', num_layers=16)
    exp_cfg['freeze_backbone_prefix_layers'] = 1
    exp_cfg['mvt'].update(backbone_model_id=str(snapshot), backbone_num_layers=2, img_size=16,
                          img_patch_size=8, final_dim=16)
    exp_path = tmp_path / 'exp_cfg.yaml'
    exp_path.write_text(yaml.safe_dump(exp_cfg), encoding='utf-8')
    images(1, 1)[0][0].save(tmp_path / 'frame.png')
    annotation = tmp_path / 'detection_data.json'
    annotation.write_text(json.dumps([dict(image='frame.png', conversations=[
        dict(value='<image>\nPlease provide the bounding box coordinate of the region this sentence describes: red target'),
        dict(value='[0.25, 0.25, 0.5, 0.5]'),
    ])]), encoding='utf-8')
    output = tmp_path / 'pretrain'
    main(['--rlbench', '--config', str(exp_path), '--json-detection-path', str(annotation),
          '--image-folder', str(tmp_path), '--output', str(output), '--cpu', '--max-steps', '2'])

    class Renderer:
        num_img = 3

        def __init__(self, img_size, **kwargs):
            self.size = img_size

        def __call__(self, points, features, **kwargs):
            return features.mean(dim=0).expand(self.num_img, *self.size, features.shape[-1])

        def get_pt_loc_on_img(self, points, **kwargs):
            pixels = (points[..., :2] + 1) * (self.size[0] / 2)
            return pixels[:, :, None].expand(-1, -1, self.num_img, -1)

    monkeypatch.setitem(sys.modules, 'point_renderer.rvt_renderer', SimpleNamespace(RVTBoxRenderer=Renderer))
    monkeypatch.setitem(sys.modules, 'point_renderer.rvt_ops',
                        SimpleNamespace(select_feat_from_hm=lambda points, feat: (feat.mean((-2, -1)),)))
    cfg = load_pretraining_config(exp_path, rlbench=True)
    network = MVT(renderer_device='cpu', load_pretrain=True, pretrain_path=output, **cfg['mvt'])
    state = network.mvt1.state_dict()
    for name, weight in load_file(str(output / 'model.safetensors')).items():
        torch.testing.assert_close(state[name], weight.to(state[name].dtype), atol=0, rtol=0)
    freeze = actual_function('finetune/RLBench/train.py', 'freeze_backbone_modules')
    freeze(network, cfg['freeze_vision_tower'], freeze_backbone_prefix_layers=cfg['freeze_backbone_prefix_layers'])
    network.mvt1.enable_gradient_checkpointing()
    agent = RVTAgent(network=network, stage_two=True, rot_ver=1, scene_bounds=[-1.] * 3 + [1.] * 3,
                     cameras=['front'], **cfg['peract'], **cfg['rvt'])
    agent.build(training=True, device=torch.device('cpu'))
    network.train()
    output = network(pc=[torch.rand(8, 3), torch.rand(8, 3)], img_feat=[torch.rand(8, 3), torch.rand(8, 3)],
                     language_goal=[[['red target']], [['blue target']]], wpt_local=torch.zeros(2, 3),
                     rot_x_y=torch.zeros(2, 2, dtype=torch.long))
    assert output['trans'].shape == output['mvt2']['trans'].shape == (2, 3, 16, 16)
    q_trans, q_rot, q_grip, q_collision, _, _ = agent.get_q(output, (2, 3, 16, 16))
    assert q_trans.shape == (2, 256, 6) and q_rot.shape == (2, 216)
    loss = sum(tensor.square().mean() for tensor in (q_trans, q_rot, q_grip, q_collision))
    assert torch.isfinite(loss)
    loss.backward()
    core = network.mvt1.model.model
    assert all(param.grad is None for param in core.vision_model.parameters())
    assert all(param.grad is None for param in core.text_model.layers[0].parameters())
    assert core.connector.modality_projection.proj.weight.grad.abs().sum() > 0
    assert core.text_model.layers[1].self_attn.q_proj.weight.grad.abs().sum() > 0
    assert network.mvt1.up0.net_out[0].weight.grad.abs().sum() > 0
    agent._optimizer.step()
