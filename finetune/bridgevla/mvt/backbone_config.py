"""Backbone identity shared by configuration, construction and checkpoint loading."""

MODEL_IDS = {
    'paligemma': 'google/paligemma-3b-pt-224',
    'smolvlm2': 'HuggingFaceTB/SmolVLM2-500M-Video-Instruct',
}


def backbone_settings(mvt):
    kind = mvt.get('backbone_type', 'paligemma')
    if kind not in MODEL_IDS:
        raise ValueError('backbone_type must be paligemma or smolvlm2')
    model_id = mvt.get('backbone_model_id', '')
    if not isinstance(model_id, str):
        raise ValueError('backbone_model_id must be a string')
    assets_id = mvt.get('backbone_assets_id', '')
    if not isinstance(assets_id, str):
        raise ValueError('backbone_assets_id must be a string')
    layers = mvt.get('backbone_num_layers', 0)
    if type(layers) is not int or layers < 0:
        raise ValueError('backbone_num_layers must be a nonnegative integer (0 keeps all layers)')
    if kind == 'paligemma' and (layers or assets_id or model_id not in ('', MODEL_IDS[kind])):
        raise ValueError('Custom model IDs, assets and layer counts require backbone_type=smolvlm2')
    settings = dict(type=kind, model_id=model_id or MODEL_IDS[kind], num_layers=layers)
    if assets_id:
        settings['assets_id'] = assets_id
    return settings
