"""Exercise the real eval config branch without simulator/Torch imports."""

import ast
from itertools import product
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import yaml

from finetune.bridgevla.config import load_rlbench_configs

ROOT = Path(__file__).resolve().parents[1]


def _isolated_loader_config_branch():
    source = (ROOT / 'finetune/RLBench/eval.py').read_text(encoding='utf-8')
    function = next(node for node in ast.parse(source).body
                    if isinstance(node, ast.FunctionDef) and node.name == 'load_agent')
    prefix = []
    for node in function.body:
        if (isinstance(node, ast.Assign) and isinstance(node.value, ast.Call)
                and isinstance(node.value.func, ast.Name)
                and node.value.func.id == 'MVT'):
            break
        prefix.append(node)
    else:
        raise AssertionError('Cannot isolate the eval config branch before MVT')
    configs = ast.Tuple(elts=[ast.Name(id=name, ctx=ast.Load()) for name in ('exp_cfg', 'mvt_cfg')], ctx=ast.Load())
    function.body = prefix + [ast.Return(value=configs)]
    ast.fix_missing_locations(function)
    namespace = {
        'os': os,
        'load_rlbench_configs': load_rlbench_configs,
    }
    exec(compile(ast.Module(body=[function], type_ignores=[]), '<eval-config>', 'exec'), namespace)
    return namespace['load_agent']


class EvalPlaceWithMeanTest(unittest.TestCase):
    def test_rvt1_cli_override_and_rvt2_saved_config_for_all_flag_values(self):
        load_config = _isolated_loader_config_branch()
        flags = (False, True)
        with TemporaryDirectory() as directory:
            for layout, stage_two, configured_mean, use_input_mean in product(
                    ('saved', 'inline', 'override'), flags, flags, flags):
                with self.subTest(layout=layout, stage_two=stage_two, configured_mean=configured_mean,
                                  use_input_mean=use_input_mean):
                    model_dir = Path(directory) / layout
                    model_dir.mkdir(exist_ok=True)
                    exp_config = dict(rvt=dict(place_with_mean=configured_mean))
                    mvt_config = dict(stage_two=stage_two)
                    mvt_path = None
                    if layout == 'saved':
                        (model_dir / 'mvt_cfg.yaml').write_text(yaml.safe_dump(mvt_config), encoding='utf-8')
                    else:
                        exp_config['mvt'] = mvt_config
                        if layout == 'override':
                            exp_config['mvt'] = dict(stage_two=not stage_two)
                            mvt_path = model_dir / 'override.yaml'
                            mvt_path.write_text(yaml.safe_dump(mvt_config), encoding='utf-8')
                    (model_dir / 'exp_cfg.yaml').write_text(yaml.safe_dump(exp_config), encoding='utf-8')
                    exp, mvt = load_config(model_path=str(model_dir / 'model.pth'), mvt_cfg_path=mvt_path,
                                           use_input_place_with_mean=use_input_mean)
                    expected = configured_mean if stage_two or use_input_mean else True
                    self.assertIs(exp.rvt.place_with_mean, expected)
                    self.assertIs(mvt.stage_two, stage_two)
                    self.assertTrue(exp.is_frozen())
                    self.assertTrue(mvt.is_frozen())


if __name__ == '__main__':
    unittest.main()
