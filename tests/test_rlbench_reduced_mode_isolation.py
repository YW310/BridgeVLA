import unittest
from pathlib import Path

from finetune.bridgevla.config import get_cfg_defaults


ROOT = Path(__file__).resolve().parents[1]


class RLBenchReducedModeIsolationTest(unittest.TestCase):
    def test_original_and_8x40_launchers_are_separate(self):
        original = (ROOT / 'finetune/RLBench/train.sh').read_text()
        reduced = (ROOT / 'finetune/RLBench/train_8x40.sh').read_text()
        self.assertIn('GPUS_PER_NODE=2', original)
        self.assertIn('GPUS_PER_NODE="${GPUS_PER_NODE:-8}"', reduced)

    def test_safe_paligemma_optimization_profile_for_8x40(self):
        defaults = (ROOT / 'finetune/bridgevla/config.py').read_text()
        self.assertIn('_C.efficient_paligemma_forward = False', defaults)
        self.assertIn('_C.gpu_paligemma_preprocessing = False', defaults)
        self.assertIn('_C.flash_attention_2 = False', defaults)
        for name in ('rlbench_trend_8x40.yaml', 'rlbench_full_8x40.yaml'):
            profile = (
                ROOT / 'finetune/RLBench/configs' / name
            ).read_text()
            self.assertIn('efficient_paligemma_forward: True', profile)
            self.assertIn('gpu_paligemma_preprocessing: False', profile)

    def test_gpu_preprocessing_is_only_enabled_in_8x40_profiles(self):
        config_dir = ROOT / 'finetune/RLBench/configs'
        enabled = []
        for path in config_dir.glob('*.yaml'):
            if 'gpu_paligemma_preprocessing: True' in path.read_text():
                enabled.append(path.name)
        self.assertEqual(
            sorted(enabled),
            [],
        )

    def test_gpu_preprocessing_keeps_images_on_device(self):
        source = (
            ROOT / 'finetune/bridgevla/mvt/mvt_single.py'
        ).read_text()
        self.assertIn('def _prepare_paligemma_inputs_gpu', source)
        self.assertIn('pixel_values = F.interpolate(', source)
        self.assertIn('text_inputs = tokenizer(', source)
        self.assertIn('if self.use_gpu_paligemma_preprocessing:', source)

    def test_flash_attention_is_disabled_in_all_profiles(self):
        config_dir = ROOT / 'finetune/RLBench/configs'
        enabled = []
        for path in config_dir.glob('*.yaml'):
            if 'flash_attention_2: True' in path.read_text():
                enabled.append(path.name)
        self.assertEqual(
            sorted(enabled),
            [],
        )
        for name in ('rlbench_trend_8x40.yaml', 'rlbench_full_8x40.yaml'):
            profile = (config_dir / name).read_text()
            self.assertIn('flash_attention_2: False', profile)

    def test_flash_attention_loads_paligemma_on_the_local_cuda_device(self):
        source = (
            ROOT / 'finetune/bridgevla/mvt/mvt_single.py'
        ).read_text()
        self.assertIn('flash_device = torch.device(renderer_device)', source)
        self.assertIn(
            'model_kwargs["device_map"] = {"": str(flash_device)}', source
        )

    def test_8x40_profiles_freeze_gemma_prefix_and_projector(self):
        defaults = get_cfg_defaults()
        self.assertEqual(defaults.freeze_gemma_prefix_layers, 0)
        self.assertFalse(defaults.freeze_multimodal_projector)
        for name in ('rlbench_trend_8x40.yaml', 'rlbench_full_8x40.yaml'):
            with self.subTest(profile=name):
                profile = get_cfg_defaults()
                profile.merge_from_file(str(ROOT / 'finetune/RLBench/configs' / name))
                self.assertFalse(profile.gradient_checkpointing)
                self.assertEqual(profile.freeze_gemma_prefix_layers, 6)
                self.assertTrue(profile.freeze_multimodal_projector)
                self.assertEqual(profile.peract.gemma_lr, defaults.peract.gemma_lr)
                self.assertEqual(profile.peract.gemma_layer_lr_decay, defaults.peract.gemma_layer_lr_decay)

    def test_object_replay_root_is_an_explicit_training_argument(self):
        source = (ROOT / 'finetune/RLBench/train.py').read_text()
        self.assertIn(
            '--train_replay_storage_dir', source
        )
        self.assertIn(
            'exp_cfg.use_oracle_objects or exp_cfg.use_predicted_objects',
            source,
        )
        self.assertIn('if uses_object_replay and not cmd_args.train_replay_storage_dir:', source)
        self.assertIn(
            'cmd_args.train_replay_storage_dir or '
            'TRAIN_REPLAY_STORAGE_DIR',
            source,
        )
        self.assertIn(
            'train_replay_storage_dir,', source
        )

    def test_new_checkpoint_policy_is_guarded_by_global_batch_mode(self):
        source = (ROOT / 'finetune/RLBench/train.py').read_text()
        self.assertIn(
            'reduced_hardware_mode = exp_cfg.global_batch_size > 0', source
        )
        self.assertIn('if reduced_hardware_mode:', source)
        self.assertIn('should_save = i % 10 == 0', source)


if __name__ == '__main__':
    unittest.main()
