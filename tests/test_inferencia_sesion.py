"""Regressions for SPF preprocessing, outputs and persistent model lifetime."""
import hashlib
from pathlib import Path
from types import ModuleType, SimpleNamespace
import tempfile
import unittest
from unittest.mock import Mock, patch

import numpy as np
import torch

from spf_tool import cli


class TinyModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.gain = torch.nn.Parameter(torch.tensor(2.0))
        self.inputs = []

    def forward(self, tensor):
        self.inputs.append(tensor.detach().clone())
        score = tensor[:, :1]
        return torch.cat((-score, score, torch.ones_like(score) * self.gain), dim=1)


class InferenceRegressionTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.checkpoint = self.root / 'weights.pt'
        self.checkpoint.write_bytes(b'small deterministic fixture')
        (self.root / 'ModelConfig.yaml').write_text(
            'input_channel: 4\noutput_mask: true\ninput_height: 2\ninput_width: 3\n', encoding='utf8')
        self.set_residual(True)
        self.args = SimpleNamespace(repo=str(self.root), checkpoint=str(self.checkpoint),
                                    depth=None, rgb_only_experimental=False, device='cpu')
        self.rgb = np.array([[[0, 40, 80], [255, 10, 0], [128, 128, 128]],
                             [[255, 255, 255], [0, 0, 0], [100, 50, 10]]], dtype=np.uint8)
        self.depth = np.arange(6, dtype=np.float32).reshape(2, 3)
        self.models = []

        def build(**config):
            model = TinyModel()
            self.models.append(model)
            return model

        self.build = Mock(side_effect=build)
        module = ModuleType('semantic_front_end_filter.models')
        module.UnetAdaptiveBins = SimpleNamespace(build=self.build)
        self.modules = patch.dict('sys.modules', {'semantic_front_end_filter.models': module})
        self.modules.start()
        self.addCleanup(self.modules.stop)
        self.loader = patch('torch.load', return_value={'model': {'module.gain': torch.tensor(2.0),
                                                                 'module.conv_out.0.bias': torch.zeros(1)}})
        self.load = self.loader.start()
        self.addCleanup(self.loader.stop)

    def set_residual(self, value):
        (self.root / 'TrainConfig.yaml').write_text('sprase_traj_mask: ' + value.__str__().lower() + '\n', encoding='utf8')

    def test_preprocessing_residual_mask_and_metadata(self):
        mask, estimated, filtered, info = cli.infer(self.args, self.rgb, self.depth)
        expected_mask = (self.rgb[:, :, 0] / 255 > .387).astype(np.uint8)
        np.testing.assert_array_equal(mask, expected_mask)
        np.testing.assert_allclose(estimated, self.depth + 2)
        np.testing.assert_allclose(filtered, np.where(expected_mask, self.depth + 2, self.depth))
        raw = np.concatenate((self.rgb.astype(np.float32) / 255, self.depth[..., None]), axis=2)
        normalized = (raw - [.387, .394, .404, .120]) / [.322, .32, .30, 1.17]
        np.testing.assert_allclose(self.models[0].inputs[0][0].numpy(), normalized.transpose(2, 0, 1), rtol=1e-6, atol=1e-7)
        self.assertEqual(info['checkpoint_sha256'], hashlib.sha256(self.checkpoint.read_bytes()).hexdigest())
        self.assertEqual(info['input'], 'RGB + profundidad proyectada')
        self.assertEqual(info['device'], 'cpu')

    def test_absolute_depth_and_explicit_rgb_only(self):
        self.set_residual(False)
        self.args.rgb_only_experimental = True
        mask, estimated, filtered, info = cli.infer(self.args, self.rgb)
        np.testing.assert_array_equal(estimated, np.full((2, 3), 2, dtype=np.float32))
        np.testing.assert_array_equal(filtered, np.where(mask, 2, 0))
        self.assertEqual(info['input'], 'RGB + profundidad cero: experimental')

    def test_rejects_invalid_depth_and_dimensions(self):
        for depth in (np.zeros((1, 3)), np.full((2, 3), np.nan), np.full((2, 3), -1)):
            with self.subTest(depth=depth), self.assertRaisesRegex(ValueError, 'profundidad .npy'):
                cli.infer(self.args, self.rgb, depth)
        with self.assertRaisesRegex(ValueError, 'Dimensiones requeridas'):
            cli.infer(self.args, self.rgb[:1], self.depth[:1])

    def test_rejects_missing_depth_and_nonboolean_residual(self):
        with self.assertRaisesRegex(ValueError, 'Se requiere --depth'):
            cli.infer(self.args, self.rgb)
        self.set_residual('invalid')
        with self.assertRaisesRegex(ValueError, 'sprase_traj_mask'):
            cli.infer(self.args, self.rgb, self.depth)

    def test_session_reuses_model_configuration_and_streamed_hash(self):
        original_open = Path.open
        hash_reads = []

        def tracked_open(path, *args, **kwargs):
            if path == self.checkpoint and args and args[0] == 'rb':
                hash_reads.append(path)
            return original_open(path, *args, **kwargs)

        with patch.object(Path, 'open', tracked_open), patch.object(Path, 'read_bytes', side_effect=AssertionError('Hash must stream')):
            session = cli.InferenceSession(self.args)
            # Once loaded, no per-frame reads of checkpoint or configuration are needed.
            (self.root / 'ModelConfig.yaml').unlink()
            (self.root / 'TrainConfig.yaml').unlink()
            self.checkpoint.unlink()
            first = session.predict(self.rgb, self.depth)
            second = session.predict(self.rgb, self.depth + 10)
        self.assertEqual(self.build.call_count, 1)
        self.assertEqual(self.load.call_count, 1)
        self.assertEqual(len(hash_reads), 1)
        self.assertEqual(len(self.models[0].inputs), 2)
        np.testing.assert_array_equal(first[0], second[0])
        np.testing.assert_allclose(second[1] - first[1], 10)
        self.assertEqual(first[3]['checkpoint_sha256'], second[3]['checkpoint_sha256'])

    def test_wrapper_and_session_have_equivalent_outputs(self):
        for residual in (False, True):
            with self.subTest(residual=residual):
                self.set_residual(residual)
                session_result = cli.InferenceSession(self.args).predict(self.rgb, self.depth)
                wrapper_result = cli.infer(self.args, self.rgb, self.depth)
                for left, right in zip(session_result[:3], wrapper_result[:3]):
                    np.testing.assert_array_equal(left, right)
                for key in ('device', 'torch', 'checkpoint_sha256', 'input'):
                    self.assertEqual(session_result[3][key], wrapper_result[3][key])

    def test_rejects_rgb_shapes_and_unexpected_checkpoint_parameters(self):
        session = cli.InferenceSession(self.args)
        for rgb in (np.zeros((2, 3)), np.zeros((2, 3, 4))):
            with self.subTest(shape=rgb.shape), self.assertRaisesRegex(ValueError, 'H×W×3'):
                session.predict(rgb, self.depth)
        self.load.return_value = {'model': {'gain': torch.tensor(2.0), 'foreign': torch.zeros(1)}}
        with self.assertRaisesRegex(ValueError, 'Parámetros inesperados.*foreign'):
            cli.InferenceSession(self.args)

    def test_file_depth_and_explicit_override(self):
        depth_path = self.root / 'depth.npy'
        np.save(depth_path, self.depth)
        self.args.depth = str(depth_path)
        session = cli.InferenceSession(self.args)
        np.testing.assert_allclose(session.predict(self.rgb)[1], self.depth + 2)
        np.testing.assert_allclose(session.predict(self.rgb, self.depth + 5)[1], self.depth + 7)


if __name__ == '__main__':
    unittest.main()
