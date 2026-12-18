import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from spf_tool.secuencia import process_sequence


class SequenceTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.work = Path(self.temp.name)
        self.input = self.work/'input'
        self.input.mkdir()
        self.output = self.work/'output'
        backend = patch('spf_tool.secuencia.require_rimls_backend')
        self.backend = backend.start()
        self.addCleanup(backend.stop)
        final_filter = patch('spf_tool.secuencia.apply_rimls', side_effect=self.fake_rimls)
        self.rimls = final_filter.start()
        self.addCleanup(final_filter.stop)

    def fake_rimls(self, source, destination, support_voxel, output_voxel):
        self.assertFalse(self.output.exists())
        self.assertEqual(source.read_text(), 'cloud fixture')
        destination.write_text('RIMLS fixture')
        return {'estado': 'completo', 'entrada': source.name, 'salida': destination.name,
                'voxel_soporte_m': support_voxel, 'voxel_salida_m': output_voxel}

    def fake_slam(self, root, config, output, binary, distribution):
        output.mkdir()
        (output/'trayectoria.csv').write_text('fixture')
        (output/'gps_enu.csv').write_text('gps fixture')

    @patch('spf_tool.secuencia.accumulate')
    @patch('spf_tool.secuencia.estimate_trajectory')
    def test_publishes_only_after_all_three_stages(self, slam, accumulate):
        slam.side_effect = self.fake_slam
        def inference(root, trajectory, output, *args):
            self.assertFalse(self.output.exists())
            self.assertTrue(trajectory.is_file())
            output.mkdir()
            (output/'informe.json').write_text('{}')
            (output/'filtrada.ply').write_text('cloud fixture')
            return {'capturas': [1, 2]}
        accumulate.side_effect = inference
        report = process_sequence(self.input, 'config', self.output)
        self.assertEqual(len(report['capturas']), 2)
        self.assertEqual((self.output/'gps_enu.csv').read_text(), 'gps fixture')
        self.assertEqual((self.output/'filtrada.ply').read_text(), 'cloud fixture')
        self.assertEqual((self.output/'filtrada_rimls.ply').read_text(), 'RIMLS fixture')
        saved = json.loads((self.output/'informe.json').read_text(encoding='utf-8'))
        details = json.loads((self.output/'rimls_informe.json').read_text(encoding='utf-8'))
        self.assertEqual(saved, report)
        self.assertEqual(saved['postprocesado']['rimls'], details)
        self.assertEqual(saved['nube_final'], 'filtrada_rimls.ply')
        self.rimls.assert_called_once()
        self.assertEqual(sorted(p.name for p in self.work.iterdir()), ['input', 'output'])

    @patch('spf_tool.secuencia.accumulate', side_effect=RuntimeError('inference failure'))
    @patch('spf_tool.secuencia.estimate_trajectory')
    def test_failed_second_stage_publishes_nothing_and_removes_staging(self, slam, accumulate):
        slam.side_effect = self.fake_slam
        with self.assertRaisesRegex(RuntimeError, 'inference failure'):
            process_sequence(self.input, 'config', self.output)
        self.assertEqual([p.name for p in self.work.iterdir()], ['input'])

    @patch('spf_tool.secuencia.estimate_trajectory')
    def test_existing_output_is_unchanged_before_backend_is_called(self, slam):
        self.output.mkdir()
        (self.output/'keep').write_text('original')
        with self.assertRaises(ValueError):
            process_sequence(self.input, 'config', self.output)
        slam.assert_not_called()
        self.assertEqual((self.output/'keep').read_text(), 'original')

    @patch('spf_tool.secuencia.accumulate')
    @patch('spf_tool.secuencia.estimate_trajectory')
    def test_rimls_failure_does_not_publish_partial_sequence(self, slam, accumulate):
        slam.side_effect = self.fake_slam
        def inference(root, trajectory, output, *args):
            output.mkdir()
            (output/'filtrada.ply').write_text('cloud fixture')
            return {'capturas': [1]}
        accumulate.side_effect = inference
        self.rimls.side_effect = RuntimeError('rimls failure')
        with self.assertRaisesRegex(RuntimeError, 'rimls failure'):
            process_sequence(self.input, 'config', self.output)
        self.assertEqual([p.name for p in self.work.iterdir()], ['input'])

    @patch('spf_tool.secuencia.estimate_trajectory')
    def test_missing_rimls_dependency_fails_before_slam(self, slam):
        self.backend.side_effect = RuntimeError('missing pymeshlab')
        with self.assertRaisesRegex(RuntimeError, 'missing pymeshlab'):
            process_sequence(self.input, 'config', self.output)
        slam.assert_not_called()
        self.assertEqual([p.name for p in self.work.iterdir()], ['input'])

    @patch('spf_tool.secuencia.estimate_trajectory')
    def test_invalid_rimls_scales_fail_before_slam(self, slam):
        for support, output in [(0., .2), (.1, .05), (.1, float('nan')), (float('inf'), .2)]:
            with self.subTest(support=support, output=output):
                with self.assertRaises(ValueError):
                    process_sequence(self.input, 'config', self.output,
                                     rimls_support_voxel=support, rimls_output_voxel=output)
        slam.assert_not_called()
        self.backend.assert_not_called()


if __name__ == '__main__':
    unittest.main()
