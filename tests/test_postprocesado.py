import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from spf_tool.comparar_superficies import read_xyz, write_xyz
from spf_tool.postprocesado import apply_rimls, require_rimls_backend


class PostprocessingTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(dir=Path(__file__).parent)
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.source, self.output = self.root/'input.ply', self.root/'output.ply'

    @patch('spf_tool.postprocesado.require_rimls_backend')
    def test_does_not_overwrite_input_or_existing_destination(self, backend):
        self.source.write_bytes(b'original')
        self.output.write_bytes(b'existing')
        for destination in [self.source, self.output]:
            with self.assertRaises(ValueError):
                apply_rimls(self.source, destination)
        backend.assert_not_called()
        self.assertEqual(self.source.read_bytes(), b'original')
        self.assertEqual(self.output.read_bytes(), b'existing')

    def test_real_filter_reduces_plane_and_preserves_input(self):
        try:
            require_rimls_backend()
        except (ImportError, RuntimeError) as exc:
            self.skipTest(str(exc))
        rng = np.random.default_rng(9)
        points = rng.uniform(.1, .9, (500, 3)).astype(np.float32)
        points[:, 2] = .25
        write_xyz(self.source, points)
        original = self.source.read_bytes()
        report = apply_rimls(self.source, self.output, .05, .1)
        result = read_xyz(self.output)
        self.assertTrue(0 < len(result) < len(points))
        np.testing.assert_allclose(result[:, 2], .25, atol=1e-5)
        self.assertEqual(self.source.read_bytes(), original)
        self.assertEqual(report['sha256_entrada'], hashlib.sha256(original).hexdigest())
        self.assertEqual(report['puntos_salida'], len(result))
        self.assertEqual(report['salida'], self.output.name)
        json.dumps(report, allow_nan=False)

    def test_tiny_cloud_is_retained_without_claiming_projection(self):
        try:
            require_rimls_backend()
        except (ImportError, RuntimeError) as exc:
            self.skipTest(str(exc))
        write_xyz(self.source, [[0., 0., 0.], [1., 1., 1.]])
        report = apply_rimls(self.source, self.output)
        self.assertEqual(report['parametros']['unprojected_sparse_proxy_points'], 2)
        np.testing.assert_array_equal(read_xyz(self.output), read_xyz(self.source))


if __name__ == '__main__':
    unittest.main()
