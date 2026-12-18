"""Small numerical checks against the installed published implementations."""
import importlib.util
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from spf_tool.comparar_superficies import wlop, rimls


class UpstreamTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(8)
        self.xyz = rng.uniform(.1, .9, (300, 3)).astype(np.float32)
        self.xyz[:, 2] = .25
        self.seeds = self.xyz[::4].copy()

    @unittest.skipUnless(importlib.util.find_spec('CGAL'), 'CGAL not installed')
    def test_cgal_wlop_preserves_analytic_plane_and_reduces_count(self):
        args = SimpleNamespace(tile=2., radius=.3, iterations=2)
        result, details = wlop(args, self.xyz, self.seeds)
        self.assertTrue(0 < len(result) < len(self.xyz))
        np.testing.assert_allclose(result[:, 2], .25, atol=1e-6)
        self.assertEqual(details['implementation'], 'CGAL')

    @unittest.skipUnless(importlib.util.find_spec('pymeshlab'), 'PyMeshLab not installed')
    def test_meshlab_rimls_projects_proxy_onto_analytic_plane(self):
        with tempfile.TemporaryDirectory(dir=Path(__file__).parent) as temp:
            output = Path(temp)
            np.save(output/'normals.npy', np.tile([0., 0., 1.], (len(self.xyz), 1)))
            self.seeds[:, 2] += .02
            result, details = rimls(SimpleNamespace(output=output), self.xyz, self.seeds)
            self.assertEqual(len(result), len(self.seeds))
            np.testing.assert_allclose(result[:, 2], .25, atol=1e-4)
            self.assertIn('MeshLab', details['implementation'])


if __name__ == '__main__':
    unittest.main()
