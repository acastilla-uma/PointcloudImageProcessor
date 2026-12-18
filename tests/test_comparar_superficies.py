import tempfile
import unittest
from pathlib import Path

import numpy as np

from spf_tool.comparar_superficies import read_xyz, write_xyz, voxel_centroids, normals_up


class SurfaceComparisonTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parent)
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)

    def test_binary_xyz_roundtrip_preserves_negative_and_fractional_coordinates(self):
        path = self.root / 'cloud.ply'
        original = np.array([[-2., .125, 7.], [1., -3.5, 0.]], dtype=np.float32)
        write_xyz(path, original)
        restored = read_xyz(path)
        self.assertIsInstance(restored, np.memmap)
        self.assertFalse(restored.flags.writeable)
        np.testing.assert_array_equal(restored, original)
        # Release Windows memory map before temporary-directory cleanup.
        del restored

    def test_rejects_truncated_and_extra_binary_payload(self):
        path = self.root / 'cloud.ply'
        write_xyz(path, np.array([[1., 2., 3.]], dtype=np.float32))
        content = path.read_bytes()
        for payload in (content[:-1], content + b'\0'):
            with self.subTest(size=len(payload)):
                path.write_bytes(payload)
                with self.assertRaisesRegex(ValueError, 'truncated'):
                    read_xyz(path)

    def test_rejects_non_xyz_and_mesh_headers(self):
        path = self.root / 'cloud.ply'
        headers = [
            'ply\nformat ascii 1.0\nelement vertex 1\nproperty float x\n'
            'property float y\nproperty float z\nend_header\n',
            'ply\nformat binary_little_endian 1.0\nelement vertex 1\n'
            'property double x\nproperty float y\nproperty float z\nend_header\n',
            'ply\nformat binary_little_endian 1.0\nelement vertex 1\n'
            'property float x\nproperty float y\nproperty float z\n'
            'property uchar red\nend_header\n',
            'ply\nformat binary_little_endian 1.0\nelement vertex 1\n'
            'property float x\nproperty float y\nproperty float z\n'
            'element face 0\nend_header\n',
        ]
        for header in headers:
            with self.subTest(header=header):
                path.write_bytes(header.encode('ascii') + bytes(12))
                with self.assertRaises(ValueError):
                    read_xyz(path)

    def test_writer_rejects_invalid_coordinates(self):
        invalid = (np.empty((0, 3)), np.zeros((2, 2)), [[0., np.nan, 1.]],
                   [[0., 1., np.inf]])
        for values in invalid:
            with self.subTest(values=values):
                with self.assertRaises(ValueError):
                    write_xyz(self.root / 'invalid.ply', values)

    def test_voxel_centroids_with_negative_coords_and_exact_boundaries(self):
        # Grid is anchored at the input minimum (-1, -2, -3).
        # x=-.5 and x=0 are exact half-open bin boundaries at spacing=.5.
        points = np.array([[-1., -2., -3.], [-.75, -2., -3.],
                           [-.5, -2., -3.], [-.25, -2., -3.],
                           [0., -2., -3.], [.25, -2., -3.],
                           [.5, -2., -3.]], dtype=np.float32)
        expected = np.array([[-.875, -2., -3.], [-.375, -2., -3.],
                             [.125, -2., -3.], [.5, -2., -3.]], dtype=np.float32)
        np.testing.assert_array_equal(voxel_centroids(points, .5), expected)
        np.testing.assert_array_equal(voxel_centroids(points[::-1], .5), expected)

    def test_voxel_keys_keep_three_axes_independent(self):
        points = np.array([[0., 0., 0.], [.25, .25, .25],
                           [0., 0., 1.], [0., 1., 0.], [1., 0., 0.]])
        result = voxel_centroids(points, 1.)
        expected = np.array([[.125, .125, .125], [0., 0., 1.],
                             [0., 1., 0.], [1., 0., 0.]], dtype=np.float32)
        np.testing.assert_array_equal(result, expected)

    def test_voxel_rejects_invalid_scale_and_nonfinite_input(self):
        for spacing in (0., -.1, np.nan, np.inf):
            with self.subTest(spacing=spacing):
                with self.assertRaises(ValueError):
                    voxel_centroids(np.zeros((1, 3)), spacing)
        with self.assertRaises(ValueError):
            voxel_centroids(np.array([[0., np.nan, 0.]]), 1.)

    def test_pca_normals_match_tilted_analytic_plane(self):
        x, y = np.meshgrid(np.linspace(-2., 2., 6), np.linspace(-2., 2., 6))
        points = np.column_stack((x.ravel(), y.ravel(),
                                  (.5*x + .25*y + 2.).ravel())).astype(np.float32)
        result = normals_up(points, k=12)
        expected = np.array([-.5, -.25, 1.])
        expected /= np.linalg.norm(expected)
        np.testing.assert_allclose(result, np.tile(expected, (len(points), 1)), atol=1e-6)
        np.testing.assert_allclose(np.linalg.norm(result, axis=1), 1., atol=1e-6)
        self.assertTrue(np.all(result[:, 2] > 0))


if __name__ == '__main__':
    unittest.main()
