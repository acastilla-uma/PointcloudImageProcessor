import json
import unittest

import numpy as np

from spf_tool.comparacion_metricas import evaluate_cloud


class ComparisonMetricsTests(unittest.TestCase):
    def setUp(self):
        x, y = np.meshgrid(np.arange(5.), np.arange(5.))
        self.plane = np.column_stack((x.ravel(), y.ravel(), np.zeros(x.size)))

    def test_identical_plane_has_zero_discrepancy_and_serializes(self):
        metrics = evaluate_cloud(self.plane, self.plane, self.plane[:4], repeats=1)
        self.assertEqual(metrics['reference_sample_to_output']['rmse_m'], 0.)
        self.assertEqual(metrics['nearest_xy_height_proxy']['coverage'], 1.)
        self.assertEqual(metrics['nearest_xy_height_proxy']['signed_mean_m'], 0.)
        self.assertEqual(metrics['radius']['mean_neighbors'], 1.)
        self.assertEqual(metrics['knn']['queries_per_batch'], 4)
        self.assertGreaterEqual(metrics['knn']['batch_p50_ms'], 0.)
        json.dumps(metrics, allow_nan=False)

    def test_vertical_offset_has_known_distances_and_height(self):
        output = self.plane + [0., 0., .125]
        metrics = evaluate_cloud(output, self.plane, self.plane[:3], repeats=1)
        self.assertAlmostEqual(metrics['reference_sample_to_output']['rmse_m'], .125)
        self.assertEqual(metrics['reference_sample_to_output']['coverage_within_0_1m'], 0.)
        self.assertEqual(metrics['reference_sample_to_output']['coverage_within_0_2m'], 1.)
        self.assertAlmostEqual(metrics['nearest_xy_height_proxy']['signed_mean_m'], .125)
        self.assertAlmostEqual(metrics['output_sample_to_reference_sample_proxy']['rmse_m'], .125)

    def test_uncovered_height_uses_null_instead_of_nan(self):
        metrics = evaluate_cloud(self.plane + [100., 0., 0.], self.plane,
                                 self.plane[:2], repeats=1)
        height = metrics['nearest_xy_height_proxy']
        self.assertEqual(height['coverage'], 0.)
        self.assertIsNone(height['signed_mean_m'])
        self.assertIsNone(height['abs_height_difference']['rmse_m'])
        json.dumps(metrics, allow_nan=False)

    def test_rejects_invalid_arrays_and_repeat_count(self):
        invalid = [np.empty((0, 3)), np.zeros((3, 2)),
                   np.array([[0., 0., np.nan]]), np.array([['a', 'b', 'c']])]
        for array in invalid:
            with self.subTest(array=array):
                with self.assertRaises(ValueError):
                    evaluate_cloud(array, self.plane, self.plane, repeats=1)
        for repeats in (0, -1, 1.5, True):
            with self.subTest(repeats=repeats):
                with self.assertRaises(ValueError):
                    evaluate_cloud(self.plane, self.plane, self.plane, repeats=repeats)


if __name__ == '__main__':
    unittest.main()
