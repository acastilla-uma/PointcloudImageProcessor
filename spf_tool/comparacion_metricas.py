"""Geometric discrepancy and spatial-query benchmarks (coordinates in metres).

The reference is the measured cloud, not ground truth. The XY height proxy is
ambiguous where the cloud has multiple surfaces above the same horizontal point.
"""
import time

import numpy as np
from scipy.spatial import cKDTree


def _xyz(values, name):
    array = np.asarray(values)
    if array.ndim != 2 or array.shape[1] != 3 or not len(array):
        raise ValueError(f'{name} must be a nonempty N x 3 array.')
    if not np.issubdtype(array.dtype, np.number) or np.iscomplexobj(array):
        raise ValueError(f'{name} must contain real numbers.')
    # Bound temporary validation memory even for tens of millions of points.
    for start in range(0, len(array), 250_000):
        if not np.isfinite(array[start:start + 250_000]).all():
            raise ValueError(f'{name} contains non-finite coordinates.')
    return array


def _distances(values):
    values = np.asarray(values, dtype=np.float64)
    if not len(values):
        return {'count': 0, 'rmse_m': None, 'mean_m': None, 'p50_m': None,
                'p95_m': None, 'p99_m': None, 'max_m': None}
    percentiles = np.percentile(values, [50, 95, 99])
    return {'count': len(values), 'rmse_m': float(np.sqrt(np.mean(values**2))),
            'mean_m': float(np.mean(values)), 'p50_m': float(percentiles[0]),
            'p95_m': float(percentiles[1]), 'p99_m': float(percentiles[2]),
            'max_m': float(np.max(values))}


def _latency(call, repeats, count):
    call()  # Warm cache before reporting steady-state query timings.
    elapsed = []
    for _ in range(repeats):
        start = time.perf_counter()
        call()
        elapsed.append(time.perf_counter() - start)
    p50, p95 = np.percentile(elapsed, [50, 95])
    return {'repeats': repeats, 'queries_per_batch': count,
            'batch_p50_ms': float(p50 * 1000), 'batch_p95_ms': float(p95 * 1000),
            'amortized_p50_us_per_query': float(p50 * 1e6 / count),
            'amortized_p95_us_per_query': float(p95 * 1e6 / count)}


def evaluate_cloud(points, reference_sample, queries, repeats=5):
    """Evaluate a cloud using shared reference/query arrays across all methods.

    Builds exact SciPy KD trees, with one worker for comparable CPU timings.
    Both directed distance sets use at most 50,000 output points for the reverse
    direction, selected deterministically across array indices. The reverse
    reference tree contains only ``reference_sample``, so its distance is an
    upper-bound proxy relative to the full reference, not symmetric Chamfer.
    kNN and radius metrics benchmark geometry lookups, not vehicle simulation.
    Trees are released sequentially to limit memory for the full baseline cloud.
    """
    points = _xyz(points, 'points')
    reference_sample = _xyz(reference_sample, 'reference_sample')
    queries = _xyz(queries, 'queries')
    if isinstance(repeats, bool) or not isinstance(repeats, (int, np.integer)) or repeats < 1:
        raise ValueError('repeats must be a positive integer.')
    started = time.perf_counter()
    tree = cKDTree(points)
    build_seconds = time.perf_counter() - started
    k = min(8, len(points))
    knn = _latency(lambda: tree.query(queries, k=k, workers=1), repeats, len(queries))
    radius = _latency(lambda: tree.query_ball_point(
        queries, .2, workers=1, return_length=True), repeats, len(queries))
    radius_counts = tree.query_ball_point(queries, .2, workers=1, return_length=True)
    forward, _ = tree.query(reference_sample, workers=1)
    result = {
        'points': len(points), 'xyz_float32_bytes': len(points) * 3 * 4,
        'kdtree_build_s': float(build_seconds),
        'kdtree_data_and_indices_bytes': int(tree.data.nbytes + tree.indices.nbytes),
        'kdtree_memory_note': 'Data and indices only; excludes node overhead and source array.',
        'knn': {'k': k, 'workers': 1, **knn},
        'radius': {'radius_m': .2, 'workers': 1, 'count_only': True,
                   'mean_neighbors': float(np.mean(radius_counts)), **radius},
        'reference_sample_to_output': {
            **_distances(forward),
            'coverage_within_0_05m': float(np.mean(forward <= .05)),
            'coverage_within_0_1m': float(np.mean(forward <= .1)),
            'coverage_within_0_2m': float(np.mean(forward <= .2))},
        'interpretation': 'Discrepancy from measured reference; not ground-truth error or physical validation.'}
    del tree
    sample_count = min(50_000, len(points))
    indices = np.linspace(0, len(points) - 1, sample_count, dtype=np.int64)
    reverse_tree = cKDTree(reference_sample)
    reverse, _ = reverse_tree.query(points[indices], workers=1)
    result['output_sample_to_reference_sample_proxy'] = {
        **_distances(reverse),
        'sampling': 'Up to 50000 output indices evenly spaced in file order.',
        'reference_points': len(reference_sample),
        'interpretation': 'Sampled-reference upper-bound proxy; not symmetric Chamfer.'}
    del reverse_tree
    started = time.perf_counter()
    xy_tree = cKDTree(points[:, :2])
    xy_build_seconds = time.perf_counter() - started
    horizontal, nearest = xy_tree.query(reference_sample[:, :2], workers=1)
    accepted = horizontal <= .2
    height_delta = points[nearest[accepted], 2] - reference_sample[accepted, 2]
    result['nearest_xy_height_proxy'] = {
        'horizontal_gate_m': .2, 'coverage': float(np.mean(accepted)),
        'abs_height_difference': _distances(np.abs(height_delta)),
        'signed_mean_m': float(np.mean(height_delta)) if len(height_delta) else None,
        'xy_kdtree_build_s': float(xy_build_seconds),
        'interpretation': 'Nearest XY point height; ambiguous for vegetation, walls and multilayer surfaces.'}
    return result
