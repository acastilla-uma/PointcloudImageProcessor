import copy
import csv
import hashlib
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

from spf_tool.slam import GPS_VALUES, IMU_VALUES, audit_sequence


STAMP = 1_581_791_678_433_744_128


def write_csv(path, rows):
    with path.open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def fixture(root):
    (root / 'nubes').mkdir()
    (root / 'imagenes').mkdir()
    (root / 'resumen.json').write_text('{}', encoding='utf-8')
    points = np.zeros(2, dtype=[('x', '<f4'), ('y', '<f4'), ('z', '<f4'),
                               ('intensity', '<f4'), ('t', '<u4'), ('ring', 'u1')])
    points['x'] = 1
    points['t'] = [0, 10_000_000]
    points['ring'] = [0, 63]
    np.save(root / 'nubes' / f'{STAMP}.npy', points, allow_pickle=False)
    # Contents are not decoded by preflight: SPF image validation belongs to its own gate.
    (root / 'imagenes' / f'{STAMP}.png').write_bytes(b'fixture')
    rows = []
    for index, stamp in enumerate((STAMP - 10_000_000, STAMP, STAMP + 10_000_000, STAMP + 20_000_000)):
        row = {'id': index, 'tiempo_ns': stamp, 'frame': 'imu_link'}
        row.update(dict.fromkeys(IMU_VALUES, 0))
        row['orientacion_w'] = 1
        rows.append(row)
    write_csv(root / 'imu.csv', rows)
    gps = []
    for index, stamp in enumerate((STAMP - 10_000_000, STAMP + 20_000_000)):
        row = {'id': index, 'tiempo_ns': stamp, 'frame': 'imu_link'}
        row.update(dict.fromkeys(GPS_VALUES, 0))
        row.update(latitud=30, longitud=-96, altitud=40)
        gps.append(row)
    write_csv(root / 'gps.csv', gps)
    pair = {'imagen': f'imagenes/{STAMP}.png', 'nube': f'nubes/{STAMP}.npy',
            'tiempo_imagen_ns': STAMP, 'tiempo_nube_ns': STAMP,
            'diferencia_ms': 0, 'frame_camara': 'camera', 'frame_lidar': 'lidar'}
    write_csv(root / 'correspondencias.csv', [pair])
    config = {'schema_version': 1, 'sequence': '00004',
              'point_time': {'unit': 'ns', 'reference': 'scan_start', 'header_reference': 'scan_start', 'source': 'synthetic fixture'},
              'calibration': {'T_imu_lidar': np.eye(4).tolist(), 'imu_lidar_source': 'synthetic fixture',
                              'gps_antenna_in_imu_m': [0, 0, 0], 'gps_lever_arm_source': 'synthetic fixture'},
              'imu': {'max_gap_ms': 11, 'convention_source': 'synthetic fixture', 'time_offset_ns': 0},
              'gps': {'unknown_covariance_sigma_m': [2, 2, 3], 'noise_source': 'synthetic fixture', 'time_offset_ns': 0},
              'backend': {'name': 'lio-sam', 'environment': 'WSL', 'distribution': 'Ubuntu', 'revision': 'a' * 40}}
    return config, rows, gps, pair


class SlamPreflightTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name) / 'input with spaces'
        self.root.mkdir()
        self.config, self.imu, self.gps, self.pair = fixture(self.root)

    def codes(self, config=None):
        result = audit_sequence(self.root, self.config if config is None else config)
        return {issue['code'] for issue in result['issues']}, result

    def test_valid_audit_preserves_inputs_and_exact_nanoseconds(self):
        before = {str(path): hashlib.sha256(path.read_bytes()).hexdigest() for path in self.root.rglob('*') if path.is_file()}
        codes, result = self.codes()
        self.assertFalse(codes, result['issues'])
        self.assertEqual(result['status'], 'preflight-passed')
        self.assertEqual(result['scans'][0]['time_ns'], STAMP)
        self.assertEqual(result['scans'][0]['end_ns'], STAMP + 10_000_000)
        self.assertEqual(result['sensors']['imu']['valid_rows'], 4)
        self.assertEqual(result['sensors']['gps']['unknown_covariance_rows'], 2)
        self.assertIn('no estima poses', result['next_gate'])
        after = {str(path): hashlib.sha256(path.read_bytes()).hexdigest() for path in self.root.rglob('*') if path.is_file()}
        self.assertEqual(before, after)

    def test_unknown_covariance_requires_explicit_positive_noise(self):
        self.config['gps']['unknown_covariance_sigma_m'] = [0, 2, 3]
        self.assertIn('gps.unknown_covariance', self.codes()[0])

    def test_missing_configuration_aggregates_errors_without_guessing_time(self):
        codes, result = self.codes({})
        self.assertIn('config.point_time', codes)
        self.assertIn('config.imu_lidar', codes)
        self.assertIn('config.gps_lever_arm', codes)
        self.assertIn('gps.unknown_covariance', codes)
        self.assertNotIn('start_ns', result['scans'][0])

    def test_integer_timestamp_does_not_accept_float_or_scientific_notation(self):
        self.imu[0]['tiempo_ns'] = '1.581791678e18'
        write_csv(self.root / 'imu.csv', self.imu)
        self.assertIn('imu.row', self.codes()[0])

    def test_duplicate_imu_stamp_and_nonunit_quaternion_are_errors(self):
        self.imu[1]['tiempo_ns'] = self.imu[0]['tiempo_ns']
        self.imu[2]['orientacion_w'] = 0
        write_csv(self.root / 'imu.csv', self.imu)
        codes, result = self.codes()
        messages = ' '.join(issue['message'] for issue in result['issues'])
        self.assertIn('imu.row', codes)
        self.assertIn('duplicado', messages)
        self.assertIn('cuaternión', messages)

    def test_unsorted_imu_is_sorted_and_maximum_gap_is_checked(self):
        write_csv(self.root / 'imu.csv', self.imu[::-1])
        codes, result = self.codes()
        self.assertFalse(codes)
        self.assertTrue(result['sensors']['imu']['was_unsorted'])
        self.config['imu']['max_gap_ms'] = 5
        self.assertIn('imu.gap', self.codes()[0])

    def test_sensor_coverage_cannot_extrapolate_scan_tail(self):
        write_csv(self.root / 'imu.csv', self.imu[:2])
        codes, result = self.codes()
        self.assertIn('imu.coverage', codes)
        self.assertEqual(result['sensors']['imu']['uncovered_scans'], 1)

    def test_pair_selection_is_stable_and_reused_scan_contributes_once(self):
        rows = []
        for time in (STAMP + 2_000_000, STAMP - 1_000_000, STAMP + 1_000_000):
            (self.root / 'imagenes' / f'{time}.png').write_bytes(b'fixture')
            row = copy.copy(self.pair)
            row.update(imagen=f'imagenes/{time}.png', tiempo_imagen_ns=time, diferencia_ms=(STAMP-time)/1e6)
            rows.append(row)
        write_csv(self.root / 'correspondencias.csv', rows)
        codes, result = self.codes()
        self.assertFalse(codes)
        self.assertEqual(result['selection']['reused_cloud_rows'], 2)
        self.assertEqual(result['selection']['pairs'][0]['image_time_ns'], STAMP - 1_000_000)

    def test_route_escape_and_pair_timestamp_mismatch_are_errors(self):
        self.pair['imagen'] = '../outside.png'
        write_csv(self.root / 'correspondencias.csv', [self.pair])
        self.assertIn('pairs.row', self.codes()[0])
        self.pair['imagen'] = f'imagenes/{STAMP}.png'
        self.pair['tiempo_nube_ns'] = STAMP + 1
        write_csv(self.root / 'correspondencias.csv', [self.pair])
        self.assertIn('pairs.row', self.codes()[0])

    def test_cloud_without_image_is_inventoried_for_slam(self):
        cloud = self.root / 'nubes' / f'{STAMP}.npy'
        (self.root / 'nubes' / f'{STAMP+1}.npy').write_bytes(cloud.read_bytes())
        codes, result = self.codes()
        self.assertFalse(codes)
        self.assertEqual(len(result['scans']), 2)
        self.assertEqual(len(result['selection']['pairs']), 1)

    def test_cloud_ring_out_of_bounds_and_matrix_reflection_are_rejected(self):
        path = self.root / 'nubes' / f'{STAMP}.npy'
        raw = np.load(path, allow_pickle=False)
        raw['ring'][0] = 64
        np.save(path, raw, allow_pickle=False)
        self.config['calibration']['T_imu_lidar'][0][0] = -1
        codes, _ = self.codes()
        self.assertIn('cloud.input', codes)
        self.assertIn('config.imu_lidar', codes)

    def test_cli_emits_no_go_report_and_never_overwrites_it(self):
        output = self.root.parent / 'report.json'
        command = [sys.executable, '-m', 'spf_tool.slam', '--input', str(self.root), '--output', str(output)]
        run = subprocess.run(command, capture_output=True, text=True)
        self.assertEqual(run.returncode, 2, run.stderr)
        report = json.loads(output.read_text(encoding='utf-8'))
        self.assertEqual(report['status'], 'no-go')
        previous = output.read_bytes()
        repeated = subprocess.run(command, capture_output=True, text=True)
        self.assertEqual(repeated.returncode, 2)
        self.assertEqual(output.read_bytes(), previous)

    def test_truncated_csv_is_diagnosed_without_traceback(self):
        for name, code in [('imu.csv', 'imu.input'), ('gps.csv', 'gps.input'),
                           ('correspondencias.csv', 'pairs.input')]:
            with self.subTest(name=name):
                path = self.root / name
                original = path.read_text(encoding='utf-8')
                lines = original.splitlines()
                lines[1] = lines[1].split(',')[0]
                path.write_text('\n'.join(lines) + '\n', encoding='utf-8')
                self.assertIn(code, self.codes()[0])
                path.write_text(original, encoding='utf-8')

    def test_nonfinite_summary_creates_complete_no_go_report(self):
        for number in ('NaN', 'Infinity', '1e999'):
            with self.subTest(number=number):
                (self.root / 'resumen.json').write_text('{"value":' + number + '}', encoding='utf-8')
                output = self.root.parent / f'report-{number}.json'
                command = [sys.executable, '-m', 'spf_tool.slam', '--input', str(self.root), '--output', str(output)]
                run = subprocess.run(command, capture_output=True, text=True)
                self.assertEqual(run.returncode, 2, run.stderr)
                report = json.loads(output.read_text(encoding='utf-8'))
                self.assertEqual(report['status'], 'no-go')
                self.assertIn('input.summary', {item['code'] for item in report['issues']})
                self.assertNotIn('extraction_summary', report)

    def test_known_gps_covariance_must_be_valid(self):
        for covariance in ([-1, 0, 0, 0, 1, 0, 0, 0, 1],
                           [1, 1, 0, 0, 1, 0, 0, 0, 1],
                           [1, 2, 0, 2, 1, 0, 0, 0, 1]):
            with self.subTest(covariance=covariance):
                rows = copy.deepcopy(self.gps)
                for row in rows:
                    row['tipo_covarianza'] = 3
                    row.update({f'cov_posicion_{i}': value for i, value in enumerate(covariance)})
                write_csv(self.root / 'gps.csv', rows)
                self.assertIn('gps.row', self.codes()[0])

    def test_npz_or_empty_file_disguised_as_npy_is_diagnosed(self):
        path = self.root / 'nubes' / f'{STAMP}.npy'
        with path.open('wb') as stream:
            np.savez(stream, x=np.ones(3))
        self.assertIn('cloud.input', self.codes()[0])
        path.write_bytes(b'')
        self.assertIn('cloud.input', self.codes()[0])


if __name__ == '__main__':
    unittest.main()
