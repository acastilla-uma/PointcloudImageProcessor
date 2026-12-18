import csv
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from spf_tool.trayectoria import gps_enu, lidar_trajectory, prepare_sequence, read_config


STAMP = 1581791678433744128


def write_csv(path, rows):
    with path.open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def gps_row(stamp=STAMP, lat=0, lon=0, alt=10, status=0):
    return dict(tiempo_ns=str(stamp), frame='imu_link', status=str(status),
                latitud=str(lat), longitud=str(lon), altitud=str(alt), tipo_covarianza='0')


def config():
    return dict(backend='cartographer-rellis', sequence='00004', T_imu_lidar=np.eye(4).tolist(),
                transform_source='fixture static transform', imu_source='fixture imu_link',
                timestamp_source='fixture exact header', max_imu_gap_ms=60,
                imu_time_offset_ns=0, gps_time_offset_ns=0, gps={'mode': 'diagnostic'})


class TrajectoryTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.work = Path(self.temp.name)

    def make_sequence(self):
        root = self.work/'sequence'
        root.mkdir()
        (root/'imagenes').mkdir()
        (root/'nubes').mkdir()
        (root/'resumen.json').write_text('{}')
        # Sensor preparation inventories images without decoding them.
        (root/'imagenes'/f'{STAMP}.png').write_bytes(b'fixture image')
        xyz = np.zeros(4, dtype=[('x', '<f4'), ('y', '<f4'), ('z', '<f4')])
        xyz['x'] = [1, 0, np.nan, 0]
        xyz['y'] = [0, 2, 0, 0]
        xyz['z'] = [3, 4, 0, 0]
        np.save(root/'nubes'/f'{STAMP}.npy', xyz)
        np.save(root/'nubes'/f'{STAMP-100_000_000}.npy', xyz)
        write_csv(root/'correspondencias.csv', [dict(
            imagen=f'imagenes/{STAMP}.png', nube=f'nubes/{STAMP}.npy',
            tiempo_imagen_ns=STAMP, tiempo_nube_ns=STAMP,
            frame_camara='pylon_camera', frame_lidar='ouster1/os1_lidar')])
        imu = []
        for stamp in (STAMP-50_000_000, STAMP, STAMP+50_000_000):
            row = dict(tiempo_ns=stamp, frame='imu_link')
            row.update({'aceleracion_lineal_'+axis: value for axis, value in zip('xyz', (0, 0, -9.8))})
            row.update({'velocidad_angular_'+axis: 0 for axis in 'xyz'})
            imu.append(row)
        write_csv(root/'imu.csv', imu)
        write_csv(root/'gps.csv', [gps_row(), gps_row(STAMP+10_000_000, lon=.00001)])
        return root, imu

    def test_wgs84_enu_origin_and_east_displacement(self):
        rows, info = gps_enu([gps_row(), gps_row(STAMP+1, lon=.00001)], offset=17)
        self.assertEqual(rows[0][0], STAMP+17)
        np.testing.assert_allclose(rows[0][1:], [0, 0, 0], atol=1e-9)
        # At the equator 1e-5 degrees longitude is about 1.1132 metres east.
        self.assertAlmostEqual(rows[1][1], 1.11319665, places=5)
        self.assertAlmostEqual(rows[1][2], 0, places=8)
        self.assertLess(abs(rows[1][3]), 1e-6)
        self.assertEqual(info['unknown_covariance'], 2)
        self.assertEqual(info['origin_wgs84_lat_lon_alt'], [0, 0, 10])

    def test_gps_repeats_invalid_fixes_and_conflicts(self):
        rows, info = gps_enu([gps_row(), gps_row(), gps_row(STAMP+1, status=-1)])
        self.assertEqual(len(rows), 1)
        self.assertEqual(info['invalid_fixes'], 1)
        with self.assertRaisesRegex(ValueError, 'contradictorias'):
            gps_enu([gps_row(), gps_row(lon=.01)])

    def test_gps_rejects_nonfinite_status_and_out_of_range_corrected_time(self):
        with self.assertRaises(ValueError):
            gps_enu([gps_row(status=float('nan'))])
        with self.assertRaises(ValueError):
            gps_enu([gps_row(stamp=1)], offset=-2)

    def test_config_requires_explicit_gps_reference_and_noise(self):
        path = self.work/'config.json'
        cfg = config()
        path.write_text(json.dumps(cfg))
        _, matrix = read_config(path)
        np.testing.assert_array_equal(matrix, np.eye(4))
        variants = [
            {'mode': 'fuse'},
            {'mode': 'fuse', 'reference_point': 'imu', 'reference_source': 'fixture'},
            {'mode': 'fuse', 'reference_point': 'imu', 'reference_source': 'fixture', 'sigma_m': 0, 'noise_source': 'fixture'},
            {'mode': 'fuse', 'reference_point': 'imu', 'reference_source': 'fixture', 'sigma_m': 2},
        ]
        for gps in variants:
            with self.subTest(gps=gps):
                cfg['gps'] = gps
                path.write_text(json.dumps(cfg))
                with self.assertRaises(ValueError):
                    read_config(path)
        cfg['gps'] = dict(mode='fuse', reference_point='imu', reference_source='fixture', sigma_m=2, noise_source='fixture')
        path.write_text(json.dumps(cfg))
        self.assertEqual(read_config(path)[0]['gps']['sigma_m'], 2)

    def test_nonrigid_calibration_rejected(self):
        path = self.work/'config.json'
        cfg = config()
        cfg['T_imu_lidar'][0][0] = -1
        path.write_text(json.dumps(cfg))
        with self.assertRaisesRegex(ValueError, 'rígida'):
            read_config(path)

    def test_preparation_filters_points_transforms_xyz_and_preserves_ns(self):
        root, _ = self.make_sequence()
        cfg = config()
        matrix = np.eye(4)
        matrix[:3, :3] = Rotation.from_euler('z', 90, degrees=True).as_matrix()
        matrix[:3, 3] = [3, 4, 5]
        cfg['T_imu_lidar'] = matrix.tolist()
        stage = self.work/'native'
        info = prepare_sequence(root, stage, cfg)
        points = np.fromfile(stage/'points'/f'{STAMP}.bin', dtype='<f4').reshape(-1, 3)
        np.testing.assert_allclose(points, [[3, 5, 8], [1, 4, 9]], atol=1e-6)
        with (stage/'scans.csv').open(newline='') as stream:
            scans = list(csv.DictReader(stream))
        self.assertEqual(scans, [{'tiempo_ns': str(STAMP), 'path': f'points/{STAMP}.bin'}])
        self.assertEqual(info['selected_timestamps'], [STAMP])
        self.assertEqual(info['scans_outside_imu'], [f'{STAMP-100_000_000}.npy'])
        self.assertEqual(info['max_imu_gap_ms'], 50)
        self.assertTrue((stage/'gps_enu.csv').is_file())
        self.assertFalse((stage/'gps.csv').exists())

    def test_preparation_rejects_imu_gap_before_native_files(self):
        root, _ = self.make_sequence()
        cfg = config()
        cfg['max_imu_gap_ms'] = 49
        stage = self.work/'native'
        with self.assertRaisesRegex(ValueError, 'huecos'):
            prepare_sequence(root, stage, cfg)
        self.assertFalse(stage.exists())

    def test_preparation_rejects_insufficient_imu_coverage(self):
        root, imu = self.make_sequence()
        write_csv(root/'imu.csv', [dict(row, tiempo_ns=STAMP+1+i*10_000_000) for i, row in enumerate(imu)])
        stage = self.work/'native'
        with self.assertRaisesRegex(ValueError, 'no cubre'):
            prepare_sequence(root, stage, config())
        self.assertFalse(stage.exists())

    def test_lidar_pose_composes_tracking_rotation_and_lever_arm(self):
        tracking = self.work/'tracking.csv'
        q = Rotation.from_euler('z', 90, degrees=True).as_quat()
        write_csv(tracking, [dict(zip(('tiempo_ns','tx','ty','tz','qx','qy','qz','qw'),
                                     (STAMP, 10, 20, 30, *q)))])
        matrix = np.eye(4)
        matrix[:3, :3] = Rotation.from_euler('x', 90, degrees=True).as_matrix()
        matrix[:3, 3] = [2, 0, 1]
        output = self.work/'lidar.csv'
        self.assertEqual(lidar_trajectory(tracking, output, matrix, [STAMP]), 1)
        with output.open(newline='') as stream:
            row = next(csv.DictReader(stream))
        self.assertEqual(row['tiempo_ns'], str(STAMP))
        np.testing.assert_allclose([float(row[k]) for k in ('tx','ty','tz')], [10, 22, 31], atol=1e-8)
        actual = Rotation.from_quat([float(row[k]) for k in ('qx','qy','qz','qw')]).as_matrix()
        expected = Rotation.from_euler('z', 90, degrees=True).as_matrix() @ matrix[:3,:3]
        np.testing.assert_allclose(actual, expected, atol=1e-8)

    def test_missing_slam_pose_does_not_publish_trajectory(self):
        tracking = self.work/'tracking.csv'
        write_csv(tracking, [dict(tiempo_ns=STAMP, tx=0, ty=0, tz=0, qx=0, qy=0, qz=0, qw=1)])
        output = self.work/'lidar.csv'
        with self.assertRaisesRegex(ValueError, 'no estimó'):
            lidar_trajectory(tracking, output, np.eye(4), [STAMP+1])
        self.assertFalse(output.exists())


if __name__ == '__main__':
    unittest.main()
