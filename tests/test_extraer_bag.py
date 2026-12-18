import bz2
import csv
import struct
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def record(fields, data):
    header = b''.join(struct.pack('<I', len(k) + 1 + len(v)) + k + b'=' + v for k, v in fields.items())
    return struct.pack('<I', len(header)) + header + struct.pack('<I', len(data)) + data


def string(value):
    return struct.pack('<I', len(value)) + value


def header(ns):
    return struct.pack('<III', 0, 10, ns) + string(b'frame')


def bag(path, compressed):
    topics = [b'/pylon_camera_node/image_raw', b'/os1_cloud_node/points', b'/vectornav/IMU', b'/vectornav/GPS']
    messages = [
        header(100_000_000) + struct.pack('<II', 2, 2) + string(b'bayer_rggb8') + struct.pack('<BII', 0, 2, 4) + bytes([1, 2, 3, 4]),
        header(110_000_000) + struct.pack('<III', 1, 1, 1) + string(b'x') + struct.pack('<IBI', 0, 7, 1) + struct.pack('<BIII', 0, 4, 4, 4) + struct.pack('<fB', 1.5, 1),
        header(105_000_000) + struct.pack('<37d', *range(37)),
        header(90_000_000) + struct.pack('<bH12dB', 0, 1, *range(12), 2),
    ]
    chunk = b''
    for i, (topic, message) in enumerate(zip(topics, messages)):
        conn = struct.pack('<I', i)
        chunk += record({b'op': b'\x07', b'conn': conn, b'topic': topic}, b'')
        chunk += record({b'op': b'\x02', b'conn': conn}, message)
    if compressed:
        chunk = bz2.compress(chunk)
    path.write_bytes(b'#ROSBAG V2.0\n' + record({b'op': b'\x05', b'compression': b'bz2' if compressed else b'none'}, chunk))


class ExtractionTest(unittest.TestCase):
    def test_full_extraction_and_tolerance(self):
        for compressed in (False, True):
            with self.subTest(compressed=compressed), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                bag(root/'input.bag', compressed)
                out = root/'out'
                result = subprocess.run([sys.executable, str(ROOT/'spf_tool/extraer_bag.py'), str(root/'input.bag'), str(out), '--max-difference-ms', '6'], capture_output=True, text=True)
                self.assertEqual(result.returncode, 0, result.stderr)
                with (out/'correspondencias.csv').open(encoding='utf8', newline='') as f:
                    row = next(csv.DictReader(f))
                self.assertEqual(row['imu_id'], '0')
                self.assertEqual(row['diferencia_imu_ms'], '5.000000')
                self.assertEqual(row['gps_id'], '')
                self.assertEqual(row['nube'], '')
                with (out/'gps.csv').open(encoding='utf8', newline='') as f:
                    gps = next(csv.DictReader(f))
                self.assertEqual(gps['latitud'], '0.0')
                cloud = np.load(next((out/'nubes').glob('*.npy')))
                self.assertEqual(float(cloud['x'][0, 0]), 1.5)


if __name__ == '__main__':
    unittest.main()
