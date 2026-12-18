import argparse
import bz2
import csv
import io
import json
import math
import struct
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import convolve


def fields(data):
    result = {}
    pos = 0
    while pos < len(data):
        n = struct.unpack_from('<I', data, pos)[0]
        pos += 4
        key, _, value = data[pos:pos+n].partition(b'=')
        result[key.decode()] = value
        pos += n
    return result


def records(stream):
    while True:
        n = stream.read(4)
        if not n:
            return
        if len(n) != 4:
            raise ValueError('Registro truncado')
        h = fields(stream.read(struct.unpack('<I', n)[0]))
        size = struct.unpack('<I', stream.read(4))[0]
        data = stream.read(size)
        if len(data) != size:
            raise ValueError('Datos truncados')
        yield h, data


def string(data, pos):
    n = struct.unpack_from('<I', data, pos)[0]
    pos += 4
    return data[pos:pos+n].decode(), pos+n


def header(data):
    seq, sec, ns = struct.unpack_from('<III', data)
    frame, pos = string(data, 12)
    return sec * 1_000_000_000 + ns, frame, pos


def image(data):
    stamp, frame, pos = header(data)
    height, width = struct.unpack_from('<II', data, pos)
    encoding, pos = string(data, pos+8)
    big, step, n = struct.unpack_from('<BII', data, pos)
    raw = np.frombuffer(data, dtype=np.uint8, count=n, offset=pos+9).reshape(height, step)[:, :width]
    if encoding != 'bayer_rggb8':
        raise ValueError(f'Codificación de imagen no admitida: {encoding}')
    # Interpolación bilineal de Bayer RGGB para producir una imagen RGB visible.
    yy, xx = np.indices((height, width), sparse=True)
    masks = [(yy % 2 == 0) & (xx % 2 == 0), (yy + xx) % 2 == 1, (yy % 2 == 1) & (xx % 2 == 1)]
    kernel = np.array([[1, 2, 1], [2, 4, 2], [1, 2, 1]], dtype=np.float32)
    channels = []
    for mask in masks:
        weights = mask.astype(np.float32)
        numerator = convolve(raw.astype(np.float32) * weights, kernel, mode='mirror')
        denominator = convolve(weights, kernel, mode='mirror')
        channels.append(np.clip(numerator / np.maximum(denominator, 1), 0, 255).astype(np.uint8))
    return stamp, frame, np.stack(channels, axis=-1)


def cloud(data):
    stamp, frame, pos = header(data)
    height, width, count = struct.unpack_from('<III', data, pos)
    pos += 12
    specs = []
    types = {1:'i1', 2:'u1', 3:'i2', 4:'u2', 5:'i4', 6:'u4', 7:'f4', 8:'f8'}
    for _ in range(count):
        name, pos = string(data, pos)
        offset, datatype, number = struct.unpack_from('<IBI', data, pos)
        pos += 9
        specs.append((name, offset, datatype, number))
    big, point_step, row_step, n = struct.unpack_from('<BIII', data, pos)
    pos += 13
    endian = '>' if big else '<'
    dtype = np.dtype({'names':[s[0] for s in specs], 'formats':[(endian+types[s[2]], (s[3],)) if s[3] != 1 else endian+types[s[2]] for s in specs], 'offsets':[s[1] for s in specs], 'itemsize':point_step})
    if row_step < width * point_step or n < row_step * height:
        raise ValueError('Nube de puntos incompleta')
    points = np.ndarray((height, width), dtype=dtype, buffer=data, offset=pos, strides=(row_step, point_step)).copy()
    return stamp, frame, points



def imu(data):
    stamp, frame, pos = header(data)
    values = struct.unpack_from('<37d', data, pos)
    return stamp, frame, values


def gps(data):
    stamp, frame, pos = header(data)
    status, service = struct.unpack_from('<bH', data, pos)
    pos += 3
    values = struct.unpack_from('<12dB', data, pos)
    return stamp, frame, (status, service, *values)


def nearest(samples, times, stamp, tolerance_ns):
    if not samples:
        return None
    from bisect import bisect_left
    i = bisect_left(times, stamp)
    idx = min((j for j in (i-1, i) if 0 <= j < len(samples)),
              key=lambda j: abs(times[j] - stamp))
    sample = samples[idx]
    return sample if abs(sample[0] - stamp) <= tolerance_ns else None


def save_measurements(path, samples, names):
    with path.open('w', encoding='utf-8', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['id', 'tiempo_ns', 'frame'] + names)
        for idx, (stamp, frame, values) in enumerate(samples):
            writer.writerow([idx, stamp, frame, *values])

def main():
    parser = argparse.ArgumentParser(description='Extrae imágenes y nubes de un ROS bag 1 con compresión none o bz2.')
    parser.add_argument('bag', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--max-difference-ms', type=float, default=100, help='Tolerancia máxima respecto a la imagen para cada sensor (ms).')
    parser.add_argument('--imu-topic', default='/vectornav/IMU')
    parser.add_argument('--gps-topic', default='/vectornav/GPS')
    parser.add_argument('--lidar-topic', default='/os1_cloud_node/points')
    parser.add_argument('--image-topic', default='/pylon_camera_node/image_raw')
    args = parser.parse_args()
    if not math.isfinite(args.max_difference_ms) or args.max_difference_ms < 0:
        parser.error('La tolerancia debe ser finita y no negativa.')
    if args.output.exists() and any(args.output.iterdir()):
        parser.error('La carpeta de salida debe estar vacía para evitar sobrescribir datos.')
    for name in ('imagenes', 'nubes'):
        (args.output/name).mkdir(parents=True, exist_ok=True)
    connections = {}
    images, clouds, imus, fixes = [], [], [], []
    used_paths = set()
    with args.bag.open('rb') as f:
        if f.readline() != b'#ROSBAG V2.0\n':
            raise ValueError('Se necesita un ROS bag versión 2.0')
        for h, data in records(f):
            if h.get('op') == b'\x07':
                connections[struct.unpack('<I', h['conn'])[0]] = h['topic'].decode()
                continue
            if h.get('op') != b'\x05':
                continue
            compression = h.get('compression')
            if compression == b'bz2':
                data = bz2.decompress(data)
            elif compression != b'none':
                raise ValueError(f'Compresión de bag no admitida: {compression!r}; se admite none y bz2')
            for rh, payload in records(io.BytesIO(data)):
                op = rh.get('op')
                if op == b'\x07':
                    connections[struct.unpack('<I', rh['conn'])[0]] = rh['topic'].decode()
                elif op == b'\x02':
                    topic = connections.get(struct.unpack('<I', rh['conn'])[0])
                    if topic == args.image_topic:
                        stamp, frame, pixels = image(payload)
                        path = f'imagenes/{stamp}.png'
                        if path in used_paths:
                            raise ValueError(f'Marca temporal duplicada: {path}')
                        used_paths.add(path)
                        Image.fromarray(pixels, 'RGB').save(args.output/path)
                        images.append((stamp, frame, path))
                        if len(images) % 50 == 0:
                            print(f'{len(images)} imágenes y {len(clouds)} nubes extraídas', flush=True)
                    elif topic == args.lidar_topic:
                        stamp, frame, points = cloud(payload)
                        path = f'nubes/{stamp}.npy'
                        if path in used_paths:
                            raise ValueError(f'Marca temporal duplicada: {path}')
                        used_paths.add(path)
                        np.save(args.output/path, points, allow_pickle=False)
                        clouds.append((stamp, frame, path))
                    elif topic == args.imu_topic:
                        imus.append(imu(payload))
                    elif topic == args.gps_topic:
                        fixes.append(gps(payload))
    if not images or not clouds:
        raise ValueError(f'Faltan imágenes o nubes: {len(images)} imágenes, {len(clouds)} nubes')
    if not imus or not fixes:
        raise ValueError(f'Faltan mediciones IMU o GPS: {len(imus)} IMU, {len(fixes)} GPS. Usa un bag full-stack y comprueba los topics.')
    clouds.sort()
    imus.sort(key=lambda x: x[0])
    fixes.sort(key=lambda x: x[0])
    imu_names = ['orientacion_'+x for x in ('x','y','z','w')] + [f'cov_orientacion_{i}' for i in range(9)] + ['velocidad_angular_'+x for x in 'xyz'] + [f'cov_velocidad_angular_{i}' for i in range(9)] + ['aceleracion_lineal_'+x for x in 'xyz'] + [f'cov_aceleracion_lineal_{i}' for i in range(9)]
    gps_names = ['status', 'service', 'latitud', 'longitud', 'altitud'] + [f'cov_posicion_{i}' for i in range(9)] + ['tipo_covarianza']
    save_measurements(args.output/'imu.csv', imus, imu_names)
    save_measurements(args.output/'gps.csv', fixes, gps_names)
    imu_times = [sample[0] for sample in imus]
    gps_times = [sample[0] for sample in fixes]
    imu_index = {id(sample): i for i, sample in enumerate(imus)}
    gps_index = {id(sample): i for i, sample in enumerate(fixes)}
    times = np.array([x[0] for x in clouds], dtype=np.int64)
    matched = 0
    with (args.output/'correspondencias.csv').open('w', encoding='utf-8', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['imagen', 'nube', 'tiempo_imagen_ns', 'tiempo_nube_ns', 'diferencia_ms', 'frame_camara', 'frame_lidar', 'imu_id', 'tiempo_imu_ns', 'diferencia_imu_ms', 'gps_id', 'tiempo_gps_ns', 'diferencia_gps_ms'])
        for stamp, frame, path in images:
            i = int(np.searchsorted(times, stamp))
            idx = min((j for j in (i-1, i) if 0 <= j < len(clouds)), key=lambda j: abs(int(times[j])-stamp))
            ctime, cframe, cpath = clouds[idx]
            delta = (ctime-stamp)/1e6
            tolerance = args.max_difference_ms * 1_000_000
            im = nearest(imus, imu_times, stamp, tolerance)
            fix = nearest(fixes, gps_times, stamp, tolerance)
            sensor_cols = []
            for sample, index in ((im, imu_index), (fix, gps_index)):
                sensor_cols.extend([index[id(sample)], sample[0], f'{(sample[0]-stamp)/1e6:.6f}'] if sample else ['', '', ''])
            if abs(delta) <= args.max_difference_ms:
                matched += 1
                writer.writerow([path, cpath, stamp, ctime, f'{delta:.6f}', frame, cframe, *sensor_cols])
            else:
                writer.writerow([path, '', stamp, '', '', frame, '', *sensor_cols])
    summary = {'bag': str(args.bag.resolve()), 'imagenes': len(images), 'nubes': len(clouds), 'imu': len(imus), 'gps': len(fixes), 'topics': {'imagen': args.image_topic, 'lidar': args.lidar_topic, 'imu': args.imu_topic, 'gps': args.gps_topic}, 'imagenes_emparejadas': matched, 'tolerancia_ms': args.max_difference_ms, 'imagen': 'RGB interpolada de Bayer RGGB8', 'formato_nubes': 'NumPy estructurado con todos los campos originales', 'asociacion': 'medición más cercana a cada imagen para cada sensor; se pueden reutilizar mediciones'}
    (args.output/'resumen.json').write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding='utf-8')
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == '__main__':
    main()
