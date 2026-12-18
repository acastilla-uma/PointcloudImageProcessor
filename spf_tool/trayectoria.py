"""Prepare extracted RELLIS captures and run native Cartographer in WSL."""
import argparse
import csv
import json
import os
import shutil
import subprocess
import tempfile
from pathlib import Path, PurePosixPath

import numpy as np
from scipy.spatial.transform import Rotation

from .acumular import sequence_signature, select_pairs, _stamp, _poses


REVISION = '27c15c92fa43ab221508add8597bdc0517a0cccb'
PROJECT = Path(__file__).resolve().parents[1]


def read_config(path):
    def reject(value):
        raise ValueError(f'Constante JSON no finita: {value}')
    config = json.loads(Path(path).read_text(encoding='utf-8-sig'), parse_constant=reject)
    if not isinstance(config, dict):
        raise ValueError('La configuración debe ser un objeto JSON.')
    if config.get('backend') != 'cartographer-rellis' or config.get('sequence') != '00004':
        raise ValueError('Se requiere cartographer-rellis y la calibración de secuencia 00004.')
    matrix = np.asarray(config.get('T_imu_lidar'), dtype=float)
    if (matrix.shape != (4, 4) or not np.isfinite(matrix).all()
            or not np.allclose(matrix[3], [0, 0, 0, 1], atol=1e-8)
            or not np.allclose(matrix[:3,:3].T @ matrix[:3,:3], np.eye(3), atol=1e-6)
            or not np.isclose(np.linalg.det(matrix[:3,:3]), 1, atol=1e-6)):
        raise ValueError('T_imu_lidar debe ser una transformación rígida válida.')
    for key in ('transform_source', 'imu_source', 'timestamp_source'):
        if not isinstance(config.get(key), str) or not config[key].strip():
            raise ValueError(f'Falta procedencia: {key}')
    gap = config.get('max_imu_gap_ms')
    if type(gap) not in (int, float) or not np.isfinite(gap) or gap <= 0:
        raise ValueError('max_imu_gap_ms debe ser positivo.')
    for key in ('imu_time_offset_ns', 'gps_time_offset_ns'):
        if type(config.get(key)) is not int:
            raise ValueError(f'{key} debe ser entero explícito.')
    gps = config.get('gps', {})
    if not isinstance(gps, dict):
        raise ValueError('gps debe ser un objeto JSON.')
    if gps.get('mode') not in ('diagnostic', 'fuse'):
        raise ValueError('gps.mode debe ser diagnostic o fuse.')
    if gps['mode'] == 'fuse':
        if gps.get('reference_point') != 'imu' or not gps.get('reference_source'):
            raise ValueError('Para fusionar GPS se necesita una posición referida al centro IMU y su procedencia.')
        sigma = gps.get('sigma_m')
        if type(sigma) not in (float, int) or not np.isfinite(sigma) or sigma <= 0 or not gps.get('noise_source'):
            raise ValueError('Para fusionar GPS se necesita sigma_m positiva con procedencia; covarianza desconocida no equivale a cero.')
    return config, matrix


def _rows(path, required):
    with path.open(newline='', encoding='utf-8-sig') as stream:
        reader = csv.DictReader(stream)
        if not set(required).issubset(reader.fieldnames or []):
            raise ValueError(f'Faltan columnas en {path.name}.')
        rows = list(reader)
    if not rows or any(None in row or any(v is None for v in row.values()) for row in rows):
        raise ValueError(f'{path.name} vacío o truncado.')
    return rows


def gps_enu(rows, offset=0):
    """WGS84 geodetic -> local ENU; preserves unknown covariance as metadata."""
    values, seen, rejected = [], set(), 0
    for row in rows:
        stamp = _stamp(row['tiempo_ns']) + offset
        status = float(row['status'])
        if status not in (-1, 0, 1, 2) or not 0 <= stamp <= np.iinfo(np.int64).max:
            raise ValueError('Estado o timestamp GPS no válido.')
        coords = np.array([float(row[k]) for k in ('latitud', 'longitud', 'altitud')])
        if not np.isfinite(coords).all() or abs(coords[0]) > 90 or abs(coords[1]) > 180:
            raise ValueError('GPS con coordenadas inválidas.')
        if status < 0:
            rejected += 1
            continue
        signature = (stamp, *coords)
        if signature in seen:
            continue
        seen.add(signature)
        values.append((stamp, coords, row))
    if not values:
        raise ValueError('No hay posiciones GPS válidas.')
    values.sort(key=lambda item: item[0])
    if len({item[0] for item in values}) != len(values):
        raise ValueError('GPS con posiciones contradictorias en el mismo instante.')
    lla = np.array([v[1] for v in values])
    lat, lon = np.radians(lla[:,0]), np.radians(lla[:,1])
    a, e2 = 6378137., 6.6943799901413165e-3
    n = a / np.sqrt(1 - e2*np.sin(lat)**2)
    xyz = np.column_stack(((n+lla[:,2])*np.cos(lat)*np.cos(lon),
                           (n+lla[:,2])*np.cos(lat)*np.sin(lon),
                           (n*(1-e2)+lla[:,2])*np.sin(lat)))
    sl, cl, so, co = np.sin(lat[0]), np.cos(lat[0]), np.sin(lon[0]), np.cos(lon[0])
    rotation = np.array([[-so, co, 0], [-sl*co, -sl*so, cl], [cl*co, cl*so, sl]])
    enu = (xyz-xyz[0]) @ rotation.T
    return [(item[0], *point) for item, point in zip(values, enu)], {
        'origin_wgs84_lat_lon_alt': lla[0].tolist(), 'valid_unique': len(values),
        'invalid_fixes': rejected,
        'unknown_covariance': sum(int(v[2]['tipo_covarianza']) == 0 for v in values)}


def _write_csv(path, header, rows):
    with path.open('w', newline='', encoding='utf-8') as stream:
        writer = csv.writer(stream)
        writer.writerow(header)
        writer.writerows(rows)


def prepare_sequence(input_dir, stage, config):
    """Validate sensors and stream one cloud at a time into native input."""
    root, stage = Path(input_dir).resolve(), Path(stage)
    matrix = np.asarray(config['T_imu_lidar'], dtype=float)
    pairs, association = select_pairs(root)
    imu_fields = ['aceleracion_lineal_'+a for a in 'xyz'] + ['velocidad_angular_'+a for a in 'xyz']
    raw = _rows(root/'imu.csv', ['tiempo_ns', 'frame', *imu_fields])
    imu = []
    for row in raw:
        if row['frame'] != 'imu_link':
            raise ValueError('La IMU debe publicar aceleración/giro en imu_link.')
        stamp = _stamp(row['tiempo_ns']) + config['imu_time_offset_ns']
        values = [float(row[k]) for k in imu_fields]
        if not np.isfinite(values).all() or not 0 <= stamp <= np.iinfo(np.int64).max:
            raise ValueError('Medida IMU no válida.')
        imu.append((stamp, *values))
    imu.sort(key=lambda row: row[0])
    gaps = [b[0]-a[0] for a,b in zip(imu, imu[1:])]
    if not gaps or min(gaps) <= 0 or max(gaps)/1e6 > config['max_imu_gap_ms']:
        raise ValueError('IMU repetida, insuficiente o con huecos superiores al límite configurado.')
    if any(pair[3] < imu[0][0] or pair[3] > imu[-1][0] for pair in pairs):
        raise ValueError('La IMU no cubre todos los pares seleccionados.')
    clouds, skipped = [], []
    for path in (root/'nubes').glob('*.npy'):
        if not path.resolve().is_relative_to(root/'nubes'):
            raise ValueError('Nube fuera del directorio de entrada.')
        stamp = _stamp(path.stem)
        if imu[0][0] <= stamp <= imu[-1][0]:
            clouds.append((stamp, path))
        else:
            skipped.append(path.name)
    clouds.sort()
    if not clouds or len({t for t,p in clouds}) != len(clouds):
        raise ValueError('Inventario de nubes vacío o con timestamps repetidos.')
    stage.mkdir(parents=True, exist_ok=True)
    (stage/'points').mkdir()
    manifest = []
    for stamp, path in clouds:
        raw_cloud = np.load(path, allow_pickle=False, mmap_mode='r')
        if not isinstance(raw_cloud, np.ndarray) or not raw_cloud.dtype.names or not {'x','y','z'}.issubset(raw_cloud.dtype.names):
            raise ValueError(f'Nube estructurada XYZ requerida: {path}')
        xyz = np.column_stack([raw_cloud[k].ravel() for k in ('x','y','z')]).astype(float)
        xyz = xyz[np.isfinite(xyz).all(axis=1) & (np.linalg.norm(xyz, axis=1)>0)]
        if not len(xyz):
            raise ValueError(f'Nube sin puntos válidos: {path}')
        xyz = xyz @ matrix[:3,:3].T + matrix[:3,3]
        xyz = np.asarray(xyz, dtype='<f4')
        if not np.isfinite(xyz).all():
            raise ValueError(f'XYZ no representable como float32: {path}')
        filename = f'points/{stamp}.bin'
        xyz.tofile(stage/filename)
        manifest.append((stamp, filename))
    _write_csv(stage/'scans.csv', ['tiempo_ns','path'], manifest)
    _write_csv(stage/'imu.csv', ['tiempo_ns','ax','ay','az','gx','gy','gz'], imu)
    gps_rows = _rows(root/'gps.csv', ['tiempo_ns','status','latitud','longitud','altitud','tipo_covarianza'])
    if any(row.get('frame') != 'imu_link' for row in gps_rows):
        raise ValueError('GPS debe declarar frame imu_link; la referencia física para fusión se valida por separado.')
    gps, gps_info = gps_enu(gps_rows, config['gps_time_offset_ns'])
    _write_csv(stage/'gps_enu.csv', ['tiempo_ns','x','y','z'], gps)
    if config['gps']['mode'] == 'fuse':
        usable = [p for p in gps if manifest[0][0] <= p[0] <= manifest[-1][0]]
        if len(usable) < 2:
            raise ValueError('GPS sin cobertura temporal suficiente para fusión.')
        _write_csv(stage/'gps.csv', ['tiempo_ns','x','y','z'], usable)
    return {'input_signature': sequence_signature(root), 'selected_timestamps': [p[3] for p in pairs],
            'association': association, 'scans': len(clouds), 'scans_outside_imu': skipped,
            'imu_samples': len(imu), 'max_imu_gap_ms': max(gaps)/1e6, 'gps': gps_info}


def lidar_trajectory(tracking_path, output, matrix, required):
    poses = _poses(Path(tracking_path))
    missing = sorted(set(required)-poses.keys())
    if missing:
        raise ValueError(f'SLAM no estimó {len(missing)} poses requeridas; primera: {missing[0]}')
    rows = []
    for stamp, (rotation, translation) in sorted(poses.items()):
        lidar_rotation = rotation @ matrix[:3,:3]
        lidar_translation = rotation @ matrix[:3,3] + translation
        quaternion = Rotation.from_matrix(lidar_rotation).as_quat()
        rows.append((stamp, *lidar_translation, *quaternion))
    _write_csv(Path(output), ['tiempo_ns','tx','ty','tz','qx','qy','qz','qw'], rows)
    return len(rows)


def _wsl(distribution, *args, capture=False):
    return subprocess.run(['wsl', '-d', distribution, '--exec', *map(str,args)], check=True,
                          text=True, encoding='utf-8', stdout=subprocess.PIPE if capture else None)


def run(input_dir, config_path, output_dir, binary=None, distribution='Ubuntu'):
    root, output = Path(input_dir).resolve(), Path(output_dir).resolve()
    if output == root or output.is_relative_to(root) or root.is_relative_to(output):
        raise ValueError('Salida SLAM debe estar separada de la entrada.')
    if output.exists():
        raise FileExistsError(f'La salida ya existe: {output}')
    config, matrix = read_config(config_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    stage = Path(tempfile.mkdtemp(prefix='.'+output.name+'-', dir=output.parent))
    try:
        native = stage/'native'
        info = prepare_sequence(root, native, config)
        if binary is None:
            home = _wsl(distribution, 'printenv', 'HOME', capture=True).stdout.strip()
            binary = home+'/.cache/spf-cartographer/driver/spf_cartographer'
        if not binary.startswith('/'):
            raise ValueError('--binary debe ser una ruta absoluta de WSL.')
        version_path = str(PurePosixPath(binary).parent/'build-info.json')
        build = json.loads(_wsl(distribution, 'cat', version_path, capture=True).stdout)
        if build.get('cartographer_revision') != REVISION or build.get('status') != 'built':
            raise ValueError('El backend no acredita la revisión oficial esperada.')
        def linux(path):
            # WSL's command forwarding treats backslashes as shell escapes.
            return _wsl(distribution, 'wslpath', '-a', path.resolve().as_posix(), capture=True).stdout.strip()
        args = [binary, '--input', linux(native), '--output', linux(stage/'tracking.csv'),
                '--configuration-directory', str(PurePosixPath(binary).parent.parent/'config'),
                '--configuration-basename', 'cartographer_rellis.lua',
                '--origin-x', str(matrix[0,3]), '--origin-y', str(matrix[1,3]), '--origin-z', str(matrix[2,3])]
        if config['gps']['mode'] == 'fuse':
            args.extend(['--use-gps', '--gps-sigma-m', str(config['gps']['sigma_m'])])
        _wsl(distribution, *args)
        count = lidar_trajectory(stage/'tracking.csv', stage/'trayectoria.csv', matrix, info.pop('selected_timestamps'))
        if sequence_signature(root) != info['input_signature']:
            raise ValueError('La entrada cambió durante SLAM.')
        shutil.copy2(native/'gps_enu.csv', stage/'gps_enu.csv')
        shutil.rmtree(native)
        report = dict(status='complete', frame='map', pose_frame='lidar', timing='rigid-header',
                      engine_timestamp_resolution_ns=100,
                      input_directory=str(root), input_signature=info['input_signature'], poses=count,
                      backend={'name':'cartographer-rellis','revision':REVISION,'build':build,
                               'gps_mode':config['gps']['mode'], 'environment':'WSL'},
                      configuration=config, validation=info,
                      limitations=['Sin compensación de movimiento intra-captura (baseline oficial).',
                                   'Mapa SLAM local; GPS ENU exportado por separado.' if config['gps']['mode']=='diagnostic'
                                   else 'GPS fusionado con referencia IMU y ruido declarados en la configuración.'])
        (stage/'trayectoria.json').write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')
        if output.exists():
            raise FileExistsError(str(output))
        os.rename(stage, output)
        return report
    finally:
        if stage.exists():
            shutil.rmtree(stage)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', required=True)
    parser.add_argument('--config', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--binary')
    parser.add_argument('--distribution', default='Ubuntu')
    args = parser.parse_args()
    try:
        report = run(args.input, args.config, args.output, args.binary, args.distribution)
        print(f"SLAM terminado: {report['poses']} poses; {args.output}")
    except (ValueError, OSError, subprocess.CalledProcessError) as exc:
        parser.exit(1, f'SLAM detenido: {exc}\n')


if __name__ == '__main__':
    main()
