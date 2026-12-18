"""Audita una secuencia extraída antes de ejecutar SLAM; no estima poses."""
import argparse
import csv
import json
import math
import re
from pathlib import Path

import numpy as np


IMU_VALUES = ([f'orientacion_{axis}' for axis in 'xyzw']
              + [f'cov_orientacion_{i}' for i in range(9)]
              + [f'velocidad_angular_{axis}' for axis in 'xyz']
              + [f'cov_velocidad_angular_{i}' for i in range(9)]
              + [f'aceleracion_lineal_{axis}' for axis in 'xyz']
              + [f'cov_aceleracion_lineal_{i}' for i in range(9)])
GPS_VALUES = (['status', 'service', 'latitud', 'longitud', 'altitud']
              + [f'cov_posicion_{i}' for i in range(9)] + ['tipo_covarianza'])
PAIR_FIELDS = {'imagen', 'nube', 'tiempo_imagen_ns', 'tiempo_nube_ns',
               'diferencia_ms', 'frame_camara', 'frame_lidar'}


def _json_float(value):
    number = float(value)
    if not math.isfinite(number):
        raise ValueError('JSON contiene un número no finito')
    return number


def _reject_json_constant(value):
    raise ValueError(f'JSON contiene una constante no finita: {value}')


def _read_json(path):
    return json.loads(path.read_text(encoding='utf-8-sig'),
                      parse_float=_json_float, parse_constant=_reject_json_constant)


def _integer(value):
    if not isinstance(value, str) or not re.fullmatch(r'\d+', value):
        raise ValueError('se requiere un entero decimal sin redondear')
    number = int(value)
    if not 0 <= number <= np.iinfo(np.int64).max:
        raise ValueError('entero fuera del rango int64 no negativo')
    return number


def _read_csv(path, required):
    with path.open(encoding='utf-8-sig', newline='') as stream:
        reader = csv.DictReader(stream)
        missing = required - set(reader.fieldnames or ())
        if missing:
            raise ValueError(f'faltan columnas: {", ".join(sorted(missing))}')
        rows = list(reader)
        for line, row in enumerate(rows, 2):
            if None in row or any(row.get(field) is None for field in required):
                raise ValueError(f'{path.name}:{line}: fila incompleta o con columnas adicionales')
        return rows


def _relative_file(root, value, folder):
    relative = Path(value)
    path = (root / relative).resolve()
    if relative.is_absolute() or not path.is_relative_to(root / folder):
        raise ValueError(f'la ruta debe estar dentro de {folder}/: {value}')
    if not path.is_file():
        raise ValueError(f'no existe el archivo: {value}')
    return path


def _configuration(config, issue):
    def field(section, name):
        group = config.get(section)
        return group.get(name) if isinstance(group, dict) else None

    def source(section, name):
        value = field(section, name)
        if not isinstance(value, str) or not value.strip() or value.strip().upper() in {'TODO', 'TBD', 'UNKNOWN'}:
            issue('config.source', f'Falta procedencia explícita: {section}.{name}')

    if config.get('schema_version') != 1:
        issue('config.version', 'La configuración debe declarar schema_version=1.')
    if config.get('sequence') != '00004':
        issue('config.sequence', 'Solo está contemplada la secuencia calibrada 00004.')
    point_time = config.get('point_time', {})
    if not isinstance(point_time, dict):
        point_time = {}
    time_known = (point_time.get('unit') == 'ns'
                  and point_time.get('reference') == 'scan_start'
                  and point_time.get('header_reference') == 'scan_start')
    if not time_known:
        issue('config.point_time', 'Documenta t en ns relativo a scan_start y header_reference=scan_start; no se infiere por su rango.')
    source('point_time', 'source')
    try:
        matrix = np.asarray(field('calibration', 'T_imu_lidar'), dtype=float)
        if (matrix.shape != (4, 4) or not np.isfinite(matrix).all()
                or not np.allclose(matrix[3], [0, 0, 0, 1], atol=1e-8)
                or not np.allclose(matrix[:3, :3].T @ matrix[:3, :3], np.eye(3), atol=1e-6)
                or not np.isclose(np.linalg.det(matrix[:3, :3]), 1, atol=1e-6)):
            raise ValueError
    except (TypeError, ValueError):
        issue('config.imu_lidar', 'Falta una transformación rígida T_imu_lidar válida: p_imu=T_imu_lidar·p_lidar.')
    source('calibration', 'imu_lidar_source')
    try:
        lever = np.asarray(field('calibration', 'gps_antenna_in_imu_m'), dtype=float)
        if lever.shape != (3,) or not np.isfinite(lever).all():
            raise ValueError
    except (TypeError, ValueError):
        issue('config.gps_lever_arm', 'Falta la posición finita de la antena GPS en el marco IMU (metros).')
    source('calibration', 'gps_lever_arm_source')
    source('imu', 'convention_source')
    try:
        max_gap = float(field('imu', 'max_gap_ms'))
        if not math.isfinite(max_gap) or max_gap <= 0:
            raise ValueError
    except (TypeError, ValueError):
        max_gap = None
        issue('config.imu_gap', 'Falta imu.max_gap_ms positivo y validado para el backend.')
    for sensor in ('imu', 'gps'):
        value = field(sensor, 'time_offset_ns')
        if type(value) is not int or abs(value) > np.iinfo(np.int64).max:
            issue('config.time_offset', f'Falta {sensor}.time_offset_ns entero explícito (sensor corregido = tiempo + offset).')
    backend = config.get('backend', {})
    if not isinstance(backend, dict):
        backend = {}
    if backend.get('name') != 'lio-sam' or backend.get('environment') != 'WSL':
        issue('config.backend', 'Se requiere backend.name=lio-sam y environment=WSL para este candidato.')
    if not re.fullmatch(r'[0-9a-fA-F]{40}', str(backend.get('revision', ''))):
        issue('config.revision', 'Falta la revisión Git completa (40 dígitos hexadecimales) del backend a probar.')
    if not isinstance(backend.get('distribution'), str) or not backend['distribution'].strip():
        issue('config.distribution', 'Falta backend.distribution de WSL.')
    return time_known, max_gap


def _sensors(root, name, config, issue, warnings):
    values = IMU_VALUES if name == 'imu' else GPS_VALUES
    rows = _read_csv(root / f'{name}.csv', {'id', 'tiempo_ns', 'frame', *values})
    samples, ids, timestamps = [], set(), {}
    invalid_fixes = repeated = 0
    for line, row in enumerate(rows, 2):
        try:
            stamp, identity = _integer(row['tiempo_ns']), _integer(row['id'])
            numeric = {key: float(row[key]) for key in values}
            if not all(math.isfinite(value) for value in numeric.values()) or not row['frame'].strip():
                raise ValueError('medida no finita o frame vacío')
            if identity in ids:
                raise ValueError('ID de medición duplicado')
            ids.add(identity)
            if name == 'imu':
                norm = math.sqrt(sum(numeric[f'orientacion_{axis}'] ** 2 for axis in 'xyzw'))
                if not math.isclose(norm, 1, abs_tol=1e-3):
                    raise ValueError('cuaternión IMU no unitario')
                if numeric['cov_orientacion_0'] == -1:
                    raise ValueError('la IMU declara orientación no disponible')
            else:
                for key in ('status', 'service', 'tipo_covarianza'):
                    if not numeric[key].is_integer():
                        raise ValueError(f'{key} debe ser entero')
                if not (-90 <= numeric['latitud'] <= 90 and -180 <= numeric['longitud'] <= 180):
                    raise ValueError('latitud o longitud fuera de rango')
                if numeric['status'] < 0:
                    invalid_fixes += 1
                    continue
                if numeric['tipo_covarianza'] not in (0, 1, 2, 3):
                    raise ValueError('tipo de covarianza GPS desconocido')
                if numeric['tipo_covarianza'] != 0:
                    covariance = np.array([numeric[f'cov_posicion_{i}'] for i in range(9)]).reshape(3, 3)
                    if (np.diag(covariance) < 0).any():
                        raise ValueError('covarianza GPS conocida con varianza negativa')
                    if numeric['tipo_covarianza'] in (1, 3):
                        if not np.allclose(covariance, covariance.T, atol=1e-8):
                            raise ValueError('covarianza GPS conocida no simétrica')
                        scale = max(1.0, float(np.abs(covariance).max()))
                        if np.linalg.eigvalsh(covariance / scale).min() < -1e-8:
                            raise ValueError('covarianza GPS conocida no semidefinida positiva')
            signature = tuple(numeric.values())
            if stamp in timestamps:
                if name == 'imu' or timestamps[stamp] != signature:
                    raise ValueError('timestamp duplicado ambiguo')
                repeated += 1
            timestamps[stamp] = signature
            offset = config.get(name, {}).get('time_offset_ns', 0) if isinstance(config.get(name), dict) else 0
            corrected = stamp + (offset if type(offset) is int else 0)
            if not 0 <= corrected <= np.iinfo(np.int64).max:
                raise ValueError('tiempo corregido fuera de int64')
            samples.append((corrected, row['frame'], numeric))
        except (ValueError, TypeError, KeyError, OverflowError, np.linalg.LinAlgError) as exc:
            issue(f'{name}.row', f'{name}.csv:{line}: {exc}')
    unsorted = any(a[0] > b[0] for a, b in zip(samples, samples[1:]))
    if unsorted:
        warnings.append(f'{name}.csv no está ordenado; se consumirá en orden temporal estable.')
    samples.sort(key=lambda item: item[0])
    if not samples:
        issue(f'{name}.empty', f'No hay mediciones {name} válidas.')
    if len({row[1] for row in samples}) > 1:
        issue(f'{name}.frames', f'{name}.csv mezcla frames; hace falta resolver sus transformaciones.')
    times = [row[0] for row in samples]
    gaps = [b-a for a, b in zip(times, times[1:])]
    stats = {'rows': len(rows), 'valid_rows': len(samples), 'invalid_fixes': invalid_fixes,
             'repeated_timestamps': repeated, 'was_unsorted': unsorted,
             'frames': sorted({row[1] for row in samples}),
             'start_ns': min(times) if times else None, 'end_ns': max(times) if times else None,
             'max_gap_ms': max(gaps)/1e6 if gaps else None,
             'median_gap_ms': float(np.median(gaps))/1e6 if gaps else None}
    if name == 'gps':
        stats['unknown_covariance_rows'] = sum(row[2]['tipo_covarianza'] == 0 for row in samples)
        if stats['unknown_covariance_rows']:
            try:
                gps = config.get('gps', {})
                sigma = np.asarray(gps.get('unknown_covariance_sigma_m'), dtype=float)
                source = gps.get('noise_source')
                if (sigma.shape != (3,) or not np.isfinite(sigma).all() or not (sigma > 0).all()
                        or not isinstance(source, str) or not source.strip()
                        or source.strip().upper() in {'TODO', 'TBD', 'UNKNOWN'}):
                    raise ValueError
            except (AttributeError, TypeError, ValueError):
                issue('gps.unknown_covariance', 'GPS con covarianza desconocida: configura tres sigma positivos y gps.noise_source; cero no es precisión perfecta.')
    return stats


def audit_sequence(input_dir, config=None):
    """Devuelve diagnóstico JSON-safe. Una auditoría positiva no equivale a GO de SLAM."""
    root = Path(input_dir).resolve()
    config = config if isinstance(config, dict) else {}
    issues, warnings = [], []
    report = {'schema_version': 1, 'input': str(root), 'status': 'no-go',
              'issues': issues, 'warnings': warnings, 'sensors': {}, 'scans': [],
              'selection': {'pairs': [], 'unmatched_rows': 0, 'reused_cloud_rows': 0},
              'next_gate': 'Se requiere compilar y reproducir la secuencia completa en SLAM; esta auditoría no estima poses.'}

    def issue(code, message):
        issues.append({'code': code, 'message': message})

    time_known, max_gap = _configuration(config, issue)
    if not root.is_dir():
        issue('input.directory', f'No existe la carpeta de secuencia: {root}')
        return report
    try:
        summary = _read_json(root / 'resumen.json')
        if not isinstance(summary, dict):
            raise ValueError('resumen.json debe ser un objeto')
        report['extraction_summary'] = summary
    except (OSError, ValueError) as exc:
        issue('input.summary', str(exc))
    for name in ('imu', 'gps'):
        try:
            report['sensors'][name] = _sensors(root, name, config, issue, warnings)
        except (OSError, ValueError, csv.Error) as exc:
            issue(f'{name}.input', str(exc))
    imu = report['sensors'].get('imu', {})
    if max_gap is not None and imu.get('max_gap_ms') is not None and imu['max_gap_ms'] > max_gap:
        issue('imu.gap', f'Hueco IMU {imu["max_gap_ms"]:.6f} ms supera el máximo configurado de {max_gap} ms.')
    for path in sorted((root / 'nubes').glob('*.npy')):
        try:
            stamp = _integer(path.stem)
            raw = np.load(path, allow_pickle=False, mmap_mode='r')
            if not isinstance(raw, np.ndarray):
                raw.close()
                raise ValueError('se requiere un array .npy, no un archivo de arrays comprimidos')
            if not raw.size or not {'x', 'y', 'z', 'intensity', 't', 'ring'} <= set(raw.dtype.names or ()):
                raise ValueError('nube vacía o faltan x/y/z/intensity/t/ring')
            if raw.dtype['t'] != np.dtype('<u4') or raw.dtype['ring'] != np.dtype('u1'):
                raise ValueError('se requieren t uint32 y ring uint8 del formato Ouster')
            if np.any(raw['ring'] > 63):
                raise ValueError('ring fuera del Ouster de 64 canales')
            valid = np.isfinite(raw['x']) & np.isfinite(raw['y']) & np.isfinite(raw['z'])
            valid &= (raw['x'] != 0) | (raw['y'] != 0) | (raw['z'] != 0)
            valid_count = int(valid.sum())
            if not valid_count:
                raise ValueError('no hay puntos XYZ válidos')
            scan = {'path': path.relative_to(root).as_posix(), 'time_ns': stamp,
                    'points': int(raw.size), 'valid_points': valid_count,
                    't_min': int(raw['t'].min()), 't_max': int(raw['t'].max())}
            if time_known:
                scan['start_ns'], scan['end_ns'] = stamp + scan['t_min'], stamp + scan['t_max']
            report['scans'].append(scan)
            del raw
        except (OSError, ValueError, TypeError, EOFError) as exc:
            issue('cloud.input', f'{path.name}: {exc}')
    if not report['scans']:
        issue('cloud.empty', 'No hay nubes válidas en nubes/*.npy.')
    report['scans'].sort(key=lambda scan: scan['time_ns'])
    scan_index = {scan['path']: scan for scan in report['scans']}
    try:
        rows = _read_csv(root / 'correspondencias.csv', PAIR_FIELDS)
        candidates = []
        for line, row in enumerate(rows, 2):
            try:
                image = _relative_file(root, row['imagen'], 'imagenes')
                image_time = _integer(row['tiempo_imagen_ns'])
                if _integer(image.stem) != image_time:
                    raise ValueError('nombre de imagen y timestamp no coinciden')
                if not row['nube']:
                    report['selection']['unmatched_rows'] += 1
                    continue
                cloud = _relative_file(root, row['nube'], 'nubes')
                cloud_path = cloud.relative_to(root).as_posix()
                cloud_time = _integer(row['tiempo_nube_ns'])
                if cloud_path not in scan_index or scan_index[cloud_path]['time_ns'] != cloud_time:
                    raise ValueError('nube inválida o timestamp no coincide con nombre')
                delta = float(row['diferencia_ms'])
                if not math.isfinite(delta) or abs(delta - (cloud_time-image_time)/1e6) > 1e-6:
                    raise ValueError('diferencia_ms no coincide con los timestamps')
                if not row['frame_lidar'].strip() or not row['frame_camara'].strip():
                    raise ValueError('frame de cámara/LiDAR vacío')
                candidates.append({'image': image.relative_to(root).as_posix(), 'cloud': cloud_path,
                                   'image_time_ns': image_time, 'cloud_time_ns': cloud_time,
                                   'delta_ns': cloud_time-image_time})
            except (OSError, ValueError, TypeError, KeyError) as exc:
                issue('pairs.row', f'correspondencias.csv:{line}: {exc}')
        chosen = {}
        for pair in sorted(candidates, key=lambda pair: (abs(pair['delta_ns']), pair['image_time_ns'], pair['image'])):
            chosen.setdefault(pair['cloud'], pair)
        report['selection']['pairs'] = sorted(chosen.values(), key=lambda pair: (pair['cloud_time_ns'], pair['image_time_ns'], pair['image']))
        report['selection']['reused_cloud_rows'] = len(candidates) - len(chosen)
        report['selection']['input_rows'] = len(rows)
        if not chosen:
            issue('pairs.empty', 'No hay pares imagen/nube seleccionables.')
    except (OSError, ValueError, csv.Error) as exc:
        issue('pairs.input', str(exc))
    if time_known and report['scans']:
        for sensor, stats in report['sensors'].items():
            uncovered = [scan['path'] for scan in report['scans']
                         if stats['start_ns'] is None or scan['start_ns'] < stats['start_ns'] or scan['end_ns'] > stats['end_ns']]
            stats['uncovered_scans'] = len(uncovered)
            if uncovered:
                issue(f'{sensor}.coverage', f'{len(uncovered)} barridos sin cobertura temporal completa {sensor}; ejemplos: {", ".join(uncovered[:3])}. No se extrapola.')
    report['status'] = 'no-go' if issues else 'preflight-passed'
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, required=True, help='Carpeta extraída, formato example_merged')
    parser.add_argument('--config', type=Path, help='Configuración JSON con calibración y convenciones verificadas')
    parser.add_argument('--output', type=Path, required=True, help='Informe JSON nuevo, fuera de la entrada; no se sobrescribe')
    args = parser.parse_args()
    try:
        if args.output.resolve().is_relative_to(args.input.resolve()):
            raise ValueError('El informe debe escribirse fuera de la carpeta de entrada.')
        if args.output.exists():
            raise ValueError('El informe de salida ya existe; no se sobrescribe.')
        config = _read_json(args.config) if args.config else {}
        if not isinstance(config, dict):
            raise ValueError('La configuración debe ser un objeto JSON.')
        report = audit_sequence(args.input, config)
        serialized = json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open('x', encoding='utf-8') as stream:
            stream.write(serialized)
        print(f'{report["status"]}: {len(report["scans"])} nubes; {len(report["issues"])} incidencias. Informe: {args.output}')
        return 2 if report['issues'] else 0
    except (OSError, ValueError, TypeError) as exc:
        parser.exit(2, f'Error: {exc}\n')


if __name__ == '__main__':
    raise SystemExit(main())
