"""Procesamiento secuencial SPF y acumulación con poses LiDAR finales."""
import argparse
import csv
import hashlib
import json
import os
import re
import shutil
import tempfile
import zipfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from PIL import Image

from .nubes import calibration, corrected_cloud, project_points, INTRINSICS, DISTORTION


def sequence_signature(input_dir):
    """Firma reproducible de tablas y del inventario de capturas (nombre/tamaño)."""
    root = Path(input_dir).resolve()
    digest = hashlib.sha256()
    for name in ('correspondencias.csv', 'imu.csv', 'gps.csv', 'resumen.json'):
        data = (root / name).read_bytes()
        digest.update(name.encode() + b'\0' + str(len(data)).encode() + b'\0' + data)
    for folder in ('imagenes', 'nubes'):
        for path in sorted((root / folder).rglob('*')):
            if path.is_file():
                digest.update(path.relative_to(root).as_posix().encode() + b'\0'
                              + str(path.stat().st_size).encode() + b'\0')
    return digest.hexdigest()


def _stamp(value):
    if not re.fullmatch(r'\d+', str(value)):
        raise ValueError(f'Timestamp no entero: {value!r}')
    result = int(value)
    if result > np.iinfo(np.int64).max:
        raise ValueError('Timestamp fuera de int64.')
    return result


def _source(root, value, folder):
    path = (root / value).resolve()
    if not path.is_relative_to(root / folder) or not path.is_file():
        raise ValueError(f'Ruta de {folder} ausente o fuera de la secuencia: {value}')
    return path


def select_pairs(input_dir):
    root = Path(input_dir).resolve()
    chosen, unmatched, count = {}, 0, 0
    with (root / 'correspondencias.csv').open(newline='', encoding='utf-8-sig') as stream:
        reader = csv.DictReader(stream)
        required = {'imagen', 'nube', 'tiempo_imagen_ns', 'tiempo_nube_ns',
                    'frame_lidar', 'frame_camara'}
        if not required.issubset(reader.fieldnames or []):
            raise ValueError('Faltan columnas en correspondencias.csv.')
        if len(reader.fieldnames) != len(set(reader.fieldnames)):
            raise ValueError('Columnas repetidas en correspondencias.csv.')
        for row in reader:
            count += 1
            if None in row or any(value is None for value in row.values()):
                raise ValueError(f'Fila CSV truncada o con columnas extra: {count}.')
            image = _source(root, row['imagen'], 'imagenes') if row['imagen'] else None
            cloud = _source(root, row['nube'], 'nubes') if row['nube'] else None
            if image is None or cloud is None:
                unmatched += 1
                continue
            if row['frame_lidar'] != 'ouster1/os1_lidar' or row['frame_camara'] != 'pylon_camera':
                raise ValueError(f'Frames cámara/LiDAR incompatibles en fila {count}.')
            ti, tc = _stamp(row['tiempo_imagen_ns']), _stamp(row['tiempo_nube_ns'])
            # The extractor names captures with the exact integer ROS header time.
            if cloud.stem != str(tc):
                raise ValueError(f'Timestamp de nube incoherente: {cloud.name}')
            candidate = (abs(tc-ti), ti, image.as_posix(), tc, image, cloud)
            if cloud in chosen and chosen[cloud][3] != tc:
                raise ValueError('Una nube tiene timestamps contradictorios.')
            if cloud not in chosen or candidate[:3] < chosen[cloud][:3]:
                chosen[cloud] = candidate
    selected = sorted(chosen.values(), key=lambda item: (item[3], item[1], item[2]))
    if not selected:
        raise ValueError('No hay pares imagen/nube seleccionables.')
    if len({pair[3] for pair in selected}) != len(selected):
        raise ValueError('Distintas nubes comparten un mismo timestamp.')
    return selected, {'filas': count, 'sin_asociacion': unmatched,
                      'duplicadas_omitidas': count-unmatched-len(selected)}


def _poses(path):
    poses = {}
    with path.open(newline='', encoding='utf-8-sig') as stream:
        reader = csv.DictReader(stream)
        if not set(('tiempo_ns', 'tx', 'ty', 'tz', 'qx', 'qy', 'qz', 'qw')).issubset(reader.fieldnames or []):
            raise ValueError('La trayectoria no contiene las columnas requeridas.')
        for row in reader:
            stamp = _stamp(row['tiempo_ns'])
            values = np.array([float(row[k]) for k in ('tx','ty','tz','qx','qy','qz','qw')])
            if stamp in poses or not np.isfinite(values).all():
                raise ValueError('Pose repetida o no finita.')
            norm = np.linalg.norm(values[3:])
            if not np.isclose(norm, 1., atol=1e-6, rtol=0):
                raise ValueError('Quaternion de pose no normalizado.')
            x,y,z,w = values[3:] / norm
            rotation = np.array([[1-2*(y*y+z*z),2*(x*y-z*w),2*(x*z+y*w)],
                                 [2*(x*y+z*w),1-2*(x*x+z*z),2*(y*z-x*w)],
                                 [2*(x*z-y*w),2*(y*z+x*w),1-2*(x*x+y*y)]])
            poses[stamp] = rotation, values[:3]
    return poses


def _capture(pair, rotation, translation):
    with Image.open(pair[4]) as image:
        if image.size != (1920, 1200):
            raise ValueError(f'Imagen fuera de 1920×1200: {pair[4]}')
        rgb = np.asarray(image.convert('RGB').resize((720,500), Image.Resampling.LANCZOS))
    raw = np.load(pair[5], allow_pickle=False)
    if not raw.dtype.names or not {'x','y','z'}.issubset(raw.dtype.names):
        raise ValueError(f'Faltan campos XYZ: {pair[5]}')
    points = np.stack([raw[name].ravel() for name in ('x','y','z')], axis=1).astype(np.float64)
    if points.ndim != 2 or points.shape[1] != 3:
        raise ValueError('Los campos XYZ deben contener coordenadas escalares.')
    points = points[np.isfinite(points).all(axis=1) & (np.linalg.norm(points, axis=1)>0)]
    if not len(points):
        raise ValueError('Nube sin puntos válidos.')
    depth, indices = project_points(points, rotation, translation, INTRINSICS, DISTORTION,
                                    (1200,1920), (500,720))
    if not np.any(indices >= 0):
        raise ValueError('Ningún punto se proyecta sobre la imagen.')
    return rgb, points, depth, indices


class _Payload:
    def __init__(self, stage, name, color=False):
        self.path, self.color, self.count = stage / (name+'.bin'), color, 0
        self.stream = self.path.open('wb')

    def append(self, points, color=None):
        xyz = np.asarray(points, dtype='<f4')
        if not np.isfinite(xyz).all():
            raise ValueError('La salida contiene coordenadas no representables en float32.')
        if self.color:
            rows = np.empty(len(xyz), dtype=[('xyz','<f4',(3,)),('rgb','u1',(3,))])
            rows['xyz'], rows['rgb'] = xyz, color
            self.stream.write(rows.tobytes())
        else:
            self.stream.write(xyz.tobytes())
        self.count += len(xyz)

    def finish(self, destination):
        self.stream.close()
        header = ('ply\nformat binary_little_endian 1.0\nelement vertex '+str(self.count)
                  +'\nproperty float x\nproperty float y\nproperty float z\n')
        if self.color:
            header += 'property uchar red\nproperty uchar green\nproperty uchar blue\n'
        with destination.open('wb') as out, self.path.open('rb') as source:
            out.write((header+'end_header\n').encode('ascii'))
            shutil.copyfileobj(source, out, 1024*1024)
        self.path.unlink()


def accumulate(input_dir, trajectory_path, output_dir, checkpoint=None, calibration_path=None,
               device='auto', predictor=None):
    root, trajectory, output = map(lambda p: Path(p).resolve(), (input_dir, trajectory_path, output_dir))
    if output.exists() or output.is_relative_to(root):
        raise ValueError('La salida debe ser nueva y estar fuera del directorio de entrada.')
    selected, selection = select_pairs(root)
    manifest = json.loads(trajectory.with_suffix('.json').read_text(encoding='utf-8'))
    for key, expected in {'status':'complete','frame':'map','pose_frame':'lidar',
                          'timing':'rigid-header','input_directory':str(root),
                          'input_signature':sequence_signature(root)}.items():
        if manifest.get(key) != expected:
            raise ValueError(f'Manifest de trayectoria incompatible: {key}.')
    if not manifest.get('backend'):
        raise ValueError('Falta procedencia backend en el manifest.')
    poses = _poses(trajectory)
    if any(pair[3] not in poses for pair in selected):
        raise ValueError('La trayectoria no cubre exactamente los timestamps seleccionados.')
    rotation, translation = calibration(Path(calibration_path or 'calibracion/extrinseca'), '00004')
    if (np.shape(rotation)!=(3,3) or np.shape(translation)!=(3,) or
            not np.isfinite(rotation).all() or not np.isfinite(translation).all() or
            not np.allclose(rotation.T@rotation,np.eye(3),atol=1e-6) or
            not np.isclose(np.linalg.det(rotation),1.,atol=1e-6)):
        raise ValueError('Calibración cámara/LiDAR no rígida.')
    # Validate every capture before model construction. Only one capture is resident.
    for pair in selected:
        _capture(pair, rotation, translation)
    output.parent.mkdir(parents=True, exist_ok=True)
    stage = Path(tempfile.mkdtemp(prefix='.'+output.name+'-', dir=output.parent))
    payloads = []
    try:
        if predictor is None:
            from .cli import InferenceSession
            predictor = InferenceSession(SimpleNamespace(repo='upstream',
                checkpoint=str(checkpoint or 'pesos/UnetAdaptiveBins_latest.pt'), depth=None,
                rgb_only_experimental=False, device=device))
        for name, colored in (('original',False),('filtrada',False),('diferencia',True)):
            payloads.append(_Payload(stage,name,colored))
        original, filtered, difference = payloads
        captures = []
        for pair in selected:
            rgb, points, depth, indices = _capture(pair, rotation, translation)
            mask, predicted, _, info = predictor.predict(rgb, depth_input=depth)
            mask, predicted = np.asarray(mask), np.asarray(predicted)
            if mask.shape != depth.shape or predicted.shape != depth.shape:
                raise ValueError('Dimensiones de predicción SPF incompatibles.')
            corrected, old, new = corrected_cloud(points, indices, mask, predicted, rotation, translation)
            pose_rotation, pose_translation = poses[pair[3]]
            transform = lambda values: values @ pose_rotation.T + pose_translation
            original.append(transform(points))
            filtered.append(transform(corrected))
            difference.append(transform(old), (255,0,0))
            difference.append(transform(new), (0,255,0))
            captures.append({'tiempo_ns':pair[3], 'imagen':pair[4].relative_to(root).as_posix(),
                'nube':pair[5].relative_to(root).as_posix(), 'puntos_validos':len(points),
                'puntos_modificados':len(old), 'ejecucion':info})
            del rgb, points, depth, indices, mask, predicted, corrected, old, new, _
        for name, payload in zip(('original','filtrada','diferencia'), payloads):
            payload.finish(stage/(name+'.ply'))
        shutil.copyfile(trajectory, stage/'trayectoria.csv')
        shutil.copyfile(trajectory.with_suffix('.json'), stage/'trayectoria.json')
        report = {'estado':'completo','frame':'map','pose_frame':'lidar','timing':'rigid-header',
            'limitaciones':['Baseline oficial: transformación rígida al header del scan; se ignora t por punto y no se compensa movimiento intra-scan.',
                            'La predicción SPF y la calibración no constituyen validación métrica.'],
            'seleccion':selection,'capturas':captures,'trayectoria':manifest,
            'puntos_originales':original.count,'puntos_filtrados':filtered.count,
            'puntos_diferencia':difference.count,
            'diferencia':'rojo: original; verde: corregido; misma pose final por scan'}
        (stage/'informe.json').write_text(json.dumps(report,ensure_ascii=False,indent=2,
                                                   allow_nan=False),encoding='utf-8')
        if sequence_signature(root) != manifest['input_signature']:
            raise ValueError('La entrada cambió durante el procesamiento; no se publica la salida.')
        if output.exists():
            raise ValueError('La salida apareció durante la ejecución; no se sobrescribe.')
        os.rename(stage, output)
        return report
    finally:
        for payload in payloads:
            payload.stream.close()
        if stage.exists():
            shutil.rmtree(stage)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, required=True)
    parser.add_argument('--trajectory', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--checkpoint', type=Path, default=Path('pesos/UnetAdaptiveBins_latest.pt'))
    parser.add_argument('--calibration', type=Path, default=Path('calibracion/extrinseca'))
    parser.add_argument('--device', choices=('auto','cpu','cuda'), default='auto')
    args = parser.parse_args()
    try:
        report = accumulate(args.input,args.trajectory,args.output,args.checkpoint,args.calibration,args.device)
        print(f"Generadas tres nubes; {report['puntos_originales']} puntos originales.")
    except (OSError,ValueError,KeyError,ImportError,RuntimeError,zipfile.BadZipFile) as exc:
        parser.exit(2,f'Error: {exc}\n')


if __name__ == '__main__':
    main()
