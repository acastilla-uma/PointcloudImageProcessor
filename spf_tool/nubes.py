"""Genera nubes original, filtrada y diferencia con SPF y datos RELLIS-3D."""
import argparse
import csv
import json
import zipfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from PIL import Image
from ruamel.yaml import YAML

try:
    from .cli import infer
except ImportError:
    from cli import infer


# Parámetros CameraInfo del bag de la secuencia 00004, en resolución 1920×1200.
INTRINSICS = (2813.643275, 2808.326079, 969.285772, 624.049972)
DISTORTION = (-0.134313, -0.025905, 0.002181, 0.00084, 0.0)


def calibration(archive, sequence):
    with zipfile.ZipFile(archive) as z:
        data = YAML(typ='safe').load(z.read(f'Rellis_3D/{sequence}/transforms.yaml').decode())
    transform = data['os1_cloud_node-pylon_camera_node']
    q, t = transform['q'], transform['t']
    quat = np.array([q['x'], q['y'], q['z'], q['w']], dtype=float)
    quat /= np.linalg.norm(quat)
    x, y, z, w = quat
    rotation = np.array([[1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w)],
                         [2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w)],
                         [2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)]])
    return rotation, np.array([t['x'], t['y'], t['z']])


def project_points(points, rotation, translation, intrinsics, distortion, image_shape, output_shape):
    """Asocia cada píxel al punto LiDAR visible más cercano a la cámara."""
    h, w = output_shape
    camera = (points - translation) @ rotation
    valid = np.isfinite(camera).all(axis=1) & (camera[:, 2] > 0)
    ids = np.flatnonzero(valid)
    camera = camera[valid]
    x, y = camera[:, 0]/camera[:, 2], camera[:, 1]/camera[:, 2]
    valid = (np.abs(x) < .5) & (np.abs(y) < .35)
    ids, camera, x, y = ids[valid], camera[valid], x[valid], y[valid]
    k1, k2, p1, p2, k3 = distortion
    radius2 = x*x + y*y
    radial = 1 + k1*radius2 + k2*radius2**2 + k3*radius2**3
    xd = x*radial + 2*p1*x*y + p2*(radius2 + 2*x*x)
    yd = y*radial + p1*(radius2 + 2*y*y) + 2*p2*x*y
    fx, fy, cx, cy = intrinsics
    uf = (fx*xd + cx)*w/image_shape[1]
    vf = (fy*yd + cy)*h/image_shape[0]
    valid = np.isfinite(uf) & np.isfinite(vf) & (uf >= 0) & (uf < w-.5) & (vf >= 0) & (vf < h-.5)
    u = np.rint(uf[valid]).astype(int)
    v = np.rint(vf[valid]).astype(int)
    ids, camera = ids[valid], camera[valid]
    pixel = v*w + u
    order = np.lexsort((camera[:, 2], pixel))
    ordered_pixel = pixel[order]
    _, first = np.unique(ordered_pixel, return_index=True)
    chosen = order[first]
    index_map = np.full((h, w), -1, dtype=np.int64)
    depth = np.zeros((h, w), dtype=np.float32)
    index_map.flat[pixel[chosen]] = ids[chosen]
    depth.flat[pixel[chosen]] = np.linalg.norm(camera[chosen], axis=1)
    return depth, index_map


def corrected_cloud(points, index_map, mask, predicted_depth, rotation, translation):
    filtered = points.copy()
    selected = (index_map >= 0) & (mask == 1) & np.isfinite(predicted_depth) & (predicted_depth > 0)
    ids = index_map[selected]
    old = points[ids]
    camera = (old - translation) @ rotation
    camera *= (predicted_depth[selected] / np.linalg.norm(camera, axis=1))[:, None]
    new = camera @ rotation.T + translation
    filtered[ids] = new
    return filtered, old, new


def write_ply(path, points, colors=None):
    points = np.asarray(points, dtype=np.float32)
    dtype = [('x', '<f4'), ('y', '<f4'), ('z', '<f4')]
    if colors is not None:
        dtype += [('red', 'u1'), ('green', 'u1'), ('blue', 'u1')]
    vertices = np.empty(len(points), dtype=dtype)
    for i, name in enumerate(('x', 'y', 'z')):
        vertices[name] = points[:, i]
    if colors is not None:
        for i, name in enumerate(('red', 'green', 'blue')):
            vertices[name] = colors[:, i]
    header = ('ply\nformat binary_little_endian 1.0\n'
              f'element vertex {len(points)}\nproperty float x\nproperty float y\nproperty float z\n')
    if colors is not None:
        header += 'property uchar red\nproperty uchar green\nproperty uchar blue\n'
    with path.open('wb') as f:
        f.write((header + 'end_header\n').encode('ascii'))
        vertices.tofile(f)


def associated_cloud(image, csv_path):
    with csv_path.open(encoding='utf-8', newline='') as f:
        matches = [row for row in csv.DictReader(f) if Path(row['imagen']).name == image.name]
    if len(matches) != 1 or not matches[0]['nube']:
        raise ValueError('No se encontró una única nube asociada a la imagen en correspondencias.csv.')
    return csv_path.parent / matches[0]['nube'], float(matches[0]['diferencia_ms'])


def main():
    parser = argparse.ArgumentParser(description='Crea nubes original, filtrada y diferencia para RELLIS-3D secuencia 00004.')
    parser.add_argument('--image', type=Path, required=True, help='Imagen extraída del bag')
    parser.add_argument('--cloud', type=Path, help='Nube .npy asociada; si se omite, se busca en la tabla')
    parser.add_argument('--pairs', type=Path, default=Path('datos_extraidos/correspondencias.csv'))
    parser.add_argument('--checkpoint', type=Path, default=Path('pesos/UnetAdaptiveBins_latest.pt'))
    parser.add_argument('--calibration', type=Path, default=Path('calibracion/extrinseca'))
    parser.add_argument('--output', type=Path, default=Path('resultados/nubes'))
    parser.add_argument('--device', choices=('auto', 'cpu', 'cuda'), default='auto')
    args = parser.parse_args()
    try:
        cloud_path, delta = (args.cloud, None) if args.cloud else associated_cloud(args.image, args.pairs)
        image = Image.open(args.image).convert('RGB')
        if image.size != (1920, 1200):
            raise ValueError('Se espera una imagen original de 1920×1200 del bag RELLIS-3D 00004.')
        raw = np.load(cloud_path, allow_pickle=False)
        if not raw.dtype.names or not {'x', 'y', 'z'}.issubset(raw.dtype.names):
            raise ValueError('La nube debe contener los campos x, y y z.')
        points = np.stack([raw[name].ravel() for name in ('x', 'y', 'z')], axis=1).astype(np.float64)
        points = points[np.isfinite(points).all(axis=1) & (np.linalg.norm(points, axis=1) > 0)]
        if not len(points):
            raise ValueError('La nube no contiene puntos válidos.')
        rotation, translation = calibration(args.calibration, '00004')
        depth, indices = project_points(points, rotation, translation, INTRINSICS, DISTORTION, (1200, 1920), (500, 720))
        if not np.any(indices >= 0):
            raise ValueError('Ningún punto de la nube se proyecta sobre la imagen.')
        rgb = np.asarray(image.resize((720, 500), Image.Resampling.LANCZOS))
        options = SimpleNamespace(repo='upstream', checkpoint=str(args.checkpoint), depth=None,
                                  rgb_only_experimental=False, device=args.device)
        mask, predicted, _, info = infer(options, rgb, depth_input=depth)
        filtered, old, new = corrected_cloud(points, indices, mask, predicted, rotation, translation)
        args.output.mkdir(parents=True, exist_ok=True)
        write_ply(args.output/'original.ply', points)
        write_ply(args.output/'filtrada.ply', filtered)
        colors = np.concatenate([np.tile([255, 0, 0], (len(old), 1)), np.tile([0, 255, 0], (len(new), 1))])
        write_ply(args.output/'diferencia.ply', np.concatenate([old, new]), colors)
        report = {'imagen': str(args.image.resolve()), 'nube': str(cloud_path.resolve()),
                  'secuencia_calibracion': '00004', 'diferencia_tiempo_ms': delta,
                  'puntos_originales_validos': len(points), 'puntos_visibles': int((indices >= 0).sum()),
                  'puntos_modificados': len(old), 'diferencia': 'rojo: posición original; verde: posición estimada',
                  'marco_coordenadas': 'LiDAR Ouster, metros', 'ejecucion': info,
                  'advertencia': 'Calibración sin validación métrica; salida estimada, no suelo medido.'}
        (args.output/'informe.json').write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
        print(f"Generadas tres nubes en {args.output}; {len(old)} puntos modificados.")
    except (OSError, ValueError, KeyError, ImportError, RuntimeError, zipfile.BadZipFile) as exc:
        parser.exit(2, f'Error: {exc}\n')


if __name__ == '__main__':
    main()
