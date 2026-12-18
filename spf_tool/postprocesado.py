"""Postprocesamiento RIMLS de la nube acumulada, conservando el PLY de entrada."""
import argparse
import hashlib
import importlib
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from .comparar_superficies import (
    Measure, normals_up, read_xyz, rimls, save_json, voxel_centroids, write_xyz,
)


def validate_scales(support_voxel, output_voxel):
    if (not np.isfinite([support_voxel, output_voxel]).all()
            or support_voxel <= 0 or output_voxel < support_voxel):
        raise ValueError('RIMLS requiere 0 < vóxel de soporte <= vóxel de salida (metros).')


def require_rimls_backend():
    """Check dependencies before the expensive SLAM/SPF stages start.

    Accept the project-local installation used by the comparison without
    overriding NumPy or the existing SPF environment's installed packages.
    """
    try:
        backend = importlib.import_module('pymeshlab')
    except ModuleNotFoundError as exc:
        local = Path(__file__).resolve().parents[1]/'.local_deps'
        if exc.name != 'pymeshlab' or not (local/'pymeshlab').is_dir():
            raise RuntimeError('RIMLS necesita PyMeshLab: instala pymeshlab y psutil '
                               'en el Python que ejecuta el pipeline.') from exc
        if str(local) not in sys.path:
            sys.path.append(str(local))
        backend = importlib.import_module('pymeshlab')
    importlib.import_module('psutil')
    if not hasattr(backend.MeshSet, 'compute_mls_projection_rimls'):
        raise RuntimeError('La instalación de PyMeshLab no incluye el filtro RIMLS.')


def apply_rimls(input_path, output_path, support_voxel=.1, output_voxel=.2):
    """Voxelize, estimate +Z PCA normals and apply the measured MeshLab filter.

    Caller owns publication of the output directory; on error, no completed
    report is returned. The input is only memory-mapped in read-only mode.
    """
    source, destination = Path(input_path), Path(output_path)
    validate_scales(support_voxel, output_voxel)
    if source.resolve() == destination.resolve() or destination.exists():
        raise ValueError('La nube RIMLS debe tener una ruta nueva, distinta de la entrada.')
    require_rimls_backend()
    with Measure() as measurement:
        points = read_xyz(source)
        digest = hashlib.sha256()
        with source.open('rb') as stream:
            for chunk in iter(lambda: stream.read(8*1024*1024), b''):
                digest.update(chunk)
        support = voxel_centroids(points, support_voxel)
        proxy = voxel_centroids(support, output_voxel)
        # With fewer than 16 support points the adapter retains sparse proxy
        # samples without projection; no normal is needed for those samples.
        normals = normals_up(support) if len(support) >= 3 else np.zeros_like(support)
        result, parameters = rimls(SimpleNamespace(tile=12., radius=.6), support, proxy, normals)
        write_xyz(destination, result)
    return {
        'estado': 'completo', 'entrada': source.name, 'salida': destination.name,
        'sha256_entrada': digest.hexdigest(), 'puntos_entrada': len(points),
        'puntos_soporte': len(support), 'puntos_salida': len(result),
        'reduccion_pct': 100*(1-len(result)/len(points)),
        'bytes_salida': destination.stat().st_size,
        'voxel_soporte_m': support_voxel, 'voxel_salida_m': output_voxel,
        'normales': ('PCA hasta 24 vecinos, orientación +Z; supuesto de terreno 2.5D'
                     if len(support) >= 3 else 'No estimadas: soporte insuficiente para proyección'),
        'parametros': parameters, 'rendimiento': measurement.data(),
        'limitacion': 'Geometría experimental; no valida contactos ni fuerzas del vehículo.',
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--support-voxel', type=float, default=.1)
    parser.add_argument('--output-voxel', type=float, default=.2)
    args = parser.parse_args()
    try:
        report = apply_rimls(args.input, args.output, args.support_voxel, args.output_voxel)
        save_json(args.output.with_suffix('.json'), report)
        print(f"RIMLS terminado: {report['puntos_entrada']} -> {report['puntos_salida']} puntos")
    except Exception as exc:
        parser.exit(1, f'Postprocesamiento detenido: {exc}\n')


if __name__ == '__main__':
    main()
