"""Run published implementations on a shared voxel support, without altering input.

Coordinates and scales are metres. Normals use a terrain (+Z) assumption;
these outputs are experimental geometry, not validated vehicle contact models.
"""
import argparse
import hashlib
import importlib.metadata
import json
import platform
import sys
import threading
import time
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree


def read_xyz(path):
    """Memory map the strict XYZ binary PLY format produced by this project."""
    with Path(path).open('rb') as f:
        lines = []
        for _ in range(100):
            line = f.readline().decode('ascii').strip()
            lines.append(line)
            if line == 'end_header':
                break
        else:
            raise ValueError('Invalid PLY header')
        offset = f.tell()
    if lines[:2] != ['ply', 'format binary_little_endian 1.0']:
        raise ValueError('Requires binary little-endian XYZ PLY')
    n = int(next(v.split()[-1] for v in lines if v.startswith('element vertex ')))
    if [v for v in lines if v.startswith('property ')] != [f'property float {a}' for a in 'xyz']:
        raise ValueError('Requires exactly float x/y/z, without additional properties')
    if any(v.startswith('element ') and not v.startswith('element vertex ') for v in lines):
        raise ValueError('Expected point cloud without faces')
    if Path(path).stat().st_size != offset + 12*n or n < 1:
        raise ValueError('Empty or truncated PLY')
    return np.memmap(path, dtype='<f4', mode='r', offset=offset, shape=(n, 3))


def write_xyz(path, xyz):
    xyz = np.asarray(xyz, dtype='<f4')
    if xyz.ndim != 2 or xyz.shape[1] != 3 or not len(xyz) or not np.isfinite(xyz).all():
        raise ValueError('Invalid output XYZ')
    with Path(path).open('wb') as f:
        f.write(('ply\nformat binary_little_endian 1.0\nelement vertex '
                 f'{len(xyz)}\nproperty float x\nproperty float y\nproperty float z\nend_header\n').encode())
        xyz.tofile(f)


def voxel_centroids(xyz, spacing):
    """Exact global voxel centroids; process coordinates in chunks to limit RAM."""
    if not np.isfinite(spacing) or spacing <= 0:
        raise ValueError('Voxel spacing must be positive')
    lo = np.full(3, np.inf)
    hi = -lo.copy()
    for start in range(0, len(xyz), 1000000):
        p = xyz[start:start+1000000]
        if not np.isfinite(p).all():
            raise ValueError('Input includes nonfinite coordinates')
        lo = np.minimum(lo, p.min(0))
        hi = np.maximum(hi, p.max(0))
    dims = np.floor((hi-lo)/spacing).astype(np.int64)+1
    if np.prod(dims.astype(object)) > np.iinfo(np.int64).max:
        raise ValueError('Voxel key overflows int64')
    keys = np.empty(len(xyz), np.int64)
    for start in range(0, len(xyz), 1000000):
        p = np.floor((xyz[start:start+1000000].astype(np.float64)-lo)/spacing).astype(np.int64)
        keys[start:start+len(p)] = (p[:, 0]*dims[1]+p[:, 1])*dims[2]+p[:, 2]
    unique, inverse, counts = np.unique(keys, return_inverse=True, return_counts=True)
    del keys
    out = np.empty((len(unique), 3), np.float32)
    for axis in range(3):
        out[:, axis] = np.bincount(inverse, weights=xyz[:, axis], minlength=len(unique))/counts
    return out


def normals_up(xyz, k=24):
    """Local PCA, flipped towards +Z: explicit 2.5D terrain approximation."""
    xyz = np.asarray(xyz, dtype=np.float32)
    if len(xyz) < 3 or k < 3:
        raise ValueError('PCA normals need at least three points and neighbors')
    tree = cKDTree(xyz)
    result = np.empty_like(xyz)
    for start in range(0, len(xyz), 10000):
        _, ids = tree.query(xyz[start:start+10000], k=min(k, len(xyz)), workers=1)
        local = xyz[ids].astype(np.float64)
        local -= local.mean(axis=1, keepdims=True)
        cov = np.einsum('bki,bkj->bij', local, local)
        _, vectors = np.linalg.eigh(cov)
        n = vectors[:, :, 0]
        n[n[:, 2] < 0] *= -1
        result[start:start+len(n)] = n
    return result


class Measure:
    """Sample process RSS; GPU stats recorded separately by the NKSR adapter."""
    def __enter__(self):
        import psutil
        self.process = psutil.Process()
        self.peak = self.process.memory_info().rss
        self.stop = threading.Event()
        def poll():
            while not self.stop.wait(.02):
                self.peak = max(self.peak, self.process.memory_info().rss)
        self.thread = threading.Thread(target=poll, daemon=True)
        self.thread.start()
        self.cpu = time.process_time()
        self.start = time.perf_counter()
        return self

    def __exit__(self, *args):
        self.elapsed = time.perf_counter()-self.start
        self.cpu = time.process_time()-self.cpu
        self.peak = max(self.peak, self.process.memory_info().rss)
        self.stop.set()
        self.thread.join()

    def data(self):
        return dict(wall_s=self.elapsed, cpu_s=self.cpu, sampled_process_peak_rss_bytes=self.peak)


def save_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False), encoding='utf-8')


def prepare(args):
    args.output.mkdir(parents=True, exist_ok=False)
    with Measure() as m:
        xyz = read_xyz(args.input)
        digest = hashlib.sha256()
        with args.input.open('rb') as f:
            for chunk in iter(lambda: f.read(8*1024*1024), b''):
                digest.update(chunk)
        support = voxel_centroids(xyz, args.support_voxel)
        seeds = voxel_centroids(support, args.output_voxel)
        normals = normals_up(support)
        rng = np.random.default_rng(args.seed)
        ids = rng.choice(len(xyz), min(50000, len(xyz)), replace=False)
        # Queries are shifted vertically to avoid exact self matches on the baseline.
        qids = rng.choice(len(xyz), min(4096, len(xyz)), replace=False)
        np.save(args.output/'reference.npy', xyz[ids])
        np.save(args.output/'queries.npy', xyz[qids]+np.array([0, 0, .05], np.float32))
        for name, points in [('support', support), ('seeds', seeds), ('normals', normals)]:
            np.save(args.output/f'{name}.npy', points)
        write_xyz(args.output/'voxel.ply', seeds)
    save_json(args.output/'preparacion.json', dict(
        input=str(args.input.resolve()), sha256=digest.hexdigest(), input_points=len(xyz),
        input_file_bytes=args.input.stat().st_size, support_points=len(support), target_points=len(seeds),
        support_voxel_m=args.support_voxel, output_voxel_m=args.output_voxel, seed=args.seed,
        normals='PCA 24 vecinos, orientación +Z; supuesto de terreno 2.5D, no validado en paredes/voladizos',
        preprocessing=m.data(), python=sys.version, platform=platform.platform()))
    print(f'Preparado: {len(xyz)} -> soporte {len(support)} -> presupuesto {len(seeds)}', flush=True)


def wlop(args, xyz, seeds):
    from CGAL.CGAL_Point_set_3 import Point_set_3
    from CGAL.CGAL_Kernel import Point_3
    from CGAL.CGAL_Point_set_processing_3 import wlop_simplify_and_regularize_point_set
    # Tiling keeps dense attraction and repulsion local. Halo discarded after projection.
    tile = args.tile
    halo = 2*args.radius
    origin = xyz[:, :2].min(0).astype(float)
    cells = np.floor((xyz[:, :2]-origin)/tile).astype(int)
    output = []
    for index, cell in enumerate(np.unique(cells, axis=0)):
        lo = origin+cell*tile
        hi = lo+tile
        core = np.all((xyz[:, :2] >= lo) & (xyz[:, :2] < hi), axis=1)
        mask = np.all((xyz[:, :2] >= lo-halo) & (xyz[:, :2] < hi+halo), axis=1)
        target = np.count_nonzero(np.all((seeds[:, :2] >= lo) & (seeds[:, :2] < hi), axis=1))
        if not target:
            continue
        part = xyz[mask]
        source, dest = Point_set_3(), Point_set_3()
        for x, y, z in part:
            source.insert(Point_3(float(x), float(y), float(z)))
        fraction = min(100., 100.*target/max(1, np.count_nonzero(core)))
        wlop_simplify_and_regularize_point_set(source, dest, select_percentage=fraction,
            neighbor_radius=args.radius, number_of_iterations=args.iterations, require_uniform_sampling=True)
        result = np.array([(dest.point(i).x(), dest.point(i).y(), dest.point(i).z()) for i in dest.indices()])
        if len(result):
            result = result[np.all((result[:, :2] >= lo) & (result[:, :2] < hi), axis=1)]
            output.append(result)
        if index % 10 == 0:
            print(f'WLOP bloque {index}, {len(part)} puntos', flush=True)
    return np.concatenate(output).astype(np.float32), dict(
        implementation='CGAL', version=importlib.metadata.version('cgal'),
        iterations=args.iterations, radius_m=args.radius, tile_m=tile, halo_m=halo,
        sampling='CGAL random initialization (no exposed seed); target count approximate after halo crop')


def _project_rimls(xyz, normals, seeds):
    import pymeshlab as ml
    ms = ml.MeshSet()
    ms.add_mesh(ml.Mesh(vertex_matrix=xyz.astype(float), v_normals_matrix=normals.astype(float)), 'support')
    source = ms.current_mesh_id()
    ms.add_mesh(ml.Mesh(vertex_matrix=seeds.astype(float)), 'proxy')
    proxy = ms.current_mesh_id()
    # MeshLab initializes MLS radii on the CURRENT mesh, not controlmesh.
    ms.set_current_mesh(source)
    ms.apply_filter('compute_mls_projection_rimls', controlmesh=source, proxymesh=proxy,
                    filterscale=2., projectionaccuracy=.0001, maxprojectioniters=15,
                    sigman=.75, maxrefittingiters=3)
    ms.set_current_mesh(proxy)
    return ms.current_mesh().vertex_matrix().astype(np.float32)


def rimls(args, xyz, seeds, normals=None):
    if normals is None:
        normals = np.load(args.output/'normals.npy')
    tile = getattr(args, 'tile', 12.)
    halo = 2*getattr(args, 'radius', .6)
    origin = xyz[:, :2].min(0).astype(float)
    seed_cells = np.floor((seeds[:, :2]-origin)/tile).astype(int)
    output = []
    sparse_tiles = 0
    unprojected_points = 0
    cells = np.unique(seed_cells, axis=0)
    for index, cell in enumerate(cells):
        lo, hi = origin+cell*tile, origin+(cell+1)*tile
        mask = np.all((xyz[:, :2] >= lo-halo) & (xyz[:, :2] < hi+halo), axis=1)
        proxy = seeds[np.all(seed_cells == cell, axis=1)]
        if mask.sum() < 16:
            # MLS radii require neighbors. Retain these isolated seeds explicitly;
            # they have no claimed surface projection or inferred contact support.
            output.append(proxy)
            sparse_tiles += 1
            unprojected_points += len(proxy)
        else:
            output.append(_project_rimls(xyz[mask], normals[mask], proxy))
        if index % 10 == 0:
            print(f'RIMLS bloque {index}: {mask.sum()} soporte, {len(proxy)} proxy', flush=True)
    return np.concatenate(output), dict(
        implementation='MeshLab compute_mls_projection_rimls', version=importlib.metadata.version('pymeshlab'),
        filterscale=2., projectionaccuracy=.0001, maxprojectioniters=15, sigman=.75, maxrefittingiters=3,
        tile_m=tile, halo_m=halo, total_tiles=len(cells), sparse_tiles=sparse_tiles,
        unprojected_sparse_proxy_points=unprojected_points,
        sampling='Project common voxel proxy onto RIMLS surface defined by shared support')


def nksr(args, xyz, seeds):
    import torch
    import nksr as nk
    if not torch.cuda.is_available():
        raise RuntimeError('NKSR requires a CUDA GPU')
    torch.manual_seed(args.seed)
    torch.cuda.reset_peak_memory_stats()
    normal = np.load(args.output/'normals.npy')
    recon = nk.Reconstructor(torch.device('cuda:0'))
    # Native chunk fusion moves every finished field back to GPU. Extract each
    # overlapping XY tile independently to bound VRAM on the 6 GB device.
    origin = xyz[:, :2].min(0).astype(float)
    cells = np.floor((xyz[:, :2]-origin)/args.tile).astype(int)
    halo = 2*args.radius
    vertex_parts, face_parts = [], []
    vertex_count = 0
    empty_tiles = 0
    sparse_tiles = 0
    sparse_core_points = 0
    total_tiles = 0
    for index, cell in enumerate(np.unique(cells, axis=0)):
        total_tiles += 1
        lo = origin+cell*args.tile
        hi = lo+args.tile
        mask = np.all((xyz[:, :2] >= lo-halo) & (xyz[:, :2] < hi+halo), axis=1)
        if mask.sum() < 16:
            sparse_tiles += 1
            sparse_core_points += int(np.count_nonzero(np.all(cells == cell, axis=1)))
            print(f'NKSR bloque {index}: sin reconstruir, soporte insuficiente (<16)', flush=True)
            continue
        center = np.array([*(lo+args.tile/2), 0.], np.float32)
        field = recon.reconstruct(torch.from_numpy(xyz[mask]-center).cuda(),
            torch.from_numpy(normal[mask]).cuda(), voxel_size=args.support_voxel)
        mesh = field.extract_dual_mesh(mise_iter=1, max_points=100000)
        v = mesh.v.detach().cpu().numpy()+center
        f = mesh.f.detach().cpu().numpy()
        if len(f):
            centroid = v[f].mean(1)
            f = f[np.all((centroid[:, :2] >= lo) & (centroid[:, :2] < hi), axis=1)]
        if len(f):
            used, inverse = np.unique(f, return_inverse=True)
            vertex_parts.append(v[used])
            face_parts.append(inverse.reshape(-1, 3)+vertex_count)
            vertex_count += len(used)
        else:
            empty_tiles += 1
        del mesh, field
        torch.cuda.empty_cache()
        print(f'NKSR bloque {index}: {mask.sum()} puntos, {len(f)} caras conservadas', flush=True)
    if not vertex_parts:
        raise RuntimeError('NKSR produced no triangles')
    vertices = np.concatenate(vertex_parts)
    faces = np.concatenate(face_parts)
    np.savez_compressed(args.output/'nksr_mesh.npz', vertices=vertices, faces=faces)
    # Area-weighted random triangle sampling, same target point budget as common proxy.
    tri = vertices[faces]
    area = np.linalg.norm(np.cross(tri[:, 1]-tri[:, 0], tri[:, 2]-tri[:, 0]), axis=1).astype(np.float64)
    if not len(area) or not np.isfinite(area).all() or area.sum() <= 0:
        raise RuntimeError('NKSR mesh empty or invalid')
    rng = np.random.default_rng(args.seed)
    chosen = rng.choice(len(tri), len(seeds), p=area/area.sum())
    uv = rng.random((len(seeds), 2))
    flip = uv.sum(1) > 1
    uv[flip] = 1-uv[flip]
    t = tri[chosen]
    result = t[:, 0]+uv[:, :1]*(t[:, 1]-t[:, 0])+uv[:, 1:]*(t[:, 2]-t[:, 0])
    torch.cuda.synchronize()
    return result.astype(np.float32), dict(implementation='nv-tlabs/NKSR', version=nk.__version__,
        torch=torch.__version__, cuda=torch.version.cuda, gpu=torch.cuda.get_device_name(),
        peak_gpu_allocated_bytes=torch.cuda.max_memory_allocated(), voxel_size_m=args.support_voxel,
        chunk_size_m=args.tile, mesh_vertices=len(vertices), mesh_faces=len(faces),
        halo_m=halo, total_tiles=total_tiles, empty_tiles=empty_tiles,
        sparse_tiles_skipped=sparse_tiles, sparse_core_support_points_not_reconstructed=sparse_core_points,
        minimum_tile_support=16,
        tiling='Independent overlapping XY tiles, triangle-centroid core crop, seams not welded',
        sampling='Uniform by triangle area, common target count; mesh also retained as NPZ')


def run(args):
    xyz = np.load(args.output/'support.npy')
    seeds = np.load(args.output/'seeds.npy')
    with Measure() as m:
        points, details = globals()[args.method](args, xyz, seeds)
        write_xyz(args.output/f'{args.method}.ply', points)
    save_json(args.output/f'{args.method}_ejecucion.json', dict(status='complete', points=len(points),
        preparation_excluded=True, performance=m.data(), parameters=details))
    print(f'{args.method}: {len(points)} puntos, {m.elapsed:.2f}s', flush=True)


def evaluate(args):
    from .comparacion_metricas import evaluate_cloud
    reference = np.load(args.output/'reference.npy')
    queries = np.load(args.output/'queries.npy')
    cloud = args.input if args.method == 'original' else args.output/f'{args.method}.ply'
    with Measure() as m:
        result = evaluate_cloud(read_xyz(cloud), reference, queries)
    result['evaluation_performance'] = m.data()
    result['file_bytes'] = cloud.stat().st_size
    result['reference'] = '50k muestras de nube base: desviación, no error respecto a verdad terreno'
    save_json(args.output/f'{args.method}_metricas.json', result)
    print(f'Métricas {args.method}: {m.elapsed:.1f}s', flush=True)


def exact_reference(args):
    """Reverse distances against ALL original points, amortizing one large tree."""
    from .comparacion_metricas import _distances
    prep = json.loads((args.output/'preparacion.json').read_text(encoding='utf-8'))
    original = read_xyz(Path(prep['input']))
    reference = np.load(args.output/'reference.npy')
    support = np.load(args.output/'support.npy')
    normals = np.load(args.output/'normals.npy')
    _, normal_ids = cKDTree(support).query(reference)
    ref_normals = normals[normal_ids]
    with Measure() as m:
        tree = cKDTree(original)
        for method in ['original', 'voxel', 'wlop', 'rimls', 'nksr']:
            path = args.output/f'{method}_metricas.json'
            if not path.exists():
                continue
            result = json.loads(path.read_text(encoding='utf-8'))
            xyz = original if method == 'original' else read_xyz(args.output/f'{method}.ply')
            ids = np.linspace(0, len(xyz)-1, min(50000, len(xyz)), dtype=np.int64)
            reverse, _ = tree.query(xyz[ids], workers=1)
            result['output_sample_to_full_original'] = {
                **_distances(reverse), 'original_tree_points': len(original),
                'sampling': 'Up to 50000 output indices evenly spaced in file order; exact original neighbors'}
            if method == 'original':
                projected = np.zeros(len(reference))
            else:
                _, nearest = cKDTree(xyz).query(reference, workers=1)
                projected = np.abs(np.einsum('ij,ij->i', xyz[nearest]-reference, ref_normals))
            result['reference_to_output_normal_displacement_proxy'] = {
                **_distances(projected),
                'interpretation': 'Displacement along shared support PCA normals, not exact point-to-surface distance'}
            save_json(path, result)
    save_json(args.output/'referencia_exacta_ejecucion.json', m.data())
    print(f'Referencia completa: {m.elapsed:.1f}s', flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('stage', choices=['prepare', 'run', 'evaluate', 'reference'])
    p.add_argument('--input', type=Path, default=Path('resultados/secuencia_acumulada/filtrada.ply'))
    p.add_argument('--output', type=Path, default=Path('resultados/comparacion_superficies'))
    p.add_argument('--method', choices=['original', 'voxel', 'wlop', 'rimls', 'nksr'], default='wlop')
    p.add_argument('--support-voxel', type=float, default=.10)
    p.add_argument('--output-voxel', type=float, default=.20)
    p.add_argument('--radius', type=float, default=.6)
    p.add_argument('--tile', type=float, default=12.)
    p.add_argument('--iterations', type=int, default=15)
    p.add_argument('--seed', type=int, default=20261106)
    args = p.parse_args()
    if (min(args.support_voxel, args.output_voxel, args.radius, args.tile) <= 0
            or not all(np.isfinite(v) for v in [args.support_voxel, args.output_voxel, args.radius, args.tile])
            or args.iterations < 1):
        p.error('Scales and iterations must be positive and finite')
    if args.stage == 'run' and args.method in ['original', 'voxel']:
        p.error('Original and voxel are baselines, use evaluate')
    if args.stage == 'prepare':
        prepare(args)
    else:
        # Parameters for downstream stages are bound to prepared input.
        prep = json.loads((args.output/'preparacion.json').read_text(encoding='utf-8'))
        args.support_voxel = prep['support_voxel_m']
        args.output_voxel = prep['output_voxel_m']
        args.seed = prep['seed']
        args.input = Path(prep['input']) if args.method == 'original' else args.input
        {'run': run, 'evaluate': evaluate, 'reference': exact_reference}[args.stage](args)


if __name__ == '__main__':
    main()
