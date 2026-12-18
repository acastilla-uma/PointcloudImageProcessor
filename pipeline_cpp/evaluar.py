"""Compila, ejecuta y evalúa de extremo a extremo el replay C++."""
from __future__ import annotations

import argparse
import base64
import csv
from datetime import datetime
from html import escape
import importlib.util
import io
import json
import locale
import math
import os
from pathlib import Path
import platform
import shutil
import site
import subprocess
import sys
import tempfile
import threading
import time

import numpy as np
import psutil

PROJECT = Path(__file__).resolve().parent
REPO = PROJECT.parent
STAGES = {
    "load_ms": "Lectura y decodificación",
    "prepare_ms": "Proyección y visibilidad LiDAR",
    "inference_ms": "Segmentación RGB y transferencias",
    "label_ms": "Transferencia de etiquetas a LiDAR",
    "slam_ms": "Registro LiDAR–IMU",
    "spool_ms": "Escritura temporal de puntos",
}
PHASES = {
    "setup_ms": "Preparación del replay",
    "model_load_ms": "Carga del modelo",
    "replay_ms": "Procesamiento de capturas",
    "muestras_ms": "Escritura de muestras RGB y máscaras (incluida en el replay)",
    "gps_ms": "Restricciones GPS",
    "map_export_ms": "Composición, voxelizado y escritura del mapa",
    "total_ms": "Tiempo total instrumentado en C++",
}
PLY_DTYPE = np.dtype([("xyz", "<f4", (3,)), ("label", "u1"), ("rgb", "u1", (3,))])


def finite(value):
    result = float(value)
    if not math.isfinite(result):
        raise argparse.ArgumentTypeError("Se requiere un número finito")
    return result


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    sensor = parser.add_argument_group("Parámetros del replay")
    sensor.add_argument("--input", type=Path, default=REPO / "datos_rellys3d/Processed/example_merged")
    sensor.add_argument("--calibration", type=Path, default=PROJECT / "config/rellis_00004.txt")
    sensor.add_argument("--model", type=Path, help="Modelo TorchScript semántico. Si falta, se exporta")
    sensor.add_argument("--checkpoint", type=Path, help="Checkpoint de origen al generar un --model nuevo")
    sensor.add_argument("--ontology", type=Path, help="JSON PerceptionMetrics al generar un --model nuevo")
    sensor.add_argument("--frames", type=int, default=30, help="Capturas. Por defecto 30. 0 equivale a todas")
    sensor.add_argument("--start", type=int, default=0, help="Índice inicial desde 0")
    sensor.add_argument("--max-skew-ms", type=finite, default=50)
    sensor.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    sensor.add_argument("--gpu-index", type=int, help="Índice físico de nvidia-smi para --device cuda")
    sensor.add_argument("--voxel", type=finite, default=0.2, metavar="METROS", help="0 desactiva el voxelizado")
    sensor.add_argument("--use-gps", action="store_true")
    sensor.add_argument("--gps-lever-arm", nargs=3, type=finite, metavar=("X", "Y", "Z"))
    sensor.add_argument("--gps-sigma", type=finite)
    build = parser.add_argument_group("Compilación")
    build.add_argument("--build-dir", type=Path, default=PROJECT / "build-evaluacion")
    build.add_argument("--jobs", type=int, default=min(4, os.cpu_count() or 1))
    build.add_argument("--eigen-include", type=Path)
    build.add_argument("--torch-root", type=Path, help="Directorio del paquete torch en Windows")
    build.add_argument("--torch-prefix", type=Path, help="Directorio de LibTorch para CMAKE_PREFIX_PATH")
    build.add_argument("--binary", type=Path, help="Usa este ejecutable y omite la compilación")
    audit = parser.add_argument_group("Evaluación")
    audit.add_argument("--output", type=Path, help="Carpeta nueva para el informe y los resultados")
    audit.add_argument("--repetitions", type=int, default=1)
    audit.add_argument("--samples", type=int, default=3,
                       help="Capturas con imágenes en el informe (por defecto 3, 0 desactiva)")
    audit.add_argument("--warmup", type=int, default=3, help="Capturas iniciales excluidas de percentiles")
    audit.add_argument("--target-hz", type=finite, help="Frecuencia objetivo. Por defecto, mediana del LiDAR")
    audit.add_argument("--sample-ms", type=finite, default=250, help="Intervalo de muestreo del proceso")
    audit.add_argument("--reference-trajectory", type=Path, help="CSV de poses LiDAR para comparar por timestamp")
    args = parser.parse_args()
    if min(args.frames, args.start, args.warmup, args.max_skew_ms, args.voxel) < 0:
        parser.error("frames, start, warmup, max-skew-ms y voxel deben ser no negativos")
    if args.samples < 0:
        parser.error("samples debe ser no negativo")
    if min(args.jobs, args.repetitions, args.sample_ms) <= 0 or (args.target_hz is not None and args.target_hz <= 0):
        parser.error("jobs, repetitions, sample-ms y target-hz deben ser positivos")
    if args.gpu_index is not None and (args.gpu_index < 0 or args.device != "cuda"):
        parser.error("--gpu-index requiere un índice no negativo y --device cuda")
    if args.torch_root and (os.name != "nt" or args.torch_prefix):
        parser.error("--torch-root es una alternativa de Windows a --torch-prefix")
    if args.use_gps != (args.gps_lever_arm is not None) or (
        args.gps_sigma is not None and (not args.use_gps or args.gps_sigma <= 0)
    ):
        parser.error("--use-gps requiere --gps-lever-arm X Y Z y admite --gps-sigma positiva")
    for key, value in vars(args).items():
        if isinstance(value, Path):
            setattr(args, key, value.expanduser().resolve())
    if args.model is None:
        args.model = PROJECT / "runtime" / f"mask2former_swin_s_{args.device}.ts"
    if (args.checkpoint or args.ontology) and args.model.exists():
        parser.error("--checkpoint y --ontology requieren una ruta --model que todavía no exista")
    if args.output is None:
        args.output = PROJECT / "salidas" / datetime.now().strftime("evaluacion_%Y%m%d_%H%M%S")
    if args.output.is_relative_to(args.input):
        parser.error("La salida debe estar fuera de los datos de entrada")
    return args


def windows_build_env(env):
    if env.get("VCToolsInstallDir") and shutil.which("cl", path=env.get("PATH")):
        return env
    locator = Path(env.get("ProgramFiles(x86)", r"C:\Program Files (x86)")) / (
        "Microsoft Visual Studio/Installer/vswhere.exe"
    )
    if not locator.is_file():
        raise RuntimeError("No se encontró Visual Studio Build Tools con compilador C++")
    install = subprocess.check_output(
        [str(locator), "-latest", "-products", "*", "-requires", "Microsoft.VisualStudio.Component.VC.Tools.x86.x64",
         "-property", "installationPath", "-utf8"], text=True, encoding="utf-8"
    ).strip()
    vcvars = Path(install) / "VC/Auxiliary/Build/vcvars64.bat"
    if not install or not vcvars.is_file():
        raise RuntimeError("Falta el compilador x64 de Visual Studio")
    with tempfile.TemporaryDirectory(prefix="terrain-vs-") as temp:
        script = Path(temp) / "vs_env.cmd"
        script.write_text('@echo off\ncall "%TERRAIN_VCVARS%" >nul || exit /b 1\nset\n', encoding="ascii")
        result = subprocess.run(
            [env.get("COMSPEC", "cmd.exe"), "/d", "/v:off", "/u", "/c", script.name],
            cwd=temp, env={**env, "TERRAIN_VCVARS": str(vcvars)}, stdout=subprocess.PIPE, check=True
        )
    # Keep the environment in memory. Build logs never contain the output of set.
    return {key: value for line in result.stdout.decode("utf-16-le").splitlines()
            if "=" in line and not line.startswith("=") for key, value in [line.split("=", 1)]
            if key != "TERRAIN_VCVARS"}


def python_torch_root():
    spec = importlib.util.find_spec("torch")
    return Path(spec.origin).parent if spec and spec.origin else None


def windows_torch_root(explicit):
    venv_torch = REPO / ".venv/Lib/site-packages/torch"
    for candidate in (explicit,) if explicit else (venv_torch, python_torch_root()):
        if candidate and (candidate / "lib/torch_cpu.lib").is_file():
            return candidate
    raise RuntimeError("No se encontró PyTorch con bibliotecas C++. Indica --torch-root o --torch-prefix")


def text_line(raw):
    try:
        return raw.decode("utf-8")
    except UnicodeDecodeError:
        return raw.decode(locale.getpreferredencoding(False), errors="replace")


def log_command(command, target, env, sampler=None):
    command = [str(item) for item in command]
    with target.open("w", encoding="utf-8") as log:
        log.write(json.dumps(command, ensure_ascii=False) + "\n\n")
        log.flush()
        begin = time.perf_counter()
        with subprocess.Popen(command, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT) as process:
            def drain():
                for line in iter(process.stdout.readline, b""):
                    message = text_line(line).rstrip("\r\n")
                    log.write(message + "\n")
                    log.flush()
                    print(message, flush=True)

            reader = threading.Thread(target=drain, daemon=True)
            reader.start()
            try:
                if sampler:
                    samples, elapsed = sampler(process, begin)
                    code = process.returncode
                else:
                    samples = []
                    code = process.wait()
                    elapsed = time.perf_counter() - begin
            except BaseException:
                if process.poll() is None:
                    process.terminate()
                    process.wait()
                raise
            finally:
                reader.join()
    if code:
        raise RuntimeError(f"Falló {Path(command[0]).name} (código {code}). Consulta {target}")
    return command, elapsed, samples


def build_pipeline(args, env):
    commands = {}
    eigen = args.eigen_include
    bundled_eigen = REPO / "algorithms/NKSR/package/external/eigen"
    if eigen is None and (bundled_eigen / "Eigen/Core").is_file():
        eigen = bundled_eigen
    if eigen is not None and not (eigen / "Eigen/Core").is_file():
        raise ValueError(f"Falta Eigen/Core en {eigen}")

    wheel = None
    if os.name == "nt":
        if args.torch_prefix:
            dll_dir = args.torch_prefix / "lib"
        else:
            wheel = windows_torch_root(args.torch_root)
            dll_dir = wheel / "lib"
        deps = [dll_dir]
        if wheel:
            if len(wheel.parents) > 2:
                deps.append(wheel.parents[2] / "Library/bin")
            deps.extend([Path(sys.base_prefix) / "Library/bin", Path(site.getuserbase()) / "Library/bin"])
        env["PATH"] = os.pathsep.join([*(str(item) for item in deps if item.is_dir()), env.get("PATH", "")])

    if args.binary:
        binary = args.binary
    else:
        build_env = windows_build_env(env) if os.name == "nt" else env
        if not shutil.which("cmake", path=build_env.get("PATH")) or not shutil.which("ninja", path=build_env.get("PATH")):
            raise RuntimeError("Se requieren CMake y Ninja en PATH")
        flags = [f"-DEIGEN_INCLUDE_DIR={eigen or ''}", f"-DTERRAIN_TORCH_WHEEL={wheel or ''}"]
        if args.torch_prefix:
            flags.append(f"-DCMAKE_PREFIX_PATH={args.torch_prefix}")
        configure = ["cmake", "-S", PROJECT, "-B", args.build_dir, "-G", "Ninja", "-DCMAKE_BUILD_TYPE=Release",
                     "-DCMAKE_TRY_COMPILE_CONFIGURATION=Release", "-DTERRAIN_WITH_TORCH=ON", *flags]
        build = ["cmake", "--build", args.build_dir, "--config", "Release", "--parallel", args.jobs]
        for name, command in (("configuracion", configure), ("compilacion", build)):
            cmd, elapsed, _ = log_command(command, args.output / f"{name}.log", build_env)
            commands[name] = {"segundos": elapsed, "comando": cmd}
        binary = args.build_dir / ("terrain_replay.exe" if os.name == "nt" else "terrain_replay")
    if not binary.is_file():
        raise RuntimeError(f"No se encontró el ejecutable {binary}")

    if not args.model.is_file():
        command = [sys.executable, PROJECT / "tools/export_mask2former.py", "--output", args.model,
                   "--device", args.device]
        if args.checkpoint:
            command += ["--checkpoint", args.checkpoint]
        if args.ontology:
            command += ["--ontology", args.ontology]
        cmd, elapsed, _ = log_command(command, args.output / "exportacion_modelo.log", env)
        commands["exportacion_modelo"] = {"segundos": elapsed, "comando": cmd}
    return binary, commands


def csv_query(command, env):
    output = subprocess.check_output(command, env=env, timeout=4, stderr=subprocess.DEVNULL)
    return list(csv.reader(text_line(output).splitlines(), skipinitialspace=True))


def select_gpu(args, env):
    if args.device != "cuda":
        return None
    smi = shutil.which("nvidia-smi")
    if smi:
        try:
            rows = csv_query([smi, "--query-gpu=index,uuid,name,memory.total,driver_version",
                              "--format=csv,noheader,nounits"], env)
        except (OSError, subprocess.SubprocessError):
            rows = []
        rows = [row for row in rows if len(row) == 5]
        visible = env.get("CUDA_VISIBLE_DEVICES")
        if args.gpu_index is not None:
            rows = [row for row in rows if row[0] == str(args.gpu_index)]
        elif visible:
            device = visible.split(",")[0].strip()
            # A UUID identifies the physical device independently of CUDA's enumeration order.
            rows = [row for row in rows if row[1].startswith(device)] if device.startswith("GPU-") else []
        if len(rows) == 1:
            index, uuid, name, memory, driver = rows[0]
            if args.gpu_index is not None:
                env["CUDA_VISIBLE_DEVICES"] = uuid
            return {"smi": smi, "indice": int(index), "uuid": uuid, "nombre": name,
                    "memoria_total_mib": nullable_float(memory), "driver": driver}
    if args.gpu_index is not None:
        raise RuntimeError("No se pudo seleccionar el índice GPU en nvidia-smi")
    return None


def nullable_float(value):
    try:
        numeric = float(value)
    except (TypeError, ValueError):
        return None
    return numeric if math.isfinite(numeric) else None


def replay_samples(process, begin, interval, gpu, env):
    samples, gpu_samples = [], []
    stop = threading.Event()

    def poll_gpu():
        command = [gpu["smi"], "-i", gpu["uuid"],
                   "--query-gpu=utilization.gpu,memory.used,power.draw,temperature.gpu",
                   "--format=csv,noheader,nounits"]
        while not stop.is_set() and process.poll() is None:
            try:
                rows = csv_query(command, env)
                if len(rows) == 1 and len(rows[0]) == 4 and process.poll() is None:
                    gpu_samples.append(dict(zip(GPU_FIELDS, [time.perf_counter() - begin,
                                                             *map(nullable_float, rows[0])])))
            except (OSError, subprocess.SubprocessError):
                break
            stop.wait(max(interval, 1.0))

    thread = threading.Thread(target=poll_gpu, daemon=True) if gpu else None
    if thread:
        thread.start()
    try:
        try:
            monitored = psutil.Process(process.pid)
        except psutil.Error:
            monitored = None
        while monitored is not None and process.poll() is None:
            try:
                with monitored.oneshot():
                    memory = monitored.memory_info()
                    cpu = monitored.cpu_times()
                samples.append({"segundo": time.perf_counter() - begin,
                                "rss_mib": memory.rss / 2**20,
                                "rss_pico_so_mib": getattr(memory, "peak_wset", memory.rss) / 2**20,
                                "cpu_s": cpu.user + cpu.system})
            except psutil.Error:
                break
            try:
                process.wait(timeout=interval)
            except subprocess.TimeoutExpired:
                continue
        process.wait()
        elapsed = time.perf_counter() - begin
    finally:
        stop.set()
        if thread:
            thread.join()
    return (samples, gpu_samples), elapsed


CPU_FIELDS = ("segundo", "rss_mib", "rss_pico_so_mib", "cpu_s")
GPU_FIELDS = ("segundo", "uso_gpu_pct", "vram_mib", "potencia_w", "temperatura_c")


def save_samples(path, fields, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def stats(values):
    a = np.asarray(values, dtype=np.float64)
    if not len(a):
        return None
    if not np.isfinite(a).all():
        raise ValueError("Estadística con valores no finitos")
    return {"n": len(a), "media": float(a.mean()), "desv": float(a.std()), "min": float(a.min()),
            "p50": float(np.percentile(a, 50)), "p95": float(np.percentile(a, 95)),
            "p99": float(np.percentile(a, 99)), "max": float(a.max()), "suma": float(a.sum())}


def resource_stats(samples, gpu_samples):
    data = {"muestras_proceso": len(samples), "muestras_gpu": len(gpu_samples)}
    data["rss_mib"] = stats([row["rss_mib"] for row in samples])
    data["rss_pico_mib"] = max((row["rss_pico_so_mib"] for row in samples), default=None)
    if len(samples) > 1 and samples[-1]["segundo"] > samples[0]["segundo"]:
        data["cpu_s"] = samples[-1]["cpu_s"]
        data["cpu_media_pct_1_nucleo"] = 100 * (
            samples[-1]["cpu_s"] - samples[0]["cpu_s"]
        ) / (samples[-1]["segundo"] - samples[0]["segundo"])
    for key in GPU_FIELDS[1:]:
        data[key] = stats([row[key] for row in gpu_samples if row[key] is not None])
    return data


def read_trajectory(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        header = reader.fieldnames or []
        time_key = "lidar_ns" if "lidar_ns" in header else "tiempo_ns"
        keys = ["tx", "ty", "tz", "qx", "qy", "qz", "qw"]
        if not {time_key, *keys}.issubset(header):
            raise ValueError(f"CSV sin timestamp LiDAR, XYZ o cuaternión: {path}")
        rows = list(reader)
    timestamps = np.array([int(row[time_key]) for row in rows], dtype=np.int64)
    poses = np.array([[float(row[key]) for key in keys] for row in rows], dtype=np.float64)
    if not len(rows) or np.any(timestamps[1:] <= timestamps[:-1]) or not np.isfinite(poses).all():
        raise ValueError(f"Trayectoria vacía, desordenada o no finita: {path}")
    if not np.allclose(np.linalg.norm(poses[:, 3:], axis=1), 1, atol=1e-5, rtol=0):
        raise ValueError(f"Cuaterniones sin normalizar: {path}")
    return rows, timestamps, poses[:, :3]


def compare_trajectory(stamps, xyz, reference):
    _, ref_stamps, ref_xyz = reference
    common, take, ref_take = np.intersect1d(stamps, ref_stamps, assume_unique=True, return_indices=True)
    result = {"coincidencias": len(common), "cobertura_pct": 100 * len(common) / len(stamps)}
    fixed = ref_xyz[ref_take]
    source = xyz[take]
    if len(common) < 3 or min(np.linalg.matrix_rank(source - source.mean(axis=0), tol=1e-5),
                               np.linalg.matrix_rank(fixed - fixed.mean(axis=0), tol=1e-5)) < 2:
        result["estado"] = "Movimiento o coincidencias insuficientes para alinear en 3D"
        return result, None
    sc, fc = source.mean(axis=0), fixed.mean(axis=0)
    u, _, v = np.linalg.svd((source - sc).T @ (fixed - fc))
    correction = np.diag([1, 1, np.linalg.det(u @ v)])
    rotation = u @ correction @ v
    reference_local = (fixed - fc) @ rotation.T + sc
    errors = np.linalg.norm((source - sc) @ rotation - (fixed - fc), axis=1)
    result.update(estado="Alineación rígida 3D por timestamps exactos",
                  ate_rmse_m=float(np.sqrt(np.mean(errors ** 2))), ate_m=stats(errors),
                  discrepancia_final_m=float(errors[-1]))
    return result, reference_local


def read_classes(path, count):
    with path.open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream, delimiter="\t", quoting=csv.QUOTE_NONE))
    classes = {}
    for row in rows:
        key = int(row["id"])
        rgb = tuple(int(row[channel]) for channel in "rgb")
        if key in classes or any(not 0 <= value <= 255 for value in rgb) or not row["nombre"]:
            raise ValueError("Ontología semántica inválida")
        classes[key] = {"nombre": row["nombre"], "rgb": rgb}
    if set(classes) != set(range(count)) | {255}:
        raise ValueError("La ontología no coincide con el número de clases")
    return classes


def inspect_ply(path, classes):
    with path.open("rb") as stream:
        header = []
        for _ in range(32):
            line = stream.readline(256).decode("ascii").strip()
            if line == "end_header":
                break
            if not line:
                raise ValueError(f"Cabecera PLY truncada en {path}")
            header.append(line)
        else:
            raise ValueError(f"Cabecera PLY incompatible en {path}")
        offset = stream.tell()
    properties = ["property float x", "property float y", "property float z", "property uchar label",
                  "property uchar red", "property uchar green", "property uchar blue"]
    vertices = [int(line.split()[2]) for line in header if line.startswith("element vertex ")]
    if (header[:2] != ["ply", "format binary_little_endian 1.0"] or
            [line for line in header if line.startswith("property ")] != properties or len(vertices) != 1):
        raise ValueError(f"Propiedades PLY inesperadas en {path}")
    count, = vertices
    size = path.stat().st_size
    if count <= 0 or size != offset + count * PLY_DTYPE.itemsize:
        raise ValueError(f"Número de vértices incompatible con el tamaño de {path}")
    data = np.memmap(path, mode="r", dtype=PLY_DTYPE, offset=offset, shape=(count,))
    counts = np.zeros(256, dtype=np.int64)
    palette = np.zeros((256, 3), dtype=np.uint8)
    for key, item in classes.items():
        palette[key] = item["rgb"]
    minimum, maximum = np.full(3, np.inf), np.full(3, -np.inf)
    for start in range(0, count, 250_000):
        block = data[start:start + 250_000]
        if not np.isfinite(block["xyz"]).all():
            raise ValueError(f"Coordenadas PLY no finitas en {path}")
        if not np.array_equal(block["rgb"], palette[block["label"]]):
            raise ValueError(f"Colores incompatibles con la ontología en {path}")
        minimum = np.minimum(minimum, block["xyz"].min(axis=0))
        maximum = np.maximum(maximum, block["xyz"].max(axis=0))
        counts += np.bincount(block["label"], minlength=256)
    if set(np.flatnonzero(counts)) - classes.keys():
        raise ValueError(f"IDs semánticos inesperados en {path}")
    sample = data[::max(1, math.ceil(count / 90_000))].copy()
    return {"vertices": count, "bytes": size, "min_xyz_m": minimum.tolist(), "max_xyz_m": maximum.tolist(),
            "extension_xyz_m": (maximum - minimum).tolist(),
            "clases": {str(key): {**item, "vertices": int(counts[key])} for key, item in classes.items()}}, sample


def analyze(replay, args, reference, seconds, samples, gpu_samples):
    native = json.loads((replay / "resumen.json").read_text(encoding="utf-8"))
    rows, stamps, xyz = read_trajectory(replay / "trayectoria.csv")
    classes = read_classes(replay / "clases.tsv", native["clases_semanticas"])
    ply, plot_points = inspect_ply(replay / "mapa.ply", classes)
    points = np.array([[int(row[key]) for key in ("points", "classified")] for row in rows])
    totals = points.sum(axis=0).tolist()
    if (np.any(points < 0) or np.any(points[:, 1] > points[:, 0])
            or len(rows) != native["capturas"] or (args.frames and len(rows) != args.frames)
            or totals != [native[k] for k in ("puntos_entrada", "puntos_clasificados")]
            or ply["vertices"] != native["puntos_mapa"] or ply["vertices"] > totals[0]
            or totals[0] - totals[1] != native["puntos_desconocidos"]):
        raise ValueError("Incoherencia entre PLY, resumen y trayectoria del replay")
    if args.voxel == 0 and (ply["vertices"] != totals[0] or ply["clases"]["255"]["vertices"] != totals[0] - totals[1]):
        raise ValueError("Con el voxel desactivado deben conservarse todos los puntos y sus etiquetas")
    keys = STAGES
    timings = {key: np.array([float(row[key]) for row in rows]) for key in keys}
    totals_ms = np.sum(list(timings.values()), axis=0)
    if any(np.any(values < 0) for values in timings.values()) or not np.isfinite(totals_ms).all():
        raise ValueError("Tiempos del pipeline inválidos")
    # Always leave at least one frame for short runs. Warmup still counts in the wall-time throughput.
    start = min(args.warmup, len(rows) - 1)
    stages = {key: {"nombre": label, **stats(timings[key][start:])} for key, label in keys.items()}
    biggest = max(stages, key=lambda key: stages[key]["suma"])
    period = np.diff(stamps).astype(np.float64) / 1e6
    hz = 1000 / np.median(period) if len(period) else None
    target = args.target_hz or hz
    budget = 1000 / target if target else None
    t_m = (stamps - stamps[0]) / 1e9
    step = np.linalg.norm(np.diff(xyz, axis=0), axis=1)
    skew = np.abs([float(row["skew_ms"]) for row in rows])
    post_init = rows[1:]
    accepted = sum(int(row["icp_accepted"]) for row in post_init)
    rejected = len(post_init) - accepted
    if rejected != native["poses_sin_icp"]:
        raise ValueError("Diagnóstico ICP incoherente")
    rmse = [float(row["icp_rmse_m"]) for row in post_init if row["icp_rmse_m"] and row["icp_accepted"] == "1"]
    icp_overlap = [float(row["icp_overlap"]) for row in post_init if row["icp_accepted"] == "1"]
    quality = {
        "periodo_lidar_ms": stats(period), "desfase_abs_ms": stats(skew),
        "icp_aceptados": accepted, "icp_rechazados": rejected,
        "icp_rmse_aceptados_m": stats(rmse), "icp_solape_aceptados_pct": stats(np.asarray(icp_overlap) * 100),
        "trayecto_m": float(step.sum()), "desplazamiento_m": float(np.linalg.norm(xyz[-1] - xyz[0])),
        "duracion_secuencia_s": float(t_m[-1]), "paso_m": stats(step),
        "velocidad_m_s": stats(step / (period / 1000)),
        "cobertura_observada_pct": 100 * totals[1] / totals[0],
        "reduccion_pct": 100 * (1 - ply["vertices"] / totals[0]),
    }
    ref_metrics, aligned = compare_trajectory(stamps, xyz, reference) if reference else (None, None)
    detail = {
        "replay_cpp": native, "segundos_reloj": seconds, "fases_cpp_ms": {
            key: {"nombre": label, "ms": native[key]} for key, label in PHASES.items() if key in native
        }, "etapas_ms": stages, "total_instrumentado_por_captura_ms": stats(totals_ms[start:]),
        "capturas_calentamiento": start, "cuello_de_botella": stages[biggest]["nombre"],
        "rendimiento_replay_hz": len(rows) / (native["replay_ms"] / 1000),
        "rendimiento_extremo_a_extremo_hz": len(rows) / seconds,
        "frecuencia_lidar_mediana_hz": hz, "frecuencia_objetivo_hz": target,
        "presupuesto_captura_ms": budget,
        "capturas_sobre_presupuesto": int(np.count_nonzero(totals_ms[start:] > budget)) if budget is not None else None,
        "capturas_mas_lentas": [{"indice": int(i) + args.start, "lidar_ns": int(stamps[i]),
                                  "total_ms": float(totals_ms[i])}
                                 for i in sorted(range(start, len(rows)), key=totals_ms.__getitem__, reverse=True)[:5]],
        "recursos": resource_stats(samples, gpu_samples), "resultados": quality, "ply": ply, "referencia": ref_metrics,
    }
    plot = (t_m, xyz, aligned, keys, timings, totals_ms, budget, start, skew, plot_points, classes, samples, gpu_samples)
    return detail, plot


def run_pipeline(args, binary, gpu, env, reference, index):
    folder = args.output / f"ejecucion_{index:02d}"
    folder.mkdir()
    replay = folder / "replay"
    command = [binary, "--input", args.input, "--calibration", args.calibration, "--model", args.model,
               "--output", replay, "--frames", args.frames, "--start", args.start, "--device", args.device,
               "--voxel", args.voxel, "--max-skew-ms", args.max_skew_ms]
    if index == 1 and args.samples:
        command.extend(["--samples", args.samples])
    if args.use_gps:
        command.extend(["--use-gps", "--gps-lever-arm", *args.gps_lever_arm])
        if args.gps_sigma is not None:
            command.extend(["--gps-sigma", args.gps_sigma])
    print(f"Evaluación {index}/{args.repetitions}", flush=True)
    cmd, seconds, (samples, gpu_samples) = log_command(
        command, folder / "replay.log", env,
        sampler=lambda process, t: replay_samples(process, t, args.sample_ms / 1e3, gpu, env)
    )
    save_samples(folder / "proceso.csv", CPU_FIELDS, samples)
    save_samples(folder / "gpu.csv", GPU_FIELDS, gpu_samples)
    detail, plot = analyze(replay, args, reference, seconds, samples, gpu_samples)
    detail.update(carpeta=folder.name, comando=cmd)
    return detail, plot


def make_plots(plot, gps_used=False):
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    t, xyz, reference, keys, timings, totals, budget, start, skew, points, classes, samples, gpu = plot

    def encode(fig):
        output = io.BytesIO()
        FigureCanvasAgg(fig).print_png(output)
        return base64.b64encode(output.getvalue()).decode("ascii")

    colors = ["#3d79a9", "#5b9d87", "#cc783b", "#a36fa3", "#566490", "#a5a759"]
    performance = Figure(figsize=(11, 6), layout="constrained")
    ax, sync = performance.subplots(2, 1, sharex=True, gridspec_kw={"height_ratios": [2, 1]})
    ax.plot(t, totals, color="#253b54", label="Total instrumentado", linewidth=1.2, alpha=.8)
    for color, (key, label) in zip(colors, keys.items()):
        ax.plot(t, timings[key], color=color, label=label, linewidth=1.0, alpha=.85)
    if budget is not None:
        ax.axhline(budget, color="#b44646", linestyle="--", linewidth=1, label=f"Presupuesto {budget:.1f} ms")
    if start:
        ax.axvspan(0, t[start], color="#c7cdd3", alpha=.35)
    if max(totals) / max(np.median(totals), 1e-3) > 8:
        ax.set_yscale("symlog", linthresh=10)
    ax.set_ylabel("Latencia [ms]")
    ax.legend(loc="upper right", fontsize=8, ncols=2)
    sync.plot(t, skew, color="#3d79a9", linewidth=1.25)
    sync.set_ylabel("Desfase |Δt| [ms]")
    sync.set_xlabel("Tiempo de secuencia [s]")
    for axis in (ax, sync):
        axis.grid(alpha=.18)

    spatial = Figure(figsize=(11, 5), layout="constrained")
    map_ax, path_ax = spatial.subplots(1, 2)
    for key in (255, *(key for key in classes if key != 255)):
        part = points[points["label"] == key]["xyz"]
        if len(part):
            item = classes[key]
            map_ax.scatter(part[:, 0], part[:, 1], s=1.6, color=np.asarray(item["rgb"]) / 255,
                           alpha=.35 if key == 255 else .8, label=item["nombre"], linewidths=0)
    path_ax.plot(xyz[:, 0], xyz[:, 1], label="ICP + IMU + GPS" if gps_used else "ICP + IMU",
                 color="#2c6a91", linewidth=1.4)
    path_ax.scatter(*xyz[[0, -1], :2].T, color=["#39936d", "#da8b32"], zorder=3)
    if reference is not None:
        path_ax.plot(reference[:, 0], reference[:, 1], label="Referencia alineada", color="#9d688f",
                     linewidth=1, linestyle="--")
    for axis, title in ((map_ax, "Mapa semántico · muestra XY"), (path_ax, "Trayectoria LiDAR · XY")):
        axis.set(title=title, xlabel="X [m]", ylabel="Y [m]", aspect="equal")
        axis.grid(alpha=.15)
        axis.legend(loc="best", fontsize=8)

    images = [("Latencias por captura y desfase de sensores", encode(performance)),
              ("Mapa semántico y trayectoria", encode(spatial))]
    if samples or any(row["vram_mib"] is not None for row in gpu):
        resources = Figure(figsize=(11, 3.4), layout="constrained")
        ram, vram = resources.subplots(1, 2)
        ram.plot([row["segundo"] for row in samples], [row["rss_mib"] for row in samples], color="#3d79a9")
        ram.set(title="RSS del proceso C++", xlabel="Tiempo de pared [s]", ylabel="RAM [MiB]")
        visible = [(row["segundo"], row["vram_mib"]) for row in gpu if row["vram_mib"] is not None]
        if visible:
            vram.plot(*zip(*visible), color="#5b9d87")
        else:
            vram.text(.5, .5, "Sin muestras de VRAM", ha="center", va="center", transform=vram.transAxes)
        vram.set(title="VRAM ocupada en la GPU", xlabel="Tiempo de pared [s]", ylabel="VRAM [MiB]")
        for axis in (ram, vram):
            axis.grid(alpha=.18)
        images.append(("Recursos a lo largo de la ejecución", encode(resources)))
    return images


def fmt(value, digits=2):
    if value is None:
        return "—"
    if isinstance(value, bool):
        return "Sí" if value else "No"
    if isinstance(value, int):
        return f"{value:,}".replace(",", ".")
    if isinstance(value, float):
        return f"{value:,.{digits}f}".translate(str.maketrans({",": ".", ".": ","}))
    return str(value)


def table(columns, rows):
    headers = "".join(f"<th>{escape(fmt(value))}</th>" for value in columns)
    body = "".join("<tr>" + "".join(f"<td>{escape(fmt(cell))}</td>" for cell in row) + "</tr>" for row in rows)
    return f'<div class="table"><table><thead><tr>{headers}</tr></thead><tbody>{body}</tbody></table></div>'


def timing_table(stages):
    keys = ("n", "min", "media", "p50", "p95", "p99", "max", "desv")
    return table(("Etapa", "N", "Mín.", "Media", "P50", "P95", "P99", "Máx.", "σ"),
                 [(stage["nombre"], *(stage[key] for key in keys)) for stage in stages])


def result_section(run, index, total):
    native, q, ply, res = (run[key] for key in ("replay_cpp", "resultados", "ply", "recursos"))
    title = f"Ejecución {index} de {total}"
    summary = table(("Indicador", "Valor"), [
        ("Capturas procesadas", native["capturas"]),
        ("Duración de la secuencia [s]", q["duracion_secuencia_s"]),
        ("Tiempo externo extremo a extremo [s]", run["segundos_reloj"]),
        ("Rendimiento del replay [capturas/s]", run["rendimiento_replay_hz"]),
        ("Rendimiento extremo a extremo [capturas/s]", run["rendimiento_extremo_a_extremo_hz"]),
        ("Frecuencia LiDAR mediana [Hz]", run["frecuencia_lidar_mediana_hz"]),
        ("Frecuencia objetivo [Hz]", run["frecuencia_objetivo_hz"]),
        ("Presupuesto por captura [ms]", run["presupuesto_captura_ms"]),
        ("Capturas sobre presupuesto tras calentamiento", run["capturas_sobre_presupuesto"]),
        ("Capturas excluidas de estadísticas de latencia", run["capturas_calentamiento"]),
        ("Etapa con mayor tiempo acumulado tras calentamiento", run["cuello_de_botella"]),
    ])
    phases = table(("Fase C++", "Tiempo [ms]"), [(item["nombre"], item["ms"]) for item in run["fases_cpp_ms"].values()])
    stage_timings = timing_table([*run["etapas_ms"].values(),
                                  {"nombre": "Suma por captura", **run["total_instrumentado_por_captura_ms"]}])
    slowest = table(("Índice de par", "Timestamp LiDAR [ns]", "Latencia [ms]"), [
        (row["indice"], str(row["lidar_ns"]), row["total_ms"]) for row in run["capturas_mas_lentas"]
    ])
    observations = table(("Mapa", "Valor"), [
        ("XYZ válidos de entrada", native["puntos_entrada"]),
        ("Puntos con etiqueta observada", native["puntos_clasificados"]),
        ("Cobertura semántica sobre la entrada [%]", q["cobertura_observada_pct"]),
        ("Puntos desconocidos en la entrada", native["puntos_desconocidos"]),
        ("Vértices del mapa", ply["vertices"]), ("Reducción de puntos [%]", q["reduccion_pct"]),
        ("Tamaño PLY [MiB]", ply["bytes"] / 2**20),
        ("Extensión XYZ [m]", " × ".join(fmt(x) for x in ply["extension_xyz_m"])),
    ])
    classes = table(("ID", "Clase", "Vértices", "% del mapa"), [
        (key, item["nombre"], item["vertices"], 100 * item["vertices"] / ply["vertices"])
        for key, item in ply["clases"].items()
    ])
    track = table(("Trayectoria y calidad de registro", "Valor"), [
        ("Longitud de trayectoria [m]", q["trayecto_m"]), ("Desplazamiento inicio–fin [m]", q["desplazamiento_m"]),
        ("Desfase absoluto cámara–LiDAR mediano [ms]", q["desfase_abs_ms"]["p50"]),
        ("Desfase absoluto cámara–LiDAR P95 [ms]", q["desfase_abs_ms"]["p95"]),
        ("Registros ICP aceptados / rechazados", f'{q["icp_aceptados"]} / {q["icp_rechazados"]}'),
        ("RMSE ICP mediana en registros aceptados [m]", (q["icp_rmse_aceptados_m"] or {}).get("p50")),
        ("Solape ICP mediano en registros aceptados [%]", (q["icp_solape_aceptados_pct"] or {}).get("p50")),
        ("GPS solicitado", native["gps_solicitado"]), ("Restricciones GPS aplicadas", native["restricciones_gps"]),
    ])
    ref = run["referencia"]
    if ref is not None:
        track += table(("Comparación con referencia", "Valor"), [
            ("Método o estado", ref["estado"]), ("Poses coincidentes", ref["coincidencias"]),
            ("Cobertura de timestamps [%]", ref["cobertura_pct"]),
            ("ATE RMSE tras alineación rígida [m]", ref.get("ate_rmse_m")),
            ("ATE P95 tras alineación rígida [m]", (ref.get("ate_m") or {}).get("p95")),
            ("Discrepancia en la última pose coincidente [m]", ref.get("discrepancia_final_m")),
        ])
    resources = table(("Recurso", "Valor"), [
        ("Muestras del proceso", res["muestras_proceso"]),
        ("Pico de RSS [MiB]", res["rss_pico_mib"]),
        ("CPU acumulada hasta la última muestra [s]", res.get("cpu_s")),
        ("CPU media muestreada [% de un núcleo]", res.get("cpu_media_pct_1_nucleo")),
        ("Muestras de GPU", res["muestras_gpu"]),
        ("Utilización mediana de la GPU [%]", (res["uso_gpu_pct"] or {}).get("p50")),
        ("Máximo VRAM muestreado [MiB]", (res["vram_mib"] or {}).get("max")),
        ("Potencia media muestreada [W]", (res["potencia_w"] or {}).get("media")),
        ("Temperatura máxima muestreada [°C]", (res["temperatura_c"] or {}).get("max")),
    ])
    folder = run["carpeta"]
    links = " · ".join(f'<a href="{folder}/{file}">{label}</a>' for file, label in (
        ("replay/mapa.ply", "Mapa PLY"), ("replay/clases.tsv", "Ontología"),
        ("replay/trayectoria.csv", "Trayectoria y tiempos"),
        ("proceso.csv", "Muestras de CPU/RAM"), ("gpu.csv", "Muestras de GPU"), ("replay.log", "Log C++")))
    return (f"<section><h2>{title}</h2>{summary}<h3>Tiempos por fase</h3>{phases}"
            f"<h3>Latencias por captura [ms]</h3>{stage_timings}<h3>Mayores latencias</h3>{slowest}"
            f"<h3>Geometría y etiquetas</h3>{observations}{classes}<h3>Trayectoria</h3>{track}"
            f"<h3>Uso de recursos</h3>{resources}<p>{links}</p></section>")


def segmentation_gallery(replay, run):
    from PIL import Image

    count = run["replay_cpp"].get("muestras_segmentacion", 0)
    if not count:
        return ""
    classes = run["ply"]["clases"]
    palette = np.zeros((256, 3), dtype=np.uint8)
    for key, item in classes.items():
        palette[int(key)] = item["rgb"]

    def panel(title, image, file_format):
        buffer = io.BytesIO()
        options = {"quality": 88} if file_format == "jpeg" else {}
        image.save(buffer, file_format, **options)
        encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
        return (f'<figure><img loading="lazy" src="data:image/{file_format};base64,{encoded}" '
                f'alt="{title}"><figcaption>{title}</figcaption></figure>')

    examples = []
    with (replay / "muestras_rgb_ids.bin").open("rb") as stream:
        for _ in range(count):
            fields = stream.readline(160).split()
            if len(fields) != 5:
                raise ValueError("Cabecera de muestra RGB incompleta")
            index, image_ns, lidar_ns, width, height = map(int, fields)
            if not (0 < width <= 8192 and 0 < height <= 8192):
                raise ValueError("Tamaño de muestra RGB inválido")
            pixels = width * height
            rgb = stream.read(3 * pixels)
            mask = stream.read(pixels)
            if len(rgb) != 3 * pixels or len(mask) != pixels:
                raise ValueError("Muestra RGB o máscara truncada")
            counts = np.bincount(np.frombuffer(mask, dtype=np.uint8), minlength=256)
            if any(str(i) not in classes for i in np.flatnonzero(counts)):
                raise ValueError("ID de máscara fuera de la ontología")

            original = Image.frombytes("RGB", (width, height), rgb)
            original.thumbnail((640, 420), Image.Resampling.LANCZOS)
            ids = Image.frombytes("L", (width, height), mask).resize(original.size, Image.Resampling.NEAREST)
            labels = np.asarray(ids)
            colored = Image.fromarray(palette[labels])
            overlay = Image.composite(Image.blend(original, colored, .48), original,
                                      Image.fromarray((labels != 255).astype(np.uint8) * 255))
            views = (panel("Imagen RGB", original, "jpeg") + panel("Máscara semántica", colored, "png")
                     + panel("Superposición", overlay, "jpeg"))
            legend = []
            for key in np.flatnonzero(counts):
                item = classes[str(key)]
                color = "#" + "".join(f"{channel:02x}" for channel in item["rgb"])
                percent = fmt(100 * int(counts[key]) / pixels, 1)
                label = escape(item["nombre"])
                legend.append(f'<span><i style="--swatch:{color}"></i>{label} · {percent} %</span>')
            examples.append(f'<article><h3>Captura {index}</h3>'
                            f'<p>RGB {image_ns} ns · LiDAR {lidar_ns} ns</p>'
                            f'<div class="mask-views">{views}</div>'
                            f'<div class="mask-legend">{"".join(legend)}</div></article>')
        if stream.read(1):
            raise ValueError("El archivo de muestras contiene datos adicionales")
    return ('<section><h2>Ejemplos de segmentación</h2>'
            '<p>Máscaras de la ejecución 1 antes de transferir las etiquetas al LiDAR. '
            'Los porcentajes indican cobertura de píxeles por clase.</p>'
            + "".join(examples) + '</section>')


def write_report(path, data, plots):
    first = data["ejecuciones"][0]
    parameters = table(("Parámetro", "Valor"), [(key, value) for key, value in data["parametros"].items()])
    host = table(("Entorno", "Valor"), [(key, value) for key, value in data["equipo"].items()])
    build = table(("Preparación y compilación", "Tiempo [s]"), [
        (key.replace("_", " ").capitalize(), item["segundos"]) for key, item in data["compilacion"].items()
    ]) if data["compilacion"] else "<p>Se utilizó un ejecutable ya compilado.</p>"
    runs = data["ejecuciones"]
    charts = "".join(f'<figure><img alt="{escape(title)}" src="data:image/png;base64,{image}">'
                     f"<figcaption>{escape(title)} · ejecución 1</figcaption></figure>" for title, image in plots)
    repeat = table(("Ejecución", "Replay [capturas/s]", "Total [s]", "P95 por captura [ms]", "Vértices"), [
        (i, row["rendimiento_replay_hz"], row["segundos_reloj"],
         row["total_instrumentado_por_captura_ms"]["p95"], row["ply"]["vertices"])
        for i, row in enumerate(runs, 1)
    ]) if len(runs) > 1 else ""
    ref_note = (" El ATE se calcula tras alinear las posiciones por timestamp, sin escala. "
                "Si la referencia es Cartographer u otra estimación, el ATE mide discrepancia entre trayectorias."
                if data["parametros"]["reference_trajectory"] else "")
    sections = "".join(result_section(run, i, len(runs)) for i, run in enumerate(runs, 1))
    gallery = segmentation_gallery(path.parent / first["carpeta"] / "replay", first)
    path.write_text(f"""<!doctype html>
<html lang="es"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Evaluación del pipeline C++</title>
<style>
:root{{color-scheme:light;font-family:system-ui,sans-serif;color:#1d3446;background:#eef3f6}}
body{{max-width:1080px;margin:0 auto;padding:2rem 1rem 4rem}}
header,section,figure{{background:#fff;border:1px solid #d9e3e9;border-radius:12px;padding:1.3rem;margin:1rem 0}}
header{{background:#172e46;color:#f6f9fc}} h1{{margin:.25rem 0;font-size:clamp(1.65rem,4vw,2.65rem)}}
h2,h3{{margin:1.1rem 0 .55rem}} p{{line-height:1.55}} .table{{overflow-x:auto}}
table{{width:100%;border-collapse:collapse;margin:.5rem 0 1.1rem;font-variant-numeric:tabular-nums}}
th,td{{text-align:left;padding:.48rem .6rem;border-bottom:1px solid #e8edf1;overflow-wrap:anywhere}}
thead{{background:#e9f1f6}} img{{width:100%;height:auto;display:block}} figure{{margin:1rem 0}}
figcaption{{color:#475e70;font-size:.9rem}} a{{color:#225e7b}} .kpi{{font-size:1.1rem}}
.mask-views{{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:.75rem}}
.mask-views figure{{padding:.4rem;margin:0}} .mask-views figcaption{{padding:.35rem .15rem 0}}
.mask-legend{{display:flex;flex-wrap:wrap;gap:.4rem 1rem;margin:.7rem 0 1.4rem;font-size:.9rem}}
.mask-legend i{{display:inline-block;width:.85em;height:.85em;margin-right:.35em;
background:var(--swatch);border:1px solid #526675;border-radius:.12em}}
@media(max-width:580px){{.mask-views{{grid-template-columns:1fr}}}}
</style>
<body>
<header><h1>Evaluación del pipeline C++</h1><p>{escape(data["fecha"])}</p>
<p class="kpi">{fmt(first["replay_cpp"]["capturas"])} capturas · {fmt(first["rendimiento_replay_hz"])} capturas/s ·
 {fmt(first["ply"]["vertices"])} vértices · {fmt(first["resultados"]["cobertura_observada_pct"])} % de cobertura semántica</p></header>
<section><h2>Configuración y equipo</h2>{parameters}{host}{build}
<p>Checkpoint SHA-256 <code>{escape(first["replay_cpp"]["checkpoint_sha256"])}</code></p>{repeat}</section>
{gallery}{charts}{sections}
<section><h2>Cómo interpretar la medición</h2>
<p>El rendimiento del replay usa su reloj interno e incluye el calentamiento. El tiempo externo añade la
carga del modelo, la exportación y el arranque del proceso. Los percentiles y el presupuesto por captura
usan la suma de etapas instrumentadas tras el calentamiento. La exportación agrupa la composición del mapa,
el voxelizado si está activo y la escritura PLY.</p>
<p>El pico de RAM usa el máximo disponible del sistema o de las muestras. La GPU se mide a nivel de dispositivo
e incluye cualquier otro proceso que la esté usando. El muestreo puede omitir picos breves. El consumo de CPU
puede superar el 100 % al usar varios núcleos.</p>
<p>La cobertura de etiquetas expresa la proporción de puntos clasificados por la cámara. La exactitud requiere etiquetas de
referencia. El RMSE de ICP describe los residuos del registro; la frecuencia observada caracteriza este replay
en el equipo indicado.{ref_note}</p>
<p><a href="metricas.json">Métricas completas en JSON</a></p></section></body></html>
""", encoding="utf-8")


def main():
    args = parse_args()
    try:
        reference = read_trajectory(args.reference_trajectory) if args.reference_trajectory else None
        missing = [name for name in ("correspondencias.csv", "imu.csv", "gps.csv") if not (args.input / name).is_file()]
        if missing or not args.calibration.is_file():
            raise ValueError(f"Faltan datos de entrada o calibración: {missing or [args.calibration]}")
        args.output.mkdir(parents=True, exist_ok=False)
        env = os.environ.copy()
        gpu = select_gpu(args, env)
        binary, build = build_pipeline(args, env)
        parameters = {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()}
        host = {
            "Sistema": platform.platform(), "Arquitectura": platform.machine(),
            "CPU": platform.processor() or platform.machine(), "Núcleos lógicos": psutil.cpu_count(),
            "RAM del sistema [GiB]": psutil.virtual_memory().total / 2**30, "Python": platform.python_version(),
            "GPU": gpu["nombre"] if gpu else None, "Controlador GPU": gpu["driver"] if gpu else None,
            "VRAM total [MiB]": gpu["memoria_total_mib"] if gpu else None,
        }
        data = {"fecha": datetime.now().astimezone().isoformat(timespec="seconds"), "parametros": parameters,
                "equipo": host, "compilacion": build, "ejecuciones": []}
        plots = None
        for index in range(1, args.repetitions + 1):
            detail, plot = run_pipeline(args, binary, gpu, env, reference, index)
            data["ejecuciones"].append(detail)
            if index == 1:
                plots = make_plots(plot, gps_used=detail["replay_cpp"]["restricciones_gps"] > 0)
        (args.output / "metricas.json").write_text(
            json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8"
        )
        report = args.output / "informe_evaluacion.html"
        write_report(report, data, plots)
        for run in data["ejecuciones"]:
            print(f'{run["carpeta"]} · {fmt(run["rendimiento_replay_hz"])} capturas/s · '
                  f'{fmt(run["ply"]["vertices"])} vértices', flush=True)
        print(f"Informe: {report}", flush=True)
    except (OSError, RuntimeError, ValueError, KeyError, subprocess.SubprocessError) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
