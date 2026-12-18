"""SLAM en WSL, SPF y RIMLS final con publicación conjunta."""
import argparse
import os
import shutil
import tempfile
from pathlib import Path

from .trayectoria import run as estimate_trajectory
from .acumular import accumulate
from .postprocesado import apply_rimls, require_rimls_backend, validate_scales
from .comparar_superficies import save_json


def process_sequence(input_dir, config, output_dir, checkpoint=None, calibration=None,
                     device='auto', binary=None, distribution='Ubuntu',
                     rimls_support_voxel=.1, rimls_output_voxel=.2):
    root, output = Path(input_dir).resolve(), Path(output_dir).resolve()
    if output.exists() or output.is_relative_to(root) or root.is_relative_to(output):
        raise ValueError('La salida debe ser nueva y estar separada de la entrada.')
    validate_scales(rimls_support_voxel, rimls_output_voxel)
    require_rimls_backend()
    output.parent.mkdir(parents=True, exist_ok=True)
    stage = Path(tempfile.mkdtemp(prefix='.'+output.name+'-', dir=output.parent))
    try:
        estimate_trajectory(root, config, stage/'slam', binary, distribution)
        report = accumulate(root, stage/'slam/trayectoria.csv', stage/'result',
                            checkpoint, calibration, device)
        print('Acumulación terminada; aplicando RIMLS a filtrada.ply...', flush=True)
        rimls_report = apply_rimls(stage/'result/filtrada.ply', stage/'result/filtrada_rimls.ply',
                                   rimls_support_voxel, rimls_output_voxel)
        save_json(stage/'result/rimls_informe.json', rimls_report)
        report['postprocesado'] = {'rimls': rimls_report}
        report['nube_final'] = 'filtrada_rimls.ply'
        save_json(stage/'result/informe.json', report)
        shutil.copy2(stage/'slam/gps_enu.csv', stage/'result/gps_enu.csv')
        if output.exists():
            raise FileExistsError(str(output))
        os.rename(stage/'result', output)
        return report
    finally:
        shutil.rmtree(stage)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', required=True)
    parser.add_argument('--config', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--checkpoint', default='pesos/UnetAdaptiveBins_latest.pt')
    parser.add_argument('--calibration', default='calibracion/extrinseca')
    parser.add_argument('--device', choices=('auto','cpu','cuda'), default='auto')
    parser.add_argument('--binary')
    parser.add_argument('--distribution', default='Ubuntu')
    parser.add_argument('--rimls-support-voxel', type=float, default=.1, metavar='METROS',
                        help='Vóxel del soporte RIMLS (por defecto: 0.1 m).')
    parser.add_argument('--rimls-output-voxel', type=float, default=.2, metavar='METROS',
                        help='Vóxel de las semillas de salida (por defecto: 0.2 m).')
    args = parser.parse_args()
    try:
        report = process_sequence(args.input, args.config, args.output, args.checkpoint,
                                  args.calibration, args.device, args.binary, args.distribution,
                                  args.rimls_support_voxel, args.rimls_output_voxel)
        print(f"Secuencia terminada: {len(report['capturas'])} capturas; {args.output}")
    except Exception as exc:
        # Keep native/model failures visible while removing unfinished output.
        parser.exit(1, f'Secuencia detenida: {exc}\n')


if __name__ == '__main__':
    main()
