"""Create a Spanish comparison report from measured reconstruction artifacts."""
import argparse
import csv
import json
import math
from pathlib import Path

import numpy as np

from .comparar_superficies import read_xyz


METHODS = ('original', 'voxel', 'wlop', 'rimls', 'nksr')
LABELS = {'original': 'Original (base)', 'voxel': 'Voxel (base)',
          'wlop': 'WLOP / CGAL', 'rimls': 'RIMLS / MeshLab', 'nksr': 'NKSR / NVIDIA'}


def _load(path):
    return json.loads(path.read_text(encoding='utf-8'))


def _number(value, digits=2):
    return '—' if value is None else f'{value:,.{digits}f}'


def _amortization_queries(row, original, latency_key):
    """Queries needed to offset incremental offline and index-build cost."""
    costs = (row['preparacion_mas_metodo_s'], row['kdtree_s'], original['kdtree_s'])
    latencies = (original[latency_key], row[latency_key])
    if any(value is None for value in (*costs, *latencies)):
        return None
    saving_us = latencies[0] - latencies[1]
    if saving_us <= 0:
        return None
    extra_seconds = max(0., costs[0] + costs[1] - costs[2])
    return math.ceil(extra_seconds * 1e6 / saving_us)


def _empirical_interpretation(rows):
    measured = {row['metodo']: row for row in rows if row['estado'] == 'medido'}
    outputs = [row for name, row in measured.items() if name != 'original']
    lines = ['## Lectura de los resultados medidos', '']
    if not outputs:
        return lines + ['Faltan evaluaciones para interpretar la comparación.', '']
    reductions = [row['reduccion_pct'] for row in outputs]
    sizes = [row['ply_MB'] for row in outputs]
    lines += [f"Las salidas evaluadas reducen entre {min(reductions):.2f} % y "
              f"{max(reductions):.2f} % los puntos, con PLY de {min(sizes):.2f}–{max(sizes):.2f} MB. "
              'La diferencia principal de esta ejecución está en el coste de preparación y '
              'en la geometría obtenida, más que en el peso final.', '']
    voxel = measured.get('voxel')
    reconstruction = [measured[name] for name in ('wlop', 'rimls', 'nksr')
                      if name in measured and measured[name]['metodo_s'] is not None]
    if reconstruction:
        times = '; '.join(f"{LABELS[row['metodo']]}: {row['metodo_s']:.2f} s"
                          for row in reconstruction)
        fastest = min(reconstruction, key=lambda row: row['metodo_s'])
        lines += [f"Coste adicional sobre el soporte compartido: {times}. "
                  f"{LABELS[fastest['metodo']]} tiene el menor tiempo entre los tres "
                  'algoritmos evaluados, en esta configuración y equipo.', '']
    if voxel is not None:
        exact = [row for row in outputs if row['salida_a_original_completa_p95_m'] is not None]
        if (voxel['preparacion_mas_metodo_s'] is not None and
                all(voxel['preparacion_mas_metodo_s'] <= row['preparacion_mas_metodo_s']
                    for row in outputs if row['preparacion_mas_metodo_s'] is not None)):
            text = (f"El control voxel tiene el menor coste de preparación completada "
                    f"({voxel['preparacion_mas_metodo_s']:.2f} s)")
            if exact and voxel['salida_a_original_completa_p95_m'] == min(
                    row['salida_a_original_completa_p95_m'] for row in exact):
                text += (f" y el menor p95 de salida al original completo "
                         f"({voxel['salida_a_original_completa_p95_m']:.4f} m)")
            lines += [text + '. Es una referencia práctica para comprobar cuánto aporta '
                      'reconstruir la superficie después de reducir los puntos.', '']
    nk = measured.get('nksr')
    rimls = measured.get('rimls')
    discrepancy_keys = ('salida_a_original_completa_p95_m', 'distancia_p95_m')
    if nk and rimls and all(nk[key] is not None and rimls[key] is not None
                           for key in discrepancy_keys):
        lines += [f"NKSR presenta p95 salida → original de "
                  f"{nk['salida_a_original_completa_p95_m']:.4f} m y referencia → salida de "
                  f"{nk['distancia_p95_m']:.4f} m; RIMLS obtiene respectivamente "
                  f"{rimls['salida_a_original_completa_p95_m']:.4f} m y "
                  f"{rimls['distancia_p95_m']:.4f} m. " +
                  ('Con esta configuración no elegiría NKSR como geometría de contacto sin '
                   'inspeccionar primero las superficies generadas. ' if all(
                       nk[key] > rimls[key] for key in discrepancy_keys) else '') +
                  'La orientación +Z de las normales, las regiones dispersas o incompletas, '
                  'las uniones entre bloques y el muestreo pueden influir; estas cifras no '
                  'demuestran cuál de esos factores explica las diferencias.', '']
    if voxel is not None or rimls is not None:
        candidates = 'voxel o RIMLS' if voxel is not None and rimls is not None else (
            'voxel' if voxel is not None else 'RIMLS')
        lines += [f"Empezaría las pruebas del simulador con {candidates}, conservando "
                  'la nube original como referencia. La elección queda condicionada a validar '
                  'obstáculos, alturas en las huellas de ruedas y fuerzas durante el mismo '
                  'recorrido. No hay verdad terreno ni validación física: una menor discrepancia '
                  'con la nube medida no demuestra mayor precisión del contacto.', '']
    return lines


def _rows(output, prep):
    measured = {path.name.removesuffix('_metricas.json'): _load(path)
                for path in output.glob('*_metricas.json')}
    executions = {path.name.removesuffix('_ejecucion.json'): _load(path)
                  for path in output.glob('*_ejecucion.json')}
    rows = []
    preprocessing = prep['preprocessing']
    for method in METHODS:
        metrics = measured.get(method, {})
        execution = executions.get(method, {})
        cloud = Path(prep['input']) if method == 'original' else output / f'{method}.ply'
        available = cloud.is_file()
        count = metrics.get('points', execution.get('points'))
        if method == 'original':
            count = prep['input_points']
        elif method == 'voxel' and available:
            count = prep['target_points']
        status = ('medido' if metrics else 'nube disponible; métricas pendientes' if available
                  else 'no ejecutado')
        performance = execution.get('performance', {})
        method_seconds = 0. if method in ('original', 'voxel') else performance.get('wall_s')
        preparation_seconds = 0. if method == 'original' else preprocessing['wall_s']
        prep_peak = 0 if method == 'original' else preprocessing['sampled_process_peak_rss_bytes']
        peak = performance.get('sampled_process_peak_rss_bytes')
        if method == 'voxel':
            peak = prep_peak
        elif peak is not None:
            peak = max(prep_peak, peak)
        rows.append({
            'metodo': method, 'estado': status, 'puntos': count,
            'reduccion_pct': 100. * (1. - count / prep['input_points']) if count is not None else None,
            'ply_MB': metrics.get('file_bytes', cloud.stat().st_size if available else None),
            'preparacion_s': preparation_seconds if available else None,
            'metodo_s': method_seconds if available else None,
            'preparacion_mas_metodo_s': preparation_seconds + method_seconds
                if method_seconds is not None and available else None,
            'pico_RSS_preparacion_metodo_MB': peak / 1e6 if peak is not None else None,
            'pico_RSS_evaluacion_MB': metrics.get('evaluation_performance', {}).get(
                'sampled_process_peak_rss_bytes', 0) / 1e6 if metrics else None,
            'kdtree_s': metrics.get('kdtree_build_s'),
            'knn_p50_us_por_consulta': metrics.get('knn', {}).get('amortized_p50_us_per_query'),
            'radio_p50_us_por_consulta': metrics.get('radius', {}).get('amortized_p50_us_per_query'),
            'cobertura_10cm_pct': 100. * metrics['reference_sample_to_output']['coverage_within_0_1m']
                if metrics else None,
            'distancia_p95_m': metrics.get('reference_sample_to_output', {}).get('p95_m'),
            'salida_a_original_completa_p95_m': metrics.get('output_sample_to_full_original', {}).get('p95_m'),
            'salida_a_original_completa_RMSE_m': metrics.get('output_sample_to_full_original', {}).get('rmse_m'),
            'desplazamiento_normal_proxy_p95_m': metrics.get(
                'reference_to_output_normal_displacement_proxy', {}).get('p95_m'),
            'salida_a_referencia_muestreada_proxy_p95_m': metrics.get(
                'output_sample_to_reference_sample_proxy', {}).get('p95_m'),
            'altura_XY_RMSE_m': metrics.get('nearest_xy_height_proxy', {}).get(
                'abs_height_difference', {}).get('rmse_m'),
        })
        if rows[-1]['ply_MB'] is not None:
            rows[-1]['ply_MB'] /= 1e6
    original = next(row for row in rows if row['metodo'] == 'original')
    for row in rows:
        row['amortizacion_knn_consultas'] = _amortization_queries(
            row, original, 'knn_p50_us_por_consulta')
        row['amortizacion_radio_consultas'] = _amortization_queries(
            row, original, 'radio_p50_us_por_consulta')
    return rows, measured, executions


def _cloud_figure(output, prep):
    import matplotlib.pyplot as plt
    from matplotlib.colors import Normalize

    reference_path = output / 'reference.npy'
    reference = np.load(reference_path) if reference_path.is_file() else None
    samples = {}
    rng = np.random.default_rng(prep['seed'])
    for method in METHODS:
        path = Path(prep['input']) if method == 'original' else output / f'{method}.ply'
        if method == 'original' and reference is not None:
            points = reference
        elif path.is_file():
            mapped = read_xyz(path)
            indices = rng.choice(len(mapped), min(40_000, len(mapped)), replace=False)
            points = np.asarray(mapped[indices])
            del mapped
        else:
            continue
        samples[method] = points
    if not samples:
        return
    all_points = np.concatenate(list(samples.values()))
    low, high = np.percentile(all_points[:, 2], [2, 98])
    if high <= low:
        high = low + 1.
    norm = Normalize(vmin=low, vmax=high)
    fig, axes = plt.subplots(2, 3, figsize=(15, 10), constrained_layout=True)
    scatter = None
    for ax, method in zip(axes.flat, METHODS):
        ax.set_title(LABELS[method])
        points = samples.get(method)
        if points is None:
            ax.text(.5, .5, 'No ejecutado', ha='center', va='center', transform=ax.transAxes)
        else:
            scatter = ax.scatter(points[:, 0], points[:, 1], c=points[:, 2],
                                 s=.4, cmap='terrain', norm=norm, rasterized=True)
        ax.set_xlim(float(all_points[:, 0].min()), float(all_points[:, 0].max()))
        ax.set_ylim(float(all_points[:, 1].min()), float(all_points[:, 1].max()))
        ax.set_aspect('equal', adjustable='box')
        ax.set_xlabel('X (m)')
        ax.set_ylabel('Y (m)')
    axes.flat[-1].axis('off')
    axes.flat[-1].text(.05, .8, 'Vista superior · coordenadas originales\n'
        'Muestras de hasta 40 000 puntos por salida.\n'
        'Original: muestra de referencia de hasta 50 000.\n'
        'Color: altura Z, escala compartida (percentiles 2–98).\n'
        'La imagen no sustituye una inspección 3D.', va='top')
    if scatter is not None:
        fig.colorbar(scatter, ax=list(axes.flat[:5]), label='Z (m)', shrink=.75)
    fig.savefig(output / 'comparacion_nubes.png', dpi=160)
    plt.close(fig)


def _performance_figure(output, rows):
    import matplotlib.pyplot as plt

    available = [row for row in rows if row['estado'] == 'medido']
    if not available:
        return
    x = np.arange(len(available))
    labels = [row['metodo'].upper() for row in available]
    fig, axes = plt.subplots(1, 3, figsize=(16, 5), constrained_layout=True)
    axes[0].bar(x, [r['reduccion_pct'] for r in available], color='#397ba8')
    axes[0].set_ylabel('Reducción de puntos (%)')
    axes[0].set_ylim(0, 105)
    axes[0].set_title('Tamaño frente a la nube original')
    axes[1].bar(x-.18, [r['knn_p50_us_por_consulta'] for r in available],
                width=.36, label='kNN (hasta 8 vecinos)')
    axes[1].bar(x+.18, [r['radio_p50_us_por_consulta'] for r in available],
                width=.36, label='Radio 20 cm (solo conteo)')
    axes[1].set_ylabel('Tiempo amortizado p50 (µs/consulta)')
    axes[1].set_title('Consultas CPU, un trabajador')
    axes[1].legend(fontsize=8)
    axes[2].bar(x, [100.*r['distancia_p95_m'] for r in available], color='#c58946')
    axes[2].set_ylabel('Distancia p95 (cm)')
    axes[2].set_title('Muestra original → salida')
    for ax in axes:
        ax.set_xticks(x, labels, rotation=25, ha='right')
        ax.grid(axis='y', alpha=.25)
        ax.set_axisbelow(True)
    fig.savefig(output / 'rendimiento.png', dpi=160)
    plt.close(fig)


def generate_report(output):
    output = Path(output)
    prep = _load(output / 'preparacion.json')
    rows, measured, executions = _rows(output, prep)
    rimls_parameters = executions.get('rimls', {}).get('parameters', {})
    rimls_sparse_note = ''
    if 'unprojected_sparse_proxy_points' in rimls_parameters:
        rimls_sparse_note = (
            f" Se conservaron sin proyectar {rimls_parameters['unprojected_sparse_proxy_points']} "
            f"puntos proxy en {rimls_parameters.get('sparse_tiles', '—')} bloques dispersos "
            f"de {rimls_parameters.get('total_tiles', '—')} bloques totales.")
    abort_path = output / 'rimls_global_abortado.json'
    rimls_abort = _load(abort_path) if abort_path.is_file() else None
    rimls_abort_note = (
        f"El intento global previo de RIMLS se interrumpió tras {rimls_abort['wall_s']:.2f} s "
        'sin producir una nube. Se conserva en `rimls_global_abortado.json` como diagnóstico '
        'de escalabilidad; su tiempo no sustituye ni se suma al tiempo de la ejecución '
        'completada por bloques que aparece en la tabla. El coste acumulado de explorar esta '
        'alternativa fue, por tanto, mayor que el tiempo de ejecución completada.'
        if rimls_abort is not None else '')
    nk_parameters = executions.get('nksr', {}).get('parameters', {})
    nk_sparse_note = ''
    if 'sparse_tiles_skipped' in nk_parameters:
        nk_sparse_note = (
            f" Se omitieron {nk_parameters['sparse_tiles_skipped']} bloques dispersos "
            f"({nk_parameters.get('sparse_core_support_points_not_reconstructed', '—')} puntos "
            f"del soporte en sus núcleos); {nk_parameters.get('empty_tiles', '—')} bloques "
            'adicionales no conservaron triángulos tras el recorte.')
    with (output / 'metricas.csv').open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    lines = [
        '# Comparación de nubes para geometría de contacto', '',
        f"Entrada: `{prep['input']}`; {prep['input_points']:,} puntos, "
        f"{prep['input_file_bytes']/1e6:.2f} MB. SHA-256: `{prep['sha256']}`.", '',
        'Las cifras siguientes proceden de los archivos de ejecución y evaluación disponibles. '
        'Una salida ausente queda marcada como no ejecutada; una nube sin evaluación queda pendiente.', '',
        '| Método | Estado | Puntos | Reducción % | PLY MB | Preparación + método s | Pico RSS MB¹ | '
        'KD-tree s | kNN µs² | Radio µs² | Cobertura 10 cm % | Referencia → salida p95 m | '
        'Salida → original completa p95 m | Desplazamiento normal p95 m |',
        '|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    for row in rows:
        values = [LABELS[row['metodo']], row['estado'],
                  '—' if row['puntos'] is None else f"{row['puntos']:,}"]
        values += [_number(row[key], 4 if key.endswith('_m') else 2) for key in (
            'reduccion_pct', 'ply_MB', 'preparacion_mas_metodo_s',
            'pico_RSS_preparacion_metodo_MB', 'kdtree_s', 'knn_p50_us_por_consulta',
            'radio_p50_us_por_consulta', 'cobertura_10cm_pct', 'distancia_p95_m',
            'salida_a_original_completa_p95_m', 'desplazamiento_normal_proxy_p95_m')]
        lines.append('| ' + ' | '.join(values) + ' |')
    lines += ['', 'MB usa 1 000 000 bytes. ¹ Máximo de los picos RSS muestreados cada 20 ms '
        'en preparación y método; no es memoria incremental ni la suma de procesos. '
        'Para original, el coste de preparación es cero y el pico de evaluación se conserva por separado en CSV. '
        '² Mediana de cinco lotes después de calentamiento, dividida por el número de consultas; '
        'no es latencia aislada de un contacto.', '']
    lines += _empirical_interpretation(rows)
    lines += [
        '## Amortización orientativa', '',
        '| Método | Consultas kNN para amortizar | Consultas de radio para amortizar |',
        '|---|---:|---:|']
    for row in rows:
        if row['metodo'] != 'original':
            lines.append('| ' + LABELS[row['metodo']] + ' | ' +
                         _number(row['amortizacion_knn_consultas'], 0) + ' | ' +
                         _number(row['amortizacion_radio_consultas'], 0) + ' |')
    lines += ['',
        'Estimación: `ceil(max(0, preparación + método + índice nuevo − índice original) '
        '/ ahorro por consulta)`, convirtiendo los microsegundos de consulta a segundos. '
        'Se calcula por separado para kNN y radio, solo si la salida tiene menor tiempo de consulta. '
        '«—» indica datos pendientes o ausencia de ahorro; cero indica que la preparación y el '
        'índice nuevos ya cuestan menos que construir el índice original. Supone la misma carga '
        'de consultas por lotes, un índice construido por nube y preparación previa reutilizable. '
        'No es una predicción del tiempo ahorrado en la física del camión. Los intentos abortados '
        'no entran en esta estimación de la ejecución completada.', '',
        '## Protocolo', '',
        f"El soporte común se obtiene por centroides voxel de {prep['support_voxel_m']*100:g} cm: "
        f"{prep['support_points']:,} puntos. El presupuesto de salida parte de otra reducción voxel de "
        f"{prep['output_voxel_m']*100:g} cm sobre ese soporte: {prep['target_points']:,} puntos. "
        'Todos los métodos reconstruyen a partir del mismo soporte; no procesan directamente '
        'los 38 millones de muestras originales. El baseline voxel permite distinguir la reducción '
        'común de los cambios geométricos debidos a cada algoritmo.', '',
        f"La preparación común tardó {prep['preprocessing']['wall_s']:.2f} s; incluye lectura, firma, "
        'reducción, normales y muestras. Los tiempos de método excluyen esa fase e incluyen '
        'importación/inicialización y escritura PLY; NKSR incluye además extracción y almacenamiento de malla. '
        'La evaluación y construcción de índices se miden aparte. El baseline voxel carga con el coste '
        'de esta preparación compartida, aunque un flujo exclusivamente voxel podría omitir las normales.', '',
        '- **Original:** nube de entrada sin reducción; baseline de tamaño y consultas.',
        '- **Voxel:** centroides del soporte reducido, sin proyección; baseline de simplificación.',
        '- **WLOP:** implementación CGAL, procesada por bloques XY con halo. El recorte del halo '
        'deja un número aproximado de puntos respecto al presupuesto. La inicialización aleatoria de CGAL '
        'no expone una semilla en el adaptador; repetir puede variar la salida.',
        '- **RIMLS:** filtro publicado de MeshLab, mediante PyMeshLab. Proyecta los puntos del proxy '
        'voxel común sobre la superficie RIMLS definida por el soporte y sus normales, usando '
        'bloques XY independientes con halo (tamaño y halo registrados en el JSON). Cada punto '
        'proxy se asigna a un único núcleo y se proyecta una vez, con el soporte del halo como '
        'control; la capa de soporte se activa antes de inicializar el filtro. Los bloques '
        'con menos de 16 puntos de soporte conservan explícitamente el proxy sin proyectar. '
        'Los límites entre bloques requieren inspección de continuidad.' + rimls_sparse_note,
        '- **NKSR:** código oficial de NVIDIA sobre GPU CUDA, ejecutado por bloques XY '
        'independientes con solape (tamaño y halo registrados en el JSON). Este adaptador '
        'extrae la malla de cada bloque para limitar la memoria de la GPU; conserva los triángulos '
        'cuyo centroide pertenece al núcleo. Las uniones entre bloques no están soldadas, por lo '
        'que deben revisarse discontinuidades, huecos o solapes. Los bloques con menos de '
        '16 puntos de soporte, contando el halo, se omiten y quedan contabilizados. '
        'Después muestrea la malla reunida proporcionalmente al área de los triángulos, con el '
        'presupuesto común y semilla registrada. La malla se conserva en `nksr_mesh.npz` '
        'cuando se ejecuta correctamente.' + nk_sparse_note, '',
        rimls_abort_note, '',
        f"Las normales usan {prep['normals']}. Su orientación +Z supone terreno 2.5D: "
        'requiere revisión en paredes, vegetación, voladizos y superficies superpuestas.', '',
        '## Interpretación para el simulador', '',
        'La distancia p95 y la cobertura comparan una muestra reproducible de hasta 50 000 puntos '
        'de la nube medida con su vecino más próximo en cada salida. Miden discrepancia y conservación '
        'de cobertura, no precisión frente a una superficie real conocida. Cuando está disponible, '
        '«Salida → original completa» calcula vecinos exactos contra los '
        f"{prep['input_points']:,} puntos originales para hasta 50 000 puntos de cada salida. "
        'La etapa `reference` construye un único KD-tree de toda la nube y lo reutiliza para todas las salidas; '
        'su coste de evaluación no se suma a la preparación del algoritmo. El CSV conserva p95 y RMSE '
        'de esta medida. La antigua dirección inversa contra la referencia muestreada se conserva '
        'solo como proxy secundario en CSV y JSON; sobreestima la distancia al original completo '
        'y no se usa para las columnas principales. Las dos direcciones muestreadas no equivalen '
        'a Chamfer simétrico exacto sobre todos los puntos.', '',
        'El desplazamiento normal proyecta el vector desde cada punto de la muestra original hasta '
        'su vecino de salida sobre la normal PCA del soporte común asociada a ese punto, y toma '
        'el valor absoluto. Ayuda a distinguir el cambio de muestreo tangencial de los desplazamientos '
        'fuera de la superficie local: dos nubes sobre un mismo plano pueden tener una distancia '
        'euclídea apreciable y un desplazamiento normal casi nulo. Sigue siendo un proxy dependiente '
        'de las normales, no una distancia exacta a una superficie ni una medida de penetración.', '',
        'La comparación de altura por vecino XY admite solo separaciones horizontales de hasta 20 cm '
        'y es ambigua en superficies con varias alturas.', '',
        'Se usan las mismas consultas geométricas para todas las salidas, con desplazamiento vertical '
        'de 5 cm, hasta ocho vecinos y radio de 20 cm. Las búsquedas por radio cuentan vecinos; '
        'no incluyen su extracción ni el cálculo de fuerzas. La reducción de puntos y del coste de búsqueda '
        'puede facilitar el simulador, pero estas mediciones no validan fuerzas, penetración, apoyo '
        'de neumáticos ni estabilidad del camión. Falta contrastar obstáculos y perfiles de altura '
        'en las huellas de ruedas y reproducir un mismo recorrido con el motor físico.', '',
        'La tabla recoge una ejecución completada de preparación/reconstrucción por método '
        'disponible y cinco repeticiones de consultas '
        'dentro de una evaluación. Esto no constituye un benchmark estadístico de ejecuciones independientes; '
        'temperatura, cachés, carga y entorno pueden modificar los tiempos. Si NKSR se ejecuta en Linux/WSL '
        'y los demás en Windows, esa diferencia de entorno también limita la comparación de preparación.', '',
        '## Artefactos', '',
        '- `metricas.csv`: tabla completa, con costes de evaluación y proxy de altura.',
        '- `*_metricas.json`: métricas geométricas, percentiles y consultas por método.',
        '- `*_ejecucion.json`: parámetros, versiones y costes medidos.',
        '- `*.ply`: nubes disponibles; `preparacion.json`: firma de entrada y configuración.',
        '- `comparacion_nubes.png`: vistas superiores muestreadas con escala de altura común.',
        '- `rendimiento.png`: reducción, tiempos de consulta y discrepancia p95.', '',
        '## Implementaciones de referencia', '',
        '- [CGAL WLOP](https://github.com/CGAL/cgal/blob/main/Point_set_processing_3/include/CGAL/wlop_simplify_and_regularize_point_set.h)',
        '- [MeshLab RIMLS](https://github.com/cnr-isti-vclab/meshlab/blob/main/src/meshlabplugins/filter_mls/rimls.tpp)',
        '- [NKSR oficial](https://github.com/nv-tlabs/NKSR)', '',
        '## Configuración registrada', '', '```json',
        json.dumps({'preparacion': prep, 'ejecuciones': executions,
                    'rimls_global_abortado': rimls_abort}, ensure_ascii=False, indent=2), '```', '']
    import matplotlib
    matplotlib.use('Agg')
    _cloud_figure(output, prep)
    _performance_figure(output, rows)
    (output / 'informe.md').write_text('\n'.join(lines), encoding='utf-8')
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=Path('resultados/comparacion_superficies'))
    args = parser.parse_args()
    rows = generate_report(args.output)
    print(f"Informe actualizado: {args.output / 'informe.md'}; "
          f"{sum(row['estado'] == 'medido' for row in rows)} métodos evaluados.")


if __name__ == '__main__':
    main()
