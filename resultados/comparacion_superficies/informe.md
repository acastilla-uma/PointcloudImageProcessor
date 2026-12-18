# Comparación de nubes para geometría de contacto

Entrada: `C:\Users\alexc\Nextcloud\phd-AlexCastilla\code\PointcloudImageProcessor\resultados\secuencia_acumulada\filtrada.ply`; 38,287,276 puntos, 459.45 MB. SHA-256: `4f40ce711bf00f61b57656ace66374f1b347dcc538a9ec5ff3035a3a2739048f`.

Las cifras siguientes proceden de los archivos de ejecución y evaluación disponibles. Una salida ausente queda marcada como no ejecutada; una nube sin evaluación queda pendiente.

| Método | Estado | Puntos | Reducción % | PLY MB | Preparación + método s | Pico RSS MB¹ | KD-tree s | kNN µs² | Radio µs² | Cobertura 10 cm % | Referencia → salida p95 m | Salida → original completa p95 m | Desplazamiento normal p95 m |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Original (base) | medido | 38,287,276 | 0.00 | 459.45 | 0.00 | — | 20.60 | 7.53 | 163.44 | 100.00 | 0.0000 | 0.0000 | 0.0000 |
| Voxel (base) | medido | 366,797 | 99.04 | 4.40 | 21.95 | 2,276.04 | 0.08 | 2.32 | 3.62 | 67.44 | 0.1282 | 0.0700 | 0.0888 |
| WLOP / CGAL | medido | 366,345 | 99.04 | 4.40 | 157.99 | 2,276.04 | 0.08 | 1.82 | 2.88 | 68.52 | 0.1511 | 0.0942 | 0.1255 |
| RIMLS / MeshLab | medido | 366,797 | 99.04 | 4.40 | 45.10 | 2,276.04 | 0.08 | 2.17 | 3.12 | 67.18 | 0.1305 | 0.0707 | 0.0890 |
| NKSR / NVIDIA | medido | 366,797 | 99.04 | 4.40 | 227.72 | 4,259.89 | 0.11 | 2.55 | 3.09 | 44.89 | 0.1937 | 0.5796 | 0.1221 |

MB usa 1 000 000 bytes. ¹ Máximo de los picos RSS muestreados cada 20 ms en preparación y método; no es memoria incremental ni la suma de procesos. Para original, el coste de preparación es cero y el pico de evaluación se conserva por separado en CSV. ² Mediana de cinco lotes después de calentamiento, dividida por el número de consultas; no es latencia aislada de un contacto.

## Lectura de los resultados medidos

Las salidas evaluadas reducen entre 99.04 % y 99.04 % los puntos, con PLY de 4.40–4.40 MB. La diferencia principal de esta ejecución está en el coste de preparación y en la geometría obtenida, más que en el peso final.

Coste adicional sobre el soporte compartido: WLOP / CGAL: 136.04 s; RIMLS / MeshLab: 23.15 s; NKSR / NVIDIA: 205.77 s. RIMLS / MeshLab tiene el menor tiempo entre los tres algoritmos evaluados, en esta configuración y equipo.

El control voxel tiene el menor coste de preparación completada (21.95 s) y el menor p95 de salida al original completo (0.0700 m). Es una referencia práctica para comprobar cuánto aporta reconstruir la superficie después de reducir los puntos.

NKSR presenta p95 salida → original de 0.5796 m y referencia → salida de 0.1937 m; RIMLS obtiene respectivamente 0.0707 m y 0.1305 m. Con esta configuración no elegiría NKSR como geometría de contacto sin inspeccionar primero las superficies generadas. La orientación +Z de las normales, las regiones dispersas o incompletas, las uniones entre bloques y el muestreo pueden influir; estas cifras no demuestran cuál de esos factores explica las diferencias.

Empezaría las pruebas del simulador con voxel o RIMLS, conservando la nube original como referencia. La elección queda condicionada a validar obstáculos, alturas en las huellas de ruedas y fuerzas durante el mismo recorrido. No hay verdad terreno ni validación física: una menor discrepancia con la nube medida no demuestra mayor precisión del contacto.

## Amortización orientativa

| Método | Consultas kNN para amortizar | Consultas de radio para amortizar |
|---|---:|---:|
| Voxel (base) | 275,509 | 8,969 |
| WLOP / CGAL | 24,075,525 | 856,220 |
| RIMLS / MeshLab | 4,586,825 | 153,296 |
| NKSR / NVIDIA | 41,664,226 | 1,292,415 |

Estimación: `ceil(max(0, preparación + método + índice nuevo − índice original) / ahorro por consulta)`, convirtiendo los microsegundos de consulta a segundos. Se calcula por separado para kNN y radio, solo si la salida tiene menor tiempo de consulta. «—» indica datos pendientes o ausencia de ahorro; cero indica que la preparación y el índice nuevos ya cuestan menos que construir el índice original. Supone la misma carga de consultas por lotes, un índice construido por nube y preparación previa reutilizable. No es una predicción del tiempo ahorrado en la física del camión. Los intentos abortados no entran en esta estimación de la ejecución completada.

## Protocolo

El soporte común se obtiene por centroides voxel de 10 cm: 1,643,141 puntos. El presupuesto de salida parte de otra reducción voxel de 20 cm sobre ese soporte: 366,797 puntos. Todos los métodos reconstruyen a partir del mismo soporte; no procesan directamente los 38 millones de muestras originales. El baseline voxel permite distinguir la reducción común de los cambios geométricos debidos a cada algoritmo.

La preparación común tardó 21.95 s; incluye lectura, firma, reducción, normales y muestras. Los tiempos de método excluyen esa fase e incluyen importación/inicialización y escritura PLY; NKSR incluye además extracción y almacenamiento de malla. La evaluación y construcción de índices se miden aparte. El baseline voxel carga con el coste de esta preparación compartida, aunque un flujo exclusivamente voxel podría omitir las normales.

- **Original:** nube de entrada sin reducción; baseline de tamaño y consultas.
- **Voxel:** centroides del soporte reducido, sin proyección; baseline de simplificación.
- **WLOP:** implementación CGAL, procesada por bloques XY con halo. El recorte del halo deja un número aproximado de puntos respecto al presupuesto. La inicialización aleatoria de CGAL no expone una semilla en el adaptador; repetir puede variar la salida.
- **RIMLS:** filtro publicado de MeshLab, mediante PyMeshLab. Proyecta los puntos del proxy voxel común sobre la superficie RIMLS definida por el soporte y sus normales, usando bloques XY independientes con halo (tamaño y halo registrados en el JSON). Cada punto proxy se asigna a un único núcleo y se proyecta una vez, con el soporte del halo como control; la capa de soporte se activa antes de inicializar el filtro. Los bloques con menos de 16 puntos de soporte conservan explícitamente el proxy sin proyectar. Los límites entre bloques requieren inspección de continuidad. Se conservaron sin proyectar 142 puntos proxy en 86 bloques dispersos de 171 bloques totales.
- **NKSR:** código oficial de NVIDIA sobre GPU CUDA, ejecutado por bloques XY independientes con solape (tamaño y halo registrados en el JSON). Este adaptador extrae la malla de cada bloque para limitar la memoria de la GPU; conserva los triángulos cuyo centroide pertenece al núcleo. Las uniones entre bloques no están soldadas, por lo que deben revisarse discontinuidades, huecos o solapes. Los bloques con menos de 16 puntos de soporte, contando el halo, se omiten y quedan contabilizados. Después muestrea la malla reunida proporcionalmente al área de los triángulos, con el presupuesto común y semilla registrada. La malla se conserva en `nksr_mesh.npz` cuando se ejecuta correctamente. Se omitieron 86 bloques dispersos (142 puntos del soporte en sus núcleos); 0 bloques adicionales no conservaron triángulos tras el recorte.

El intento global previo de RIMLS se interrumpió tras 1061.36 s sin producir una nube. Se conserva en `rimls_global_abortado.json` como diagnóstico de escalabilidad; su tiempo no sustituye ni se suma al tiempo de la ejecución completada por bloques que aparece en la tabla. El coste acumulado de explorar esta alternativa fue, por tanto, mayor que el tiempo de ejecución completada.

Las normales usan PCA 24 vecinos, orientación +Z; supuesto de terreno 2.5D, no validado en paredes/voladizos. Su orientación +Z supone terreno 2.5D: requiere revisión en paredes, vegetación, voladizos y superficies superpuestas.

## Interpretación para el simulador

La distancia p95 y la cobertura comparan una muestra reproducible de hasta 50 000 puntos de la nube medida con su vecino más próximo en cada salida. Miden discrepancia y conservación de cobertura, no precisión frente a una superficie real conocida. Cuando está disponible, «Salida → original completa» calcula vecinos exactos contra los 38,287,276 puntos originales para hasta 50 000 puntos de cada salida. La etapa `reference` construye un único KD-tree de toda la nube y lo reutiliza para todas las salidas; su coste de evaluación no se suma a la preparación del algoritmo. El CSV conserva p95 y RMSE de esta medida. La antigua dirección inversa contra la referencia muestreada se conserva solo como proxy secundario en CSV y JSON; sobreestima la distancia al original completo y no se usa para las columnas principales. Las dos direcciones muestreadas no equivalen a Chamfer simétrico exacto sobre todos los puntos.

El desplazamiento normal proyecta el vector desde cada punto de la muestra original hasta su vecino de salida sobre la normal PCA del soporte común asociada a ese punto, y toma el valor absoluto. Ayuda a distinguir el cambio de muestreo tangencial de los desplazamientos fuera de la superficie local: dos nubes sobre un mismo plano pueden tener una distancia euclídea apreciable y un desplazamiento normal casi nulo. Sigue siendo un proxy dependiente de las normales, no una distancia exacta a una superficie ni una medida de penetración.

La comparación de altura por vecino XY admite solo separaciones horizontales de hasta 20 cm y es ambigua en superficies con varias alturas.

Se usan las mismas consultas geométricas para todas las salidas, con desplazamiento vertical de 5 cm, hasta ocho vecinos y radio de 20 cm. Las búsquedas por radio cuentan vecinos; no incluyen su extracción ni el cálculo de fuerzas. La reducción de puntos y del coste de búsqueda puede facilitar el simulador, pero estas mediciones no validan fuerzas, penetración, apoyo de neumáticos ni estabilidad del camión. Falta contrastar obstáculos y perfiles de altura en las huellas de ruedas y reproducir un mismo recorrido con el motor físico.

La tabla recoge una ejecución completada de preparación/reconstrucción por método disponible y cinco repeticiones de consultas dentro de una evaluación. Esto no constituye un benchmark estadístico de ejecuciones independientes; temperatura, cachés, carga y entorno pueden modificar los tiempos. Si NKSR se ejecuta en Linux/WSL y los demás en Windows, esa diferencia de entorno también limita la comparación de preparación.

## Artefactos

- `metricas.csv`: tabla completa, con costes de evaluación y proxy de altura.
- `*_metricas.json`: métricas geométricas, percentiles y consultas por método.
- `*_ejecucion.json`: parámetros, versiones y costes medidos.
- `*.ply`: nubes disponibles; `preparacion.json`: firma de entrada y configuración.
- `comparacion_nubes.png`: vistas superiores muestreadas con escala de altura común.
- `rendimiento.png`: reducción, tiempos de consulta y discrepancia p95.

## Implementaciones de referencia

- [CGAL WLOP](https://github.com/CGAL/cgal/blob/main/Point_set_processing_3/include/CGAL/wlop_simplify_and_regularize_point_set.h)
- [MeshLab RIMLS](https://github.com/cnr-isti-vclab/meshlab/blob/main/src/meshlabplugins/filter_mls/rimls.tpp)
- [NKSR oficial](https://github.com/nv-tlabs/NKSR)

## Configuración registrada

```json
{
  "preparacion": {
    "input": "C:\\Users\\alexc\\Nextcloud\\phd-AlexCastilla\\code\\PointcloudImageProcessor\\resultados\\secuencia_acumulada\\filtrada.ply",
    "sha256": "4f40ce711bf00f61b57656ace66374f1b347dcc538a9ec5ff3035a3a2739048f",
    "input_points": 38287276,
    "input_file_bytes": 459447434,
    "support_points": 1643141,
    "target_points": 366797,
    "support_voxel_m": 0.1,
    "output_voxel_m": 0.2,
    "seed": 20261106,
    "normals": "PCA 24 vecinos, orientación +Z; supuesto de terreno 2.5D, no validado en paredes/voladizos",
    "preprocessing": {
      "wall_s": 21.949610300012864,
      "cpu_s": 21.90625,
      "sampled_process_peak_rss_bytes": 2276036608
    },
    "python": "3.12.10 (tags/v3.12.10:0cc8128, Apr  8 2025, 12:21:36) [MSC v.1943 64 bit (AMD64)]",
    "platform": "Windows-11-10.0.26200-SP0"
  },
  "ejecuciones": {
    "nksr": {
      "status": "complete",
      "points": 366797,
      "preparation_excluded": true,
      "performance": {
        "wall_s": 205.774260473,
        "cpu_s": 197.1770575,
        "sampled_process_peak_rss_bytes": 4259885056
      },
      "parameters": {
        "implementation": "nv-tlabs/NKSR",
        "version": "1.0.3",
        "torch": "2.7.0+cu128",
        "cuda": "12.8",
        "gpu": "NVIDIA GeForce RTX 4050 Laptop GPU",
        "peak_gpu_allocated_bytes": 1304444928,
        "voxel_size_m": 0.1,
        "chunk_size_m": 12.0,
        "mesh_vertices": 7045268,
        "mesh_faces": 13897119,
        "halo_m": 1.2,
        "total_tiles": 171,
        "empty_tiles": 0,
        "sparse_tiles_skipped": 86,
        "sparse_core_support_points_not_reconstructed": 142,
        "minimum_tile_support": 16,
        "tiling": "Independent overlapping XY tiles, triangle-centroid core crop, seams not welded",
        "sampling": "Uniform by triangle area, common target count; mesh also retained as NPZ"
      }
    },
    "referencia_exacta": {
      "wall_s": 31.6456610999885,
      "cpu_s": 31.0625,
      "sampled_process_peak_rss_bytes": 2410090496
    },
    "rimls": {
      "status": "complete",
      "points": 366797,
      "preparation_excluded": true,
      "performance": {
        "wall_s": 23.149140400026226,
        "cpu_s": 22.984375,
        "sampled_process_peak_rss_bytes": 200105984
      },
      "parameters": {
        "implementation": "MeshLab compute_mls_projection_rimls",
        "version": "2025.7.post1",
        "filterscale": 2.0,
        "projectionaccuracy": 0.0001,
        "maxprojectioniters": 15,
        "sigman": 0.75,
        "maxrefittingiters": 3,
        "tile_m": 12.0,
        "halo_m": 1.2,
        "total_tiles": 171,
        "sparse_tiles": 86,
        "unprojected_sparse_proxy_points": 142,
        "sampling": "Project common voxel proxy onto RIMLS surface defined by shared support"
      }
    },
    "wlop": {
      "status": "complete",
      "points": 366345,
      "preparation_excluded": true,
      "performance": {
        "wall_s": 136.0425632999977,
        "cpu_s": 448.46875,
        "sampled_process_peak_rss_bytes": 136486912
      },
      "parameters": {
        "implementation": "CGAL",
        "version": "6.0.1.post202410241521",
        "iterations": 15,
        "radius_m": 0.6,
        "tile_m": 12.0,
        "halo_m": 1.2,
        "sampling": "CGAL random initialization (no exposed seed); target count approximate after halo crop"
      }
    }
  },
  "rimls_global_abortado": {
    "reason": "Global RIMLS exceeded 16 minutes; same published filter on 176442-support/21513-proxy tile finished in 1.61 seconds. Switching to overlapping tiles.",
    "status": "aborted_without_output",
    "wall_s": 1061.3581113,
    "cpu_s": 1043.796875,
    "process_id": 24804
  }
}
```
