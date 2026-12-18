# Mapa semántico LiDAR–RGB en C++

El pipeline procesa example_merged de RELLIS-3D y genera un mapa PLY etiquetado. La cámara aporta las clases y el LiDAR aporta las coordenadas medidas. La IMU ayuda al registro LiDAR y el GPS puede añadir restricciones horizontales. El voxelizado opcional se aplica al mapa final.

## Modelo semántico

Se selecciona **Mask2Former con Swin-S**, entrenado por Pascual-Hernández et al. con RELLIS-3D y GOOSE, la ontología reducida común y aumento fuerte. El 79 % es el mIoU de validación indicado en el nombre del checkpoint. Es el valor más alto de los checkpoints publicados en esa misma configuración. Este criterio no implica que el modelo gane todos los experimentos del artículo.

- [Artículo, DOI 10.1016/j.eswa.2026.132656](https://doi.org/10.1016/j.eswa.2026.132656)
- [Checkpoint oficial y SHA-256](https://huggingface.co/roboticslaburjc-org/cross-dataset-visual-offroad-segmentation/blob/main/combo-reduced-strong_aug/mask2former_swin-s_8xb2-90k_cityscapes-512x1024-epoch%3Depoch%3D22-step%3Dstep%3D39261-val_miou%3Dval_miou%3D0.79.pt)

El exportador verifica el SHA-256 antes de abrir el checkpoint oficial. Usa la normalización del modelo y, por defecto, redimensiona RGB a 1024 × 640, que conserva la relación de aspecto de example_merged. Calcula la máscara al tamaño original después de interpolar las puntuaciones de las clases. La resolución de red es una decisión de despliegue y se puede cambiar al exportar. No se han reproducido las métricas del artículo en este replay.

Las clases se exportan desde los metadatos del modelo si incluyen nombres y colores para todos los índices. Si faltan, se mantienen los IDs de salida con nombres genéricos. --ontology acepta el JSON de la ontología exacta del checkpoint en el formato de PerceptionMetrics, con cada nombre asociado a un objeto que contiene idx y rgb. El valor 255 se reserva para puntos sin observación.

### Preparar el modelo una vez

La exportación necesita un entorno OpenMMLab compatible con el checkpoint completo de Python. Una combinación para preparar el entorno es MMSegmentation 1.2.2, MMDetection 3.3.0, MMEngine 0.10.x y MMCV 2.1.0 con sus operadores. Instala una distribución de PyTorch compatible con el paquete MMCV de tu sistema. Para el replay C++ basta LibTorch, y el dispositivo elegido debe coincidir con el de exportación.

~~~bash
python -m pip install openmim
mim install "mmengine>=0.10,<1" "mmcv==2.1.0"
python -m pip install "mmsegmentation==1.2.2" "mmdet==3.3.0" ftfy
~~~

~~~powershell
python pipeline_cpp/tools/export_mask2former.py --device cuda --output pipeline_cpp/runtime/mask2former_swin_s_cuda.ts
~~~

Sin --checkpoint, el exportador descarga el archivo oficial de Hugging Face. Para exportar desde una descarga local, indica --checkpoint con su ruta. Para CPU, usa --device cpu y el nombre mask2former_swin_s_cpu.ts. El exportador verifica la máscara exportada contra la inferencia PyTorch y valida que la salida conserva el tamaño de la cámara.

## Ejecutar y medir

Desde la raíz de PointcloudImageProcessor:

~~~powershell
python -m pip install numpy psutil matplotlib
python pipeline_cpp/evaluar.py --frames 30 --device cuda --voxel 0.20
python pipeline_cpp/evaluar.py --help
~~~

El evaluador usa CMake y Ninja, y prepara Visual Studio en Windows. Si falta el TorchScript, intenta exportarlo. Si se exportó en otro equipo, indica --model con la ruta correspondiente. En Linux utiliza --torch-prefix para indicar LibTorch cuando CMake no puede encontrarlo por defecto. También necesitas Eigen y libpng de desarrollo. En Windows se reutiliza el PyTorch y Eigen locales cuando están disponibles.

| Parámetro | Efecto |
| --- | --- |
| --frames N / --start N | Cantidad de capturas e índice inicial. --frames 0 usa toda la secuencia disponible. |
| --max-skew-ms MS | Tolerancia imagen–LiDAR. |
| --model RUTA / --device cpu o cuda | TorchScript exportado y dispositivo del replay. |
| --voxel M | Tamaño de celda en metros. Cero conserva todos los puntos. |
| --use-gps / --gps-lever-arm X Y Z / --gps-sigma M | Activa restricciones GPS horizontales, brazo en marco IMU y sigma de respaldo. |
| --repetitions N / --warmup N / --target-hz HZ | Repeticiones, calentamiento y presupuesto de latencia. |
| --samples N | Capturas de la primera ejecución que se muestran en el informe. Por defecto 3, repartidas por la secuencia. Con 0 se desactiva. |
| --reference-trajectory RUTA | Trayectoria LiDAR de referencia para calcular la discrepancia tras alinear por timestamp. |

### Salidas y geometría

- mapa.ply incluye XYZ, ID y color semántico. El registro ICP y la composición usan las coordenadas originales del LiDAR.
- clases.tsv contiene los IDs, los nombres y la paleta utilizada. La proyección usa intrínsecos, distorsión y extrínsecos, y solo etiqueta el punto más cercano por píxel. Los puntos ocluidos o fuera de la imagen quedan como desconocidos.
- El vóxel se coloca en el centroide de sus puntos y recibe la clase más votada entre observaciones conocidas. Empates y vóxeles sin observaciones quedan como desconocidos.
- trayectoria.csv contiene pose, sincronización, diagnóstico ICP y tiempos por captura. resumen.json contiene métricas nativas y el SHA-256 del checkpoint.
- informe_evaluacion.html y metricas.json añaden el análisis, la distribución multiclase y los tiempos y recursos observados.
- El informe incluye la imagen RGB, la máscara y su superposición, con la paleta de clases y su cobertura por píxeles. Las vistas se generan a partir de las máscaras que produjo el propio replay. Las muestras se conservan en muestras_rgb_ids.bin, y su escritura se registra por separado dentro del tiempo de replay.

La calibración incluida corresponde a la secuencia RELLIS 00004. El replay trata cada barrido como rígido. El SLAM es local, con ICP sobre un submapa, predicción IMU y sin cierre de bucle. El GPS de ejemplo declara covarianza desconocida y conviene tratar cualquier prueba con brazo o sigma supuestos como experimental. Los informes previos a este cambio corresponden al modelo anterior. Los tiempos de Mask2Former y la ejecución ARM64 en Jetson Nano requieren una prueba con el checkpoint exportado.
