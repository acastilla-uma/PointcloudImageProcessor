# SPF con RELLIS-3D: herramienta experimental

## Simplificación y reconstrucción para simulación

La comparación de WLOP (CGAL), RIMLS (MeshLab) y NKSR (código oficial NVIDIA) sobre la nube acumulada se documenta en [algorithms/COMPARACION.md](algorithms/COMPARACION.md). Los adaptadores y las métricas se ejecutan con `python -m spf_tool.comparar_superficies`; el informe y los gráficos se generan con `python -m spf_tool.informe_superficies`. Las salidas se guardan en `resultados/comparacion_superficies/`, sin alterar `filtrada.ply`. Se miden reducción, discrepancia geométrica y consultas espaciales; la física del vehículo requiere validación posterior.

## Procesar una secuencia con SLAM, SPF y RIMLS

El flujo estima una trayectoria con Cartographer en WSL, procesa cada par imagen–nube en orden con una sola carga de SPF y acumula los resultados en el mapa común. Al terminar aplica automáticamente RIMLS de MeshLab a la nube filtrada acumulada. Usa la configuración de referencia de los autores de RELLIS-3D, adaptada para funcionar sin ROS. Primero compila el componente siguiendo [las instrucciones de SLAM](slam/README.md).

```powershell
python -m spf_tool.secuencia --input datos_rellys3d/Processed/example_merged --config slam/config.example-merged.cartographer.json --output resultados/secuencia_acumulada
```

La salida contiene `original.ply`, `filtrada.ply`, `diferencia.ply`, la nube final reducida `filtrada_rimls.ply`, `rimls_informe.json`, `trayectoria.csv`, `trayectoria.json`, `gps_enu.csv` e `informe.json`. El informe RIMLS registra puntos, reducción, tiempo y memoria; el informe general identifica la nube final. Se conserva `filtrada.ply` antes del postprocesamiento. Se selecciona una sola imagen por nube —la más cercana en tiempo— y se conserva el orden temporal. La salida debe ser nueva; un fallo elimina la salida provisional. No se modifican las entradas.

RIMLS usa soporte de 10 cm y muestreo de salida de 20 cm, configurables mediante `--rimls-support-voxel` y `--rimls-output-voxel` (metros). La reducción procede del muestreo por vóxeles y RIMLS proyecta esos puntos sobre la superficie estimada. Requiere PyMeshLab y psutil en el entorno de Python; también reconoce la instalación existente en `.local_deps`. Las normales se orientan hacia +Z, bajo el supuesto de terreno 2.5D. Consulta los detalles en [SLAM](slam/README.md).

La configuración suministrada corresponde al montaje de `example_filtered.bag`, secuencia 00004. El SLAM usa aceleración y giro de la IMU y las nubes LiDAR. **El GPS se exporta como diagnóstico ENU y no se fusiona por defecto**: esta captura declara incertidumbre desconocida y el repositorio oficial no confirma la referencia física de la posición INS. La fusión opcional exige esa referencia y un ruido explícitos. Como en el baseline oficial, cada nube se transforma al tiempo de su cabecera: no se compensa el movimiento dentro del barrido. Consulta [configuración, ejecución por etapas y límites](slam/README.md).

## Extraer y sincronizar un bag de RELLIS-3D

Usa un bag ROS 1 **full-stack merged** que incluya imagen, LiDAR, IMU y GPS. El paquete oficial «synced» solo contiene imagen, información de cámara y nube; no incluye IMU ni GPS. Los datos split deben combinarse previamente en un solo bag. Consulta los [topics y tipos oficiales de RELLIS-3D](https://github.com/unmannedlab/RELLIS-3D#ros-bag-raw-data).

```powershell
python -m pip install numpy pillow scipy
python spf_tool/extraer_bag.py ruta/secuencia.bag salida/secuencia --max-difference-ms 100
```

La carpeta de salida debe estar vacía. Se generan `imagenes/*.png` (RGB interpolado de Bayer RGGB8), `nubes/*.npy` (arrays estructurados con todos los campos PointCloud2), `imu.csv`, `gps.csv`, `correspondencias.csv` y `resumen.json`. Los CSV de sensores conservan las medidas originales, sus covarianzas y marcas temporales; el CSV de correspondencias enlaza cada imagen con la nube, IMU y GPS más cercanos mediante rutas e IDs. La diferencia en milisegundos es **sensor menos imagen**: si supera la tolerancia, la asociación queda vacía. Una misma medición puede reutilizarse; no se interpola, compensa movimiento ni asegura sincronización física entre relojes. Revisa los desfases y el estado GPS antes de utilizar los datos.

Por defecto se utilizan `/pylon_camera_node/image_raw`, `/os1_cloud_node/points`, `/vectornav/IMU` y `/vectornav/GPS`. Se pueden cambiar con `--image-topic`, `--lidar-topic`, `--imu-topic` y `--gps-topic`, respectivamente. El lector admite bloques sin compresión y bz2, y el formato de imagen Bayer RGGB8; no admite LZ4 ni otros formatos de imagen. Procesa un bag por ejecución y exige que existan los cuatro topics con datos. La lectura y descompresión se realizan por bloque, por lo que los bloques grandes requieren memoria suficiente.

## Crear las tres nubes de puntos

Con el archivo `.bag` ya extraído, indica una imagen de la secuencia RELLIS-3D `00004`. El programa busca automáticamente su nube asociada en `datos_extraidos/correspondencias.csv`, proyecta los puntos, ejecuta SPF y genera las tres nubes en coordenadas del LiDAR (metros):

```powershell
python spf_tool/nubes.py --image datos_extraidos/imagenes/1581791701308598686.png --output resultados/tres_nubes
```

- `original.ply`: puntos XYZ válidos de la nube de entrada.
- `filtrada.ply`: conserva los puntos originales salvo los visibles que el modelo selecciona para corregir. Cada punto corregido se desplaza en su rayo de cámara hasta la distancia estimada.
- `diferencia.ply`: posiciones originales de los puntos modificados en rojo y sus posiciones estimadas en verde. Contiene solo puntos modificados; no es una clasificación de plantas.
- `informe.json`: cantidad de puntos y datos de ejecución.

Los archivos PLY contienen coordenadas XYZ (y colores para la diferencia); los demás campos originales de la nube `.npy` no se exportan. Los puntos fuera del campo de cámara, ocluidos por otro punto en el mismo píxel o con predicción inválida se conservan. Para pasar una nube distinta explícitamente, añade `--cloud ruta/nube.npy`. Las imágenes deben ser de 1920 × 1200 y la calibración e intrínsecos corresponden al bag `00004`; no usar estos parámetros para otras capturas sin comprobarlos. La nube corregida es una estimación, no una medición del suelo. La calibración no está validada métricamente y el desfase imagen–LiDAR afecta al resultado.

Abre los `.ply` con CloudCompare u otro visor compatible. Los pesos y configuraciones oficiales deben estar en `pesos/`, y la calibración descargada en `calibracion/extrinseca`.

## Estado verificado el 3 de noviembre de 2026

El repositorio oficial se ha clonado en `upstream` en la revisión `d41c8fbafee3aeb61e75296578c379e5eb475efc`. La GPU detectada es NVIDIA GeForce RTX 4050 Laptop, 6.141 MiB, controlador 610.60. Windows tiene Python 3.12.10; no se habían encontrado PyTorch ni torchvision en la instalación de Python examinada. La inferencia se ha ejecutado en este equipo con CUDA. La versión CUDA que muestra `nvidia-smi` es la compatibilidad del controlador, no prueba que PyTorch CUDA esté instalado.

Los autores publican una [carpeta de modelo](https://drive.google.com/drive/folders/1N1dHvVLqcGxWwW_Jcsr1a0xgog58q9Xg) con `ModelConfig.yaml`, `TrainConfig.yaml` y `UnetAdaptiveBins_latest.pt` (868.469.525 bytes). Los archivos se han descargado y el checkpoint se ha ejecutado en una prueba con una proyección provisional. El modelo usa EfficientNet-B5, con cuatro canales y dimensiones 500 × 720, y la construcción original puede descargar código y pesos adicionales mediante Torch Hub. La configuración oficial declara Python 3.8, PyTorch >=1.10, torchvision, CuPy y otras dependencias. Consulta las [instrucciones originales](https://github.com/leggedrobotics/semantic_front_end_filter). El proyecto es GPL-3.0 o posterior.

## Instalación en Windows PowerShell

Con Python 3.12 instalado, ejecuta desde la carpeta del proyecto:

```powershell
python -m pip install torch==2.3.1 torchvision==0.18.1 --index-url https://download.pytorch.org/whl/cu121
python -m pip install "numpy<2" pillow matplotlib ruamel.yaml simple-parsing msgpack
python -m pip install -e ./upstream
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

La combinación con Python 3.12 es una adaptación del entorno original basado en Python 3.8 y requiere validación con el modelo y sus pesos. La construcción original utiliza Torch Hub y carga archivos serializados: utiliza únicamente código y pesos de confianza. Puede necesitar conexión para descargar el modelo base.

Descarga **toda** la carpeta oficial de modelo y coloca sus tres archivos juntos, por ejemplo `pesos/UnetAdaptiveBins_latest.pt` y `pesos/ModelConfig.yaml`. Los pesos se descargan por separado. En la primera ejecución puede ser necesaria conexión para el modelo base. La inferencia se ha probado en CUDA con los pesos oficiales y una proyección cuya calibración aún no está verificada.

## Datos y límites importantes

RELLIS proporciona [descargas de imágenes y etiquetas](https://github.com/unmannedlab/RELLIS-3D#image-download), además de datos LiDAR y calibraciones; el paquete público de ejemplos ya se ha descargado en `datos_ejemplo`. Usa etiquetas de `pylon_camera_node_label_id`, no las visualizaciones RGB de `label_color`. Las imágenes y etiquetas deben corresponder al mismo fotograma.

El modelo original no es un segmentador de las 20 clases RELLIS: sus dos canales de máscara representan la tarea de superficie de apoyo/obstáculo. El canal 1 es el seleccionado para aplicar profundidad estimada por la red en el código de evaluación. Las etiquetas RELLIS son clases de objetos y terrenos, no etiquetas de geometría de superficie de apoyo. Por ejemplo, hierba puede ocultar tanto suelo como obstáculos. **No existe un mapeo automático validado** y los valores de IoU por clase RELLIS no se pueden obtener de esta salida. Una agregación de IDs solo permite una comparación binaria aproximada y depende de hipótesis explícitas; no es el benchmark semántico RELLIS ni una evaluación geométrica de superficie de apoyo. Se deben ignorar clases inciertas y documentar las decisiones.

La red publicada recibe RGB más una imagen de distancia de nube de puntos proyectada. El cargador original usa distancia euclídea en metros, cero donde no hay punto, y aplica normalización `[0.387, 0.394, 0.404, 0.120]` y desviaciones `[0.322, 0.32, 0.30, 1.17]`. `--depth` acepta un `.npy` bidimensional alineado con RGB, con esa convención y sin valores negativos o no finitos. El flujo de tres nubes proyecta los puntos del bag de la secuencia 00004 y conserva el punto más cercano a la cámara por píxel; no compensa movimiento ni resuelve todas las oclusiones entre sensores. El cargador original no redimensiona: prepara RGB y profundidad juntos a 720 × 500 (ancho × alto), conservando la geometría y calibración. Las etiquetas deben prepararse con la misma transformación, usando vecino más próximo para IDs. No cambies el tamaño de una proyección dispersa sin volver a proyectar los puntos. La opción `--rgb-only-experimental` usa profundidad cero; es una entrada incompleta, fuera de la configuración entrenada, y sus resultados no prueban el rendimiento original.

## Uso

```powershell
python spf_tool/cli.py --image datos/frame.png --depth datos/distancia.npy --checkpoint pesos/UnetAdaptiveBins_latest.pt --output resultados/uno
```

En ausencia de profundidad, solo como experimento explícito:

```powershell
python spf_tool/cli.py --image datos/frame_720x500.png --rgb-only-experimental --checkpoint pesos/UnetAdaptiveBins_latest.pt --output resultados/rgb
```

Para calcular métricas, aporta además `--label datos/etiqueta_ids.png --mapping datos/mapeo.json`. El JSON debe contener dos listas disjuntas de IDs enteros bajo las claves `"0"` y `"1"`. Los demás IDs quedan ignorados; debes justificar las clases elegidas y la correspondencia de cada canal con la tarea que evalúas. El ejemplo incluido `datos_ejemplo/mapeo_prueba.json` es **arbitrario y únicamente verifica cálculos**, no es un mapeo científico. La matriz tiene filas de etiqueta y columnas de predicción. IoU es intersección/unión; una clase sin unión se informa como `null` y se excluye de la media. La evaluación es por imagen y no sustituye la agregación sobre un conjunto de prueba.

Se generan `prediccion_ids.png` (IDs 0/1), `superposicion.png`, `distribucion.png`, `distancia_estimada.npy`, `distancia_filtrada.npy`, `distancia_filtrada.png` e `informe.json`; con etiqueta y mapeo también `matriz_confusion.png`. La distancia filtrada usa la estimación del modelo en clase 1 y la distancia LiDAR de entrada en clase 0, como en el código de entrenamiento original. Los `.npy` conservan los valores sin recortes. Los píxeles ignorados se contabilizan en el informe. `--device cpu` o `--device cuda` permiten seleccionar dispositivo.

## Prueba realizada

Se ejecutó el pipeline de informes con la imagen real `frame000000-1581624652_750.jpg` (1920 × 1200), su etiqueta real de IDs y una predicción **sintética de ceros**. Se asignaron arbitrariamente los IDs 3 y 4 a las clases binarias 0 y 1 exclusivamente para probar el código; los demás píxeles se ignoraron. El resultado está en `resultados_prueba/`: 893.216 píxeles evaluados, 1.410.784 ignorados y matriz `[[419826, 0], [473390, 0]]`. Los IoU de 0,4700 y 0,0 son solo comprobaciones aritméticas sobre esta máscara artificial: **no son resultados del modelo**. Para reproducir:

```powershell
python spf_tool/cli.py --image datos_ejemplo/Rellis_3D_image_example/pylon_camera_node/frame000000-1581624652_750.jpg --prediction datos_ejemplo/prediccion_sintetica.png --label datos_ejemplo/Rellis_3D_image_example/pylon_camera_node_label_id/frame000000-1581624652_750.png --mapping datos_ejemplo/mapeo_prueba.json --output resultados_prueba
```

Se ha ejecutado una inferencia con los pesos oficiales y la imagen preparada en `datos_preparados/ejemplo`; el resultado está en `resultados/uno`. La grabación corresponde a la secuencia 00004 según el índice oficial de imágenes y se ha usado la calibración de esa secuencia. Queda pendiente su validación métrica, por lo que el resultado no constituye una evaluación validada. La ejecución más reciente está en `resultados/ejecucion_completa`.
#   P o i n t c l o u d I m a g e P r o c e s s o r  
 