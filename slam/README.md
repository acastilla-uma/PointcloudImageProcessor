# Secuencias RELLIS-3D con Cartographer, SPF y RIMLS

El flujo acepta una secuencia extraída con `imagenes/`, `nubes/`, `correspondencias.csv`, `imu.csv`, `gps.csv` y `resumen.json`. Procesa los pares en orden, sin cargar todas las nubes en memoria. Conserva una sola instancia del modelo SPF. La calibración cámara–LiDAR disponible corresponde únicamente a 00004.

## Preparar WSL una vez

En Ubuntu WSL instala las bibliotecas de compilación:

```bash
sudo apt-get update
sudo apt-get install build-essential cmake ninja-build git pkg-config libeigen3-dev libsuitesparse-dev libgoogle-glog-dev libgflags-dev liblua5.3-dev libprotobuf-dev protobuf-compiler libcairo2-dev libgmock-dev libabsl-dev libboost-iostreams-dev
bash /mnt/c/Users/alexc/Nextcloud/phd-AlexCastilla/code/PointcloudImageProcessor/slam/build_wsl.sh
```

La compilación descarga revisiones fijadas de Cartographer y Ceres en `~/.cache/spf-cartographer`. No requiere ROS ni Docker. `SPF_SLAM_BUILD_ROOT` y `SPF_SLAM_BUILD_JOBS` permiten cambiar el destino y el paralelismo. El registro de versiones queda junto al ejecutable en `driver/build-info.json`. Python en Windows necesita las dependencias SPF existentes, NumPy, Pillow y SciPy; utiliza el entorno que ya ejecuta la inferencia individual.

Para Ubuntu 24, la construcción utiliza Ceres 2.1 con Eigen Sparse, cambia el estándar de compilación de Cartographer a C++14 y conserva sin fatalidad un aviso de Eigen con GCC 13. El adaptador utiliza C++17. Estos ajustes quedan en los archivos de construcción; no sustituyen el algoritmo SLAM.

## Ejecutar desde Windows

Desde la raíz del proyecto:

```powershell
python -m spf_tool.secuencia --input datos_rellys3d/Processed/example_merged --config slam/config.example-merged.cartographer.json --output resultados/secuencia_acumulada
```

El comando completo aplica RIMLS automáticamente al finalizar la acumulación. Antes de iniciar SLAM comprueba que PyMeshLab tenga disponible el filtro y que psutil esté instalado. Se usa el entorno de Python de SPF y se admite la instalación local existente en `.local_deps`; en otro entorno instala las dependencias con `python -m pip install pymeshlab psutil`.

También pueden ejecutarse las tres etapas por separado:

```powershell
python -m spf_tool.trayectoria --input datos_rellys3d/Processed/example_merged --config slam/config.example-merged.cartographer.json --output resultados/trayectoria_rellis
python -m spf_tool.acumular --input datos_rellys3d/Processed/example_merged --trajectory resultados/trayectoria_rellis/trayectoria.csv --output resultados/nubes_acumuladas
python -m spf_tool.postprocesado --input resultados/nubes_acumuladas/filtrada.ply --output resultados/nubes_acumuladas/filtrada_rimls.ply
```

`--distribution` selecciona otra distribución WSL; `--binary` acepta una ruta absoluta del ejecutable dentro de Linux. En la acumulación pueden cambiarse `--checkpoint`, `--calibration` y `--device`. Todas las salidas deben ser nuevas y estar fuera del directorio de entrada. Una interrupción ordinaria por error limpia la salida temporal; un cierre forzado del proceso puede dejar una carpeta provisional con prefijo punto que nunca se considera una salida terminada.

## Resultado y garantías

- `original.ply` y `filtrada.ply`: mismo número de puntos válidos, transformados con la misma pose final de cada captura.
- `diferencia.ply`: dos puntos por modificación SPF; rojo antes, verde después.
- `filtrada_rimls.ply`: nube final reducida y proyectada con RIMLS; se conserva la nube SPF previa en `filtrada.ply`.
- `rimls_informe.json`: firma de la nube de entrada, puntos de soporte y salida, reducción, parámetros, tiempo de pared/CPU y memoria del proceso. En la ejecución independiente el informe se llama como la salida con extensión `.json`.
- `trayectoria.csv`: poses finales del **LiDAR** en `map`, metros, cuaternión XYZW y tiempo entero en nanosegundos. Se calculan después de la optimización final de Cartographer.
- `trayectoria.json`: configuración, revisión del backend, cobertura de sensores, firma de entrada y limitaciones. La acumulación exige este archivo junto al CSV y cobertura exacta de todos los pares seleccionados.
- `gps_enu.csv`: posiciones GPS WGS84 convertidas a ENU con origen en la primera posición válida. En modo diagnóstico este marco es independiente del mapa SLAM.
- `informe.json`: capturas procesadas, recuentos, inferencia, procedencia de la trayectoria y postprocesamiento RIMLS. `nube_final` identifica `filtrada_rimls.ply` en el comando completo.

Los PLY se escriben por bloques. Sólo se publica el directorio completo al terminar RIMLS; si falla se limpia la salida provisional. La firma asocia tablas completas e inventario de nombres/tamaños de capturas; no verifica el contenido byte a byte de imágenes y nubes del mismo tamaño. No edites una secuencia mientras se procesa.

El postprocesamiento calcula centroides de vóxeles de 10 cm como soporte y de 20 cm como semillas de salida; RIMLS proyecta las semillas con bloques XY de 12 m y solape de 1,2 m. Los tamaños de vóxel se ajustan en el comando completo con `--rimls-support-voxel` y `--rimls-output-voxel`, en metros, con `0 < soporte <= salida`. En el comando independiente se llaman `--support-voxel` y `--output-voxel`. Usa normales PCA orientadas hacia +Z y supone terreno 2.5D. En zonas con menos de 16 puntos de soporte conserva las semillas sin proyectarlas y lo registra. Esta geometría no valida los contactos ni las fuerzas del vehículo.

Cartographer utiliza internamente intervalos de 100 ns. Se conservan los timestamps originales para asociar y exportar las capturas; el componente rechaza colisiones de muestras de un mismo sensor en ese intervalo.

## Calibración y límites

La [referencia oficial](https://github.com/unmannedlab/RELLIS-3D) enlaza su [baseline Cartographer](https://github.com/unmannedlab/cartographer), revisión `27c15c92fa43ab221508add8597bdc0517a0cccb`. Consume aceleración y giro en `imu_link`, no el cuaternión de orientación. La adaptación conserva cada scan como nodo para exportar poses exactas. Se aplica `p_imu = T_imu_lidar · p_lidar` con la transformación estática recuperada del bag local; la pose final exportada vuelve al marco LiDAR. No se redondea la rotación ni se sustituye la calibración por una identidad.

La configuración de ejemplo usa los tiempos de cabecera y un límite explícito de huecos IMU de 100 ms; se rechazan huecos mayores. Ese límite es una política de ejecución, no una especificación del sensor. Dos nubes iniciales del ejemplo anteriores a la primera IMU quedan fuera del SLAM; ninguna tiene un par seleccionado. La cobertura de todos los pares sí es obligatoria.

El baseline oficial no utiliza el campo `t` por punto y mantiene cada barrido rígido al tiempo de cabecera. Esta implementación conserva esa limitación. No corrige el desfase físico cámara–LiDAR ni constituye validación métrica del modelo, calibración o mapa.

El baseline oficial tiene `use_nav_sat=false`. El ejemplo conserva GPS en modo `diagnostic`: `tipo_covarianza=0` significa desconocida y no precisión perfecta. Para `gps.mode="fuse"`, la configuración debe declarar `reference_point="imu"`, `reference_source`, `sigma_m` positiva y `noise_source`. Sólo está admitida una solución de posición ya referida al centro IMU; una antena separada requiere corregir previamente su brazo de palanca con una calibración acreditada. La fusión añade restricciones de posición ENU con peso explícito, sin inventar orientación GPS. No actives este modo basándote únicamente en `frame_id=imu_link`.

## Validador anterior

La ejecución local de `example_merged` ha completado 597/597 poses y capturas SPF, con optimización convergente. Los resultados están en `resultados/secuencia_acumulada`: 38.287.276 puntos en original y filtrada, y 6.374.442 en diferencias. `verificacion.json` comprueba cabeceras, tamaños binarios y recuentos. Pasan 53 pruebas automatizadas. La fusión GPS se ha probado por separado con 12 posiciones sintéticas; no valida el GPS real de esta captura.

`python -m spf_tool.slam` sigue disponible para la auditoría del candidato LIO-SAM. `config.rellis.template.json` y `config.example-merged.partial.json` pertenecen a esa auditoría y no son configuraciones de Cartographer. Su estado `no-go` no equivale a un fallo del nuevo backend, que tiene requisitos distintos.
