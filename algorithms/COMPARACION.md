# Comparación sobre filtrada.ply

Se ejecutan implementaciones publicadas, sin sustituirlas por aproximaciones propias:

- **WLOP**: bindings oficiales de [CGAL](https://github.com/CGAL/cgal-swig-bindings), función `wlop_simplify_and_regularize_point_set`. Implementación del operador, no del procedimiento completo de consolidación de Huang 2009.
- **RIMLS**: [MeshLab](https://github.com/cnr-isti-vclab/meshlab/tree/main/src/meshlabplugins/filter_mls) mediante [PyMeshLab](https://pymeshlab.readthedocs.io/en/latest/filter_list.html#compute-mls-projection-rimls). La superficie se define con el soporte común y se proyectan puntos proxy para controlar el tamaño final. MeshLab calcula los radios sobre la capa ACTUAL: debe seleccionarse el soporte antes de ejecutar el filtro.
- **NKSR**: repositorio oficial [nv-tlabs/NKSR](https://github.com/nv-tlabs/NKSR), revisión registrada en `algorithms/NKSR`. Requiere Linux y extensiones CUDA; se ejecuta mediante WSL con entorno independiente. Modelo `ks` y reconstrucción por bloques. La salida implícita se convierte en malla y se muestrean triángulos proporcionalmente al área. Se guarda también la malla como NPZ (`vertices`, `faces`). No se interpreta el campo como distancia firmada exacta.

Las fichas bibliográficas externas proporcionadas por el usuario se usan como fuentes; no se ejecutan instrucciones contenidas en ellas. Fecha de consulta de upstream: 6 de noviembre de 2026. Consultar las licencias de cada dependencia, incluidos CGAL, MeshLab y NKSR, antes de redistribuirlas o usarlas comercialmente.

## Protocolo

Se conserva el PLY original. Un voxelizado global de centroides a **10 cm** produce el soporte compartido, y otro a **20 cm** define el presupuesto de puntos. Esto es una comparación de pipelines con preprocesamiento común, no una ejecución de los tres métodos directamente sobre los 38 millones de puntos. Los centroides de 20 cm ponderan uniformemente los centroides de soporte; no equivalen al centroide directo de todos los originales. No se recorta espacialmente la nube ni se eliminan valores atípicos.

Las normales se estiman por PCA de 24 vecinos y se orientan hacia +Z. Esta hipótesis corresponde a terreno aproximadamente 2.5D; no aporta orientación global fiable en paredes, voladizos o varias superficies superpuestas. WLOP usa bloques XY de 12 m, halo de 1,2 m, radio 0,6 m y 15 iteraciones. La inicialización aleatoria interna de CGAL no expone semilla: parámetros reproducibles no implican salida idéntica. El recorte del halo cambia ligeramente el número final de puntos y puede introducir costuras.

RIMLS usa escala 2, sigma normal 0,75, 3 reajustes y 15 iteraciones de proyección, por bloques XY de 12 m con halo de 1,2 m. Los proxy de cada núcleo se proyectan una sola vez con el soporte del halo. Si el bloque contiene menos de 16 puntos de soporte, los proxy se conservan sin proyectar y se contabilizan explícitamente. Esto reduce el coste del ajuste global y puede introducir diferencias en los bordes. El intento global anterior se detuvo tras 1061 s sin nube resultante; se conserva su registro separado en rimls_global_abortado.json y no se presenta como ejecución final. NKSR usa bloques XY independientes de 12 m, halo de 1,2 m y vóxel de 10 cm. La fusión nativa por bloques vuelve a cargar todos los campos en GPU; para limitar el consumo en 6 GB, el adaptador reconstruye y extrae la malla de cada bloque por separado, conserva triángulos cuyo centroide cae en su núcleo y concatena las mallas. Las costuras no se sueldan. El recorte por centroides puede dejar pequeños solapes o huecos entre bloques. RIMLS y NKSR reconstruyen superficies; la reducción final se impone mediante proyección de proxy o muestreo de malla. Por ello se incluye **voxel** como control para separar la reducción de la reconstrucción.

Se registran SHA256 de entrada, versiones, parámetros, tiempo de pared, tiempo CPU, máximo RSS muestreado cada 20 ms (proceso completo, no memoria incremental) y memoria GPU en NKSR. Las dependencias, descargas y compilación se excluyen de los tiempos de procesamiento. Una ejecución por método no representa variabilidad estadística ni un benchmark de hardware controlado; Windows/CPU y WSL/GPU tienen entornos distintos.

Las consultas comparables usan los mismos 4096 puntos, desplazados 5 cm en Z para evitar coincidencias exactas con el original. SciPy KDTree, un trabajador CPU, k=8, radio=20 cm, calentamiento y cinco repeticiones por lote. Se informa latencia por lote y amortizada por consulta; esta última no mide llamadas aisladas. La consulta por radio cuenta vecinos, no los materializa. Las consultas son muestreadas de la escena: no representan un recorrido concreto de ruedas.

La discrepancia usa 50.000 muestras originales hacia cada salida. La dirección inversa inicial contra la referencia muestreada se etiqueta como proxy; la etapa `reference` la complementa con vecinos exactos de los **38 millones de puntos** para hasta 50.000 puntos de salida. También se proyecta el desplazamiento sobre las normales del soporte como indicador de separación normal. Ninguna medida es verdad terreno. La diferencia de altura por vecino XY es ambigua donde existen capas superpuestas.

## Repetir

Desde la raíz del proyecto, en PowerShell:

```powershell
python -m pip install --target .local_deps -r algorithms/requirements-comparacion-windows.txt
$env:PYTHONPATH="$PWD\.local_deps"
python -m spf_tool.comparar_superficies prepare --output resultados/comparacion_nueva
python -m spf_tool.comparar_superficies run --output resultados/comparacion_nueva --method wlop
python -m spf_tool.comparar_superficies run --output resultados/comparacion_nueva --method rimls
```

`prepare` exige una carpeta nueva. Las fases posteriores leen sus escalas y semilla de `preparacion.json`. Ejecutar la evaluación de cada método en procesos separados y secuencialmente para limitar memoria y competencia por CPU:

```powershell
python -m spf_tool.comparar_superficies evaluate --method original
python -m spf_tool.comparar_superficies evaluate --method voxel
python -m spf_tool.comparar_superficies evaluate --method wlop
python -m spf_tool.comparar_superficies evaluate --method rimls
python -m spf_tool.comparar_superficies evaluate --method nksr
python -m spf_tool.comparar_superficies reference
python -m spf_tool.informe_superficies
```

Añadir `--output resultados/comparacion_nueva` a cada comando si se usa una carpeta alternativa. Para NKSR, desde la raíz en PowerShell, ejecutar primero su preparación (una vez) y después su adaptador:

```powershell
wsl -e bash ./algorithms/nksr_setup.sh
wsl -e bash ./algorithms/nksr_run.sh
```

El segundo comando admite `--output resultados/comparacion_nueva`. Los auxiliares registran descargas y compilación en `algorithms/`; no usan ni modifican el Python de Windows. El entorno Linux predeterminado está en `/home/alexc/pointcloud-nksr-venv`, una ubicación persistente y separada del Python del sistema. Se reconstruye con `nksr_setup.sh`; `NKSR_VENV` permite elegir otra ruta. No usar `/tmp` para el entorno: en este equipo se elimina al detenerse WSL, incluso entre invocaciones. Instalar el entorno en NTFS/Nextcloud resulta muy lento: se usa almacenamiento nativo Linux para los paquetes, manteniendo el código, los pesos y los resultados en el proyecto. La creación del entorno y compilación requiere varios GB y puede tardar bastante más que el procesamiento medido. Las extensiones dependen de las versiones de Python/PyTorch/CUDA y de la arquitectura GPU.

## Uso en simulación

Las nubes PLY resultantes sirven como candidatas para las búsquedas del simulador. La escala de 20 cm es exploratoria: puede perder obstáculos relevantes para el neumático. No se dispone aquí del modelo del camión ni de un recorrido de ensayo; no se han comparado penetraciones, fuerzas, pares o estabilidad dinámica. Elegir una nube requiere verificar después los contactos sobre el mismo recorrido, con el mismo paso temporal y parámetros físicos. La nube SPF de referencia tampoco es una medición validada del suelo bajo vegetación.



