# Film Attractor Analyzer

> Un conjunto de herramientas en Python para extraer los "atractores extraños" del estilo cinematográfico a través del análisis del ritmo, color, movimiento y narrativa de una película.

![Status](https://img.shields.io/badge/Status-Active_Development-brightgreen)
![Python](https://img.shields.io/badge/Python-3.13-blue)
![License](https://img.shields.io/badge/License-MIT-green)

## Acerca del Proyecto

**`film-attractor-analyzer`** es el motor de análisis backend para un proyecto de visualización de datos en el campo de la **Cultural Analytics**. Su propósito es deconstruir un archivo de video en un conjunto de datos cuantitativos, aplicando técnicas de visión por computador y procesamiento de señales para extraer la "huella digital" o el "ADN" de una obra cinematográfica.

Inspirado en la **Teoría del Caos** y el **Teorema de Takens**, este script analiza múltiples dimensiones de una película para generar una serie de "tokens" a lo largo del tiempo.

El sistema procesa el video plano por plano y genera un archivo **Parquet** (`.parquet`) altamente optimizado, diseñado para ser consumido por herramientas de ciencia de datos (Polars, Pandas) o frontends de visualización.

## Características Principales

Este motor convierte archivos de video en datos estructurados multidimensionales:

### 1. 📈 Análisis de Ritmo
Utiliza `PySceneDetect` para realizar una detección de cortes precisa, generando una línea de tiempo exacta de la estructura de montaje de la película.

### 2. 🎨 Topología de Color (CIELAB)
A diferencia de los histogramas tradicionales, este proyecto utiliza el espacio de color **CIELAB** para un análisis topológico perceptualmente uniforme:
*   **L (Luminosidad):** Analiza la estructura de iluminación ("chiaroscuro") de la película.
*   **a (Eje Verde-Rojo) & b (Eje Azul-Amarillo):** Captura la cromática pura independientemente de la iluminación, permitiendo detectar ciclos de color complejos y atmósferas.
*   **Entropía Perceptual:** Mide la complejidad visual basada en la luminosidad real percibida por el ojo humano.
*   **Rango Dinámico de Color:** Cuantifica la varianza cromática interna de cada plano.

### 3. 👁️ Análisis Visual y Movimiento
*   **Movimiento Promedio:** Flujo óptico para medir la "energía cinética" de cada plano.
*   **Tamaño de Plano (Shot Size):** (Experimental) Detección de rostros para estimar si un plano es un primer plano, plano medio o plano general.
*   **Estructura (Hough):** (En desarrollo) Detección de prevalencia de líneas rectas vs. orgánicas.

## Primeros Pasos

### Prerrequisitos

*   **Python 3.13**
*   **Git**
*   **`uv`:** Un gestor de paquetes de Python extremadamente rápido. (`pip install uv`)
*   **FFmpeg:** Requerido por las librerías de video.
    *   macOS: `brew install ffmpeg`
    *   Linux: `sudo apt update && sudo apt install ffmpeg`

### Instalación

1.  **Clona el repositorio:**
    ```sh
    git clone https://github.com/manugarciat/film-attractor-analyzer.git
    cd film-attractor-analyzer
    ```

2.  **Configura el entorno con `uv`:**
    ```sh
    uv sync --frozen --python 3.13
    ```

## Catálogo DuckDB

El [manual del catálogo](docs/catalog.md) documenta el registro explícito de Parquet y SRT,
la reconstrucción desde manifiestos y las consultas de solapamiento. Es independiente de la API.

## Preparación del video

Desde data/raw como directorio de entradas, ejecutar en la raíz del repositorio
`uv run python preprocess.py --video original.mp4`. La salida original_processed.mp4 usa H.264
y AAC, limita el ancho a 640 sin ampliar y conserva la proporción con altura par.
Se sobrescribe una salida existente. --crop añade una pasada completa y usa la última
propuesta de cropdetect. Revisar el encuadre antes de comparar métricas entre videos.

El color LAB se calcula a 320 píxeles de ancho. Hough usa longitudes fijas en píxeles.
Mantener la escala y el paso de muestreo al comparar resultados. La métrica avg_motion
actual incluye la transición desde el fotograma anterior al inicio de cada plano salvo
el primero. Considerarla una mezcla de cambio de plano y movimiento interno.

## Ejecución local en Windows

Desde la raíz del repositorio, con FFmpeg en PATH y uv instalado, usá Python 3.13.
La versión de GUDHI fijada en uv.lock tiene wheel de Windows para CPython 3.13.
El Justfile usa zsh. En PowerShell se puede ejecutar cada etapa directamente.

```powershell
uv sync --frozen --python 3.13
New-Item -ItemType Directory -Force data/raw | Out-Null
# Copiar el archivo piloto.mp4 en data/raw antes de continuar.
uv run python src/main.py --video piloto.mp4 --save-keyframes
uv run python generate_embeddings.py --input data/processed/piloto.parquet --columns avg_L avg_a avg_b --dim 3 --delay 2
uv run uvicorn src.server:app --host 127.0.0.1 --port 8000
```

El servidor lee archivos Parquet locales. Al arrancar crea data/processed si falta.
Verificá /health y /files. Si /files devuelve una lista vacía, comprobá que se creó el Parquet.
La API publica el contenido de data/processed en /static. Reservá ese directorio para resultados.

### Contrato de análisis

- El argumento --video es relativo a data/raw. El detector AdaptiveDetector usa umbral 3.0 por defecto.
- Cada fila corresponde a un plano numerado desde cero. start_time, end_time y duration están en segundos.
- El muestreo visual usa --frame-step 15 por defecto. La extracción de keyframes y el análisis de rostros requieren --save-keyframes.
- La salida predeterminada es data/processed/<nombre>.parquet. --output cambia el archivo de métricas.
  Los JPG siguen en data/processed/<nombre>_keyframes. Repetir el nombre puede sobrescribir resultados.
- Los SRT junto al video no se importan automáticamente. El servidor solo enumera Parquet.
- Para N planos, F columnas, dimensión m y retardo t en planos, el embedding multivariado tiene
  N − (m − 1)t filas y F × m componentes. La fila i empieza en el plano i. Sin --dim se usa m = 1
  en el caso multivariado. El generador no estandariza las columnas antes de apilarlas.
- Los nombres de archivo se usan para inferir metadatos. Las variables con guiones bajos pueden
  aparecer separadas en /files. Consultá los campos reales con /data/piloto.parquet?limit=1.
  Para elegir columnas repetí el parámetro columns, por ejemplo ?columns=duration&columns=avg_L.

## Uso

### 1. Análisis de Película (`src/main.py`)
Este es el script principal. Procesa un video y genera un archivo Parquet.

```sh
# Ejecución básica
uv run python src/main.py --video "mi_pelicula.mp4"

# Opciones avanzadas
uv run python src/main.py --video "mi_pelicula.mp4" --frame-step 10 --save-keyframes
```

*   `--video`: Nombre del archivo en `data/raw/` (o ruta absoluta).
*   `--output`: (Opcional) Ruta de salida personalizada.
*   `--frame-step`: Cada cuántos frames analizar (mayor = más rápido, menor = más preciso).
*   `--save-keyframes`: Guarda una imagen representativa (JPG) de cada plano detectado.

### 2. Visualización Rápida (`visualize.py`)
Genera histogramas de todas las métricas extraídas para una inspección rápida.

```sh
uv run python visualize.py --input "data/processed/mi_pelicula.parquet"
```

### 3. Embeddings y TDA (`generate_embeddings.py`)
Genera "Time-Delay Embeddings" o nubes de puntos multivariantes (ej. CIELAB) y realiza Análisis Topológico de Datos (TDA).

```sh
# Delay Embedding (Univariante)
uv run python generate_embeddings.py --input data/processed/film.parquet --column avg_hue --dim 3 --delay 2 --run-tda

# Análisis Multivariante (ej. Color Lab)
uv run python generate_embeddings.py --input data/processed/film.parquet --columns avg_L avg_a avg_b --run-tda --tda-method alpha

# Reducción PCA (High Dim -> 3D)
uv run python generate_embeddings.py --input data/processed/film.parquet --column avg_hue --dim 10 --delay 2 --pca
```

Salidas (`data/embeddings/`):
*   `*_embedding.parquet`: Nube de puntos original.
*   `*_pca3.parquet`: Nube de puntos reducida por PCA (si se usa --pca).
*   `*_diagram.png`: Diagrama de persistencia (Barcode/Diagram).
*   `*_persistence.parquet`: Intervalos de persistencia (Birth, Death) para análisis posterior.

## 4. Automation & API

### Recetas opcionales con just y zsh
El proyecto incluye un `Justfile` para automatizar flujos comunes.

```bash
# Ver todos los comandos disponibles
just --list

# 1. Iniciar servidor API (Local)
just serve

# 2. Pipeline Completo: Video -> Parquet -> TDA (Multivariante + PCA)
just full-analysis mulholland_drive.mp4
```

### Recetario de Comandos `just`

Aquí tienes ejemplos detallados de lo que puedes hacer:

#### 1. Ingesta de Video
Extrae métricas de un video crudo (`data/raw/`) y genera el Parquet (`data/processed/`).
```bash
just analyze-video mi_pelicula.mp4
```

#### 2. Embeddings Simples (Delay Embedding)
Genera un atractor de Lorenz o similar usando una sola variable (ej. `avg_hue`).
```bash
# Sintaxis: just embed [input] [col] [dim] [delay]
just embed data/processed/film.parquet avg_hue 3 2
```

#### 3. Topología de Color (Multivariante)
Analiza la estructura del espacio de color (Lab) usando el Complejo Alpha. Ideal para ver ciclos de color.
```bash
just analyze-color data/processed/film.parquet
```

#### 4. Reducción PCA
Toma una dimensionalidad alta (ej. 10 dims de Hue con delay) y la reduce a 3D para visualización, conservando la topología global.
```bash
# Sintaxis: just pca [input] [col] [dim_origen]
just pca data/processed/film.parquet avg_hue 10
```

#### 5. Embedding Circular (Corrección de Hue)
**Problema**: Variables cíclicas como el Matiz (Hue) tienen una discontinuidad numérica (0° y 360° están lejos numéricamente pero son el mismo color).
**Solución**: El embedding circular descompone la variable en sus componentes $\cos(\theta)$ y $\sin(\theta)$ antes de aplicar el delay.
```bash
# Genera vectores [cos(t), sin(t), cos(t+delay), sin(t+delay)...]
just circular data/processed/film.parquet avg_hue 3 1
```

#### 6. Embedding Multivariado con Delay (Vector Takens)
**Problema**: Quieres analizar la dinámica temporal de MÚLTIPLES variables a la vez (ej. cómo evoluciona la combinación L, a, b en el tiempo).
**Solución**: Takens sobre vectores. Se concatenan ventanas de tiempo de todas las variables.
*   Si `dim=1` (default): Análisis espacial puro (Topología del color estática).
*   Si `dim>1` (ej. 5): Análisis espacio-temporal.

```bash
# Genera vectores de 15 dimensiones (3 vars * 5 tiempos)
uv run python generate_embeddings.py \
  --input data/processed/film.parquet \
  --columns avg_L avg_a avg_b \
  --dim 5 --delay 1 --run-tda
```

### API Local
El servidor (`src/server.py`) expone los datos analizados via HTTP (útil para el frontend visualizador).

*   **Listar Archivos**: `GET http://localhost:8000/files`
    *   Devuelve JSON con metadatos ricos (film, dimensiones, método TDA, etc.).
*   **Obtener Datos**: `GET http://localhost:8000/data/{filename}`
    *   Ej: `http://localhost:8000/data/mulholland_drive_pca3.parquet`

## Tests

Para ejecutar los tests (asegúrate de tener `pytest` instalado):

```sh
uv run pytest
```


## 6. Métricas y Datos Generados (`main.py`)

El archivo Parquet generado por `src/main.py` contiene un registro por cada plano (shot) detectado, con las siguientes columnas:

### Ritmo (`rhythm_detector`)
*   `shot_number`: Índice secuencial del plano.
*   `start_time`, `end_time`: Tiempos en segundos.
*   `duration`: Duración del plano (segundos).

### Color (`color_detector`)
*   **Básicos**:
    *   `avg_brightness`: Promedio de luminosidad (0-255).
    *   `avg_contrast`: Desviación estándar de gris (Medida de contraste local).
    *   `avg_entropy`: Entropía de Shannon (Complejidad de textura en grises).
*   **Espacio CIELAB**:
    *   `avg_L`: Luminosidad perceptual (0-100).
    *   `avg_a`: Eje Verde-Rojo (negativo=verde, positivo=rojo).
    *   `avg_b`: Eje Azul-Amarillo (negativo=azul, positivo=amarillo).
    *   `avg_entropy_lab`: Entropía calculada sobre el canal L.
    *   `color_dynamic_range`: Suma de las desviaciones estándar de 'a' y 'b' (Variedad cromática).
*   **HSV**:
    *   `avg_hue`: Promedio circular del Matiz (0-360, aprox).
    *   `avg_saturation`: Saturación promedio (0-255).
    *   `dominant_color`: Color hexadecimal más frecuente.
    *   `color_palette`: Lista de 5 colores dominantes (hex).
    *   `avg_darkness`: Porcentaje del plano en oscuridad profunda (Low Key).

### Movimiento (`motion_detector`)
*   `avg_motion`: Magnitud promedio del flujo óptico (Farneback), normalizada por la diagonal del frame. Indica intensidad de acción.

### Estructura (`structure_detector`)
*   `edge_density`: Densidad de bordes (Canny). Indica complejidad visual (0.0 - 1.0).
*   `straightness`: Proporción de líneas rectas (Hough Transform). Indica artificialidad vs orgánico.

### Escala y Rostros (`shot_size_detector`)
*   `face_size_ratio`: Altura del rostro más grande / Altura del frame.
*   `shot_size_category`: Clasificación (Close-up, Medium Shot, Long Shot, Non-Human).
*   `detection_type`: Tipo de detección ('frontal', 'profile', 'none').

## Inspiración y Fundamento Teórico

Este proyecto se basa en una combinación de ideas del arte, la ciencia de datos y la teoría matemática:

*   **Cultural Analytics:** El marco general para analizar patrones culturales a gran escala, liderado por el trabajo de **Lev Manovich** ([manovich.net](https://manovich.net/index.php/projects/cultural-analytics)).

*   **Cinemetrics (Ritmo):** La cuantificación del ritmo de edición, inspirada en el trabajo pionero de Yuri Tsivian en [cinemetrics.uchicago.edu](http://cinemetrics.uchicago.edu/).

*   **Cinemetrics (Visualización Estética):** La visualización de datos fílmicos como una forma de arte abstracto, inspirada en el influyente proyecto "Cinemetrics" de **Frederic Brodbeck** ([cinemetrics.fredericbrodbeck.de](https://cinemetrics.site/#/info)).

*   **Teoría del Caos:** El concepto de "atractores extraños" como una forma de visualizar la "firma" única de un sistema dinámico (en nuestro caso, el estilo de un film).

*   **Teorema de Takens:** inspira la representación con retardos. La implementación no verifica las hipótesis del teorema ni demuestra que exista un atractor extraño.

## Señales visuales independientes del montaje

```powershell
uv run python -m src.signals data/raw/piloto.mp4 data/temporal/piloto_signals.parquet --hz 2 --width 160
```

Usar proxies con FPS constantes y origen cero. El lector secuencial asigna cada muestra al
fotograma más cercano al reloj solicitado y registra el índice frame y time_us del fotograma
real. No usa PTS variables. Si el conteo del contenedor difiere del decodificado, verifica
con ffprobe la duración del stream de video y admite un fotograma de diferencia con aviso.
Se rechazan salidas preexistentes. No requiere catálogo ni modifica los datos por plano.

cfr-v1 reduce a width con INTER_AREA y altura proporcional. L, a y b son medias de canales
OpenCV LAB de 8 bits reescalados, distintas de avg_L, avg_a y avg_b del extractor por plano.
edge_density es la fracción de píxeles con borde Canny (50, 150). prev_frame_mae mide la
diferencia absoluta media de gris 0–255 respecto al fotograma inmediatamente anterior del
video, no de la muestra anterior. Es nula al inicio y puede incluir cortes. No es flujo óptico.
Cada fila conserva fps, hz, width, method y video_sha256. Las muestras no garantizan cobertura
de planos breves. Usar los tiempos de corte originales para alinear otras anotaciones.

## Extracción visual v2

Desde la raíz, proporcionar el proxy CFR y su lista completa de cortes en Parquet.
El comando requiere dos rutas de salida nuevas. Conserva los JPG existentes por referencia.

```powershell
uv run python -m src.visual data/raw/piloto.mp4 data/processed/piloto.parquet data/temporal/piloto_v2.parquet data/processed/piloto_v2.parquet --hz 2 --width 160
```

La pasada es secuencial. Usa un reloj de muestras a partir del fotograma cero y redondea
los tiempos al fotograma más cercano. Para análisis temporales uniformes filtrar on_grid.
Si el reloj no cubre ningún par interno en un plano, añade el último fotograma cuando
falta. Cada fila tiene frame, time_us, shot_number, on_grid, method, fps, width, hz y hash
del video. Verificar que el corte pertenece al mismo montaje. Se comprueba la duración
en fotogramas y la continuidad aunque no se verifica la identidad del montaje original.

El segundo Parquet tiene una fila por plano. sample_count incluye las muestras adicionales.
Los promedios usan las observaciones disponibles. motion_pairs cuenta los pares válidos.
No se recalculan rostros ni paletas. La API enumera las columnas numéricas desde el esquema.

| Campos | Interpretación por muestra |
|---|---|
| avg_L, avg_a, avg_b | Media de LAB OpenCV de 8 bits, L* reescalado a 0–100 y a*, b* centrados |
| L_p05_bin, L_p95_bin | Límites inferiores de los intervalos que contienen los percentiles 5 y 95 de L*, 64 intervalos |
| entropy_L_bits | Entropía de Shannon del histograma anterior, de 0 a 6 bits |
| chroma_lab | Media espacial de la magnitud de a*, b* por píxel |
| avg_brightness, avg_contrast, avg_darkness | Media, desviación estándar y fracción inferior a 30 en gris de 8 bits |
| avg_saturation, hue_x, hue_y | Saturación HSV 0–255 y media del vector de matiz ponderado por saturación 0–1 |
| edge_density, edge_x, edge_y | Fracción de bordes Canny 50/150 y centroide relativo desde arriba a la izquierda. Centro nulo sin bordes |
| avg_motion | Magnitud media Farnebäck en porcentaje de diagonal desde el fotograma inmediatamente anterior. Nula en el inicio del plano |

Por plano, avg_hue es el ángulo de las componentes medias en grados. Si hue_strength
(módulo del vector medio) no supera 1e-6, el ángulo es nulo. No imputar los nulos con cero.
Un plano de un solo fotograma carece de flujo interno. El flujo incluye movimiento de cámara
y objetos. Depende de FPS, resolución y parámetros. No mezclar valores con el extractor anterior.

### Publicar señales en Frames

Con el mismo par de salidas de visual-v2, ejecutar desde la raíz del analizador.

    uv run python -m src.publish_signals data/temporal/piloto_v2.parquet data/processed/piloto_v2.parquet

El comando valida la procedencia y los intervalos y escribe o reemplaza piloto_v2.signals.json
junto a las métricas. El archivo se sirve desde /static y no contiene video ni subtítulos.

### Audio estéreo a 2 Hz

    uv run python -m src.audio data/raw/mulholland_drive.mp4 data/temporal/md_audio_v1.parquet
    uv run python -m src.publish_signals data/temporal/md_v2.parquet data/processed/mulholland_drive_v2.parquet --audio data/temporal/md_audio_v1.parquet

audio-v1 requiere FFmpeg y ffprobe, primera pista estéreo con inicio alineado al video.
Decodificación a 24 kHz y bloques consecutivos de 500 ms. El último puede ser parcial.
time_us es el inicio del bloque y end_us el final exclusivo. Un bloque puede atravesar cortes.
El exportador valida el hash del video y la coincidencia de la grilla de tiempo con visual-v2.

- audio_rms y audio_peak usan ambos canales, sin sumarlos. audio_dbfs usa 20 log10(RMS)
  con piso de −120 dBFS. Es nivel eléctrico digital, no sonoridad percibida.
- centroid_hz usa magnitudes FFT promediadas entre canales y ventanas Hann completas
  de 50 ms sin solapar. spectral_flux suma los aumentos de magnitud respecto al bloque
  anterior tras normalizar cada espectro a suma uno.
- Se omiten centroides en silencio o con menos de 50 ms. El flujo requiere dos espectros
  consecutivos válidos. El Parquet se conserva separado del catálogo de planos.

### Similitud visual de keyframes

Desde la raíz del analizador, con los JPG referenciados por el Parquet disponibles, usar una carpeta nueva por corrida. El segundo paso usa un Python CUDA independiente con torch, transformers, Pillow, numpy y safetensors. Se probó con torch 2.11, CUDA 13 y transformers 5.7. No requiere descargar pesos ni modificar el entorno de uv.

```powershell
$film = 'data/processed/mulholland_drive_v2.parquet'
$run = 'data/representations/md_clip_h_02'
$gpu = 'D:/ComfyUI_windows_portable'
uv run python src/neighbors.py prepare $film $run
& "$gpu/python_embeded/python.exe" src/clip_worker.py $run "$gpu/ComfyUI/models/clip_vision/clip_vision_h.safetensors" --batch 24
uv run python src/neighbors.py publish $film $run
```

- prepare congela el orden y las rutas en frames.csv. Cada shot_number debe ser único dentro de la película.
- clip_worker espera CLIP Vision ViT-H/14 con proyección de 1024 dimensiones. Recorta al centro en RGB a 224 × 224 con interpolación bicúbica, por lo que puede perder información lateral. Calcula en FP16 y normaliza en FP32. Guarda vectors.npy y manifest.json con configuración, versiones, parámetros de normalización y SHA-256 de pesos y entradas.
- publish comprueba dimensiones, normas, identificadores y hashes de los JPG. Genera embeddings.parquet en la carpeta de corrida con shot_number, keyframe_sha256, model_sha256 y embedding. El catálogo base no cambia.
- La búsqueda exacta calcula el producto escalar de vectores unitarios por bloques. Excluye únicamente el propio plano y resuelve empates según el orden de entrada. Publica hasta 20 pares [shot_number, coseno] por plano en un archivo .neighbors.json junto al Parquet de entrada. Publicar otra corrida reemplaza ese índice. Regenerarlo si cambian los keyframes o la segmentación.

Se compara una imagen fija por plano. La similitud puede venir de encuadres repetidos o negros. No incorpora movimiento, diálogos ni audio.

### Matriz de autosimilitud

El mismo comando publish escribe además <nombre>.similarity.bin en processed, accesible por /static/. Si ya existen vectors.npy y manifest.json alcanza con repetir publish. Usar el Parquet en orden cronológico y regenerar al cambiar la segmentación. No requiere GPU. El cálculo se hace en bloques de 256 filas y el archivo crece cuadráticamente.

El archivo comienza con la longitud de cabecera (uint32 little-endian). Sigue JSON UTF-8 con espacios hasta un múltiplo de cuatro bytes, incluidos en la longitud. Contiene version 1, ids en orden de filas, model y sha256 de pesos. El resto son N × N float32 little-endian en orden por filas. Cada celda es el producto escalar de los vectores normalizados limitado a [-1, 1]. La diagonal se guarda y el visor la oculta. Cada publicación sustituye la matriz activa para ese nombre de película.

### Mapas de imagen y diálogo

Partir de una corrida visual publicada con neighbors.py. El segundo paso utiliza el entorno CUDA de ComfyUI ya equipado con torch, gguf y transformers 5.7. Requiere el modelo qwen3-embedding:0.6b Q8_0 en la ubicación predeterminada de Ollama bajo el directorio personal. Se comprueba el SHA-256 del GGUF y se cargan los pesos y el tokenizador localmente. No se usa el servidor de Ollama. Elegir una carpeta de diálogo nueva por corrida, ya que estos comandos reemplazan salidas.

```powershell
$film = 'data/processed/mulholland_drive_v2.parquet'
$text = 'data/representations/md_qwen'
uv run python -m src.dialogue data/subtitles/mulholland_drive.es.utf8.srt $text
& 'D:/ComfyUI_windows_portable/python_embeded/python.exe' src/qwen_worker.py $text
uv run python -m src.maps $film data/representations/md_clip_h $text --k 8
```

- dialogue lee el SRT UTF-8 con offset cero, elimina etiquetas y asigna cada entrada por su punto medio a una única ventana de 20 segundos desde el inicio. Omite ventanas vacías. windows.json conserva texto, índices de entradas, start y end en segundos y anchor (punto medio de la primera entrada). source.json identifica el archivo y la configuración. Verificar que el SRT corresponda a la edición.
- qwen_worker reconstruye Qwen3 en BF16 desde el GGUF, añade EOS y normaliza en FP32 la última representación válida. Guarda vectors.npy y manifest.json con hashes, versiones y parámetros. Este adaptador es específico para 0.6B y no fue cotejado numéricamente con el servidor de Ollama.
- maps valida los keyframes, el modelo visual y las ventanas. Asocia anchor al plano que lo contiene. Escribe embeddings.parquet de diálogo con start, end, anchor, shot, cues, text y embedding. Publica <nombre>.maps.json en processed con ambos mapas y el texto de los subtítulos. Mantener el servicio privado. Los artefactos se almacenan fuera del catálogo DuckDB.
- Cada mapa ajusta PCA centrado con SVD completa. K-means (semilla 42, diez inicializaciones), silueta euclídea y diez vecinos por coseno usan los vectores unitarios originales. hits referencia índices de rows del mismo mapa. recall mide la fracción media recuperada por los diez vecinos euclídeos en PCA 3D. Usar al menos 11 muestras por modalidad.
- image.signature divide el tiempo desde cero hasta el último corte en 64 partes iguales. Cada vector medio pondera los keyframes por segundos de solapamiento del plano. El producto de los promedios sin renormalizar equivale al promedio ponderado de cosenos entre pares. La diagonal refleja la coherencia de cada intervalo. Mantener modelo y preprocesamiento constantes al comparar obras.

La publicación también calcula t-SNE 3D sobre los vectores unitarios con distancia euclídea, inicialización PCA, semilla 42, tasa de aprendizaje automática y perplejidad 30 (limitada a n − 1). El campo tsne de cada fila contiene las coordenadas y tsneRecall mide la recuperación media de los diez vecinos en esa proyección. El campo local usa el mismo formato que hits y restringe la búsqueda a los integrantes del mismo grupo de K-means. Ambos guardan índices globales de la modalidad. Cambiar --k vuelve a ajustar los grupos. El valor inicial 8 es exploratorio.

### Fusión de imagen y subtítulos

El comando src.maps publica además mixed en el mismo JSON. Usa únicamente las ventanas con texto. Para cada intervalo de 20 segundos calcula una suma de embeddings CLIP ponderada por segundos de intersección de cada plano con la ventana. Normaliza el resultado y lo concatena con el vector unitario de diálogo de Qwen. Divide ambos bloques por la raíz de dos. El coseno de los 2048 componentes equivale al promedio de ambos cosenos. scores guarda los dos valores, en orden imagen y diálogo, por índice de vecino global o local. source registra los hashes y el peso visual.

La combinación es una referencia experimental con pesos fijos. Cada plano aporta una imagen representativa y el texto es el subtítulo en castellano. No incorpora sonido ni movimiento. Los vectores combinados se reconstruyen al publicar desde los dos artefactos originales. Las tres modalidades incluyen el campo density calculado mediante HDBSCAN en el espacio original con distancia euclídea, min_cluster_size=8 y min_samples=4. El valor -1 indica observaciones sin asignación. Los identificadores de grupo solo valen dentro de una corrida y modalidad.

## Importación local de una película

Desde la raíz del analizador, con FFmpeg y FFprobe en PATH y el entorno de uv sincronizado, ejecutar una de estas variantes por película.

    uv run python -m src.ingest "D:\Cine\Obra.mkv"
    uv run python -m src.ingest "D:\Cine\Obra.mkv" --visual-only
    uv run python -m src.ingest "D:\Cine\Obra.mkv" --srt "D:\Cine\Obra.es.srt" --native

La configuración inicial apunta a D:/ComfyUI_windows_portable. Cambiarla con --comfy. Se requieren el Python CUDA y CLIP Vision H descritos arriba. Con subtítulos se requiere además el GGUF de Qwen3 Embedding. El modo --native agrega el modelo Qwen3.5 descrito abajo. No se descargan pesos. Sin --srt se busca el mismo nombre con extensión .srt y luego .es.srt. Se asume castellano, sincronía desde cero y UTF-8 con alternativa CP1252. --visual-only omite texto y conserva audio.

1. El identificador se deriva del nombre del archivo. Usar --name para asignar otro título en caso de colisión. Se conserva el original. FFmpeg prepara data/raw/<id>_analysis.mp4 en H.264, ancho máximo 640, FPS constante y AAC estéreo cuando hay sonido. No recorta bandas. Usa la primera pista de cada tipo.
2. Se calculan cortes, JPG y medidas históricas, visual v2 a 2 Hz y ancho 160, audio cuando existe y series para Frames. Se publican <id>_analysis.parquet y <id>_analysis_v2.parquet en data/processed.
3. Se generan CLIP, vecinos y matriz de similitud. Los mapas requieren 11 planos como mínimo. El procesamiento de texto y la fusión requieren 11 ventanas no vacías. Si faltan subtítulos o ventanas suficientes se conserva el mapa visual. El análisis topológico y los experimentos de montaje se ejecutan aparte.
4. Se registran los dos Parquet de planos y el SRT, si existe, en data/runs y se reconstruye DuckDB. Los embeddings y mapas quedan como artefactos externos. Recargar Frames, elegir el Parquet v2 y abrir el MP4 generado para reproducir.

Cada importación usa data/representations/<id> con import.json, marcadores .ok y subcarpetas por modelo. Repetir el comando con las mismas entradas reutiliza etapas terminadas. No ejecutar dos importaciones en paralelo sobre el mismo catálogo. Si una interrupción dejó archivos parciales en una etapa que exige archivos nuevos, revisar esa etapa antes de reintentar o usar otro nombre. Cambiar entradas o parámetros requiere un nombre nuevo.

### Características nativas de Qwen3.5-2B

El modo opcional --native requiere models/text_encoders/qwen3.5_2b_bf16.safetensors y comfy/text_encoders/qwen35_tokenizer dentro de ComfyUI, Python con Transformers 5, PyTorch CUDA BF16, Pillow, Accelerate y safetensors. También se puede agregar a corridas existentes con ventanas ya preparadas.

    $n = 'data/representations/md_native'
    uv run python -m src.native_inputs $film $text $n
    & 'D:/ComfyUI_windows_portable/python_embeded/python.exe' src/native_worker.py $n 'D:/ComfyUI_windows_portable/ComfyUI'
    uv run python -m src.maps $film data/representations/md_clip_h $text --native $n

Cada entrada asocia las palabras de una ventana con el keyframe del plano que contiene el centro del primer subtítulo. Se procesa un RGB de 320 por 192 con 60 tokens visuales y el texto en un solo pase. El adaptador extrae el estado final de la última posición válida, resta la media de las ventanas de la película y normaliza. Guarda inputs.json, raw.npy, vectors.npy, manifest.json y embeddings.parquet. El mapa native es experimental. El modelo es generativo, la representación depende del prompt y el centrado depende de la película. Comparar rankings dentro de una corrida. El mapa mixed usa todos los planos solapados y dos encoders distintos.

### Extensión de HDBSCAN visual

El campo extended preserva las asignaciones density y agrega grupos entre los elementos con etiqueta -1. Solo admite tríos y cuartetos completos de vecinos recíprocos entre los tres más próximos globales. Primero se eligen cuartetos y luego tríos. Se prioriza la mayor similitud mínima dentro del conjunto y se desempata por índices. Cada plano se asigna a lo sumo una vez. La selección es voraz y no garantiza máxima cobertura. Las etiquetas nuevas comienzan después de la última de HDBSCAN. Toda la operación usa CLIP en sus dimensiones originales.

## Importación secuencial y Atlas entre películas

Desde la raíz del analizador se puede omitir el análisis histórico v1.

```powershell
uv run python -m src.ingest "D:\cine\ejemplo.mp4" --sequential --visual-only
```

Conserva el proxy y las etapas de audio, CLIP, mapas y catálogo. Para incluir
diálogo, sustituir `--visual-only` por `--srt ruta.srt`. Tras AdaptiveDetector
(umbral 3), una pasada secuencial genera métricas v2, muestras a 2 Hz y un JPEG
en el fotograma central de cada intervalo [inicio, fin). La paleta de cinco
colores se estima sobre ese JPEG reducido a 50 × 50 con K-means BGR, ordenado
por frecuencia. No equivale a una paleta temporal de todo el plano. El tiempo
visual sigue siendo el del fotograma elegido. Para asociar audio se usa la marca
nominal de 500 ms con tolerancia de medio fotograma. Las muestras adicionales
para planos cortos quedan sin audio asociado.

### Regenerar el Atlas

```powershell
uv run python -m src.atlas mulholland_drive=md_clip_h vertigo_analysis=vertigo/clip the_shining_analysis=the_shining/clip eyes_wide_shut_analysis=eyes_wide_shut/clip the_grand_budapest_hotel_analysis=the_grand_budapest_hotel/clip --k 18
```

Cada argumento vincula el nombre en `data/processed` sin `_v2.parquet` con
la carpeta bajo `data/representations` que contiene `embeddings.parquet`.
Al sumar otra obra, repetir el comando completo agregando `ejemplo_analysis=ejemplo/clip`.
El proceso verifica SHA del modelo y de cada imagen, correspondencia de planos
y norma unitaria. Usar el mismo preprocesamiento CLIP para todas las obras.

La salida reemplaza `data/processed/atlas.json`. En cada fila, film indexa
films, shot identifica el plano dentro de esa película y time es su inicio en
segundos. hits contiene pares [índice de fila, coseno] con hasta tres vecinos
por cada otra obra. Se buscan en el espacio original y sin restringir el grupo.
K-means (semilla 42, 10 inicios, igual peso total por película) genera dos
particiones independientes. group y distance usan los vectores originales.
relative y residual usan vectores centrados por película y sin renormalizar.
Las distancias euclídeas al centro ordenan las miniaturas. Los números de grupo
son locales a cada partición y pueden cambiar al regenerar el Atlas. Solo se
comparan imágenes, sin audio, texto ni información de orden temporal.

## Piloto de EmbeddingGemma 2 en Mulholland Drive

Desde la raíz del analizador, con FFmpeg disponible y los archivos originales
mulholland_drive.mp4 y mulholland_drive.srt (CP1252 en castellano) en data/raw.
El worker usa un entorno separado con Transformers 5.27.1, PyTorch 2.11 CUDA,
NumPy, Pillow y SciPy. Colocar los pesos y archivos de procesamiento de
google/embeddinggemma-2 en data/models/embeddinggemma-2.

```powershell
.\.venv\Scripts\python.exe -m src.gemma_contexts
.\data\gemma-env\Scripts\python.exe src/gemma_worker.py
.\.venv\Scripts\python.exe -m src.gemma_publish
```

Ejecutar las tres etapas en orden al cambiar entradas. Es un experimento local
específico de esta edición. Se reemplazan los resultados en
data/representations/md_gemma2 y el índice .gemma.json junto a las métricas.
El audio PCM mono a 16 kHz y los JPEG son intermediarios regenerables.

Cada plano aporta un centro temporal limitado para que entren cuatro segundos.
La ventana puede cruzar cortes. Se toman tres imágenes en orden, a -4/3, 0
y +4/3 segundos respecto al centro. Se comparan imagen central, audio, ambos,
tres imágenes con audio y la misma secuencia con todos los subtítulos que se
solapan con la ventana. Sin texto se reutiliza el vector de la secuencia.
Son imágenes ordenadas, sin estimación explícita de movimiento. Se usan 70
tokens visuales máximos por imagen, media con máscara y normalización L2
en float32. Cada búsqueda compara cosenos entre planos de la misma modalidad.

Para auditar la voz, se comparan los embeddings de audio sin imágenes con
los textos únicos de las ventanas subtituladas, sin marcas temporales.
La posición es uno más el número de textos con mayor similitud. Como control
se desplazan circularmente los audios 37 posiciones entre las ventanas con
texto. La prueba mide recuperación entre idiomas dentro de una película.
Los intervalos solapados, la traducción y el sincronismo afectan el resultado.

## V-JEPA 2 y persistencia local de video

Experimento para la edición de Mulholland Drive del piloto Gemma. Usar el
mismo entorno de inferencia y guardar config.json, video_preprocessor_config.json
y model.safetensors de facebook/vjepa2-vitl-fpc64-256 en
data/models/vjepa2-vitl-fpc64-256. Revisión probada
b3c1679b7c34d3255ef3547f27c7b226aefab26f.

```powershell
.\.venv\Scripts\python.exe -m src.jepa_contexts
.\data\gemma-env\Scripts\python.exe src/jepa_worker.py
.\.venv\Scripts\python.exe -m src.jepa_publish
```

El primer paso decodifica una vez el MP4. Cada plano fija el centro de
una ventana de cuatro segundos, desplazada hacia dentro en los extremos
del film. Se toma el frame más próximo al centro de cada uno de 16
intervalos iguales. El recorte cuadrado central RGB a 256 px pierde
información lateral. En data/representations/md_jepa, contexts.json registra
frames, huellas de entrada y si todas las muestras pertenecen al mismo
plano. frames.npy es una caché regenerable de 4,08 GB que solo requiere
el segundo paso. Repetir las etapas en orden al cambiar el material.

El encoder ViT-L procesa 16 frames por clip en BF16, sin predictor ni
audio. Se promedian los tokens finales en float32 y se normaliza cada
vector de 1024 componentes. vectors.npy sigue el orden del Parquet.
controls.npz compara 64 ventanas internas y 64 con otros planos (semilla
42). Contiene índices, vectores originales, invertidos y permutados. La
prueba mide sensibilidad al orden, sin clasificar acciones.

El publicador guarda los 60 vecinos por coseno más próximos, sin el propio
plano, con marca de solapamiento para el filtro de la interfaz.
Para H1 usa Ripser sobre distancias euclídeas de vectores unitarios
(Vietoris-Rips, coeficientes módulo 2). Cada ventana de 48 planos avanza 12
planos, ajustando la última al final. Se publica cada intervalo finito y su
máxima persistencia (muerte menos nacimiento, cero si no hay ciclos).
La referencia usa 256 subconjuntos aleatorios de 48 planos distintos,
semilla 42. Su percentil 95 es descriptivo. Las ventanas se solapan y no
se corrige por comparaciones múltiples. Dentro de la ventana la homología
ignora la permutación de los planos. La curva depende del orden al definir
qué planos entran en cada ventana. El resultado se sirve en
mulholland_drive_v2.jepa.json y es independiente del Atlas CLIP.

### Publicar ciclos y comparaciones

Ejecutar `uv run python -m src.explore` desde este repositorio después de
publicar atlas.json, los embeddings CLIP de las obras y el perfil V-JEPA 2
de Mulholland Drive. Esta versión requiere además los vectores locales de
md_jepa y md_gemma2 en el mismo orden de planos que el perfil.

- data/processed/comparisons.json divide cada duración en 128 tramos.
  Promedia vectores unitarios ponderando el solapamiento temporal. El producto
  de las medias sin renormalizar da la similitud coseno media entre tramos.
- data/processed/mulholland_drive_v2.cycles.json guarda por inicio de ventana
  las coordenadas PCA locales y recorridos con índices relativos. En el punto
  medio de cada intervalo H1 se busca por anchura en una doble cubierta del
  grafo de Rips un recorrido cerrado mínimo en cantidad de aristas con evaluación
  impar del cociclo de Ripser sobre F2. Es una elección entre varias posibles
  y puede combinar clases. La proyección 3D sólo sirve para visualizar.
  Los 48 puntos se comparan en 1024 dimensiones sin embedding de retardo.

### Escalas y matrices completas de Mulholland Drive

El mismo comando de publicación de src.explore escribe seis archivos
.<modalidad>.similarity.bin junto a la matriz CLIP. Usan la cabecera
de neighbors y cosenos float32 de todos los pares de planos. El campo
sha256 de esas seis cabeceras identifica los bytes de los vectores.

El archivo .scales.json agrega ventanas de 24 y 96 planos con pasos de
6 y 24 y una última ventana alineada al final. Global ejecuta Ripser
una vez con todos los vectores de V-JEPA 2. Cada ventana registra el
conteo H1 completo y hasta doce barras por persistencia decreciente con
recorridos y PCA para visualización. El perfil de 48 planos conserva
su referencia aleatoria original. Los diagramas se calculan por separado
y el procedimiento no establece correspondencias entre clases.

### TDA comparada

Ejecutar `uv run python -m src.experiments` después de src.explore con las
mismas entradas. Publica data/processed/experiments.json. Se requieren 264
planos como mínimo. Se eligen 256 índices equiespaciados por posición de
plano redondeando entre 0 y N−9, inclusive, en las tres condiciones.
Para τ cero se usa el vector original. Con τ de 1 o 4 planos se concatenan
los vectores unitarios en i, i+τ, i+2τ y se divide por √3. Rips H1 usa
distancia euclídea en ese espacio, sin reducción previa. Se conservan
hasta ocho barras y representantes más persistentes por condición.

El control mantiene fija la primera columna. En 24 repeticiones se permutan
independientemente las filas de las otras dos (semilla 421). Se resume
el máximo H1 de cada repetición. Se preservan las marginales por columna,
pero se rompe la coherencia de las ternas. No equivale a reordenar una
película entera ni a recalcular los embeddings contextuales. Es exploratorio,
sin corrección por comparaciones múltiples. El muestreo excluye planos y
no sustituye el cálculo global exacto.

### Render de una receta

Desde este repositorio con ffmpeg en PATH, usar
`uv run python -m src.render_montage montaje.json salida.mp4`.
La versión 1 resuelve film contra data/processed y el MP4 homónimo sin
_v2 en data/raw. Se necesita una pista de audio. clips es una lista ordenada
de hasta 128 entradas con shot, start y end en segundos absolutos. Se
validan contra el plano antes de concatenar audio y video con cortes
directos. rule, order y seconds documentan el origen. Para reproducir se
usan los cortes explícitos. La salida H.264/AAC no sobrescribe archivos.
