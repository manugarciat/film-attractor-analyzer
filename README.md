# Film Attractor Analyzer

> Un conjunto de herramientas en Python para extraer los "atractores extraños" del estilo cinematográfico a través del análisis del ritmo, color, movimiento y narrativa de una película.

![Status](https://img.shields.io/badge/Status-Active_Development-brightgreen)
![Python](https://img.shields.io/badge/Python-3.11+-blue)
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

*   **Python 3.11+**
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
    uv venv           # Crea el entorno virtual
    source .venv/bin/activate  # Activa el entorno
    uv sync           # Instala todas las dependencias
    ```

## Uso

### 1. Análisis de Película (`src/main.py`)
Este es el script principal. Procesa un video y genera un archivo Parquet.

```sh
# Ejecución básica
python src/main.py --video "mi_pelicula.mp4"

# Opciones avanzadas
python src/main.py --video "mi_pelicula.mp4" --frame-step 10 --save-keyframes
```

*   `--video`: Nombre del archivo en `data/raw/` (o ruta absoluta).
*   `--output`: (Opcional) Ruta de salida personalizada.
*   `--frame-step`: Cada cuántos frames analizar (mayor = más rápido, menor = más preciso).
*   `--save-keyframes`: Guarda una imagen representativa (JPG) de cada plano detectado.

### 2. Visualización Rápida (`visualize.py`)
Genera histogramas de todas las métricas extraídas para una inspección rápida.

```sh
python visualize.py --input "data/processed/mi_pelicula.parquet"
```

### 3. Embeddings y TDA (`generate_embeddings.py`)
Genera "Time-Delay Embeddings" o nubes de puntos multivariantes (ej. CIELAB) y realiza Análisis Topológico de Datos (TDA).

```sh
# Delay Embedding (Univariante)
python generate_embeddings.py --input data/processed/film.parquet --column avg_hue --dim 3 --delay 2 --run-tda

# Análisis Multivariante (ej. Color Lab)
python generate_embeddings.py --input data/processed/film.parquet --columns avg_L avg_a avg_b --run-tda --tda-method alpha

# Reducción PCA (High Dim -> 3D)
python generate_embeddings.py --input data/processed/film.parquet --column avg_hue --dim 10 --delay 2 --pca
```

Salidas (`data/embeddings/`):
*   `*_embedding.parquet`: Nube de puntos original.
*   `*_pca3.parquet`: Nube de puntos reducida por PCA (si se usa --pca).
*   `*_diagram.png`: Diagrama de persistencia (Barcode/Diagram).
*   `*_persistence.parquet`: Intervalos de persistencia (Birth, Death) para análisis posterior.

## 4. Automation & API

### Using `just` (Recomendado)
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

## Hoja de Ruta (Roadmap)

*   [x] **Fase 1: Infraestructura.** Configuración de proyecto con `uv`, Polars y estructura modular.
*   [x] **Fase 2: Pipeline Base.** Detección de cortes y generación de Parquet.
*   [x] **Fase 3: Color Avanzado.** Implementación de espacio CIELAB para topología de color.
*   [x] **Fase 4: Métricas Visuales.** Brillo, Contraste, Entropía y Movimiento.
*   [ ] **Fase 5: Análisis Narrativo.** Integración con embeddings de texto (Sentence Transformers) para subtítulos.
*   [x] **Fase 6: API Server.** Exponer los resultados vía API para el visualizador 3D.

## Inspiración y Fundamento Teórico

Este proyecto se basa en una combinación de ideas del arte, la ciencia de datos y la teoría matemática:

*   **Cultural Analytics:** El marco general para analizar patrones culturales a gran escala, liderado por el trabajo de **Lev Manovich** ([manovich.net](https://manovich.net/index.php/projects/cultural-analytics)).

*   **Cinemetrics (Ritmo):** La cuantificación del ritmo de edición, inspirada en el trabajo pionero de Yuri Tsivian en [cinemetrics.uchicago.edu](http://cinemetrics.uchicago.edu/).

*   **Cinemetrics (Visualización Estética):** La visualización de datos fílmicos como una forma de arte abstracto, inspirada en el influyente proyecto "Cinemetrics" de **Frederic Brodbeck** ([cinemetrics.fredericbrodbeck.de](https://cinemetrics.site/#/info)).

*   **Teoría del Caos:** El concepto de "atractores extraños" como una forma de visualizar la "firma" única de un sistema dinámico (en nuestro caso, el estilo de un film).

*   **Teorema de Takens:** La base matemática que nos permite reconstruir estos atractores a partir de series de datos temporales (nuestros "tokens").