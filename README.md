# Film Attractor Analyzer

> Un conjunto de herramientas en Python para extraer los "atractores extraños" del estilo cinematográfico a través del análisis del ritmo, color, movimiento y narrativa de una película.

## Acerca del Proyecto

**`film-attractor-analyzer`** es el motor de análisis backend para un proyecto de visualización de datos en el campo de la **Cultural Analytics**. Su propósito es deconstruir un archivo de video en un conjunto de datos cuantitativos, aplicando técnicas de visión por computador y procesamiento de lenguaje natural para extraer la "huella digital" o el "ADN" de una obra cinematográfica.

Inspirado en la **Teoría del Caos** y el **Teorema de Takens**, este script analiza múltiples dimensiones de una película para generar una serie de "tokens" a lo largo del tiempo.

El resultado final es un archivo `data.json` estructurado, diseñado para ser consumido por un frontend (`film-attractor-visualizer`) que visualiza estos datos como una "escultura" 3D del estilo de la película: su **atractor**.

## Características Principales

Este proyecto es un motor de análisis en Python que convierte archivos de video en datos estructurados para su posterior visualización y estudio.

*   📈 **Análisis de Ritmo:** Utiliza `FFmpeg` para realizar una detección de cambios de escena precisa, generando una serie de tiempo de la duración de cada plano.

*   🎨 **Análisis Visual (OpenCV):** Cuantifica las propiedades visuales de cada frame o plano para medir:
    *   **Movimiento:** Flujo óptico promedio para medir la "energía" de la escena.
    *   **Complejidad Visual:** Entropía de la imagen para medir el nivel de detalle.
    *   **Contraste:** Desviación estándar de los niveles de gris.
    *   **Estilo Geométrico:** Uso de la Transformada de Hough para detectar la prevalencia de líneas rectas vs. formas orgánicas.

*   ✍️ **Análisis Narrativo (NLP):** Procesa archivos de subtítulos (`.srt`) para extraer:
    *   **Sentimiento:** Asigna una puntuación emocional (positiva, negativa, neutra) a cada línea de diálogo usando NLTK/VADER.
    *   **Semántica:** Genera embeddings vectoriales para cada frase usando `sentence-transformers`, permitiendo la búsqueda por significado y el clustering temático.

## Cómo Funciona: El Pipeline de Análisis

1.  **Entrada:** El script recibe un archivo de video y (opcionalmente) un archivo de subtítulos.
2.  **Análisis:** Ejecuta secuencialmente los módulos de análisis (ritmo, visual, narrativo) para generar series de tiempo para cada característica.
3.  **Salida:** Consolida todas las series de tiempo en un único archivo `data.json`, que contiene toda la "huella digital" de la película, lista para ser visualizada.

## Primeros Pasos

Aquí se explica cómo configurar y ejecutar el proyecto localmente.

### Prerrequisitos

*   **Python 3.10+**
*   **Git**
*   **`uv`:** Un gestor de paquetes y entornos virtuales de Python extremadamente rápido. Si no lo tienes, instálalo con `pip install uv`.
*   **FFmpeg:** Esta es una dependencia del sistema, no un paquete de Python. Debes instalarla por separado.
    *   **macOS (usando Homebrew):** `brew install ffmpeg`
    *   **Linux (usando apt):** `sudo apt update && sudo apt install ffmpeg`

### Instalación y Configuración

1.  **Clona el repositorio:**
    ```sh
    git clone https://github.com/tu_usuario/film-attractor-analyzer.git
    cd film-attractor-analyzer
    ```

2.  **Crea y activa el entorno virtual con `uv`:**
    ```sh
    # Crea el entorno virtual en una carpeta .venv
    uv venv

    # Activa el entorno
    source .venv/bin/activate
    ```

3.  **Instala las dependencias:**
    Este proyecto utiliza `uv` y un archivo `pyproject.toml` para gestionar sus dependencias, siguiendo las prácticas modernas de empaquetado en Python.
    
    Una vez que el entorno virtual está activado, sincroniza las dependencias con el siguiente comando:
    ```sh
    uv sync
    ```
    Esto leerá el archivo `pyproject.toml` y `uv.lock`, e instalará todas las librerías necesarias de forma muy rápida y precisa.

### Añadiendo Nuevas Dependencias (para Desarrollo)

Si necesitas añadir una nueva librería al proyecto durante el desarrollo, no la instales directamente con `pip`. En su lugar, usa el comando `add` de `uv`:

```sh
# Ejemplo para añadir una nueva librería
uv add [nombre-del-paquete]

# Por ejemplo, para añadir sentence-transformers:
uv add sentence-transformers
```
Este comando añadirá la librería a tu entorno virtual y actualizará automáticamente el archivo `pyproject.toml`. No olvides hacer commit de los cambios en `pyproject.toml` y `uv.lock` para que los demás puedan sincronizar el proyecto.

## Uso

El script principal se ejecuta desde la línea de comandos. El objetivo es que acepte un video y produzca un JSON.

```sh
python analyze.py --video /ruta/a/tu/video.mp4 --subtitles /ruta/a/tus/subs.srt --output /ruta/de/salida/data.json
```
Esto procesará el video y los subtítulos, y guardará un archivo `data.json` en la ubicación especificada con todas las características extraídas.

## Hoja de Ruta del Proyecto

*   [ ] **Fase 1: Análisis de Ritmo.** Implementar la detección de cortes y el cálculo de duración de planos.
*   [ ] **Fase 2: Análisis Visual Básico.** Implementar la extracción de métricas simples por frame (movimiento, entropía, contraste).
*   [ ] **Fase 3: Análisis Visual Avanzado.** Implementar la detección de formas (rectas vs. orgánicas).
*   [ ] **Fase 4: Análisis Narrativo.** Implementar el análisis de sentimiento y la generación de embeddings para los subtítulos.
*   [ ] **Fase 5: API.** Refactorizar el código para que pueda ser servido a través de una API simple usando Flask o FastAPI.

## Inspiración y Fundamento Teórico

Este proyecto se basa en una combinación de ideas del arte, la ciencia de datos y la teoría matemática:

*   **Cultural Analytics:** El marco general para analizar patrones culturales a gran escala, liderado por el trabajo de **Lev Manovich** ([manovich.net](https://manovich.net/index.php/projects/cultural-analytics)).

*   **Cinemetrics (Ritmo):** La cuantificación del ritmo de edición, inspirada en el trabajo pionero de Yuri Tsivian en [cinemetrics.uchicago.edu](http://cinemetrics.uchicago.edu/).

*   **Cinemetrics (Visualización Estética):** La visualización de datos fílmicos como una forma de arte abstracto, inspirada en el influyente proyecto "Cinemetrics" de **Frederic Brodbeck** ([cinemetrics.fredericbrodbeck.de](https://cinemetrics.site/#/info)).

*   **Teoría del Caos:** El concepto de "atractores extraños" como una forma de visualizar la "firma" única de un sistema dinámico (en nuestro caso, el estilo de un film).

*   **Teorema de Takens:** La base matemática que nos permite reconstruir estos atractores a partir de series de datos temporales (nuestros "tokens").