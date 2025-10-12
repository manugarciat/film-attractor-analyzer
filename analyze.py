import argparse
import subprocess
import re
import json
import sys
from typing import List


def get_video_duration(video_path: str) -> float:
    """
    Obtiene la duración total de un video usando ffprobe.
    """
    command = [
        "ffprobe",
        "-v", "error",
        "-show_entries", "format=duration",
        "-of", "default=noprint_wrappers=1:nokey=1",
        video_path
    ]
    try:
        result = subprocess.run(command, capture_output=True, text=True, check=True)
        return float(result.stdout.strip())
    except FileNotFoundError:
        print("Error: ffprobe no se encuentra. Asegúrate de que FFmpeg esté instalado y en el PATH del sistema.",
              file=sys.stderr)
        sys.exit(1)
    except subprocess.CalledProcessError as e:
        print(f"Error al obtener la duración del video: {e.stderr}", file=sys.stderr)
        sys.exit(1)


def get_shot_durations(video_path: str) -> List[float]:
    """
    Analiza un video para detectar los cortes de escena y devuelve una lista
    con la duración de cada plano en segundos.
    """
    print(f"Analizando '{video_path}' para detectar cortes de escena. Esto puede tardar un momento...")

    # 1. Obtener la duración total del video. Es necesaria para calcular la duración del último plano.
    total_duration = get_video_duration(video_path)
    print(f"Duración total del video: {total_duration:.2f} segundos.")

    # 2. Comando de FFmpeg para detectar cambios de escena.
    # - "scdet=threshold=30": Filtro de detección de cambio de escena con un umbral del 30%.
    # - "showinfo": Muestra información detallada sobre cada frame, incluyendo el timestamp.
    # - "-f null -": No genera un archivo de salida, solo imprime la información en la consola.
    command = [
        "ffmpeg",
        "-i", video_path,
        "-vf", "scdet=threshold=30,showinfo",
        "-f", "null",
        "-"
    ]

    try:
        # El filtro showinfo imprime su salida a stderr, por lo que capturamos stderr.
        result = subprocess.run(command, capture_output=True, text=True)
    except FileNotFoundError:
        print("Error: ffmpeg no se encuentra. Asegúrate de que FFmpeg esté instalado y en el PATH del sistema.",
              file=sys.stderr)
        sys.exit(1)

    # 3. Extraer los timestamps de los cortes usando expresiones regulares.
    # Buscamos las líneas que contienen 'pts_time:' en la salida de stderr.
    timestamps_str = re.findall(r"pts_time:(\d+\.?\d*)", result.stderr)

    # Convertir los timestamps a floats y asegurarse de que el primer plano empieza en 0.0.
    shot_start_times = [0.0] + [float(ts) for ts in timestamps_str]

    if not shot_start_times:
        print("Advertencia: No se detectaron cortes de escena. El video podría tener un solo plano.", file=sys.stderr)
        return [total_duration]

    print(f"Se detectaron {len(shot_start_times) - 1} cortes, resultando en {len(shot_start_times)} planos.")

    # 4. Calcular la duración de cada plano.
    durations = []
    for i in range(len(shot_start_times) - 1):
        duration = shot_start_times[i + 1] - shot_start_times[i]
        durations.append(duration)

    # Añadir la duración del último plano (desde el último corte hasta el final del video).
    last_shot_duration = total_duration - shot_start_times[-1]
    durations.append(last_shot_duration)

    return durations


def main():
    """
    Función principal para parsear argumentos y ejecutar el análisis.
    """
    parser = argparse.ArgumentParser(
        description="Analiza un video para extraer su ritmo de edición (duración de planos)."
    )
    parser.add_argument(
        "--video",
        required=True,
        help="Ruta al archivo de video a analizar."
    )
    # Dejamos esto preparado para el futuro, pero por ahora solo imprimimos a la consola.
    # parser.add_argument(
    #     "--output",
    #     default="output.json",
    #     help="Ruta al archivo JSON de salida."
    # )
    args = parser.parse_args()

    # Obtener los data points (las duraciones de los planos)
    shot_durations = get_shot_durations(args.video)

    # Preparar el output final (por ahora, solo el ritmo)
    output_data = {
        "video_path": args.video,
        "analysis_dimensions": {
            "rhythm": {
                "unit": "seconds",
                "data_points": shot_durations
            }
        }
    }

    # Imprimir el resultado en formato JSON a la consola.
    # 'indent=2' lo hace legible para los humanos.
    print("\n--- RESULTADO DEL ANÁLISIS ---")
    print(json.dumps(output_data, indent=2))
    print("--------------------------")


if __name__ == "__main__":
    main()