import argparse
import subprocess
import re
import json
import sys
from typing import List

from scenedetect import open_video, SceneManager, detect, AdaptiveDetector
from scenedetect.detectors import ContentDetector


def get_video_duration(video_path: str) -> float:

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


def get_shot_durations(video_path: str, threshold: int) -> List[float]:
    """
    Analiza un video para detectar los cortes de escena usando PySceneDetect.
    Devuelve una lista con la duración de cada plano en segundos.

    :param video_path: Ruta al archivo de video.
    :param threshold: Umbral de sensibilidad para ContentDetector (0-255).
                      El valor por defecto es ~27-30. Un valor más alto es MENOS sensible.
    """
    print(f"Analizando '{video_path}' con PySceneDetect (umbral: {threshold})...")

    # 1. Abrir el video y crear un gestor de escenas
    video = open_video(video_path)
    scene_manager = SceneManager()

    # 2. Añadir el algoritmo de detección
    # Usamos ContentDetector, que es el más común para cortes bruscos.
    scene_manager.add_detector(AdaptiveDetector(adaptive_threshold=threshold))

    # 3. Ejecutar la detección de escenas
    # Esto procesa el video frame a frame.
    scene_manager.detect_scenes(video)

    # 4. Obtener la lista de escenas detectadas
    # Cada 'scene' es una tupla con (FrameTimecode_inicio, FrameTimecode_fin)
    scene_list = scene_manager.get_scene_list()

    if not scene_list:
        print("Advertencia: No se detectaron cortes de escena. El video podría tener un solo plano.", file=sys.stderr)
        # Si no hay cortes, devolvemos la duración total del video.
        end_time = video.duration.get_seconds()
        return [end_time]

    print(f"Se detectaron {len(scene_list)} planos.")

    # 5. Calcular la duración de cada plano en segundos
    durations = [scene[1].get_seconds() - scene[0].get_seconds() for scene in scene_list]

    print(scene_list)
    return [round(d, 4) for d in durations]


def main():
    parser = argparse.ArgumentParser(
        description="Analiza un video para extraer su ritmo de edición (duración de planos)."
    )
    parser.add_argument(
        "--video",
        required=True,
        help="Ruta al archivo de video a analizar."
    )
    parser.add_argument(
        "--threshold",
        type=int,
        default=3,  # El default recomendado para ContentDetector es 27
        help="Umbral de sensibilidad para detectar cortes (0-255). Un valor más alto es MENOS sensible. Default: 27"
    )
    args = parser.parse_args()

    # ¡Toda la lógica de subprocess y regex desaparece!
    shot_durations = get_shot_durations(args.video, args.threshold)

    output_data = {
        "video_path": args.video,
        "parameters": {
            "pyscenedetect_threshold": args.threshold
        },
        "analysis_dimensions": {
            "rhythm": {
                "unit": "seconds",
                "data_points": shot_durations
            }
        }
    }

    print("\n--- RESULTADO DEL ANÁLISIS ---")
    print(json.dumps(output_data, indent=2))
    print("--------------------------")


if __name__ == "__main__":
    main()