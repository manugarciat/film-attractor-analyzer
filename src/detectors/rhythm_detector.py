from scenedetect import open_video, SceneManager
from scenedetect.detectors import AdaptiveDetector
from typing import List, Tuple


def detect_shots(video_path: str, threshold: int = 3) -> List[Tuple[float, float]]:
    """
    Analiza un video para detectar cortes de escena usando PySceneDetect.

    :param video_path: Ruta al archivo de video.
    :param threshold: Umbral de sensibilidad para ContentDetector (0-255). Default: 3.
    :return: Una lista de tuplas, donde cada tupla es (timestamp_inicio, timestamp_fin) de un plano.
    """
    try:
        video = open_video(video_path)
        scene_manager = SceneManager()
        scene_manager.add_detector(AdaptiveDetector(adaptive_threshold=threshold))
        scene_manager.detect_scenes(video)
        scene_list = scene_manager.get_scene_list()

        if not scene_list:
            end_time = video.duration.get_seconds()
            return [(0.0, end_time)]

        # Convertimos la lista de escenas a tuplas de (start_seconds, end_seconds)
        return [(scene[0].get_seconds(), scene[1].get_seconds()) for scene in scene_list]
    except Exception as e:
        print(f"Error en la detección de planos: {e}")
        return []