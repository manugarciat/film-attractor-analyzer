import cv2
import numpy as np
from skimage.measure import shannon_entropy
from typing import List, Tuple, Dict
import sys


def analyze_color_for_shots(video_path: str, shots: List[Tuple[float, float]], frame_step: int = 10) -> List[Dict]:
    """
    Analiza métricas de color y textura (brillo, contraste, entropía) para cada plano.
    Muestrea los frames dentro de cada plano para mayor eficiencia.

    :param video_path: Ruta al archivo de video.
    :param shots: Una lista de tuplas (start_time, end_time) para cada plano.
    :param frame_step: Intervalo de muestreo. Procesa uno de cada N frames.
    :return: Una lista de diccionarios, uno por cada plano, con las métricas calculadas.
    """
    results = []
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"Error: No se pudo abrir el video en {video_path}", file=sys.stderr)
        return [{} for _ in shots]

    fps = cap.get(cv2.CAP_PROP_FPS)
    if fps == 0:
        print("Error: No se pudo obtener el FPS del video. Usando un valor por defecto de 24.", file=sys.stderr)
        fps = 24

    print(f"Iniciando análisis de color para {len(shots)} planos (muestreando cada {frame_step} frames)...")

    for i, (start_time, end_time) in enumerate(shots):
        # Listas para almacenar las métricas de cada frame muestreado en este plano
        shot_brightness = []
        shot_contrast = []
        shot_entropy = []

        # Convertir tiempos a números de frame
        start_frame = int(start_time * fps)
        end_frame = int(end_time * fps)

        # Iterar solo sobre los frames muestreados
        for frame_num in range(start_frame, end_frame, frame_step):
            cap.set(cv2.CAP_PROP_POS_FRAMES, frame_num)
            ret, frame = cap.read()
            if not ret:
                continue  # Si no se puede leer el frame, se salta

            # Convertir a escala de grises para los cálculos
            gray_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

            # 1. Brillo (la media de los valores de los píxeles)
            shot_brightness.append(np.mean(gray_frame))

            # 2. Contraste (la desviación estándar de los valores de los píxeles)
            shot_contrast.append(np.std(gray_frame))

            # 3. Entropía (complejidad/detalle visual)
            shot_entropy.append(shannon_entropy(gray_frame))

        # Calcular el promedio de las métricas para el plano completo
        shot_metrics = {
            'avg_brightness': round(np.mean(shot_brightness), 4) if shot_brightness else 0.0,
            'avg_contrast': round(np.mean(shot_contrast), 4) if shot_contrast else 0.0,
            'avg_entropy': round(np.mean(shot_entropy), 4) if shot_entropy else 0.0,
        }
        results.append(shot_metrics)

        # Imprimir progreso para que no parezca que está colgado
        print(f"  -> Plano {i + 1}/{len(shots)} procesado.", end='\r')

    cap.release()
    print("\nAnálisis de color completado.")
    return results