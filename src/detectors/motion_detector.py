import cv2
import numpy as np
from typing import List, Tuple, Dict
import sys


def analyze_motion_for_shots(video_path: str, shots: List[Tuple[float, float]], frame_step: int = 15) -> List[Dict]:
    """
    Analiza la cantidad de movimiento promedio para cada plano usando Flujo Óptico.
    Muestrea los frames dentro de cada plano para mayor eficiencia.

    :param video_path: Ruta al archivo de video.
    :param shots: Lista de tuplas (start_time, end_time) para cada plano.
    :param frame_step: Intervalo de muestreo de frames.
    :return: Una lista de diccionarios, uno por cada plano, con la métrica de movimiento.
    """
    results = []
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"Error: No se pudo abrir el video en {video_path}", file=sys.stderr)
        return [{} for _ in shots]

    fps = cap.get(cv2.CAP_PROP_FPS) or 24

    print(f"Iniciando análisis de movimiento para {len(shots)} planos...")

    for i, (start_time, end_time) in enumerate(shots):
        shot_motion_magnitudes = []

        start_frame_num = int(start_time * fps) + 1
        end_frame_num = int(end_time * fps) - 1

        # Para el flujo óptico, necesitamos el frame anterior, así que empezamos la lectura un frame antes
        cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, start_frame_num - 1))
        ret, prev_frame = cap.read()
        if not ret:
            results.append({'avg_motion': 0.0})
            continue

        prev_gray = cv2.cvtColor(prev_frame, cv2.COLOR_BGR2GRAY)

        # Iterar sobre los frames del plano, aplicando el muestreo
        for frame_num in range(start_frame_num, end_frame_num, frame_step):
            cap.set(cv2.CAP_PROP_POS_FRAMES, frame_num)
            ret, frame = cap.read()
            if not ret:
                break

            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

            # Calcular el flujo óptico denso (algoritmo de Farneback)
            flow = cv2.calcOpticalFlowFarneback(prev_gray, gray, None, 0.5, 3, 15, 3, 5, 1.2, 0)

            # Calcular la magnitud promedio del vector de movimiento para este par de frames
            mag, _ = cv2.cartToPolar(flow[..., 0], flow[..., 1])
            shot_motion_magnitudes.append(np.mean(mag))

            # Actualizar el frame anterior para la siguiente iteración
            prev_gray = gray

        # Calcular el promedio de las magnitudes de movimiento para el plano completo
        shot_metrics = {
            'avg_motion': round(np.mean(shot_motion_magnitudes), 4) if shot_motion_magnitudes else 0.0
        }
        results.append(shot_metrics)
        print(f"  -> Plano {i + 1}/{len(shots)} procesado.", end='\r')

    cap.release()
    print("\nAnálisis de movimiento completado.")
    return results