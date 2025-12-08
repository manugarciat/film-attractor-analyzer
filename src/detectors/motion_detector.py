import cv2
import numpy as np
from typing import List, Tuple, Dict
import sys


def analyze_motion_for_shots(
        video_path: str,
        shots: List[Tuple[float, float]],
        frame_step: int = 15,
        normalize: bool = True  # <-- Nueva opción para normalizar
) -> List[Dict]:
    """
    Analiza la cantidad de movimiento promedio para cada plano usando Flujo Óptico.
    """
    results = []
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"Error: No se pudo abrir el video en {video_path}", file=sys.stderr)
        return [{} for _ in shots]

    fps = cap.get(cv2.CAP_PROP_FPS) or 24
    frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    # Calcular el normalizador (la diagonal de la imagen) si es necesario
    diagonal = np.sqrt(frame_width ** 2 + frame_height ** 2) if normalize else 1.0

    print(f"Iniciando análisis de movimiento para {len(shots)} planos...")

    for i, (start_time, end_time) in enumerate(shots):
        shot_motion_magnitudes = []

        start_frame_num = int(start_time * fps)
        end_frame_num = int(end_time * fps)

        cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, start_frame_num - 1))
        ret, prev_frame = cap.read()
        if not ret:
            results.append({'avg_motion': 0.0})
            continue

        prev_gray = cv2.cvtColor(prev_frame, cv2.COLOR_BGR2GRAY)

        for frame_num in range(start_frame_num, end_frame_num, frame_step):
            cap.set(cv2.CAP_PROP_POS_FRAMES, frame_num)
            ret, frame = cap.read()
            if not ret: break

            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            flow = cv2.calcOpticalFlowFarneback(prev_gray, gray, None, 0.5, 3, 15, 3, 5, 1.2, 0)

            mag, _ = cv2.cartToPolar(flow[..., 0], flow[..., 1])

            # Normalizar la magnitud si la opción está activada
            normalized_mag = mag / diagonal * 100 if normalize else mag
            shot_motion_magnitudes.append(np.mean(normalized_mag))

            prev_gray = gray

        shot_metrics = {
            'avg_motion': round(np.mean(shot_motion_magnitudes), 6) if shot_motion_magnitudes else 0.0
        }
        results.append(shot_metrics)
        print(f"  -> Plano {i + 1}/{len(shots)} procesado.", end='\r')

    cap.release()
    print("\nAnálisis de movimiento completado.")
    return results