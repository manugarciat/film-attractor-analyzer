import cv2
import numpy as np
from skimage.measure import shannon_entropy
from typing import List, Tuple, Dict
import sys


def calculate_circular_mean(angles_deg: List[float]) -> float:
    """
    Calcula el promedio circular de una lista de ángulos en grados.
    """
    if not angles_deg: return 0.0
    angles_rad = np.deg2rad(angles_deg)
    mean_cos = np.mean(np.cos(angles_rad))
    mean_sin = np.mean(np.sin(angles_rad))
    mean_angle_rad = np.arctan2(mean_sin, mean_cos)
    return (np.rad2deg(mean_angle_rad) + 360) % 360


def analyze_color_for_shots(video_path: str, shots: List[Tuple[float, float]], frame_step: int = 15) -> List[Dict]:
    """
    Analiza Color y Textura.
    """
    results = []
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"Error: No se pudo abrir {video_path}", file=sys.stderr)
        return [{} for _ in shots]

    fps = cap.get(cv2.CAP_PROP_FPS) or 24



    print(f"Iniciando análisis completo. Frame step: {frame_step}")

    for i, (start_time, end_time) in enumerate(shots):
        # Listas para guardar los valores de LOS FRAMES MUESTREADOS
        vals_brightness = []
        vals_contrast = []
        vals_entropy = []  # Textura (Ruido)

        vals_hue_means = []

        start_frame = int(start_time * fps) + 1
        end_frame = int(end_time * fps) - 1

        for frame_num in range(start_frame, end_frame, frame_step):
            cap.set(cv2.CAP_PROP_POS_FRAMES, frame_num)
            ret, frame = cap.read()
            if not ret: continue

            # --- 1. PROCESAMIENTO BÁSICO (Grayscale) ---
            gray_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

            # Color metrics
            vals_brightness.append(np.mean(gray_frame))
            vals_contrast.append(np.std(gray_frame))

            # Entropía
            vals_entropy.append(shannon_entropy(gray_frame))

            # Hue (Circular mean del frame actual)
            hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
            hue = hsv[:, :, 0].astype(np.float32) * 2
            vals_hue_means.extend(hue.flatten())


        shot_metrics = {
            'avg_brightness': round(np.mean(vals_brightness), 4) if vals_brightness else 0,
            'avg_contrast': round(np.mean(vals_contrast), 4) if vals_contrast else 0,
            'avg_entropy': round(np.mean(vals_entropy), 4) if vals_entropy else 0,
            'avg_hue': round(calculate_circular_mean(vals_hue_means), 4) if vals_hue_means else 0,
        }
        results.append(shot_metrics)
        print(f"  -> Plano {i + 1}/{len(shots)} procesado.", end='\r')

    cap.release()
    return results