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


def analyze_shot_features(video_path: str, shots: List[Tuple[float, float]], frame_step: int = 15) -> List[Dict]:
    """
    Analiza Color, Textura y Estructura.
    """
    results = []
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"Error: No se pudo abrir {video_path}", file=sys.stderr)
        return [{} for _ in shots]

    fps = cap.get(cv2.CAP_PROP_FPS) or 24

    # Pre-calculamos la diagonal una sola vez para normalizar
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    diagonal = np.sqrt(width ** 2 + height ** 2)

    print(f"Iniciando análisis completo. Frame step: {frame_step}")

    for i, (start_time, end_time) in enumerate(shots):
        # Listas para guardar los valores de LOS FRAMES MUESTREADOS
        vals_brightness = []
        vals_contrast = []
        vals_entropy = []  # Textura (Ruido)
        vals_edge_density = []  # Complejidad Visual (Cantidad de bordes)
        vals_straightness = []  # Estructura (Líneas rectas)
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
            vals_hue_means.append(calculate_circular_mean(hue.flatten()))

            # --- 2. PROCESAMIENTO ESTRUCTURAL ---

            # Canny Edge Detection
            edges = cv2.Canny(gray_frame, 50, 150)
            current_edge_density = np.count_nonzero(edges) / edges.size
            vals_edge_density.append(current_edge_density)

            # Hough Lines (Solo si hay bordes suficientes para analizar)
            current_straightness = 0.0
            if current_edge_density > 0.01:  # Pequeña optimización
                lines = cv2.HoughLinesP(edges, 1, np.pi / 180, threshold=50, minLineLength=50, maxLineGap=10)
                if lines is not None:
                    straight_len = 0
                    for line in lines:
                        x1, y1, x2, y2 = line[0]
                        straight_len += np.sqrt((x2 - x1) ** 2 + (y2 - y1) ** 2)
                    current_straightness = straight_len / diagonal

            vals_straightness.append(current_straightness)

        # Promedios finales del plano (promediamos solo lo muestreado)
        shot_metrics = {
            'avg_brightness': round(np.mean(vals_brightness), 4) if vals_brightness else 0,
            'avg_contrast': round(np.mean(vals_contrast), 4) if vals_contrast else 0,
            'avg_entropy': round(np.mean(vals_entropy), 4) if vals_entropy else 0,
            'avg_hue': round(calculate_circular_mean(vals_hue_means), 4) if vals_hue_means else 0,
            'edge_density': round(np.mean(vals_edge_density), 4) if vals_edge_density else 0,
            'straightness': round(np.mean(vals_straightness), 4) if vals_straightness else 0
        }
        results.append(shot_metrics)
        print(f"  -> Plano {i + 1}/{len(shots)} procesado.", end='\r')

    cap.release()
    return results