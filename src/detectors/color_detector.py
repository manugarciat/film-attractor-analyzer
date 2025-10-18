import cv2
import numpy as np
from skimage.measure import shannon_entropy
from typing import List, Tuple, Dict
import sys


def calculate_circular_mean(angles_deg: List[float]) -> float:
    """
    Calcula el promedio circular de una lista de ángulos en grados.
    """
    if not angles_deg:
        return 0.0
    # Convertir grados a radianes para las funciones trigonométricas
    angles_rad = np.deg2rad(angles_deg)

    # Promediar los componentes x e y de los vectores unitarios
    mean_cos = np.mean(np.cos(angles_rad))
    mean_sin = np.mean(np.sin(angles_rad))

    # Calcular el ángulo promedio usando atan2
    mean_angle_rad = np.arctan2(mean_sin, mean_cos)

    # Convertir de vuelta a grados y asegurar que esté en el rango 0-360
    mean_angle_deg = np.rad2deg(mean_angle_rad)
    return (mean_angle_deg + 360) % 360


def analyze_color_for_shots(video_path: str, shots: List[Tuple[float, float]], frame_step: int = 15) -> List[Dict]:
    """
    Analiza métricas de color (brillo, contraste, entropía y hue promedio) para cada plano.
    """
    results = []
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"Error: No se pudo abrir el video en {video_path}", file=sys.stderr)
        return [{} for _ in shots]

    fps = cap.get(cv2.CAP_PROP_FPS) or 24

    print(f"Iniciando análisis de color y textura para {len(shots)} planos (muestreando cada {frame_step} frames)...")

    for i, (start_time, end_time) in enumerate(shots):
        shot_brightness, shot_contrast, shot_entropy, shot_hues = [], [], [], []

        start_frame = int(start_time * fps) + 1 #sumo 1 por las dudas que tome el plano anterior
        end_frame = int(end_time * fps) - 1 # lo mismo

        for frame_num in range(start_frame, end_frame, frame_step):
            cap.set(cv2.CAP_PROP_POS_FRAMES, frame_num)
            ret, frame = cap.read()
            if not ret:
                continue

            # --- ANÁLISIS DE HUE ---
            # 1. Convertir a espacio de color HSV
            hsv_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
            hue_channel = hsv_frame[:, :, 0]

            # OpenCV usa un rango de 0-179 para hue. Lo escalamos a 0-359.
            hue_channel_360 = hue_channel.astype(np.float32) * 2
            # Almacenamos todos los valores de hue de los píxeles del frame
            shot_hues.extend(hue_channel_360.flatten())

            # --- ANÁLISIS DE ESCALA DE GRISES ---
            gray_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            shot_brightness.append(np.mean(gray_frame))
            shot_contrast.append(np.std(gray_frame))
            shot_entropy.append(shannon_entropy(gray_frame))

        # Calcular el promedio de las métricas para el plano completo
        shot_metrics = {
            'avg_brightness': round(np.mean(shot_brightness), 4) if shot_brightness else 0.0,
            'avg_contrast': round(np.mean(shot_contrast), 4) if shot_contrast else 0.0,
            'avg_entropy': round(np.mean(shot_entropy), 4) if shot_entropy else 0.0,
            # Calculamos el promedio circular de TODOS los hues del plano
            'avg_hue': round(calculate_circular_mean(shot_hues), 4) if shot_hues else 0.0,
        }
        results.append(shot_metrics)

        print(f"  -> Plano {i + 1}/{len(shots)} procesado.", end='\r')

    cap.release()
    print("\nAnálisis de color y textura completado.")
    return results