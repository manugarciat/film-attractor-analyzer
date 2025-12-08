import cv2
import numpy as np
from skimage.measure import shannon_entropy
from skimage import color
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



    print(f"Iniciando análisis de color para {len(shots)} planos. Frame step: {frame_step}")

    # Width for Lab color processing (speed optimization)
    process_width = 320

    for i, (start_time, end_time) in enumerate(shots):
        # Listas para guardar los valores de LOS FRAMES MUESTREADOS
        vals_brightness = []
        vals_contrast = []
        vals_entropy = []  # Textura (Ruido) - Grayscale
        
        # New Lab metrics
        vals_L = []
        vals_a = []
        vals_b = []
        vals_entropy_lab = [] # Textura (Ruido) - L channel

        vals_hue_means = []

        start_frame = int(start_time * fps) + 1
        end_frame = int(end_time * fps) - 1

        for frame_num in range(start_frame, end_frame, frame_step):
            cap.set(cv2.CAP_PROP_POS_FRAMES, frame_num)
            ret, frame = cap.read()
            if not ret: continue

            # --- 1. PROCESAMIENTO BÁSICO (Grayscale) ---
            gray_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

            # Color metrics (Legacy)
            vals_brightness.append(np.mean(gray_frame))
            vals_contrast.append(np.std(gray_frame))

            # Entropía (Legacy)
            vals_entropy.append(shannon_entropy(gray_frame))

            # Hue (Circular mean del frame actual)
            hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
            hue = hsv[:, :, 0].astype(np.float32) * 2
            vals_hue_means.extend(hue.flatten())
            
            # --- 2. LAB COLOR ANALYSIS (Topological) ---
            h, w = frame.shape[:2]
            scale = process_width / w
            small_frame = cv2.resize(frame, (process_width, int(h * scale)))
            
            # OpenCV loads in BGR, convert to RGB first as skimage expects RGB
            rgb_frame = cv2.cvtColor(small_frame, cv2.COLOR_BGR2RGB)
            lab_frame = color.rgb2lab(rgb_frame) # Returns floats: L(0-100), a/b(-128 to 128)

            # Promedio DEL FRAME (Centroide del frame actual)
            mean_L_frame = np.mean(lab_frame[:, :, 0])
            mean_a_frame = np.mean(lab_frame[:, :, 1])
            mean_b_frame = np.mean(lab_frame[:, :, 2])
            
            vals_L.append(mean_L_frame)
            vals_a.append(mean_a_frame)
            vals_b.append(mean_b_frame)

            # Entropía sobre L channel
            vals_entropy_lab.append(shannon_entropy(lab_frame[:, :, 0]))


        shot_metrics = {
            'avg_brightness': round(np.mean(vals_brightness), 4) if vals_brightness else 0,
            'avg_contrast': round(np.mean(vals_contrast), 4) if vals_contrast else 0,
            'avg_entropy': round(np.mean(vals_entropy), 4) if vals_entropy else 0,
            'avg_hue': round(calculate_circular_mean(vals_hue_means), 4) if vals_hue_means else 0,
            
            # New Lab Metrics
            'avg_L': round(np.mean(vals_L), 4) if vals_L else 0,
            'avg_a': round(np.mean(vals_a), 4) if vals_a else 0,
            'avg_b': round(np.mean(vals_b), 4) if vals_b else 0,
            'avg_entropy_lab': round(np.mean(vals_entropy_lab), 4) if vals_entropy_lab else 0,
            'color_dynamic_range': round(np.std(vals_a) + np.std(vals_b), 4) if vals_a else 0
        }
        results.append(shot_metrics)
        print(f"  -> Plano {i + 1}/{len(shots)} procesado.", end='\r')

    cap.release()
    return results