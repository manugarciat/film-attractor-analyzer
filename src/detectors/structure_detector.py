import cv2
import numpy as np
from typing import List, Tuple, Dict
import sys

def analyze_structure_for_shots(video_path: str, shots: List[Tuple[float, float]], frame_step: int = 15) -> List[Dict]:
    """
    Analiza la Estructura (Canny detection y Hough lines).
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

    print(f"Iniciando análisis de estructura. Frame step: {frame_step}")

    for i, (start_time, end_time) in enumerate(shots):
        # Listas para guardar los valores de LOS FRAMES MUESTREADOS
        vals_edge_density = []  # Complejidad Visual (Cantidad de bordes)
        vals_straightness = []  # Estructura (Líneas rectas)

        start_frame = int(start_time * fps) + 1
        end_frame = int(end_time * fps) - 1

        for frame_num in range(start_frame, end_frame, frame_step):
            cap.set(cv2.CAP_PROP_POS_FRAMES, frame_num)
            ret, frame = cap.read()
            if not ret: continue

            # Grayscale
            gray_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

            # --- PROCESAMIENTO ESTRUCTURAL ---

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

        # Promedios finales del plano
        shot_metrics = {
            'edge_density': round(np.mean(vals_edge_density), 4) if vals_edge_density else 0,
            'straightness': round(np.mean(vals_straightness), 4) if vals_straightness else 0
        }
        results.append(shot_metrics)
        print(f"  -> Plano {i + 1}/{len(shots)} procesado (estructura).", end='\r')

    cap.release()
    print("\nAnálisis de estructura completado.")
    return results
