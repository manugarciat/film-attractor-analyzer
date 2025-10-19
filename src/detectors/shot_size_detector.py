import cv2
from typing import List, Dict


def analyze_shot_size(keyframe_paths: List[str], scale_factor: float = 1.1, min_neighbors: int = 4) -> List[Dict]:
    """
    Analiza el tamaño de plano para cada keyframe usando detectores de cara frontal y de perfil.

    :param keyframe_paths: Lista de rutas a las imágenes de los keyframes.
    :param scale_factor: Parámetro de sensibilidad para detectMultiScale. Más bajo = más sensible.
    :param min_neighbors: Parámetro de confianza para detectMultiScale. Más bajo = más permisivo.
    """
    print("Iniciando análisis de tamaño de plano (con detectores frontal y de perfil)...")

    # --- Cargar AMBOS clasificadores ---
    frontal_face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
    profile_face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_profileface.xml')

    results = []
    for i, path in enumerate(keyframe_paths):
        shot_info = {'shot_size_category': 'unknown', 'face_size_ratio': 0.0, 'detection_type': 'none'}

        if not path:
            results.append(shot_info)
            continue

        frame = cv2.imread(path)
        if frame is None:
            results.append(shot_info)
            continue

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        frame_height = frame.shape[0]

        # --- Estrategia de Detección en Cascada ---
        # 1. Intentar detectar caras frontales
        faces = frontal_face_cascade.detectMultiScale(gray, scaleFactor=scale_factor, minNeighbors=min_neighbors)
        detection_type = 'frontal'

        # 2. Si no se encuentran, intentar detectar caras de perfil
        if len(faces) == 0:
            faces = profile_face_cascade.detectMultiScale(gray, scaleFactor=scale_factor, minNeighbors=min_neighbors)
            detection_type = 'profile'

        if len(faces) > 0:
            # Si se encuentra alguna cara, procesar la más grande
            _x, _y, _w, h = max(faces, key=lambda rect: rect[3])

            ratio = h / frame_height

            category = "Long Shot"
            if ratio > 0.4:
                category = "Close-up"
            elif ratio > 0.2:
                category = "Medium Shot"
            elif ratio > 0.1:
                category = "Full Shot"

            shot_info = {
                'shot_size_category': category,
                'face_size_ratio': round(ratio, 4),
                'detection_type': detection_type
            }
        else:
            # Si no se encuentra ninguna cara con ninguno de los dos detectores
            shot_info['shot_size_category'] = 'Non-Human Shot'

        results.append(shot_info)
        print(f"  -> Keyframe {i + 1}/{len(keyframe_paths)} analizado.", end='\r')

    print("\nAnálisis de tamaño de plano completado.")
    return results