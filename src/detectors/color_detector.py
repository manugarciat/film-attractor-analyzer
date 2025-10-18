import cv2
from typing import List, Tuple, Dict


# from skimage.measure import shannon_entropy # <-- La importarás más adelante

def analyze_color_for_shots(video_path: str, shots: List[Tuple[float, float]]) -> List[Dict]:
    """
    Analiza las métricas de color (brillo, entropía, etc.) para cada plano de un video.

    :param video_path: Ruta al archivo de video.
    :param shots: Una lista de tuplas (start_time, end_time) para cada plano.
    :return: Una lista de diccionarios, uno por cada plano, con las métricas de color.
    """

    # --- TAREA PARA EL FUTURO ---
    # 1. Abre el video con cv2.VideoCapture(video_path).
    # 2. Itera sobre cada 'shot' en la lista 'shots'.
    # 3. Para cada shot, busca los frames que corresponden a su intervalo de tiempo.
    # 4. Para cada frame en el shot:
    #    a. Conviértelo a escala de grises.
    #    b. Calcula el brillo promedio (cv2.mean).
    #    c. Calcula la entropía (shannon_entropy).
    #    d. Calcula el contraste (desviación estándar de los píxeles).
    # 5. Calcula el promedio de estas métricas para todos los frames del shot.
    # 6. Devuelve una lista de diccionarios, ej: [{'avg_brightness': 120.5, 'avg_entropy': 6.1}, ...]

    print("ADVERTENCIA: El detector de color aún no está implementado.")
    # Devolvemos una lista de diccionarios vacíos del mismo tamaño que los shots
    return [{} for _ in shots]