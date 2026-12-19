import cv2
import os
from typing import List, Tuple


def extract_shot_keyframes(video_path: str, shots: List[Tuple[float, float]], output_dir: str) -> List[str]:
    """
    Extrae el frame del medio de cada plano y lo guarda como una imagen JPEG.

    :param video_path: Ruta al archivo de video.
    :param shots: Lista de tuplas (start_time, end_time) para cada plano.
    :param output_dir: Directorio donde se guardarán las imágenes de los keyframes.
    :return: Una lista con las rutas relativas a cada keyframe guardado.
    """
    # Crear el directorio de salida si no existe
    os.makedirs(output_dir, exist_ok=True)
    print(f"Extrayendo keyframes en el directorio: {output_dir}")

    keyframe_paths = []
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"Error: No se pudo abrir el video en {video_path}")
        return ["" for _ in shots]

    fps = cap.get(cv2.CAP_PROP_FPS) or 24

    for i, (start_time, end_time) in enumerate(shots):
        start_frame = int(start_time * fps)
        end_frame = int(end_time * fps)

        # Calcular el número del frame del medio
        middle_frame = start_frame + (end_frame - start_frame) // 2

        # Posicionar el video en el frame deseado
        cap.set(cv2.CAP_PROP_POS_FRAMES, middle_frame)
        ret, frame = cap.read()

        if ret:
            # Crear un nombre de archivo único y ordenado
            # 'i:04d' asegura que los números tengan 4 dígitos (0001, 0002, etc.)
            filename = f"shot_{i:04d}_frame_{middle_frame}.jpg"
            output_path = os.path.join(output_dir, filename)

            # Guardar el frame como una imagen
            cv2.imwrite(output_path, frame)
            keyframe_paths.append(output_path.replace("\\", "/"))
        else:
            # Si no se puede leer el frame, añadir una ruta vacía
            keyframe_paths.append("")

        print(f"  -> Keyframe para el plano {i + 1}/{len(shots)} extraído.", end='\r')

    cap.release()
    print("\nExtracción de keyframes completada.")
    return keyframe_paths