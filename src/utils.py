import subprocess
import sys
import cv2
import numpy as np

def get_video_duration(video_path: str) -> float:

    command = [
        "ffprobe",
        "-v", "error",
        "-show_entries", "format=duration",
        "-of", "default=noprint_wrappers=1:nokey=1",
        video_path
    ]
    try:
        result = subprocess.run(command, capture_output=True, text=True, check=True)
        return float(result.stdout.strip())
    except FileNotFoundError:
        print("Error: ffprobe no se encuentra. Asegúrate de que FFmpeg esté instalado y en el PATH del sistema.",
              file=sys.stderr)
        sys.exit(1)
    except subprocess.CalledProcessError as e:
        print(f"Error al obtener la duración del video: {e.stderr}", file=sys.stderr)
        sys.exit(1)


def get_crop_dimensions(video_path: str, num_frames_to_sample: int = 10, threshold: int = 10) -> tuple[
                                                                                                     int, int, int, int] | None:
    """
    Analiza un video para detectar las barras de letterbox/pillarbox y devuelve
    las dimensiones de recorte (x, y, w, h).

    :param video_path: Ruta al archivo de video.
    :param num_frames_to_sample: Número de frames a analizar para obtener un promedio robusto.
    :param threshold: Umbral de brillo para considerar un píxel como "negro".
    :return: Una tupla (x, y, w, h) con el área de recorte.
    """
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return None

    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    x_coords, y_coords = [], []

    # Muestrear varios frames del video para encontrar los bordes de forma robusta
    for i in range(num_frames_to_sample):
        frame_num = int(frame_count * (i + 1) / (num_frames_to_sample + 1))
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_num)
        ret, frame = cap.read()
        if not ret:
            continue

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        # Encontrar bordes horizontales (letterbox)
        row_means = np.mean(gray, axis=1)
        non_black_rows = np.where(row_means > threshold)[0]
        if non_black_rows.size > 0:
            y_coords.append(non_black_rows[0])
            y_coords.append(non_black_rows[-1])

        # Encontrar bordes verticales (pillarbox)
        col_means = np.mean(gray, axis=0)
        non_black_cols = np.where(col_means > threshold)[0]
        if non_black_cols.size > 0:
            x_coords.append(non_black_cols[0])
            x_coords.append(non_black_cols[-1])

    cap.release()

    if not x_coords or not y_coords:
        return 0, 0, frame_width, frame_height  # No se detectaron bordes

    # Usar los bordes más "internos" detectados en todas las muestras
    x = max([min(x_coords) for x_coords in np.array_split(x_coords, num_frames_to_sample)])
    w = min([max(x_coords) for x_coords in np.array_split(x_coords, num_frames_to_sample)]) - x
    y = max([min(y_coords) for y_coords in np.array_split(y_coords, num_frames_to_sample)])
    h = min([max(y_coords) for y_coords in np.array_split(y_coords, num_frames_to_sample)]) - y

    # Asegurarse de que las dimensiones son válidas
    x = max(0, x)
    y = max(0, y)
    w = min(frame_width - x, w)
    h = min(frame_height - y, h)

    print(f"Bordes detectados. Recortando a: x={x}, y={y}, w={w}, h={h}")
    return x, y, w, h