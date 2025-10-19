import subprocess
import argparse
import re
import os
import sys

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_RAW_DIR = os.path.join(BASE_DIR, "data", "raw")


def preprocess_video(video_filename: str):
    input_path = os.path.join(DATA_RAW_DIR, video_filename)
    if not os.path.exists(input_path):
        print(f"Error: El archivo de video no se encuentra en {input_path}", file=sys.stderr)
        return

    print(f"Paso 1: Detectando dimensiones de recorte para '{video_filename}'...")

    cropdetect_command = ["ffmpeg", "-i", input_path, "-vf", "cropdetect", "-f", "null", "-"]

    try:
        # La salida de cropdetect a menudo se considera un error, por lo que la capturamos de esta manera
        result = subprocess.run(cropdetect_command, capture_output=True, text=True, check=False)
    except FileNotFoundError:
        print("Error: ffmpeg no se encuentra. Asegúrate de que FFmpeg esté instalado.", file=sys.stderr)
        return

    crop_dimensions = None
    matches = re.findall(r"crop=\d+:\d+:\d+:\d+", result.stderr)
    if matches:
        crop_dimensions = matches[-1]
        print(f"Dimensiones de recorte detectadas: {crop_dimensions}")
    else:
        print("No se detectaron bordes para recortar. El video ya está limpio.")
        return

    base_name, extension = os.path.splitext(video_filename)
    output_filename = f"{base_name}_cropped{extension}"
    output_path = os.path.join(DATA_RAW_DIR, output_filename)

    print(
        f"Paso 2: Creando video recortado en '{output_path}' (esto puede tardar un poco ya que requiere re-codificación)...")

    crop_command = [
        "ffmpeg",
        "-i", input_path,
        "-vf", crop_dimensions,
        "-c:a", "copy",
        output_path
    ]

    try:
        # Usamos -y para sobreescribir el archivo de salida si ya existe
        subprocess.run(["ffmpeg", "-y"] + crop_command[1:], check=True)
        print("¡Proceso completado con éxito!")
        print(f"Ahora puedes ejecutar el análisis principal usando: --video \"{output_filename}\"")
    except subprocess.CalledProcessError as e:
        print(f"Error al crear el video recortado: {e}", file=sys.stderr)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Pre-procesa un video para eliminar las barras de letterbox/pillarbox."
    )
    parser.add_argument("--video", required=True,
                        help="Nombre del archivo de video a procesar (debe estar en 'data/raw/').")
    args = parser.parse_args()

    preprocess_video(args.video)