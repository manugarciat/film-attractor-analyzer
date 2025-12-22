import subprocess
import argparse
import re
import os
import sys

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_RAW_DIR = os.path.join(BASE_DIR, "data", "raw")


def preprocess_video(video_filename: str, apply_crop: bool = False):
    input_path = os.path.join(DATA_RAW_DIR, video_filename)
    if not os.path.exists(input_path):
        print(f"Error: El archivo de video no se encuentra en {input_path}", file=sys.stderr)
        return

    filters = []

    if apply_crop:
        print(f"Paso 1: Detectando dimensiones de recorte para '{video_filename}'...")

        cropdetect_command = ["ffmpeg", "-i", input_path, "-vf", "cropdetect", "-f", "null", "-"]

        try:
            # La salida de cropdetect a menudo se considera un error, por lo que la capturamos de esta manera
            result = subprocess.run(cropdetect_command, capture_output=True, text=True, check=False)
            matches = re.findall(r"crop=\d+:\d+:\d+:\d+", result.stderr)
            if matches:
                crop_dimensions = matches[-1]
                print(f"Dimensiones de recorte detectadas: {crop_dimensions}")
                filters.append(crop_dimensions)
            else:
                print("No se detectaron bordes para recortar. Se mantendrán las proporciones originales.")
        except FileNotFoundError:
            print("Error: ffmpeg no se encuentra. Asegúrate de que FFmpeg esté instalado.", file=sys.stderr)
            return
    else:
        print("Paso 1: Omitiendo recorte (usa --crop para activarlo).")

    # Agregar filtro de redimensionamiento (max ancho 640, mantener ratio)
    filters.append("scale='min(640,iw)':-2")
    vf_string = ",".join(filters)

    base_name, _ = os.path.splitext(video_filename)
    output_filename = f"{base_name}_processed.mp4"
    output_path = os.path.join(DATA_RAW_DIR, output_filename)

    print(
        f"Paso 2: Procesando video (crop + resize + re-encoding to mp4) en '{output_path}'...")

    crop_command = [
        "ffmpeg",
        "-i", input_path,
        "-vf", vf_string,
        "-c:v", "libx264",
        "-c:a", "aac",
        output_path
    ]

    try:
        # Usamos -y para sobreescribir el archivo de salida si ya existe
        subprocess.run(["ffmpeg", "-y"] + crop_command[1:], check=True)
        print("¡Proceso completado con éxito!")
        print(f"Ahora puedes ejecutar el análisis principal usando: --video \"{output_filename}\"")
    except subprocess.CalledProcessError as e:
        print(f"Error al procesar el video: {e}", file=sys.stderr)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Pre-procesa un video: elimina bordes negros y redimensiona a max 640px de ancho."
    )
    parser.add_argument("--video", required=True,
                        help="Nombre del archivo de video a procesar (debe estar en 'data/raw/').")
    parser.add_argument("--crop", action="store_true",
                        help="Si se activa, intenta detectar y recortar bordes negros.")
    args = parser.parse_args()

    preprocess_video(args.video, apply_crop=args.crop)