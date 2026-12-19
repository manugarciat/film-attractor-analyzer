import argparse
import os
import sys
import polars as pl
from detectors import rhythm_detector, color_detector, keyframe_detector, motion_detector, shot_size_detector, structure_detector
from film import Film

# --- Definición de Rutas Estándar ---
# Esto hace que el script sea más robusto y fácil de mantener.
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_RAW_DIR = os.path.join(BASE_DIR, "data", "raw")
DATA_PROCESSED_DIR = os.path.join(BASE_DIR, "data", "processed")


def main():
    parser = argparse.ArgumentParser(
        description="Analiza un video para extraer su 'ADN cinematográfico' y guardarlo en formato Parquet."
    )
    parser.add_argument("--video", required=True,
                        help="Nombre del archivo de video (ej. 'mi_video.mp4'). Debe estar en 'data/raw/'.")
    parser.add_argument("--output", default=None,
                        help="Opcional. Ruta completa del archivo Parquet de salida. Si no se especifica, se genera automáticamente.")
    parser.add_argument("--save-keyframes", action='store_true',
                        help="Activa la extracción de un keyframe por cada plano.")

    parser.add_argument("--threshold", type=float, default=3.0,
                        help="Umbral para AdaptiveDetector (más bajo = más sensible). Default: 3.0")
    parser.add_argument("--frame-step", type=int, default=15,
                        help="Intervalo de muestreo de frames para análisis visual. Default: 15")
    parser.add_argument(
        "--scale-factor",
        type=float,
        default=1.1,
        help="Parámetro scaleFactor para el detector de caras (más bajo es más sensible). Default: 1.1"
    )
    parser.add_argument(
        "--min-neighbors",
        type=int,
        default=4,
        help="Parámetro minNeighbors para el detector de caras (más bajo es más permisivo). Default: 4"
    )

    args = parser.parse_args()

    # --- Construcción de Rutas Inteligentes ---
    video_filename = args.video
    base_filename = os.path.splitext(video_filename)[0]

    video_path = os.path.join(DATA_RAW_DIR, video_filename)
    output_path = args.output or os.path.join(DATA_PROCESSED_DIR, f"{base_filename}.parquet")

    keyframes_output_dir = None
    if args.save_keyframes:
        keyframes_output_dir = os.path.join(DATA_PROCESSED_DIR, f"{base_filename}_keyframes")

    # --- Verificación de Archivos ---
    if not os.path.exists(video_path):
        print(f"Error: El archivo de video no se encuentra en la ruta esperada: {video_path}", file=sys.stderr)
        sys.exit(1)

    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    # --- Pipeline de Análisis ---
    print(f"Iniciando análisis completo para: {video_filename}")

    # 1. Ritmo
    shots = rhythm_detector.detect_shots(video_path, args.threshold)
    if not shots: return
    shots_data = [{'shot_number': i, 'start_time': s, 'end_time': e, 'duration': e - s} for i, (s, e) in
                  enumerate(shots)]

    # 2. Color
    color_metrics = color_detector.analyze_color_for_shots(video_path, shots, args.frame_step)
    for i, data in enumerate(color_metrics): shots_data[i].update(data)

    # 2.5 Estructura
    structure_metrics = structure_detector.analyze_structure_for_shots(video_path, shots, args.frame_step)
    for i, data in enumerate(structure_metrics): shots_data[i].update(data)

    # 3. Movimiento
    motion_metrics = motion_detector.analyze_motion_for_shots(video_path, shots, args.frame_step)
    for i, data in enumerate(motion_metrics): shots_data[i].update(data)

    # 4. Keyframes y Tamaño de Plano (Condicional)
    if keyframes_output_dir:
        keyframe_paths = keyframe_detector.extract_shot_keyframes(video_path, shots, keyframes_output_dir)
        if len(keyframe_paths) == len(shots_data):
            for i, path in enumerate(keyframe_paths): shots_data[i]['keyframe_path'] = path

            # Analizamos el tamaño de plano A PARTIR de los keyframes que acabamos de guardar
            shot_size_metrics = shot_size_detector.analyze_shot_size(
                keyframe_paths,
                args.scale_factor,
                args.min_neighbors
            )
            for i, data in enumerate(shot_size_metrics): shots_data[i].update(data)

    # --- Creación y Persistencia del Objeto Film ---
    print("\nÚltimo Paso: Creando el objeto Film y guardando los datos...")
    analyzed_film = Film(video_path, shots_data)
    analyzed_film.save_parquet(output_path)

    print("\nResumen de los primeros 5 planos:")
    with pl.Config(tbl_formatting="ASCII_FULL"):
        print(analyzed_film.shots_df.head(5))


if __name__ == "__main__":
    main()