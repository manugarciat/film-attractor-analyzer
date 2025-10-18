import argparse
import os
from detectors import rhythm_detector, color_detector, keyframe_detector  # <-- Importamos el nuevo detector
from film import Film


def main():
    parser = argparse.ArgumentParser(
        description="Analiza un video para extraer su 'ADN cinematográfico' y guardarlo en formato Parquet."
    )
    # ... (argumentos --video, --output, --threshold, --frame-step se mantienen igual) ...
    parser.add_argument("--video", required=True, help="Ruta al archivo de video a analizar.")
    parser.add_argument("--output", required=True, help="Ruta del archivo Parquet de salida.")
    parser.add_argument("--threshold", type=int, default=3, help="Umbral para PySceneDetect (0-255). Default: 3")
    parser.add_argument("--frame-step", type=int, default=15,
                        help="Intervalo de muestreo de frames para análisis visual. Default: 15")

    # AÑADIMOS UN NUEVO ARGUMENTO OPCIONAL PARA LOS KEYFRAMES
    parser.add_argument("--extract-keyframes", type=str, default=None,
                        help="Opcional. Directorio para guardar los keyframes de cada plano.")

    args = parser.parse_args()

    # --- 1. Análisis de Ritmo ---
    print("Paso 1: Detectando planos...")
    shots = rhythm_detector.detect_shots(args.video, args.threshold)
    if not shots:
        print("No se pudieron detectar planos. Abortando.")
        return

    shots_data = []
    for i, (start, end) in enumerate(shots):
        shots_data.append({
            'shot_number': i,
            'start_time': start,
            'end_time': end,
            'duration': end - start
        })

    # --- 2. Análisis Visual (Color, etc.) ---
    print("\nPaso 2: Analizando métricas de color y textura...")
    color_metrics = color_detector.analyze_color_for_shots(args.video, shots, args.frame_step)
    for i, data in enumerate(color_metrics):
        shots_data[i].update(data)

    # --- 3. EXTRACCIÓN DE KEYFRAMES (NUEVO PASO) ---
    if args.extract_keyframes:
        print("\nPaso 3: Extrayendo keyframes de referencia...")
        keyframe_paths = keyframe_detector.extract_shot_keyframes(args.video, shots, args.extract_keyframes)

        # Añadimos la ruta de cada keyframe a nuestros datos
        if len(keyframe_paths) == len(shots_data):
            for i, path in enumerate(keyframe_paths):
                shots_data[i]['keyframe_path'] = path
        else:
            print("Advertencia: El número de keyframes extraídos no coincide con el número de planos.")

    # --- 4. Creación y Persistencia del Objeto Film ---
    print("\nPaso 4: Creando el objeto Film y guardando los datos...")
    analyzed_film = Film(args.video, shots_data)
    print(analyzed_film)

    analyzed_film.save_parquet(args.output)

    print("\nResumen de los primeros 5 planos:")
    print(analyzed_film.shots_df.head(5))


if __name__ == "__main__":
    main()