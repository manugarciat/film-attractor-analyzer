import argparse
from detectors import rhythm_detector, color_detector  # , motion_detector, text_detector
from film import Film


def main():
    parser = argparse.ArgumentParser(
        description="Analiza un video para extraer su 'ADN cinematográfico' y guardarlo en formato Parquet."
    )
    parser.add_argument("--video", required=True, help="Ruta al archivo de video a analizar.")
    parser.add_argument("--output", required=True,
                        help="Ruta del archivo Parquet de salida (ej. data/processed/mi_video.parquet).")
    parser.add_argument("--threshold", type=int, default=3,
                        help="Umbral de sensibilidad para PySceneDetect (0-255). Default: 3")
    args = parser.parse_args()

    # --- 1. Análisis de Ritmo ---
    print("Paso 1: Detectando planos...")
    shots = rhythm_detector.detect_shots(args.video, args.threshold)
    if not shots:
        print("No se pudieron detectar planos. Abortando.")
        return

    # Inicializamos nuestra lista de datos con la información de los planos
    shots_data = []
    for i, (start, end) in enumerate(shots):
        shots_data.append({
            'shot_number': i,
            'start_time': start,
            'end_time': end,
            'duration': end - start
        })

    # --- 2. Análisis de Color (y otros) ---
    # Por ahora, esta función es un esqueleto y devolverá datos vacíos.
    # Cuando la implementes, sus resultados se fusionarán con los datos de ritmo.
    print("Paso 2: Analizando métricas de color (función esqueleto)...")
    color_metrics = color_detector.analyze_color_for_shots(args.video, shots)

    # Fusionamos los resultados (esto funcionará incluso cuando color_metrics esté vacío)
    for i, data in enumerate(color_metrics):
        shots_data[i].update(data)

    # --- (Aquí irían las llamadas a los otros detectores: motion, text, etc.) ---

    # --- 3. Creación y Persistencia del Objeto Film ---
    print("Paso 3: Creando el objeto Film y guardando los datos...")
    analyzed_film = Film(args.video, shots_data)
    print(analyzed_film)

    analyzed_film.save_parquet(args.output)

    # Mostramos un resumen de los datos generados
    print("\nResumen de los primeros 5 planos:")
    print(analyzed_film.shots_df.head(5))


if __name__ == "__main__":
    main()