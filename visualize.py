import argparse
import os
import polars as pl
import matplotlib.pyplot as plt
import seaborn as sns
import sys

# Definición de Rutas Estándar
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
VISUALIZATIONS_DIR = os.path.join(BASE_DIR, "visualizations")


def plot_distribution(df: pl.DataFrame, column: str, output_path: str):
    """
    Crea y guarda un histograma para una columna específica del DataFrame.

    :param df: El DataFrame de Polars con los datos.
    :param column: El nombre de la columna a visualizar.
    :param output_path: La ruta donde se guardará la imagen del gráfico.
    """
    print(f"  -> Generando histograma para '{column}'...")

    # Seaborn funciona mejor con Pandas, así que hacemos una conversión rápida.
    # Para el tamaño de nuestros datos, esto es instantáneo.
    pandas_df = df.to_pandas()

    plt.figure(figsize=(12, 7))
    sns.histplot(data=pandas_df, x=column, kde=True, bins=50)

    plt.title(f"Distribución de '{column}'", fontsize=16)
    plt.xlabel(column.replace('_', ' ').title(), fontsize=12)
    plt.ylabel("Frecuencia (Número de Planos)", fontsize=12)

    # Guardar la figura y cerrar el plot para liberar memoria
    plt.savefig(output_path)
    plt.close()


def main():
    parser = argparse.ArgumentParser(
        description="Genera visualizaciones a partir de un archivo Parquet de datos de película."
    )
    parser.add_argument(
        "--input",
        required=True,
        help="Ruta al archivo Parquet de entrada (ej. 'data/processed/mi_video.parquet')."
    )
    parser.add_argument(
        "--output-dir",
        default=VISUALIZATIONS_DIR,
        help=f"Directorio para guardar los gráficos. Default: {VISUALIZATIONS_DIR}"
    )
    args = parser.parse_args()

    # --- Carga de Datos ---
    input_path = args.input
    if not os.path.exists(input_path):
        print(f"Error: El archivo de entrada no se encuentra en {input_path}", file=sys.stderr)
        sys.exit(1)

    print(f"Cargando datos desde: {input_path}")
    try:
        film_df = pl.read_parquet(input_path)
    except Exception as e:
        print(f"Error al leer el archivo Parquet: {e}", file=sys.stderr)
        sys.exit(1)

    # Crear el directorio de salida si no existe
    os.makedirs(args.output_dir, exist_ok=True)
    base_filename = os.path.splitext(os.path.basename(input_path))[0]

    # --- Generación de Gráficos ---
    # Lista de las columnas numéricas que queremos visualizar
    columns_to_visualize = [
        'duration',
        'avg_motion',
        'avg_brightness',
        'avg_contrast',
        'avg_entropy',
        'avg_hue',
        'avg_L',
        'avg_a',
        'avg_b',
        'avg_entropy_lab',
        'color_dynamic_range',
        'face_size_ratio'
    ]

    # Establecer un estilo visual agradable para los gráficos
    sns.set_theme(style="whitegrid")

    for column in columns_to_visualize:
        if column in film_df.columns:
            output_file = os.path.join(args.output_dir, f"{column}_distribution_{base_filename}.png")
            plot_distribution(film_df, column, output_file)
        else:
            print(f"Advertencia: La columna '{column}' no se encontró en el archivo Parquet. Saltando.")

    print(f"\n¡Visualizaciones completadas! Los gráficos han sido guardados en: {args.output_dir}")


if __name__ == "__main__":
    main()