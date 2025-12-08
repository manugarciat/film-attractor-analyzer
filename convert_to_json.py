import polars as pl
import argparse
import sys


def convert_parquet_to_json(parquet_path: str, json_path: str):
    """Lee un archivo Parquet y lo guarda como JSON."""
    try:
        df = pl.read_parquet(parquet_path)
        # to_dicts() convierte el DataFrame en una lista de diccionarios
        data = df.to_dicts()

        # Guardamos la lista como un archivo JSON
        with open(json_path, 'w') as f:
            import json
            json.dump(data, f, indent=2)

        print(f"Archivo convertido exitosamente a {json_path}")

    except Exception as e:
        print(f"Error durante la conversión: {e}", file=sys.stderr)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Convierte un archivo Parquet a JSON.")
    parser.add_argument("--input", required=True, help="Ruta al archivo Parquet de entrada.")
    parser.add_argument("--output", required=True, help="Ruta al archivo JSON de salida.")
    args = parser.parse_args()

    convert_parquet_to_json(args.input, args.output)