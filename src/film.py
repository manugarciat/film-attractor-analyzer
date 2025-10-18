import polars as pl
from typing import List, Dict

class Film:
    """
    Representa una película analizada, con sus metadatos y datos de planos.
    Usa Polars para el manejo de datos.
    """
    def __init__(self, video_path: str, shots_data: List[Dict]):
        self.video_path = video_path
        # pl.from_dicts es el equivalente a pd.DataFrame para una lista de diccionarios
        self.shots_df = pl.from_dicts(shots_data)

    def save_parquet(self, output_path: str):
        """
        Guarda los datos de los planos en un archivo Parquet.
        """
        try:
            # La API de Polars para escribir Parquet es muy similar
            self.shots_df.write_parquet(output_path)
            print(f"Datos guardados exitosamente en: {output_path}")
        except Exception as e:
            print(f"Error al guardar el archivo Parquet: {e}")

    def __repr__(self) -> str:
        # Polars usa .height para el número de filas
        num_shots = self.shots_df.height
        return f"<Film path='{self.video_path}' - {num_shots} planos analizados>"