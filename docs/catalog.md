# Catálogo local de planos y subtítulos

[Esquema SQL](../src/catalog.sql) · [Importador](../src/catalog.py)

## Operación

Ejecutar desde la raíz del analizador. Las rutas de video y fuente se resuelven dentro de data.
El parámetro global --root permite cambiar esa raíz. El registro conserva una copia del resultado
existente, sin ejecutar los detectores. Repetir el mismo registro devuelve el mismo ID.

```powershell
$comun = @('--work','mulholland_drive','--title','Mulholland Drive','--edition','md_24fps','--video','raw/mulholland_drive.mp4')
uv run python -m src.catalog register @comun --source processed/mulholland_drive.parquet --params '{"frame_step":15,"threshold":3.0,"keyframes":true,"motion":"legacy_cross_cut_v1"}'
uv run python -m src.catalog register @comun --source raw/mulholland_drive.srt --language es --encoding cp1252
uv run python -m src.catalog rebuild
```

Usar PowerShell 7.3 o posterior para mantener las comillas JSON. Para un nuevo análisis documentar
sus parámetros reales y pasar --revision con la revisión del extractor si se conoce.
La fecha de runs corresponde a la importación. La revisión queda como unknown si se omite.

## Identidad y almacenamiento

- works identifica obras. editions identifica montajes con un reloj común. Elegir IDs globalmente
  únicos. Un proxy sincronizado puede compartir edición. El importador no deduce la duración de la edición.
- assets guarda URI relativas y SHA-256 del video y de cada pista. run_assets vincula fuentes a corridas.
- runs identifica importaciones por el hash del registro canónico, incluidos configuración, fuente,
  edición y video. Un cambio de parámetros produce un ID distinto. El título debe ser consistente por obra.
- data/runs/<id>/ conserva manifest.json y metrics.parquet o track.srt. El hash cubre el archivo
  completo, incluidas las columnas experimentales. artifacts identifica cada Parquet. El catálogo
  solo lee shot_number, start_time y end_time. La tabla run_inputs está reservada y queda vacía.
- segments usa ID de corrida y ordinal. Planos consecutivos desde cero, sin solapamiento,
  en segundos redondeados a microsegundos. Los huecos temporales están permitidos.
- cue_text conserva el texto multilínea y marcas del SRT. Se espera índice numérico, tiempos
  HH:MM:SS,mmm --> HH:MM:SS,mmm y texto. Ordinal por orden de aparición desde uno.
  Codificación predeterminada utf-8-sig. --offset-us suma un desplazamiento a la pista.
  Se rechazan tiempos negativos y duraciones no positivas. No se comprueba sincronía con el audio.
- shot_cues relaciona intervalos semiabiertos de la misma edición. shot_subtitles agrega texto,
  ordinales e IDs de ambas corridas. Una frase que atraviesa un corte aparece en varias filas.
  Seleccionar ambas corridas evita sumar pistas o segmentaciones alternativas.

## Consultas

Abrir data/catalog.duckdb en modo de solo lectura con DuckDB.

```sql
SELECT run_id, experiment, config_json FROM runs;
SELECT shot_number, cue_number, body, overlap_us / 1000000.0 AS segundos
FROM shot_subtitles
WHERE shot_run = ? AND cue_run = ?
ORDER BY shot_number, cue_number;
```

Pasar los IDs de import_shot e import_cue en ese orden. Para consultar métricas extra,
leer el Parquet indicado por artifacts.uri desde data y unir por shot_number dentro de su corrida.

## Recuperación y límites

Respaldar data/runs y los videos originales conservando las rutas. Las imágenes no se copian.
Los keyframe_path del Parquet pueden ser absolutos. Conservar también los JPG si se necesitan.
Cerrar lectores antes de reconstruir en Windows. Usar un solo escritor. rebuild verifica hashes
y crea una base temporal antes de reemplazar el índice. Cada reconstrucción descarta cualquier
edición manual de la base. No requiere los Parquet ni SRT de trabajo si existen sus copias.
La API del visualizador continúa leyendo processed y embeddings directamente.
## Ventanas temporales

Desde la raíz del analizador, consultar el run_id de import_shot en el catálogo y
asignarlo a $run en PowerShell. Ejemplos para métricas escalares continuas.

```powershell
uv run python -m src.temporal --run $run --unit shots --size 5 --step 1 --features avg_L avg_a avg_b edge_density --output data/temporal/cinco.parquet
uv run python -m src.temporal --run $run --unit seconds --size 30 --step 5 --features avg_L avg_a avg_b edge_density --output data/temporal/treinta.parquet
```

El lector verifica el hash del Parquet y exige planos contiguos desde cero. Tamaño y paso
son enteros positivos en la unidad elegida. Se descarta la última ventana incompleta.
No se sobrescriben archivos. Los resultados derivados quedan fuera del catálogo.

Cada fila identifica la corrida, método, unidad, tamaño y paso. El intervalo [start_us,end_us)
incluye los planos shot_ids con sus respectivos tiempos overlap_us. shot_count cuenta los
planos tocados. cuts_inside excluye ambos extremos y no debe sumarse para obtener todos
los cortes de la obra. Las ventanas solapadas comparten muestras.

- shot_mean_* da el mismo peso a cada plano tocado, aunque entre solo una fracción.
- time_mean_* pondera por microsegundos dentro del intervalo. Es una aproximación constante
  por plano. Las dos medias proceden de métricas agregadas, sin nuevas lecturas del video.

Usar columnas numéricas finitas y aptas para medias lineales. No usar ángulos de matiz,
etiquetas o identificadores. Una métrica intraplano exige una serie de fotogramas propia.
