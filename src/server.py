from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles # [NEW]
import polars as pl
import os
import re
from typing import List, Optional, Dict
from pydantic import BaseModel

app = FastAPI(title="Film Attractor Analyzer API")

# Enable CORS for frontend development
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")
EMBEDDINGS_DIR = os.path.join(DATA_DIR, "embeddings")
PROCESSED_DIR = os.path.join(DATA_DIR, "processed")

os.makedirs(PROCESSED_DIR, exist_ok=True)
# Custom StaticFiles to handle CORS
class CORSStaticFiles(StaticFiles):
    async def get_response(self, path: str, scope):
        response = await super().get_response(path, scope)
        response.headers["Access-Control-Allow-Origin"] = "*"
        return response

# Serve processed files (images, etc) at /static
app.mount("/static", CORSStaticFiles(directory=PROCESSED_DIR), name="static")

class FileMetadata(BaseModel):
    filename: str
    film_name: str
    type: str  # 'embedding', 'multivariate', 'persistence'
    variables: List[str]
    dimension: Optional[int] = None
    delay: Optional[int] = None
    pca_dim: Optional[int] = None
    tda_method: Optional[str] = None # 'ripser', 'alpha'

def parse_filename(filename: str) -> FileMetadata:
    """
    Parses metadata from filename using regex.
    Examples:
    - mulholland_drive_avg_hue_d3_t2.parquet
    - mulholland_drive_multivariate_avg_L_avg_a_avg_b.parquet
    - ..._pca3.parquet
    - ..._alpha_persistence.parquet
    """
    name_no_ext = os.path.splitext(filename)[0]
    
    # 1. Check for Persistence Files
    tda_match = re.search(r"_(alpha|rips)_persistence$", name_no_ext)
    is_persistence = bool(tda_match)
    tda_method = tda_match.group(1) if tda_match else None
    
    # Remove persistence suffix for main analysis
    base_str = name_no_ext.replace(f"_{tda_method}_persistence", "") if is_persistence else name_no_ext
    
    # 2. Check for PCA
    pca_match = re.search(r"_pca(\d+)$", base_str)
    pca_dim = int(pca_match.group(1)) if pca_match else None
    
    # Remove PCA suffix
    if pca_match:
        base_str = base_str[:pca_match.start()]
        
    # 3. Check for Multivariate
    if "_multivariate_" in base_str:
        file_type = "persistence" if is_persistence else "multivariate"
        # Format: film_name_multivariate_col1_col2
        parts = base_str.split("_multivariate_")
        film_name = parts[0]
        vars_str = parts[1]
        variables = vars_str.split("_")
        dimension = len(variables)
        delay = None
    
    # 4. Standard Embedding (dX_tY)
    else:
        # Format: film_name_col_d3_t2
        # Use regex to find _d(\d+)_t(\d+)
        emb_match = re.search(r"_d(\d+)_t(\d+)$", base_str)
        if emb_match:
            file_type = "persistence" if is_persistence else "embedding"
            dimension = int(emb_match.group(1))
            delay = int(emb_match.group(2))
            
            # Film + Variable is everything before
            prefix = base_str[:emb_match.start()]
            # Heuristic: variable is usually the last segment(s). 
            # But film names have underscores. 
            # We assume variable is known or we just return the full prefix as film+var for now
            # Improvement: split by known variable names? Or simply return prefix.
            film_name = prefix # This might include the column name, e.g. "mulholland_drive_avg_hue"
            variables = [] # Hard to separate strictly without a known film list
        else:
            # Fallback (Likely a raw metrics file)
            file_type = "metrics"
            film_name = base_str
            dimension = None
            delay = None
            variables = ["avg_hue", "avg_brightness", "avg_entropy", "avg_motion", "avg_saturation"] # Generic defaults known to exist

    return FileMetadata(
        filename=filename,
        film_name=film_name,
        type=file_type,
        variables=variables,
        dimension=pca_dim if pca_dim else dimension, # If PCA, effective dim is PCA dim
        delay=delay,
        pca_dim=pca_dim,
        tda_method=tda_method
    )

@app.get("/health")
def health_check():
    return {"status": "ok", "version": "0.1.0"}

@app.get("/files", response_model=List[FileMetadata])
def list_files():
    """List available Parquet files with metadata from both embeddings and processed dirs."""
    metadata_list = []
    
    # 1. Scan Embeddings
    if os.path.exists(EMBEDDINGS_DIR):
        files = [f for f in os.listdir(EMBEDDINGS_DIR) if f.endswith(".parquet")]
        for f in files:
            try:
                meta = parse_filename(f)
                metadata_list.append(meta)
            except Exception as e:
                print(f"Error parsing embedding {f}: {e}")

    # 2. Scan Processed (Raw Metrics)
    if os.path.exists(PROCESSED_DIR):
        files = [f for f in os.listdir(PROCESSED_DIR) if f.endswith(".parquet")]
        for f in files:
            try:
                # Raw files don't have complex suffixes usually
                meta = parse_filename(f)
                # Force type if parse_filename didn't catch it specialized
                if meta.type == "unknown" or meta.type == "metrics":
                    meta.type = "metrics"
                    schema = pl.read_parquet_schema(os.path.join(PROCESSED_DIR, f))
                    meta.variables = [name for name, dtype in schema.items()
                                      if dtype.is_numeric() and name not in
                                      {"shot_number", "fps", "width", "hz"}]
                metadata_list.append(meta)
            except Exception as e:
                print(f"Error parsing processed {f}: {e}")
            
    return metadata_list

@app.get("/data/{filename}")
def get_data(filename: str, limit: Optional[int] = None, columns: Optional[List[str]] = Query(None)):
    """Get contents of a Parquet file as JSON. Checks both directories."""
    # Check Embeddings first
    file_path = os.path.join(EMBEDDINGS_DIR, filename)
    if not os.path.exists(file_path):
        # Check Processed
        file_path = os.path.join(PROCESSED_DIR, filename)
    
    if not os.path.exists(file_path):
        raise HTTPException(status_code=404, detail="File not found")
        
    try:
        # Lazy load for efficiency
        lf = pl.scan_parquet(file_path)
        
        if columns:
            lf = lf.select(columns)
            
        if limit:
            lf = lf.limit(limit)
            
        df = lf.collect()
        return df.to_dicts()
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
