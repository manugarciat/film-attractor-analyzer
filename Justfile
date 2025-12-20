set shell := ["zsh", "-c"]

# Run the API server in development mode
serve:
    uv run uvicorn src.server:app --reload

# Generate Univariate Embedding (Standard)
embed input column dim="3" delay="1":
    uv run python generate_embeddings.py --input {{input}} --column {{column}} --dim {{dim}} --delay {{delay}} --run-tda

# Generate Embedding ONLY (No TDA)
embed-only input column dim="3" delay="1":
    uv run python generate_embeddings.py --input {{input}} --column {{column}} --dim {{dim}} --delay {{delay}}

# Generate Multivariate Analysis (e.g. Lab Color, TDA Alpha)
analyze-color input:
    uv run python generate_embeddings.py --input {{input}} --columns avg_L avg_a avg_b --run-tda --tda-method alpha

# Generate Circular Embedding (Cos/Sin) - Solves 0-360 discontinuity
circular input circular_var="avg_hue" dim="3" delay="1":
    uv run python generate_embeddings.py --input {{input}} --circular-var {{circular_var}} --dim {{dim}} --delay {{delay}} --run-tda

# Analyze Video (Raw -> Parquet)
analyze-video video_name:
    uv run python src/main.py --video {{video_name}}

# Full Cycle: Analyze Video -> Multivariate TDA (Lab) -> PCA (Optional)
full-analysis video_name:
    #!/usr/bin/env sh
    BASE_NAME=$(basename {{video_name}} .mp4)
    # src/main.py saves to data/processed/{base_name}.parquet by default
    PARQUET_FILE="data/processed/${BASE_NAME}.parquet"
    
    echo "--- Step 1: Analyzing Video (Extracting Metrics) ---"
    uv run python src/main.py --video {{video_name}}
    
    echo "--- Step 2: Running Multivariate TDA (Lab) ---"
    uv run python generate_embeddings.py --input $PARQUET_FILE --columns avg_L avg_a avg_b --run-tda --tda-method alpha
    
    echo "--- Step 3: Running PCA Reduction (High Dim -> 3D) ---"
    uv run python generate_embeddings.py --input $PARQUET_FILE --column avg_hue --dim 10 --pca-dim 3 --run-tda

# Generate PCA Reduced Embedding
pca input column="avg_hue" dim="10" pca_dim="3":
    uv run python generate_embeddings.py --input {{input}} --column {{column}} --dim {{dim}} --delay 2 --pca-dim {{pca_dim}} --run-tda
