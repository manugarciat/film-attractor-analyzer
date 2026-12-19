import argparse
import os
import polars as pl
import numpy as np
import sys
from src.embedding import generate_embedding_parquet, time_delay_embedding
from src.tda import compute_rips_persistence, compute_alpha_persistence, save_persistence_parquet, plot_persistence
from src.pca import compute_pca


# 3. TDA Execution Helper
def run_tda_on_point_cloud(point_cloud, method, base_filename, info_str, args):
    """
    Runs TDA on a given point cloud and saves results.
    """
    print(f"Running TDA ({method}) on {base_filename}...")
    
    # Subsampling if too large
    if len(point_cloud) > args.tda_max_points:
        print(f"Subsampling point cloud from {len(point_cloud)} to {args.tda_max_points} points (seed={args.seed})...")
        np.random.seed(args.seed)
        indices = np.random.choice(len(point_cloud), args.tda_max_points, replace=False)
        point_cloud = point_cloud[indices]

    if method == 'ripser':
        diagrams = compute_rips_persistence(point_cloud, max_dimension=2)
        
        # Save Diagram Plot
        plot_path = os.path.join(args.output_dir, f"{base_filename}_rips_diagram.png")
        plot_persistence(diagrams, plot_path, method='ripser', info_title=info_str)
        print(f"Diagram saved to {plot_path}")
        
        # Save Persistence Parquet
        pers_path = os.path.join(args.output_dir, f"{base_filename}_rips_persistence.parquet")
        save_persistence_parquet(diagrams, pers_path, method='ripser')
        
    elif method == 'alpha':
        try:
            persistence = compute_alpha_persistence(point_cloud)
            
            # Save Diagram Plot
            plot_path = os.path.join(args.output_dir, f"{base_filename}_alpha_diagram.png")
            plot_persistence(persistence, plot_path, method='gudhi', info_title=info_str)
            print(f"Diagram saved to {plot_path}")
            
            pers_path = os.path.join(args.output_dir, f"{base_filename}_alpha_persistence.parquet")
            save_persistence_parquet(persistence, pers_path, method='gudhi')
        except Exception as e:
            print(f"Error running Alpha Complex: {e}")

def main():
    parser = argparse.ArgumentParser(description="Generate delay embeddings and run TDA.")
    parser.add_argument("--input", required=True, help="Input film data Parquet file")
    parser.add_argument("--columns", nargs='+', help="Columns to use (e.g. avg_L avg_a avg_b). If provided, overrides --column and skips delay embedding.")
    parser.add_argument("--column", default="avg_hue", help="Single column to embed (only if --columns not provided)")
    parser.add_argument("--circular-var", help="Variable to treat as circular (0-360). Computes Cos/Sin and applies delay embedding on the pair.")
    parser.add_argument("--dim", type=int, default=None, help="Embedding dimension (Default: 3 for univariate, 1 for multivariate)")
    parser.add_argument("--delay", type=int, default=1, help="Time delay (tau). Only used if dim > 1.")
    parser.add_argument("--output-dir", default="data/embeddings", help="Output directory")
    parser.add_argument("--run-tda", action="store_true", help="Run Topological Data Analysis (Ripser)")
    parser.add_argument("--tda-method", choices=['ripser', 'alpha'], default='ripser', help="TDA Method")
    parser.add_argument("--tda-max-points", type=int, default=2000, help="Max points for TDA (subsampling) to avoid OOM")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for subsampling")
    parser.add_argument("--pca", action="store_true", help="Run PCA reduction (forces dim=3) and compute Alpha topology on it")
    
    args = parser.parse_args()
    
    if not os.path.exists(args.input):
        print(f"Error: Input file {args.input} not found.")
        sys.exit(1)
        
    os.makedirs(args.output_dir, exist_ok=True)
    
    # 1. Load Data
    try:
        df = pl.read_parquet(args.input)
    except Exception as e:
        print(f"Error reading Parquet: {e}")
        sys.exit(1)
        
    # 2. Prepare Point Cloud (Embedding vs Multivariate)
    base_name = os.path.splitext(os.path.basename(args.input))[0]
    
    if args.columns and len(args.columns) > 1:
        # Multivariate Mode
        print(f"Multivariate mode: Using features {args.columns}")
        missing = [c for c in args.columns if c not in df.columns]
        if missing:
            print(f"Error: Columns {missing} not in dataset.")
            sys.exit(1)
            
        # Select columns and convert to numpy (N, F)
        point_cloud = df.select(args.columns).to_numpy()
        point_cloud = np.nan_to_num(point_cloud, nan=0.0, posinf=0.0, neginf=0.0)
        
        # Determine Dimension Strategy
        # If --dim is NOT set, we assume purely spatial (dim=1)
        # If --dim is SET (e.g. 5), we do Multivariate Delay Embedding (Takens on Vectors)
        target_dim = args.dim if args.dim is not None else 1
        
        if target_dim > 1:
            print(f"Applying Multivariate Delay Embedding (Dim={target_dim}, Delay={args.delay})...")
            point_cloud = time_delay_embedding(point_cloud, target_dim, args.delay)
            # Output shape: (N, Dim * F)
            emb_filename = f"{base_name}_multivariate_d{target_dim}_t{args.delay}_{'_'.join(args.columns)}.parquet"
        else:
            # Just the features themselves (Spatial)
            emb_filename = f"{base_name}_multivariate_{'_'.join(args.columns)}.parquet"
            
        emb_path = os.path.join(args.output_dir, emb_filename)
        
        # Save raw point cloud
        pl.DataFrame(point_cloud, schema=[f"dim_{i}" for i in range(point_cloud.shape[1])]).write_parquet(emb_path)
        print(f"Point cloud saved to {emb_path} (Shape: {point_cloud.shape})")
        
    # 2.2 Circular Delay Embedding
    elif args.circular_var:
        target_dim = args.dim if args.dim is not None else 3
        target_col = args.circular_var
        if target_col not in df.columns:
            print(f"Error: Column '{target_col}' not in dataset.")
            sys.exit(1)
            
        print(f"Generating Circular Embedding for {target_col} (Cos/Sin) (dim={args.dim}, delay={args.delay})...")
        
        # 1. Get Series
        series = df[target_col].to_numpy()
        series = np.nan_to_num(series, nan=0.0)
        
        # 2. Transform to Circular Coordinates (Cos, Sin)
        rads = np.deg2rad(series)
        
        # Stack (N, 2)
        circular_series = np.stack([np.cos(rads), np.sin(rads)], axis=1)
        
        target_dim = args.dim if args.dim is not None else 3
        # 3. Generate Multivariate Delay Embedding
        embedding = time_delay_embedding(circular_series, target_dim, args.delay)
        
        # Save
        emb_filename = f"{base_name}_{target_col}_circular_d{target_dim}_t{args.delay}.parquet"
        emb_path = os.path.join(args.output_dir, emb_filename)
        
        # Schema: dim_0_cos, dim_0_sin, dim_1_cos...
        col_names = []
        for i in range(target_dim):
            col_names.append(f"dim_{i}_cos")
            col_names.append(f"dim_{i}_sin")
            
        pl.DataFrame(embedding, schema=col_names).write_parquet(emb_path)
        print(f"Circular Embedding saved to {emb_path} (Shape: {embedding.shape})")
        
        # Load for TDA
        point_cloud = embedding

    else:
        target_dim = args.dim if args.dim is not None else 3
        # 2.3 Delay Embedding Mode (Standard)
        target_col = args.columns[0] if args.columns else args.column
        if target_col not in df.columns:
            print(f"Error: Column '{target_col}' not in dataset.")
            sys.exit(1)
            
        series = df[target_col].to_numpy()
        series = np.nan_to_num(series, nan=0.0, posinf=0.0, neginf=0.0)
        
        emb_filename = f"{base_name}_{target_col}_d{target_dim}_t{args.delay}.parquet"
        emb_path = os.path.join(args.output_dir, emb_filename)
        
        print(f"Generating embedding for {target_col} (dim={target_dim}, delay={args.delay})...")
        generate_embedding_parquet(series, target_dim, args.delay, emb_path)
        
        # Load back for TDA
        point_cloud = pl.read_parquet(emb_path).to_numpy()
    
    
    # --- Execution Logic ---

    # 1. TDA on ORIGINAL Point Cloud
    if args.run_tda:
        # Info for Title
        if args.columns and len(args.columns) > 1:
            info_str = f"Cols: {', '.join(args.columns)}"
        else:
            col = args.columns[0] if args.columns else args.column
            info_str = f"Var: {col} | Dim: {target_dim} | Delay: {args.delay}"
            
        run_tda_on_point_cloud(point_cloud, args.tda_method, os.path.splitext(emb_filename)[0], info_str, args)
        
    # 2. PCA Path (Optional or Forced)
    if args.pca:
        # FORCE PCA Dim = 3
        forced_pca_dim = 3
        print(f"PCA requested. Forcing target dimension to {forced_pca_dim}.")
        
        pca_cloud, variance = compute_pca(point_cloud, n_components=forced_pca_dim)
        if len(variance) > 0:
            print(f"Explained Variance Ratio: {variance}")
            
            # Save reduced point cloud
            pca_filename = f"{os.path.splitext(emb_filename)[0]}_pca{forced_pca_dim}.parquet"
            pca_path = os.path.join(args.output_dir, pca_filename)
            pl.DataFrame(pca_cloud, schema=[f"dim_{i}" for i in range(forced_pca_dim)]).write_parquet(pca_path)
            print(f"PCA Reduced point cloud saved to {pca_path}")
            
            # 3. TDA on PCA Point Cloud (Forced Alpha)
            if args.run_tda:
                print("Running TDA on PCA result (Forced method: Alpha)...")
                pca_base_name = os.path.splitext(pca_filename)[0]
                pca_info_str = f"PCA (dim={forced_pca_dim}) | {info_str}"
                run_tda_on_point_cloud(pca_cloud, 'alpha', pca_base_name, pca_info_str, args)

    print("Done.")

if __name__ == "__main__":
    main()
