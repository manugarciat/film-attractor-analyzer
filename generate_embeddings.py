import argparse
import os
import polars as pl
import numpy as np
import sys
from src.embedding import generate_embedding_parquet
from src.tda import compute_rips_persistence, compute_alpha_persistence, save_persistence_parquet, plot_persistence

def main():
    parser = argparse.ArgumentParser(description="Generate delay embeddings and run TDA.")
    parser.add_argument("--input", required=True, help="Input film data Parquet file")
    parser.add_argument("--columns", nargs='+', help="Columns to use (e.g. avg_L avg_a avg_b). If provided, overrides --column and skips delay embedding.")
    parser.add_argument("--column", default="avg_hue", help="Single column to embed (only if --columns not provided)")
    parser.add_argument("--dim", type=int, default=3, help="Embedding dimension")
    parser.add_argument("--delay", type=int, default=1, help="Time delay (tau)")
    parser.add_argument("--output-dir", default="data/embeddings", help="Output directory")
    parser.add_argument("--run-tda", action="store_true", help="Run Topological Data Analysis (Ripser)")
    parser.add_argument("--tda-method", choices=['ripser', 'alpha'], default='ripser', help="TDA Method")
    parser.add_argument("--tda-max-points", type=int, default=2000, help="Max points for TDA (subsampling) to avoid OOM")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for subsampling")
    parser.add_argument("--pca-dim", type=int, default=None, help="Target dimension for PCA reduction (e.g., 3)")
    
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
        print(f"Multivariate mode: Using columns {args.columns}")
        missing = [c for c in args.columns if c not in df.columns]
        if missing:
            print(f"Error: Columns {missing} not in dataset.")
            sys.exit(1)
            
        # Select columns and convert to numpy
        point_cloud = df.select(args.columns).to_numpy()
        point_cloud = np.nan_to_num(point_cloud, nan=0.0, posinf=0.0, neginf=0.0)
        
        # We save this point cloud as if it were the embedding, for consistency
        emb_filename = f"{base_name}_multivariate_{'_'.join(args.columns)}.parquet"
        emb_path = os.path.join(args.output_dir, emb_filename)
        
        # Save raw point cloud
        pl.DataFrame(point_cloud, schema=[f"dim_{i}" for i in range(point_cloud.shape[1])]).write_parquet(emb_path)
        print(f"Point cloud saved to {emb_path}")
        
    else:
        # Delay Embedding Mode
        target_col = args.columns[0] if args.columns else args.column
        if target_col not in df.columns:
            print(f"Error: Column '{target_col}' not in dataset.")
            sys.exit(1)
            
        series = df[target_col].to_numpy()
        series = np.nan_to_num(series, nan=0.0, posinf=0.0, neginf=0.0)
        
        emb_filename = f"{base_name}_{target_col}_d{args.dim}_t{args.delay}.parquet"
        emb_path = os.path.join(args.output_dir, emb_filename)
        
        print(f"Generating embedding for {target_col} (dim={args.dim}, delay={args.delay})...")
        generate_embedding_parquet(series, args.dim, args.delay, emb_path)
        
        # Load back for TDA (or keep in memory, but this ensures consistency)
        point_cloud = pl.read_parquet(emb_path).to_numpy()
    
    
    # 2.5 PCA Reduction (Optional)
    if args.pca_dim is not None:
        if args.pca_dim >= point_cloud.shape[1]:
            print(f"Warning: PCA target dimension ({args.pca_dim}) must be less than input dimension ({point_cloud.shape[1]}). Skipping PCA.")
        else:
            print(f"Applying PCA: Reducing from {point_cloud.shape[1]} to {args.pca_dim} dimensions...")
            from sklearn.decomposition import PCA
            pca = PCA(n_components=args.pca_dim)
            point_cloud = pca.fit_transform(point_cloud)
            print(f"Explained Variance Ratio: {pca.explained_variance_ratio_}")
            
            # Save reduced point cloud
            pca_filename = f"{os.path.splitext(emb_filename)[0]}_pca{args.pca_dim}.parquet"
            pca_path = os.path.join(args.output_dir, pca_filename)
            pl.DataFrame(point_cloud, schema=[f"dim_{i}" for i in range(args.pca_dim)]).write_parquet(pca_path)
            print(f"PCA Reduced point cloud saved to {pca_path}")
            
            # Update base filename for TDA to use the PCA version
            emb_filename = pca_filename

    # 3. TDA (Optional)
    if args.run_tda:
        print(f"Running TDA ({args.tda_method})...")
        
        # Subsampling if too large
        if len(point_cloud) > args.tda_max_points:
            print(f"Subsampling point cloud from {len(point_cloud)} to {args.tda_max_points} points (seed={args.seed})...")
            np.random.seed(args.seed)
            indices = np.random.choice(len(point_cloud), args.tda_max_points, replace=False)
            point_cloud = point_cloud[indices]
            
        diagram_filename_base = os.path.splitext(emb_filename)[0]
        
        if args.tda_method == 'ripser':
            diagrams = compute_rips_persistence(point_cloud, max_dimension=2)
            
            # Info for Title
            if args.columns and len(args.columns) > 1:
                info_str = f"Cols: {', '.join(args.columns)}"
            else:
                col = args.columns[0] if args.columns else args.column
                info_str = f"Var: {col} | Dim: {args.dim} | Delay: {args.delay}"

            # Save Diagram Plot
            plot_path = os.path.join(args.output_dir, f"{diagram_filename_base}_rips_diagram.png")
            plot_persistence(diagrams, plot_path, method='ripser', info_title=info_str)
            print(f"Diagram saved to {plot_path}")
            
            # Save Persistence Parquet
            pers_path = os.path.join(args.output_dir, f"{diagram_filename_base}_rips_persistence.parquet")
            save_persistence_parquet(diagrams, pers_path, method='ripser')
            
        elif args.tda_method == 'alpha':
            persistence = compute_alpha_persistence(point_cloud)
            
            # Info for Title
            if args.columns and len(args.columns) > 1:
                info_str = f"Cols: {', '.join(args.columns)}"
            else:
                col = args.columns[0] if args.columns else args.column
                info_str = f"Var: {col} | Dim: {args.dim} | Delay: {args.delay}"

            # Save Diagram Plot
            plot_path = os.path.join(args.output_dir, f"{diagram_filename_base}_alpha_diagram.png")
            plot_persistence(persistence, plot_path, method='gudhi', info_title=info_str)
            print(f"Diagram saved to {plot_path}")
            
            pers_path = os.path.join(args.output_dir, f"{diagram_filename_base}_alpha_persistence.parquet")
            save_persistence_parquet(persistence, pers_path, method='gudhi')
            
    print("Done.")

if __name__ == "__main__":
    main()
