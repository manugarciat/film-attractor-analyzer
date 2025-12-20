import numpy as np
import polars as pl
try:
    from ripser import ripser
    from persim import plot_diagrams
except ImportError:
    ripser = None
    
try:
    import gudhi
except ImportError:
    gudhi = None


import matplotlib.pyplot as plt
import os

def plot_persistence(persistence_data, output_path: str, method: str = 'ripser', info_title: str = ""):
    """
    Plots persistence diagram/barcode and saves to image.
    Supports both Ripser and Gudhi output formats.
    """
    fig, ax = plt.subplots(figsize=(10, 10))
    
    if method == 'ripser':
        # diagrams is a list of arrays
        if plot_diagrams:
            plot_diagrams(persistence_data, show=False, ax=ax)
            title = f"Persistence Diagram (Ripser)\n{info_title}"
            plt.title(title, fontsize=12)
        else:
            print("Warning: persim not installed, cannot plot Ripser diagrams.")
            
    elif method == 'gudhi':
        # persistence is list of (dim, (birth, death))
        if gudhi:
            # Gudhi's plot functions usually take the list of tuples directly
            gudhi.plot_persistence_diagram(persistence_data) # db=True creates the diagonal
            title = f"Persistence Diagram (Gudhi)\n{info_title}"
            plt.title(title, fontsize=12)
        else:
            print("Warning: gudhi not installed, cannot plot Gudhi diagrams.")
    
    # Aesthetics improvements
    # 1. Force integer ticks if possible, or at least remove excessive decimals
    from matplotlib.ticker import MaxNLocator, FormatStrFormatter
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax.yaxis.set_major_locator(MaxNLocator(integer=True))
    ax.xaxis.set_major_formatter(FormatStrFormatter('%.0f'))
    ax.yaxis.set_major_formatter(FormatStrFormatter('%.0f'))
    
    # 2. Add grid
    plt.grid(True, linestyle='--', alpha=0.5)
    
    plt.tight_layout()
    plt.savefig(output_path)
    plt.close()


def compute_rips_persistence(point_cloud: np.ndarray, max_dimension: int = 2):
    """
    Computes persistence diagrams using Vietoris-Rips filtration (via Ripser).
    """
    if ripser is None:
        raise ImportError("Ripser is not installed.")
    
    # maxdim=2 means we compute H0, H1, H2
    result = ripser(point_cloud, maxdim=max_dimension)
    diagrams = result['dgms']
    return diagrams

def compute_alpha_persistence(point_cloud: np.ndarray):
    """
    Computes persistence using Alpha Complex (via Gudhi).
    Optimized for lower dimensions (2D, 3D), often faster than Rips for geometric data.
    """
    if gudhi is None:
        raise ImportError("Gudhi is not installed.")
    
    alpha_complex = gudhi.AlphaComplex(points=point_cloud)
    simplex_tree = alpha_complex.create_simplex_tree()
    persistence = simplex_tree.persistence()
    return persistence

def save_persistence_parquet(persistence_data, output_path: str, method: str = 'ripser'):
    """
    Saves persistence intervals to a Parquet file.
    Output columns: [dimension, birth, death]
    
    Args:
        persistence_data: 
            - For Ripser: list of numpy arrays [H0, H1, ...]
            - For Gudhi: list of tuples (dimension, (birth, death))
        output_path: Path to save parquet
        method: 'ripser' or 'gudhi'
    """
    rows = []
    
    if method == 'ripser':
        # diagrams is a list of arrays, index is dimension
        for dim, intervals in enumerate(persistence_data):
            for interval in intervals:
                birth, death = interval
                if np.isinf(death):
                    death = -1.0 # Standardize infinite death if needed, or keep inf
                rows.append({'dimension': dim, 'birth': birth, 'death': death})
                
    elif method == 'gudhi':
        # persistence is list of (dim, (birth, death))
        for item in persistence_data:
            dim = item[0]
            birth = item[1][0]
            death = item[1][1]
            if np.isinf(death):
                death = -1.0
            rows.append({'dimension': dim, 'birth': birth, 'death': death})
            
    if not rows:
        print("Warning: No persistence intervals to save.")
        return

    df = pl.DataFrame(rows)
    df.write_parquet(output_path)
    print(f"Persistence data saved to {output_path} ({len(rows)} intervals)")


