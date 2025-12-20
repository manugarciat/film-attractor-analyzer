import numpy as np
import polars as pl

def time_delay_embedding(series: np.ndarray, dimension: int = 3, delay: int = 1) -> np.ndarray:
    """
    Creates a time-delay embedding of a time series.
    
    Args:
        series: The input time series (1D numpy array).
        dimension: The embedding dimension (m).
        delay: The time delay (tau).
        
    Returns:
        A 2D numpy array of shape (N - (dimension - 1) * delay, dimension),
        where each row is an embedded vector.
    """
    series = np.asarray(series)
    
    # Handle Multivariate Input (N, F)
    is_multivariate = False
    if series.ndim == 2:
        is_multivariate = True
        n_samples, n_features = series.shape
    elif series.ndim == 1:
        n_samples = len(series)
    else:
        raise ValueError("Series must be 1D or 2D array")
        
    if n_samples < (dimension - 1) * delay + 1:
        # Not enough data
        return np.empty((0, dimension * n_features)) if is_multivariate else np.empty((0, dimension))
        
    # Efficient numpy slicing construction
    # Columns correspond to: x[t], x[t+tau], x[t+2tau], ...
    cols = [
        series[i * delay : n_samples - (dimension - 1 - i) * delay] 
        for i in range(dimension)
    ]
    
    # Stack along axis 1
    # If univariate: list of (M,) -> (M, Dim)
    # If multivariate: list of (M, F) -> (M, Dim, F) -> Reshape to (M, Dim*F)
    stacked = np.stack(cols, axis=1)
    
    if is_multivariate:
        # Flatten the window dimension into features
        # Result: [v_t, v_{t+tau}, ...] where v_t is (f1, f2...)
        # Shape: (M, Dim * F)
        return stacked.reshape(stacked.shape[0], -1)
    
    return stacked

def generate_embedding_parquet(
    series: np.ndarray, 
    dimension: int, 
    delay: int, 
    output_path: str
):
    """
    Generates an embedding and saves it as a Parquet file.
    
    The output Parquet will have columns named 'dim_0', 'dim_1', ...
    """
    embedding = time_delay_embedding(series, dimension, delay)
    
    # Create column names
    embedding = time_delay_embedding(series, dimension, delay)
    
    # Create column names
    if embedding.shape[1] == dimension:
        # Univariate case
        col_names = [f"dim_{i}" for i in range(dimension)]
    else:
        # Multivariate case (auto-generated names)
        # Assuming series was (N, F), embedding is (N, Dim*F)
        # We don't have feature names here easily, so use generic
        col_names = [f"dim_{i}_{j}" for i in range(dimension) for j in range(embedding.shape[1] // dimension)]
        # Improvement: caller can rename if they want, but this prevents error
        if len(col_names) != embedding.shape[1]:
            # Fallback if logic is slightly off
            col_names = [f"feat_{i}" for i in range(embedding.shape[1])]
    
    df = pl.DataFrame(embedding, schema=col_names)
    df.write_parquet(output_path)
    print(f"Embedding saved to {output_path} (Shape: {embedding.shape})")
