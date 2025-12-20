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
    if series.ndim != 1:
        raise ValueError("Series must be a 1D array")
        
    n = len(series)
    if n < (dimension - 1) * delay + 1:
        # Not enough data for even one point
        return np.empty((0, dimension))
        
    # Efficient numpy slicing construction
    # Columns correspond to: x[t], x[t+tau], x[t+2tau], ...
    cols = [
        series[i * delay : n - (dimension - 1 - i) * delay] 
        for i in range(dimension)
    ]
    
    return np.stack(cols, axis=1)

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
    col_names = [f"dim_{i}" for i in range(dimension)]
    
    df = pl.DataFrame(embedding, schema=col_names)
    df.write_parquet(output_path)
    print(f"Embedding saved to {output_path} (Shape: {embedding.shape})")
