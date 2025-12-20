import numpy as np
try:
    from sklearn.decomposition import PCA
except ImportError:
    PCA = None

def compute_pca(point_cloud: np.ndarray, n_components: int = 3):
    """
    Applies PCA to reduce dimensionality of the point cloud.
    
    Args:
        point_cloud: Input array of shape (N, D)
        n_components: Target dimension
        
    Returns:
        transformed_points: Array of shape (N, n_components)
        explained_variance: Array of variance ratio per component
    """
    if PCA is None:
        raise ImportError("scikit-learn is not installed.")
        
    if n_components >= point_cloud.shape[1]:
        print(f"Warning: PCA target dimension ({n_components}) must be less than input dimension ({point_cloud.shape[1]}). Returning original.")
        return point_cloud, []

    print(f"Applying PCA: Reducing from {point_cloud.shape[1]} to {n_components} dimensions...")
    pca = PCA(n_components=n_components)
    transformed_points = pca.fit_transform(point_cloud)
    
    return transformed_points, pca.explained_variance_ratio_
