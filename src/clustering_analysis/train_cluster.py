from sklearn.cluster import KMeans
import collections
import numpy as np

from sklearn.metrics import calinski_harabasz_score, silhouette_score
from k_means_constrained import KMeansConstrained

def block_mean_centroid(X, n_clusters=12, block_size=50):
    """
    Compute the mean of each block of data and return the centroids.
    
    Args:
        X (np.ndarray): Features array.
        n_clusters (int): Number of clusters to form.
        block_size (int): Size of each block to compute the mean.
    
    Returns:
        centroids (np.ndarray): The computed centroids.
    """
    n_samples, n_features = X.shape
    centroids = np.empty((n_clusters, n_features), dtype=np.float32)
    for c in range(n_clusters):
        start = c * block_size
        stop = start + block_size
        centroids[c] = X[start:stop].mean(axis=0)
    return centroids


def train_kmeans(X):
    """
    Train a KMeans model on the data.
    
    Args:
        X (np.ndarray): Features array.
    
    Returns:
        kmeans: Trained KMeans model.
        labels: Cluster labels for each point in the dataset.
    """

    kmeans = KMeans(
            n_clusters=12, 
            init='k-means++',
            n_init=50,
            max_iter=500,
            tol=1e-4,
            random_state=42
    )

    labels = kmeans.fit_predict(X)
    centroids = kmeans.cluster_centers_

    print(collections.Counter(labels))
    print("Silhouette Score:", silhouette_score(X, labels))
    print("Calinski-Harabasz Score:", calinski_harabasz_score(X, labels))

    return kmeans, labels, centroids

def train_kmeans_constrained(X):
    """
    Train a constrained KMeans model on the data.
    
    Args:
        X (np.ndarray): Features array.
    
    Returns:
        kmeans: Trained KMeansConstrained model.
        labels: Cluster labels for each point in the dataset.
    """
    # Compute initial centroids using block mean
    init_centroids = block_mean_centroid(X, n_clusters=12, block_size=50)

    kmeans = KMeansConstrained(
            n_clusters=12, 
            size_min=50,
            size_max=50,
            init=init_centroids,
            n_init=1,
            max_iter=500,
            tol=1e-4,
            random_state=42
    )

    labels = kmeans.fit_predict(X)
    centroids = kmeans.cluster_centers_

    print(collections.Counter(labels))
    print("Silhouette Score:", silhouette_score(X, labels))
    print("Calinski-Harabasz Score:", calinski_harabasz_score(X, labels))

    return kmeans, labels, centroids

def train_kmeans_final(X):
    """
    Train a KMeans model on the data for our use case.
    
    Args:
        X (np.ndarray): Features array.
    
    Returns:
        kmeans: Trained KMeans model.
        labels: Cluster labels for each point in the dataset.
    """

    kmeans = KMeansConstrained(
                n_clusters=12, 
                size_min=50,
                size_max=50,
                init='k-means++',
                n_init=50,
                max_iter=500,
                tol=1e-4,
                random_state=42
        )
    
    labels = kmeans.fit_predict(X)
    centroids = kmeans.cluster_centers_
    
    print(collections.Counter(labels))
    print("Silhouette Score:", silhouette_score(X, labels))
    print("Calinski-Harabasz Score:", calinski_harabasz_score(X, labels))
    
    return kmeans, labels, centroids