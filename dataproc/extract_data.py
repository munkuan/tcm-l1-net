import scipy.io as sio
import numpy as np
from tensorflow.keras.utils import to_categorical
import sys, os

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

def load_data():
    """
    Load and preprocess the data from the .mat file.
    
    Returns:
        X (np.ndarray): Features array of shape (n_samples, n_features).
        y (np.ndarray): One-hot encoded labels array of shape (n_samples, n_categories).
    """
    # Load the data from the .mat file
    mat_data = sio.loadmat('C:\\Users\\tmunk\\OneDrive\\Documents\\GitHub\\L1-TCM-Net\\data\\categories_normalized_trainingset.mat')
    X = mat_data['TCM_normalized'].astype(np.float32)  # Features
    print("X shape:", X.shape, "dtype:", X.dtype)

    # Build labels based on the number of samples in each category
    n_categories, n_per_category = 12, 50
    y = np.repeat(np.arange(n_categories), n_per_category)
    print("y shape:", y.shape, "dtype:", y.dtype)
    print("Label counts:", np.bincount(y))

    # One-hot for categorical cross-entropy
    y = to_categorical(y, num_classes=n_categories)

    # Sanity checks
    print("y shape after one-hot encoding:", y.shape, "dtype:", y.dtype)
    return X, y

def load_data_clustering():
    """
    Load data and assign y value based on clustering labels.

    Returns:
        X (np.ndarray): Features array of shape (n_samples, n_features).
        y (np.ndarray): One-hot encoded labels array of shape (n_samples, n_categories).
    """
    from clustering_analysis.cluster_main import train_cluster
    # Load the data from the .mat file
    mat_data = sio.loadmat('C:\\Users\\tmunk\\OneDrive\\Documents\\GitHub\\L1-TCM-Net\\data\\categories_normalized_trainingset.mat')
    X = mat_data['TCM_normalized'].astype(np.float32)  # Features
    print("X shape:", X.shape, "dtype:", X.dtype)

    kmeans, labels, centroids = train_cluster()
    n_clusters = len(np.unique(labels))
    y = labels.astype(np.int32)
    print("y shape:", y.shape, "dtype:", y.dtype)
    print("Label counts:", np.bincount(y))

    # One-hot for categorical cross-entropy
    y = to_categorical(y, num_classes=n_clusters)

    # Sanity checks
    print("y shape after one-hot encoding:", y.shape, "dtype:", y.dtype)
    return X, y

def load_data_for_clustering():
    """
    Load and preprocess the data for clustering from the .mat file.
    
    Returns:
        X (np.ndarray): Features array of shape (n_samples, n_features).
    """
    # Load the data from the .mat file
    mat_data = sio.loadmat('C:\\Users\\tmunk\\OneDrive\\Documents\\GitHub\\L1-TCM-Net\\data\\categories_normalized_trainingset.mat')
    X = mat_data['TCM_normalized'].astype(np.float32)  # Features
    print("X shape:", X.shape, "dtype:", X.dtype)

    return X