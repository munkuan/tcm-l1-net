from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import numpy as np

# TRAIN/DEV/TEST SPLIT
def split_data(X, y, test_size=0.2, random_state=42):
    """
    Split the data into training, development, and test sets.
    
    Args:
        X (np.ndarray): Features array.
        y (np.ndarray): Labels array.
        test_size (float): Proportion of the dataset to include in the test split.
        random_state (int): Random seed for reproducibility.
    """
    # Split into training and test sets (480 train, 120 test)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=test_size, random_state=random_state)
    
    # Further split the training set into training and development sets (384 train, 96 dev)
    X_train, X_dev, y_train, y_dev = train_test_split(X_train, y_train, test_size=test_size, random_state=random_state)
    
    print("Training set shape:", X_train.shape, y_train.shape)
    print("Development set shape:", X_dev.shape, y_dev.shape)
    print("Test set shape:", X_test.shape, y_test.shape)
    
    return X_train, X_dev, X_test, y_train, y_dev, y_test

def standardize_data(X_train, X_dev, X_test):
    """
    Standardize the features using StandardScaler.
    
    Args:
        X_train (np.ndarray): Training features.
        X_dev (np.ndarray): Development features.
        X_test (np.ndarray): Test features.
    
    Returns:
        X_train_scaled, X_dev_scaled, X_test_scaled: Standardized feature arrays.
    """
    scaler = StandardScaler()
    
    # Fit on training data and transform
    X_train_scaled = scaler.fit_transform(X_train)
    
    # Transform development and test data
    X_dev_scaled = scaler.transform(X_dev)
    X_test_scaled = scaler.transform(X_test)
    
    print("Standardization complete.")
    return X_train_scaled, X_dev_scaled, X_test_scaled

def preprocess_data(X, y):
    """
    Preprocess the data by splitting and standardizing.
    
    Args:
        X (np.ndarray): Features array.
        y (np.ndarray): Labels array.
    """
    X_train, X_dev, X_test, y_train, y_dev, y_test = split_data(X, y)
    
    # Standardize the features
    X_train_scaled, X_dev_scaled, X_test_scaled = standardize_data(X_train, X_dev, X_test)
    
    return X_train_scaled, X_dev_scaled, X_test_scaled, y_train, y_dev, y_test

def standardize_data_for_clustering(X):
    """
    Preprocess the data for clustering by standardizing.
    
    Args:
        X (np.ndarray): Features array.
    Returns:
        X_scaled (np.ndarray): Standardized features array.
    """
    scaler = StandardScaler()
    
    # Fit on the entire dataset and transform
    X_scaled = scaler.fit_transform(X)
    
    return X_scaled

def perform_PCA(X, n_components=0.95):
    """
    Perform PCA on the features to reduce dimensionality.
    
    Args:
        X (np.ndarray): Features array.
        n_components (int): Number of principal components to keep.
    
    Returns:
        X_pca (np.ndarray): Transformed features array with reduced dimensions.
    """
    from sklearn.decomposition import PCA
    
    pca = PCA(n_components=n_components)
    X_pca = pca.fit_transform(X)

    print(pca.n_components_)
    return X_pca

def preprocess_data_for_clustering(X):
    """
    Preprocess the data for clustering by standardizing and performing PCA.
    
    Args:
        X (np.ndarray): Features array.
    Returns:
        X_processed (np.ndarray): Preprocessed features array ready for clustering.
    """
    # Standardize the features
    X_scaled = standardize_data_for_clustering(X)
    
    # Perform PCA for dimensionality reduction
    X_pca = perform_PCA(X_scaled, n_components=0.95)
    
    return X_pca