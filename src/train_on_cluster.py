import sys
import os


sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from dataproc.extract_data import load_data_clustering
from dataproc.pre_proc import preprocess_data
from train import train_advanced


def train_on_cluster(epochs, batch_size):
    """
    Train a model on clustered data.
    """
    # Load and preprocess the data
    X, y = load_data_clustering()
    X_train, X_dev, X_test, y_train, y_dev, y_test = preprocess_data(X, y)
    

    # Train the model
    input_shape = (X_train.shape[1],)
    num_classes = y_train.shape[1]

    model, history, best_hps = train_advanced(X_train, y_train, X_dev, y_dev, input_shape, num_classes, epochs, batch_size)

    return model, history, best_hps

