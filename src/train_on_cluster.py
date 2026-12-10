import sys
import os


sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from dataproc.extract_data import load_data_clustering
from dataproc.pre_proc import preprocess_data
from train import train_advanced, train_basic


def train_on_cluster(X_train, X_dev, y_train, y_dev, epochs, batch_size):
    """
    Train a model on clustered data.
    """
    # Train the model
    input_shape = (X_train.shape[1],)
    num_classes = y_train.shape[1]

    model, history, best_hps = train_advanced(X_train, y_train, X_dev, y_dev, input_shape, num_classes, epochs, batch_size)

    return model, history, best_hps

def train_on_cluster_basic(X_train, X_dev, y_train, y_dev, epochs, batch_size):
    """
    Train a model on clustered data.
    """
    # Train the model
    input_shape = (X_train.shape[1],)
    num_classes = y_train.shape[1]

    model = train_basic(X_train, y_train, X_dev, y_dev, input_shape, num_classes, epochs, batch_size)

    return model
