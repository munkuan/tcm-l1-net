import sys, os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from dataproc.extract_data import load_data, load_data_clustering
from dataproc.pre_proc import preprocess_data
from train import train_advanced
from train_on_cluster import train_on_cluster

def test(model, X_test, y_test):
    """
    Evaluate the trained model on the test set.
    
    Args:
        model: Trained Keras model.
        X_test (np.ndarray): Test features.
        y_test (np.ndarray): Test labels.
    
    Returns:
        test_loss: Loss on the test set.
        test_accuracy: Accuracy on the test set.
    """
    test_loss, test_accuracy = model.evaluate(X_test, y_test)
    print(f"Test Loss: {test_loss:.4f}, Test Accuracy: {test_accuracy:.4f}")
    return test_loss, test_accuracy

if __name__ == "__main__":
    # Load and preprocess the data
    X, y = load_data()
    X_train, X_dev, X_test, y_train, y_dev, y_test = preprocess_data(X, y)

    # Load and preprocess the data for clustering
    X_cluster, y_cluster = load_data_clustering()
    X_train_cluster, X_dev_cluster, X_test_cluster, y_train_cluster, y_dev_cluster, y_test_cluster = preprocess_data(X_cluster, y_cluster)
    
    
    # Define model parameters
    input_shape = (X_train.shape[1],)
    num_classes = y_train.shape[1]
    epochs = 100
    batch_size = 32
    
    # Train the model
    model, history, best_hps = train_advanced(X_train, y_train, X_dev, y_dev, input_shape, num_classes, epochs, batch_size)
    model_on_cluster, history_on_cluster, best_hps_on_cluster = train_on_cluster(X_train_cluster, X_dev_cluster, y_train_cluster, y_dev_cluster, epochs, batch_size)
    
    # Evaluate the model on the test set
    print("Evaluating model trained on hypothesised labels of data:")
    test_loss, test_accuracy = test(model, X_test, y_test)

    print("Evaluating model trained on labels from clustering of data:")
    test_loss_on_cluster, test_accuracy_on_cluster = test(model_on_cluster, X_test_cluster, y_test_cluster)