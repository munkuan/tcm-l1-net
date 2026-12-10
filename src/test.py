import sys, os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from dataproc.extract_data import load_data, load_data_clustering
from dataproc.pre_proc import preprocess_data
from dataproc.perform_lasso import perform_lasso
from train import train_advanced, train_basic
from train_on_cluster import train_on_cluster, train_on_cluster_basic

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
    
    # Perform lasso feature selection on the training data
    lasso_model, dev_loss, selected_features, X_train_sel, y_train, X_dev_sel, y_dev, X_test_sel, y_test = perform_lasso(X_train, y_train, X_dev, y_dev, X_test, y_test, alpha=0.01)
    lasso_model_cluster, dev_loss_cluster, selected_features_cluster, X_train_sel_cluster, y_train_cluster, X_dev_sel_cluster, y_dev_cluster, X_test_sel_cluster, y_test_cluster = perform_lasso(X_train_cluster, y_train_cluster, X_dev_cluster, y_dev_cluster, X_test_cluster, y_test_cluster, alpha=0.01)
    
    # Define model parameters
    input_shape = (X_train.shape[1],)
    num_classes = y_train.shape[1]
    epochs = 100
    batch_size = 32
    
    # Train the model
    model, history, best_hps = train_advanced(X_train, y_train, X_dev, y_dev, input_shape, num_classes, epochs, batch_size)
    model_lasso, history_lasso, best_hps_lasso = train_advanced(X_train_sel, y_train, X_dev_sel, y_dev, (X_train_sel.shape[1],), num_classes, epochs, batch_size)
    model_on_cluster, history_on_cluster, best_hps_on_cluster = train_on_cluster(X_train_cluster, X_dev_cluster, y_train_cluster, y_dev_cluster, epochs, batch_size)
    model_on_cluster_lasso, history_on_cluster_lasso, best_hps_on_cluster_lasso = train_on_cluster(X_train_sel_cluster, X_dev_sel_cluster, y_train_cluster, y_dev_cluster, epochs, batch_size)

    # Train the basic model
    model_basic = train_basic(X_train, y_train, X_dev, y_dev, input_shape, num_classes, epochs, batch_size)
    model_lasso_basic = train_basic(X_train_sel, y_train, X_dev_sel, y_dev, (X_train_sel.shape[1],), num_classes, epochs, batch_size)
    model_on_cluster_basic = train_on_cluster_basic(X_train_cluster, X_dev_cluster, y_train_cluster, y_dev_cluster, epochs, batch_size)
    model_on_cluster_lasso_basic = train_on_cluster_basic(X_train_sel_cluster, X_dev_sel_cluster, y_train_cluster, y_dev_cluster, epochs, batch_size)

    # Evaluate the model on the test set
    # Basic model evaluation
    print("Basic model evaluation:")
    print("Evaluating model trained on hypothesised labels of data:")
    test_loss, test_accuracy = test(model_basic, X_test, y_test)

    print("Evaluating model trained on hypothesised labels of data after lasso feature selection:")
    test_loss_lasso, test_accuracy_lasso = test(model_lasso_basic, X_test_sel, y_test)

    print("Evaluating model trained on labels from clustering of data:")
    test_loss_on_cluster, test_accuracy_on_cluster = test(model_on_cluster_basic, X_test_cluster, y_test_cluster)

    print("Evaluating model trained on labels from clustering of data after lasso feature selection:")
    test_loss_on_cluster_lasso, test_accuracy_on_cluster_lasso = test(model_on_cluster_lasso_basic, X_test_sel_cluster, y_test_cluster)

    # Advanced model evaluation
    print("Advanced model evaluation:")
    print("Evaluating model trained on hypothesised labels of data:")
    test_loss, test_accuracy = test(model, X_test, y_test)

    print("Evaluating model trained on hypothesised labels of data after lasso feature selection:")
    test_loss_lasso, test_accuracy_lasso = test(model_lasso, X_test_sel, y_test)

    print("Evaluating model trained on labels from clustering of data:")
    test_loss_on_cluster, test_accuracy_on_cluster = test(model_on_cluster, X_test_cluster, y_test_cluster)

    print("Evaluating model trained on labels from clustering of data after lasso feature selection:")
    test_loss_on_cluster_lasso, test_accuracy_on_cluster_lasso = test(model_on_cluster_lasso, X_test_sel_cluster, y_test_cluster)