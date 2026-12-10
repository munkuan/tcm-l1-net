import matplotlib.pyplot as plt
import sys, os
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense
from tensorflow.keras.callbacks import EarlyStopping
import keras_tuner as kt
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from dataproc.extract_data import load_data
from dataproc.pre_proc import preprocess_data

def train_basic(X_train, y_train, X_dev, y_dev, input_shape, num_classes, epochs=100, batch_size=32):
    """
    Train a simple feedforward neural network on the training data.
    
    Args:
        X_train (np.ndarray): Training features.
        y_train (np.ndarray): Training labels (one-hot encoded).
        X_dev (np.ndarray): Development features.
        y_dev (np.ndarray): Development labels (one-hot encoded).
        input_shape (tuple): Shape of the input features.
        num_classes (int): Number of output classes.
        epochs (int): Number of training epochs.
        batch_size (int): Size of the training batches.
    
    Returns:
        model: Trained Keras model.
    """
    # Define a simple feedforward neural network
    model = Sequential([
        Dense(256, activation='relu', input_shape=input_shape),
        Dense(256, activation='relu'),
        Dense(num_classes, activation='softmax')
    ])
    
    # Compile the model
    model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])

    # Implement early stopping
    early_stopping = EarlyStopping(monitor='val_loss', mode='min', patience=15, restore_best_weights=True)

    # Train the model
    history = model.fit(X_train, y_train, validation_data=(X_dev, y_dev), epochs=epochs, batch_size=batch_size, callbacks=[early_stopping])

    # Print accuracy and loss for each epoch
    for epoch in range(len(history.history['loss'])):
            print(
                f"Epoch {epoch + 1}/{len(history.history['loss'])} - "
                f"loss: {history.history['loss'][epoch]:.4f} - "
                f"accuracy: {history.history['accuracy'][epoch]:.4f} - "
                f"val_loss: {history.history['val_loss'][epoch]:.4f} - "
                f"val_accuracy: {history.history['val_accuracy'][epoch]:.4f}"
            )

    # Draw learning curves for loss and accuracy
    plt.figure(figsize=(12, 5))
    plt.subplot(1, 2, 1)
    plt.plot(history.history['loss'], label='Train Loss')
    plt.plot(history.history['val_loss'], label='Validation Loss') 
    plt.title('Model Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.legend()

    plt.subplot(1, 2, 2)
    plt.plot(history.history['accuracy'], label='Train Accuracy')
    plt.plot(history.history['val_accuracy'], label='Validation Accuracy')
    plt.title('Model Accuracy')
    plt.xlabel('Epoch')
    plt.ylabel('Accuracy')
    plt.legend()

    plt.tight_layout()
    plt.show()

    return model

def train_advanced(X_train, y_train, X_dev, y_dev, input_shape, num_classes,
                epochs=100, batch_size=32,
                max_trials=20, tuner_epochs=100, search_patience=10,
                final_patience=15, verbose=1):
    """
    Train a feedforward NN on (X_train, y_train), using Keras Tuner to
    search the optimal number of hidden layers and units per layer.

    Args:
        X_train, y_train : training data (one-hot labels).
        X_dev,   y_dev   : validation data (used for tuning AND final early stop).
        input_shape      : tuple, e.g. (128,).
        num_classes      : int, e.g. 12.
        epochs           : epochs for the final training run.
        batch_size       : batch size.
        max_trials       : number of architectures to try during search.
        tuner_epochs     : max epochs per trial during the search.
        search_patience  : early-stopping patience during search.
        final_patience   : early-stopping patience for the final model.
        verbose          : 0/1/2.

    Returns:
        model    : best trained Keras model.
        history  : History object of the final training run.
        best_hps : dict of the winning hyperparameters.
    """

    def build_model(hp):
        model = Sequential()
        n_layers = hp.Int('num_layers', min_value=1, max_value=3, step=1)

        for i in range(n_layers):
            units = hp.Int(f'units_{i}', min_value=32, max_value=256, step=32)
            model.add(Dense(units, activation='relu',
                            input_shape=input_shape if i == 0 else None))

        model.add(Dense(num_classes, activation='softmax'))

        model.compile(
            optimizer='adam',
            loss='categorical_crossentropy',
            metrics=['accuracy'],
        )
        return model

    # Search for the best hyperparameters using Keras Tuner
    tuner = kt.RandomSearch(
        build_model,
        objective='val_loss',
        max_trials=max_trials,
        executions_per_trial=1,
        directory='tuner_logs',
        project_name='tcm_arch_search',
        overwrite=False,
    )

    search_stop = EarlyStopping(
        monitor='val_loss', mode='min',
        patience=search_patience, restore_best_weights=True,
    )

    if verbose:
        print(f"\n[Search] Trying {max_trials} architectures "
              f"(up to {tuner_epochs} epochs each)...\n")

    tuner.search(
        X_train, y_train,
        validation_data=(X_dev, y_dev),
        epochs=tuner_epochs,
        batch_size=batch_size,
        callbacks=[search_stop],
        verbose=verbose,
    )

    best_hps = tuner.get_best_hyperparameters(num_trials=1)[0]
    n_best = best_hps.get('num_layers')
    print("\n" + "=" * 60)
    print("BEST ARCHITECTURE FOUND")
    print("=" * 60)
    print(f"  Hidden layers : {n_best}")
    for i in range(n_best):
        print(f"    Layer {i+1}: {best_hps.get(f'units_{i}')} units, ")
    print("=" * 60 + "\n")

   # Build and train the final model with the best hyperparameters
    model = build_model(best_hps)

    final_stop = EarlyStopping(
        monitor='val_loss', mode='min',
        patience=final_patience, restore_best_weights=True,
    )

    history = model.fit(
        X_train, y_train,
        validation_data=(X_dev, y_dev),
        epochs=epochs,
        batch_size=batch_size,
        callbacks=[final_stop],
        verbose=verbose,
    )

     # Print accuracy and loss for each epoch

    for epoch in range(len(history.history['loss'])):
        print(
            f"Epoch {epoch + 1}/{len(history.history['loss'])} - "
            f"loss: {history.history['loss'][epoch]:.4f} - "
            f"accuracy: {history.history['accuracy'][epoch]:.4f} - "
            f"val_loss: {history.history['val_loss'][epoch]:.4f} - "
            f"val_accuracy: {history.history['val_accuracy'][epoch]:.4f}"
        )

    # Draw learning curves for loss and accuracy
    plt.figure(figsize=(12, 5))

    plt.subplot(1, 2, 1)
    plt.plot(history.history['loss'], label='Train Loss')
    plt.plot(history.history['val_loss'], label='Validation Loss')
    plt.title('Model Loss')
    plt.xlabel('Epoch'); plt.ylabel('Loss'); plt.legend()

    plt.subplot(1, 2, 2)
    plt.plot(history.history['accuracy'], label='Train Accuracy')
    plt.plot(history.history['val_accuracy'], label='Validation Accuracy')
    plt.title('Model Accuracy')
    plt.xlabel('Epoch'); plt.ylabel('Accuracy'); plt.legend()

    plt.tight_layout()
    plt.show()

    return model, history, {
        'num_layers': n_best,
        'units': [best_hps.get(f'units_{i}') for i in range(n_best)],
    }

if __name__ == "__main__":
    # Load and preprocess the data
    X, y = load_data()
    X_train, X_dev, X_test, y_train, y_dev, y_test = preprocess_data(X, y)
    

    # Train the model
    input_shape = (X_train.shape[1],)
    num_classes = y_train.shape[1]
    model = train_basic(X_train, y_train, X_dev, y_dev, input_shape, num_classes)

