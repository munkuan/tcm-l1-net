import numpy as np
from sklearn.linear_model import MultiTaskLasso
from sklearn.metrics import mean_squared_error


def perform_lasso(X_train, y_train, X_dev, y_dev, X_test, y_test, alpha=0.01, verbose=True):
    """
    Select features with MultiTaskLasso on one-hot multi-class targets.

    Args:
        X_train (np.ndarray): (n_train, n_features)
        y_train (np.ndarray): (n_train, n_classes) one-hot
        X_dev   (np.ndarray): (n_dev, n_features)
        y_dev   (np.ndarray): (n_dev, n_classes) one-hot
        X_test  (np.ndarray): (n_test, n_features)
        y_test  (np.ndarray): (n_test, n_classes) one-hot
        alpha   (float)     : L1 strength.

    Returns:
        lasso_model      : fitted MultiTaskLasso
        dev_loss         : MSE on dev in one-hot space
        selected_features: np.ndarray of kept column indices
        X_train_sel, y_train, X_dev_sel, y_dev, X_test_sel, y_test
    """
    X_train = np.asarray(X_train, dtype=np.float64)
    X_dev   = np.asarray(X_dev,   dtype=np.float64)
    y_train = np.asarray(y_train, dtype=np.float64)
    y_dev   = np.asarray(y_dev,   dtype=np.float64)
    X_test  = np.asarray(X_test,  dtype=np.float64)
    y_test  = np.asarray(y_test,  dtype=np.float64)

    lasso_model = MultiTaskLasso(alpha=alpha, max_iter=50000)
    lasso_model.fit(X_train, y_train)

    keep_mask = np.any(lasso_model.coef_ != 0, axis=0)

    if not keep_mask.any():
        if verbose:
            print(f"[perform_lasso] alpha={alpha} zeroed everything; "
                  f"keeping all {X_train.shape[1]} features.")
        keep_mask = np.ones(X_train.shape[1], dtype=bool)

    selected_features = np.where(keep_mask)[0]

    dev_pred = lasso_model.predict(X_dev)
    dev_loss = mean_squared_error(y_dev, dev_pred)

    if verbose:
        print(f"[perform_lasso] alpha={alpha}: kept "
              f"{len(selected_features)}/{X_train.shape[1]} features, "
              f"dev_loss={dev_loss:.4f}")

    X_train_sel = X_train[:, selected_features]
    X_dev_sel   = X_dev[:,   selected_features]
    X_test_sel  = X_test[:,  selected_features]

    return (lasso_model, dev_loss, selected_features,
            X_train_sel, y_train, X_dev_sel, y_dev, X_test_sel, y_test)
    

