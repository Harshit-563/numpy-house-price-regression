"""
NumPy House Price Regression

Assembled from your step-by-step solutions.
"""

import numpy as np

# Step 1 - impute_nan_with_mean
import numpy as np
def impute_nan_with_mean(X):
    """Replace every NaN in X with that column's nan-aware mean (all-NaN cols -> 0).

    Args:
        X: (N, F) array-like of floats, may contain NaN.

    Returns:
        (N, F) float ndarray with no NaNs.
    """
    X = np.array(X, dtype=float)
    col_means = np.nanmean(X, axis=0) 
    col_means = np.where(np.isnan(col_means), 0, col_means)

    rows, cols = X.shape
    for i in range(rows):
        for j in range(cols):
            if np.isnan(X[i][j]):
                X[i][j] = col_means[j]
    return X

# Step 2 - compute_iqr_bounds
def compute_iqr_bounds(X, k=1.5):
    # TODO: Compute per-column lower/upper clip bounds using the IQR rule.
    pass
    q1 = np.percentile(X, 25, axis=0)
    q3 = np.percentile(X, 75, axis=0)
    iqr = q3 - q1
    lower = q1 - k*iqr
    upper = q3 + k*iqr
    return lower,upper

# Step 3 - clip_columns
import numpy as np

def clip_columns(X, lower, upper):
    a = [[0 for _ in range(len(X[0]))] for _ in range(len(X))]

    for i in range(len(X)):
        for j in range(len(X[0])):
            a[i][j] = min(max(X[i][j], lower[j]), upper[j])

    return np.array(a)

# Step 4 - make_ratio_feature
def make_ratio_feature(numerator, denominator, eps=1e-8):
    # TODO: Form a derived ratio feature from two 1-D arrays with safe division.
    r = numerator/(denominator+eps)
    return r

# Step 5 - append_column
import numpy as np


def append_column(X, col):
  col_2d = np.asarray(col).reshape(-1, 1)
  return np.hstack((X, col_2d))

# Step 6 - one_hot_encode
def one_hot_encode(labels):
    # TODO: Convert a 1-D array of categorical labels into a dense binary one-hot matrix.
    labels = np.asarray(labels)
    unique = np.unique(labels)
    a = np.where(labels[:, None] == unique[None, :],1.0,0.0)
    return a.astype(float)

# Step 7 - fit_standardizer
import numpy as np
def fit_standardizer(X):
    # TODO: Compute per-column mean and std used to standardize features...
    mean = np.mean(X,axis=0)
    std = np.std(X,axis=0) 
    new_std = np.where(std == 0, 1.0, std)
    return mean,new_std

# Step 8 - apply_standardizer
def apply_standardizer(X, mean, std):
    # TODO: Return the scaled matrix (X - mean) / std via broadcasting.
    return  (X-mean)/std

# Step 9 - add_bias_column
def add_bias_column(X):
    # TODO: Prepend a column of ones to a 2-D feature matrix X...
    n = X.shape[0]
    ones = np.ones((n,1))
    return np.hstack([ones, X])

# Step 10 - make_shuffled_indices
import numpy as np


def make_shuffled_indices(n_samples, seed):
  rng = np.random.RandomState(seed)
  indices = np.arange(n_samples)
  return rng.permutation(indices)

# Step 11 - partition_indices
def partition_indices(indices, train_ratio, val_ratio):
    # TODO: Split a shuffled index array into train, validation, and test index arrays.
    n = len(indices)
    n_train = int(n * train_ratio)
    n_val = int(n * val_ratio)
    train = indices[0 : n_train]
    val = indices[n_train : n_train + n_val]
    test = indices[n_train + n_val :]
    a = [train,val,test]
    return a

# Step 12 - subset_xy
def subset_xy(X, y, indices):
    X_sub = X[indices]
    y_sub = y[indices]
    return X_sub, y_sub

# Step 13 - ols_fit
def ols_fit(X, y):
    # TODO: return the ordinary-least-squares weight vector for a linear model.
    A = X.T @ X 
    b = X.T @ y
    return np.linalg.solve(A, b)

# Step 14 - ols_predict
def ols_predict(X, theta):
    # TODO: Predict continuous targets with a fitted linear model.
    return X @ theta

# Step 15 - mean_absolute_error
def mean_absolute_error(y_true, y_pred):
    # TODO: return the mean absolute error between targets and predictions
    return np.mean(abs(y_pred-y_true))

# Step 16 - root_mean_squared_error
def root_mean_squared_error(y_true, y_pred):
    """Compute root mean squared error between targets and predictions.

    Args:
        y_true (np.ndarray): Ground-truth targets, shape (N,).
        y_pred (np.ndarray): Predicted targets, shape (N,).

    Returns:
        float: RMSE value.
    """
    # TODO: return the root mean squared error as a Python float
    return np.sqrt(np.mean((y_pred-y_true)**2))

# Step 17 - r_squared
def r_squared(y_true, y_pred):
    # TODO: Compute R^2 = 1 - SS_res/SS_tot (return 0.0 if SS_tot is 0)...
    SS_res = np.sum((y_pred-y_true)**2)
    SS_tot = np.sum((y_true-y_true.mean())**2) 
    if(SS_tot==0) :
        return 0.0
    return 1 - SS_res/SS_tot

# Step 18 - residual_summary (not yet solved)
# TODO: implement

# Step 19 - prepare_cleaned_features (not yet solved)
# TODO: implement

# Step 20 - assemble_feature_matrix (not yet solved)
# TODO: implement

# Step 21 - make_train_val_test (not yet solved)
# TODO: implement

# Step 22 - standardize_and_add_bias (not yet solved)
# TODO: implement

# Step 23 - evaluate_predictions (not yet solved)
# TODO: implement

# Step 24 - house_price_pipeline (not yet solved)
# TODO: implement

