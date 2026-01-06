"""
Data utilities

This module provides the utilities required by the
model training scripts (`06_HP_Tuning.py` and `07_Train_and_Predict.py`).
"""

import os
import numpy as np
from sklearn.preprocessing import MinMaxScaler
import gc
import tensorflow as tf


def load_data(data_dir, data_to_load=["soil", "weather", "geno"]):
    """Load numpy arrays from `data_dir` for the requested data types.

    Returns a dict mapping dtype -> np.ndarray.
    """
    data = {}
    for dtype in data_to_load:
        path = os.path.join(data_dir, f"{dtype}.npy")
        data[dtype] = np.load(path)
    return data


def scale_and_split_CV(npy_arr, val_mask, min_val=0, max_val=1):
    """Scale array to [min_val,max_val] using train rows and split by val_mask.

    Handles 2D and 3D arrays (3D flattened to 2D for scaling).
    Returns: (train_scaled, val_scaled, scaler)
    """
    dimensions = len(npy_arr.shape)
    scaler = MinMaxScaler(feature_range=(min_val, max_val))
    if dimensions == 3:
        n, t, f = npy_arr.shape
        arr2 = npy_arr.reshape(n, t * f)
        scaler = scaler.fit(arr2[~val_mask])
        arr2_sc = scaler.transform(arr2)
        arr_sc = arr2_sc.reshape(n, t, f)
    else:
        scaler = scaler.fit(npy_arr[~val_mask])
        arr_sc = scaler.transform(npy_arr)

    return arr_sc[~val_mask].astype('float32'), arr_sc[val_mask].astype('float32'), scaler


def scale_and_not_split_CV_train_all(npy_arr, min_val=0, max_val=1):
    """Scale whole array using all rows (used to prepare training arrays and scalers).

    Returns (scaled_array, scaler).
    """
    dimensions = len(npy_arr.shape)
    scaler = MinMaxScaler(feature_range=(min_val, max_val))
    if dimensions == 3:
        n, t, f = npy_arr.shape
        arr2 = npy_arr.reshape(n, t * f)
        scaler = scaler.fit(arr2)
        arr2_sc = scaler.transform(arr2)
        arr_sc = arr2_sc.reshape(n, t, f)
    else:
        scaler = scaler.fit(npy_arr)
        arr_sc = scaler.transform(npy_arr)
    return arr_sc.astype('float32'), scaler


def normalize_targets(y, envs):
    """Normalize targets per-environment to 0-1. Returns (y_normalized, env_min_max).
    env_min_max maps env -> (min, max).
    """
    y_normalized = np.zeros_like(y)
    env_min_max = {}
    for env in np.unique(envs):
        idx = np.where(envs == env)[0]
        env_min = y[idx].min()
        env_max = y[idx].max()
        y_normalized[idx] = (y[idx] - env_min) / (env_max - env_min)
        env_min_max[env] = (env_min, env_max)
    return y_normalized, env_min_max


def pearson_corr(true_values, pred_values):
    """TensorFlow implementation of Pearson correlation for metrics."""
    true_values = tf.cast(true_values, tf.float64)
    pred_values = tf.cast(pred_values, tf.float64)
    mean_true = tf.reduce_mean(true_values)
    mean_pred = tf.reduce_mean(pred_values)
    num = tf.reduce_sum((true_values - mean_true) * (pred_values - mean_pred))
    den = tf.sqrt(tf.reduce_sum(tf.square(true_values - mean_true)) * tf.reduce_sum(tf.square(pred_values - mean_pred)))
    return num / (den + 1e-8)


def pearson_correlation_per_env(true_values, pred_values, envs):
    """Compute average Pearson correlation across environments.

    `true_values` and `pred_values` are numpy arrays (or tensors convertible to numpy);
    `envs` is a 1D array of environment labels aligned to rows.
    """
    corrs = []
    for env in np.unique(envs):
        mask = (envs == env)
        tv = true_values[mask]
        pv = pred_values[mask]
        if len(tv) > 1:
            # convert to tensors and reuse pearson_corr
            corr = pearson_corr(tf.convert_to_tensor(tv), tf.convert_to_tensor(pv))
            corrs.append(corr.numpy())
    return np.mean(corrs) if len(corrs) > 0 else 0.0


class AveragePearsonCorrelationCallback(tf.keras.callbacks.Callback):
    """Keras callback that computes average per-environment Pearson after each epoch.

    Expects `val_data` as ([inputs], labels) and `envs_val` as environment labels for the validation set.
    """
    def __init__(self, val_data, envs_val):
        super().__init__()
        self.val_data = val_data
        self.envs_val = envs_val

    def on_epoch_end(self, epoch, logs=None):
        val_inputs, val_labels = self.val_data
        val_preds = self.model.predict(val_inputs, batch_size=128)
        avg_pearson = pearson_correlation_per_env(val_labels, val_preds, self.envs_val)
        if logs is not None:
            logs['avg_pearson_corr'] = float(avg_pearson)
        # cleanup
        del val_inputs, val_labels, val_preds
        gc.collect()
