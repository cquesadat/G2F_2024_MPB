#!/usr/bin/env python3
"""
06_HP_Tuning.py

Purpose: run hyperparameter grid search using the assembled numpy train inputs
Inputs: 2_Numpy_inputs/train (arrays and pheno_splits.csv)
Outputs: 3_Modeling/06_hp_tuning_results.csv (one row per hyperparameter combo)
"""
import os
import itertools
import pandas as pd
import numpy as np
import tensorflow as tf

from utils.data_utils import (
    load_data,
    normalize_targets,
    scale_and_split_CV,
    pearson_corr,
    pearson_correlation_per_env,
    AveragePearsonCorrelationCallback,
)
from utils.model import model_custom

try:
    from tensorflow.keras.optimizers import AdamW
except Exception:
    from tensorflow.keras.optimizers import Adam as AdamW  # fallback to Adam if AdamW not present


def run_one_combo(n_snps, lr, bs, loss_func, pheno, data_dir):
    # Load arrays
    data = load_data(data_dir, data_to_load=["soil","weather",f"geno{n_snps}"])
    snp_all = data[f'geno{n_snps}']
    soil_all = data['soil']
    wth_all = data['weather']

    fold_vals = []
    fold_epochs = []
    for CV_split in range(1,6):
        mask_val = pheno['CV'].isin([CV_split])

        # Targets
        y_train = pheno['yield_blue'][~mask_val].values.reshape(-1,1)
        y_val = pheno['yield_mean'][mask_val].values.reshape(-1,1)
        train_envs = pheno[~mask_val]['env'].values
        val_envs = pheno[mask_val]['env'].values

        # Normalize targets per environment
        y_train_normalized, _ = normalize_targets(y_train, train_envs)
        y_val_normalized, _ = normalize_targets(y_val, val_envs)

        # Scale and split arrays
        snp_train, snp_val, _ = scale_and_split_CV(snp_all, mask_val)
        soil_train, soil_val, _ = scale_and_split_CV(soil_all, mask_val)
        wth_train, wth_val, _ = scale_and_split_CV(wth_all, mask_val)

        # Shapes
        wth_dim_2 = wth_train.shape[1]
        wth_dim_3 = wth_train.shape[2]
        snp_dim_2 = snp_train.shape[1]
        soil_dim_2 = soil_train.shape[1]

        # Build model
        tf.keras.backend.clear_session()
        model = model_custom(wth_dim_2, wth_dim_3, snp_dim_2, soil_dim_2)
        optimizer = AdamW(learning_rate=lr)
        model.compile(loss=loss_func, optimizer=optimizer, metrics=[pearson_corr])

        # Callbacks: use AveragePearsonCorrelationCallback from data_utils
        val_data = ([wth_val, snp_val, soil_val], y_val_normalized)
        pearson_callback = AveragePearsonCorrelationCallback(val_data=val_data, envs_val=val_envs)
        stop_early = tf.keras.callbacks.EarlyStopping(monitor='avg_pearson_corr',
                                                     patience=10,
                                                     min_delta=1e-4,
                                                     restore_best_weights=True,
                                                     mode='max')

        # Fit (do not save model)
        try:
            history = model.fit([wth_train, snp_train, soil_train],
                                y_train_normalized,
                                epochs=200,
                                validation_data=val_data,
                                callbacks=[pearson_callback, stop_early],
                                batch_size=bs,
                                shuffle=True,
                                verbose=0)
        except Exception as e:
            # If training fails, return NaNs for this fold
            print(f"Training failed for CV {CV_split} combo n_snps={n_snps}, lr={lr}, bs={bs}, loss={loss_func}: {e}")
            fold_vals.append(np.nan)
            fold_epochs.append(np.nan)
            continue

        # Evaluate: predict on validation set and compute per-env Pearson
        preds = model.predict([wth_val, snp_val, soil_val], batch_size=bs, verbose=0)
        pear = pearson_correlation_per_env(y_val_normalized, preds, val_envs)
        fold_vals.append(float(pear))
        # determine epoch with best avg_pearson_corr (if available)
        avg_hist = history.history.get('avg_pearson_corr', []) if 'history' in locals() else []
        if len(avg_hist) > 0:
            try:
                best_epoch = int(np.nanargmax(avg_hist)) + 1
            except Exception:
                best_epoch = np.nan
        else:
            best_epoch = np.nan
        fold_epochs.append(best_epoch)

    return fold_vals, fold_epochs


def main():
    cwd = os.getcwd()
    pheno_path = os.path.join(cwd, '2_Numpy_inputs', 'train', 'pheno_splits.csv')
    if not os.path.exists(pheno_path):
        raise SystemExit(f'pheno_splits.csv not found at {pheno_path} - run assembler first')

    pheno = pd.read_csv(pheno_path)

    data_dir = os.path.join(cwd, '2_Numpy_inputs', 'train')

    # Grid
    n_snps_list = [200, 350, 500, 650, 800]
    lrs = [0.0005, 0.0001, 0.00005]
    bss = [128, 256, 512]
    loss_funcs = ['mse', 'mae']

    rows = []
    combos = list(itertools.product(n_snps_list, lrs, bss, loss_funcs))
    total = len(combos)
    for idx, (n_snps, lr, bs, loss_func) in enumerate(combos, 1):
        print(f'[{idx}/{total}] Running combo n_snps={n_snps} lr={lr} bs={bs} loss={loss_func}')
        fold_vals, fold_epochs = run_one_combo(n_snps, lr, bs, loss_func, pheno, data_dir)
        mean_val = np.nanmean(fold_vals) if len(fold_vals) > 0 else np.nan
        row = {
            'n_snps': n_snps,
            'lr': lr,
            'batch_size': bs,
            'loss': loss_func,
            'mean_val_pearson': mean_val,
        }
        # add fold columns
        for i, v in enumerate(fold_vals, 1):
            row[f'fold{i}'] = v
        for i, e in enumerate(fold_epochs, 1):
            row[f'fold{i}_epoch'] = e
        rows.append(row)

    df = pd.DataFrame(rows)
    out_dir = os.path.join(cwd, '3_Modeling')
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, '06_hp_tuning_results.csv')
    df.to_csv(out_path, index=False)
    print(f'Wrote results to {out_path}')


if __name__ == '__main__':
    main()
