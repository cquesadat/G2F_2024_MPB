#!/usr/bin/env python3
"""
07_Train_and_Predict.py

Train ensemble models on the assembled numpy inputs and produce averaged
test set predictions for submission.

Inputs: 2_Numpy_inputs/train, 2_Numpy_inputs/test, 0_Input/Testing_data/1_Submission_Template_2024.csv
Outputs: 4_Predictions/1_First_Submission/test_predictions.csv

Adjust `N_MODELS`, `N_SNP`, `LR`, `BATCH_SIZE`, `EPOCHS` at top if needed.
"""
import os
import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow.keras import backend as K

from utils.data_utils import (
    load_data,
    scale_and_not_split_CV_train_all,
    normalize_targets,
    pearson_corr,
)
from utils.model import model_custom

# Configuration
N_MODELS = 10
N_SNP = 500
LR = 0.0005
BATCH_SIZE = 256
EPOCHS = 10
LOSS = 'mse'


def load_and_scale_train(data_dir, n_snp):
    data = load_data(data_dir, data_to_load=["soil", "weather", f"geno{n_snp}"])
    snp_all = data[f'geno{n_snp}']
    soil_all = data['soil']
    wth_all = data['weather']

    snp_sc, scaler_snp = scale_and_not_split_CV_train_all(snp_all)
    soil_sc, scaler_soil = scale_and_not_split_CV_train_all(soil_all)
    wth_sc, scaler_wth = scale_and_not_split_CV_train_all(wth_all)

    return (snp_sc, soil_sc, wth_sc), (scaler_snp, scaler_soil, scaler_wth)


def scale_test_with_train_scalers(test_data_dir, scalers, n_snp):
    data_test = load_data(test_data_dir, data_to_load=["soil", "weather", f"geno{n_snp}"])
    snp_test = data_test[f'geno{n_snp}']
    soil_test = data_test['soil']
    wth_test = data_test['weather']

    scaler_snp, scaler_soil, scaler_wth = scalers

    snp_test_sc = scaler_snp.transform(snp_test)
    soil_test_sc = scaler_soil.transform(soil_test)

    # scale weather (reshape 3D->2D, transform, reshape back)
    wth_dim_1 = wth_test.shape[0]; wth_dim_2 = wth_test.shape[1]; wth_dim_3 = wth_test.shape[2]
    wth_test_2D = wth_test.reshape(wth_dim_1, wth_dim_2 * wth_dim_3)
    wth_test_sc_2D = scaler_wth.transform(wth_test_2D)
    wth_test_sc = wth_test_sc_2D.reshape(wth_dim_1, wth_dim_2, wth_dim_3)

    return snp_test_sc, soil_test_sc, wth_test_sc


def main():
    cwd = os.getcwd()
    train_dir = os.path.join(cwd, '2_Numpy_inputs', 'train')
    test_dir = os.path.join(cwd, '2_Numpy_inputs', 'test')

    pheno_path = os.path.join(train_dir, 'pheno_splits.csv')
    if not os.path.exists(pheno_path):
        raise SystemExit(f'pheno_splits.csv not found at {pheno_path} - run assembler first')

    pheno = pd.read_csv(pheno_path)

    # load & scale training data (scalers returned for test scaling)
    (snp_tr, soil_tr, wth_tr), scalers = load_and_scale_train(train_dir, N_SNP)

    # Normalize targets using all envs (for training)
    y_all = pheno['yield_blue'].values.reshape(-1, 1)
    envs_all = pheno['env'].values
    y_all_normalized, _ = normalize_targets(y_all, envs_all)

    # Prepare test data scalers
    scaler_snp, scaler_soil, scaler_wth = scalers

    # load raw test arrays to be scaled
    data_test = load_data(test_dir, data_to_load=["soil", "weather", f"geno{N_SNP}"])
    snp_test = data_test[f'geno{N_SNP}']
    soil_test = data_test['soil']
    wth_test = data_test['weather']

    # scale test
    snp_test_sc = scaler_snp.transform(snp_test)
    soil_test_sc = scaler_soil.transform(soil_test)
    wth_dim_1 = wth_test.shape[0]; wth_dim_2 = wth_test.shape[1]; wth_dim_3 = wth_test.shape[2]
    wth_test_2D = wth_test.reshape(wth_dim_1, wth_dim_2 * wth_dim_3)
    wth_test_sc_2D = scaler_wth.transform(wth_test_2D)
    wth_test_sc = wth_test_sc_2D.reshape(wth_dim_1, wth_dim_2, wth_dim_3)

    # container for predictions per model
    preds_all = []

    for model_i in range(N_MODELS):
        print(f'Training model {model_i+1}/{N_MODELS}')
        K.clear_session()
        # build model
        wth_dim_2 = wth_tr.shape[1]
        wth_dim_3 = wth_tr.shape[2]
        snp_dim_2 = snp_tr.shape[1]
        soil_dim_2 = soil_tr.shape[1]

        model = model_custom(wth_dim_2, wth_dim_3, snp_dim_2, soil_dim_2)
        try:
            from tensorflow.keras.optimizers import AdamW
            opt = AdamW(learning_rate=LR)
        except Exception:
            from tensorflow.keras.optimizers import Adam
            opt = Adam(learning_rate=LR)
        model.compile(loss=LOSS, optimizer=opt, metrics=[pearson_corr])

        model.fit([wth_tr, snp_tr, soil_tr], y_all_normalized,
                  epochs=EPOCHS, batch_size=BATCH_SIZE, shuffle=True, verbose=0)

        # predict on scaled test
        preds = model.predict([wth_test_sc, snp_test_sc, soil_test_sc], batch_size=BATCH_SIZE, verbose=0)
        preds_all.append(preds.flatten())

    # Average predictions across models
    preds_stack = np.vstack(preds_all)  # shape (N_MODELS, n_test)
    preds_mean = preds_stack.mean(axis=0)

    # load submission template
    template_path = os.path.join(cwd, '0_Input', 'Testing_data', '1_Submission_Template_2024.csv')
    if not os.path.exists(template_path):
        # fallback to previous location if present
        template_path = os.path.join(test_dir, '1_Submission_Template_2024.csv')
    template = pd.read_csv(template_path)

    # attach averaged predictions
    template['prediction'] = preds_mean

    out_dir = os.path.join(cwd, '4_Predictions', '1_First_Submission')
    os.makedirs(out_dir, exist_ok=True)
    out_csv = os.path.join(out_dir, 'test_predictions.csv')
    template.to_csv(out_csv, index=False)
    print(f'Wrote predictions to {out_csv}')


if __name__ == '__main__':
    main()
