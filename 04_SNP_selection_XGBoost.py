#!/usr/bin/env python3
"""
04_SNP_selection_XGBoost.py

Purpose: rank SNPs by importance using repeated K-fold XGBoost on genotype matrix
         with genotype BLUPs as target.
Inputs: 1_Intermediate_processed_data/5_Genotype_Data_All_2014_2025_Hybrids_imputed_PandG_subset_numeric.csv,
        1_Intermediate_processed_data/PHENO_GENO_BLUPS_Yield.csv
Outputs: snp_importance_ordered.csv (ordered SNP importance list)
"""
import os
import pandas as pd
import numpy as np
from sklearn.model_selection import RepeatedKFold
import xgboost as xgb


# Input/output paths
geno_path = '1_Intermediate_processed_data/5_Genotype_Data_All_2014_2025_Hybrids_imputed_PandG_subset_numeric.csv'
blup_path = '1_Intermediate_processed_data/PHENO_GENO_BLUPS_Yield.csv'
out_path = 'snp_importance_ordered.csv'

print('Loading genotype matrix and Yield BLUPs')
geno = pd.read_csv(geno_path)
geno.rename(columns={geno.columns[0]: 'genotype'}, inplace=True)
blups = pd.read_csv(blup_path)
blups.rename(columns={blups.columns[0]: 'genotype'}, inplace=True)

# Merge to keep only genotypes present in both
common = pd.merge(blups, geno, on='genotype', how='inner')
if common.shape[0] == 0:
    raise SystemExit('No common genotypes between BLUPs and genotype matrix')

y = common['BLUP'].to_numpy()
X = common.drop(columns=['genotype', 'BLUP']).to_numpy()
cols = common.drop(columns=['genotype', 'BLUP']).columns.tolist()

print(f'Using {X.shape[0]} genotypes and {X.shape[1]} SNPs')

# Cross-validation and model parameters
n_splits = 5
n_repeats = 20
cv = RepeatedKFold(n_splits=n_splits, n_repeats=n_repeats, random_state=0)

params = dict(
    n_estimators=200,
    max_depth=6,
    learning_rate=0.05,
    colsample_bytree=0.8,
    subsample=0.8,
    random_state=0,
    verbosity=0
)

importances = np.zeros((n_splits * n_repeats, X.shape[1]))

print('Starting RepeatedKFold XGBoost training...')
fold = 0
for train_idx, test_idx in cv.split(X):
    X_train, y_train = X[train_idx], y[train_idx]
    X_test, y_test = X[test_idx], y[test_idx]

    model = xgb.XGBRegressor(**params)
    model.fit(X_train, y_train)

    fi = model.feature_importances_
    if fi.shape[0] != X.shape[1]:
        # safety: align length
        fi = np.resize(fi, X.shape[1])
    importances[fold, :] = fi
    fold += 1
    print(f' Completed fold {fold}/{n_splits * n_repeats}')

# Mean importance across folds
mean_imp = np.mean(importances, axis=0)
imp_df = pd.DataFrame({'snp': cols, 'mean_importance': mean_imp})
imp_df = imp_df.sort_values('mean_importance', ascending=False).reset_index(drop=True)

# Save full ordered list to repository root
imp_df.to_csv(out_path, index=False)
print(f'Wrote {out_path}')

