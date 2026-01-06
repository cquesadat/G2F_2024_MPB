#!/usr/bin/env python3
"""
05_Process_Data_Numpy.py

Purpose: assemble numpy-ready training and test inputs from processed phenotype,
         genotype, weather and soil files.
Inputs: 1_Intermediate_processed_data/pheno_her_filt/PHENO_META_TRAIN_BLUEs.csv,
        1_Intermediate_processed_data/pheno_means.csv,
        1_Intermediate_processed_data/5_Genotype_Data_All_2014_2025_Hybrids_imputed_PandG_subset_numeric.csv,
        snp_importance_ordered.csv,
        1_Intermediate_processed_data/weather/* and 1_Intermediate_processed_data/soil/*,
        0_Input/Testing_data/1_Submission_Template_2024.csv
Outputs: 2_Numpy_inputs/train/* (pheno_splits.csv, soil.npy, weather.npy, geno{n}.npy)
         2_Numpy_inputs/test/* (geno, soil, weather numpy arrays)
"""
import os
import pandas as pd
import numpy as np

# Use current working directory as project root so paths are repo-relative
project_root = os.getcwd()


# --- Load BLUEs
BLUEs = pd.read_csv(os.path.join(project_root, "1_Intermediate_processed_data", "pheno_her_filt", "PHENO_META_TRAIN_BLUEs.csv"))
BLUEs['year'] = BLUEs['env'].str.split("_").str[-1]
BLUEs = BLUEs.drop(columns=[c for c in ['SE'] if c in BLUEs.columns])
BLUEs = BLUEs.rename(columns={'BLUE':'yield_blue'})
BLUEs = BLUEs.sort_values(by=['year', 'env'], ascending=[True, True])

# --- Load pheno means (robust to column name differences)
pheno_means = pd.read_csv(os.path.join(project_root, "1_Intermediate_processed_data", "pheno_means.csv"))
if 'Yield_Mg_ha' in pheno_means.columns:
    pheno_means = pheno_means.rename(columns={'Yield_Mg_ha':'yield_mean'})
elif 'mean_yield' in pheno_means.columns:
    pheno_means = pheno_means.rename(columns={'mean_yield':'yield_mean'})
pheno_means['year'] = pheno_means['env'].str.split("_").str[-1]
pheno_means.loc[pheno_means['env']=='MNH1L_2022', 'env'] = 'MNH1_2022'
pheno_means.loc[pheno_means['env']=='IAH4L_2023', 'env'] = 'IAH4_2023'

# Merge targets
pheno = pd.merge(BLUEs, pheno_means, on=['env', 'genotype', 'year'], how='left')
# Exclude GEH (Germany) envs
mask_germany = pheno['env'].isin(pheno['env'][pheno['env'].str.startswith("GEH")].unique())
pheno = pheno[~mask_germany].reset_index(drop=True)

# --- Load genotype numeric matrix
geno = pd.read_csv(os.path.join(project_root, "1_Intermediate_processed_data", "5_Genotype_Data_All_2014_2025_Hybrids_imputed_PandG_subset_numeric.csv"))
geno.rename(columns={geno.columns[0]: 'genotype'}, inplace=True)

# Keep only hybrids present in genotype matrix
mask_geno = pheno['genotype'].isin(geno['genotype'])
pheno = pheno[mask_geno].reset_index(drop=True)

# --- Splits and CV assignment
pheno['split'] = 'train'
pheno.loc[pheno['year']=='2022','split'] ='val'
pheno.loc[pheno['year']=='2023','split'] ='val'
pheno['CV'] = 1
pheno.loc[pheno['year']=='2016','CV'] = 2
pheno.loc[pheno['year']=='2017','CV'] = 2
pheno.loc[pheno['year']=='2018','CV'] = 3
pheno.loc[pheno['year']=='2019','CV'] = 3
pheno.loc[pheno['year']=='2020','CV'] = 4
pheno.loc[pheno['year']=='2021','CV'] = 4
pheno.loc[pheno['year']=='2022','CV'] = 5
pheno.loc[pheno['year']=='2023','CV'] = 5

# Targets: use BLUE for train, mean for val
pheno['Yield_Mg_ha'] = pheno['yield_blue']
if 'yield_mean' in pheno.columns:
    pheno.loc[pheno['split']=='val','Yield_Mg_ha'] = pheno.loc[pheno['split']=='val','yield_mean']

numpy_base = os.path.join(project_root, "2_Numpy_inputs")
os.makedirs(os.path.join(numpy_base, "train"), exist_ok=True)
os.makedirs(os.path.join(numpy_base, "test"), exist_ok=True)
pheno.to_csv(os.path.join(numpy_base, "train", "pheno_splits.csv"), index=False)
n_samples = pheno.shape[0]

# --- SNP selection: read ordered SNP list
ordered_path = os.path.join(project_root, 'snp_importance_ordered.csv')
ordered = pd.read_csv(ordered_path)
ordered_snps = ordered['snp'].astype(str).tolist()

# helper to resolve SNP names to columns in geno
def resolve_snps(requested, geno_cols):
    resolved = []
    geno_set = set(geno_cols)
    for snp in requested:
        candidates = [snp, 'SNP_' + snp, snp.replace('SNP_','')]
        found = next((c for c in candidates if c in geno_set), None)
        if found:
            resolved.append(found)
    return resolved

# SNP subsets to save
n_snps_list = [200, 350, 500, 650, 800]
for n_snps in n_snps_list:
    top_snps = ordered_snps[:n_snps]
    sel = resolve_snps(top_snps, geno.columns)
    sel = ['genotype'] + sel
    geno_filtered = geno.loc[:, geno.columns.isin(sel)]
    n_snps_filtered = geno_filtered.shape[1] - 1
    X_snps_filtered = np.zeros((n_samples, n_snps_filtered))
    for i in range(n_samples):
        row = geno_filtered[geno_filtered['genotype']==pheno['genotype'].iloc[i]].to_numpy()[:,1:]
        X_snps_filtered[i,:] = row
    np.save(os.path.join(numpy_base, "train", f"geno{n_snps}.npy"), X_snps_filtered)

# --- Soil (train)
soil_csv = pd.read_csv(os.path.join(project_root, "1_Intermediate_processed_data", "soil", "soil_train.csv"))
n_soilvars = soil_csv.shape[1] - 1
X_soil = np.zeros((n_samples,n_soilvars))
for i in range(n_samples):
    row = soil_csv[soil_csv['env']==pheno['env'].iloc[i]].to_numpy()[:,1:]
    X_soil[i,:] = row
np.save(os.path.join(numpy_base, "train", "soil.npy"), X_soil)

# --- Weather (train)
weather_dir_train = os.path.join(project_root, "1_Intermediate_processed_data", "weather", "train", "filtered_imputed")
weather_files = os.listdir(weather_dir_train)
dfs = []
columns_to_cumsum = ['PRECTOTCORR', 'T2M', 'ALLSKY_SFC_SW_DWN']
for file in weather_files:
    if not file.lower().endswith('.csv'): continue
    env_csv = pd.read_csv(os.path.join(weather_dir_train, file))
    env = file[:-4]
    env_csv['env'] = env
    if 'YYYYMMDD' in env_csv.columns:
        env_csv = env_csv.drop(columns=["YYYYMMDD"])
    # align to original slicing behavior
    env_csv = env_csv[60:-1].reset_index(drop=True)
    for col in columns_to_cumsum:
        if col in env_csv.columns:
            env_csv[f"{col}_CS"] = env_csv[col].cumsum()
    dfs.append(env_csv)
weather_csv = pd.concat(dfs, ignore_index=True)

n_timesteps = 240
n_weathervar = 14
X_weather = np.zeros((n_samples, n_timesteps, n_weathervar))
for i in range(n_samples):
    env_mask = (weather_csv['env'] == pheno['env'].iloc[i])
    env_df = weather_csv[env_mask]
    env_np = env_df.to_numpy()
    env_np_filt = np.hstack((env_np[:, :11], env_np[:, -3:]))
    X_weather[i,:,:] = env_np_filt
np.save(os.path.join(numpy_base, "train", "weather.npy"), X_weather)

# --- Prepare test inputs (geno, soil, weather)
test_instances = pd.read_csv(os.path.join(project_root, "0_Input", "Testing_data", "1_Submission_Template_2024.csv"))
test_instances.columns = [c.strip() for c in test_instances.columns]
if test_instances.shape[1] >= 2:
    test_instances.columns = ["env","genotype"] + list(test_instances.columns[2:])

n_samples_test = test_instances.shape[0]

# Genotype test
n_snps = geno.shape[1]-1
X_snps_test = np.zeros((n_samples_test,n_snps))
for i in range(n_samples_test):
    row = geno[geno['genotype']==test_instances['genotype'].iloc[i]].to_numpy()[:,1:]
    X_snps_test[i,:] = row
np.save(os.path.join(numpy_base, "test", "geno.npy"), X_snps_test)

# Create SNP subsets for test using ordered list (same selection as train)
for n_snps in n_snps_list:
    top_snps = ordered_snps[:n_snps]
    sel = resolve_snps(top_snps, geno.columns)
    sel = ['genotype'] + sel
    geno_filtered = geno.loc[:, geno.columns.isin(sel)]
    n_snps_filtered = geno_filtered.shape[1] - 1
    X_snps_filtered = np.zeros((n_samples_test,n_snps_filtered))
    for i in range(n_samples_test):
        row = geno_filtered[geno_filtered['genotype']==test_instances['genotype'].iloc[i]].to_numpy()[:,1:]
        X_snps_filtered[i,:] = row
    np.save(os.path.join(numpy_base, "test", f"geno{n_snps}.npy"), X_snps_filtered)

# Soil test
soil_csv_test = pd.read_csv(os.path.join(project_root, "1_Intermediate_processed_data", "soil", "soil_test.csv"))
n_soilvars = soil_csv_test.shape[1] - 1
X_soil_test = np.zeros((n_samples_test,n_soilvars))
for i in range(n_samples_test):
    row = soil_csv_test[soil_csv_test['env']==test_instances['env'].iloc[i]].to_numpy()[:,1:]
    X_soil_test[i,:] = row
np.save(os.path.join(numpy_base, "test", "soil.npy"), X_soil_test)

# Weather test
weather_dir_test = os.path.join(project_root, "1_Intermediate_processed_data", "weather", "test", "filtered_imputed")
weather_files = os.listdir(weather_dir_test)
dfs = []
for file in weather_files:
    if not file.lower().endswith('.csv'): continue
    env_csv = pd.read_csv(os.path.join(weather_dir_test, file))
    env = file[:-4]
    env_csv['env'] = env
    if 'YYYYMMDD' in env_csv.columns:
        env_csv = env_csv.drop(columns=["YYYYMMDD"])
    env_csv = env_csv[60:-1].reset_index(drop=True)
    for col in columns_to_cumsum:
        if col in env_csv.columns:
            env_csv[f"{col}_CS"] = env_csv[col].cumsum()
    dfs.append(env_csv)
weather_csv = pd.concat(dfs, ignore_index=True)

n_timesteps = 240
n_weathervar = 14
X_weather_test = np.zeros((n_samples_test, n_timesteps, n_weathervar))
for i in range(n_samples_test):
    env_mask = (weather_csv['env'] == test_instances['env'].iloc[i])
    env_df = weather_csv[env_mask]
    env_np = env_df.to_numpy()
    env_np_filt = np.hstack((env_np[:, :11], env_np[:, -3:]))
    X_weather_test[i,:,:] = env_np_filt
np.save(os.path.join(numpy_base, "test", "weather.npy"), X_weather_test)

print('05_Process_Data_Numpy: saved train/test numpy inputs under 2_Numpy_inputs')
