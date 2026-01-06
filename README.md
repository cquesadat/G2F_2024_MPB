# MaizeG2F 2024 — MPB_Group Contribution

## Short description

This repository contains the preprocessing and modeling pipeline to implement the models used to participate in the G2F Maize Prediction Competition 2024 from the MPB_Group. 

## Modeling Strategy

- **Overview:** An ensemble of Keras models that combine three data modalities: weather (time-series per environment), genotype (selected SNP subsets), and soil features. 

- **Targets & normalization:** Training uses per-genotype BLUEs (from `01_pheno_pipeline.R`) as targets; validation uses environment means. Targets are normalized per-environment (0-1) during training.

- **SNP selection:** `04_SNP_selection_XGBoost.py` ranks SNPs by importance; top-N SNP subsets (e.g., 250, 300, 350, 500) are used to build genotype inputs.

- **Cross-validation & tuning:** Year-based CV splits and repeated CV are used for hyperparameter tuning in `06_HP_Tuning.py`. The primary validation metric is average per-environment Pearson correlation.

- **Training & ensemble:** `07_Train_and_Predict.py` fits multiple models (default `N_MODELS = 10`) using the same hyperparameters and training setup, then produces final test predictions by averaging the ensemble outputs.

## Run order (run from repository root)
1. `Rscript 01_pheno_pipeline.R`
2. `Rscript 02_Weather_and_Soil_Processing.R`
3. `bash 03_Filter_geno_data.sh`  # this calls `03.1_derive_missing_hybrids.R` internally — do NOT run `03.1` separately
4. `python3 04_SNP_selection_XGBoost.py`
5. `python3 05_Process_Data_Numpy.py`
6. `python3 06_HP_Tuning.py`
7. `python3 07_Train_and_Predict.py`

### Notes and environment

- The shell script `03_Filter_geno_data.sh` and tools expect a Unix-like shell; run on Linux or inside a container.
- External tools required (set via environment variables if not on PATH):
  - `bcftools`, `bgzip` (samtools/bcftools)
  - Java (for BEAGLE and NGSEP)
  - `BEAGLE_JAR` : path to Beagle jar (export BEAGLE_JAR=/path/to/beagle.jar)
  - `NGSEP_JAR`  : path to NGSEP jar (export NGSEP_JAR=/path/to/NGSEP.jar)
  - Optional overrides: `BGZIP`, `BCFTOOLS`, `JAVA` environment variables
  - GPU: steps `06_HP_Tuning.py` and `07_Train_and_Predict.py` can benefit from GPU acceleration when training models. To use a GPU, install the TensorFlow GPU package compatible with your CUDA/cuDNN versions and ensure drivers are configured. On machines without GPUs the CPU-only TensorFlow will still run but training will be much slower.
- To run this pipeline you will need to use Python, R and Bash. Details on how to configure each are provided below

### Python
Create a virtual environment and install requirements:

```bash
python -m venv .venv
# Activate (Linux / WSL / container)
source .venv/bin/activate
pip install -r requirements.txt
```

### R
The R scripts require several packages (tidyverse, lubridate, SpATS, lme4, lmerTest, emmeans, nasapower, apsimx, imputeTS). Install them in R:

```r
packages <- c('tidyverse','lubridate','SpATS','lme4','lmerTest','emmeans','nasapower','apsimx','imputeTS')
install.packages(setdiff(packages, rownames(installed.packages())))
```

### Bash
Create a small shell `config.example.env` or export variables manually:

```bash
export BEAGLE_JAR=/path/to/beagle.jar
export NGSEP_JAR=/path/to/NGSEP.jar
export BGZIP=bgzip
export BCFTOOLS=bcftools
export JAVA=java
```

## Data layout and how to populate `0_Input`

Large genomic and training files provided by the competition organizers are expected under `0_Input/Training_data/`. They can be downloaded from the competition Google Drive: [G2F 2024 input files](https://drive.google.com/drive/folders/1IQ3zoxBuuSP9KBYbH5dxicEjovyDtpsu). Place the downloaded files into `0_Input/Training_data/` (and `0_Input/Testing_data/`) before running the pipeline. The file `0_Input/year_location_info_previous.csv` is included in this repository (used to fill missing latitude/longitude for environments).
  - `0_Input/Training_data/1_Training_Trait_Data_2014_2023.csv`
  - `0_Input/Training_data/2_Training_Meta_Data_2014_2023.csv`
  - `0_Input/Training_data/5_Genotype_Data_All_2014_2025_Hybrids.vcf` (large)
  - `0_Input/Testing_data/1_Submission_Template_2024.csv`
  - `0_Input/Testing_data/2_Testing_Meta_Data_2024.csv`

### Output layout
- `1_Intermediate_processed_data/`  : processed pheno, weather, soil, and genotype CSVs
- `2_Numpy_inputs/`                : numpy inputs used for training and testing
- `3_Modeling/`                    : model tuning outputs
- `4_Predictions/`                 : submission CSV

## Contributors

See [CONTRIBUTORS.md](CONTRIBUTORS.md) for a short list of contributors and their roles.




