WD=$(pwd)

# External tool locations (override via env vars)
BGZIP=${BGZIP:-bgzip}
BCFTOOLS=${BCFTOOLS:-bcftools}
JAVA=${JAVA:-java}
BEAGLE_JAR=${BEAGLE_JAR:-"$HOME/software/beagle/beagle.29Oct24.c8e.jar"}
NGSEP_JAR=${NGSEP_JAR:-"$HOME/software/NGSEP/NGSEPcore_5.0.0.jar"}

# 03_Filter_geno_data.sh
# Purpose: process and impute genotype VCFs then convert to a numeric matrix
# Inputs: 1_Intermediate_processed_data/5_Genotype_Data_missing_hybrids.vcf,
#         0_Input/Training_data/5_Genotype_Data_All_2014_2025_Hybrids.vcf
# Outputs: numeric genotype CSV under 1_Intermediate_processed_data/

# Get a VCF with missing hybrids based on other hybrids' parents
Rscript ${WD}/03.1_derive_missing_hybrids.R

bgzip -l 9 -@ 8 ${WD}/1_Intermediate_processed_data/5_Genotype_Data_missing_hybrids.vcf
bcftools index ${WD}/1_Intermediate_processed_data/5_Genotype_Data_missing_hybrids.vcf.gz

bgzip -l 9 -@ 8 -o ${WD}/1_Intermediate_processed_data/5_Genotype_Data_All_2014_2025_Hybrids.vcf.gz ${WD}/0_Input/Training_data/5_Genotype_Data_All_2014_2025_Hybrids.vcf
bcftools index ${WD}/1_Intermediate_processed_data/5_Genotype_Data_All_2014_2025_Hybrids.vcf.gz

# Merge, normalize, filter and impute
bcftools merge -Ou ${WD}/1_Intermediate_processed_data/5_Genotype_Data_All_2014_2025_Hybrids.vcf.gz ${WD}/1_Intermediate_processed_data/5_Genotype_Data_missing_hybrids.vcf.gz | \
  bcftools norm -Ou -m -any - | \
  bcftools norm -Ou -d none | \
  bcftools +fill-tags -Ou | \
  bcftools view --threads 8 -v snps -i 'MAF>0.01' | \
  sed "s#/#|#g" | \
  $JAVA -jar "$BEAGLE_JAR" gt=/dev/stdin nthreads=16 out=${WD}/1_Intermediate_processed_data/5_Genotype_Data_All_2014_2025_Hybrids_imputed &>/dev/null

# Revert '|' to '/' then compress
gunzip ${WD}/1_Intermediate_processed_data/5_Genotype_Data_All_2014_2025_Hybrids_imputed.vcf.gz
sed "s#|#/#g" ${WD}/1_Intermediate_processed_data/5_Genotype_Data_All_2014_2025_Hybrids_imputed.vcf | \
  bgzip -@ 8 -l 9 > ${WD}/1_Intermediate_processed_data/5_Genotype_Data_All_2014_2025_Hybrids_imputed.vcf.gz

# Create an index to the modified VCF
bcftools index ${WD}/1_Intermediate_processed_data/5_Genotype_Data_All_2014_2025_Hybrids_imputed.vcf.gz

# Identify shared sample list between train/test phenotypic data
cat <(cut -f3 -d ',' ${WD}/1_Intermediate_processed_data/PHENO_META_TRAIN_flagged.CSV | tail -n +2) \
  <(cut -f2 -d ',' ${WD}/0_Input/Testing_data/1_Submission_Template_2024.csv | tail -n +2) | \
  sort -d | uniq > ${WD}/1_Intermediate_processed_data/5_Pheno_train_and_test_samples.list

# Identify the shared list of samples between phenotypic and genotypic data
comm -12 ${WD}/1_Intermediate_processed_data/5_Pheno_train_and_test_samples.list \
  <(bcftools query -l ${WD}/1_Intermediate_processed_data/5_Genotype_Data_All_2014_2025_Hybrids_imputed.vcf.gz | sort -d) \
  > ${WD}/1_Intermediate_processed_data/5_Pheno_and_Geno_samples.list

# Subset VCF to shared pheno-geno samples
bcftools view -S ${WD}/1_Intermediate_processed_data/5_Pheno_and_Geno_samples.list \
  ${WD}/1_Intermediate_processed_data/5_Genotype_Data_All_2014_2025_Hybrids_imputed.vcf.gz -Oz9 \
  -o ${WD}/1_Intermediate_processed_data/5_Genotype_Data_All_2014_2025_Hybrids_imputed_PandG_subset.vcf.gz --threads 8

# Convert VCF to numeric matrix (NGSEP)
$JAVA -jar "$NGSEP_JAR" VCFConverter -i ${WD}/1_Intermediate_processed_data/5_Genotype_Data_All_2014_2025_Hybrids_imputed_PandG_subset.vcf.gz \
  -o ${WD}/1_Intermediate_processed_data/5_Genotype_Data_All_2014_2025_Hybrids_imputed_PandG_subset -rrBLUP

cat <(bcftools query -f '%ID\n' ${WD}/1_Intermediate_processed_data/5_Genotype_Data_All_2014_2025_Hybrids_imputed_PandG_subset.vcf.gz | sed '1i\\' | tr '\n' ',' | sed "s/,$/\n/") \
  <(paste -d '' ${WD}/1_Intermediate_processed_data/5_Genotype_Data_All_2014_2025_Hybrids_imputed_PandG_subset_rrBLUP_samples.txt ${WD}/1_Intermediate_processed_data/5_Genotype_Data_All_2014_2025_Hybrids_imputed_PandG_subset_rrBLUP.in | tr ' ' ',') | \
  awk -F, 'NR==1 {print; next} {for (i=2; i<=NF; i++) $i = ($i + 1) / 2} 1' OFS=, > \
  ${WD}/1_Intermediate_processed_data/5_Genotype_Data_All_2014_2025_Hybrids_imputed_PandG_subset_numeric.csv

rm ${WD}/1_Intermediate_processed_data/5_Genotype_Data_All_2014_2025_Hybrids_imputed_PandG_subset_rrBLUP* \
  ${WD}/1_Intermediate_processed_data/5_Genotype_Data_All_2014_2025_Hybrids.vcf.gz \
  ${WD}/1_Intermediate_processed_data/5_Genotype_Data_All_2014_2025_Hybrids.vcf.gz.csi \
  ${WD}/1_Intermediate_processed_data/5_Genotype_Data_All_2014_2025_Hybrids_imputed.vcf.gz \
  ${WD}/1_Intermediate_processed_data/5_Genotype_Data_All_2014_2025_Hybrids_imputed.vcf.gz.csi \
  ${WD}/1_Intermediate_processed_data/5_Pheno_train_and_test_samples.list \
  ${WD}/1_Intermediate_processed_data/5_Pheno_and_Geno_samples.list \
  ${WD}/1_Intermediate_processed_data/5_Genotype_Data_All_2014_2025_Hybrids_imputed.log \
  ${WD}/1_Intermediate_processed_data/5_Genotype_Data_All_2014_2025_Hybrids_imputed.vcf


