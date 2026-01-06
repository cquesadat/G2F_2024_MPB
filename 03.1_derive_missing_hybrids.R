
rm(list = ls())

## 03.1_derive_missing_hybrids.R
## Purpose: build VCF columns for specific hybrids derived from parent columns
## Inputs: 0_Input/Training_data/5_Genotype_Data_All_2014_2025_Hybrids.vcf
## Outputs: 1_Intermediate_processed_data/5_Genotype_Data_missing_hybrids.vcf

library(tidyverse)

hyb2build <- c(
  "LH123HT/LH244","MO17/LH244","PHG80/PHP02","PHK76/LH244",
  "PHN11_PHW65_0032/PHT69","PHN11_PHW65_0094/PHT69",
  "PHW65_MOG_0060/LH195","PHW65_MOG_0075/PHT69",
  "PHW65_MOG_0115/PHT69","PHW65_MOG_0195/PHT69",
  "PHW65_MOG_0200/LH195","PHW65_MOG_0221/LH195",
  "PHW65_MOG_0388/PHT69","PHW65_MOG_0675/LH195","PHZ51/LH244"
)

hyb_parents <- str_split(hyb2build, "/", simplify = TRUE) %>% as.vector() %>% unique()

# Paths 
vcf_in <- file.path(getwd(), '0_Input', 'Training_data', '5_Genotype_Data_All_2014_2025_Hybrids.vcf')
vcf_out <- file.path(getwd(), '1_Intermediate_processed_data', '5_Genotype_Data_missing_hybrids.vcf')

vcf <- read.delim(vcf_in, skip = 10, check.names = FALSE)

parent_vcf <-
  vcf[, c(1:9, sapply(hyb_parents, function(z) grep(pattern = z, x = colnames(vcf))[1]))] %>%
  pivot_longer(names_to = "hybrid", values_to = "GT", -(`#CHROM`:FORMAT)) %>%
  separate(col = hybrid, into = c('left', 'right'), sep = '/') %>%
  separate(col = GT, into = c('izq', 'der'), sep = '/') %>%
  filter(izq != '.' & der != '.')

parent_vcf <- bind_rows(
  select(parent_vcf, -c(right, der)) %>% rename('right' = 'left', 'der' = 'izq'),
  select(parent_vcf, -c(left, izq))
) %>% distinct(`#CHROM`, POS, ID, REF, ALT, QUAL, FILTER, INFO, FORMAT, right, .keep_all = TRUE)

for (hyb in hyb2build) {
  pars <- str_split(hyb, '/', simplify = TRUE)
  pars <- filter(parent_vcf, right %in% pars) %>%
    pivot_wider(names_from = 'right', values_from = 'der') %>%
    unite(!!hyb, !!pars[1]:!!pars[2], sep = '/')

  if (exists("out_vcf")) {
    out_vcf <- full_join(x = out_vcf, y = pars, by = colnames(pars)[-10])
  } else {
    out_vcf <- pars
  }
}

readLines(vcf_in, n = 9) %>% writeLines(., vcf_out)

mutate(out_vcf, across(`LH123HT/LH244`:`PHZ51/LH244`,
                       ~ ifelse(grepl(pattern = 'NA', x = .x) | is.na(.x), './.', .x))) %>%
  arrange(`#CHROM`, POS) %>%
  write.table(file = vcf_out, quote = FALSE, row.names = FALSE, sep = '\t', append = TRUE)

