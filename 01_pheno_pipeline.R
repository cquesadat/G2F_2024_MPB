#!/usr/bin/env Rscript

# 01_pheno_pipeline.R
# Purpose: process raw phenotype and metadata to produce per-environment summaries,
#          BLUEs and genotype BLUPs used later in the pipeline.
# Inputs: 0_Input/Training_data/1_Training_Trait_Data_2014_2023.csv,
#         0_Input/Training_data/2_Training_Meta_Data_2014_2023.csv,
#         0_Input/year_location_info_previous.csv (optional but expected)
# Outputs: 1_Intermediate_processed_data/pheno_means.csv,
#          1_Intermediate_processed_data/pheno_her_filt/PHENO_META_TRAIN_flagged.csv,
#          1_Intermediate_processed_data/pheno_her_filt/PHENO_META_TRAIN_BLUEs.csv,
#          1_Intermediate_processed_data/pheno_her_filt/PHENO_META_TRAIN_summary.csv,
#          1_Intermediate_processed_data/PHENO_GENO_BLUPS_Yield.csv,
#          1_Intermediate_processed_data/META_TEST_CLEAN.CSV,
#          1_Intermediate_processed_data/env_summary.csv

rm(list = ls())

library(tidyverse)
library(lubridate)
library(SpATS)
library(lme4)
library(lmerTest)
library(emmeans)
source('https://raw.githubusercontent.com/AparicioJohan/MrBeanApp/refs/heads/main/R/SpATSplus.R')
source('https://raw.githubusercontent.com/AparicioJohan/MrBeanApp/refs/heads/main/R/lme4plus.R')

dir.create("1_Intermediate_processed_data", showWarnings = FALSE)
dir.create("1_Intermediate_processed_data/pheno_her_filt", recursive = TRUE, showWarnings = FALSE)

# --- Paths 
traits_path <- "0_Input/Training_data/1_Training_Trait_Data_2014_2023.csv"
meta_path   <- "0_Input/Training_data/2_Training_Meta_Data_2014_2023.csv"

pheno_train <- read.csv(traits_path, stringsAsFactors = FALSE)

pheno_train <- pheno_train[!is.na(pheno_train$Yield_Mg_ha), ]
meta_train  <- read.csv(meta_path, stringsAsFactors = FALSE)

# Normalize irrigated column and create an 'irrigated_general' flag
meta_train$Irrigated <- ifelse(is.na(meta_train$Irrigated), NA, as.character(meta_train$Irrigated))
meta_train$Irrigated <- gsub("^yes$", "irrigated", meta_train$Irrigated, ignore.case = TRUE)
meta_train$irrigated_general <- apply(meta_train, 1, function(row) any(grepl("irrigat", row, ignore.case = TRUE)))

# Remove some known non-irrigated entries 
meta_train[meta_train$Env %in% c("NCH1_2017","TXH2_2022", "COH1_2023", "MNH1_2022"), "irrigated_general"] <- FALSE

# Select columns to keep 
pheno_tokeep <- c("Year", "Env", "Hybrid", "Plot_Area_ha","Date_Planted", "Date_Harvested", "Yield_Mg_ha")
meta_tokeep  <- c("Year", "Env", "irrigated_general","City","Latitude_of_Field_Corner_.1..lower.left.",
                   "Longitude_of_Field_Corner_.1..lower.left.","Latitude_of_Field_Corner_.2..lower.right.",
                   "Longitude_of_Field_Corner_.2..lower.right.","Latitude_of_Field_Corner_.3..upper.right.",
                   "Longitude_of_Field_Corner_.3..upper.right.","Latitude_of_Field_Corner_.4..upper.left.",
                   "Longitude_of_Field_Corner_.4..upper.left.")

pheno_train <- pheno_train[, intersect(names(pheno_train), pheno_tokeep)]
meta_train  <- meta_train[, intersect(names(meta_train), meta_tokeep)]

# Harmonize names
colnames(pheno_train) <- c("year", "env", "genotype", "plot_area", "date_planted", "date_harvested", "Yield_Mg_ha")[1:ncol(pheno_train)]
colnames(meta_train) <- c("year", "env", "irrigated", "city", "lat1", "lon1", "lat2", "lon2", "lat3", "lon3", "lat4", "lon4")[1:ncol(meta_train)]

# Parse dates 
pheno_train$date_planted <- mdy(pheno_train$date_planted)
pheno_train$date_harvested <- mdy(pheno_train$date_harvested)

# Compute mean lat/lon from corners 
meta_train <- meta_train %>%
  mutate(latitude = rowMeans(select(., starts_with('lat')), na.rm = TRUE),
         longitude= rowMeans(select(., starts_with('lon')), na.rm = TRUE)) %>%
  select(-matches('^lat[0-9]+$'), -matches('^lon[0-9]+$'))

# Harmonize some env names as in previous G2F publication
pheno_train$env <- gsub("NYS1","NYH1", pheno_train$env)
meta_train$env  <- gsub("NYS1","NYH1", meta_train$env)
pheno_train$env <- gsub("IAH1[a-z]","IAH1", pheno_train$env)
meta_train$env  <- gsub("IAH1[a-z]","IAH1", meta_train$env)
meta_train <- unique(meta_train)

# Try to fill missing lat/lon using an external year_loc_previous file if present
year_loc_previous <- read.csv("0_Input/year_location_info_previous.csv", stringsAsFactors = FALSE)
year_loc_previous$env <- paste0(year_loc_previous$location, "_", year_loc_previous$year)
meta_tofill <- meta_train[!complete.cases(meta_train), ]
for (env_fill in intersect(meta_tofill$env, year_loc_previous$env)){
  meta_train[meta_train$env==env_fill, c('city','latitude','longitude')] <-
    year_loc_previous[year_loc_previous$env==env_fill, c('city','latitude','longitude')]
}

# Manual fixes from original
meta_train[meta_train$env=="TXH2_2018", c('latitude','longitude')] <- c(33.57446,-101.75364)
meta_train[meta_train$env=="TXH2_2014", c('latitude','longitude')] <- c(34.17198,-101.73011)

# Fill remaining missing by city mean
city_means <- meta_train %>% group_by(city) %>% summarise(latitude = mean(latitude, na.rm = TRUE), longitude = mean(longitude, na.rm = TRUE))
meta_tofill <- meta_train[!complete.cases(meta_train), ]
for (env_fill in meta_tofill$env){
  city <- meta_tofill[meta_tofill$env==env_fill, ]$city
  meta_train[meta_train$env==env_fill, c('latitude','longitude')] <- city_means[city_means$city==city, c('latitude','longitude')]
}

# Drop year column if present and join
meta_train <- meta_train %>% select(-year)
pheno_meta_train <- merge(pheno_train, meta_train, by = "env", all.x = TRUE)

# Planting/harvest interval checks and some env renaming based on previous G2F Publications
ENV <- unique(pheno_train$env)
summary_date <- data.frame(env=ENV, interval_plant=NA, interval_harvest=NA)
for (i in seq_along(ENV)){
  data_env <- pheno_meta_train %>% filter(env == ENV[i])
  summary_date[summary_date$env==ENV[i], 'interval_plant']   <- as.numeric(max(data_env$date_planted, na.rm = TRUE) - min(data_env$date_planted, na.rm = TRUE))
  summary_date[summary_date$env==ENV[i], 'interval_harvest'] <- as.numeric(max(data_env$date_harvested, na.rm = TRUE) - min(data_env$date_harvested, na.rm = TRUE))
}
problematic_env <- summary_date %>% filter(interval_plant > 10 | interval_harvest > 10)

# Some manual environment splits used in original
pheno_meta_train[pheno_meta_train$env=="SCH1_2021" & pheno_meta_train$date_planted==mdy('05-02-2021'), 'env'] <- "SCH1L_2021"
pheno_meta_train[pheno_meta_train$env=="NEH2_2019" & pheno_meta_train$date_planted==mdy('06-08-2019'), 'env'] <- "NEH2L_2019"
pheno_meta_train[pheno_meta_train$env=="MNH1_2022" & pheno_meta_train$date_planted==mdy('05-24-2022'), 'env'] <- "MNH1L_2022"
pheno_meta_train[pheno_meta_train$env=="IAH4_2023" & pheno_meta_train$date_planted==mdy('05-17-2023'), 'env'] <- "IAH4L_2023"
pheno_meta_train[pheno_meta_train$env=="NYH2_2016" & pheno_meta_train$date_planted==mdy('12-08-2016'), 'env'] <- "NYH2L_2016"

# Exclude specific problematic harvest plot from original
pheno_meta_train <- pheno_meta_train[ !(pheno_meta_train$env=="TXH3_2021" & pheno_meta_train$date_harvested==mdy('08-13-2021')), ]

# Compute per-environment genotype means (pheno_means) and save
pheno_means <- pheno_meta_train %>%
  group_by(env, genotype) %>%
  summarise(mean_yield = mean(Yield_Mg_ha, na.rm = TRUE), n = n(), .groups = "drop")

write.csv(pheno_means, "1_Intermediate_processed_data/pheno_means.csv", quote = FALSE, row.names = FALSE)
message('Wrote 1_Intermediate_processed_data/pheno_means.csv')


dt <- pheno_meta_train

# Manually manipulate the replicate information of TXH1-Early_2018 to avoid issues when fitting the model
dt[dt$env == 'TXH1-Early_2018', 'replicate'] <- dt[dt$env == 'TXH1-Early_2018', 'block']

dt$col_f       <- factor(dt$col)
dt$row_f       <- factor(dt$row)
dt$replicate   <- factor(dt$replicate)
dt$block       <- factor(dt$block)
dt$no_plants_f <- cut(dt$no_plants, breaks = seq(0, 130, 5))

#Calculate BLUEs 
blues <- summa <- dt_out  <- tibble()

for (this_env in unique(dt$env)){
  
  message("\nStarting ", this_env)
  
  sub_dt <- filter(dt, env == this_env) %>% droplevels()
  
  ncols <- n_distinct(sub_dt$col)
  nrows <- n_distinct(sub_dt$row)
  
  # If there are no replicated genotypes
  if (! any(duplicated(sub_dt$genotype))){
    
    warning("Skipping ", this_env, " as none of the genotypes is replicated", immediate. = TRUE)
    summa <-
      tibble(env = this_env,
             genotypes = n_distinct(sub_dt$genotype),
             replicates = 0,
             no_plant_f = nlevels(sub_dt$no_plants_f),
             outliers = 0,
             h2 = 0,
             CV = 0,
             R2 = 0) %>% 
      add_row(summa)
    rm(sub_dt, ncols, nrows)
    
  } else if (ncols < 3 | nrows < 3 | 
             # If there's any row-col combination duplicated
             any( duplicated(sub_dt[,c('row','col')] %>% drop_na()) ) |
             # These environments don't run on SpATS when the genotype is fixed, maybe because too few genotypes are replicated
             this_env %in% c('NEH2_2019')){
    
    warning("Environment ", this_env, " doesn't have enough spatial info, running RCBD/lattice", immediate. = TRUE)
    
    nreps <- nlevels(sub_dt$replicate)
    nbloc <- nlevels(sub_dt$block)
    
    eq <- paste("Yield_Mg_ha ~", ifelse(nbloc > nreps, "(1|replicate/block)", "(1|replicate)"))
    
    if (nlevels(sub_dt$no_plants_f) > 1 & 
        sum(is.na(sub_dt$no_plants_f)) / nrow(sub_dt) < 1/3) eq <- paste(eq, "+ (1|no_plants_f)")
    
    fit_lme4_F <- lmerTest::lmer(as.formula(paste(eq, "+ genotype")), data = sub_dt)
    fit_lme4_R <- lmerTest::lmer(as.formula(paste(eq, "+ (1|genotype)")), data = sub_dt)
    
    sub_dt <-
      res_data_lme4(fit_lme4_F) %>% 
      select(Yield_Mg_ha, replicate, genotype, Classify) %>% 
      left_join(x = sub_dt, y = ., by = c('Yield_Mg_ha', 'replicate', 'genotype'))
    
    # Fit the models once again, this time removing outliers
    if (sum(sub_dt$Classify == 'Outlier', na.rm = T) > 0){
      
      fit_lme4_F <- lmerTest::lmer(as.formula(paste(eq, "+ genotype")), 
                                   data = filter(sub_dt, Classify != "Outlier"))
      fit_lme4_R <- lmerTest::lmer(as.formula(paste(eq, "+ (1|genotype)")), 
                                   data = filter(sub_dt, Classify != "Outlier"))
    }
    
    summa <-
      tibble(env = this_env,
             genotypes = n_distinct(sub_dt$genotype),
             replicates = nlevels(sub_dt$replicate),
             no_plant_f = nlevels(sub_dt$no_plants_f),
             outliers = sum(sub_dt$Classify == 'Outlier', na.rm = T),
             h2 = h.cullis(fit_lme4_R, "genotype"),
             CV = 100 * sqrt(mean(resid(fit_lme4_F)^2)) / mean(model.response(model.frame(fit_lme4_F))),
             R2 = 1 - var(resid(fit_lme4_F)) / var(model.response(model.frame(fit_lme4_F)))) %>% 
      add_row(summa)
    
    blues <- 
      as.data.frame(emmeans::emmeans(fit_lme4_F, "genotype")) %>% 
      mutate(env = this_env) %>% 
      select(env, genotype, 'BLUE' = 'emmean', SE) %>% 
      add_row(blues)
    
    dt_out <- as_tibble(sub_dt) %>% select(-(col_f:no_plants_f)) %>% add_row(dt_out)
    
    
    rm(sub_dt, ncols, nrows, nreps, nbloc, fit_lme4_F, fit_lme4_R)
    next
    
  } else {
    
    fx  <- NULL
    rnd <- as.formula("~ row_f + col_f")
    
    if (nlevels(sub_dt$replicate) > 1)   fx  <- as.formula("~ replicate")
    if (nlevels(sub_dt$no_plants_f) > 1 & 
        sum(is.na(sub_dt$no_plants_f)) / nrow(sub_dt) < 1/3) rnd <- as.formula("~ row_f + col_f + no_plants_f")
    
    message("Fitting SpATS model with genotype as random")
    fit_spats_R <- SpATS(
      response = 'Yield_Mg_ha', 
      genotype = 'genotype', 
      genotype.as.random = TRUE, 
      fixed = fx, 
      spatial = ~ PSANOVA(col, row, nseg = c(ncols,nrows)),
      random = rnd,
      data = sub_dt,
      control = list(tolerance = 1e-03, monitoring = 1)
    )
    
    message("Fitting SpATS model with genotype as fixed")
    fit_spats_F <- SpATS(
      response = 'Yield_Mg_ha', 
      genotype = 'genotype', 
      genotype.as.random = FALSE, 
      fixed = fx, 
      spatial = ~ PSANOVA(col, row, nseg = c(ncols,nrows)),
      random = rnd,
      data = sub_dt,
      control = list(tolerance = 1e-03, monitoring = 1)
    )
    
    sub_dt <-
      res_data(fit_spats_F) %>% 
      select(-c(Index, Residuals, l, u, fit)) %>% 
      left_join(x = sub_dt, y = ., by = c('Yield_Mg_ha' = 'response', 'genotype' = 'gen', 'col', 'row'))
    
    # Fit the models once again, this time removing outliers
    if (sum(sub_dt$Classify == 'Outlier', na.rm = T) > 0){
      
      fit_spats_R <- SpATS(
        response = 'Yield_Mg_ha', 
        genotype = 'genotype', 
        genotype.as.random = TRUE, 
        fixed = fx, 
        spatial = ~ PSANOVA(col, row, nseg = c(ncols,nrows)),
        random = rnd,
        data = filter(sub_dt, Classify != "Outlier"),
        control = list(tolerance = 1e-03, monitoring = 1)
      )
      
      fit_spats_F <- SpATS(
        response = 'Yield_Mg_ha', 
        genotype = 'genotype', 
        genotype.as.random = FALSE, 
        fixed = fx, 
        spatial = ~ PSANOVA(col, row, nseg = c(ncols,nrows)),
        random = rnd,
        data = filter(sub_dt, Classify != "Outlier"),
        control = list(tolerance = 1e-03, monitoring = 1)
      )
    }
    
    summa <-
      tibble(env = this_env,
             genotypes = n_distinct(sub_dt$genotype),
             replicates = nlevels(sub_dt$replicate),
             no_plant_f = nlevels(sub_dt$no_plants_f),
             outliers = sum(sub_dt$Classify == 'Outlier', na.rm = T),
             h2 = getHeritability(fit_spats_R),
             CV = CV.spats(fit_spats_F),
             R2 = R.square(fit_spats_F)) %>% 
      add_row(summa)
    
    blues <-
      predict(fit_spats_F, which = "genotype") %>% 
      mutate(env = this_env) %>% 
      select(env, genotype, 'BLUE' = 'predicted.values', 'SE' = 'standard.errors') %>% 
      add_row(blues)
    
    dt_out <- as_tibble(sub_dt) %>% select(-(col_f:no_plants_f)) %>% add_row(dt_out)
    
    rm(sub_dt, ncols, nrows, fx, rnd, fit_spats_R, fit_spats_F)
  }
  
  
}

message("Saving output files")

write.csv(x = dt_out, file = "1_Intermediate_processed_data/pheno_her_filt/PHENO_META_TRAIN_flagged.csv", quote = F, row.names = F)
write.csv(x = blues, file = "1_Intermediate_processed_data/pheno_her_filt/PHENO_META_TRAIN_BLUEs.csv", quote = F, row.names = F)
write.csv(x = summa, file = "1_Intermediate_processed_data/pheno_her_filt/PHENO_META_TRAIN_summary.csv", quote = F, row.names = F)

## Compute genotype BLUPs for Yield across environments
message('Computing genotype BLUPs for Yield (one value per genotype)')
# Fit a simple mixed model with genotype and env as random effects
fit_blup <- lmerTest::lmer(Yield_Mg_ha ~ (1|genotype) + (1|env), data = pheno_meta_train)
gen_blups <- as.data.frame(lme4::ranef(fit_blup)$genotype)
gen_blups$genotype <- rownames(gen_blups)
colnames(gen_blups)[1] <- 'BLUP'
gen_blups <- gen_blups %>% select(genotype, BLUP)
write.csv(gen_blups, file = "1_Intermediate_processed_data/PHENO_GENO_BLUPS_Yield.csv", row.names = FALSE, quote = FALSE)
message('Wrote 1_Intermediate_processed_data/PHENO_GENO_BLUPS_Yield.csv')

# Process test metadata similarly 
meta_test_path <- "0_Input/Testing_data/2_Testing_Meta_Data_2024.csv"
meta_test <- read.csv(meta_test_path, stringsAsFactors = FALSE)
meta_test$Irrigated <- gsub("^yes$", "irrigated", meta_test$Irrigated, ignore.case = TRUE)
meta_test$irrigated_general <- apply(meta_test, 1, function(row) any(grepl("irrigat", row, ignore.case = TRUE)))
meta_test <- meta_test[, intersect(names(meta_test), meta_tokeep)]
colnames(meta_test) <- intersect(c("year", "env", "irrigated", "city", "lat1", "lon1", "lat2", "lon2", "lat3", "lon3", "lat4", "lon4"), names(meta_test))
meta_test <- meta_test %>% mutate(latitude = rowMeans(select(., starts_with('lat')), na.rm = TRUE), longitude = rowMeans(select(., starts_with('lon')), na.rm = TRUE)) %>% select(-matches('^lat[0-9]+$'), -matches('^lon[0-9]+$'))
# Manual fixes from original
meta_test[meta_test$env=="ONH3_2024", c('latitude','longitude')] <- c(45.38248,-75.71412)
meta_test[meta_test$env=="TXH4_2024", c('city','latitude','longitude')] <- c('Lubbock',33.57446,-101.75364)
write.csv(meta_test, "1_Intermediate_processed_data/META_TEST_CLEAN.CSV", quote = FALSE, row.names = FALSE)
message('Wrote 1_Intermediate_processed_data/META_TEST_CLEAN.CSV')

## Env summary - compute from pheno_meta_train and save
message('Computing environment summary and writing 1_Intermediate_processed_data/env_summary.csv')
env_sum <- pheno_meta_train %>%
  group_by(env) %>%
  summarise(
    year = first(year),
    city = first(city),
    irrigated = first(irrigated),
    latitude = mean(latitude, na.rm = TRUE),
    longitude = mean(longitude, na.rm = TRUE),
    date_planted = mean(date_planted, na.rm = TRUE),
    date_harvested = mean(date_harvested, na.rm = TRUE),
    trait_mean = mean(Yield_Mg_ha, na.rm = TRUE),
    trait_sd = sd(Yield_Mg_ha, na.rm = TRUE),
    .groups = "drop"
  )

write.csv(env_sum, "1_Intermediate_processed_data/env_summary.csv", row.names = FALSE, quote = FALSE)
message('Wrote 1_Intermediate_processed_data/env_summary.csv')
