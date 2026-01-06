#!/usr/bin/env Rscript

# 02_Weather_and_Soil_Processing.R
# Purpose: retrieve daily weather (NASAPower) and extract soil profiles (ISRIC)
#          then preprocess and save them in the intermediate folder for the
#          numpy assembler.
# Inputs: 1_Intermediate_processed_data/env_summary.csv (required),
#         1_Intermediate_processed_data/META_TEST_CLEAN.CSV (optional for test)
# Outputs: 1_Intermediate_processed_data/weather/raw/*,
#          1_Intermediate_processed_data/weather/train/filtered_imputed/*,
#          1_Intermediate_processed_data/weather/test/filtered_imputed/*,
#          1_Intermediate_processed_data/soil/soil_train.csv (and soil_test.csv if test present)


rm(list = ls())
library(tidyverse)
library(nasapower)
library(lubridate)
library(forecast)
library(zoo)
library(imputeTS)
library(apsimx)

dir.create("1_Intermediate_processed_data/weather/raw/train", recursive = TRUE, showWarnings = FALSE)
dir.create("1_Intermediate_processed_data/weather/raw/test", recursive = TRUE, showWarnings = FALSE)
dir.create("1_Intermediate_processed_data/weather/train/filtered_imputed", recursive = TRUE, showWarnings = FALSE)
dir.create("1_Intermediate_processed_data/weather/test/filtered_imputed", recursive = TRUE, showWarnings = FALSE)
dir.create("1_Intermediate_processed_data/soil", recursive = TRUE, showWarnings = FALSE)

message('Reading environment summary')
info <- read.csv("1_Intermediate_processed_data/env_summary.csv", stringsAsFactors = FALSE)

## --- Weather retrieval (train)
message('Retrieving weather for training environments via NASAPower')
pars <- c("ALLSKY_SFC_PAR_TOT", "T2MWET", "QV2M", "RH2M", "T2M_MAX",
          "ALLSKY_SFC_SW_DWN", "PS", "GWETPROF", "T2MDEW", "GWETTOP",
          "WS2M", "T2M_MIN", "T2M", "GWETROOT", "PRECTOTCORR", "ALLSKY_SFC_SW_DNI")

for (i in seq_len(nrow(info))) {
  env <- info$env[i]
  year <- info$year[i]
  lonlat <- c(round(info$longitude[i], 4), round(info$latitude[i], 4))
  date_start <- as.Date(paste0(year, "-01-01"))
  date_end   <- date_start + 300

  message('Fetching ', env, ' ', year)
  dv <- get_power(community = "AG",
                  lonlat = lonlat,
                  dates = c(date_start, date_end),
                  temporal_api = "daily",
                  pars = pars)

  write.csv(dv, file = file.path("1_Intermediate_processed_data", "weather", "raw", "train", paste0(env, ".csv")), row.names = FALSE, quote = FALSE)
}

## --- Weather retrieval (test)
if (file.exists("1_Intermediate_processed_data/META_TEST_CLEAN.CSV")){
  message('Retrieving weather for test environments')
  info_test <- read.csv("1_Intermediate_processed_data/META_TEST_CLEAN.CSV", stringsAsFactors = FALSE)
  for (i in seq_len(nrow(info_test))) {
    env <- info_test$env[i]
    year <- info_test$year[i]
    lonlat <- c(round(info_test$longitude[i], 4), round(info_test$latitude[i], 4))
    date_start <- as.Date(paste0(year, "-01-01"))
    date_end   <- date_start + 300

    dv <- get_power(community = "AG",
                    lonlat = lonlat,
                    dates = c(date_start, date_end),
                    temporal_api = "daily",
                    pars = pars)

    write.csv(dv, file = file.path("1_Intermediate_processed_data", "weather", "raw", "test", paste0(env, ".csv")), row.names = FALSE, quote = FALSE)
  }
}

## --- Imputation helpers
impute_variable <- function(dv, var_name, method) {
  if (! var_name %in% colnames(dv)) return(dv)
  if (method == "linear") {
    dv[[var_name]] <- zoo::na.approx(dv[[var_name]])
  } else if (method == "loess") {
    dv[[var_name]] <- imputeTS::na_seadec(dv[[var_name]], algorithm = "interpolation")
  } else if (method == "arima") {
    fit <- try(auto.arima(dv[[var_name]], seasonal = TRUE), silent = TRUE)
    if (! inherits(fit, "try-error")){
      imputed <- forecast::forecast(fit, h = sum(is.na(dv[[var_name]])))$mean
      dv[[var_name]][is.na(dv[[var_name]])] <- imputed
    }
  } else if (method == "zero") {
    dv[[var_name]][is.na(dv[[var_name]])] <- 0
  }
  return(dv)
}

# Columns to remove 
to_remove <- c("ALLSKY_SFC_PAR_TOT", "GWETPROF", "GWETTOP", "GWETROOT", "ALLSKY_SFC_SW_DNI")

## --- Process test weather
message('Processing test weather: impute and save filtered_imputed')
if (dir.exists("1_Intermediate_processed_data/weather/raw/test")){
  test_files <- list.files("1_Intermediate_processed_data/weather/raw/test", pattern = "\\.csv$", full.names = TRUE)
  for (f in test_files){
    dv <- read.csv(f)
    dv <- dv[, !(colnames(dv) %in% to_remove)]

    dv <- impute_variable(dv, "T2MWET", "linear")
    dv <- impute_variable(dv, "QV2M", "loess")
    dv <- impute_variable(dv, "RH2M", "loess")
    dv <- impute_variable(dv, "T2M_MAX", "linear")
    dv <- impute_variable(dv, "ALLSKY_SFC_SW_DWN", "loess")
    dv <- impute_variable(dv, "PS", "linear")
    dv <- impute_variable(dv, "T2MDEW", "linear")
    dv <- impute_variable(dv, "WS2M", "arima")
    dv <- impute_variable(dv, "T2M_MIN", "linear")
    dv <- impute_variable(dv, "T2M", "linear")
    dv <- impute_variable(dv, "PRECTOTCORR", "zero")

    if (ncol(dv) >= 18) dv_sub <- dv[, 7:18] else dv_sub <- dv

    out_name <- basename(f)
    write.csv(dv_sub, file = file.path("1_Intermediate_processed_data", "weather", "test", "filtered_imputed", out_name), row.names = FALSE, quote = FALSE)
  }
}

## --- Process train weather: remove columns and save filtered_imputed
message('Processing train weather: slice and save filtered_imputed')
if (dir.exists("1_Intermediate_processed_data/weather/raw/train")){
  train_files <- list.files("1_Intermediate_processed_data/weather/raw/train", pattern = "\\.csv$", full.names = TRUE)
  for (f in train_files){
    dv <- read.csv(f)
    dv <- dv[, !(colnames(dv) %in% to_remove)]
    if (ncol(dv) >= 18) dv_sub <- dv[, 7:18] else dv_sub <- dv
    out_name <- basename(f)
    write.csv(dv_sub, file = file.path("1_Intermediate_processed_data", "weather", "train", "filtered_imputed", out_name), row.names = FALSE, quote = FALSE)
  }
}

## --- Soil extraction (ISRIC via apsimx)
message('Retrieving soil profiles via ISRIC (apsimx::get_isric_soil_profile)')

# Prepare unique lat/lon list from env_summary
latlon_simplified <- info %>% select(latitude, longitude) %>% mutate(latitude = round(latitude, 3), longitude = round(longitude, 3)) %>% distinct()

all_soil_df <- NULL
for (j in seq_len(nrow(latlon_simplified))){
  site_coord <- c(latlon_simplified$longitude[j], latlon_simplified$latitude[j])
  message('Querying ISRIC for ', site_coord[2], ',', site_coord[1])
  soil <- get_isric_soil_profile(lonlat = site_coord)
  df_soil <- soil$soil
  df_soil$lat <- latlon_simplified$latitude[j]
  df_soil$lon <- latlon_simplified$longitude[j]
  df_soil_wide <- df_soil %>% pivot_wider(names_from = Depth, values_from = colnames(df_soil)[2:ncol(df_soil)])
  all_soil_df <- bind_rows(all_soil_df, df_soil_wide)
  Sys.sleep(15)
}

# Join soil to envs
info_simplified <- info %>% select(env, latitude, longitude) %>% rename(lat = latitude, lon = longitude) %>% mutate(lat = round(lat, 3), lon = round(lon, 3))
info_simp_soil <- left_join(info_simplified, all_soil_df, by = c("lat", "lon"))

# Fill a couple of known missing cases 
if ("NCH1_2019" %in% info_simp_soil$env & "NCH1_2018" %in% info_simp_soil$env){
  info_simp_soil[info_simp_soil$env == "NCH1_2019", ] <- info_simp_soil[info_simp_soil$env == "NCH1_2018", ]
}
if ("WIH1_2019" %in% info_simp_soil$env & "WIH1_2020" %in% info_simp_soil$env){
  info_simp_soil[info_simp_soil$env == "WIH1_2019", ] <- info_simp_soil[info_simp_soil$env == "WIH1_2020", ]
}

# Remove lat/lon helper cols and keep columns with >1 unique value
info_simp_soil <- info_simp_soil %>% select(-lat, -lon)
info_simp_soil_final <- info_simp_soil %>% select(which(sapply(., function(col) length(unique(col)) > 1))) %>% distinct()

write.csv(info_simp_soil_final, file = "1_Intermediate_processed_data/soil/soil_train.csv", row.names = FALSE, quote = FALSE)
message('Wrote 1_Intermediate_processed_data/soil/soil_train.csv')

## --- Soil for testing
if (file.exists("1_Intermediate_processed_data/META_TEST_CLEAN.CSV")){
  info_test <- read.csv("1_Intermediate_processed_data/META_TEST_CLEAN.CSV", stringsAsFactors = FALSE)
  latlon_test <- info_test %>% select(latitude, longitude) %>% mutate(latitude = round(latitude, 3), longitude = round(longitude, 3)) %>% distinct()
  all_soil_df_test <- NULL
  for (j in seq_len(nrow(latlon_test))){
    site_coord <- c(latlon_test$longitude[j], latlon_test$latitude[j])
    soil <- get_isric_soil_profile(lonlat = site_coord)
    df_soil <- soil$soil
    df_soil$lat <- latlon_test$latitude[j]
    df_soil$lon <- latlon_test$longitude[j]
    df_soil_wide <- df_soil %>% pivot_wider(names_from = Depth, values_from = colnames(df_soil)[2:ncol(df_soil)])
    all_soil_df_test <- bind_rows(all_soil_df_test, df_soil_wide)
    Sys.sleep(15)
  }

  info_simplified_test <- info_test %>% select(env, latitude, longitude) %>% rename(lat = latitude, lon = longitude) %>% mutate(lat = round(lat, 3), lon = round(lon, 3))
  info_simp_soil_test <- left_join(info_simplified_test, all_soil_df_test, by = c("lat", "lon"))
  info_simp_soil_test <- info_simp_soil_test %>% select(-lat, -lon)
  info_simp_soil_test_final <- info_simp_soil_test %>% select(which(sapply(., function(col) length(unique(col)) > 1))) %>% distinct()
  write.csv(info_simp_soil_test_final, file = "1_Intermediate_processed_data/soil/soil_test.csv", row.names = FALSE, quote = FALSE)
  message('Wrote 1_Intermediate_processed_data/soil/soil_test.csv')
}

message('02_Weather_and_Soil_Processing: done. Files saved under 1_Intermediate_processed_data/*')
