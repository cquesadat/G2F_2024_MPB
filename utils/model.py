"""
utils/model.py

Purpose: define the neural network architecture used by training scripts.
Function: `model_custom(time_steps, n_weather, n_snp, n_soil)` returns a Keras
          Model that accepts weather (time_steps x n_weather), SNP (n_snp,) and
          soil (n_soil,) inputs and outputs a single regression prediction.
"""

from keras.layers import Concatenate, Input, LSTM, Dense, Bidirectional, GlobalAveragePooling1D, Attention
from keras.models import Model

def model_custom(time_steps, n_weather, n_snp, n_soil):

    weather_input = Input(shape = (time_steps, n_weather), name = "wth_input")   
    snp_input = Input(shape = (n_snp, ), name = "snp_input")
    soil_input = Input(shape = (n_soil,), name = "soil_input")
    
    # Weather Stream
    l_wth= Bidirectional(LSTM(256, return_sequences=True), name = "wth_bidi_1")(weather_input)
    l_wth= Bidirectional(LSTM(128, return_sequences=True), name = "wth_bidi_2")(l_wth)
    # Attention
    attention_output = Attention()([l_wth,l_wth])
    pooled_attention = GlobalAveragePooling1D()(attention_output)
    
    # SNP Stream
    l_snp = Dense(512, activation = "relu", name = "snp_dense_1")(snp_input)
    l_snp = Dense(512, activation = "relu", name = "snp_dense_2")(l_snp)
    l_snp = Dense(128, activation = "relu", name = "snp_dense_3")(l_snp)  

    # Soil stream
    l_soil = Dense(128, activation = "relu", name = "soil_dense_1")(soil_input)
    l_soil = Dense(128, activation = "relu", name = "soil_dense_2")(l_soil)

    # Concatenate the three streams
    l_all = Concatenate(axis=-1, name = "concat")([pooled_attention, l_snp, l_soil])
    l_all = Dense(128, activation = "relu", name = "all_1") (l_all)   
    l_all = Dense(64, activation = "relu", name = "all_2") (l_all) 
    l_all = Dense(32, activation = "relu", name = "all_3") (l_all) 
    l_all = Dense(16, activation = "relu", name = "all_4") (l_all) 
    
    # Output regression layer sigmoid 0-1 
    yhat = Dense (1, activation = "sigmoid", name = "output")(l_all)   
        
    pred_model = Model([weather_input, snp_input, soil_input], yhat)  
        
    return pred_model
