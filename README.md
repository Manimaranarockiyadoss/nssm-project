# Advanced Time Series Forecasting with Neural State-Space Models (NSSM)

This project demonstrates a Neural State-Space Model (NSSM) for forecasting multivariate time series.

## Files Included

- `create_dataset.py` → Generates synthetic dataset (600 time steps, 5 variables)
- `nssm_model.py` → Defines the NSSM using an LSTM transition model
- `train.py` → Trains the NSSM using sliding windows

## Steps to Run

1. Run `create_dataset.py`  
2. Run `train.py`

## Dataset Description

Variables:
- Energy (target)
- Temperature
- Humidity
- Events
- Load
