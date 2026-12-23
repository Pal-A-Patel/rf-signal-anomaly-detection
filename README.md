# RF Signal Anomaly Detection

**Spotting problems in a radio signal automatically, using an LSTM autoencoder.**

This project captures live radio-frequency (RF) data from a spectrum analyzer, then trains a deep-learning model to learn what a "healthy" signal looks like and flag anything unusual.

## How it works

1. **Capture.** `bin_read.py` connects to the analyzer over TCP, sets up a frequency sweep and a time capture, and saves the raw data as binary files.
2. **Signal processing.** `gardner_loop.py` normalizes the signal, applies a Butterworth band-pass filter, and runs a Gardner loop to track the signal's timing.
3. **Anomaly detection.** `model2.py` trains an LSTM autoencoder (Keras) on signal power. The model learns to rebuild normal signals. When it can't rebuild a point well (high reconstruction error), that point is flagged as an anomaly. The script reports accuracy and precision against threshold-based labels.

## Run it

```
pip install numpy pandas scipy matplotlib scikit-learn keras tensorflow
python model2.py        # train the autoencoder and plot the detected anomalies
python gardner_loop.py  # filtering and timing-loop plots
```

`bin_read.py` needs the spectrum analyzer on the network to capture new data. Sample captures are included, so the other scripts run without it.

## Tools

Python · Keras/TensorFlow · scikit-learn · SciPy · pandas · Matplotlib

## Files

| File | What it does |
|---|---|
| `bin_read.py` | Captures frequency and time data from the analyzer over TCP |
| `file_read.py` | Reads saved captures |
| `gardner_loop.py` | Band-pass filter and Gardner timing loop |
| `model.py` to `model4.py` | Model experiments; `model2.py` is the LSTM autoencoder |
| `model.h5` | Saved trained model |
| `save.csv`, `new.csv` | Signal power data |
