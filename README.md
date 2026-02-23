"""
# Voice-Based Stress Detection (MFCC + ML)

## Overview
An end-to-end machine learning pipeline that detects psychological stress from speech audio 
using MFCC and time-series acoustic features. Built and evaluated on the RAVDESS dataset 
with a fully reproducible Google Colab implementation.

## What It Does
- Extracts 60 acoustic features (MFCCs, delta MFCCs, pitch, RMS, ZCR, spectral centroid)
- Applies preprocessing (pre-emphasis, STFT, normalization)
- Trains and evaluates SVM, KNN, and Random Forest classifiers
- Achieves ~93% F1-score using Random Forest on held-out test data
- Generates visual diagnostics (waveforms, spectrograms, MFCC heatmaps, confusion matrices)

## Tech Stack
Python • Librosa • Scikit-learn • Matplotlib • Seaborn • Google Colab

## Impact
- Enables non-invasive stress monitoring via microphone
- Eliminates need for physiological sensors (ECG/GSR)
- Suitable for healthcare screening, call centres, and wellness apps

## Key Result
Random Forest outperformed SVM and KNN, with top discriminative features:
Pitch Std, MFCC-1 Mean, RMS Energy Std, Spectral Centroid Mean.

---
Built as part of an AI & ML academic research initiative.
"""
