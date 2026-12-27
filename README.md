# Environmental Sound Classification with 1-D CNN (ESC-50)

Deep learning pipeline for classifying environmental sounds from log-mel spectrograms using a 1-D convolutional neural network (SoundNet), including systematic hyperparameter exploration.

## Features

- Log-mel spectrogram feature extraction (`librosa`, 64 mel bands, 1024 FFT, 512 hop)
- 1-D CNN architecture: Conv1d → BatchNorm1d → ReLU → MaxPool1d blocks + temporal average pooling + dropout + linear classifier (50 classes)
- Training and evaluation loops in PyTorch
- Hyperparameter sweeps: learning rate, batch size, network depth/channels, kernel size, dropout, epochs
- Final trained model saved as `best_model.pth`

## Dataset

**ESC-50** — 2,000 environmental sound clips (5 seconds each, 50 classes, 40 clips/class), 22,050 Hz.
- Kaggle mirror: [ESC-50 Master](https://www.kaggle.com/datasets/anjanjoy/esc-50-master)
- Official source: [karolpiczak/ESC-50](https://github.com/karolpiczak/ESC-50)
- Dataset (~650 MB) is **not** stored in this repository; it downloads automatically at runtime into `dataset/`.

## Files

- `Main.ipynb` — main implementation and hyperparameter exploration
- `best_model.pth` — trained model weights

## Run

```bash
pip install -r requirements.txt
jupyter notebook Main.ipynb