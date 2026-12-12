import numpy as np

def fm_modulate(message, fs, kf): 
    phase = 2 * np.pi * kf * np.cumsum(message) / fs
    return np.exp(1j * phase)

