import numpy as np

#

def fm_demodulate(signal, fs, kf):
    phase_diff = np.angle(
            signal[1:] * np.conj(signal[:-1])
    )
    
    return fs * phase_diff / (2 * np.pi * kf)
