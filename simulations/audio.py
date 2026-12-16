import numpy as np
import soundfile as sf

from scipy import signal
from math import gcd

import config as cfg


def normalize(samples):
    """
    Normalize peak amplitude to one.
    """

    peak = np.max(np.abs(samples))

    if peak == 0:
        raise ValueError("Input signal is silent.")

    return samples / peak


def resample_audio(samples, old_fs, new_fs):

    divisor = gcd(int(old_fs), int(new_fs))

    return signal.resample_poly(
        samples,
        int(new_fs) // divisor,
        int(old_fs) // divisor
    )


def load_audio(filename):
    """
    Load a WAV file and convert it to mono.
    """

    samples, fs = sf.read(filename)

    if samples.ndim > 1:
        samples = np.mean(samples, axis=1)

    if fs != cfg.FS_AUDIO:

        samples = resample_audio(
            samples,
            fs,
            cfg.FS_AUDIO
        )

    if len(samples) < cfg.FS_AUDIO:
        raise ValueError(
            "Recording must be at least one second."
        )

    return normalize(samples)


def save_audio(filename, samples):

    samples = normalize(samples)

    sf.write(
        filename,
        samples * 0.95,
        cfg.FS_AUDIO,
        subtype="PCM_16"
    )


def audio_bandpass(samples, fs):
    """
    Retain speech frequencies from 300 to 3400 Hz.
    """

    sos = signal.butter(
        5,
        [cfg.AUDIO_LOW, cfg.AUDIO_HIGH],
        btype="bandpass",
        fs=fs,
        output="sos"
    )

    return signal.sosfiltfilt(sos, samples)


def pre_emphasis(samples, fs):
    """
    Discrete approximation of H(s) = 1 + tau*s.
    """

    k = cfg.EMPHASIS_TAU * fs

    return signal.lfilter(
        [1 + k, -k],
        [1],
        samples
    )


def de_emphasis(samples, fs):
    """
    Inverse of the digital pre-emphasis filter.
    """

    k = cfg.EMPHASIS_TAU * fs

    return signal.lfilter(
        [1],
        [1 + k, -k],
        samples
    )


def prepare_transmission(samples):
    """
    Model the audio transmitter processing chain.
    """

    filtered = audio_bandpass(
        samples,
        cfg.FS_AUDIO
    )

    emphasized = pre_emphasis(
        filtered,
        cfg.FS_AUDIO
    )

    interpolated = resample_audio(
        emphasized,
        cfg.FS_AUDIO,
        cfg.FS_IQ
    )

    scale = np.max(np.abs(interpolated))

    if scale == 0:
        raise ValueError("No usable audio signal.")

    # Peak scaling prevents excessive deviation
    message = interpolated / scale

    return message, filtered, scale


def recover_audio(samples, scale):
    """
    Model the audio receiver processing chain.
    """

    downsampled = resample_audio(
        samples,
        cfg.FS_IQ,
        cfg.FS_AUDIO
    )

    recovered = de_emphasis(
        downsampled * scale,
        cfg.FS_AUDIO
    )

    filtered = audio_bandpass(
        recovered,
        cfg.FS_AUDIO
    )

    return filtered