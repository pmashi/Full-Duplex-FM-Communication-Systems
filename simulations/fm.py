import numpy as np
from scipy import signal


def fm_modulate(message, fs, deviation):
    """
    Generate a complex baseband FM signal.
    """

    phase = (
        2 * np.pi * deviation / fs
    ) * np.cumsum(message)

    return np.exp(1j * phase)


def fm_demodulate(samples, fs, deviation):
    """
    Recover the message using differential
    phase detection.
    """

    phase_diff = np.angle(
        samples[1:] * np.conj(samples[:-1])
    )

    recovered = (
        fs / (2 * np.pi * deviation)
    ) * phase_diff

    return recovered


def lowpass_filter(samples, fs, cutoff, taps=801):
    """
    FIR low-pass filter with offline delay compensation.
    """

    coefficients = signal.firwin(
        taps,
        cutoff,
        fs=fs
    )

    return signal.fftconvolve(
        samples,
        coefficients,
        mode="same"
    )


def channel_filter(samples, fs, bandwidth):
    """
    Select the desired complex baseband channel.
    """

    return lowpass_filter(
        samples,
        fs,
        bandwidth / 2
    )


def estimate_frequency_offset(samples, fs):
    """
    Estimate carrier frequency offset using
    average phase rotation over 80 ms.
    """

    N = min(len(samples), int(0.08 * fs))

    acquisition = lowpass_filter(
        samples[:N],
        fs,
        20_000
    )

    correlation = np.vdot(
        acquisition[:-1],
        acquisition[1:]
    )

    offset = np.angle(correlation) * fs / (2 * np.pi)

    return offset


def correct_frequency_offset(samples, fs, offset):
    """
    Remove estimated carrier frequency offset.
    """

    t = np.arange(len(samples)) / fs

    correction = np.exp(
        -1j * 2 * np.pi * offset * t
    )

    return samples * correction


def receiver(samples, fs, deviation, bandwidth,
             correct_offset=True):
    """
    Frequency correction, channel filtering,
    and FM demodulation.
    """

    estimated_offset = 0.0

    if correct_offset:

        estimated_offset = estimate_frequency_offset(
            samples,
            fs
        )

        samples = correct_frequency_offset(
            samples,
            fs,
            estimated_offset
        )

    filtered = channel_filter(
        samples,
        fs,
        bandwidth
    )

    recovered = fm_demodulate(
        filtered,
        fs,
        deviation
    )

    # Restore original signal length
    recovered = np.insert(recovered, 0, 0.0)

    return recovered, estimated_offset