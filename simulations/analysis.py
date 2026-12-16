import numpy as np


def power_spectrum(samples, fs):

    N = len(samples)

    spectrum = np.fft.fftshift(
        np.fft.fft(samples)
    )

    frequencies = np.fft.fftshift(
        np.fft.fftfreq(N, d=1/fs)
    )

    power = np.abs(spectrum / N) ** 2

    return frequencies, power


def occupied_bandwidth(
    frequencies,
    power,
    fraction=0.98
):

    cumulative = np.cumsum(power)

    cumulative /= cumulative[-1]

    lower_limit = (1 - fraction) / 2

    upper_limit = 1 - lower_limit

    lower = np.searchsorted(
        cumulative,
        lower_limit
    )

    upper = np.searchsorted(
        cumulative,
        upper_limit
    )

    return frequencies[upper] - frequencies[lower]


def calculate_snr(
    original,
    recovered,
    fs,
    trim=0.05
):
    """
    Reference signal to reconstruction error ratio.

    Includes residual distortion and filtering error.
    """

    N = min(len(original), len(recovered))

    original = original[:N]
    recovered = recovered[:N]

    skip = int(trim * fs)

    if skip > 0:

        if N <= 2 * skip:
            raise ValueError("Signal too short.")

        original = original[skip:-skip]
        recovered = recovered[skip:-skip]

    error = original - recovered

    signal_power = np.mean(original ** 2)

    error_power = np.mean(error ** 2)

    if error_power == 0:
        return np.inf

    return 10 * np.log10(
        signal_power / error_power
    )


def mean_squared_error(original, recovered):

    return np.mean(
        (original - recovered) ** 2
    )


def carson_bandwidth(deviation, fm):

    return 2 * (deviation + fm)


def theoretical_fm_snr(
    cnr_db,
    deviation,
    message_bandwidth,
    channel_bandwidth
):
    """
    High-CNR FM discriminator approximation
    for a full-amplitude sinusoidal message
    without emphasis.
    """

    gain = (
        1.5
        * (deviation / message_bandwidth) ** 2
        * channel_bandwidth
        / message_bandwidth
    )

    return cnr_db + 10 * np.log10(gain)