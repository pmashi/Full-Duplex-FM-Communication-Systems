import numpy as np

import config as cfg


def free_space_path_loss(fc, distance):
    """
    Calculate free-space path loss in dB.
    """

    return 20 * np.log10(
        4 * np.pi * distance * fc / cfg.C
    )


def received_power(fc, distance):
    """
    Calculate received power in dBm.
    """

    path_loss = free_space_path_loss(
        fc,
        distance
    )

    power = (
        cfg.TX_POWER_DBM
        + cfg.TX_GAIN_DBI
        + cfg.RX_GAIN_DBI
        - cfg.TX_LOSS_DB
        - cfg.RX_LOSS_DB
        - path_loss
        - cfg.ENVIRONMENTAL_LOSS_DB
    )

    return power


def thermal_noise(bandwidth):
    """
    Calculate thermal noise power in dBm.
    """

    noise_watts = (
        cfg.K_B
        * cfg.TEMPERATURE
        * bandwidth
    )

    return 10 * np.log10(noise_watts / 1e-3)


def receiver_noise(bandwidth):
    """
    Include the receiver noise figure.
    """

    return (
        thermal_noise(bandwidth)
        + cfg.NOISE_FIGURE_DB
    )


def calculate_cnr(fc, distance):
    """
    Calculate CNR within the receiver bandwidth.
    """

    pr = received_power(fc, distance)

    pn = receiver_noise(cfg.CHANNEL_BW)

    return pr - pn


def transmitter_leakage():
    """
    Estimate local transmitter leakage
    at the receiver input in dBm.
    """

    return (
        cfg.TX_POWER_DBM
        - cfg.TX_LOSS_DB
        - cfg.ANTENNA_ISOLATION_DB
        - cfg.RX_LOSS_DB
    )


def maximum_frequency_offset(fc):
    """
    Calculate worst-case frequency error
    between independent oscillators.
    """

    return (
        fc
        * 2
        * cfg.OSCILLATOR_PPM
        * 1e-6
    )


def apply_frequency_phase_offset(
    samples,
    fs,
    frequency_offset=0,
    phase_offset=0
):
    """
    Introduce frequency and phase errors.

    frequency_offset: Hz
    phase_offset: radians
    """

    t = np.arange(len(samples)) / fs

    phase = (
        2 * np.pi * frequency_offset * t
        + phase_offset
    )

    return samples * np.exp(1j * phase)


def add_awgn(samples, cnr_db, fs, bandwidth, rng):
    """
    Add complex Gaussian noise.

    CNR is specified over the receiver's
    channel bandwidth, not the complete
    digital sampling bandwidth.
    """

    signal_power = np.mean(np.abs(samples) ** 2)

    cnr_linear = 10 ** (cnr_db / 10)

    noise_power = (
        signal_power
        / cnr_linear
        * fs
        / bandwidth
    )

    sigma = np.sqrt(noise_power / 2)

    noise = sigma * (
        rng.normal(size=len(samples))
        + 1j * rng.normal(size=len(samples))
    )

    return samples + noise


def simulate_channel(
    samples,
    fc,
    distance,
    rng,
    frequency_offset=0,
    phase_offset=0,
    noise_rise_db=0
):
    """
    Simulate a normalized complex baseband channel.

    Propagation losses determine the received
    carrier-to-noise ratio.
    """

    cnr = calculate_cnr(fc, distance)

    samples = apply_frequency_phase_offset(
        samples,
        cfg.FS_IQ,
        frequency_offset,
        phase_offset
    )

    received = add_awgn(
        samples,
        cnr - noise_rise_db,
        cfg.FS_IQ,
        cfg.CHANNEL_BW,
        rng
    )

    return received


def print_link_budget():

    for fc in [cfg.FC_A, cfg.FC_B]:

        print(f"\nCarrier: {fc / 1e6:.0f} MHz")

        print(
            "Path loss:",
            f"{free_space_path_loss(fc, cfg.DISTANCE):.2f} dB"
        )

        print(
            "Received power:",
            f"{received_power(fc, cfg.DISTANCE):.2f} dBm"
        )

        print(
            "Noise floor:",
            f"{receiver_noise(cfg.CHANNEL_BW):.2f} dBm"
        )

        print(
            "CNR:",
            f"{calculate_cnr(fc, cfg.DISTANCE):.2f} dB"
        )

        print(
            "Maximum offset:",
            f"{maximum_frequency_offset(fc):.0f} Hz"
        )

    print(
        "\nLocal transmitter leakage:",
        f"{transmitter_leakage():.2f} dBm"
    )


if __name__ == "__main__":
    print_link_budget()