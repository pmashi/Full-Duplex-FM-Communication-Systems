import numpy as np
import matplotlib.pyplot as plt

import config as cfg

from fm import fm_modulate, receiver
from audio import audio_bandpass

from channel import (
    simulate_channel,
    maximum_frequency_offset
)

from analysis import calculate_snr


def run():

    print("\n--- Phase and Frequency Errors ---")

    fs = cfg.FS_IQ

    t = np.arange(
        int(fs * cfg.TEST_DURATION)
    ) / fs

    message = np.cos(
        2 * np.pi * cfg.TEST_FREQUENCY * t
    )

    modulated = fm_modulate(
        message,
        fs,
        cfg.FREQ_DEVIATION
    )

    phase_offsets = np.arange(-180, 181, 30)

    max_offset = maximum_frequency_offset(cfg.FC_B)

    frequency_offsets = np.linspace(
        -max_offset,
        max_offset,
        15
    )

    phase_snr = []

    for phase in phase_offsets:

        # Same random sequence for controlled comparisons
        rng = np.random.default_rng(cfg.RANDOM_SEED)

        received = simulate_channel(
            modulated,
            cfg.FC_B,
            cfg.DISTANCE,
            rng,
            phase_offset=np.deg2rad(phase)
        )

        recovered, _ = receiver(
            received,
            fs,
            cfg.FREQ_DEVIATION,
            cfg.CHANNEL_BW,
            correct_offset=False
        )

        recovered = audio_bandpass(
            recovered,
            fs
        )

        phase_snr.append(
            calculate_snr(message, recovered, fs)
        )

    uncorrected_snr = []
    corrected_snr = []
    residuals = []

    for offset in frequency_offsets:

        rng = np.random.default_rng(cfg.RANDOM_SEED)

        received = simulate_channel(
            modulated,
            cfg.FC_B,
            cfg.DISTANCE,
            rng,
            frequency_offset=offset
        )

        raw, _ = receiver(
            received,
            fs,
            cfg.FREQ_DEVIATION,
            cfg.CHANNEL_BW,
            correct_offset=False
        )

        corrected, estimate = receiver(
            received,
            fs,
            cfg.FREQ_DEVIATION,
            cfg.CHANNEL_BW,
            correct_offset=True
        )

        raw = audio_bandpass(raw, fs)

        corrected = audio_bandpass(
            corrected,
            fs
        )

        raw_snr = calculate_snr(
            message,
            raw,
            fs
        )

        fixed_snr = calculate_snr(
            message,
            corrected,
            fs
        )

        uncorrected_snr.append(raw_snr)
        corrected_snr.append(fixed_snr)

        residual = offset - estimate
        residuals.append(residual)

        print(
            f"Offset: {offset:8.2f} Hz | "
            f"Estimated: {estimate:8.2f} Hz | "
            f"Residual: {residual:8.2f} Hz"
        )

    fig, axes = plt.subplots(
        2, 1,
        figsize=(9, 8)
    )

    axes[0].plot(
        phase_offsets,
        phase_snr,
        "o-"
    )

    axes[0].set_title("Initial Phase Error Response")
    axes[0].set_xlabel("Phase Offset (degrees)")
    axes[0].set_ylabel("Output SNR (dB)")
    axes[0].set_ylim(0, max(phase_snr) + 5)

    axes[1].plot(
        frequency_offsets,
        uncorrected_snr,
        "o-",
        label="Without correction"
    )

    axes[1].plot(
        frequency_offsets,
        corrected_snr,
        "s--",
        label="With correction"
    )

    axes[1].set_title("Carrier Frequency Offset Response")
    axes[1].set_xlabel("Frequency Offset (Hz)")
    axes[1].set_ylabel("Output SNR (dB)")
    axes[1].legend()

    for ax in axes:
        ax.grid(alpha=0.3)

    plt.tight_layout()

    plt.savefig(
        cfg.FIGURES / "fm_errors.pdf",
        bbox_inches="tight"
    )

    plt.close(fig)

    np.savetxt(
        cfg.FIGURES / "frequency_errors.csv",
        np.column_stack([
            frequency_offsets,
            residuals,
            uncorrected_snr,
            corrected_snr
        ]),
        delimiter=",",
        header="Offset_Hz,Residual_Hz,Raw_SNR_dB,Corrected_SNR_dB",
        comments=""
    )


if __name__ == "__main__":
    run()