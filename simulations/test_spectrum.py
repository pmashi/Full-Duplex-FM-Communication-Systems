import numpy as np
import matplotlib.pyplot as plt

import config as cfg

from fm import fm_modulate

from analysis import (
    power_spectrum,
    occupied_bandwidth,
    carson_bandwidth
)


def run():

    print("\n--- Frequency Spectrum ---")

    fs = cfg.FS_IQ

    t = np.arange(
        int(fs * 0.1)
    ) / fs

    frequencies_to_test = [1000, 3400]

    fig, axes = plt.subplots(
        2, 1,
        figsize=(10, 7),
        sharex=True
    )

    for ax, fm in zip(axes, frequencies_to_test):

        message = np.cos(2 * np.pi * fm * t)

        modulated = fm_modulate(
            message,
            fs,
            cfg.FREQ_DEVIATION
        )

        frequencies, power = power_spectrum(
            modulated,
            fs
        )

        power_db = 10 * np.log10(
            power / np.max(power) + 1e-15
        )

        bandwidth = occupied_bandwidth(
            frequencies,
            power
        )

        theoretical = carson_bandwidth(
            cfg.FREQ_DEVIATION,
            fm
        )

        print(f"\nMessage frequency: {fm} Hz")

        print(
            "Modulation index:",
            f"{cfg.FREQ_DEVIATION / fm:.2f}"
        )

        print(f"Carson bandwidth: {theoretical} Hz")

        print(
            f"98% occupied bandwidth: {bandwidth:.0f} Hz"
        )

        ax.plot(
            frequencies / 1000,
            power_db
        )

        for sign in [-1, 1]:

            ax.axvline(
                sign * theoretical / 2000,
                color="red",
                linestyle="--",
                label="Carson's rule" if sign == 1 else None
            )

            ax.axvline(
                sign * cfg.CHANNEL_BW / 2000,
                color="green",
                linestyle=":",
                label="Channel boundaries"
                if sign == 1 else None
            )

        ax.set_title(f"FM Spectrum — {fm} Hz Message")

        ax.set_xlim(-20, 20)
        ax.set_ylim(-80, 5)

        ax.set_ylabel("Normalized Power (dB)")
        ax.grid(alpha=0.3)
        ax.legend()

    axes[-1].set_xlabel("Baseband Frequency (kHz)")

    plt.tight_layout()

    plt.savefig(
        cfg.FIGURES / "fm_spectrum.pdf",
        bbox_inches="tight"
    )

    plt.close(fig)


if __name__ == "__main__":
    run()