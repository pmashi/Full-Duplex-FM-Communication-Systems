import numpy as np
import matplotlib.pyplot as plt

import config as cfg

from fm import fm_modulate, fm_demodulate
from analysis import mean_squared_error


def run():

    print("\n--- FM Modulation and Demodulation ---")

    fs = cfg.FS_IQ
    fm = cfg.TEST_FREQUENCY

    t = np.arange(
        int(fs * cfg.TEST_DURATION)
    ) / fs

    message = np.cos(2 * np.pi * fm * t)

    modulated = fm_modulate(
        message,
        fs,
        cfg.FREQ_DEVIATION
    )

    recovered = fm_demodulate(
        modulated,
        fs,
        cfg.FREQ_DEVIATION
    )

    original = message[1:]

    mse = mean_squared_error(
        original,
        recovered
    )

    print(f"Mean squared error: {mse:.6e}")

    assert np.allclose(
        original,
        recovered,
        atol=1e-10
    )

    N = int(0.003 * fs)

    fig, axes = plt.subplots(
        3, 1,
        figsize=(10, 7),
        sharex=True
    )

    axes[0].plot(
        t[:N] * 1000,
        message[:N]
    )

    axes[0].set_title("Original Message Signal")

    axes[1].plot(
        t[:N] * 1000,
        modulated[:N].real,
        color="darkorange"
    )

    axes[1].set_title(
        "FM Signal — In-Phase Component"
    )

    axes[2].plot(
        t[1:N] * 1000,
        recovered[:N-1],
        color="green"
    )

    axes[2].set_title("Recovered Message Signal")

    for ax in axes:
        ax.set_ylabel("Amplitude")
        ax.grid(alpha=0.3)

    axes[-1].set_xlabel("Time (ms)")

    plt.tight_layout()

    plt.savefig(
        cfg.FIGURES / "fm_time_domain.pdf",
        bbox_inches="tight"
    )

    plt.close(fig)


if __name__ == "__main__":
    run()