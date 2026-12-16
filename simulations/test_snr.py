import numpy as np
import matplotlib.pyplot as plt

import config as cfg

from fm import fm_modulate, receiver
from audio import audio_bandpass

from channel import add_awgn, calculate_cnr

from analysis import (
    calculate_snr,
    theoretical_fm_snr
)


def run():

    print("\n--- SNR Performance ---")

    rng = np.random.default_rng(cfg.RANDOM_SEED)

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

    design_cnr = calculate_cnr(
        cfg.FC_B,
        cfg.DISTANCE
    )

    cnr_values = np.sort(
        np.append(
            np.arange(4, 26, 2),
            design_cnr
        )
    )

    simulated = []
    theoretical = []

    trials = 10

    for cnr in cnr_values:

        trial_results = []

        for _ in range(trials):

            noisy = add_awgn(
                modulated,
                cnr,
                fs,
                cfg.CHANNEL_BW,
                rng
            )

            recovered, _ = receiver(
                noisy,
                fs,
                cfg.FREQ_DEVIATION,
                cfg.CHANNEL_BW,
                correct_offset=False
            )

            recovered = audio_bandpass(
                recovered,
                fs
            )

            snr = calculate_snr(
                message,
                recovered,
                fs
            )

            trial_results.append(snr)

        median_snr = np.median(trial_results)

        predicted = theoretical_fm_snr(
            cnr,
            cfg.FREQ_DEVIATION,
            cfg.AUDIO_HIGH,
            cfg.CHANNEL_BW
        )

        simulated.append(median_snr)
        theoretical.append(predicted)

        print(
            f"CNR: {cnr:6.2f} dB | "
            f"Simulated: {median_snr:6.2f} dB | "
            f"Theoretical: {predicted:6.2f} dB"
        )

    fig, ax = plt.subplots(figsize=(9, 5))

    ax.plot(
        cnr_values,
        simulated,
        "o-",
        label="Simulated FM output SNR"
    )

    ax.plot(
        cnr_values,
        theoretical,
        "--",
        label="High-CNR theoretical approximation"
    )

    ax.axhline(
        cfg.MIN_AUDIO_SNR_DB,
        color="red",
        linestyle=":",
        label="Required output SNR"
    )

    ax.axvline(
        design_cnr,
        color="green",
        linestyle=":",
        label="Calculated CNR at 2 km"
    )

    ax.set_xlabel("Input CNR (dB)")
    ax.set_ylabel("Recovered Audio SNR (dB)")
    ax.set_title("FM Output SNR vs. Input CNR")

    ax.grid(alpha=0.3)
    ax.legend()

    plt.tight_layout()

    plt.savefig(
        cfg.FIGURES / "fm_snr.pdf",
        bbox_inches="tight"
    )

    plt.close(fig)

    np.savetxt(
        cfg.FIGURES / "snr_results.csv",
        np.column_stack([
            cnr_values,
            simulated,
            theoretical
        ]),
        delimiter=",",
        header="CNR_dB,Simulated_SNR_dB,Theoretical_SNR_dB",
        comments=""
    )


if __name__ == "__main__":
    run()