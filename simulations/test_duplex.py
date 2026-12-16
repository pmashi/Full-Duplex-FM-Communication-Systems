import numpy as np
import matplotlib.pyplot as plt

import config as cfg

from fm import fm_modulate, receiver

from channel import (
    simulate_channel,
    maximum_frequency_offset
)

from audio import (
    load_audio,
    save_audio,
    prepare_transmission,
    recover_audio
)

from analysis import calculate_snr


def get_messages():

    file_a = cfg.AUDIO_INPUT / "station_a.wav"
    file_b = cfg.AUDIO_INPUT / "station_b.wav"

    if file_a.exists() and file_b.exists():

        print("Using recorded speech.")

        a = load_audio(file_a)
        b = load_audio(file_b)

        mode = "speech"

    else:

        print("Using synthetic test signals.")

        t = np.arange(cfg.FS_AUDIO) / cfg.FS_AUDIO

        a = np.sin(2 * np.pi * 700 * t)
        b = np.sin(2 * np.pi * 1500 * t)

        mode = "demo"

    N = max(len(a), len(b))

    a = np.pad(a, (0, N - len(a)), mode="constant")
    b = np.pad(b, (0, N - len(b)), mode="constant")

    return a, b, mode


def process_link(
    samples,
    fc,
    offset,
    seed,
    noise_rise=0
):

    rng = np.random.default_rng(seed)

    message, original, scale = prepare_transmission(
        samples
    )

    transmitted = fm_modulate(
        message,
        cfg.FS_IQ,
        cfg.FREQ_DEVIATION
    )

    received = simulate_channel(
        transmitted,
        fc,
        cfg.DISTANCE,
        rng,
        frequency_offset=offset,
        phase_offset=np.pi / 4,
        noise_rise_db=noise_rise
    )

    demodulated, estimated_offset = receiver(
        received,
        cfg.FS_IQ,
        cfg.FREQ_DEVIATION,
        cfg.CHANNEL_BW,
        correct_offset=True
    )

    recovered = recover_audio(
        demodulated,
        scale
    )

    snr = calculate_snr(
        original,
        recovered,
        cfg.FS_AUDIO,
        trim=0.1
    )

    return original, recovered, snr, estimated_offset


def run():

    print("\n--- Full-Duplex Communication ---")

    station_a, station_b, mode = get_messages()

    links = [
        (
            "West to East",
            station_a,
            cfg.FC_A,
            maximum_frequency_offset(cfg.FC_A),
            "b",
            cfg.RANDOM_SEED
        ),
        (
            "East to West",
            station_b,
            cfg.FC_B,
            -maximum_frequency_offset(cfg.FC_B),
            "a",
            cfg.RANDOM_SEED + 1
        )
    ]

    fig, axes = plt.subplots(
        2, 1,
        figsize=(10, 7)
    )

    for ax, link in zip(axes, links):

        name, samples, fc, offset, destination, seed = link

        print(f"\n{name}")

        original, recovered, snr, estimate = process_link(
            samples,
            fc,
            offset,
            seed
        )

        _, _, interference_snr, _ = process_link(
            samples,
            fc,
            offset,
            seed,
            noise_rise=cfg.MAX_NOISE_RISE_DB
        )

        print(f"Recovered SNR: {snr:.2f} dB")

        print(
            "SNR with 1 dB noise rise:",
            f"{interference_snr:.2f} dB"
        )

        print(
            "Residual frequency offset:",
            f"{offset - estimate:.2f} Hz"
        )

        if snr >= cfg.MIN_AUDIO_SNR_DB:
            print("Audio SNR requirement: PASS")
        else:
            print("Audio SNR requirement: FAIL")

        save_audio(
            cfg.AUDIO_OUTPUT /
            f"{mode}_received_at_{destination}.wav",
            recovered
        )

        t = np.arange(len(original)) / cfg.FS_AUDIO

        if mode == "demo":
            N = int(0.01 * cfg.FS_AUDIO)
            start = int(0.2 * cfg.FS_AUDIO)
        else:
            N = len(original)
            start = 0

        end = start + N

        ax.plot(
            t[start:end],
            original[start:end],
            label="Original",
            alpha=0.8
        )

        ax.plot(
            t[start:end],
            recovered[start:end],
            label="Recovered",
            alpha=0.7,
            linestyle="--"
        )

        ax.set_title(
            f"{name} — SNR = {snr:.2f} dB"
        )

        ax.set_xlabel("Time (s)")
        ax.set_ylabel("Amplitude")
        ax.legend()
        ax.grid(alpha=0.3)

    plt.tight_layout()

    plt.savefig(
        cfg.FIGURES / f"{mode}_duplex.pdf",
        bbox_inches="tight"
    )

    plt.close(fig)


if __name__ == "__main__":
    run()