import time

import channel
import test_tone
import test_spectrum
import test_snr
import test_errors
import test_duplex


def main():

    start = time.perf_counter()

    print("=" * 55)
    print("ESE 342 — Full-Duplex FM Communication System")
    print("=" * 55)

    channel.print_link_budget()

    test_tone.run()

    test_spectrum.run()

    test_snr.run()

    test_errors.run()

    test_duplex.run()

    elapsed = time.perf_counter() - start

    print("\n" + "=" * 55)
    print("Simulation complete.")
    print(f"Execution time: {elapsed:.2f} seconds")
    print("=" * 55)


if __name__ == "__main__":
    main()