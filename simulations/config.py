from pathlib import Path

# Project directories
ROOT = Path(__file__).resolve().parent.parent

FIGURES = ROOT / "figures"
AUDIO_INPUT = ROOT / "audio" / "input"
AUDIO_OUTPUT = ROOT / "audio" / "output"

for folder in [FIGURES, AUDIO_INPUT, AUDIO_OUTPUT]:
    folder.mkdir(parents=True, exist_ok=True)


# Physical constants
C = 3.0e8
K_B = 1.380649e-23
TEMPERATURE = 290

# Communication link
DISTANCE = 2000

FC_A = 905e6
FC_B = 925e6

# Audio specifications
FS_AUDIO = 48_000
AUDIO_LOW = 300
AUDIO_HIGH = 3400
AUDIO_BITS = 16

# FM specifications
FS_IQ = 240_000
FS_HARDWARE = 2_400_000

FREQ_DEVIATION = 5000
CHANNEL_BW = 25_000
EMPHASIS_TAU = 750e-6

# AD9363 specifications
ADC_BITS = 12
DAC_BITS = 12

NOISE_FIGURE_DB = 3.0
OSCILLATOR_PPM = 2.5

# RF link budget
TX_POWER_DBM = -9.25

TX_GAIN_DBI = 9.0
RX_GAIN_DBI = 9.0

TX_LOSS_DB = 4.0
RX_LOSS_DB = 3.5

ENVIRONMENTAL_LOSS_DB = 15.0

# Self-interference
ANTENNA_ISOLATION_DB = 45.0
MAX_NOISE_RISE_DB = 1.0

# Performance requirements
MIN_AUDIO_SNR_DB = 20.0
MAX_RESIDUAL_OFFSET_HZ = 500

# Simulation parameters
RANDOM_SEED = 42
TEST_DURATION = 0.4
TEST_FREQUENCY = 1000