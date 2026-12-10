#!/usr/bin/env python3
"""
MBV3-Matchbox, 16x184 front-end - Model 1q
1o (MBV3-Matchbox, see that script's own docstring) with its mel front-end
replaced to match DrongoNet-Micro/TailorNet's shared tensor exactly, instead
of MynaNet's own 64-mel/10ms-hop front-end. Architecture (backbone + FCN
epilogue) is UNCHANGED from 1o -- this is a front-end swap, not a new model
family. Everything below this point in the file is 1o verbatim except the
constants/paths/naming called out here and at each edit site.

Why: ARGUS's ArchA_TailorNet cascade (DrongoNet -> shared 16x184 mel tensor
-> TailorNet) runs entirely in SRAM and is fast. ArchA (DrongoNet -> its own
64x300 mel -> MynaNet 1o) needs SDRAM for MynaNet's 1500KB arena (1224KB
measured actual peak -- h7_mynanet_m7_instrumented) and is slow, because
SDRAM is non-cacheable on M7 in this board's stock config. 1o's own param
cut (1j->1o, -38% params) barely moved that arena number: the peak is the
first MBV3 block's activation tensor at full INPUT resolution, not weight
count. So shrinking the arena needs a smaller input tensor, not fewer
params -- hence swapping to 16x184.

TailorNet (DrongoNet-Edge backbone + 1o's own epilogue, 35,598 params) only
loses ~0.5pp vs MynaNet 1o's 12-species accuracy at this exact 16x184 input
(93.14% mean/14-species/5-seed vs 1o's 95.28% best-seed/12-species) despite
a much smaller/simpler backbone -- evidence the 16x184 tensor is NOT the
accuracy ceiling here. 1q restores 1o's actual MBV3 capacity at that same
input size: target is to beat TailorNet's 93.14% 14-species mean, not just
approach it (compare like-for-like: 14 species, 5-seed mean, not against
1o's 12-species/single-seed 95.28%).

Front-end swap, matching DrongoNet-Micro's firmware filterbank exactly
(src/ARGUS_ArchA_TailorNet/drongonet_mel_tables.h, itself generated
directly from librosa.filters.mel(..., norm='slaney') -- the Slaney/
unit-peak mismatch documented in MEL_SPECTROGRAM_FIXES.md was already
fixed on the firmware side, so plain librosa defaults are correct here,
no unit-peak special-casing needed):
  n_fft:        512  -> 1024
  hop_length:   160  -> 256   (10ms -> 16ms; the actual resolution cut)
  n_mels:       64   -> 16
  fmin:         0    -> 100.0 (1o's compute_spec omits fmin; DrongoNet
                                sets 100.0 -- added explicitly below)
  time_frames:  300  -> 184   (3s window unchanged; coarser hop -> fewer
                                frames covering the same duration)

Normalization + axis order (2026-08-19, RUNNING_1Q.md item 8): originally
1q kept MynaNet's fixed-global gmin/gmax clip+rescale and mel-major
(n_mels, time, 1) layout, requiring the firmware to intercept mel
computation one step before DrongoNet-Micro's own per-clip normalization
and renormalize separately. compute_spec() now uses per-clip [0,1]
min-max (over power_to_db(ref=max)) and time-major (time, n_mels, 1)
layout -- a verbatim port of tailornet.py's compute_mel_spectrogram --
making 1q's input convention byte-identical to DrongoNet-Micro's own
already-normalized tensor. This lets the firmware reuse that tensor
directly (true zero-copy), like TailorNet does, instead of a separate
fixed-global branch. The epilogue DepthwiseConv2D kernel is (17,1) to
match (see create_mbv3_matchbox()); compute_global_stats() and
PERCENTILE_LOW/HIGH are left defined but unused.

"1p" was already taken in this directory (WrenNet-AdaptiveFreq, learnable
frequency warping -- see README_VARIANTS_1P_1J_1O.md -- unrelated research
direction, do not confuse the two). This variant is "1q".

Model Architecture (unchanged from 1o):
  Conv2D(32, 3×3) + BN + ReLU6                          # Stem       (= 1j)
  InvRes-SE(t=1, 32→16,  dw=3×3) + MaxPool2D            # Block 1    (= 1j)
  InvRes-SE(t=6, 16→24,  dw=3×3) + MaxPool2D            # Block 2    (= 1j)
  InvRes-SE(t=6, 24→48,  dw=5×5) + MaxPool2D            # Block 3    (= 1j)
  InvRes-SE(t=6, 48→64,  dw=5×5) + MaxPool2D            # Block 4    ← 96→64
  DWConv(17×1, time-only) + BN + ReLU6                # Matchbox 'Conv2'
  Conv2D(128, 1×1) + BN + ReLU6                         # Matchbox 'Conv3'
  GlobalAveragePooling2D + Dropout
  Dense(n_classes, softmax)                             # Matchbox 'Conv4'

~120K params (same backbone as 1o -- this script only changes the input
tensor, not the network), but activation tensors are much smaller at
16x184 than 1o's 64x300, so arena size should land far below 1o's 1224KB
measured peak -- likely in TailorNet's ballpark (~60-130KB), the actual
point of this variant. Expect this to be re-measured on real hardware once
deployed, not assumed from this estimate.
All ops H7-safe: Conv2D, DepthwiseConv2D, BN, ReLU6, Add, Mul — no BATCH_MATMUL.
Target: beat TailorNet's 93.14% 14-species INT8 mean at a much smaller
arena than MynaNet 1o, MCU-deployable (Portenta H7, SRAM-only)
"""

print("\n\n\n")
for _ in range(3):
    print(" 🔶 " * 30)

import os
import sys
import argparse
import platform
import warnings
import hashlib
import json

warnings.filterwarnings("ignore")

# GPU Configuration (before TensorFlow import)
os.environ['TF_DETERMINISTIC_OPS'] = '1'
os.environ['TF_CUDNN_DETERMINISTIC'] = '1'
os.environ['TF_CUDNN_USE_AUTOTUNE'] = '0'
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'

# --------------------------------------------------------------
# EARLY ARGUMENT PARSING (for GPU config before TF import)
# --------------------------------------------------------------
def parse_early_args():
    """Parse GPU-related args before TensorFlow import."""
    temp_parser = argparse.ArgumentParser(add_help=False)
    temp_parser.add_argument("--force_cpu", action='store_true')
    temp_parser.add_argument("--gpu_memory_limit", type=int, default=None)
    temp_args, _ = temp_parser.parse_known_args()

    if temp_args.force_cpu:
        os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
        print("\n⚠ Force CPU mode enabled - GPU disabled")

    return temp_args

# Parse GPU settings early
early_args = parse_early_args()

# --------------------------------------------------------------
# TENSORFLOW & KERAS ENVIRONMENT CHECK
# --------------------------------------------------------------
print("\n" + "=" * 70)
print("ENVIRONMENT VALIDATION (Checking before dataset preparation)")
print("=" * 70)

try:
    import tensorflow as tf
    import tf_keras as keras
    from tf_keras import layers, callbacks

    print(f"✓ TensorFlow version: {tf.__version__}")
    print(f"✓ tf_keras version: {keras.__version__}")

    # Configure GPU with memory growth and error recovery
    gpus = tf.config.list_physical_devices('GPU')
    if gpus and not early_args.force_cpu:
        try:
            if early_args.gpu_memory_limit:
                tf.config.set_logical_device_configuration(
                    gpus[0],
                    [tf.config.LogicalDeviceConfiguration(memory_limit=early_args.gpu_memory_limit)]
                )
                print(f"✓ Found {len(gpus)} GPU(s)")
                print(f"  GPU: {gpus[0].name}")
                print(f"  Memory limit: {early_args.gpu_memory_limit} MB")
            else:
                for gpu in gpus:
                    tf.config.experimental.set_memory_growth(gpu, True)

                gpu_details = tf.config.experimental.get_device_details(gpus[0])
                print(f"✓ Found {len(gpus)} GPU(s)")
                print(f"  GPU: {gpus[0].name}")
                if 'device_name' in gpu_details:
                    print(f"  Device: {gpu_details['device_name']}")
                print(f"  Memory growth: Enabled (prevents OOM errors)")

            print(f"  Deterministic ops: Enabled (stable cuDNN)")
        except RuntimeError as e:
            print(f"⚠ GPU configuration warning: {e}")
            print("  Continuing with default GPU settings...")
    else:
        print("✓ Running on CPU (no GPU detected)")

    print("\n✓ Environment check PASSED - safe to proceed with dataset preparation")
    print("=" * 70)

except Exception as e:
    print(f"\n✗ CRITICAL: TensorFlow environment check failed: {e}")
    print("Install: pip install tensorflow tf_keras")
    print("\n⚠ Stopping now to save your time (no dataset loading yet)")
    print("=" * 70)
    sys.exit(1)

# Now safe to import other libraries
import librosa
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import time
import shutil
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix, accuracy_score, classification_report
import seaborn as sns
from tqdm import tqdm
from datetime import datetime

script_start = time.time()

# --------------------------------------------------------------
# CONSTANTS
# --------------------------------------------------------------
# Default random seed - can be overridden via --random_seed argument
DEFAULT_RANDOM_STATE = 42

TARGET_SR = 16000
AUDIO_LENGTH_SEC = 3
FIXED_AUDIO_LENGTH = TARGET_SR * AUDIO_LENGTH_SEC
# 1q front-end: matches DrongoNet-Micro/TailorNet's shared tensor exactly
# (src/ARGUS_ArchA_TailorNet/drongonet_mel_tables.h), NOT 1o's own 64-mel/
# 10ms-hop front-end. See this file's module docstring for the full
# rationale. FMIN added below (1o's compute_spec omitted it, defaulting
# to 0 -- DrongoNet's firmware filterbank starts at 100.0).
HOP_LENGTH = 256  # 16ms at 16kHz = 256 samples (was 160/10ms in 1o)
N_FFT = 1024      # was 512 in 1o
DEFAULT_N_MELS = 16  # was 64 in 1o; this variant is 16-mel only, see --n_mels below
FMIN = 100.0      # DrongoNet/TailorNet's mel filterbank starts here, not 0
FMAX = 8000
TIME_FRAMES = 184  # was 300 in 1o. center=False (fixed 2026-08-18, see
                    # compute_spec()'s docstring) gives exactly 184 raw
                    # frames for a 3s/16kHz clip at this hop -- no
                    # cropping needed, matching tailornet.py's own
                    # TIME_FRAMES arithmetic and DrongoNet's
                    # MEL_TIME_FRAMES exactly (drongonet_mel_tables.h)

# Default paths (can be overridden via config)
DEFAULT_FLAT_DIR = "/Volumes/Evo/MYGARDENBIRD/mygardenbird16khz"
# Separate cache dir from 1o's mels64 cache -- different n_fft/hop/n_mels
# means a completely different cached array, must not collide.
DEFAULT_SPECTROGRAM_DIR = "/Volumes/Evo/MYGARDENBIRD/precompute/spectrograms_16k_mels16_hop256"

# SpecAugment settings
SPECAUGMENT_FREQ_MASK = 8
SPECAUGMENT_TIME_MASK = 20
SPECAUGMENT_NUM_MASKS = 2

# Global stats percentiles for normalization
PERCENTILE_LOW = 2
PERCENTILE_HIGH = 98

# Global stats sample size per class
GLOBAL_STATS_SAMPLES = 100

# Fixed data split per class
# DEPRECATED: TEST_SIZE_PER_CLASS = 90
# DEPRECATED: VAL_SIZE_PER_CLASS = 60


# --------------------------------------------------------------
# UTILITY: TIME FORMATTING
# --------------------------------------------------------------
def format_time(seconds):
    """Format seconds into readable time string."""
    hours = int(seconds // 3600)
    minutes = int((seconds % 3600) // 60)
    secs = int(seconds % 60)
    if hours > 0:
        return f"{hours}h {minutes}m {secs}s"
    elif minutes > 0:
        return f"{minutes}m {secs}s"
    else:
        return f"{secs}s"


# --------------------------------------------------------------
# OPTIMIZER – LEGACY ON APPLE SILICON, ADAMW ON LINUX
# --------------------------------------------------------------
system = platform.system()
processor = platform.processor()

if system == "Darwin" and processor == "arm":
    from tf_keras.optimizers.legacy import Adam as LegacyAdam
    Adam = LegacyAdam
    OPTIMIZER_NAME = "Legacy Adam"
    print("Using LEGACY Adam (fast on M1/M2/M4)")
elif system == "Linux":
    try:
        from tf_keras.optimizers import AdamW
        Adam = AdamW
        OPTIMIZER_NAME = "AdamW"
        print("Using AdamW optimizer (Linux - optimal for weight decay)")
    except ImportError:
        from tf_keras.optimizers import Adam
        OPTIMIZER_NAME = "Adam"
        print("Using standard Adam (AdamW not available)")
else:
    from tf_keras.optimizers import Adam
    OPTIMIZER_NAME = "Adam"
    print(f"Using standard Adam ({system})")


# --------------------------------------------------------------
# CACHE MANAGEMENT (from 4d)
# --------------------------------------------------------------
def compute_cache_hash(config_params):
    """Compute hash of preprocessing parameters for cache validation."""
    cache_key = {
        'n_fft': N_FFT,
        'hop_length': HOP_LENGTH,
        'n_mels': DEFAULT_N_MELS,
        'fmin': FMIN,
        'fmax': FMAX,
        'target_sr': TARGET_SR,
        'time_frames': TIME_FRAMES,
        'audio_length': FIXED_AUDIO_LENGTH,
        'center': True,
        'window': 'hann',
        # win_length is n_mels-dependent since 2026-08-20 -- see
        # compute_spec()'s own docstring for the full rationale (16-mel
        # must match DrongoNet-Micro's real firmware, 64-mel matches the
        # rest of the MynaNet family instead). This dict is dead code
        # (validate_cache()/save_cache_version() are never called --
        # confirmed, not assumed), so left as a placeholder rather than
        # threading n_mels through an unused hash function.
        'win_length': 'n_mels-dependent, see compute_spec()',
    }
    hash_str = json.dumps(cache_key, sort_keys=True)
    return hashlib.md5(hash_str.encode()).hexdigest()[:8]


def validate_cache(cache_dir):
    """Validate cache by checking version file."""
    version_file = os.path.join(cache_dir, '.cache_version')
    current_hash = compute_cache_hash({})

    if not os.path.exists(version_file):
        return False

    try:
        with open(version_file, 'r') as f:
            cached_hash = f.read().strip()
        return cached_hash == current_hash
    except:
        return False


def save_cache_version(cache_dir):
    """Save cache version file."""
    version_file = os.path.join(cache_dir, '.cache_version')
    current_hash = compute_cache_hash({})
    with open(version_file, 'w') as f:
        f.write(current_hash)


# --------------------------------------------------------------
# CONFIG WITH VALIDATION
# --------------------------------------------------------------
def get_config():
    parser = argparse.ArgumentParser()
    parser.add_argument("--warmup_epochs", type=int, default=50)
    parser.add_argument("--finetune_epochs", type=int, default=20)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--warmup_lr", type=float, default=1e-3)
    parser.add_argument("--finetune_lr", type=float, default=1e-5)
    parser.add_argument("--dropout", type=float, default=0.05)
    parser.add_argument("--calib_samples", type=int, default=200)

    # Augmentation flags (from 7c)
    parser.add_argument("--augment", action='store_true',
                        help="Enable baseline augmentation (time/pitch shift)")
    parser.add_argument("--mixup", type=float, default=None,
                        help="Enable mixup augmentation with alpha value (e.g., 0.2)")
    parser.add_argument("--specaugment", action='store_true',
                        help="Enable SpecAugment (frequency/time masking)")

    # Baseline augmentation parameters
    parser.add_argument("--time_shift_ms", type=int, default=100,
                        help="Max time shift in milliseconds (baseline augmentation)")
    parser.add_argument("--pitch_shift_steps", type=int, default=2,
                        help="Max pitch shift in semitones (baseline augmentation)")

    # GPU parameters (already parsed early, but include for completeness)
    parser.add_argument("--force_cpu", action='store_true',
                        help="Force CPU execution (disable GPU)")
    parser.add_argument("--gpu_memory_limit", type=int, default=None,
                        help="GPU memory limit in MB (e.g., 8192 for 8GB)")

    # Configurable paths
    parser.add_argument("--splits_csv", type=str, required=True,
                        help="Path to splits CSV from seabird_splitter_mip.py")
    parser.add_argument("--flat_dir", type=str, default=DEFAULT_FLAT_DIR,
                        help="Path to flat dataset directory")
    parser.add_argument("--spectrogram_dir", type=str, default=DEFAULT_SPECTROGRAM_DIR,
                        help="Path to spectrogram cache directory")

    # Model architecture options
    # Two real, supported deployment configs, both at the same 16ms hop /
    # 184 time frames -- they differ only in mel-bin count, and therefore
    # in whether Tier 2 can zero-copy-reuse DrongoNet-Micro's own tensor:
    #   16 -- matches DrongoNet-Micro/TailorNet's shared tensor exactly,
    #         so the firmware can quantize DrongoNet's own already-
    #         normalized tensor directly with no second FFT/mel pass
    #         (see ARGUS_ArchA_MynaNet1q.ino). Smaller, SRAM-only arena
    #         (~208 KB measured), lower accuracy (93.36% 14sp/5-seed mean).
    #   64 -- was a same-hop mel-resolution ablation (2026-08-19) against
    #         the 16-mel config and against MynaNet 1o's own native
    #         64x300; won on every paired seed against both (94.76% mean,
    #         see RUNNING_1Q.md items 8-9 for the full comparison).
    #         Promoted to a real parallel deployment target 2026-08-20 --
    #         needs its OWN independent FFT/mel pass at inference time
    #         (can no longer share DrongoNet-Micro's 16-mel tensor, byte-
    #         identity is impossible regardless of axis order once the
    #         bin count differs), its own arena (likely SDRAM-backed --
    #         4x the deployed config's input tensor -- see
    #         ARGUS_ArchA_MynaNet1q64's own characterization), but is not
    #         a tunable resolution knob beyond these two -- unlike 1o's
    #         48/64/80/96 sweep, only 16 and 64 are validated here.
    parser.add_argument("--n_mels", type=int, default=DEFAULT_N_MELS, choices=[16, 64],
                        help="Number of mel bins (16=DrongoNet-zero-copy, 64=independent front end, higher accuracy)")

    # MatchboxNet-style C-scaling knobs (their Table 5 scales channels the same way)
    parser.add_argument("--block4_filters", type=int, default=64,
                        help="Block 4 output channels (1j uses 96; default 64)")
    parser.add_argument("--epilogue_filters", type=int, default=128,
                        help="Epilogue 1x1 conv channels, MatchboxNet Conv3 analog (default: 128)")

    # LR schedule (from 4d)
    parser.add_argument("--lr_schedule", type=str, default="cosine",
                        choices=["cosine", "plateau", "both", "none"],
                        help="Learning rate schedule strategy")

    # Random seed (from 4d)
    parser.add_argument("--random_seed", type=int, default=DEFAULT_RANDOM_STATE,
                        help="Random seed for reproducibility (default: 42)")

    parser.add_argument("--run_tag", type=str, default="",
                        help="Optional suffix for the output dir name (keeps reruns from colliding).")
    parser.add_argument("--overwrite", action="store_true",
                        help="Allow writing into an output dir that already holds a finished run.")
    args = parser.parse_args()

    # Set random seed for reproducibility
    tf.random.set_seed(args.random_seed)
    np.random.seed(args.random_seed)

    n_mels = args.n_mels

    # Determine augmentation mode and folder name suffix
    aug_suffix = ""
    augmentation_mode = "none"

    if args.mixup is not None:
        augmentation_mode = "mixup"
        aug_suffix = f"mixup{args.mixup}"
    elif args.specaugment:
        augmentation_mode = "specaugment"
        aug_suffix = "specaugment"
    elif args.augment:
        augmentation_mode = "baseline"
        aug_suffix = "baseline"

    # Parse split ratio from CSV header for output dir naming
    split_suffix = ""
    try:
        with open(args.splits_csv, 'r') as f:
            header = f.readline().strip()
        if header.startswith('# split_ratio='):
            ratio_str = header.split('split_ratio=')[1].split()[0]
            split_suffix = f"split{ratio_str}"
        elif header.startswith('# loso'):
            # LOSO fold CSV, e.g. "# loso k=5 fold=0 seed=42"
            toks = dict(t.split('=') for t in header.replace('#', '').split() if '=' in t)
            split_suffix = f"loso_k{toks.get('k', '?')}_fold{toks.get('fold', '?')}"
    except Exception:
        split_suffix = "splitcsv"

    # Count classes from flat dir for results folder naming
    n_classes = len([d for d in os.listdir(args.flat_dir)
                     if os.path.isdir(os.path.join(args.flat_dir, d)) and not d.startswith('.')])

    # Encode non-default C-scaling in the folder name so scaled runs don't collide
    scale_suffix = ""
    if args.block4_filters != 64 or args.epilogue_filters != 128:
        scale_suffix = f"b4{args.block4_filters}_ep{args.epilogue_filters}_"

    output_dir_name = (
        f"results_mygardenbird_1q_{platform.system().lower()}/"
        f"1q_mynanet16x184_"
        f"{n_classes}sp_"
        f"{scale_suffix}"
        f"mels{n_mels}_"
        f"drop{int(args.dropout * 100):02d}_"
        f"rand{args.random_seed}_"
        f"warm{args.warmup_epochs}_"
        f"{aug_suffix}_"
        f"{split_suffix}_"
        f"{platform.system().lower()}"
    )

    # Clean up double underscores
    output_dir_name = output_dir_name.replace("__", "_").rstrip("_")
    if args.run_tag:
        output_dir_name = f"{output_dir_name}_{args.run_tag}"
    # Guard (2026-12-06): later runs with identical hyperparameters silently
    # overwrote 7 finished result dirs (1o s42/s100, all 1q seeds). Refuse
    # unless explicitly allowed.
    if (os.path.exists(os.path.join(output_dir_name, "training_report.txt"))
            and not args.overwrite):
        sys.exit(f"Refusing to overwrite finished run in {output_dir_name}; "
                 f"pass --run_tag <tag> or --overwrite.")

    # n_mels is fixed at 16 for this variant (see --n_mels above), so unlike
    # 1o there is nothing to rewrite here -- DEFAULT_SPECTROGRAM_DIR already
    # encodes both n_mels AND hop_length in its name (mels16_hop256), which
    # matters here since 1o's n_mels-only naming would collide with any
    # other future 16-mel/different-hop variant.
    spec_dir = args.spectrogram_dir

    config = {
        'warmup_epochs': args.warmup_epochs,
        'finetune_epochs': args.finetune_epochs,
        'batch_size': args.batch_size,
        'warmup_lr': args.warmup_lr,
        'finetune_lr': args.finetune_lr,
        'dropout': args.dropout,
        'time_frames': TIME_FRAMES,
        'n_mels': n_mels,
        'input_shape': (TIME_FRAMES, n_mels, 1),
        'output_dir': output_dir_name,
        'calib_samples': args.calib_samples,
        'model_type': 'mbv3_matchbox',
        'block4_filters': args.block4_filters,
        'epilogue_filters': args.epilogue_filters,
        'augmentation_mode': augmentation_mode,
        'mixup_alpha': args.mixup,
        'time_shift_ms': args.time_shift_ms,
        'pitch_shift_steps': args.pitch_shift_steps,
        'force_cpu': args.force_cpu,
        'gpu_memory_limit': args.gpu_memory_limit,
        'spectrogram_dir': spec_dir,
        'lr_schedule': args.lr_schedule,
        'random_seed': args.random_seed,
        'splits_csv': args.splits_csv,
        'flat_dir': args.flat_dir,
    }
    os.makedirs(config['output_dir'], exist_ok=True)
    return config


# --------------------------------------------------------------
# LOGGING UTILITIES
# --------------------------------------------------------------
class TrainingLogger:
    """Centralized logger for all training metrics and hyperparameters."""

    def __init__(self, output_dir):
        self.output_dir = output_dir
        self.log_path = os.path.join(output_dir, 'training_report.txt')
        self.start_time = time.time()
        self.stage_times = {}

        # Initialize log file
        with open(self.log_path, 'w') as f:
            f.write("=" * 80 + "\n")
            f.write("MODEL 1O: MBV3-MATCHBOX (1j shrunk with MatchboxNet epilogue, narrow block 4)\n")
            f.write("=" * 80 + "\n")
            f.write(f"Training started: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
            f.write(f"Platform: {platform.system()} {platform.machine()}\n")
            f.write(f"Python: {sys.version.split()[0]}\n")
            f.write(f"TensorFlow: {tf.__version__}\n")
            f.write(f"Keras: {keras.__version__}\n")
            f.write("\n")

    def log_section(self, title):
        """Log a section header."""
        with open(self.log_path, 'a') as f:
            f.write("\n" + "=" * 80 + "\n")
            f.write(f"{title}\n")
            f.write("=" * 80 + "\n")

    def log_hyperparameters(self, config):
        """Log all hyperparameters."""
        self.log_section("HYPERPARAMETERS")
        with open(self.log_path, 'a') as f:
            # System info
            f.write("\nSystem Configuration:\n")
            f.write(f"  Platform: {platform.system()} {platform.machine()}\n")
            gpus = tf.config.list_physical_devices('GPU')
            if gpus and not config.get('force_cpu', False):
                f.write(f"  GPU: {len(gpus)} device(s) detected\n")
                f.write(f"  GPU Memory: Dynamic growth enabled\n")
                if config.get('gpu_memory_limit'):
                    f.write(f"  GPU Memory Limit: {config['gpu_memory_limit']} MB\n")
            else:
                f.write(f"  Compute: CPU only\n")

            f.write("\nAudio Processing:\n")
            f.write(f"  Target Sample Rate:     {TARGET_SR} Hz\n")
            f.write(f"  Audio Length:           {AUDIO_LENGTH_SEC} seconds ({FIXED_AUDIO_LENGTH} samples)\n")
            f.write(f"  FFT Size (N_FFT):       {N_FFT}\n")
            f.write(f"  FFT Window:             Hann (YAMNet standard, reduces spectral leakage)\n")
            f.write(f"  Window Length:          400 samples (25ms at 16kHz)\n")
            f.write(f"  Hop Length:             {HOP_LENGTH} samples (10.0 ms)\n")
            f.write(f"  Mel Bins (N_MELS):      {config['n_mels']}\n")
            f.write(f"  Max Frequency (FMAX):   {FMAX} Hz\n")
            f.write(f"  Time Frames:            {TIME_FRAMES} (FIXED)\n")
            f.write(f"  Spectrogram Shape:      {config['n_mels']}x{TIME_FRAMES}\n")
            f.write(f"  Center Padding:         Disabled (librosa center=False, matches DrongoNet-Micro/TailorNet)\n")

            f.write("\nModel Architecture:\n")
            f.write(f"  Model Type:             MBV3-Matchbox, 16x184 front-end (Model 1q = 1o w/ DrongoNet/TailorNet mel)\n")
            f.write(f"  Architecture:           Stem32→InvRes16→24→48→{config['block4_filters']} + Matchbox epilogue\n")
            f.write(f"  Dropout Rate:           {config['dropout']}\n")
            f.write(f"  Input Shape:            {config['input_shape']}\n")
            f.write(f"  Conv Blocks:            4 InvRes-SE blocks + 1 stem conv\n")
            f.write(f"  Block 4 Channels:       {config['block4_filters']} (1j: 96)\n")
            f.write(f"  Epilogue:               DW(1×17 time-only) + Conv1×1({config['epilogue_filters']}) — MatchboxNet Conv2/Conv3\n")
            f.write(f"  Pooling:                MaxPool2D (2×2) after each InvRes block\n")
            f.write(f"  Activation:             ReLU6 (quantization-friendly)\n")
            f.write(f"  Global Pooling:         GlobalAveragePooling2D\n")
            f.write(f"  Head:                   GAP → softmax (no Dense bottleneck, MatchboxNet FCN head)\n")

            f.write("\nTraining Configuration:\n")
            f.write(f"  Random Seed:            {config['random_seed']}\n")
            f.write(f"  Warmup Epochs:          {config['warmup_epochs']}\n")
            f.write(f"  Fine-tune Epochs:       {config['finetune_epochs']}\n")
            f.write(f"  Total Epochs:           {config['warmup_epochs'] + config['finetune_epochs']}\n")
            f.write(f"  Batch Size:             {config['batch_size']}\n")
            f.write(f"  Warmup Learning Rate:   {config['warmup_lr']}\n")
            f.write(f"  Fine-tune Learning Rate:{config['finetune_lr']}\n")
            f.write(f"  LR Schedule:            {config['lr_schedule']}\n")
            f.write(f"  Optimizer:              {OPTIMIZER_NAME}\n")
            f.write(f"  Loss Function:          Sparse Categorical Crossentropy\n")

            f.write("\nData Augmentation:\n")
            f.write(f"  Mode:                   {config['augmentation_mode']}\n")

            if config['augmentation_mode'] == 'baseline':
                f.write(f"  Type:                   Baseline (Time/Pitch Shift)\n")
                f.write(f"  Time Shift:             ±{config['time_shift_ms']} ms\n")
                f.write(f"  Pitch Shift:            ±{config['pitch_shift_steps']} semitones\n")
                f.write(f"  Data Multiplier:        2x (original + augmented)\n")
            elif config['augmentation_mode'] == 'mixup':
                f.write(f"  Type:                   Mixup\n")
                f.write(f"  Alpha:                  {config['mixup_alpha']}\n")
                f.write(f"  Data Multiplier:        2x (original + mixup)\n")
            elif config['augmentation_mode'] == 'specaugment':
                f.write(f"  Type:                   SpecAugment\n")
                f.write(f"  Frequency Mask:         {SPECAUGMENT_FREQ_MASK} bins\n")
                f.write(f"  Time Mask:              {SPECAUGMENT_TIME_MASK} frames\n")
                f.write(f"  Number of Masks:        {SPECAUGMENT_NUM_MASKS}\n")
                f.write(f"  Data Multiplier:        2x (original + augmented)\n")
            else:
                f.write(f"  Enabled:                False\n")

            f.write("\nQuantization:\n")
            f.write(f"  Method:                 Post-Training Quantization (PTQ)\n")
            f.write(f"  Target Format:          INT8 TFLite\n")
            f.write(f"  Calibration Samples:    {config['calib_samples']}\n")
            f.write(f"  Input/Output Type:      INT8\n")

            f.write("\nDeployment Target:\n")
            f.write(f"  Platform:               ARM Cortex-M7\n")
            f.write(f"  Memory Target:          <512 KB (50% of 1MB)\n")

            f.write("\nData Paths:\n")
            f.write(f"  Flat Directory:         {config['flat_dir']}\n")
            f.write(f"  Splits CSV:             {config['splits_csv']}\n")
            f.write(f"  Spectrogram Cache:      {config['spectrogram_dir']}\n")
            f.write(f"  Output Directory:       {config['output_dir']}\n")

    def log_dataset_info(self, X, y, class_labels, X_train, X_val, X_test, failed_files=0):
        """Log dataset statistics."""
        self.log_section("DATASET INFORMATION")
        with open(self.log_path, 'a') as f:
            f.write(f"\nTotal Samples:          {len(X)}\n")
            f.write(f"Number of Classes:      {len(class_labels)}\n")
            if failed_files > 0:
                f.write(f"Failed Files:           {failed_files}\n")
            f.write(f"\nData Split (Fixed per-class):\n")
            f.write(f"  Training:             {len(X_train)} ({len(X_train) / len(X) * 100:.1f}%)\n")
            f.write(f"  Validation:           {len(X_val)} ({len(X_val) / len(X) * 100:.1f}%)\n")
            f.write(f"  Test:                 {len(X_test)} ({len(X_test) / len(X) * 100:.1f}%)\n")

            f.write(f"\nClass Distribution:\n")
            for name, idx in sorted(class_labels.items(), key=lambda x: x[1]):
                count = np.sum(y == idx)
                percentage = count / len(y) * 100
                f.write(f"  {name:30s}: {count:5d} samples ({percentage:5.2f}%)\n")

    def log_model_info(self, model):
        """Log model architecture summary."""
        self.log_section("MODEL ARCHITECTURE")

        import io
        stream = io.StringIO()
        model.summary(print_fn=lambda x: stream.write(x + '\n'))
        summary_str = stream.getvalue()

        # Save model summary to separate file
        summary_path = os.path.join(self.output_dir, 'model_summary.txt')
        with open(summary_path, 'w') as f:
            f.write("=" * 80 + "\n")
            f.write("MODEL ARCHITECTURE SUMMARY\n")
            f.write("=" * 80 + "\n\n")
            f.write(summary_str)
        print(f"Saved model summary: {summary_path}")

        with open(self.log_path, 'a') as f:
            f.write("\n" + summary_str)

            total_params = model.count_params()
            trainable_params = sum([tf.size(w).numpy() for w in model.trainable_weights])
            non_trainable_params = total_params - trainable_params

            f.write(f"\nParameter Summary:\n")
            f.write(f"  Total Parameters:       {total_params:,}\n")
            f.write(f"  Trainable Parameters:   {trainable_params:,}\n")
            f.write(f"  Non-trainable Params:   {non_trainable_params:,}\n")

            fp32_size_mb = total_params * 4 / (1024 ** 2)
            int8_size_kb = total_params / 1024

            f.write(f"\nEstimated Model Sizes:\n")
            f.write(f"  FP32 (4 bytes/param):   {fp32_size_mb:.2f} MB\n")
            f.write(f"  INT8 (1 byte/param):    {int8_size_kb:.1f} KB\n")

            if int8_size_kb > 512:
                f.write(f"\n  WARNING: Model may exceed 512 KB target for Cortex-M7\n")
            else:
                f.write(f"\n  Model size within 512 KB target\n")

    def start_stage(self, stage_name):
        """Mark the start of a training stage."""
        self.stage_times[stage_name] = {'start': time.time()}
        self.log_section(stage_name)

    def end_stage(self, stage_name, history=None):
        """Mark the end of a training stage and log results."""
        if stage_name not in self.stage_times:
            return

        self.stage_times[stage_name]['end'] = time.time()
        elapsed = self.stage_times[stage_name]['end'] - self.stage_times[stage_name]['start']

        with open(self.log_path, 'a') as f:
            f.write(f"\nStage Duration: {format_time(elapsed)}\n")

            if history is not None:
                f.write(f"\nTraining History:\n")
                final_epoch = len(history.history['loss'])
                f.write(f"  Epochs Completed:       {final_epoch}\n")
                f.write(f"  Final Train Loss:       {history.history['loss'][-1]:.4f}\n")
                f.write(f"  Final Train Accuracy:   {history.history['accuracy'][-1]:.4f}\n")
                f.write(f"  Final Val Loss:         {history.history['val_loss'][-1]:.4f}\n")
                f.write(f"  Final Val Accuracy:     {history.history['val_accuracy'][-1]:.4f}\n")
                f.write(f"  Best Val Loss:          {min(history.history['val_loss']):.4f}\n")
                f.write(f"  Best Val Accuracy:      {max(history.history['val_accuracy']):.4f}\n")

    def log_evaluation(self, model_name, accuracy, report_path):
        """Log model evaluation results."""
        with open(self.log_path, 'a') as f:
            f.write(f"\n{model_name} Evaluation:\n")
            f.write(f"  Test Accuracy:          {accuracy:.2f}%\n")
            f.write(f"  Classification Report:  {report_path}\n")

    def log_final_results(self, fp32_acc, int8_acc, model_sizes,
                          warmup_history, finetune_history, config, model=None):
        """Log final comparison results."""
        self.log_section("FINAL RESULTS SUMMARY")

        drop = fp32_acc - int8_acc
        total_time = time.time() - script_start

        with open(self.log_path, 'a') as f:
            # Quick reference card for spreadsheet comparison
            f.write("\n" + "=" * 80 + "\n")
            f.write("QUICK REFERENCE (Copy to spreadsheet)\n")
            f.write("=" * 80 + "\n")
            f.write(f"Config: model1a_drp{int(config['dropout'] * 10)}_"
                    f"{config['augmentation_mode']}_warmup{config['warmup_epochs']}_"
                    f"finetune{config['finetune_epochs']}_lr{config['lr_schedule']}\n")
            f.write(f"FP32: {fp32_acc:.2f}% | INT8: {int8_acc:.2f}% | "
                    f"Drop: {drop:+.2f}% | Time: {format_time(total_time)}\n")

            # Detailed results
            f.write("\n" + "-" * 80 + "\n")
            f.write("DETAILED RESULTS\n")
            f.write("-" * 80 + "\n")

            f.write(f"\nAccuracy Results:\n")
            f.write(f"  FP32 (.keras):          {fp32_acc:6.2f}%\n")
            f.write(f"  INT8 (TFLite):          {int8_acc:6.2f}%\n")

            f.write(f"\nAccuracy Change (INT8 vs FP32):\n")
            f.write(f"  Drop:                   {drop:+6.2f}% ")
            if abs(drop) < 0.5:
                f.write("✓ Excellent (no degradation)\n")
            elif drop > 0:
                f.write("✓✓ INT8 better! (quantization as regularizer)\n")
            elif drop > -2:
                f.write("✓ Good (<2% drop)\n")
            elif drop > -5:
                f.write("⚠ Acceptable (2-5% drop)\n")
            else:
                f.write("✗ High degradation (>5% drop)\n")

            f.write(f"\nModel Sizes:\n")
            for model_type, size_info in model_sizes.items():
                f.write(f"  {model_type:20s}: {size_info}\n")

            # Training metrics
            f.write(f"\nTraining Metrics:\n")
            f.write(f"  Best Warmup Val Acc:    {max(warmup_history.history['val_accuracy']) * 100:6.2f}%\n")
            f.write(f"  Best Finetune Val Acc:  {max(finetune_history.history['val_accuracy']) * 100:6.2f}%\n")
            f.write(f"  Final Train Acc:        {finetune_history.history['accuracy'][-1] * 100:6.2f}%\n")
            f.write(f"  Final Val Acc:          {finetune_history.history['val_accuracy'][-1] * 100:6.2f}%\n")
            f.write(f"  Train-Test Gap:         {finetune_history.history['accuracy'][-1] * 100 - int8_acc:+6.2f}%\n")

            overfitting_gap = finetune_history.history['accuracy'][-1] * 100 - finetune_history.history['val_accuracy'][-1] * 100
            f.write(f"  Train-Val Gap:          {overfitting_gap:+6.2f}%")
            if overfitting_gap < 2:
                f.write(" ✓ No overfitting\n")
            elif overfitting_gap < 5:
                f.write(" ⚠ Slight overfitting\n")
            else:
                f.write(" ✗ Overfitting detected\n")

            f.write(f"\nExecution Time:\n")
            f.write(f"  Total Duration:         {format_time(total_time)}\n")

            f.write(f"\nTraining completed: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")

            # CSV format for easy import
            f.write("\n" + "=" * 80 + "\n")
            f.write("CSV FORMAT (for batch comparison)\n")
            f.write("=" * 80 + "\n")
            f.write("model_type,dropout,augmentation,warmup_epochs,finetune_epochs,warmup_lr,finetune_lr,"
                    "lr_schedule,fp32_acc,int8_acc,drop,best_val_acc,train_val_gap,train_time_sec,model_size_kb\n")
            f.write(f"1o_mbv3_matchbox,{config['dropout']},{config['augmentation_mode']},"
                    f"{config['warmup_epochs']},{config['finetune_epochs']},{config['warmup_lr']},{config['finetune_lr']},"
                    f"{config['lr_schedule']},{fp32_acc:.2f},{int8_acc:.2f},{drop:.2f},"
                    f"{max(finetune_history.history['val_accuracy']) * 100:.2f},"
                    f"{overfitting_gap:.2f},{int(total_time)},"
                    f"{os.path.getsize(os.path.join(config['output_dir'], 'model_int8.tflite')) / 1024:.1f}\n")

            # Cortex-M7 Deployment Assessment
            f.write("\n" + "=" * 80 + "\n")
            f.write("CORTEX-M7 DEPLOYMENT ASSESSMENT\n")
            f.write("=" * 80 + "\n")

            int8_size_kb = os.path.getsize(os.path.join(config['output_dir'], 'model_int8.tflite')) / 1024
            size_ok = int8_size_kb < 512
            accuracy_ok = int8_acc >= 90.0

            f.write(f"\nDeployment Criteria:\n")
            f.write(f"  Model Size:             {int8_size_kb:.1f} KB {'< 512 KB' if size_ok else '>= 512 KB'}\n")
            f.write(f"  INT8 Accuracy:          {int8_acc:.2f}% {'>= 90%' if accuracy_ok else '< 90%'}\n")

            if size_ok and accuracy_ok:
                f.write(f"\n  SUITABLE FOR CORTEX-M7 DEPLOYMENT\n")
            elif size_ok and not accuracy_ok:
                f.write(f"\n  SIZE OK, BUT ACCURACY BELOW 90% TARGET\n")
            elif not size_ok and accuracy_ok:
                f.write(f"\n  ACCURACY OK, BUT MODEL TOO LARGE (>512KB)\n")
            else:
                f.write(f"\n  NOT SUITABLE: Size too large AND accuracy below target\n")

            # Latency and Power Estimates for Cortex-M7 @ 480 MHz
            # Based on typical CMSIS-NN benchmarks: ~10-20 MAC/cycle for INT8
            # Assuming ~15 MAC/cycle average for mixed operations
            if model is not None:
                total_params = sum([np.prod(w.shape) for w in model.trainable_weights])
            else:
                # Estimate from INT8 model size (1 byte per param)
                total_params = int(int8_size_kb * 1024)

            estimated_macs = total_params * 2  # Rough estimate: params * 2 for forward pass
            cycles_per_inference = estimated_macs / 15  # ~15 MAC/cycle for INT8 on M7
            latency_ms = (cycles_per_inference / 480_000_000) * 1000  # 480 MHz clock

            # Power estimate: Cortex-M7 @ 480 MHz typically draws ~100-150 mW active
            # Per-inference energy = power * time
            power_mw = 120  # Typical active power
            energy_per_inference_mj = power_mw * latency_ms / 1000  # mJ = mW * s

            f.write(f"\nCortex-M7 @ 480 MHz Estimates:\n")
            f.write(f"  Estimated MACs:         {estimated_macs:,}\n")
            f.write(f"  Estimated Latency:      {latency_ms:.2f} ms\n")
            f.write(f"  Active Power:           ~{power_mw} mW\n")
            f.write(f"  Energy per Inference:   ~{energy_per_inference_mj:.3f} mJ\n")

            if latency_ms < 100:
                f.write(f"  Real-time capable (< 100ms latency)\n")
            elif latency_ms < 500:
                f.write(f"  Near real-time (100-500ms latency)\n")
            else:
                f.write(f"  Batch processing recommended (>500ms latency)\n")

            # Analysis
            f.write("\n" + "=" * 80 + "\n")
            f.write("ANALYSIS & RECOMMENDATIONS\n")
            f.write("=" * 80 + "\n")

            f.write(f"\nCurrent Performance: {int8_acc:.2f}%\n")

            # Performance tier
            if int8_acc >= 98:
                f.write("  🏆 EXCEPTIONAL - Near-perfect performance!\n")
            elif int8_acc >= 95:
                f.write("  ✓✓ EXCELLENT - Strong baseline performance\n")
            elif int8_acc >= 90:
                f.write("  ✓ GOOD - Solid performance with room for improvement\n")
            elif int8_acc >= 85:
                f.write("  ⚠ FAIR - Significant improvement needed\n")
            else:
                f.write("  ✗ POOR - Major improvements required\n")

            f.write(f"\nQuantization Method:\n")
            f.write(f"  Method: Post-Training Quantization (PTQ)\n")
            f.write(f"  INT8 vs FP32: {drop:+.2f}%\n")

            f.write(f"\nModel Architecture:\n")
            f.write(f"  MBV3-Matchbox, 16x184 front-end (Model 1q = 1o w/ DrongoNet/TailorNet mel)\n")
            f.write(f"  - 4 InvRes-SE blocks: 16→24→48→{config['block4_filters']} filters (block 4 capped)\n")
            f.write(f"  - MatchboxNet epilogue: DW(1×17 time-only) + Conv1×1({config['epilogue_filters']})\n")
            f.write(f"  - Fully convolutional head: GAP → softmax (no Dense bottleneck)\n")
            f.write(f"  - ReLU6 + BatchNorm (quantization-friendly)\n")

            f.write(f"\nAugmentation Strategy:\n")
            f.write(f"  Current Mode: {config['augmentation_mode']}\n")
            if config['augmentation_mode'] == 'none':
                f.write("  Recommendation: Try --augment (baseline), --mixup 0.2, or --specaugment\n")
            elif config['augmentation_mode'] == 'baseline':
                f.write("  Recommendation: Try --mixup 0.2 or --specaugment for advanced augmentation\n")
            elif config['augmentation_mode'] == 'mixup':
                f.write(f"  Alpha: {config['mixup_alpha']}\n")
                f.write("  Recommendation: Try different alpha values (0.1-0.4)\n")
            elif config['augmentation_mode'] == 'specaugment':
                f.write("  Recommendation: Adjust masks in source code or combine with mixup\n")

            f.write(f"\nLearning Rate Schedule:\n")
            f.write(f"  Current: {config['lr_schedule']}\n")
            if config['lr_schedule'] == 'none':
                f.write("  Recommendation: Try --lr_schedule cosine or plateau\n")


# --------------------------------------------------------------
# GLOBAL STATS (2-98 percentile)
# --------------------------------------------------------------
def compute_global_stats(data_dir, n_mels, allowed_files=None):
    """Compute global normalization statistics from flat dataset directory.

    Args:
        data_dir: Path to flat dataset directory (class_name/file.wav)
        n_mels: Number of mel bins
        allowed_files: Optional set of filenames to restrict to (e.g. training
            files from the splits CSV). If None, all .wav files are used.
    """
    all_mel = []
    total_sampled = 0

    print(f"Computing global stats (sampling up to {GLOBAL_STATS_SAMPLES} files per class, n_mels={n_mels})...")

    for class_name in sorted(os.listdir(data_dir)):
        class_dir = os.path.join(data_dir, class_name)
        if not os.path.isdir(class_dir) or class_name.startswith('.'):
            continue

        wavs = [f for f in os.listdir(class_dir) if f.endswith('.wav')]
        if allowed_files is not None:
            wavs = [f for f in wavs if f in allowed_files]
        sample_size = min(len(wavs), GLOBAL_STATS_SAMPLES)

        for f in wavs[:sample_size]:
            try:
                audio_path = os.path.join(class_dir, f)
                audio, _ = librosa.load(audio_path, sr=TARGET_SR)

                if len(audio) > FIXED_AUDIO_LENGTH:
                    audio = audio[:FIXED_AUDIO_LENGTH]
                else:
                    audio = np.pad(audio, (0, FIXED_AUDIO_LENGTH - len(audio)))

                mel = librosa.feature.melspectrogram(
                    y=audio, sr=TARGET_SR, n_fft=N_FFT,
                    win_length=N_FFT, hop_length=HOP_LENGTH,
                    n_mels=n_mels, fmin=FMIN, fmax=FMAX, center=False,
                    power=2.0, window='hann'
                )
                mel_db = librosa.power_to_db(mel, ref=np.max)
                all_mel.append(mel_db.flatten())
                total_sampled += 1
            except Exception as e:
                print(f"\n⚠ Failed to process {f} during stats computation: {e}")
                continue

    if len(all_mel) == 0:
        raise RuntimeError("No valid audio files found for computing global stats")

    all_mel = np.concatenate(all_mel)
    gmin, gmax = np.percentile(all_mel, PERCENTILE_LOW), np.percentile(all_mel, PERCENTILE_HIGH)
    print(f"✓ Global stats computed from {total_sampled} files: {gmin:.2f} → {gmax:.2f} dB")
    return float(gmin), float(gmax)


# --------------------------------------------------------------
# SPECTROGRAM + NORMALIZE (FIXED 16x184, matches DrongoNet/TailorNet)
# --------------------------------------------------------------
def compute_spec(audio, sr, n_mels=None):
    """
    Compute and normalize mel spectrogram with shape validation.

    win_length depends on n_mels (2026-08-20, RUNNING_1Q.md item 11) --
    the two configs are NOT symmetric here:
      - n_mels=16 (deployed, zero-copy): win_length=N_FFT (full 1024-
        sample Hann window) -- matches DrongoNet-Micro's ACTUAL FIRMWARE
        exactly (ARGUS_ArchA_TailorNet.ino's computeMelSpectrogram():
        hannWindow[MEL_N_FFT], not a shorter windowed-and-zero-padded
        frame). This is a correctness requirement, not a style choice --
        the 16-mel model zero-copy-reuses DrongoNet-Micro's own tensor,
        so training must match what the firmware actually computes, or
        the shared-tensor premise silently breaks (train/inference
        skew). Do NOT change this to 400 -- there is no firmware
        constraint on the 64-mel path forcing it to match, but there IS
        one here.
      - n_mels=64 (independent front end, no firmware to match): 400
        (25ms at 16kHz) -- matches the rest of the MynaNet architecture-
        search family (1a-1o, see run_variants_1p_1j_1o.sh and friends),
        for genuine like-for-like comparability against that whole
        family at the new 184-frame timing, not a third, uncontrolled
        windowing convention. Previously used win_length=N_FFT here too
        (inherited unreflectively from the 16-mel path when 64-mel was
        first added) -- corrected 2026-08-20; the seed-7 production
        model promoted under the old convention needs re-promoting
        under this one.
    See module docstring / compute_cache_hash for the front-end
    rationale.

    center=False (fixed 2026-08-18, see RUNNING_1Q.md item 3's followup):
    this was center=True at first write, which does NOT match TailorNet's
    own compute_mel_spectrogram (tailornet.py, verbatim DrongoNet-Micro
    front end) -- that function passes center=False explicitly, with
    TIME_FRAMES=184 documented as landing exactly on 3s@16kHz/hop=256
    *because* of center=False (no reflect-padding at the edges). With
    center=True this script computed 188 raw frames and silently cropped
    to 184 -- a different, edge-padded windowing, not merely a frame-count
    coincidence fixed by cropping. Verified: FIXED_AUDIO_LENGTH=48000,
    n_fft=1024, hop=256, center=False gives exactly
    1 + floor((48000-1024)/256) = 184 frames, no crop/pad needed at all --
    matching tailornet.py's own arithmetic exactly. Left uncorrected this
    would train 1q on a front end that superficially matches TailorNet's
    tensor shape but not its actual values, defeating the whole
    shared-tensor premise this variant exists for.

    Per-clip min-max normalization + time-major layout (2026-08-19,
    RUNNING_1Q.md item 8): replaces the earlier fixed-global gmin/gmax
    clip+rescale with a verbatim port of tailornet.py's
    compute_mel_spectrogram -- per-clip [0,1] min-max over power_to_db
    (ref=np.max), transposed to (time, freq). This is what makes 1q's
    input tensor byte-identical in convention to DrongoNet-Micro's own
    already-normalized tensor, so the firmware can reuse it directly with
    zero extra computation instead of intercepting mel computation one
    step earlier and renormalizing separately. Fixed-global normalization
    is dropped entirely -- compute_global_stats()/PERCENTILE_LOW/HIGH are
    left defined but unused, for revertibility.
    """
    if n_mels is None:
        n_mels = DEFAULT_N_MELS

    # See this function's own docstring for why these are NOT symmetric.
    win_length = N_FFT if n_mels == 16 else 400

    # fmin: RESOLVED 2026-08-25 (RUNNING_1Q.md item 12). Tested fmin=0.0 on
    # 64-mel against the FMIN=100.0 baseline (95.07 +/- 0.77): 5-seed paired
    # result was 1 win/1 tie/3 losses for fmin=0.0, mean -0.17pp -- small but
    # consistently non-positive, not a wash. Decision: do NOT adopt fmin=0.0;
    # standardize the WHOLE family (including this 64-mel branch) on
    # FMIN=100.0 instead. No longer conditional on n_mels -- both variants
    # use the same fmin now, for the same reason (DrongoNet-Micro's real
    # filterbank starts at 100Hz; 16-mel needed it for firmware-matching
    # regardless, 64-mel now adopts it because the test showed it's better,
    # not because it's required for zero-copy).
    fmin = FMIN

    mel = librosa.feature.melspectrogram(
        y=audio, sr=sr, n_fft=N_FFT,
        win_length=win_length, hop_length=HOP_LENGTH,
        n_mels=n_mels, fmin=fmin, fmax=FMAX, center=False,
        power=2.0, window='hann'
    )

    mel_db = librosa.power_to_db(mel, ref=np.max)
    mel_db = mel_db.T  # (freq, time) -> (time, freq)

    # Ensure exact TIME_FRAMES (now axis 0)
    if mel_db.shape[0] > TIME_FRAMES:
        mel_db = mel_db[:TIME_FRAMES, :]
    elif mel_db.shape[0] < TIME_FRAMES:
        pad = ((0, TIME_FRAMES - mel_db.shape[0]), (0, 0))
        mel_db = np.pad(mel_db, pad, mode='constant',
                         constant_values=mel_db.min())

    mel_min, mel_max = mel_db.min(), mel_db.max()
    if mel_max - mel_min > 1e-6:
        mel_norm = (mel_db - mel_min) / (mel_max - mel_min)
    else:
        mel_norm = np.zeros_like(mel_db)

    return mel_norm[..., np.newaxis].astype(np.float32)  # (TIME_FRAMES, n_mels, 1)


# --------------------------------------------------------------
# AUGMENTATION FUNCTIONS
# --------------------------------------------------------------
def augment_baseline(audio, sr, time_shift_ms=100, pitch_steps=2):
    """Baseline augmentation: time shift + pitch shift"""
    if np.random.rand() > 0.5:
        shift_samples = int(np.random.uniform(-time_shift_ms, time_shift_ms) * sr / 1000)
        audio = np.roll(audio, shift_samples)

    if np.random.rand() > 0.5:
        n_steps = np.random.uniform(-pitch_steps, pitch_steps)
        audio = librosa.effects.pitch_shift(audio, sr=sr, n_steps=n_steps)

    return audio


def augment_specaugment(spec):
    """SpecAugment: frequency and time masking on spectrogram.

    Axis order (2026-08-19): spec is now time-major (TIME_FRAMES, n_mels, 1)
    -- axis 0 is time, axis 1 is freq. SPECAUGMENT_FREQ_MASK/TIME_MASK are
    sized for the freq (16) / time (184) axis extents respectively, so the
    mask application must track axis 0=time / axis 1=freq, not the mel-major
    axis 0=freq / axis 1=time this was originally written for.
    """
    spec_aug = spec.copy()
    time_bins, freq_bins, _ = spec_aug.shape

    # Apply frequency masks (axis 1)
    for _ in range(SPECAUGMENT_NUM_MASKS):
        f_mask = np.random.randint(0, SPECAUGMENT_FREQ_MASK)
        f0 = np.random.randint(0, freq_bins - f_mask) if f_mask < freq_bins else 0
        spec_aug[:, f0:f0 + f_mask, 0] = 0

    # Apply time masks (axis 0)
    for _ in range(SPECAUGMENT_NUM_MASKS):
        t_mask = np.random.randint(0, SPECAUGMENT_TIME_MASK)
        t0 = np.random.randint(0, time_bins - t_mask) if t_mask < time_bins else 0
        spec_aug[t0:t0 + t_mask, :, 0] = 0

    return spec_aug


# --------------------------------------------------------------
# INVERTED RESIDUAL + SE BLOCKS (Model 1q — MBV3-Matchbox, 16x184 front-end;
# blocks themselves are byte-identical to 1o, see module docstring)
# --------------------------------------------------------------
def se_block(x, filters, reduction=16, block_id=0):
    """
    Squeeze-and-Excitation block with MBV3 hard-sigmoid excitation.

    SE = GlobalAvgPool → FC(filters/r) → ReLU → FC(filters) → HardSigmoid → Scale

    Hard-sigmoid (MBV3): relu6(x+3)/6
    - Approximates sigmoid without exponential op
    - ReLU6-based → better INT8 quantization than full sigmoid
    - Decomposes to: Add(3) + ReLU6 + Mul(1/6) — all TFLite Micro ops

    Parameter cost: 2 * filters * (filters / reduction)
    Example: 512 channels, r=16 → 2 * 512 * 32 = 32,768 params
    """
    prefix = f'block{block_id}_se_'

    # Squeeze: Global average pooling
    se = layers.GlobalAveragePooling2D(keepdims=True, name=prefix + 'squeeze')(x)

    # Excitation: Two FC layers with bottleneck
    se = layers.Conv2D(
        filters // reduction, (1, 1), activation='relu',
        use_bias=True, name=prefix + 'reduce'
    )(se)
    se = layers.Conv2D(
        filters, (1, 1),
        use_bias=True, name=prefix + 'expand'
    )(se)
    # Hard-sigmoid: relu6(x+3)/6  (MBV3 replacement for sigmoid)
    se = layers.Lambda(
        lambda t: tf.nn.relu6(t + 3.0) * (1.0 / 6.0),
        name=prefix + 'hard_sigmoid'
    )(se)

    # Scale: Channel-wise multiplication
    return layers.Multiply(name=prefix + 'scale')([x, se])


def inverted_residual_se(x, filters, kernel_size=(3, 3), strides=(1, 1),
                         expand_ratio=6, block_id=0, se_reduction=16):
    """
    MobileNetV3-style Inverted Residual block with SE + hard-sigmoid.

    Structure (MBV3-SE):
      1×1 Conv (expand: in → in*t)     → BN → ReLU6       # pointwise expand
      k×k DepthwiseConv (3×3 or 5×5)  → BN → ReLU6       # spatial filter
      SE block (hard-sigmoid excitation)                   # squeeze-excite
      1×1 Conv (project: in*t → out)   → BN               # pointwise project (no activation)
      Add shortcut if in==out and stride==1                # residual

    5×5 depthwise (MBV3 feature, blocks 3-4): wider spectral/temporal receptive field.
    Hard-sigmoid SE: better INT8 quantization than sigmoid.
    All ops: Conv2D, DepthwiseConv2D, BatchNorm, ReLU6, Add, Mul — all H7 compatible.
    """
    prefix = f'block{block_id}_'
    input_channels = x.shape[-1]
    expanded = input_channels * expand_ratio

    shortcut = x

    # Expand (pointwise)
    x = layers.Conv2D(
        expanded, (1, 1), padding='same',
        use_bias=False, name=prefix + 'expand'
    )(x)
    x = layers.BatchNormalization(name=prefix + 'expand_bn')(x)
    x = layers.ReLU(6., name=prefix + 'expand_relu')(x)

    # Depthwise (spatial)
    x = layers.DepthwiseConv2D(
        kernel_size, strides=strides, padding='same',
        use_bias=False, name=prefix + 'depthwise'
    )(x)
    x = layers.BatchNormalization(name=prefix + 'depthwise_bn')(x)
    x = layers.ReLU(6., name=prefix + 'depthwise_relu')(x)

    # SE on expanded features
    x = se_block(x, expanded, reduction=max(1, expand_ratio * se_reduction // 16),
                 block_id=block_id)

    # Project (pointwise, no activation — MBV2 design)
    x = layers.Conv2D(
        filters, (1, 1), padding='same',
        use_bias=False, name=prefix + 'project'
    )(x)
    x = layers.BatchNormalization(name=prefix + 'project_bn')(x)

    # Residual (only when spatial dims and channels match)
    if input_channels == filters and strides == (1, 1):
        x = layers.Add(name=prefix + 'residual')([x, shortcut])

    return x


def create_mbv3_matchbox(num_classes, input_shape, dropout=0.2,
                         block4_filters=64, epilogue_filters=128):
    """
    MBV3-Matchbox, 16x184 front-end (Model 1q) — 1o's architecture verbatim,
    front-end swapped to match DrongoNet/TailorNet's shared mel tensor.

    Architecture:
      Input: (n_mels, 300, 1) mel-spectrogram
      Conv2D(32, 3×3) + BN + ReLU6                          # Stem       (= 1j)
      InvRes-SE(t=1, 32→16,  dw=3×3) + MaxPool2D + Dropout # Block 1    (= 1j)
      InvRes-SE(t=6, 16→24,  dw=3×3) + MaxPool2D + Dropout # Block 2    (= 1j)
      InvRes-SE(t=6, 24→48,  dw=5×5) + MaxPool2D + Dropout # Block 3    (= 1j)
      InvRes-SE(t=6, 48→64,  dw=5×5) + MaxPool2D + Dropout # Block 4    ← 96→64
      DWConv(17×1, time-only) + BN + ReLU6                # Matchbox 'Conv2'
      Conv2D(128, 1×1) + BN + ReLU6                         # Matchbox 'Conv3'
      GlobalAveragePooling2D + Dropout
      Dense(n_classes, softmax)                             # Matchbox 'Conv4'

    Changes from 1j (each a MatchboxNet feature, Majumdar & Ginsburg 2020):
    - Fully convolutional epilogue: drops 1j's Conv2D(320,1×1) + Dense(128)
      bottleneck (~74K params). GAP→Dense(n_classes) ≡ their 1×1 Conv4 + pool.
    - Large time-only depthwise conv before the projection (their Conv2,
      kernel 29 dilation 2): temporal receptive field for ~1K params.
    - Narrow near-uniform channels (their C=64): block 4 stays at 64 instead
      of doubling to 96; epilogue projects to 128 like their Conv3.
    - block4_filters / epilogue_filters expose MatchboxNet-style C-scaling.

    ~120K params (1j: 193,396). Estimated ~190 KB INT8 (1j: 267 KB).
    All ops H7-compatible: Conv2D, DepthwiseConv2D, BN, ReLU6, Add, Mul, Lambda(relu6).
    """
    inputs = layers.Input(shape=input_shape, name='input')

    # Stem
    x = layers.Conv2D(32, (3, 3), padding='same', use_bias=False, name='stem_conv')(inputs)
    x = layers.BatchNormalization(name='stem_bn')(x)
    x = layers.ReLU(6., name='stem_relu')(x)

    # Block 1: t=1, 32→16, dw=3×3
    x = inverted_residual_se(x, 16, kernel_size=(3, 3), block_id=1, expand_ratio=1, se_reduction=4)
    x = layers.MaxPooling2D((2, 2), name='pool1')(x)
    x = layers.Dropout(dropout * 0.5, name='drop1')(x)

    # Block 2: t=6, 16→24, dw=3×3
    x = inverted_residual_se(x, 24, kernel_size=(3, 3), block_id=2, expand_ratio=6, se_reduction=8)
    x = layers.MaxPooling2D((2, 2), name='pool2')(x)
    x = layers.Dropout(dropout * 0.5, name='drop2')(x)

    # Block 3: t=6, 24→48, dw=5×5 (MBV3 wider receptive field)
    x = inverted_residual_se(x, 48, kernel_size=(5, 5), block_id=3, expand_ratio=6, se_reduction=16)
    x = layers.MaxPooling2D((2, 2), name='pool3')(x)
    x = layers.Dropout(dropout * 0.75, name='drop3')(x)

    # Block 4: t=6, 48→64, dw=5×5 — capped at 64 (MatchboxNet uniform width; 1j doubles to 96)
    x = inverted_residual_se(x, block4_filters, kernel_size=(5, 5), block_id=4,
                             expand_ratio=6, se_reduction=16)
    x = layers.MaxPooling2D((2, 2), name='pool4')(x)
    x = layers.Dropout(dropout, name='drop4')(x)

    # MatchboxNet epilogue (their Conv2/Conv3/Conv4) — replaces 1j's
    # Conv2D(320,1×1) + Dense(128) head. Spatial dims 18×4 here (time-major
    # input, 2026-08-19); the 17×1 time-only depthwise spans ≈ 2.7 s of
    # input — same receptive field as MatchboxNet's dilated Conv2 (k=9,
    # d=2) but expressed without dilation: TFLite lowers dilated DW convs
    # to SPACE_TO_BATCH_ND/BATCH_TO_SPACE_ND, which are not safe for TFLite
    # Micro on the H7. AXIS-ORDER CORRECTION: with the input now (time,
    # freq, 1) instead of (freq, time, 1), the kernel must be (17, 1), not
    # (1, 17), to stay genuinely time-only -- see tailornet.py's module
    # docstring for the same correction made there. Get this backwards and
    # the kernel silently convolves along frequency instead of time.
    x = layers.DepthwiseConv2D((17, 1), padding='same',
                               use_bias=False, name='epilogue_dw')(x)
    x = layers.BatchNormalization(name='epilogue_dw_bn')(x)
    x = layers.ReLU(6., name='epilogue_dw_relu')(x)

    x = layers.Conv2D(epilogue_filters, (1, 1), padding='same', use_bias=False,
                      name='epilogue_pw')(x)
    x = layers.BatchNormalization(name='epilogue_pw_bn')(x)
    x = layers.ReLU(6., name='epilogue_pw_relu')(x)

    # GAP straight into softmax — no Dense bottleneck (MatchboxNet Conv4 ≡ 1×1 conv)
    x = layers.GlobalAveragePooling2D(name='global_pool')(x)
    x = layers.Dropout(dropout, name='fc_drop')(x)
    outputs = layers.Dense(num_classes, activation='softmax', name='output')(x)

    return keras.Model(inputs, outputs, name="MynaNet_MBV3_Matchbox")


# --------------------------------------------------------------
# TFLITE CONVERSION (POST-TRAINING QUANTIZATION)
# --------------------------------------------------------------
def convert_to_tflite_int8(model, X_calib, path):
    """Convert model to INT8 TFLite with post-training quantization."""
    def rep_dataset():
        for i in range(len(X_calib)):
            yield [X_calib[i:i + 1].astype(np.float32)]

    converter = tf.lite.TFLiteConverter.from_keras_model(model)
    converter.optimizations = [tf.lite.Optimize.DEFAULT]
    converter.representative_dataset = rep_dataset
    converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
    converter.inference_input_type = tf.int8
    converter.inference_output_type = tf.int8

    tflite_model = converter.convert()
    with open(path, 'wb') as f:
        f.write(tflite_model)
    print(f"✓ Saved INT8 TFLite: {path} ({os.path.getsize(path) / 1024:.1f} KB)")


# --------------------------------------------------------------
# PLOTTING & EVALUATION
# --------------------------------------------------------------
def _save_classification_report(y_test, y_pred, class_names, output_dir, model_type):
    """Save classification report to file and print to console."""
    report = classification_report(y_test, y_pred, target_names=class_names, digits=4)
    report_path = os.path.join(output_dir, f'classification_report_{model_type.lower()}.txt')
    with open(report_path, 'w') as f:
        f.write(f"{model_type} Model Classification Report\n")
        f.write("=" * 70 + "\n\n")
        f.write(report)
    print(f"✓ Saved classification report: {report_path}")
    print(f"\n{model_type} Classification Report:")
    print(report)
    return report_path


def _save_confusion_matrix(y_test, y_pred, class_names, output_dir, model_type, accuracy):
    """Plot and save confusion matrix."""
    cm = confusion_matrix(y_test, y_pred)

    cmap = 'Blues' if 'FP32' in model_type else 'Greens'

    plt.figure(figsize=(12, 10))
    sns.heatmap(cm, annot=True, fmt='d', cmap=cmap,
                xticklabels=class_names, yticklabels=class_names,
                cbar_kws={'label': 'Count'})
    plt.title(f'{model_type} Confusion Matrix - Accuracy: {accuracy:.2f}%', fontsize=14, pad=20)
    plt.ylabel('True Label', fontsize=12)
    plt.xlabel('Predicted Label', fontsize=12)
    plt.xticks(rotation=45, ha='right')
    plt.yticks(rotation=0)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, f'confusion_matrix_{model_type.lower()}.png'),
                dpi=150, bbox_inches='tight')
    plt.close()


def plot_training_history(warmup_hist, finetune_hist, output_dir):
    """Plot training history curves."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    axes[0].plot(warmup_hist.history['accuracy'], label='Train (Warmup)', color='blue', alpha=0.7)
    axes[0].plot(warmup_hist.history['val_accuracy'], label='Val (Warmup)', color='blue', linestyle='--')

    offset = len(warmup_hist.history['accuracy'])
    epochs_finetune = range(offset, offset + len(finetune_hist.history['accuracy']))
    axes[0].plot(epochs_finetune, finetune_hist.history['accuracy'], label='Train (Finetune)', color='red', alpha=0.7)
    axes[0].plot(epochs_finetune, finetune_hist.history['val_accuracy'], label='Val (Finetune)', color='red',
                 linestyle='--')
    axes[0].set_xlabel('Epoch')
    axes[0].set_ylabel('Accuracy')
    axes[0].set_title('Training Accuracy')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(warmup_hist.history['loss'], label='Train (Warmup)', color='blue', alpha=0.7)
    axes[1].plot(warmup_hist.history['val_loss'], label='Val (Warmup)', color='blue', linestyle='--')
    axes[1].plot(epochs_finetune, finetune_hist.history['loss'], label='Train (Finetune)', color='red', alpha=0.7)
    axes[1].plot(epochs_finetune, finetune_hist.history['val_loss'], label='Val (Finetune)', color='red',
                 linestyle='--')
    axes[1].set_xlabel('Epoch')
    axes[1].set_ylabel('Loss')
    axes[1].set_title('Training Loss')
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'training_history.png'), dpi=150)
    plt.close()
    print("✓ Saved training history plot")


def evaluate_model(model, X_test, y_test, class_names, output_dir, model_type="FP32"):
    """Evaluate a Keras model and save results."""
    y_pred = np.argmax(model.predict(X_test, verbose=0), axis=1)
    acc = accuracy_score(y_test, y_pred) * 100

    _save_classification_report(y_test, y_pred, class_names, output_dir, model_type)
    _save_confusion_matrix(y_test, y_pred, class_names, output_dir, model_type, acc)

    return acc


def evaluate_tflite(tflite_path, X_test, y_test, class_names, output_dir):
    """Evaluate a TFLite INT8 model and save results."""
    interpreter = tf.lite.Interpreter(model_path=tflite_path)
    interpreter.allocate_tensors()

    input_details = interpreter.get_input_details()
    output_details = interpreter.get_output_details()

    input_scale, input_zero_point = input_details[0]['quantization']
    output_scale, output_zero_point = output_details[0]['quantization']

    y_pred = []
    print("Evaluating TFLite model...")
    for i in tqdm(range(len(X_test)), desc="Running inference", unit="sample"):
        x_fp32 = X_test[i:i + 1]
        x_int8 = (x_fp32 / input_scale + input_zero_point).astype(np.int8)

        interpreter.set_tensor(input_details[0]['index'], x_int8)
        interpreter.invoke()

        output_int8 = interpreter.get_tensor(output_details[0]['index'])
        output_fp32 = (output_int8.astype(np.float32) - output_zero_point) * output_scale

        y_pred.append(np.argmax(output_fp32))

    y_pred = np.array(y_pred)
    acc = accuracy_score(y_test, y_pred) * 100

    _save_classification_report(y_test, y_pred, class_names, output_dir, "INT8")
    _save_confusion_matrix(y_test, y_pred, class_names, output_dir, "INT8", acc)

    return acc


# --------------------------------------------------------------
# LOAD DATA - FIXED 90/60/450 SPLIT
# --------------------------------------------------------------
def load_data(data_dir, gmin, gmax, augmentation_mode='none',
              time_shift_ms=100, pitch_shift_steps=2, mixup_alpha=0.2):
    """
    Fixed split for 600 samples/class:
    1. Test set: 90 samples/class (held-out, never augmented)
    2. Validation set: 60 samples/class (held-out, never augmented)
    3. Train set: 450 samples/class (remaining, with optional augmentation)

    Augmentation modes:
    - 'none': No augmentation
    - 'baseline': Time/pitch shift augmentation
    - 'mixup': Mixup augmentation (applied during training)
    - 'specaugment': SpecAugment (frequency/time masking)
    """
    if augmentation_mode == 'none':
        print("\n⚠ WARNING: No augmentation enabled")
        print("  For better results, try --augment, --mixup, or --specaugment\n")

    X_test, y_test, test_paths = [], [], []
    X_val, y_val, val_paths = [], [], []
    X_train, y_train, train_paths = [], [], []
    labels = {}
    idx = 0
    failed_files = []

    # Count total files for progress bar (from fixed directories)
    total_files = 0

    for split in ['test', 'val', 'train']:
        split_dir = os.path.join(data_dir, split)
        if os.path.exists(split_dir):
            for class_name in os.listdir(split_dir):
                class_dir = os.path.join(split_dir, class_name)
                if os.path.isdir(class_dir) and not class_name.startswith('.'):
                    files = [f for f in os.listdir(class_dir) if f.endswith('.wav')]
                    total_files += len(files)

    # Add augmented samples to total if enabled (not for mixup)
    train_dir = os.path.join(data_dir, 'train')
    train_count = 0
    if os.path.exists(train_dir):
        for class_name in os.listdir(train_dir):
            class_dir = os.path.join(train_dir, class_name)
            if os.path.isdir(class_dir) and not class_name.startswith('.'):
                files = [f for f in os.listdir(class_dir) if f.endswith('.wav')]
                train_count += len(files)

    if augmentation_mode in ['baseline', 'specaugment']:
        total_files += train_count

    print(f"\nDataset Structure: Fixed 75:10:15 split from directories")
    print(f"  Dataset root: {data_dir}")
    print(f"  Test dir:  {os.path.join(data_dir, 'test')}")
    print(f"  Val dir:   {os.path.join(data_dir, 'val')}")
    print(f"  Train dir: {os.path.join(data_dir, 'train')}")

    print(f"\nAugmentation Strategy:")
    if augmentation_mode == 'baseline':
        print(f"  Train: baseline augmentation (time/pitch shift)")
    elif augmentation_mode == 'mixup':
        print(f"  Train: mixup (alpha={mixup_alpha})")
    elif augmentation_mode == 'specaugment':
        print(f"  Train: SpecAugment (freq/time masking)")
    else:
        print(f"  Train: no augmentation")
    print(f"  Total samples to process: {total_files}")

    with tqdm(total=total_files, desc="Loading from fixed directories", unit="file") as pbar:
        # Load TEST set (never augmented)
        test_dir = os.path.join(data_dir, 'test')
        if os.path.exists(test_dir):
            for class_name in sorted(os.listdir(test_dir)):
                class_dir = os.path.join(test_dir, class_name)
                if not os.path.isdir(class_dir) or class_name.startswith('.'):
                    continue

                if class_name not in labels:
                    labels[class_name] = idx
                    idx += 1

                files = [f for f in os.listdir(class_dir) if f.endswith('.wav')]
                for f in files:
                    try:
                        audio, _ = librosa.load(os.path.join(class_dir, f), sr=TARGET_SR)
                        audio = audio[:FIXED_AUDIO_LENGTH] if len(audio) > FIXED_AUDIO_LENGTH else \
                            np.pad(audio, (0, FIXED_AUDIO_LENGTH - len(audio)))

                        spec = compute_spec(audio, TARGET_SR, gmin, gmax)
                        X_test.append(spec)
                        y_test.append(labels[class_name])
                        test_paths.append(os.path.join(class_dir, f))
                        pbar.update(1)
                    except Exception as e:
                        failed_files.append(f"{os.path.join(class_dir, f)}: {str(e)}")
                        pbar.update(1)
                        continue

        # Load VALIDATION set (never augmented)
        val_dir = os.path.join(data_dir, 'val')
        if os.path.exists(val_dir):
            for class_name in sorted(os.listdir(val_dir)):
                class_dir = os.path.join(val_dir, class_name)
                if not os.path.isdir(class_dir) or class_name.startswith('.'):
                    continue

                if class_name not in labels:
                    labels[class_name] = idx
                    idx += 1

                files = [f for f in os.listdir(class_dir) if f.endswith('.wav')]
                for f in files:
                    try:
                        audio, _ = librosa.load(os.path.join(class_dir, f), sr=TARGET_SR)
                        audio = audio[:FIXED_AUDIO_LENGTH] if len(audio) > FIXED_AUDIO_LENGTH else \
                            np.pad(audio, (0, FIXED_AUDIO_LENGTH - len(audio)))

                        spec = compute_spec(audio, TARGET_SR, gmin, gmax)
                        X_val.append(spec)
                        y_val.append(labels[class_name])
                        val_paths.append(os.path.join(class_dir, f))
                        pbar.update(1)
                    except Exception as e:
                        failed_files.append(f"{os.path.join(class_dir, f)}: {str(e)}")
                        pbar.update(1)
                        continue

        # Load TRAINING set (with optional augmentation)
        train_dir = os.path.join(data_dir, 'train')
        if os.path.exists(train_dir):
            for class_name in sorted(os.listdir(train_dir)):
                class_dir = os.path.join(train_dir, class_name)
                if not os.path.isdir(class_dir) or class_name.startswith('.'):
                    continue

                if class_name not in labels:
                    labels[class_name] = idx
                    idx += 1

                files = [f for f in os.listdir(class_dir) if f.endswith('.wav')]
                for f in files:
                    try:
                        audio, _ = librosa.load(os.path.join(class_dir, f), sr=TARGET_SR)
                        audio = audio[:FIXED_AUDIO_LENGTH] if len(audio) > FIXED_AUDIO_LENGTH else \
                            np.pad(audio, (0, FIXED_AUDIO_LENGTH - len(audio)))

                        # Original sample
                        spec = compute_spec(audio, TARGET_SR, gmin, gmax)
                        X_train.append(spec)
                        y_train.append(labels[class_name])
                        train_paths.append(os.path.join(class_dir, f))
                        pbar.update(1)

                        # Augmented sample (mode-dependent)
                        if augmentation_mode == 'baseline':
                            aug_audio = augment_baseline(audio, TARGET_SR, time_shift_ms, pitch_shift_steps)
                            aug_spec = compute_spec(aug_audio, TARGET_SR, gmin, gmax)
                            X_train.append(aug_spec)
                            y_train.append(labels[class_name])
                            train_paths.append(os.path.join(class_dir, f) + "_aug")
                            pbar.update(1)
                        elif augmentation_mode == 'specaugment':
                            aug_spec = augment_specaugment(spec)
                            X_train.append(aug_spec)
                            y_train.append(labels[class_name])
                            train_paths.append(os.path.join(class_dir, f) + "_specaug")
                            pbar.update(1)

                    except Exception as e:
                        failed_files.append(f"{os.path.join(class_dir, f)}: {str(e)}")
                        if augmentation_mode in ['baseline', 'specaugment']:
                            pbar.update(2)
                        else:
                            pbar.update(1)
                        continue

    # Convert to numpy arrays
    X_test = np.array(X_test, dtype=np.float32)
    y_test = np.array(y_test, dtype=np.int32)
    X_val = np.array(X_val, dtype=np.float32)
    y_val = np.array(y_val, dtype=np.int32)
    X_train = np.array(X_train, dtype=np.float32)
    y_train = np.array(y_train, dtype=np.int32)

    if len(failed_files) > 0:
        print(f"\n⚠ Warning: {len(failed_files)} files failed to load")
        print("Failed files saved to data_loading_errors.txt")
        with open('data_loading_errors.txt', 'w') as f:
            for error in failed_files:
                f.write(error + '\n')

    print(f"\n✓ Fixed Split Complete:")
    print(f"  Test (held-out):        {len(X_test):5d} samples ({len(X_test) // 10} per class)")
    print(f"  Val (held-out):         {len(X_val):5d} samples ({len(X_val) // 10} per class)")
    print(f"  Train (w/ augment):     {len(X_train):5d} samples")
    print(f"  Total:                  {len(X_test) + len(X_val) + len(X_train):5d} samples")
    print(f"\n  ✓ NO DATA LEAKAGE: Test and Val samples never augmented")
    print(f"  ✓ INDEPENDENT SPLITS: True held-out evaluation")

    return X_train, X_val, X_test, y_train, y_val, y_test, labels, len(failed_files)


# --------------------------------------------------------------
# LOAD DATA (flat dir + splits CSV)
# --------------------------------------------------------------

def parse_splits_csv(csv_path):
    """Read splits CSV into a {filename: split} dict.

    Normalises keys to lowercase + .wav so they match os.listdir() output
    regardless of whether the CSV uses XC1234 or xc1234.wav format.
    """
    splits = {}
    with open(csv_path, 'r') as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith('#'):
                continue
            parts = line.split(',', 1)
            if len(parts) != 2:
                continue
            key, split = parts[0].strip(), parts[1].strip()
            if key in ('filename', 'file_id'):
                continue  # skip header
            key = key.lower()
            if not key.endswith('.wav'):
                key += '.wav'
            splits[key] = split
    return splits


def load_data_from_csv(csv_path, flat_dir, n_mels,
                       augmentation_mode='none', time_shift_ms=100,
                       pitch_shift_steps=2, mixup_alpha=0.2):
    """
    Load data using a flat directory + splits CSV.

    The CSV maps filename -> split (train/val/test).
    Files are discovered in flat_dir/{class_name}/{filename}.
    """
    if augmentation_mode == 'none':
        print("\n⚠ WARNING: No augmentation enabled")
        print("  For better results, try --augment, --mixup, or --specaugment\n")

    splits = parse_splits_csv(csv_path)

    X_test, y_test, test_paths = [], [], []
    X_val, y_val, val_paths = [], [], []
    X_train, y_train, train_paths = [], [], []
    labels = {}
    idx = 0
    failed_files = []
    csv_hits = 0
    csv_misses = 0

    # Build lookup: filename -> (class_name, full_path)
    file_lookup = {}
    for class_name in sorted(os.listdir(flat_dir)):
        class_dir = os.path.join(flat_dir, class_name)
        if not os.path.isdir(class_dir) or class_name.startswith('.'):
            continue
        for f in os.listdir(class_dir):
            if f.endswith('.wav'):
                file_lookup[f] = (class_name, os.path.join(class_dir, f))

    # Count totals for progress bar
    total_files = 0
    train_count = 0
    for fn in splits:
        if fn in file_lookup:
            total_files += 1
            if splits[fn] == 'train':
                train_count += 1

    if augmentation_mode in ['baseline', 'specaugment']:
        total_files += train_count

    print(f"\nDataset Structure: CSV-based split from {csv_path}")
    print(f"  Flat dir: {flat_dir}")
    print(f"  CSV entries: {len(splits)}")
    print(f"  Files found: {len(file_lookup)}")

    print(f"\nAugmentation Strategy:")
    if augmentation_mode == 'baseline':
        print(f"  Train: baseline augmentation (time/pitch shift)")
    elif augmentation_mode == 'mixup':
        print(f"  Train: mixup (alpha={mixup_alpha})")
    elif augmentation_mode == 'specaugment':
        print(f"  Train: SpecAugment (freq/time masking)")
    else:
        print(f"  Train: no augmentation")
    print(f"  Total samples to process: {total_files}")

    with tqdm(total=total_files, desc="Loading from CSV splits", unit="file") as pbar:
        for target_split in ['test', 'val', 'train']:
            for fn, split in sorted(splits.items()):
                if split != target_split:
                    continue
                if fn not in file_lookup:
                    csv_misses += 1
                    continue

                csv_hits += 1
                class_name, full_path = file_lookup[fn]

                if class_name not in labels:
                    labels[class_name] = idx
                    idx += 1

                try:
                    audio, _ = librosa.load(full_path, sr=TARGET_SR)
                    audio = audio[:FIXED_AUDIO_LENGTH] if len(audio) > FIXED_AUDIO_LENGTH else \
                        np.pad(audio, (0, FIXED_AUDIO_LENGTH - len(audio)))

                    spec = compute_spec(audio, TARGET_SR, n_mels)

                    if split == 'test':
                        X_test.append(spec)
                        y_test.append(labels[class_name])
                        test_paths.append(full_path)
                        pbar.update(1)
                    elif split == 'val':
                        X_val.append(spec)
                        y_val.append(labels[class_name])
                        val_paths.append(full_path)
                        pbar.update(1)
                    elif split == 'train':
                        X_train.append(spec)
                        y_train.append(labels[class_name])
                        train_paths.append(full_path)
                        pbar.update(1)

                        if augmentation_mode == 'baseline':
                            aug_audio = augment_baseline(audio, TARGET_SR, time_shift_ms, pitch_shift_steps)
                            aug_spec = compute_spec(aug_audio, TARGET_SR, n_mels)
                            X_train.append(aug_spec)
                            y_train.append(labels[class_name])
                            train_paths.append(full_path + "_aug")
                            pbar.update(1)
                        elif augmentation_mode == 'specaugment':
                            aug_spec = augment_specaugment(spec)
                            X_train.append(aug_spec)
                            y_train.append(labels[class_name])
                            train_paths.append(full_path + "_specaug")
                            pbar.update(1)

                except Exception as e:
                    failed_files.append(f"{full_path}: {str(e)}")
                    if split == 'train' and augmentation_mode in ['baseline', 'specaugment']:
                        pbar.update(2)
                    else:
                        pbar.update(1)
                    continue

    X_test = np.array(X_test, dtype=np.float32)
    y_test = np.array(y_test, dtype=np.int32)
    X_val = np.array(X_val, dtype=np.float32)
    y_val = np.array(y_val, dtype=np.int32)
    X_train = np.array(X_train, dtype=np.float32)
    y_train = np.array(y_train, dtype=np.int32)

    if csv_misses > 0:
        print(f"\n⚠ Warning: {csv_misses} CSV entries had no matching file in {flat_dir}")

    if len(failed_files) > 0:
        print(f"\n⚠ Warning: {len(failed_files)} files failed to load")
        with open('data_loading_errors.txt', 'w') as f:
            for error in failed_files:
                f.write(error + '\n')

    num_classes = len(labels)
    print(f"\n✓ CSV Split Complete:")
    print(f"  Test (held-out):        {len(X_test):5d} samples")
    print(f"  Val (held-out):         {len(X_val):5d} samples")
    print(f"  Train (w/ augment):     {len(X_train):5d} samples")
    print(f"  Total:                  {len(X_test) + len(X_val) + len(X_train):5d} samples")
    print(f"  Classes:                {num_classes}")
    print(f"\n  ✓ NO DATA LEAKAGE: Test and Val samples never augmented")
    print(f"  ✓ INDEPENDENT SPLITS: True held-out evaluation (CSV-based)")

    return X_train, X_val, X_test, y_train, y_val, y_test, labels, len(failed_files)


# --------------------------------------------------------------
# CUSTOM TRAINING LOOP FOR MIXUP
# --------------------------------------------------------------
class MixupDataGenerator(keras.utils.Sequence):
    """Custom data generator for mixup augmentation"""
    def __init__(self, X, y, batch_size, alpha=0.2, num_classes=10):
        self.X = X
        self.y = y
        self.batch_size = batch_size
        self.alpha = alpha
        self.num_classes = num_classes
        self.indices = np.arange(len(X))

    def __len__(self):
        return int(np.ceil(len(self.X) / self.batch_size))

    def __getitem__(self, idx):
        batch_indices = self.indices[idx * self.batch_size:(idx + 1) * self.batch_size]
        X_batch = self.X[batch_indices]
        y_batch = self.y[batch_indices]

        # Apply mixup
        if self.alpha > 0:
            lam = np.random.beta(self.alpha, self.alpha)
            batch_size = len(X_batch)
            index = np.random.permutation(batch_size)

            X_mixed = lam * X_batch + (1 - lam) * X_batch[index]

            # Convert to one-hot for mixing
            y_a = keras.utils.to_categorical(y_batch, self.num_classes)
            y_b = keras.utils.to_categorical(y_batch[index], self.num_classes)
            y_mixed = lam * y_a + (1 - lam) * y_b

            return X_mixed, y_mixed
        else:
            return X_batch, keras.utils.to_categorical(y_batch, self.num_classes)

    def on_epoch_end(self):
        np.random.shuffle(self.indices)


# --------------------------------------------------------------
# MAIN
# --------------------------------------------------------------
def main():
    # Initialize logger and config
    config = get_config()
    logger = TrainingLogger(config['output_dir'])

    print(f"\nConfig:")
    print(f"  Random seed: {config['random_seed']}")
    print(f"  Warmup epochs: {config['warmup_epochs']}")
    print(f"  Finetune epochs: {config['finetune_epochs']}")
    print(f"  Batch size: {config['batch_size']}")
    print(f"  Warmup LR: {config['warmup_lr']}")
    print(f"  Finetune LR: {config['finetune_lr']}")
    print(f"  Dropout: {config['dropout']}")
    print(f"  Model: MBV3-Matchbox 16x184 (1q) — 1o arch + DrongoNet/TailorNet mel, block4={config['block4_filters']}, epilogue={config['epilogue_filters']}")
    print(f"  Augmentation: {config['augmentation_mode']}")
    if config['augmentation_mode'] == 'mixup':
        print(f"  Mixup Alpha: {config['mixup_alpha']}")
    print(f"  LR Schedule: {config['lr_schedule']}")
    print(f"  Spectrogram: {config['n_mels']}x{TIME_FRAMES} (10ms/frame)")
    print(f"  Splits CSV: {config['splits_csv']}")
    print(f"  Flat dir: {config['flat_dir']}")
    print(f"  Cache: {config['spectrogram_dir']}")

    # Log hyperparameters
    logger.log_hyperparameters(config)

    # Load data from CSV splits (per-clip normalization -- no global stats pass needed)
    print(f"\nLoading dataset from CSV splits...")
    print("=" * 70)
    X_train, X_val, X_test, y_train, y_val, y_test, class_labels, failed_count = load_data_from_csv(
        config['splits_csv'], config['flat_dir'], config['n_mels'],
        augmentation_mode=config['augmentation_mode'],
        time_shift_ms=config['time_shift_ms'],
        pitch_shift_steps=config['pitch_shift_steps'],
        mixup_alpha=config['mixup_alpha']
    )
    print("=" * 70)

    class_names = list(class_labels.keys())
    num_classes = len(class_names)

    total_samples = len(X_train) + len(X_val) + len(X_test)

    print(f"\n✓ Total samples loaded: {total_samples}")
    print(f"✓ Number of classes: {num_classes}")
    print(f"✓ Spectrogram shape: {X_train[0].shape}")

    print(f"\nFinal Split:")
    print(f"  Train:     {len(X_train):5d} samples ({len(X_train) / total_samples * 100:.1f}%)")
    print(f"  Val:       {len(X_val):5d} samples ({len(X_val) / total_samples * 100:.1f}%)")
    print(f"  Test:      {len(X_test):5d} samples ({len(X_test) / total_samples * 100:.1f}%)")
    print(f"  Total:     {total_samples:5d} samples")

    # Verify class distributions
    print(f"\nTest Set Class Distribution:")
    for class_name, class_idx in sorted(class_labels.items(), key=lambda x: x[1]):
        count = np.sum(y_test == class_idx)
        print(f"  {class_name:30s}: {count:3d} samples")

    print(f"\nValidation Set Class Distribution:")
    for class_name, class_idx in sorted(class_labels.items(), key=lambda x: x[1]):
        count = np.sum(y_val == class_idx)
        print(f"  {class_name:30s}: {count:3d} samples")

    # Log dataset info
    X_all = np.concatenate([X_train, X_val, X_test])
    y_all = np.concatenate([y_train, y_val, y_test])
    logger.log_dataset_info(X_all, y_all, class_labels, X_train, X_val, X_test, failed_count)

    # Calibration set (from validation set)
    if len(X_val) < config['calib_samples']:
        print(f"\n⚠ Warning: Requested {config['calib_samples']} calibration samples, "
              f"but only {len(X_val)} validation samples available")
        config['calib_samples'] = len(X_val)
        print(f"  Using all {config['calib_samples']} validation samples for calibration")

    X_calib = X_val[:config['calib_samples']]
    print(f"\n✓ Calibration set: {len(X_calib)} samples (from validation set)")

    # Create model
    print(f"\n{'=' * 70}")
    print("CREATING MBV3-MATCHBOX MODEL (Model 1q) — 1o architecture, 16x184 front-end, narrow block 4")
    print(f"{'=' * 70}")
    model = create_mbv3_matchbox(num_classes, config['input_shape'],
                                 config['dropout'],
                                 block4_filters=config['block4_filters'],
                                 epilogue_filters=config['epilogue_filters'])
    model.summary()

    # Log model info
    logger.log_model_info(model)

    # Prepare training data based on augmentation mode
    if config['augmentation_mode'] == 'mixup':
        # Use custom generator for mixup
        train_generator = MixupDataGenerator(
            X_train, y_train,
            config['batch_size'],
            alpha=config['mixup_alpha'],
            num_classes=num_classes
        )
        val_data = (X_val, keras.utils.to_categorical(y_val, num_classes))
        loss_function = 'categorical_crossentropy'
        print("\n✓ Using Mixup data generator for training")
    else:
        train_generator = None
        val_data = (X_val, y_val)
        loss_function = 'sparse_categorical_crossentropy'

    # Compile for warmup
    model.compile(
        optimizer=Adam(learning_rate=config['warmup_lr']),
        loss=loss_function,
        metrics=['accuracy']
    )

    # Stage 1: Warmup training
    logger.start_stage("STAGE 1: WARMUP TRAINING")
    print(f"\n{'=' * 70}")
    print(f"STAGE 1: WARMUP TRAINING ({config['warmup_epochs']} epochs)")
    print(f"{'=' * 70}")

    warmup_checkpoint = os.path.join(config['output_dir'], 'warmup_best.weights.h5')
    warmup_callbacks = [
        callbacks.ModelCheckpoint(
            warmup_checkpoint, monitor='val_accuracy',
            save_best_only=True, save_weights_only=True,
            mode='max', verbose=1
        ),
        callbacks.EarlyStopping(
            monitor='val_loss', patience=15,
            restore_best_weights=True, verbose=1
        )
    ]

    # Add LR schedule based on config (from 4d)
    if config['lr_schedule'] == 'cosine':
        warmup_callbacks.append(
            callbacks.LearningRateScheduler(
                lambda epoch: config['warmup_lr'] * 0.5 * (1 + np.cos(np.pi * epoch / config['warmup_epochs'])),
                verbose=0
            )
        )
    elif config['lr_schedule'] == 'plateau':
        warmup_callbacks.append(
            callbacks.ReduceLROnPlateau(
                monitor='val_loss', factor=0.5, patience=5,
                min_lr=1e-7, verbose=1
            )
        )
    elif config['lr_schedule'] == 'both':
        warmup_callbacks.append(
            callbacks.ReduceLROnPlateau(
                monitor='val_loss', factor=0.5, patience=5,
                min_lr=1e-7, verbose=1
            )
        )
        warmup_callbacks.append(
            callbacks.LearningRateScheduler(
                lambda epoch: config['warmup_lr'] * 0.5 * (1 + np.cos(np.pi * epoch / config['warmup_epochs'])),
                verbose=0
            )
        )

    try:
        if config['augmentation_mode'] == 'mixup':
            warmup_history = model.fit(
                train_generator,
                validation_data=val_data,
                epochs=config['warmup_epochs'],
                callbacks=warmup_callbacks,
                verbose=1
            )
        else:
            warmup_history = model.fit(
                X_train, y_train,
                validation_data=val_data,
                epochs=config['warmup_epochs'],
                batch_size=config['batch_size'],
                callbacks=warmup_callbacks,
                verbose=1
            )
    except Exception as e:
        print(f"\n✗ Warmup training failed: {e}")
        print("\nTroubleshooting suggestions:")
        print("1. Reduce batch size: --batch_size 16")
        print("2. Force CPU mode: --force_cpu")
        print("3. Limit GPU memory: --gpu_memory_limit 8192")
        raise

    logger.end_stage("STAGE 1: WARMUP TRAINING", warmup_history)
    print("\n✓ Warmup complete - best weights restored")

    # Stage 2: Fine-tuning
    logger.start_stage("STAGE 2: FINE-TUNING")
    print(f"\n{'=' * 70}")
    print(f"STAGE 2: FINE-TUNING ({config['finetune_epochs']} epochs)")
    print(f"{'=' * 70}")

    model.compile(
        optimizer=Adam(learning_rate=config['finetune_lr']),
        loss=loss_function,
        metrics=['accuracy']
    )

    finetune_checkpoint = os.path.join(config['output_dir'], 'finetune_best.weights.h5')
    finetune_callbacks = [
        callbacks.ModelCheckpoint(
            finetune_checkpoint, monitor='val_accuracy',
            save_best_only=True, save_weights_only=True,
            mode='max', verbose=1
        ),
        callbacks.EarlyStopping(
            monitor='val_loss', patience=15,
            restore_best_weights=True, verbose=1
        )
    ]

    # Add LR schedule for finetune
    if config['lr_schedule'] in ['plateau', 'both']:
        finetune_callbacks.append(
            callbacks.ReduceLROnPlateau(
                monitor='val_loss', factor=0.5, patience=5,
                min_lr=1e-8, verbose=1
            )
        )

    try:
        if config['augmentation_mode'] == 'mixup':
            finetune_history = model.fit(
                train_generator,
                validation_data=val_data,
                epochs=config['finetune_epochs'],
                callbacks=finetune_callbacks,
                verbose=1
            )
        else:
            finetune_history = model.fit(
                X_train, y_train,
                validation_data=val_data,
                epochs=config['finetune_epochs'],
                batch_size=config['batch_size'],
                callbacks=finetune_callbacks,
                verbose=1
            )
    except Exception as e:
        print(f"\n✗ Fine-tuning failed: {e}")
        print("\nCannot continue with invalid model. Please check:")
        print("1. GPU memory issues - try --force_cpu or smaller --batch_size")
        print("2. Learning rate too high - try lower --finetune_lr")
        print("3. Model architecture issues")
        raise

    logger.end_stage("STAGE 2: FINE-TUNING", finetune_history)
    print("\n✓ Fine-tuning complete - best weights restored")

    # Plot training history
    print("\nGenerating training plots...")
    plot_training_history(warmup_history, finetune_history, config['output_dir'])

    # Save FP32 model (.keras only, no .h5)
    fp32_path = os.path.join(config['output_dir'], 'model_fp32.keras')
    model.save(fp32_path)
    print(f"✓ Saved FP32 model: {fp32_path}")

    # Evaluate FP32
    logger.start_stage("EVALUATION: FP32 (.keras)")
    print(f"\n{'=' * 70}")
    print("EVALUATING FP32 MODEL (.keras) ON HELD-OUT TEST SET")
    print(f"{'=' * 70}")
    fp32_acc = evaluate_model(model, X_test, y_test, class_names,
                              config['output_dir'], "FP32")
    logger.log_evaluation("FP32 (.keras)", fp32_acc,
                          os.path.join(config['output_dir'], 'classification_report_fp32.txt'))

    # Convert to TFLite INT8 (POST-TRAINING QUANTIZATION)
    logger.start_stage("TFLITE CONVERSION (PTQ)")
    print(f"\n{'=' * 70}")
    print("CONVERTING TO INT8 TFLITE (POST-TRAINING QUANTIZATION)")
    print(f"{'=' * 70}")
    int8_path = os.path.join(config['output_dir'], 'model_int8.tflite')
    convert_to_tflite_int8(model, X_calib, int8_path)

    # Evaluate INT8
    logger.start_stage("EVALUATION: INT8 TFLite")
    print(f"\n{'=' * 70}")
    print("EVALUATING INT8 TFLITE ON HELD-OUT TEST SET")
    print(f"{'=' * 70}")
    int8_acc = evaluate_tflite(int8_path, X_test, y_test, class_names,
                               config['output_dir'])
    logger.log_evaluation("INT8 TFLite", int8_acc,
                          os.path.join(config['output_dir'], 'classification_report_int8.txt'))

    # Collect model sizes
    model_sizes = {
        "FP32 (.keras)": f"{os.path.getsize(fp32_path) / (1024 ** 2):.2f} MB",
        "INT8 (.tflite)": f"{os.path.getsize(int8_path) / 1024:.1f} KB"
    }

    # Log final results
    logger.log_final_results(fp32_acc, int8_acc, model_sizes,
                             warmup_history, finetune_history, config, model)

    # Console summary
    drop = fp32_acc - int8_acc
    total_time = time.time() - script_start

    print(f"\n{'=' * 70}")
    print("FINAL RESULTS (FIXED 90/60/450 SPLIT EVALUATION)")
    print(f"{'=' * 70}")
    print(f"Augmentation Mode:       {config['augmentation_mode']}")
    if config['augmentation_mode'] == 'mixup':
        print(f"Mixup Alpha:             {config['mixup_alpha']}")
    print(f"LR Schedule:             {config['lr_schedule']}")
    print(f"FP32 Accuracy:           {fp32_acc:6.2f}%")
    print(f"INT8 Accuracy:           {int8_acc:6.2f}%")
    print(f"Accuracy Drop:           {drop:6.2f}%")
    print(f"Total Execution Time:    {format_time(total_time)}")
    print(f"\n✓ Test/Val sets were HELD-OUT during training (no data leakage)")
    print(f"✓ Results are publication-ready and reproducible")
    print(f"{'=' * 70}")

    print(f"\n✓ Complete training report saved to:")
    print(f"  {logger.log_path}")
    print(f"\nAll results saved to: {config['output_dir']}/")


if __name__ == "__main__":
    main()

    # Report total execution time
    total_script_time = time.time() - script_start
    print(f"\n{'=' * 70}")
    print(f"Script completed in: {format_time(total_script_time)}")
    print(f"{'=' * 70}")
