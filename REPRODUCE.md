# Reproducing the MynaNet results (MyGardenBird v2.0, 15 classes)

Numbers in the paper are the all-GPU canonical set (see `RESULTS.md`, section
"ALL-GPU CANONICAL SET (2026-12-10)").

## Environment
- Python 3.10, TensorFlow 2.15 (`tf215_gpu` conda env); GPU used for all reported runs (GTX 1080 Ti).
- YAMNet baseline: same env plus `tensorflow_hub` and `tf_keras` (`tf215_yamnet`).

## Data
- MyGardenBird v2.0 (Zenodo): 16 kHz flat clip directory plus the site-grouped split CSV
  `splits_mip_80_10_10_sitegrouped.csv` (6923/866/866 train/val/test, source-disjoint).
- Set `FLAT` and `CSV` to your local copies. The run scripts contain the author's paths
  (`/Volumes/Evo/...`), so edit them before you run anything.

## Common protocol
```
COMMON="--flat_dir $FLAT --splits_csv $CSV --dropout 0.05 --warmup_epochs 70 --finetune_epochs 20 --mixup 0.2"
SEEDS="42 100 786 7 2020"          # 10-seed extension adds 11 21 31 41 51
```
Each run trains FP32, applies INT8 post-training quantisation (200 calibration clips), and writes
`training_report.txt`, the classification reports, `model_fp32.keras` and `model_int8.tflite`.

## Models
| Model | Command |
|---|---|
| Ablation chain 1a–1o | `python develop/1X_*.py $COMMON --random_seed $s` |
| MynaNet 1o (64×184) | `python develop/1o_fcn_epilogue.py $COMMON --random_seed $s` |
| 1o at the KWS front end | add `--front_end 64x300` |
| Mel sweep | add `--n_mels 48` or `--n_mels 80` |
| 1q (16-mel, fits internal SRAM) | `python develop/1q_mynanet16x184.py $COMMON --random_seed $s` |
| KWS peers 5a–5d | `python benchmarks/5{a,b,c,d}_*.py $COMMON --random_seed $s` |
| MobileNetV2 widths | `python benchmarks/e3b_mobilenetv2_width_sweep.py --width {0.5,0.75,1.0} --lr 3e-3 --seed $s ...` |
| MobileNetV3 widths | `python benchmarks/e3_mobilenetv3_lr_sweep.py --width {0.75,1.0} --lr 3e-3 --seed $s ...` |
| YAMNet heads | `python benchmarks/e4_yamnet_stronger_baseline.py --head_type {linear,mlp} --seed $s ...` |

`develop/run_all_cpu_to_gpu_20261209.sh` runs the full GPU queue for 1q, 1o at 64×300, the peers,
MobileNet and YAMNet. `develop/run_10seed_ext_gpu_when_free.sh` runs the 10-seed extension.

## Analyses
- LOSO: run `develop/build_loso_splits.py`, then `develop/run_loso_1o_15sp_gpu_queue.sh` and `develop/run_loso_1q_15sp_gpu.sh`.
- Open-set: `osr/osr_15sp.py <out_dir> --exclude-nd`, post-hoc only, no retraining.
- Confusion and per-class results: `benchmarks/make_confusion_1o_15sp.py`. SNR terciles: `benchmarks/snr_terciles_1o_15sp.py`.
- Significance: `benchmarks/analyze_significance.py`, an exact paired sign-flip test with bootstrap CIs.

## Deployment (Arduino Portenta H7)
To produce the C array for the TFLite-Micro sketch, run `deploy/convert_xxd.py model_int8.tflite`.
Use this script, not `convert_xxd.sh`, which has a known bug.
The op resolver must include HARD_SWISH. Attention models (1g/1h) need BATCH_MATMUL, which the
H7 TFLite-Micro build lacks, so they cannot be deployed.
