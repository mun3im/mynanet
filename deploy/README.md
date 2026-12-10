# MynaNet Deploy

Pre-trained INT8 models and conversion tools for the Arduino Portenta H7 (Cortex-M7, TFLite Micro).
Dataset: MyGardenBird v2.0 (15 classes, 16 kHz, site-grouped 80:10:10 split).

## Pre-trained models (15-class, seed 42, GPU-trained)

| File | Front end | FP32 % | INT8 % | Size | Arena | Arena location | Inference |
|---|---|---|---|---|---|---|---|
| `mynanet_1q_15sp_int8.tflite` | 16 mel × 184 frames | 93.53 | **93.42** | 193.8 KB | 208 KB | internal SRAM | 262 ms |
| `mynanet_1o_15sp_int8.tflite` | 64 mel × 184 frames | 91.45 | 91.57 | 193.8 KB | 760 KB | external SDRAM | 1622 ms |

5-seed INT8 means: 1q **92.38 ± 0.73**, 1o **92.59 ± 0.67**.

- **1q** is the deployable choice: its arena fits the 512 KB internal SRAM, so it runs about 6× faster.
- **1o** is the paper's reference architecture.

The arena and latency figures were measured on the board with the same architectures. They depend
on the architecture, not on the training seed. See the paper and `../RESULTS.md`.

## Convert to a C array

```bash
python convert_xxd.py mynanet_1q_15sp_int8.tflite   # writes a .h/.cc pair for the sketch
```

Use `convert_xxd.py`. `convert_xxd.sh` has a known bug: it drops the model-length value.

## Flash to the Portenta H7

1. Copy the generated model array into the sketch.
2. Register these ops in `MicroMutableOpResolver`: Conv2D, DepthwiseConv2D, MaxPool2D, Mul, Add,
   Logistic, FullyConnected, Softmax, Mean, **HardSwish**, Reshape, Quantize.
3. Allocate the tensor arena. For 1q (208 KB), use internal SRAM. For 1o (760 KB), use external
   SDRAM (8 MB).
4. Build and upload with `arduino-cli`, FQBN `arduino:mbed_portenta:envie_m7`.

`BATCH_MATMUL`, which Keras `MultiHeadAttention` uses, is not in the H7 TFLite Micro op set. That
rules out the attention variants 1g and 1h. MynaNet uses no attention.

## Train your own

See `../REPRODUCE.md`. The training scripts are:
- 1o: `../develop/1o_fcn_epilogue.py`
- 1q: `../develop/1q_mynanet16x184.py`

## Legacy

`legacy_12class/` holds the earlier 12-class release:
- the 1j `train.py`;
- `mynanet_int8.tflite` (1j) and `mynanet_v2_int8.tflite` (early 1o);
- the 1j architecture figures.

The paper no longer uses them.
