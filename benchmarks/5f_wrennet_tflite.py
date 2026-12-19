#!/usr/bin/env python3
"""Hand-ported Keras copy of a trained WrenNet (5e) -> three INT8 TFLite parts for TFLite Micro.

Inputs come from 5f_wrennet_export_split.py (weights, standardised spectrograms, PyTorch reference
features). onnx2tf mistranslates the 1-D causal convolutions, so the network is rebuilt here from
the authors' module structure and checked numerically against PyTorch.

Parts (time-major, batch 1):
  backbone.tflite : standardised dB spectrogram [1, 151, 64] -> features [1, 151, 32]
  gru_step.tflite : x_t [1, 32], h [1, 64] -> h' [1, 64]   (per-gate Dense, PyTorch r/z/n equations)
  head.tflite     : H [1, 151, 64] -> logits [1, 15]       (projection -> attention pooling -> fc)
The learned filterbank, dB conversion and per-clip standardisation stay in the float front end,
as MynaNet's mel front end and normalisation do.

Reports FP32 Keras accuracy, INT8 end-to-end accuracy (backbone -> 151 GRU steps -> head, all INT8),
and agreement with the PyTorch model.
"""
import argparse, json, os
import numpy as np, tensorflow as tf
from tensorflow.keras import layers as L

p = argparse.ArgumentParser(); p.add_argument("--split_dir", required=True)
a = p.parse_args(); D = a.split_dir
W = np.load(f"{D}/phi_weights.npz"); HW = np.load(f"{D}/head_weights.npz")
T, F, C, H = 151, 64, 32, 64

def bn(x, pre, eps):
    l = L.BatchNormalization(epsilon=eps); y = l(x)
    l.set_weights([W[pre + ".weight"], W[pre + ".bias"], W[pre + ".running_mean"], W[pre + ".running_var"]]); return y
def conv1x1(x, key):
    w = W[key]; l = L.Conv1D(w.shape[0], 1, use_bias=False); y = l(x)
    l.set_weights([np.transpose(w, (2, 1, 0))]); return y
def dwconv(x, key, k, d):
    P = d * (k - 1)
    if P: x = L.ZeroPadding1D((P, 0))(x)
    w = W[key]; l = L.DepthwiseConv1D(k, dilation_rate=d, use_bias=False); y = l(x)
    l.set_weights([np.transpose(w, (2, 0, 1))]); return y
def phi_block(x, pre, k, d, skip):
    inp = x; q = pre + "._layers."
    x = conv1x1(x, q + "0.conv.weight"); x = bn(x, q + "1", 1e-3); x = L.Activation("hard_swish")(x) if hasattr(tf.keras.activations, "hard_swish") else L.Lambda(lambda t: t * tf.nn.relu6(t + 3.0) / 6.0)(x)
    x = dwconv(x, q + "4.conv.weight", k, d); x = bn(x, q + "5", 1e-3); x = L.Lambda(lambda t: t * tf.nn.relu6(t + 3.0) / 6.0)(x)
    s = L.GlobalAveragePooling1D(keepdims=True)(x)
    s = conv1x1(s, q + "7.se_conv.conv.weight"); s = L.Lambda(lambda t: t * tf.nn.relu6(t + 3.0) / 6.0)(s)
    s = conv1x1(s, q + "7.se_conv2.conv.weight"); s = L.Activation("sigmoid")(s)
    x = L.Multiply()([x, s])
    x = conv1x1(x, q + "8.conv.weight"); x = bn(x, q + "9", 1e-3)
    return L.Add()([x, inp]) if skip else x
def sub_block(x, pre, k, d, skip):  # Sequential(PhiBlock, BN(1e-5), ReLU, Dropout)
    x = phi_block(x, pre + ".0", k, d, skip); x = bn(x, pre + ".1", 1e-5); return L.ReLU()(x)

# (kernel, dilation) per depthwise conv, read from the PyTorch module tree.
inp = L.Input((T, F), batch_size=1)
x0 = sub_block(inp, "initial_conv_module", 5, 1, False)
prev = x0
for i, kd in enumerate([[(3, 1), (3, 2)], [(3, 4), (3, 2)], [(3, 1), (3, 1)]]):
    s0 = sub_block(prev, f"blocks_modulelist.{i}.0", kd[0][0], kd[0][1], True)
    s1 = sub_block(s0, f"blocks_modulelist.{i}.1", kd[1][0], kd[1][1], True)
    cur = L.Add()([s1, s0])                 # sub-block skip (j > 0)
    prev = L.Add()([cur, prev])             # block skip
c1 = sub_block(prev, "final_conv1_module", 5, 2, False); fp = L.Add()([c1, prev])
c2 = sub_block(fp, "final_conv2_module", 1, 1, False); out = L.Add()([c2, fp])
backbone = tf.keras.Model(inp, out)

# GRU step, one Dense per gate and source (avoids slicing the 3H vectors).
xi = L.Input((C,), batch_size=1, name="x_t"); hi = L.Input((H,), batch_size=1, name="h_in")
Wih, Whh, bih, bhh = HW["weight_ih_l0"], HW["weight_hh_l0"], HW["bias_ih_l0"], HW["bias_hh_l0"]
def dense(x, w, b):
    l = L.Dense(w.shape[0]); y = l(x); l.set_weights([w.T, b]); return y
g = lambda k: slice(k * H, (k + 1) * H)
r = L.Activation("sigmoid")(L.Add()([dense(xi, Wih[g(0)], bih[g(0)]), dense(hi, Whh[g(0)], bhh[g(0)])]))
z = L.Activation("sigmoid")(L.Add()([dense(xi, Wih[g(1)], bih[g(1)]), dense(hi, Whh[g(1)], bhh[g(1)])]))
n = L.Activation("tanh")(L.Add()([dense(xi, Wih[g(2)], bih[g(2)]), L.Multiply()([r, dense(hi, Whh[g(2)], bhh[g(2)])])]))
hn = L.Add()([n, L.Multiply()([z, L.Subtract()([hi, n])])])   # (1-z)*n + z*h = n + z*(h-n)
gru_step = tf.keras.Model([xi, hi], hn)

# Head: projection -> attention pooling (softmax over time) -> fc.
hs = L.Input((T, H), batch_size=1)
pj = dense(hs, HW["proj_w"], HW["proj_b"])
sc = L.Reshape((T,))(dense(pj, HW["att_w"], HW["att_b"])); wts = L.Reshape((T, 1))(L.Softmax()(sc))
ctx = L.Lambda(lambda t: tf.reduce_sum(t[0] * t[1], axis=1))([wts, pj])
head = tf.keras.Model(hs, dense(ctx, HW["fc_w"], HW["fc_b"]))

# ---- FP32 check against PyTorch.
Xte = np.load(f"{D}/test_std_tm.npy").astype(np.float32); y = np.load(f"{D}/test_y.npy"); ref = np.load(f"{D}/test_ref_pred.npy")
Zref = np.load(f"{D}/test_feat_ref.npy")
Z = backbone.predict(Xte, batch_size=1, verbose=0)
print(f"backbone max |diff| vs PyTorch: {np.abs(Z - Zref).max():.2e}")
def run_float(Z):
    h = np.zeros((len(Z), H), np.float32); outs = []
    for t in range(T): h = gru_step([Z[:, t], h], training=False).numpy(); outs.append(h)
    return np.stack(outs, 1)
Hs = run_float(Z); P32 = np.concatenate([head(Hs[i:i+64]).numpy() for i in range(0, len(Hs), 64)]).argmax(1)
fp32_acc = (P32 == y).mean() * 100; print(f"FP32 Keras acc {fp32_acc:.2f}%  agreement with PyTorch {(P32 == ref).mean()*100:.2f}%")

# ---- INT8 conversion with calibration from the first 200 validation clips.
Xc = np.load(f"{D}/calib_std_tm.npy").astype(np.float32)
Zc = backbone.predict(Xc, batch_size=1, verbose=0); Hc = run_float(Zc)
Hprev = np.concatenate([np.zeros((len(Hc), 1, H), np.float32), Hc[:, :-1]], 1)
rng = np.random.default_rng(0); sel = rng.choice(len(Hc) * T, 3000, replace=False)
def convert(model, gen, name):
    c = tf.lite.TFLiteConverter.from_keras_model(model)
    c.optimizations = [tf.lite.Optimize.DEFAULT]; c.representative_dataset = gen
    c.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
    c.inference_input_type = tf.int8; c.inference_output_type = tf.int8
    b = c.convert(); open(f"{D}/{name}.tflite", "wb").write(b); return b
bb_b = convert(backbone, lambda: ([Xc[i:i+1]] for i in range(len(Xc))), "backbone")
gs_b = convert(gru_step, lambda: ({"x_t": Zc.reshape(-1, C)[k:k+1], "h_in": Hprev.reshape(-1, H)[k:k+1]} for k in sel), "gru_step")
hd_b = convert(head, lambda: ([Hc[i:i+1]] for i in range(len(Hc))), "head")

# ---- INT8 end-to-end evaluation, every part quantised (requantising between parts, as firmware would).
def interp(b):
    it = tf.lite.Interpreter(model_content=b); it.allocate_tensors(); return it
ib, ig, ih = interp(bb_b), interp(gs_b), interp(hd_b)
def q(x, d): s, zp = d["quantization"]; return np.clip(np.round(x / s + zp), -128, 127).astype(np.int8)
def dq(x, d): s, zp = d["quantization"]; return (x.astype(np.float32) - zp) * s
gin = {d["name"]: d for d in ig.get_input_details()}
gx = [d for d in ig.get_input_details() if d["shape"][1] == C][0]; gh = [d for d in ig.get_input_details() if d["shape"][1] == H][0]
go = ig.get_output_details()[0]
P8 = []
for i in range(len(Xte)):
    bi, bo = ib.get_input_details()[0], ib.get_output_details()[0]
    ib.set_tensor(bi["index"], q(Xte[i:i+1], bi)); ib.invoke(); Zi = dq(ib.get_tensor(bo["index"]), bo)
    h8 = q(np.zeros((1, H), np.float32), gh); outs = []
    for t in range(T):
        ig.set_tensor(gx["index"], q(Zi[:, t], gx)); ig.set_tensor(gh["index"], h8); ig.invoke()
        hf = dq(ig.get_tensor(go["index"]), go); outs.append(hf); h8 = q(hf, gh)
    hi_, ho = ih.get_input_details()[0], ih.get_output_details()[0]
    ih.set_tensor(hi_["index"], q(np.stack(outs, 1), hi_)); ih.invoke(); P8.append(ih.get_tensor(ho["index"]).argmax())
P8 = np.array(P8); int8_acc = (P8 == y).mean() * 100
ops = {n: sorted(set(d["op_name"] for d in interp(b)._get_ops_details())) for n, b in [("backbone", bb_b), ("gru_step", gs_b), ("head", hd_b)]}
res = {"fp32_keras_acc": round(fp32_acc, 2), "int8_acc": round(int8_acc, 2),
       "int8_vs_fp32_agreement": round((P8 == P32).mean() * 100, 2),
       "bytes": {"backbone": len(bb_b), "gru_step": len(gs_b), "head": len(hd_b)}, "ops": ops}
json.dump(res, open(f"{D}/tflite_result.json", "w"), indent=1); print(json.dumps(res, indent=1))
