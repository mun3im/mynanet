#!/usr/bin/env python3
"""Export a trained WrenNet (5e_wrennet.py) checkpoint as three ONNX parts for TFLite Micro.

TFLite Micro has no GRU kernel, so the network is split the way the authors deploy it
(streamable-kws): a CNN part over the whole clip, a single GRU step called once per frame, and a
head (projection -> attention pooling -> fc) over the stacked GRU outputs.

  backbone.onnx : dB spectrogram [1, 64, 151] -> per-clip standardise -> MatchboxNetSkip -> [1, 151, 32]
  gru_step.onnx : x_t [1, 32], h [1, 64] -> h' [1, 64]   (PyTorch GRU cell equations, gate order r, z, n)
  head.onnx     : H [1, 151, 64] -> logits [1, 15]

The front end (learned log-linear filterbank -> dB) stays outside, as in 5e_wrennet_int8.py.
Also writes calibration and test arrays (.npy) so the TFLite parts can be quantised and checked
end to end against the PyTorch model.
"""
import argparse, os, sys
import numpy as np, torch, torch.nn as nn

p = argparse.ArgumentParser()
p.add_argument("--run_dir", required=True); p.add_argument("--flat_dir", required=True)
p.add_argument("--splits_csv", required=True); p.add_argument("--wrennet_src", required=True)
p.add_argument("--out_dir", required=True); p.add_argument("--n_calib", type=int, default=200)
a = p.parse_args(); sys.path.insert(0, a.wrennet_src)
from birds_distillation_edge.models.legacy_models import Improved_Phi_GRU_ATT
import pandas as pd, soundfile as sf

SR, N = 16000, 48000
classes = sorted(d for d in os.listdir(a.flat_dir) if os.path.isdir(os.path.join(a.flat_dir, d)))
loc = {f[:-4]: (os.path.join(a.flat_dir, c, f), i) for i, c in enumerate(classes)
       for f in os.listdir(os.path.join(a.flat_dir, c)) if f.endswith(".wav")}
sp = pd.read_csv(a.splits_csv, comment="#")
def load(split):
    ids = [i for i in sp[sp.split == split].file_id if i in loc]
    X = np.zeros((len(ids), N), np.float32); y = np.zeros(len(ids), np.int64)
    for k, i in enumerate(ids):
        w, _ = sf.read(loc[i][0], dtype="float32"); w = w if w.ndim == 1 else w.mean(1)
        w = w[:N]; X[k, :len(w)] = w; y[k] = loc[i][1]
    return torch.from_numpy(X), y

m = Improved_Phi_GRU_ATT(num_classes=len(classes), spectrogram_type="combined_log_linear",
        sample_rate=SR, f_min=150.0, f_max=8000.0, n_fft=1024, hop_length=320, hidden_dim=64,
        matchbox={"base_filters": 32, "num_layers": 3, "kernel_size": 5, "stride": 1, "dropout": 0.05})
class _PerClipDB(nn.Module):  # same per-clip dB clipping as 5e_wrennet.py
    def __init__(self, inner): super().__init__(); self.inner = inner
    def forward(self, x): return self.inner(x.unsqueeze(1)).squeeze(1) if x.dim() == 3 else self.inner(x)
m.amplitude_to_db = _PerClipDB(m.amplitude_to_db)
m.load_state_dict(torch.load(f"{a.run_dir}/best.pt", map_location="cpu")); m.eval()

def front(x):
    with torch.no_grad(): return m.amplitude_to_db(m.combined_log_linear_spec(x) ** 2)

class Backbone(nn.Module):
    def __init__(s, m): super().__init__(); s.m = m
    def forward(s, x):
        mean = x.mean(dim=(1, 2), keepdim=True); std = x.std(dim=(1, 2), keepdim=True) + 1e-5
        return s.m.phi((x - mean) / std).permute(0, 2, 1)
class GRUStep(nn.Module):
    def __init__(s, g):
        super().__init__(); H = g.hidden_size; s.H = H
        s.ih = nn.Linear(g.input_size, 3 * H); s.hh = nn.Linear(H, 3 * H)
        s.ih.weight.data, s.ih.bias.data = g.weight_ih_l0.data.clone(), g.bias_ih_l0.data.clone()
        s.hh.weight.data, s.hh.bias.data = g.weight_hh_l0.data.clone(), g.bias_hh_l0.data.clone()
    def forward(s, x, h):
        H = s.H; gi = s.ih(x); gh = s.hh(h)
        r = torch.sigmoid(gi[:, :H] + gh[:, :H]); z = torch.sigmoid(gi[:, H:2*H] + gh[:, H:2*H])
        n = torch.tanh(gi[:, 2*H:] + r * gh[:, 2*H:])
        return (1 - z) * n + z * h
class Head(nn.Module):
    def __init__(s, m): super().__init__(); s.m = m
    def forward(s, Hs):
        x, _ = s.m.keyword_attention(s.m.projection(Hs)); return s.m.fc(x)

# onnx2tf mistranslates the standalone ConstantPad1d of CausalConv1d (pads the wrong axis, so the
# residual Add gets mismatched shapes). Export each causal conv instead as a conv with symmetric
# padding P = causal_padding followed by dropping the last P outputs: identical result, no Pad op.
from birds_distillation_edge.models.legacy_modules import CausalConv1d
import torch.nn.functional as Fnn
def _causal_fwd(self, x):
    P = self.causal_padding
    if P == 0: return self.conv(x)
    c = self.conv
    y = Fnn.conv1d(x, c.weight, c.bias, c.stride, P, c.dilation, c.groups)
    return y[..., :-P]
CausalConv1d.forward = _causal_fwd
bb, gs, hd = Backbone(m).eval(), GRUStep(m.gru).eval(), Head(m).eval()
def split_forward(F):  # F: [B, 64, 151]
    with torch.no_grad():
        Z = bb(F); h = torch.zeros(F.size(0), m.gru.hidden_size); outs = []
        for t in range(Z.size(1)): h = gs(Z[:, t], h); outs.append(h)
        Hs = torch.stack(outs, 1); return Z, Hs, hd(Hs)

Xva, _ = load("val"); Xte, yte = load("test")
Fva, Fte = front(Xva), front(Xte)
with torch.no_grad():
    ref = torch.cat([m(Xte[i:i+128]) for i in range(0, len(Xte), 128)]).argmax(1).numpy()
Zte, Hte, Lte = split_forward(Fte)
agree = (Lte.argmax(1).numpy() == ref).mean()
print(f"split vs PyTorch argmax agreement: {agree*100:.2f}%  FP32 split acc {(Lte.argmax(1).numpy()==yte).mean()*100:.2f}%")
assert agree == 1.0

os.makedirs(a.out_dir, exist_ok=True); o = a.out_dir
T = Fte.shape[2]
torch.onnx.export(bb, torch.zeros(1, 64, T), f"{o}/backbone.onnx", input_names=["spec"], output_names=["feat"], opset_version=13)
torch.onnx.export(gs, (torch.zeros(1, 32), torch.zeros(1, 64)), f"{o}/gru_step.onnx", input_names=["x_t", "h"], output_names=["h_new"], opset_version=13)
torch.onnx.export(hd, torch.zeros(1, T, 64), f"{o}/head.onnx", input_names=["hs"], output_names=["logits"], opset_version=13)

# Calibration arrays (first n_calib validation clips), NHWC-free since all inputs are 2-D/3-D.
Zva, Hva, _ = split_forward(Fva[:a.n_calib])
np.save(f"{o}/calib_spec.npy", Fva[:a.n_calib].numpy())
np.save(f"{o}/calib_xt.npy", Zva.reshape(-1, 32).numpy()[::7][:2000])   # subsample frames
np.save(f"{o}/calib_h.npy", torch.cat([torch.zeros(a.n_calib, 1, 64), Hva[:, :-1]], 1).reshape(-1, 64).numpy()[::7][:2000])
np.save(f"{o}/calib_hs.npy", Hva.numpy())
np.save(f"{o}/test_spec.npy", Fte.numpy()); np.save(f"{o}/test_y.npy", yte); np.save(f"{o}/test_ref_pred.npy", ref)
print("wrote", sorted(os.listdir(o)))

# ---- For the hand-ported Keras backbone (5f_wrennet_tflite.py): weights + standardised inputs + references.
print(m.phi.blocks_modulelist[0][0])
np.savez(f"{o}/phi_weights.npz", **{k: v.numpy() for k, v in m.phi.state_dict().items()})
def standardise(F):
    mean = F.mean(dim=(1, 2), keepdim=True); std = F.std(dim=(1, 2), keepdim=True) + 1e-5
    return (F - mean) / std
with torch.no_grad():
    Ste = standardise(Fte); Sva = standardise(Fva[:a.n_calib])
    np.save(f"{o}/test_std_tm.npy", Ste.permute(0, 2, 1).numpy())       # [N, 151, 64] time-major
    np.save(f"{o}/calib_std_tm.npy", Sva.permute(0, 2, 1).numpy())
    np.save(f"{o}/test_feat_ref.npy", Zte.numpy())                       # [N, 151, 32]
    for n, mod in [("gru_ih_w", m.gru.weight_ih_l0), ("gru_hh_w", m.gru.weight_hh_l0), ("gru_ih_b", m.gru.bias_ih_l0), ("gru_hh_b", m.gru.bias_hh_l0)]:
        pass
np.savez(f"{o}/head_weights.npz", **{k: v.detach().numpy() for k, v in list(m.gru.state_dict().items()) + [("proj_w", m.projection.weight), ("proj_b", m.projection.bias), ("att_w", m.keyword_attention.attention.weight), ("att_b", m.keyword_attention.attention.bias), ("fc_w", m.fc.weight), ("fc_b", m.fc.bias)]})
print("wrote keras-port inputs")
