"""Fully-annotated QAT for tf_keras MobileNetV3: rebuild without TFOpLambda, output quantizers everywhere."""
import numpy as np, tensorflow as tf, tf_keras as K, tensorflow_model_optimization as tfmot
from tf_keras import layers
Q = tfmot.quantization.keras

class AddConst(layers.Layer):
    def __init__(self, c=0.0, **kw): super().__init__(**kw); self.c = float(c)
    def call(self, x): return x + self.c
    def get_config(self): return {**super().get_config(), "c": self.c}

class MulConst(layers.Layer):
    def __init__(self, c=1.0, **kw): super().__init__(**kw); self.c = float(c)
    def call(self, x): return x * self.c
    def get_config(self): return {**super().get_config(), "c": self.c}

class OutQ(Q.QuantizeConfig):
    """No weights; quantise the layer output with an 8-bit moving-average range."""
    def get_weights_and_quantizers(self, l): return []
    def get_activations_and_quantizers(self, l): return []
    def set_quantize_weights(self, l, w): pass
    def set_quantize_activations(self, l, a): pass
    def get_output_quantizers(self, l):
        return [Q.quantizers.MovingAverageQuantizer(num_bits=8, per_axis=False, symmetric=False, narrow_range=False)]
    def get_config(self): return {}

SCOPE = {"AddConst": AddConst, "MulConst": MulConst, "OutQ": OutQ}
DEFAULT_Q = (layers.Conv2D, layers.DepthwiseConv2D, layers.Dense, layers.BatchNormalization,
             layers.ReLU, layers.Add, layers.GlobalAveragePooling2D)
OUT_Q = (layers.Multiply, layers.Rescaling, layers.Concatenate, AddConst, MulConst)

def rebuild_annotated(m):
    """Walk the functional graph; replace TFOpLambda (+c / *c) with AddConst/MulConst;
    annotate every layer that changes value range; copy weights; BN stays frozen."""
    tmap = {}
    new_in = layers.Input(m.input.shape[1:], name=m.input.name.split(':')[0])
    tmap[id(m.input)] = new_in
    for l in m.layers:
        if isinstance(l, layers.InputLayer): continue
        n = l._inbound_nodes[0]
        ins = [tmap[id(t)] for t in tf.nest.flatten(n.input_tensors)]
        if type(l).__name__ == "TFOpLambda":
            fn = l.get_config()["function"]
            c = [a for a in tf.nest.flatten((n.call_args, n.call_kwargs)) if isinstance(a, (int, float))]
            assert len(c) == 1, (l.name, fn)
            new = AddConst(c[0], name=l.name) if fn.endswith("add") else MulConst(c[0], name=l.name)
            assert fn.endswith("add") or fn.endswith("multiply"), fn
        else:
            new = l.__class__.from_config(l.get_config())
        if isinstance(new, DEFAULT_Q):
            wrapped = Q.quantize_annotate_layer(new)
        elif isinstance(new, OUT_Q):
            wrapped = Q.quantize_annotate_layer(new, quantize_config=OutQ())
        else:
            wrapped = new  # ZeroPadding2D etc.: range-preserving
        out = wrapped(ins if len(ins) > 1 else ins[0])
        if l.weights:
            new.set_weights(l.get_weights())
        if isinstance(new, layers.BatchNormalization):
            new.trainable = False
        for t_old, t_new in zip(tf.nest.flatten(n.output_tensors), tf.nest.flatten(out)):
            tmap[id(t_old)] = t_new
    return K.Model(new_in, tmap[id(m.output)])

def make_qat(m):
    ann = rebuild_annotated(m)
    with Q.quantize_scope(SCOPE):
        q = Q.quantize_apply(ann)
    for l in q.layers:
        if isinstance(getattr(l, "layer", None), layers.BatchNormalization):
            l.trainable = False
    return ann, q

def guard_kernel_ranges(q, frac=1e-2, bias_frac=1e-2):
    """Floor each per-channel weight range at frac x the layer's largest channel range.
    ImageNet MobileNetV3 has dead SE channels (weights ~1e-16); their per-channel scale
    makes the int32 bias (bias / (in_scale * w_scale)) overflow at conversion, collapsing
    those channels. Dead channels still quantise to 0, so the Keras model is unchanged.
    Call right before conversion (training steps overwrite the LastValue ranges)."""
    n = 0
    for l in q.layers:
        vs = {v.name.split('/')[-1].split(':')[0]: v for v in l.weights}
        for k in list(vs):
            if 'kernel_min' in k:
                kmax = vs.get(k.replace('_min', '_max'))
                if kmax is None: continue
                lo, hi = vs[k].numpy(), kmax.numpy()
                tau = frac * float(max(abs(lo).max(), abs(hi).max()))
                # Absolute per-channel floor from the bias: int32 bias = b / (s_in * r/127) stays
                # < 2^31 for s_in down to ~1e-5 when r >= 1e-2*|b|. Needed for layers that are
                # near-dead as a whole (expanded_conv_6 SE Conv_1: all weight scales ~1e-6..1e-5).
                bvar = vs.get('bias')
                if bvar is not None and np.ndim(lo) == 1 and bvar.shape[-1] == lo.shape[-1]:
                    tau = np.maximum(tau, bias_frac * np.abs(bvar.numpy()))
                if np.all(tau == 0): continue
                vs[k].assign(np.minimum(lo, -tau)); kmax.assign(np.maximum(hi, tau)); n += 1
    return n
