"""Freeze 1n's frequency warp into the front end (optional item 5).

1n's LearnableFrequencyWarp is, after training, a fixed selection of 64 of the 513
FFT bins: 64 STRIDED_SLICE ops + one 64-input CONCATENATION (TFLM's concat kernel caps
inputs at 10, so 1n never ran on the H7). The breakpoint/width parameters receive no
gradient through the int cast, so the selection is constant. This script cuts those 65
ops out of the INT8 .tflite: the new graph input is the concat output (1,184,64,1) with
the same quantisation, and the 64 selected bin indices are written out for the front end
(compute only those 64 FFT bins on the device). Bit-exact check against the original.
"""
import sys, json, numpy as np, tensorflow as tf
from tensorflow.lite.python.interpreter import OpResolverType
from tensorflow.lite.tools import flatbuffer_utils as fu

src, dst = sys.argv[1], sys.argv[2]
m = fu.read_model(src)
sg = m.subgraphs[0]
opname = lambda op: [k for k, v in tf.lite.experimental.BuiltinOpCodes.__dict__.items() if v == m.operatorCodes[op.opcodeIndex].builtinCode] if hasattr(tf.lite, 'experimental') and hasattr(tf.lite.experimental, 'BuiltinOpCodes') else None
from tensorflow.lite.python import schema_py_generated as S
code = lambda op: max(m.operatorCodes[op.opcodeIndex].builtinCode, m.operatorCodes[op.opcodeIndex].deprecatedBuiltinCode)
inp = sg.inputs[0]
slices = [op for op in sg.operators if code(op) == S.BuiltinOperator.STRIDED_SLICE and op.inputs[0] == inp]
concat = [op for op in sg.operators if code(op) == S.BuiltinOperator.CONCATENATION]
assert len(slices) == 64 and len(concat) == 1, (len(slices), len(concat))
concat = concat[0]
# selected bin per concat input, in concat order
slice_by_out = {op.outputs[0]: op for op in slices}
bins = []
for t in concat.inputs:
    op = slice_by_out[t]
    begin = np.frombuffer(bytes(m.buffers[sg.tensors[op.inputs[1]].buffer].data), np.int32)
    bins.append(int(begin[2]))
new_in = concat.outputs[0]
sg.operators = [op for op in sg.operators if op is not concat and op not in slices]
sg.inputs = np.array([new_in], dtype=np.int32)
fu.write_model(m, dst)
json.dump({"selected_fft_bins": bins, "n_fft_bins": 513}, open(dst.replace('.tflite', '_bins.json'), 'w'))

def run(path, x):
    it = tf.lite.Interpreter(path, experimental_op_resolver_type=OpResolverType.BUILTIN_WITHOUT_DEFAULT_DELEGATES)
    it.allocate_tensors(); i = it.get_input_details()[0]; o = it.get_output_details()[0]
    it.set_tensor(i['index'], x); it.invoke(); return it.get_tensor(o['index']), it
rng = np.random.default_rng(0); same = 0; N = 20
for _ in range(N):
    x = rng.integers(-128, 128, (1, 184, 513, 1), dtype=np.int8)
    a, _ = run(src, x); b, it2 = run(dst, x[:, :, bins, :])
    same += np.array_equal(a, b)
ops = sorted({d['op_name'] for d in it2._get_ops_details()})
print(f"bins: {bins}\nunique bins: {len(set(bins))}\nbit-exact outputs: {same}/{N}\nops: {ops}\nnew input: {it2.get_input_details()[0]['shape']}")
