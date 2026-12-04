# Krok 1: wezly grafu, initializery, forma kwantyzacji i test preprocessingu wejscia.
# Wynik: results/model_info.txt
import io
import os
import sys

import numpy as np
import onnx
import onnxruntime as ort
from onnx import numpy_helper

import common

N_ACC = 200


def describe(model):
    out = io.StringIO()
    g = model.graph
    p = lambda *a: print(*a, file=out)
    p("== opset:", [(o.domain or "ai.onnx", o.version) for o in model.opset_import if o.domain == ""])
    for i in g.input:
        dims = [d.dim_value for d in i.type.tensor_type.shape.dim]
        p(f"== wejscie grafu: {i.name} typ={onnx.TensorProto.DataType.Name(i.type.tensor_type.elem_type)} ksztalt={dims}")
    for o in g.output:
        p(f"== wyjscie grafu: {o.name}")
    p("\n== wezly:")
    for k, n in enumerate(g.node):
        attrs = {a.name: onnx.helper.get_attribute_value(a) for a in n.attribute}
        attrs = {k_: (v.decode() if isinstance(v, bytes) else v) for k_, v in attrs.items()}
        p(f"[{k}] {n.op_type}  name='{n.name}'")
        p(f"     wejscia : {list(n.input)}")
        p(f"     wyjscia : {list(n.output)}")
        if attrs:
            p(f"     atrybuty: {attrs}")
    p("\n== initializery (nazwa, dtype, ksztalt, przyklad):")
    for t in g.initializer:
        a = numpy_helper.to_array(t)
        p(f"  {t.name:50s} {str(a.dtype):8s} {str(a.shape):16s} {a.ravel()[:4]}")

    inits = {t.name: numpy_helper.to_array(t) for t in g.initializer}
    ops = [n.op_type for n in g.node]
    p("\n== forma kwantyzacji:")
    if "QLinearConv" in ops:
        p("  operator QLinearConv (format 'QOperator'), NIE QDQ (brak par DequantizeLinear->Conv->QuantizeLinear)")
    for n in g.node:
        if n.op_type == "QLinearConv":
            xzp, wv, wzp, yzp = inits[n.input[2]], inits[n.input[3]], inits[n.input[5]], inits[n.input[7]]
            ws = inits[n.input[4]]
            p(f"  {n.output[0]}: x={xzp.dtype} w={wv.dtype} y={yzp.dtype}, "
              f"w_scale {'per-channel' if ws.size > 1 else 'per-tensor'} ({ws.size}), "
              f"x_zp={int(xzp)}, w_zp={np.unique(wzp)}, y_zp={int(yzp)}")
    return out.getvalue()


def accuracy(model_path, n=N_ACC):
    imgs = common.load_idx_images()[:n]
    labels = common.load_idx_labels()[:n]
    sess = ort.InferenceSession(model_path, providers=["CPUExecutionProvider"])
    iname = sess.get_inputs()[0].name
    res = {}
    variants = {
        "raw 0..255": lambda x: x.astype(np.float32),
        "x/255 (0..1)": lambda x: x.astype(np.float32) / 255.0,
    }
    for name, f in variants.items():
        ok = 0
        for img, lab in zip(imgs, labels):
            y = sess.run(None, {iname: f(img).reshape(1, 1, 28, 28)})[0]
            ok += int(np.argmax(y) == lab)
        res[name] = ok / n
    return res


def main():
    common.ensure_dirs()
    model = onnx.load(common.MODEL_PATH)
    txt = describe(model)
    acc = accuracy(common.MODEL_PATH)
    txt += f"\n== test preprocessingu na {N_ACC} obrazkach t10k (onnxruntime {ort.__version__}):\n"
    for k, v in acc.items():
        txt += f"  {k:14s}: trafnosc {100 * v:.1f}%\n"
    best = max(acc, key=acc.get)
    txt += f"  -> wybrany preprocessing: {best} (Input3_scale=1.0, Input3_zero_point=0, wiec kwantyzacja wejscia to identycznosc)\n"
    print(txt)
    with open(os.path.join(common.RESULTS_DIR, "model_info.txt"), "w", encoding="utf-8") as f:
        f.write(txt)
    assert best == "raw 0..255", "preprocessing inny niz zalozony w common.preprocess!"
    assert acc[best] > 0.95


if __name__ == "__main__":
    sys.exit(main())
