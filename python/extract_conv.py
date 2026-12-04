# Kroki 2-3: parametry drugiego QLinearConv oraz jego wejscia/wyjscia z onnxruntime.
# Wyniki: data/conv2_params.npz, data/conv2_ort_io.npz, results/conv2_params.txt
import os
import sys

import numpy as np
import onnx
import onnxruntime as ort
from onnx import helper, numpy_helper

import common


def same_pads(in_size, k, s, upper=True):
    # padding dla auto_pad=SAME_*
    out = -(-in_size // s)
    total = max((out - 1) * s + k - in_size, 0)
    small, big = total // 2, total - total // 2
    return (small, big) if upper else (big, small), out


def main():
    common.ensure_dirs()
    model = onnx.load(common.MODEL_PATH)
    g = model.graph
    inits = {t.name: numpy_helper.to_array(t) for t in g.initializer}
    convs = [n for n in g.node if n.op_type == "QLinearConv"]
    assert len(convs) == 2, "spodziewano sie dwoch QLinearConv"
    n = convs[1]
    attrs = {a.name: helper.get_attribute_value(a) for a in n.attribute}
    attrs = {k: (v.decode() if isinstance(v, bytes) else v) for k, v in attrs.items()}

    x_name, out_name = n.input[0], n.output[0]
    x_scale, x_zp = inits[n.input[1]], inits[n.input[2]]
    w, w_scale, w_zp = inits[n.input[3]], inits[n.input[4]], inits[n.input[5]]
    y_scale, y_zp = inits[n.input[6]], inits[n.input[7]]
    bias = inits[n.input[8]]
    cout, cin, kh, kw = w.shape

    # kopia modelu z wejsciem i wyjsciem splotu jako dodatkowymi wyjsciami grafu
    tap = onnx.load(common.MODEL_PATH)
    for name in (x_name, out_name):
        tap.graph.output.append(helper.make_tensor_value_info(name, onnx.TensorProto.UINT8, None))
    onnx.save(tap, common.TAP_MODEL_PATH)

    imgs = common.load_idx_images()[: common.N_IMAGES_ORT]
    labels = common.load_idx_labels()[: common.N_IMAGES_ORT]
    sess = ort.InferenceSession(common.TAP_MODEL_PATH, providers=["CPUExecutionProvider"])
    iname = sess.get_inputs()[0].name
    xs, ys, preds = [], [], []
    for img in imgs:
        logits, xq, yq = sess.run(None, {iname: common.preprocess(img)})
        xs.append(xq[0]); ys.append(yq[0]); preds.append(int(np.argmax(logits)))
    xs, ys = np.stack(xs), np.stack(ys)
    H, W = xs.shape[2], xs.shape[3]
    strides = attrs.get("strides", [1, 1])
    (pt, pb), oh = same_pads(H, kh, strides[0], attrs.get("auto_pad") == "SAME_UPPER")
    (pl, pr), ow = same_pads(W, kw, strides[1], attrs.get("auto_pad") == "SAME_UPPER")
    assert ys.shape[1:] == (cout, oh, ow)
    assert xs.dtype == np.uint8 and ys.dtype == np.uint8

    np.savez(common.CONV2_PARAMS_PATH, w=w, bias=bias, w_scale=w_scale, w_zp=w_zp,
             x_scale=x_scale, x_zp=x_zp, y_scale=y_scale, y_zp=y_zp,
             pads=np.array([pt, pl, pb, pr]), strides=np.array(strides),
             x_dtype=str(xs.dtype), y_dtype=str(ys.dtype))
    np.savez(common.CONV2_ORT_PATH, x=xs, y=ys, labels=labels, preds=np.array(preds))

    relu_nodes = [m for m in g.node if m.op_type in ("Relu", "Clip")]
    txt = []
    p = txt.append
    p(f"Wezel: QLinearConv, wyjscie '{out_name}', wejscie '{x_name}'")
    p(f"Wejscie : {cin} x {H} x {W}, typ {xs.dtype}, x_scale={float(x_scale):.7g}, x_zp={int(x_zp)}")
    p(f"Wyjscie : {cout} x {oh} x {ow}, typ {ys.dtype}, y_scale={float(y_scale):.7g}, y_zp={int(y_zp)}")
    p(f"Wagi    : {w.shape} {w.dtype}, zakres [{w.min()}, {w.max()}], w_zp={np.unique(w_zp)} (per-channel, {w_zp.size})")
    p(f"w_scale : per-channel {w_scale.dtype}, min {w_scale.min():.6g}, max {w_scale.max():.6g}")
    p(f"Bias    : {bias.shape} {bias.dtype}, zakres [{bias.min()}, {bias.max()}] (bias_scale = x_scale*w_scale, zp=0)")
    p(f"Atrybuty: {attrs}")
    p(f"Padding : auto_pad={attrs.get('auto_pad')} -> pads [top,left,bottom,right] = {[pt, pl, pb, pr]}, stride={strides}")
    p(f"ReLU    : osobnych wezlow Relu/Clip w grafie: {len(relu_nodes)}. ReLU jest wliczone w wezel - "
      f"y_zp={int(y_zp)} i typ uint8, wiec nasycenie do [0,255] po requantyzacji obcina ujemne wartosci (= ReLU).")
    p(f"MAC/obraz: {cout}*{oh}*{ow}*{cin}*{kh}*{kw} = {cout * oh * ow * cin * kh * kw}")
    p(f"Statystyki ORT ({len(xs)} obrazkow): x in [{xs.min()},{xs.max()}], y in [{ys.min()},{ys.max()}], "
      f"udzial zer w y = {100 * np.mean(ys == 0):.1f}%; trafnosc klasyfikacji {100 * np.mean(np.array(preds) == labels):.1f}%")
    s = "\n".join(txt)
    print(s)
    with open(os.path.join(common.RESULTS_DIR, "conv2_params.txt"), "w", encoding="utf-8") as f:
        f.write(s + "\n")


if __name__ == "__main__":
    sys.exit(main())
