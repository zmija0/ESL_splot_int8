# Krok 5: hls/common/weights.h oraz wektory testowe data/tv_in_XX.txt, data/tv_out_XX.txt
# (jedna liczba na linie, kolejnosc [C][H][W], wyjscia z modelu bitowego).
import os
import sys

import numpy as np

import common


def c_array(name, ctype, arr, per_line=16):
    flat = arr.ravel()
    dims = "".join(f"[{d}]" for d in arr.shape)
    body = []
    for i in range(0, flat.size, per_line):
        body.append("    " + ", ".join(str(int(v)) for v in flat[i:i + per_line]))
    return f"static const {ctype} {name}{dims} = {{\n" + ",\n".join(body) + "\n};\n"


def main():
    common.ensure_dirs()
    p = dict(np.load(common.CONV2_PARAMS_PATH))
    io = np.load(common.CONV2_ORT_PATH)
    bit = np.load(common.CONV2_BIT_PATH)
    w, bias = p["w"], p["bias"]
    cout, cin, k, _ = w.shape
    x, y = io["x"], bit["y"]
    h, wd = x.shape[2], x.shape[3]
    pad = int(p["pads"][0])
    assert all(int(v) == pad for v in p["pads"]) and list(p["strides"]) == [1, 1]
    m0, shift = bit["m0"], bit["shift"]
    assert m0.max() < 2 ** 31 and str(bit["mode"]) == "half_up"

    hdr = [
        "// Plik generowany przez python/export.py.",
        "// Drugi splot MNIST-12-int8: uint8 x int8 -> uint8, w_scale per-channel, ReLU przez nasycenie (y_zp = 0).",
        "#ifndef WEIGHTS_H",
        "#define WEIGHTS_H",
        "",
        '#include "types.h"',
        "",
        f"#define CIN   {cin}",
        f"#define COUT  {cout}",
        f"#define IMG_H {h}",
        f"#define IMG_W {wd}",
        f"#define KSIZE {k}",
        f"#define PAD   {pad}",
        f"#define NUM_MAC ({cout}*{h}*{wd}*{cin}*{k}*{k})",
        "",
        f"#define X_ZP  {int(p['x_zp'])}",
        f"#define Y_ZP  {int(p['y_zp'])}",
        f"#define Y_MIN 0",
        f"#define Y_MAX 255",
        "",
        "// x_scale*w_scale[co]/y_scale ~= M0[co] * 2^-SHIFT[co]",
        "",
        c_array("W_ZP", "w_t", p["w_zp"].astype(np.int64)),
        c_array("WEIGHTS", "w_t", w.astype(np.int64)),
        c_array("BIAS", "acc_t", bias.astype(np.int64), per_line=8),
        c_array("M0", "m0_t", m0.astype(np.int64), per_line=4),
        c_array("SHIFT", "shift_t", shift.astype(np.int64)),
        "#endif // WEIGHTS_H",
        "",
    ]
    with open(os.path.join(common.HLS_COMMON_DIR, "weights.h"), "w", encoding="ascii", newline="\n") as f:
        f.write("\n".join(hdr))

    for i in range(common.N_TV):
        np.savetxt(os.path.join(common.DATA_DIR, f"tv_in_{i:02d}.txt"), x[i].reshape(-1), fmt="%d")
        np.savetxt(os.path.join(common.DATA_DIR, f"tv_out_{i:02d}.txt"), y[i].reshape(-1), fmt="%d")
    print(f"weights.h + {common.N_TV} par wektorow testowych zapisane "
          f"(wejscie {cin}x{h}x{wd}, wyjscie {cout}x{h}x{wd}); "
          f"zgodnosc tv_out z ORT dla tych obrazkow: "
          f"{int(np.count_nonzero(y[:common.N_TV] != io['y'][:common.N_TV]))} roznic")


if __name__ == "__main__":
    sys.exit(main())
