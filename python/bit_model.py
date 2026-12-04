# Krok 4: model bitowy splotu na liczbach calkowitych (wzorzec dla HLS).
#   acc = sum (x - x_zp)*(w - w_zp) + bias        (int32, padding wartoscia x_zp)
#   y   = sat_u8(round(acc * M0 >> shift) + y_zp) (iloczyn w int64)
# Porownuje kilka wariantow zaokraglania z onnxruntime -> results/bitmodel_vs_ort.md
import os
import sys

import numpy as np

import common

M0_BITS = 31  # M0 w [2^30, 2^31), miesci sie w int32


def quantize_multiplier(m, bits=M0_BITS):
    # M ~= M0 * 2^-shift
    m = float(m)
    assert 0.0 < m < 1.0
    mant, exp = np.frexp(m)
    m0 = int(round(mant * (1 << bits)))
    shift = bits - int(exp)
    if m0 == (1 << bits):
        m0 //= 2
        shift -= 1
    return m0, shift


def multipliers_from_float32(m32):
    # mnoznik z 24-bitowa mantysa, tak jak float32 w onnxruntime
    m0s, shs = [], []
    for v in np.asarray(m32, dtype=np.float32):
        mant, exp = np.frexp(np.float64(v))
        m0 = int(mant * (1 << 24))
        assert m0 / (1 << 24) == mant
        m0s.append(m0); shs.append(24 - int(exp))
    return np.array(m0s, dtype=np.int64), np.array(shs, dtype=np.int64)


def ort_scales(p):
    xs, ws, ys = np.float32(p["x_scale"]), p["w_scale"].astype(np.float32), np.float32(p["y_scale"])
    return (xs * ws / ys).astype(np.float32)


def conv_acc(x, p):
    w = p["w"].astype(np.int64) - p["w_zp"].astype(np.int64).reshape(-1, 1, 1, 1)
    x_zp = int(p["x_zp"])
    pt, pl, pb, pr = [int(v) for v in p["pads"]]
    cout, cin, kh, kw = w.shape
    n, _, h, wd = x.shape
    xp = np.full((n, cin, h + pt + pb, wd + pl + pr), x_zp, dtype=np.int64)  # padding = x_zp
    xp[:, :, pt:pt + h, pl:pl + wd] = x
    xp -= x_zp
    oh, ow = h + pt + pb - kh + 1, wd + pl + pr - kw + 1
    acc = np.zeros((n, cout, oh, ow), dtype=np.int64)
    for i in range(kh):
        for j in range(kw):
            patch = xp[:, :, i:i + oh, j:j + ow]
            acc += np.einsum("nchw,oc->nohw", patch, w[:, :, i, j])
    acc += p["bias"].astype(np.int64).reshape(1, -1, 1, 1)
    assert acc.min() >= -(2 ** 31) and acc.max() < 2 ** 31, "akumulator nie miesci sie w int32"
    return acc


def conv_acc_loops(x1, p):
    # to samo petlami w kolejnosci jak w HLS V0 (kontrola dla jednego obrazu)
    w, bias = p["w"].astype(int), p["bias"].astype(int)
    x_zp, w_zp = int(p["x_zp"]), p["w_zp"].astype(int)
    pt, pl = int(p["pads"][0]), int(p["pads"][1])
    cout, cin, kh, kw = w.shape
    _, h, wd = x1.shape
    acc = np.zeros((cout, h, wd), dtype=np.int64)
    for co in range(cout):
        for oh in range(h):
            for ow in range(wd):
                a = int(bias[co])
                for ci in range(cin):
                    for i in range(kh):
                        for j in range(kw):
                            ih, iw = oh + i - pt, ow + j - pl
                            xv = int(x1[ci, ih, iw]) if (0 <= ih < h and 0 <= iw < wd) else x_zp
                            a += (xv - x_zp) * (int(w[co, ci, i, j]) - int(w_zp[co]))
                acc[co, oh, ow] = a
    return acc


def rshift_round(prod, shift, mode):
    sh = shift.reshape(1, -1, 1, 1)
    half = np.left_shift(np.int64(1), sh - 1)
    if mode == "half_up":            # (p + 2^(s-1)) >> s
        return np.right_shift(prod + half, sh)
    if mode == "half_away":          # od zera przy remisie
        mag = np.right_shift(np.abs(prod) + half, sh)
        return np.where(prod < 0, -mag, mag)
    if mode == "half_even":          # do parzystej przy remisie (jak nearbyint)
        q = np.right_shift(prod, sh)
        r = prod - np.left_shift(q, sh)
        up = (r > half) | ((r == half) & ((q & 1) == 1))
        return q + up.astype(np.int64)
    if mode == "floor":
        return np.right_shift(prod, sh)
    raise ValueError(mode)


def requant(acc, m0, shift, y_zp, mode, qmin=0, qmax=255):
    prod = acc * m0.reshape(1, -1, 1, 1)
    y = rshift_round(prod, shift, mode) + int(y_zp)
    return np.clip(y, qmin, qmax).astype(np.uint8)


def requant_float_ort(acc, scales32, y_zp):
    # emulacja onnxruntime (float32 + nearbyint), tylko do porownania
    f = acc.astype(np.float32) * scales32.reshape(1, -1, 1, 1)
    y = np.rint(f).astype(np.int64) + int(y_zp)
    return np.clip(y, 0, 255).astype(np.uint8)


def compare(a, b):
    d = a.astype(int) - b.astype(int)
    nz = d[d != 0]
    hist = {int(k): int(v) for k, v in zip(*np.unique(nz, return_counts=True))} if nz.size else {}
    return int(np.count_nonzero(d)), int(np.abs(d).max()) if d.size else 0, hist


CHOSEN = ("M0 31b (Q31)", "half_up")   # wariant uzyty w HLS


def main():
    common.ensure_dirs()
    p = dict(np.load(common.CONV2_PARAMS_PATH))
    io = np.load(common.CONV2_ORT_PATH)
    x, y_ort = io["x"], io["y"]

    acc = conv_acc(x, p)
    assert np.array_equal(conv_acc_loops(x[0], p), acc[0]), "petle != einsum"

    m_exact = p["x_scale"].astype(np.float64) * p["w_scale"].astype(np.float64) / p["y_scale"].astype(np.float64)
    q31 = [quantize_multiplier(m) for m in m_exact]
    m0_31 = np.array([a for a, _ in q31], dtype=np.int64)
    sh_31 = np.array([b for _, b in q31], dtype=np.int64)
    s32 = ort_scales(p)
    m0_24, sh_24 = multipliers_from_float32(s32)

    variants = {}
    for mname, (m0, sh) in {"M0 31b (Q31)": (m0_31, sh_31), "M0 24b (=float32 ORT)": (m0_24, sh_24)}.items():
        for mode in ("half_up", "half_even", "half_away", "floor"):
            variants[(mname, mode)] = requant(acc, m0, sh, p["y_zp"], mode)
    y_float = requant_float_ort(acc, s32, p["y_zp"])

    total = y_ort.size
    lines = ["# Model bitowy vs onnxruntime\n",
             f"Obrazkow: {x.shape[0]} (pierwsze z t10k), pikseli wyjsciowych: {total} "
             f"({x.shape[0]} x 16 x 14 x 14).\n",
             f"Akumulator: zakres [{acc.min()}, {acc.max()}] -> potrzeba "
             f"{int(np.ceil(np.log2(max(abs(acc.min()), acc.max() + 1)))) + 1} bitow ze znakiem (uzywamy int32).\n",
             "Mnozniki per-channel (M = x_scale*w_scale/y_scale):\n",
             "| co | M (float64) | M0 (Q31) | shift | M0 (float32 ORT) | shift |",
             "|---:|---:|---:|---:|---:|---:|"]
    for c in range(len(m_exact)):
        lines.append(f"| {c} | {m_exact[c]:.9e} | {m0_31[c]} | {sh_31[c]} | {m0_24[c]} | {sh_24[c]} |")
    lines += ["", "## Zgodnosc z onnxruntime", "",
              "| wariant | zaokraglanie | niezgodne piksele | % | max roznica | histogram roznic (bit - ort) |",
              "|---|---|---:|---:|---:|---|"]
    for (mname, mode), yb in variants.items():
        n, mx, h = compare(yb, y_ort)
        mark = " **(wybrany)**" if (mname, mode) == CHOSEN else ""
        lines.append(f"| {mname}{mark} | {mode} | {n} | {100 * n / total:.4f} | {mx} | {h} |")
    n, mx, h = compare(y_float, y_ort)
    lines.append(f"| emulacja float32 ORT (nie-calkowita, odniesienie) | nearbyint | {n} | {100 * n / total:.4f} | {mx} | {h} |")

    y_bit = variants[CHOSEN]
    n_bad, mx, _ = compare(y_bit, y_ort)
    idx = np.argwhere(y_bit != y_ort)
    lines += ["", f"## Niezgodnosci wybranego wariantu ({CHOSEN[0]}, {CHOSEN[1]})", ""]
    if len(idx):
        lines.append("| obraz,co,oh,ow | acc | acc*M (dokladnie) | bit | ort |")
        lines.append("|---|---:|---:|---:|---:|")
        for (nn, c, i, j) in idx[:20]:
            a = int(acc[nn, c, i, j])
            lines.append(f"| {nn},{c},{i},{j} | {a} | {a * m_exact[c]:.6f} | {y_bit[nn, c, i, j]} | {y_ort[nn, c, i, j]} |")
        lines.append("")
        lines.append("Roznice wystepuja tylko gdy acc*M lezy (prawie) dokladnie na polowce .5: onnxruntime "
                     "liczy w float32 (iloczyn zaokraglony do 24 bitow mantysy) i zaokragla nearbyint "
                     "(half-to-even), a model bitowy liczy iloczyn dokladnie w int64.")
    else:
        lines.append("Brak niezgodnosci - model bitowy zgodny z onnxruntime bit w bit na wszystkich pikselach.")

    rep = "\n".join(lines) + "\n"
    print(rep)
    with open(os.path.join(common.RESULTS_DIR, "bitmodel_vs_ort.md"), "w", encoding="utf-8") as f:
        f.write(rep)

    np.savez_compressed(common.CONV2_BIT_PATH, y=y_bit, m0=m0_31 if CHOSEN[0].startswith("M0 31") else m0_24,
             shift=sh_31 if CHOSEN[0].startswith("M0 31") else sh_24, mode=CHOSEN[1])
    assert mx <= 1, "roznica wieksza niz 1 LSB!"


if __name__ == "__main__":
    sys.exit(main())
