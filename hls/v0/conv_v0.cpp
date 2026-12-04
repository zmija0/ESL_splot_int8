// V0: petle wprost, jeden MAC na takt, mapa wejsciowa w BRAM, wagi w ROM.
#include "types.h"
#include "weights.h"
#include "requant.h"

void conv_v0(const in_t in[CIN][IMG_H][IMG_W], out_t out[COUT][IMG_H][IMG_W]) {
#pragma HLS INTERFACE mode=ap_memory port=in  storage_type=ram_1p
#pragma HLS INTERFACE mode=ap_memory port=out storage_type=ram_1p
#pragma HLS INTERFACE mode=ap_ctrl_hs port=return

L_CO:
    for (int co = 0; co < COUT; co++) {
    L_OH:
        for (int oh = 0; oh < IMG_H; oh++) {
        L_OW:
            for (int ow = 0; ow < IMG_W; ow++) {
                acc_t acc = BIAS[co];
            L_CI:
                for (int ci = 0; ci < CIN; ci++) {
                L_KH:
                    for (int kh = 0; kh < KSIZE; kh++) {
                    L_KW:
                        for (int kw = 0; kw < KSIZE; kw++) {
#pragma HLS PIPELINE II=1
                            const int ih = oh + kh - PAD;
                            const int iw = ow + kw - PAD;
                            in_t xv = X_ZP;                       // padding = x_zp
                            if (ih >= 0 && ih < IMG_H && iw >= 0 && iw < IMG_W)
                                xv = in[ci][ih][iw];
                            const xd_t xd = (xd_t)xv - (xd_t)X_ZP;
                            const wd_t wd = (wd_t)WEIGHTS[co][ci][kh][kw] - (wd_t)W_ZP[co];
                            acc += (prod_t)(xd * wd);
                        }
                    }
                }
                out[co][oh][ow] = requant(acc, co);
            }
        }
    }
}
