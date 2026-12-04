// V2: jak V1 (bufor linii i okno 5x5), ale wszystkie 8 kanalow wejsciowych liczone rownolegle.
// W jednym takcie: 8 okien x 25 = 200 MAC dla jednego kanalu wyjsciowego.
// Wejscie podzielone na 8 pamieci (osobna na kanal), wagi podzielone po ci, kh, kw.
#include "types.h"
#include "weights.h"
#include "requant.h"

#define LB_ROWS (KSIZE - 1)

void conv_v2(const in_t in[CIN][IMG_H][IMG_W], out_t out[COUT][IMG_H][IMG_W]) {
#pragma HLS INTERFACE mode=ap_memory port=in  storage_type=ram_1p
#pragma HLS INTERFACE mode=ap_memory port=out storage_type=ram_1p
#pragma HLS INTERFACE mode=ap_ctrl_hs port=return
#pragma HLS ARRAY_PARTITION variable=in dim=1 type=complete

    // 200 wag danego kanalu wyjsciowego w jednym takcie
#pragma HLS ARRAY_PARTITION variable=WEIGHTS dim=2 type=complete
#pragma HLS ARRAY_PARTITION variable=WEIGHTS dim=3 type=complete
#pragma HLS ARRAY_PARTITION variable=WEIGHTS dim=4 type=complete

    in_t lb[CIN][LB_ROWS][IMG_W];          // 4 poprzednie wiersze kazdego kanalu
#pragma HLS ARRAY_PARTITION variable=lb dim=1 type=complete
#pragma HLS ARRAY_PARTITION variable=lb dim=2 type=complete
    in_t win[CIN][KSIZE][KSIZE];           // okna, win[ci][0][0] = lewy gorny rog
#pragma HLS ARRAY_PARTITION variable=win dim=0 type=complete

    // r, c: pozycja najnowszego piksela okna; wyjscie (r - PAD, c - PAD)
L_R:
    for (int r = 0; r < IMG_H + PAD; r++) {
    L_C:
        for (int c = 0; c < IMG_W + PAD; c++) {
        L_CO:
            for (int co = 0; co < COUT; co++) {
#pragma HLS PIPELINE II=1
                if (co == 0) {
                    for (int ci = 0; ci < CIN; ci++) {
                        in_t col[KSIZE];
#pragma HLS ARRAY_PARTITION variable=col type=complete
                        if (c < IMG_W) {
                            const in_t pix = (r < IMG_H) ? in[ci][r][c] : (in_t)X_ZP;
                            for (int k = 0; k < LB_ROWS; k++) {
                                // wiersze nad obrazem to padding
                                col[k] = (r + k - LB_ROWS < 0) ? (in_t)X_ZP : lb[ci][k][c];
                            }
                            col[LB_ROWS] = pix;
                            for (int k = 0; k < LB_ROWS - 1; k++)
                                lb[ci][k][c] = lb[ci][k + 1][c];
                            lb[ci][LB_ROWS - 1][c] = pix;
                        } else {
                            for (int k = 0; k < KSIZE; k++) col[k] = X_ZP;   // prawy padding
                        }
                        for (int kh = 0; kh < KSIZE; kh++) {
                            for (int kw = 0; kw < KSIZE - 1; kw++)
                                win[ci][kh][kw] = (c == 0) ? (in_t)X_ZP : win[ci][kh][kw + 1];  // lewy padding
                            win[ci][kh][KSIZE - 1] = col[kh];
                        }
                    }
                }

                acc_t acc = BIAS[co];
                for (int ci = 0; ci < CIN; ci++) {
                    for (int kh = 0; kh < KSIZE; kh++) {
                        for (int kw = 0; kw < KSIZE; kw++) {
                            const xd_t xd = (xd_t)win[ci][kh][kw] - (xd_t)X_ZP;
                            const wd_t wd = (wd_t)WEIGHTS[co][ci][kh][kw] - (wd_t)W_ZP[co];
                            acc += (prod_t)(xd * wd);
                        }
                    }
                }

                if (r >= PAD && c >= PAD)
                    out[co][r - PAD][c - PAD] = requant(acc, co);
            }
        }
    }
}
