// Typy danych splotu (szerokosci jak w modelu).
#ifndef TYPES_H
#define TYPES_H

#include <ap_int.h>

typedef ap_uint<8>  in_t;    // aktywacja wejsciowa: uint8
typedef ap_uint<8>  out_t;   // aktywacja wyjsciowa: uint8 (po ReLU/nasyceniu)
typedef ap_int<8>   w_t;     // waga: int8 (takze w_zp)
typedef ap_int<9>   xd_t;    // x - x_zp
typedef ap_int<9>   wd_t;    // w - w_zp
typedef ap_int<18>  prod_t;  // (x - x_zp) * (w - w_zp)
typedef ap_int<32>  acc_t;   // akumulator i bias
typedef ap_uint<31> m0_t;    // M0 w [2^30, 2^31)
typedef ap_uint<6>  shift_t; // tu 40..41
typedef ap_int<64>  rq_t;    // acc * M0

#endif // TYPES_H
