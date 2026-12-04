// Requantyzacja int32 -> uint8, jak w python/bit_model.py:
//   y = sat(((acc * M0[co]) + 2^(SHIFT[co]-1)) >> SHIFT[co] + Y_ZP)
#ifndef REQUANT_H
#define REQUANT_H

#include "types.h"
#include "weights.h"

static out_t requant(acc_t acc, int co) {
#pragma HLS INLINE
    const shift_t sh = SHIFT[co];
    rq_t prod = (rq_t)acc * (rq_t)M0[co];
    rq_t half = ((rq_t)1) << (sh - 1);
    rq_t q    = (prod + half) >> sh;          // przesuniecie arytmetyczne
    rq_t y    = q + (rq_t)Y_ZP;
    if (y < Y_MIN) y = Y_MIN;                  // ReLU (Y_ZP = 0, typ uint8)
    if (y > Y_MAX) y = Y_MAX;
    return (out_t)y;
}

#endif // REQUANT_H
