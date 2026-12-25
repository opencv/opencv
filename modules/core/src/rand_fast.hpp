// This file is part of OpenCV project.
// It is subject to the license terms in the LICENSE file found in the top-level directory
// of this distribution and at http://opencv.org/license.html

// Shared definitions of cv::RNGFast: the state layout and the scalar reference of the
// generator. The vector kernels live in rand_fast.simd.hpp.
//
// Generator: 16 interleaved SFC32 lanes (Chris Doty-Humphrey's "small fast counting" generator)
// that share one 32-bit counter. The logical lane count is fixed at 16 whatever the SIMD
// width, so every CPU target (scalar, SSE2, NEON, AVX2, AVX-512, RVV) produces the same stream:
//   word 16*t + l = output of lane l at step t.
// State layout (unsigned words): a[16], b[16], c[16], counter, pad[15], buf[32], pos.

#ifndef OPENCV_CORE_RAND_FAST_HPP
#define OPENCV_CORE_RAND_FAST_HPP

#include "precomp.hpp"

namespace cv { namespace rngfast {

enum
{
    LANES = 16,
    OFF_A = 0,
    OFF_B = LANES,
    OFF_C = 2 * LANES,
    OFF_CNT = 3 * LANES,
    OFF_BUF = 4 * LANES,            // two steps of raw words kept between calls
    BUF_WORDS = 2 * LANES,
    OFF_POS = OFF_BUF + BUF_WORDS,  // words of buf already consumed, BUF_WORDS = empty
    STATE_WORDS = OFF_POS + 1
};

static inline uint64 splitmix64(uint64& x)
{
    uint64 z = (x += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

// One step of every lane; out receives LANES words.
static inline void stepScalar(unsigned* st, unsigned* out)
{
    unsigned* a = st + OFF_A;
    unsigned* b = st + OFF_B;
    unsigned* c = st + OFF_C;
    const unsigned cnt = st[OFF_CNT];
    for (int l = 0; l < LANES; l++)
    {
        const unsigned t = a[l] + b[l] + cnt;
        a[l] = b[l] ^ (b[l] >> 9);
        b[l] = c[l] + (c[l] << 3);
        c[l] = ((c[l] << 21) | (c[l] >> 11)) + t;
        out[l] = t;
    }
    st[OFF_CNT] = cnt + 1;
}

static inline void seedState(unsigned* st, uint64 seed)
{
    std::memset(st, 0, STATE_WORDS * sizeof(unsigned));
    uint64 sm = seed;
    for (int i = 0; i < 3 * LANES; i += 2)
    {
        const uint64 z = splitmix64(sm);
        st[i] = (unsigned)z;
        st[i + 1] = (unsigned)(z >> 32);
    }
    st[OFF_CNT] = 1;
    unsigned tmp[LANES];
    for (int i = 0; i < 16; i++)
        stepScalar(st, tmp);
    st[OFF_POS] = BUF_WORDS;
}

}} // namespace

#endif
