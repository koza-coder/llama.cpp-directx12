#include "common.hlsli"

// Tiled matrix product for the prompt path: dst[row, col] = sum_k src0[row, k] * src1[col, k].
//
// The matrix-vector kernel re-reads src0 once per group of 4 columns, which is the right shape for
// single token decoding and the wrong one for a long prompt. Here a workgroup owns a TILE_M x TILE_N
// tile of dst and walks k in steps of TILE_K: each step dequantizes TILE_M x TILE_K weights into
// groupshared once and every one of them is then used TILE_N times from there. Accumulators live in
// registers, so there is no reduction tree and no groupshared traffic per output.
//
// TILE_K is 32: one Q4_0/Q8_0 block, and one sub-block of a K-quant super-block, so a tile never
// straddles a scale boundary.
//
// The dequantization mirrors dequant_row.hlsli, which the matrix-vector kernel uses and which the op
// suite covers; only the loop shape differs (a contiguous run of 32 instead of a lane-strided walk).
//
// defines: SRC0_<TYPE>, SRC1_F16 (f16 columns instead of f32). F32, F16, Q4_0, Q8_0, Q4_K and Q6_K have
// their own loader below; every other type with 32-value blocks uses dot_row from dequant_row.hlsli.
// MMID: mul_mat_id. Each workgroup takes one tile of the table that mul_mat_id_prep.hlsl makes: one
// expert and up to TILE_N of its (token, slot) pairs as the columns.
// src0 offsets/strides are in elements for float types and in blocks for quant types.

#if defined(BIG_TILE)
#if defined(SRC0_Q3_K)
// exp1617: scale i (0..15) of a super-block: 6 bits, the low 4 as nibbles of bytes 0..7, the high 2 in bytes 8..11; minus 32
int q3k_scale(uint i, uint w0, uint w1, uint w2) {
    const uint lo = (byte_of((i & 4u) ? w1 : w0, i & 3u) >> (i < 8u ? 0u : 4u)) & 0xFu;
    const uint hi = (byte_of(w2, i & 3u) >> (2u * (i / 4u))) & 3u;
    return (int) (lo | (hi << 4)) - 32;
}
#endif
#if defined(BT_DP4A)
// exp617/exp622: integer-dot variant of the BIG_TILE kernel. Weights stay quantized (Q4_0 nibbles - 8, or Q8_0 bytes) and are packed 4 per word;
// the f32 columns are quantized to int8 per 32-block (Q8_0 style, scale = amax / 127) while they are staged; the 32-element block product is
// 8 dot4add_i8packed per output and one scale multiply-add. Needs SM 6.4. Tile 128 x 64 (8 x 4 per thread) or 64 x 32 (4 x 2).
#if defined(SRC0_Q4_K) || defined(SRC0_Q5_K)
#define A_MODE 1        // value = dl * q - ml (q 0..15): sum = dl * isum - ml * (sum of the int8 column values)
#elif defined(SRC0_Q3_K) || defined(SRC0_Q6_K)
#define A_MODE 2        // value = d * sc * (q - 32) (Q3_K: q - 4), one scale per 16 values: sum = sc0 * isum(0..15) + sc1 * isum(16..31)
#else
#define A_MODE 0        // Q4_0 / Q8_0: value = d * q
#endif
#define TILE_M BT_TM
#define TILE_N BT_TN
#define TILE_K 32
#define NTHREADS 256
#define REG_M BT_RM
#define REG_N BT_RN
#define TH_Y (TILE_M / REG_M)
#define TH_X (TILE_N / REG_N)
#define A_SPLIT (NTHREADS / TILE_M)     // threads per src0 row in the staging
#define A_ELEMS (32 / A_SPLIT)          // block elements per staging thread
#define A_WORDS (A_ELEMS / 4)
#define B_PARTS (NTHREADS / TILE_N)     // threads per src1 column in the staging
#define B_ELEMS (32 / B_PARTS)
#define B_WORDS (B_ELEMS / 4)
#if A_MODE != 0 && A_SPLIT != 2
#error "K-quant DP4a staging needs two threads per row (TILE_M 128)"
#endif

RWByteAddressBuffer src1 : register(u0);
RWByteAddressBuffer src0 : register(u1);
RWByteAddressBuffer dst  : register(u2);

cbuffer Params : register(b0) {
    uint offset_src0;
    uint offset_src1;
    uint offset_dst;
    uint m;
    uint n;
    uint k;
    uint stride_01;
    uint stride_02;
    uint stride_03;
    uint stride_11;
    uint stride_12;
    uint stride_13;
    uint ne2;
    uint broadcast2;
    uint broadcast3;
    uint n_batches;
    uint nwg_x;
};

groupshared uint  Aq[8][TILE_M];
groupshared float Ad[TILE_M];
groupshared float Am[TILE_M];   // Q4_K: ml, Q3_K, Q6_K: second scale
groupshared uint  Bq[8][TILE_N];
groupshared float Bd[TILE_N];
groupshared float Bmx[TILE_N][B_PARTS];
groupshared float Bsm[TILE_N][B_PARTS];   // per part: sum of the quantized column values
groupshared float Bs[TILE_N];

[numthreads(NTHREADS, 1, 1)]
void main(uint3 gtid : SV_GroupThreadID, uint3 gid : SV_GroupID) {
    const uint tid       = gtid.x;
    const uint ty        = tid % TH_Y;   // row group: rows ty + TH_Y * i
    const uint tx        = tid / TH_Y;   // column group: columns tx + TH_X * j
#define BT_ROW(i) (ty + TH_Y * (i))
#define BT_COL(j) (tx + TH_X * (j))
    const uint wg_linear = gid.y * nwg_x + gid.x;

    const uint tiles_m = (m + TILE_M - 1) / TILE_M;
    const uint tiles_n = (n + TILE_N - 1) / TILE_N;
    const uint tile_id = wg_linear % (tiles_m * tiles_n);
    const uint batch   = wg_linear / (tiles_m * tiles_n);
    if (batch >= n_batches) {
        return;
    }
    const uint dst2_idx  = batch % ne2;
    const uint dst3_idx  = batch / ne2;
    const uint src02_idx = dst2_idx / broadcast2;
    const uint src03_idx = dst3_idx / broadcast3;

    const uint row0 = (tile_id % tiles_m) * TILE_M;
    const uint col0 = (tile_id / tiles_m) * TILE_N;

    const uint a_batch = offset_src0 + src03_idx * stride_03 + src02_idx * stride_02;
    const uint b_batch = offset_src1 + dst3_idx * stride_13 + dst2_idx * stride_12;

    const uint a_row  = tid % TILE_M;
    const uint a_part = tid / TILE_M;          // elements a_part * A_ELEMS .. + A_ELEMS - 1 of the block
    const uint a_r    = row0 + a_row;
    const uint b_col  = tid / B_PARTS;
    const uint b_part = tid % B_PARTS;         // k range b_part * B_ELEMS .. + B_ELEMS - 1
    const bool b_ok   = col0 + b_col < n;
    const uint b_base = b_batch + (col0 + b_col) * stride_11;

    float acc[REG_M][REG_N];
    [unroll] for (uint im = 0; im < REG_M; im++) {
        [unroll] for (uint jn = 0; jn < REG_N; jn++) {
            acc[im][jn] = 0.0f;
        }
    }

    for (uint kt = 0; kt < k; kt += TILE_K) {
        if (a_part < A_SPLIT) {
            uint  aw[A_WORDS];
            float ad = 0.0f;
            float am = 0.0f;
            [unroll] for (uint z = 0; z < A_WORDS; z++) {
                aw[z] = 0u;
            }
            if (a_r < m) {
#if defined(SRC0_Q4_K)
                // super-block of 256: f16 d, f16 dmin, 12 bytes of 6-bit scales/mins, 128 bytes of nibbles (see the fp32 loader)
                const uint blk  = kt / 256;
                const uint s    = (kt % 256) / 32;
                const uint base = (a_batch + a_r * stride_01 + blk) * 144;
                uint w;
                LOAD_U32_UNALIGNED(src0, base, w);
                const float d    = f16tof32(w & 0xFFFFu);
                const float dmin = f16tof32(w >> 16);
                uint sc0, sc1, sc2;
                LOAD_U32_UNALIGNED(src0, base + 4, sc0);
                LOAD_U32_UNALIGNED(src0, base + 8, sc1);
                LOAD_U32_UNALIGNED(src0, base + 12, sc2);
                uint sc, mn;
                if (s < 4) {
                    sc = byte_of(sc0, s) & 63u;
                    mn = byte_of(sc1, s) & 63u;
                } else {
                    sc = (byte_of(sc2, s - 4) & 0xFu) | ((byte_of(sc0, s - 4) >> 6) << 4);
                    mn = (byte_of(sc2, s - 4) >> 4) | ((byte_of(sc1, s - 4) >> 6) << 4);
                }
                ad = d * (float) sc;
                am = dmin * (float) mn;
                const uint shift = (s & 1u) * 4u;
                const uint qbase = base + 16 + 32 * (s / 2) + 16 * a_part;
                [unroll] for (uint j = 0; j < A_WORDS; j++) {
                    uint q;
                    LOAD_U32_UNALIGNED(src0, qbase + 4 * j, q);
                    aw[j] = (q >> shift) & 0x0F0F0F0Fu;
                }
#elif defined(SRC0_Q5_K)
                // exp1103: super-block of 256 (176 bytes): f16 d, f16 dmin, 12 bytes of scales/mins (as Q4_K), 32 bytes qh, 128 bytes qs.
                // sub-block s: low 4 bits = nibble (s & 1) of qs[32 * (s / 2) + l], bit 4 = bit s of qh[l] (l = 0..31)
                const uint blk  = kt / 256;
                const uint s    = (kt % 256) / 32;
                const uint base = (a_batch + a_r * stride_01 + blk) * 176;
                uint w;
                LOAD_U32_UNALIGNED(src0, base, w);
                const float d    = f16tof32(w & 0xFFFFu);
                const float dmin = f16tof32(w >> 16);
                uint sc0, sc1, sc2;
                LOAD_U32_UNALIGNED(src0, base + 4, sc0);
                LOAD_U32_UNALIGNED(src0, base + 8, sc1);
                LOAD_U32_UNALIGNED(src0, base + 12, sc2);
                uint sc, mn;
                if (s < 4) {
                    sc = byte_of(sc0, s) & 63u;
                    mn = byte_of(sc1, s) & 63u;
                } else {
                    sc = (byte_of(sc2, s - 4) & 0xFu) | ((byte_of(sc0, s - 4) >> 6) << 4);
                    mn = (byte_of(sc2, s - 4) >> 4) | ((byte_of(sc1, s - 4) >> 6) << 4);
                }
                ad = d * (float) sc;
                am = dmin * (float) mn;
                const uint shift  = (s & 1u) * 4u;
                const uint qbase  = base + 48 + 32 * (s / 2) + 16 * a_part;
                const uint qhbase = base + 16 + 16 * a_part;
                [unroll] for (uint j = 0; j < A_WORDS; j++) {
                    uint q, qh;
                    LOAD_U32_UNALIGNED(src0, qbase + 4 * j, q);
                    LOAD_U32_UNALIGNED(src0, qhbase + 4 * j, qh);
                    aw[j] = ((q >> shift) & 0x0F0F0F0Fu) | (((qh >> s) & 0x01010101u) << 4);
                }
#elif defined(SRC0_Q3_K)
                // exp1618: super-block of 256 (110 bytes): 32 bytes hm, 64 bytes of 2-bit values, 12 bytes of 6-bit scales, f16 d; one scale per thread of a row
                const uint blk  = kt / 256;
                const uint s    = (kt % 256) / 32;
                const uint base = (a_batch + a_r * stride_01 + blk) * 110;
                uint dbits, sc0, sc1, sc2;
                LOAD_U16_UNALIGNED(src0, base + 108, dbits);
                LOAD_U32_UNALIGNED(src0, base + 96, sc0);
                LOAD_U32_UNALIGNED(src0, base + 100, sc1);
                LOAD_U32_UNALIGNED(src0, base + 104, sc2);
                ad = f16tof32(dbits) * (float) q3k_scale(2 * s + a_part, sc0, sc1, sc2);
                const uint shift = 2u * (s % 4);
                [unroll] for (uint j = 0; j < A_WORDS; j++) {
                    uint q, hm;
                    LOAD_U32_UNALIGNED(src0, base + 32 + 32 * (s / 4) + 16 * a_part + 4 * j, q);
                    LOAD_U32_UNALIGNED(src0, base + 16 * a_part + 4 * j, hm);
                    const uint v = ((q >> shift) & 0x03030303u) | (((hm >> s) & 0x01010101u) << 2);
                    aw[j] = ((v | 0x80808080u) - 0x04040404u) ^ 0x80808080u;   // v - 4 per byte, no borrows
                }
#elif defined(SRC0_Q6_K)
                // super-block of 256: 128 bytes ql, 64 bytes qh, 16 int8 scales, f16 d; the two threads of a row take one scale each
                const uint blk  = kt / 256;
                const uint s    = (kt % 256) / 32;
                const uint h    = s / 4;
                const uint t    = s % 4;
                const uint base = (a_batch + a_r * stride_01 + blk) * 210;
                uint dbits;
                LOAD_U16_UNALIGNED(src0, base + 208, dbits);
                const uint ql_base = base + 64 * h + 32 * (t & 1u) + 16 * a_part;
                const uint qh_base = base + 128 + 32 * h + 16 * a_part;
                const uint sc_base = base + 192 + 8 * h + 2 * t;
                const uint lshift  = (t >> 1) * 4u;
                const uint hshift  = t * 2u;
                uint scw;
                LOAD_U32_UNALIGNED(src0, sc_base, scw);
                ad = f16tof32(dbits) * (float) sbyte_of(scw, a_part);   // this thread's half: scale a_part
                [unroll] for (uint j = 0; j < A_WORDS; j++) {
                    uint ql, qh;
                    LOAD_U32_UNALIGNED(src0, ql_base + 4 * j, ql);
                    LOAD_U32_UNALIGNED(src0, qh_base + 4 * j, qh);
                    const uint v = ((ql >> lshift) & 0x0F0F0F0Fu) | (((qh >> hshift) & 0x03030303u) << 4);
                    aw[j] = ((v | 0x80808080u) - 0x20202020u) ^ 0x80808080u;   // v - 32 per byte, no borrows
                }
#elif defined(SRC0_Q4_0)
                const uint base = (a_batch + a_r * stride_01 + kt / 32) * 18;
                uint dbits;
                LOAD_U16_UNALIGNED(src0, base, dbits);
                ad = f16tof32(dbits);
                const uint e0    = a_part * A_ELEMS;
                const bool high  = e0 >= 16;
                const uint byte0 = e0 % 16;
#if defined(BT_AL) && (A_WORDS == 4)
                const uint p_al  = base + 2 + byte0;
                const uint a0_al = p_al & ~3u;
                const uint4 w4_al = src0.Load4(a0_al);
                const uint  w5_al = src0.Load(a0_al + 16);
                const bool sh_al = (p_al & 2u) != 0u;
                uint qv_al[4];
                qv_al[0] = sh_al ? ((w4_al.x >> 16) | (w4_al.y << 16)) : w4_al.x;
                qv_al[1] = sh_al ? ((w4_al.y >> 16) | (w4_al.z << 16)) : w4_al.y;
                qv_al[2] = sh_al ? ((w4_al.z >> 16) | (w4_al.w << 16)) : w4_al.z;
                qv_al[3] = sh_al ? ((w4_al.w >> 16) | (w5_al << 16)) : w4_al.w;
                [unroll] for (uint j = 0; j < A_WORDS; j++) {
                    const uint q = qv_al[j];
                    const uint nib = (high ? (q >> 4) : q) & 0x0F0F0F0Fu;
#else
                [unroll] for (uint j = 0; j < A_WORDS; j++) {
                    uint q;
                    LOAD_U32_UNALIGNED(src0, base + 2 + byte0 + 4 * j, q);
                    const uint nib = (high ? (q >> 4) : q) & 0x0F0F0F0Fu;
#endif
                    // nibble - 8 per byte without borrows: set bit 7, subtract 8, flip bit 7
                    aw[j] = ((nib | 0x80808080u) - 0x08080808u) ^ 0x80808080u;
                }
#else
                const uint base = (a_batch + a_r * stride_01 + kt / 32) * 34;
                uint dbits;
                LOAD_U16_UNALIGNED(src0, base, dbits);
                ad = f16tof32(dbits);
#if defined(BT_AL) && (A_WORDS == 4)
                const uint p_al  = base + 2 + a_part * A_ELEMS;
                const uint a0_al = p_al & ~3u;
                const uint4 w4_al = src0.Load4(a0_al);
                const uint  w5_al = src0.Load(a0_al + 16);
                const bool sh_al = (p_al & 2u) != 0u;
                uint qv_al[4];
                qv_al[0] = sh_al ? ((w4_al.x >> 16) | (w4_al.y << 16)) : w4_al.x;
                qv_al[1] = sh_al ? ((w4_al.y >> 16) | (w4_al.z << 16)) : w4_al.y;
                qv_al[2] = sh_al ? ((w4_al.z >> 16) | (w4_al.w << 16)) : w4_al.z;
                qv_al[3] = sh_al ? ((w4_al.w >> 16) | (w5_al << 16)) : w4_al.w;
                aw[0] = qv_al[0];
                aw[1] = qv_al[1];
                aw[2] = qv_al[2];
                aw[3] = qv_al[3];
#else
                [unroll] for (uint j = 0; j < A_WORDS; j++) {
                    LOAD_U32_UNALIGNED(src0, base + 2 + a_part * A_ELEMS + 4 * j, aw[j]);
                }
#endif
#endif
            }
            [unroll] for (uint z2 = 0; z2 < A_WORDS; z2++) {
                Aq[a_part * A_WORDS + z2][a_row] = aw[z2];
            }
#if A_MODE == 2
            if (a_part == 0) {
                Ad[a_row] = ad;
            } else {
                Am[a_row] = ad;
            }
#else
            if (a_part == 0) {
                Ad[a_row] = ad;
                Am[a_row] = am;
            }
#endif
        }
        float bv[B_ELEMS];
        float amax = 0.0f;
        [unroll] for (uint i = 0; i < B_ELEMS; i++) {
            const uint ki = b_part * B_ELEMS + i;
#if defined(SRC1_F16)
            uint bits;
            LOAD_U16_UNALIGNED(src1, (b_base + kt + ki) * 2, bits);
            bv[i] = b_ok ? f16tof32(bits) : 0.0f;
#else
            bv[i] = b_ok ? LOAD_F32(src1, b_base + kt + ki) : 0.0f;
#endif
            amax = max(amax, abs(bv[i]));
        }
        Bmx[b_col][b_part] = amax;
        GroupMemoryBarrierWithGroupSync();
        float mx = 0.0f;
        [unroll] for (uint p = 0; p < B_PARTS; p++) {
            mx = max(mx, Bmx[b_col][p]);
        }
        const float inv = mx > 0.0f ? 127.0f / mx : 0.0f;
        int qsum = 0;
        [unroll] for (uint jw = 0; jw < B_WORDS; jw++) {
            uint w = 0u;
            [unroll] for (uint bb = 0; bb < 4; bb++) {
                const int qv = (int) round(bv[jw * 4 + bb] * inv);
                qsum += qv;
                w |= ((uint) (qv & 0xFF)) << (8u * bb);
            }
            Bq[b_part * B_WORDS + jw][b_col] = w;
        }
#if A_MODE == 1
        Bsm[b_col][b_part] = (float) qsum;
#endif
        if (b_part == 0) {
            Bd[b_col] = mx / 127.0f;
        }
#if A_MODE == 1
        GroupMemoryBarrierWithGroupSync();   // the part sums are read below; costs one more barrier per k step on Q4_K only
        if (b_part == 0) {
            float bs = 0.0f;
            [unroll] for (uint p2 = 0; p2 < B_PARTS; p2++) {
                bs += Bsm[b_col][p2];
            }
            Bs[b_col] = bs;
        }
#endif
        GroupMemoryBarrierWithGroupSync();

        int isum[REG_M][REG_N];
#if A_MODE == 2
        int ihi[REG_M][REG_N];
#endif
        [unroll] for (uint im1 = 0; im1 < REG_M; im1++) {
            [unroll] for (uint jn1 = 0; jn1 < REG_N; jn1++) {
                isum[im1][jn1] = 0;
#if A_MODE == 2
                ihi[im1][jn1] = 0;
#endif
            }
        }
        [unroll] for (uint wd = 0; wd < 8; wd++) {
            uint a[REG_M], b[REG_N];
            [unroll] for (uint im2 = 0; im2 < REG_M; im2++) {
                a[im2] = Aq[wd][BT_ROW(im2)];
            }
            [unroll] for (uint in2 = 0; in2 < REG_N; in2++) {
                b[in2] = Bq[wd][BT_COL(in2)];
            }
            [unroll] for (uint im3 = 0; im3 < REG_M; im3++) {
                [unroll] for (uint in3 = 0; in3 < REG_N; in3++) {
#if A_MODE == 2
                    if (wd < 4) {
                        isum[im3][in3] = dot4add_i8packed(a[im3], b[in3], isum[im3][in3]);
                    } else {
                        ihi[im3][in3] = dot4add_i8packed(a[im3], b[in3], ihi[im3][in3]);
                    }
#else
                    isum[im3][in3] = dot4add_i8packed(a[im3], b[in3], isum[im3][in3]);
#endif
                }
            }
        }
        float sa[REG_M], sm[REG_M], sb[REG_N], sbs[REG_N];
        [unroll] for (uint im4 = 0; im4 < REG_M; im4++) {
            sa[im4] = Ad[BT_ROW(im4)];
            sm[im4] = Am[BT_ROW(im4)];
        }
        [unroll] for (uint in4 = 0; in4 < REG_N; in4++) {
            sb[in4] = Bd[BT_COL(in4)];
#if A_MODE == 1
            sbs[in4] = Bs[BT_COL(in4)];
#else
            sbs[in4] = 0.0f;
#endif
        }
        [unroll] for (uint im5 = 0; im5 < REG_M; im5++) {
            [unroll] for (uint in5 = 0; in5 < REG_N; in5++) {
#if A_MODE == 1
                acc[im5][in5] += sb[in5] * (sa[im5] * (float) isum[im5][in5] - sm[im5] * sbs[in5]);
#elif A_MODE == 2
                acc[im5][in5] += sb[in5] * (sa[im5] * (float) isum[im5][in5] + sm[im5] * (float) ihi[im5][in5]);
#else
                acc[im5][in5] += (float) isum[im5][in5] * (sa[im5] * sb[in5]);
#endif
            }
        }
        GroupMemoryBarrierWithGroupSync();
    }

    const uint dst_base = offset_dst + dst3_idx * (m * n * ne2) + dst2_idx * (m * n);
    [unroll] for (uint jn4 = 0; jn4 < REG_N; jn4++) {
        const uint c = col0 + BT_COL(jn4);
        if (c >= n) {
            continue;
        }
        [unroll] for (uint im6 = 0; im6 < REG_M; im6++) {
            const uint r = row0 + BT_ROW(im6);
            if (r < m) {
                STORE_F32(dst, dst_base + c * m + r, acc[im6][jn4]);
            }
        }
    }
}
#else   // BT_DP4A
#if defined(SRC0_IQ3_XXS) || defined(SRC0_IQ3_S) || defined(SRC0_IQ4_XS) || defined(SRC0_IQ2_XXS) || defined(SRC0_IQ2_XS) || defined(SRC0_IQ2_S)
// exp882 / exp897: IQ loaders below; one staging thread = 8 values (A_ELEMS 8, the Moore Threads 64 x 32 tile)
#include "iq_tables.hlsli"
static const float BT_KV_IQ4NL[16] = { -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113 };
#define BT_IQ_SV(g, b, sg, j) (((((sg) >> (j)) & 1u) != 0u) ? -(float) byte_of(g, b) : (float) byte_of(g, b))
#endif
#ifndef BT_AMODE
#define BT_AMODE 0
#endif
#ifndef BT_BVEC
#define BT_BVEC 0
#endif
#ifndef BT_HALF
#define BT_HALF 0
#endif
// exp526: BT_AMODE 2 = one thread loads the whole 18-byte Q4_0 block as 5 aligned words (needs BT_ASPLIT=1); BT_BVEC 1 = float4 loads of the f32 columns
// exp504: bigger register tile for the dense prompt path (Q4_0 / Q8_0, f32 or f16 columns, no MMID).
// 128 x 64 tile of dst per workgroup, k in steps of 32, 256 threads; each thread owns 8 rows x 4 columns
// (32 accumulators, 12 groupshared reads per 32 FMA instead of 6 per 8). All 256 threads dequantize
// (two threads per src0 row, one 16-element half of the 32-element block each), the old kernel used 64.
// Rows of a thread are interleaved (ty + 16 * i) so a wave reads 16 consecutive groupshared words and
// writes 16 consecutive dst rows.
// BT_TM x BT_TN tile, BT_RM x BT_RN values per thread, (BT_TM / BT_RM) * (BT_TN / BT_RN) = 256 threads
#define TILE_M BT_TM
#define TILE_N BT_TN
#define TILE_K 32
#define REG_M BT_RM
#define REG_N BT_RN
#define NTHREADS ((TILE_M / REG_M) * (TILE_N / REG_N))   // 256; exp1560: up to 1024 (cs_5_0 limit)
#define TH_Y (TILE_M / REG_M)
#define TH_X (TILE_N / REG_N)
#if defined(BT_ASPLIT)
#define A_SPLIT BT_ASPLIT               // threads per src0 row in the staging (threads beyond TILE_M * A_SPLIT stay idle there)
#else
#define A_SPLIT (NTHREADS / TILE_M)     // threads per src0 row in the staging
#endif
// exp1563: BT_KLOOP 1 = the k loop of the products stays a loop (as in the DX11 kernel, exp1446); BT_REUSE 1 = exp1461 loaders
#if defined(BT_KLOOP) && BT_KLOOP
#define BT_KATTR [loop]
#else
#define BT_KATTR [unroll]
#endif
#ifndef BT_REUSE
#define BT_REUSE 0
#endif
#define A_ELEMS (32 / A_SPLIT)          // block elements per staging thread
#if NTHREADS / TILE_N > 8
#define B_PARTS 8                       // at least 4 values per thread; the other threads stay idle there
#define B_IDLE 1
#else
#define B_PARTS (NTHREADS / TILE_N)     // threads per src1 column in the staging
#endif
#define B_ELEMS (32 / B_PARTS)

RWByteAddressBuffer src1 : register(u0);
RWByteAddressBuffer src0 : register(u1);
RWByteAddressBuffer dst  : register(u2);
#if defined(BT_BIAS) || defined(BT_RES)
RWByteAddressBuffer add_bias : register(u3);   // exp1567: one value per row, added to every column
RWByteAddressBuffer add_res  : register(u4);   // same shape as dst, contiguous
#endif
#if defined(BT_PRENORM)
// exp1590 / exp1592: src1 is the input of an RMS_NORM (BT_CENTER: of a NORM), norm_w the weight of the MUL behind it, norm_b and norm_b2 the
// rows of the ADDs behind that (one row each)
RWByteAddressBuffer norm_w  : register(u5);
RWByteAddressBuffer norm_b  : register(u6);
RWByteAddressBuffer norm_b2 : register(u7);
#if !BT_BVEC || defined(SRC1_F16) || defined(K_TAIL)
#error BT_PRENORM needs f32 columns, float4 loads and k % 32 == 0
#endif
#endif

cbuffer Params : register(b0) {
    uint offset_src0;
    uint offset_src1;
    uint offset_dst;
    uint m;
    uint n;
    uint k;
    uint stride_01;
    uint stride_02;
    uint stride_03;
    uint stride_11;
    uint stride_12;
    uint stride_13;
    uint ne2;
    uint broadcast2;
    uint broadcast3;
    uint n_batches;
#if defined(BT_BIAS) || defined(BT_RES)
    uint offset_bias;
    uint offset_res;
#endif
#if defined(BT_PRENORM)
    uint offset_norm_w;
    uint offset_norm_b;
    uint offset_norm_b2;
    float norm_eps;
#endif
#if defined(BT_ROPE)
    uint offset_pos;
    uint rope_m;        // rows below it are turned, the others only written
    float theta_scale;
#endif
    uint nwg_x;
};

#if defined(BT_ROPE)
RWByteAddressBuffer rope_pos : register(u8);   // exp1597: i32 position of every column
#endif
#if defined(BT_PRENORM)
groupshared float Bsq[B_PARTS][TILE_N];   // sum of squares of a column, one part per staging thread
#endif
// exp1592: the activation behind the product and its bias, same formulas as unary.hlsl
float bt_act(float x) {
#if defined(BT_GELU_ERF)
    const float z  = x * 0.7071067811865476f;
    const float az = abs(z);
    const float t  = 1.0f / (1.0f + 0.3275911f * az);
    const float y  = 1.0f - (((((1.061405429f * t - 1.453152027f) * t + 1.421413741f) * t - 0.284496736f) * t + 0.254829592f) * t) * exp(-az * az);
    return 0.5f * x * (1.0f + (z >= 0.0f ? y : -y));
#elif defined(BT_GELU)
    return 0.5f * x * (1.0f + tanh(clamp(0.7978845608028654f * (x + 0.044715f * x * x * x), -9.010913f, 9.010913f)));
#elif defined(BT_RELU)
    return x > 0.0f ? x : 0.0f;
#elif defined(BT_SILU)
    return x / (1.0f + exp(-x));
#else
    return x;
#endif
}
#if defined(BT_LINALG)
// exp1626: matrix units (Shader Model 6.10). A tile holds one accumulator of LA_M x LA_N values per wave; the tile's weights (row after row) and
// columns (column after column) are staged as f16, 32 values per K step, and every wave multiplies its part. The accumulator is f32 (LA_ACC).
// LA_EMU: the same with plain loops instead of the matrix calls, to test everything around them without such a card
#if defined(BT_SWIGLU) || defined(BT_GEGLU) || defined(BT_ROPE)
#error BT_LINALG has no GLU and no ROPE
#endif
#define HALF_ON 0
#if (TILE_M / LA_M) * (TILE_N / LA_N) * LA_WS != NTHREADS
#error one LA_M x LA_N part of the tile per wave
#endif
#if defined(LA_EMU)
#define LA_GS float
#define LA_F16(x) f16tof32(f32tof16(x))
#define LA_ATTR
#else
#include <dx/linalg.h>
#define LA_GS float16_t
#define LA_F16(x) ((float16_t) (x))
#define LA_ATTR [WaveSize(LA_WS)]
typedef dx::linalg::Matrix<dx::linalg::ComponentType::F16, LA_M, TILE_K, dx::linalg::MatrixUse::A, dx::linalg::MatrixScope::Wave> LA_MA;
typedef dx::linalg::Matrix<dx::linalg::ComponentType::F16, TILE_K, LA_N, dx::linalg::MatrixUse::B, dx::linalg::MatrixScope::Wave> LA_MB;
typedef dx::linalg::Matrix<dx::linalg::ComponentType::LA_ACC, LA_M, LA_N, dx::linalg::MatrixUse::Accumulator, dx::linalg::MatrixScope::Wave> LA_MC;
#endif
groupshared LA_GS Ala[TILE_M * TILE_K];
groupshared LA_GS Bla[TILE_N * TILE_K];
#elif BT_HALF && BT_BVEC && BT_LAYOUT == 1 && !defined(SRC1_F16) && (A_ELEMS == 32 || A_ELEMS == 16 || A_ELEMS == 8)
#define HALF_ON 1
groupshared uint Atile[TILE_K / 2][TILE_M];
groupshared uint Btile[TILE_K / 2][TILE_N];
#else
#define HALF_ON 0
groupshared float Atile[TILE_K][TILE_M];
groupshared float Btile[TILE_K][TILE_N];
#endif

#ifndef LA_ATTR
#define LA_ATTR
#endif
LA_ATTR [numthreads(NTHREADS, 1, 1)]
void main(uint3 gtid : SV_GroupThreadID, uint3 gid : SV_GroupID) {
    const uint tid       = gtid.x;
#if BT_LAYOUT == 1
    // each thread owns consecutive rows and columns (the layout of the 64 x 32 kernel)
    const uint tx        = tid % TH_X;
    const uint ty        = tid / TH_X;
#define BT_ROW(i) (ty * REG_M + (i))
#define BT_COL(j) (tx * REG_N + (j))
// exp1589: the src0 rows are gate rows, then as many up rows. A tile holds TILE_M / 2 of each, so that values i and i + REG_M / 2 of a
// thread are a pair: BT_PAIR = the pair's row in the tile, BT_UP = is tile row t an up row
#define BT_PAIR(t) (((t) / REG_M) * (REG_M / 2) + (t) % (REG_M / 2))
#define BT_UP(t) ((t) % REG_M >= REG_M / 2)
#else
    const uint ty        = tid % TH_Y;   // row group: rows ty + TH_Y * i
    const uint tx        = tid / TH_Y;   // column group: columns tx + TH_X * j
#define BT_ROW(i) (ty + TH_Y * (i))
#define BT_COL(j) (tx + TH_X * (j))
#define BT_PAIR(t) ((t) % (TILE_M / 2))
#define BT_UP(t) ((t) >= TILE_M / 2)
#endif
    const uint wg_linear = gid.y * nwg_x + gid.x;

    const uint tiles_m = (m + TILE_M - 1) / TILE_M;
    const uint tiles_n = (n + TILE_N - 1) / TILE_N;
    const uint tile_id = wg_linear % (tiles_m * tiles_n);
    const uint batch   = wg_linear / (tiles_m * tiles_n);
    if (batch >= n_batches) {
        return;
    }
    const uint dst2_idx  = batch % ne2;
    const uint dst3_idx  = batch / ne2;
    const uint src02_idx = dst2_idx / broadcast2;
    const uint src03_idx = dst3_idx / broadcast3;

    const uint row0 = (tile_id % tiles_m) * TILE_M;
    const uint col0 = (tile_id / tiles_m) * TILE_N;

    const uint a_batch = offset_src0 + src03_idx * stride_03 + src02_idx * stride_02;
    const uint b_batch = offset_src1 + dst3_idx * stride_13 + dst2_idx * stride_12;

    // staging roles
    const uint a_row  = tid % TILE_M;
    const uint a_part = tid / TILE_M;          // elements a_part * A_ELEMS .. + A_ELEMS - 1 of the block
#if defined(BT_SWIGLU) || defined(BT_GEGLU)
    const uint a_pair = row0 / 2 + BT_PAIR(a_row);
    const uint a_r    = a_pair < m / 2 ? a_pair + (BT_UP(a_row) ? m / 2 : 0) : m;   // m = no such row
#elif defined(BT_ROPE)
    // exp1597: values i and i + REG_M / 2 of a thread are the rows r and r + BT_ROPE of one head of 2 * BT_ROPE rows
    const uint a_pair = BT_PAIR(a_row);
    const uint a_r    = row0 + a_pair / BT_ROPE * (2 * BT_ROPE) + a_pair % BT_ROPE + (BT_UP(a_row) ? BT_ROPE : 0);
#else
    const uint a_r    = row0 + a_row;
#endif
    const uint b_col  = tid / B_PARTS;         // the B_PARTS threads of one column are neighbours: contiguous src1 reads
    const uint b_part = tid % B_PARTS;         // k range b_part * B_ELEMS .. + B_ELEMS - 1
    const bool b_ok   = col0 + b_col < n;
    const uint b_base = b_batch + (col0 + b_col) * stride_11;

#if defined(BT_PRENORM)
    // the scale (and mean) of the thread's staging column: every group reads its columns once (twice) more than the plain product does
    float col_mean = 0.0f;
#if defined(BT_CENTER)
    float su = 0.0f;
    if (b_ok && b_col < TILE_N) {
        for (uint km = b_part * B_ELEMS; km < k; km += 32) {
            [unroll] for (uint m4 = 0; m4 < B_ELEMS / 4; m4++) {
                su += dot(asfloat(src1.Load4((b_base + km + 4 * m4) * 4)), float4(1.0f, 1.0f, 1.0f, 1.0f));
            }
        }
    }
    if (b_col < TILE_N) {
        Bsq[b_part][b_col] = su;
    }
    GroupMemoryBarrierWithGroupSync();
    [unroll] for (uint mp = 0; mp < B_PARTS; mp++) {
        col_mean += Bsq[mp][b_col % TILE_N];
    }
    col_mean /= (float) k;
    GroupMemoryBarrierWithGroupSync();   // every thread has read the sums before the squares replace them
#endif
    float sq = 0.0f;
    if (b_ok && b_col < TILE_N) {
        for (uint ks = b_part * B_ELEMS; ks < k; ks += 32) {
            [unroll] for (uint s4 = 0; s4 < B_ELEMS / 4; s4++) {
                const float4 sv = asfloat(src1.Load4((b_base + ks + 4 * s4) * 4)) - col_mean;
                sq += dot(sv, sv);
            }
        }
    }
    if (b_col < TILE_N) {
        Bsq[b_part][b_col] = sq;
    }
    GroupMemoryBarrierWithGroupSync();
    float sq_sum = 0.0f;
    [unroll] for (uint sp = 0; sp < B_PARTS; sp++) {
        sq_sum += Bsq[sp][b_col % TILE_N];
    }
    const float col_scale = 1.0f / sqrt(sq_sum / (float) k + norm_eps);
#endif

#if defined(BT_LINALG)
#if defined(LA_EMU)
    const uint la_w = tid / LA_WS, la_lane = tid % LA_WS;
    float la_acc[LA_M * LA_N / LA_WS];
    for (uint la0 = 0; la0 < LA_M * LA_N / LA_WS; la0++) {
        la_acc[la0] = 0.0f;
    }
#else
    const uint la_w = GetGroupWaveIndex();
    LA_MC la_acc = LA_MC::Splat(0.0f);
#endif
    const uint la_r = (la_w % (TILE_M / LA_M)) * LA_M;   // the wave's first row and column in the tile
    const uint la_c = (la_w / (TILE_M / LA_M)) * LA_N;
#else
    float acc[REG_M][REG_N];
    [unroll] for (uint im = 0; im < REG_M; im++) {
        [unroll] for (uint jn = 0; jn < REG_N; jn++) {
            acc[im][jn] = 0.0f;
        }
    }
#endif

#if defined(SRC0_Q6_K)
    // exp1461 (DX12 port of DX11 exp1459): Q6_K: d once per super-block; qh once per half (4 sub-blocks share it, 2 bits each); the ql words of
    // sub-blocks t = 0 and 1 of a half are kept for t = 2 and 3 (their high nibbles)
    uint  q6k_blk = 0xFFFFFFFFu;
    float q6k_d = 0.0f;
    uint  q6k_l0[A_ELEMS / 4], q6k_l1[A_ELEMS / 4], q6k_h[A_ELEMS / 4];
    [unroll] for (uint q6k_j = 0; q6k_j < A_ELEMS / 4; q6k_j++) {
        q6k_l0[q6k_j] = 0u;
        q6k_l1[q6k_j] = 0u;
        q6k_h[q6k_j]  = 0u;
    }
#endif
#if defined(SRC0_Q4_K) || defined(SRC0_Q5_K)
    // exp1461 (DX12 port of DX11 exp1458; idea from ds4 QWEN38_Q4_REGISTER_REUSE): the super-block header is loaded once per 256 weights (every 8th k step),
    // and the nibble words of an even sub-block are kept for the odd one (same bytes, high nibbles). Same arithmetic, same bits.
    uint  q4k_blk = 0xFFFFFFFFu;
    float q4k_d = 0.0f, q4k_dmin = 0.0f;
    uint  q4k_sc0 = 0u, q4k_sc1 = 0u, q4k_sc2 = 0u;
    uint  q4k_q[A_ELEMS / 4];
    [unroll] for (uint q4k_j = 0; q4k_j < A_ELEMS / 4; q4k_j++) {
        q4k_q[q4k_j] = 0u;
    }
#endif
#if defined(SRC0_Q5_K)
    // exp1606: the 32 bytes qh hold bit 4 of all 256 weights (bit s of byte l = sub-block s, value l): loaded with the header
    uint  q5k_h[A_ELEMS / 4];
    [unroll] for (uint q5k_j = 0; q5k_j < A_ELEMS / 4; q5k_j++) {
        q5k_h[q5k_j] = 0u;
    }
#endif
#if defined(SRC0_Q3_K)
    // exp1617: Q3_K: scales, d and the 32 bytes hm (bit s of byte l = high bit of value l of sub-block s) once per super-block,
    // the 2-bit words once per half (4 sub-blocks share them)
    uint  q3k_blk = 0xFFFFFFFFu;
    float q3k_d = 0.0f;
    uint  q3k_sc0 = 0u, q3k_sc1 = 0u, q3k_sc2 = 0u;
    uint  q3k_h[A_ELEMS / 4], q3k_q[A_ELEMS / 4];
    [unroll] for (uint q3k_j = 0; q3k_j < A_ELEMS / 4; q3k_j++) {
        q3k_h[q3k_j] = 0u;
        q3k_q[q3k_j] = 0u;
    }
#endif
    for (uint kt = 0; kt < k; kt += TILE_K) {
        if (a_part < A_SPLIT) {
        float vals[A_ELEMS];
        if (a_r < m) {
#if defined(SRC0_Q4_0)
            // block: f16 d, 16 bytes of nibbles; low nibbles are elements 0..15, high nibbles 16..31
            const uint base = (a_batch + a_r * stride_01 + kt / 32) * 18;
#if BT_AMODE >= 2 && A_ELEMS == 32
            uint w[5];
            const uint a0 = base & ~3u;
            [unroll] for (uint z = 0; z < 5; z++) {
                w[z] = src0.Load(a0 + 4 * z);
            }
            if ((base & 2u) != 0u) {
                [unroll] for (uint z2 = 0; z2 < 4; z2++) {
                    w[z2] = (w[z2] >> 16) | (w[z2 + 1] << 16);
                }
                w[4] = w[4] >> 16;
            }
            const float d = f16tof32(w[0] & 0xFFFFu);
            [unroll] for (uint j = 0; j < 4; j++) {
                const uint q = (w[j] >> 16) | (w[j + 1] << 16);
                [unroll] for (uint b = 0; b < 4; b++) {
                    const uint byte = byte_of(q, b);
                    vals[j * 4 + b]      = ((float) (byte & 0xFu) - 8.0f) * d;
                    vals[16 + j * 4 + b] = ((float) (byte >> 4) - 8.0f) * d;
                }
            }
#else
            uint dbits;
            LOAD_U16_UNALIGNED(src0, base, dbits);
            const float d = f16tof32(dbits);
#if A_ELEMS == 32
            [unroll] for (uint j = 0; j < 4; j++) {
                uint q;
                LOAD_U32_UNALIGNED(src0, base + 2 + 4 * j, q);
                [unroll] for (uint b = 0; b < 4; b++) {
                    const uint byte = byte_of(q, b);
                    vals[j * 4 + b]      = ((float) (byte & 0xFu) - 8.0f) * d;
                    vals[16 + j * 4 + b] = ((float) (byte >> 4) - 8.0f) * d;
                }
            }
#else
            const uint e0     = a_part * A_ELEMS;       // first element of this thread
            const bool high   = e0 >= 16;
            const uint byte0  = e0 % 16;
            [unroll] for (uint j = 0; j < A_ELEMS / 4; j++) {
                uint q;
                LOAD_U32_UNALIGNED(src0, base + 2 + byte0 + 4 * j, q);
                [unroll] for (uint b = 0; b < 4; b++) {
                    const uint byte = byte_of(q, b);
                    vals[j * 4 + b] = ((float) (high ? (byte >> 4) : (byte & 0xFu)) - 8.0f) * d;
                }
            }
#endif
#endif
#elif defined(SRC0_Q4_K) || defined(SRC0_Q5_K)
            // exp832: elements e0 .. e0 + A_ELEMS - 1 of sub-block s (layout: load_a_row of the 64 x 32 kernel below)
            // exp1606: Q5_K = the same header, then 32 bytes qh, then the nibbles
#if defined(SRC0_Q5_K)
#define Q45_BLOCK 176
#define Q45_QS    48
#else
#define Q45_BLOCK 144
#define Q45_QS    16
#endif
            const uint blk  = kt / 256;
            const uint s    = (kt % 256) / 32;
            const uint base = (a_batch + a_r * stride_01 + blk) * Q45_BLOCK;
            if (!BT_REUSE || blk != q4k_blk) {   // uniform: every thread is at the same kt
                uint w;
                LOAD_U32_UNALIGNED(src0, base, w);
                q4k_d    = f16tof32(w & 0xFFFFu);
                q4k_dmin = f16tof32(w >> 16);
                LOAD_U32_UNALIGNED(src0, base + 4, q4k_sc0);
                LOAD_U32_UNALIGNED(src0, base + 8, q4k_sc1);
                LOAD_U32_UNALIGNED(src0, base + 12, q4k_sc2);
#if defined(SRC0_Q5_K)
                [unroll] for (uint jh = 0; jh < A_ELEMS / 4; jh++) {
                    LOAD_U32_UNALIGNED(src0, base + 16 + a_part * A_ELEMS + 4 * jh, q5k_h[jh]);
                }
#endif
                q4k_blk = blk;
            }
            const float d    = q4k_d;
            const float dmin = q4k_dmin;
            const uint sc0 = q4k_sc0, sc1 = q4k_sc1, sc2 = q4k_sc2;
            uint sc, mn;
            if (s < 4) {
                sc = byte_of(sc0, s) & 63u;
                mn = byte_of(sc1, s) & 63u;
            } else {
                sc = (byte_of(sc2, s - 4) & 0xFu) | ((byte_of(sc0, s - 4) >> 6) << 4);
                mn = (byte_of(sc2, s - 4) >> 4) | ((byte_of(sc1, s - 4) >> 6) << 4);
            }
            const float dl    = d * (float) sc;
            const float ml    = dmin * (float) mn;
            const uint  shift = (s & 1u) * 4u;
            const uint  qbase = base + Q45_QS + 32 * (s / 2) + a_part * A_ELEMS;
            if (!BT_REUSE || (s & 1u) == 0u) {   // even sub-block: load the words; the odd one reuses them
                [unroll] for (uint j = 0; j < A_ELEMS / 4; j++) {
                    LOAD_U32_UNALIGNED(src0, qbase + 4 * j, q4k_q[j]);
                }
            }
            [unroll] for (uint j = 0; j < A_ELEMS / 4; j++) {
                const uint q = q4k_q[j];
                [unroll] for (uint b = 0; b < 4; b++) {
#if defined(SRC0_Q5_K)
                    vals[j * 4 + b] = dl * (float) (((byte_of(q, b) >> shift) & 0xFu) | (((byte_of(q5k_h[j], b) >> s) & 1u) << 4)) - ml;
#else
                    vals[j * 4 + b] = dl * (float) ((byte_of(q, b) >> shift) & 0xFu) - ml;
#endif
                }
            }
#elif defined(SRC0_Q3_K)
            // exp1617: 110 bytes: 32 hm, 64 2-bit values, 12 bytes of 6-bit scales (one per 16 values), f16 d (layout: dequant_row.hlsli)
            const uint blk  = kt / 256;
            const uint s    = (kt % 256) / 32;
            const uint e0   = a_part * A_ELEMS;
            const uint base = (a_batch + a_r * stride_01 + blk) * 110;
            if (!BT_REUSE || blk != q3k_blk) {   // uniform: every thread is at the same kt
                uint dbits;
                LOAD_U16_UNALIGNED(src0, base + 108, dbits);
                q3k_d = f16tof32(dbits);
                LOAD_U32_UNALIGNED(src0, base + 96, q3k_sc0);
                LOAD_U32_UNALIGNED(src0, base + 100, q3k_sc1);
                LOAD_U32_UNALIGNED(src0, base + 104, q3k_sc2);
                [unroll] for (uint jh = 0; jh < A_ELEMS / 4; jh++) {
                    LOAD_U32_UNALIGNED(src0, base + e0 + 4 * jh, q3k_h[jh]);
                }
                q3k_blk = blk;
            }
            if (!BT_REUSE || s % 4 == 0u) {
                [unroll] for (uint j = 0; j < A_ELEMS / 4; j++) {
                    LOAD_U32_UNALIGNED(src0, base + 32 + 32 * (s / 4) + e0 + 4 * j, q3k_q[j]);
                }
            }
            const float dl0 = q3k_d * (float) q3k_scale(2 * s, q3k_sc0, q3k_sc1, q3k_sc2);
            const float dl1 = q3k_d * (float) q3k_scale(2 * s + 1, q3k_sc0, q3k_sc1, q3k_sc2);
            const uint  shift = 2u * (s % 4);
            [unroll] for (uint j = 0; j < A_ELEMS / 4; j++) {
                const float dl = (e0 + 4 * j < 16) ? dl0 : dl1;
                [unroll] for (uint b = 0; b < 4; b++) {
                    const int q = (int) (((byte_of(q3k_q[j], b) >> shift) & 3u) | (((byte_of(q3k_h[j], b) >> s) & 1u) << 2)) - 4;
                    vals[j * 4 + b] = dl * (float) q;
                }
            }
#elif defined(SRC0_Q6_K)
            // exp832: elements e0 .. e0 + A_ELEMS - 1 of sub-block s; scale d0 for elements 0..15, d1 for 16..31
            const uint blk  = kt / 256;
            const uint s    = (kt % 256) / 32;
            const uint h    = s / 4;
            const uint t    = s % 4;
            const uint e0   = a_part * A_ELEMS;
            const uint base = (a_batch + a_r * stride_01 + blk) * 210;
            if (!BT_REUSE || blk != q6k_blk) {   // uniform: every thread is at the same kt
                uint dbits;
                LOAD_U16_UNALIGNED(src0, base + 208, dbits);
                q6k_d   = f16tof32(dbits);
                q6k_blk = blk;
            }
            const float d = q6k_d;
            const uint  ql_base = base + 64 * h + 32 * (t & 1u) + e0;
            const uint  qh_base = base + 128 + 32 * h + e0;
            const uint  lshift  = (t >> 1) * 4u;
            const uint  hshift  = t * 2u;
            uint scw;
            LOAD_U32_UNALIGNED(src0, base + 192 + 8 * h + 2 * t, scw);
            const float d0 = d * (float) sbyte_of(scw, 0);
            const float d1 = d * (float) sbyte_of(scw, 1);
            if (!BT_REUSE || t == 0u) {   // first sub-block of a half: its qh bytes serve all 4
                [unroll] for (uint j = 0; j < A_ELEMS / 4; j++) {
                    LOAD_U32_UNALIGNED(src0, qh_base + 4 * j, q6k_h[j]);
                }
            }
            if (t == 0u || (!BT_REUSE && t == 2u)) {
                [unroll] for (uint j = 0; j < A_ELEMS / 4; j++) {
                    LOAD_U32_UNALIGNED(src0, ql_base + 4 * j, q6k_l0[j]);
                }
            } else if (t == 1u || (!BT_REUSE && t == 3u)) {
                [unroll] for (uint j = 0; j < A_ELEMS / 4; j++) {
                    LOAD_U32_UNALIGNED(src0, ql_base + 4 * j, q6k_l1[j]);
                }
            }
            [unroll] for (uint j = 0; j < A_ELEMS / 4; j++) {
                const uint ql = (t & 1u) ? q6k_l1[j] : q6k_l0[j];
                const uint qh = q6k_h[j];
                const float dsc = (e0 + 4 * j < 16) ? d0 : d1;
                [unroll] for (uint b = 0; b < 4; b++) {
                    const int q = (int) (((byte_of(ql, b) >> lshift) & 0xFu) | (((byte_of(qh, b) >> hshift) & 3u) << 4)) - 32;
                    vals[j * 4 + b] = dsc * (float) q;
                }
            }
#elif defined(SRC0_IQ3_XXS) || defined(SRC0_IQ3_S)
            // exp882: grid pair l = a_part of sub-block s (elements 8 l .. 8 l + 7), layouts as in dequant_row.hlsli
            const uint blk = kt / 256;
            const uint s   = (kt % 256) / 32;
            [unroll] for (uint gl = 0; gl < A_ELEMS / 8; gl++) {   // exp1565: groups of 8 weights of this thread
            const uint l   = a_part * (A_ELEMS / 8) + gl;
#if defined(SRC0_IQ3_XXS)
            const uint base = (a_batch + a_r * stride_01 + blk) * 98;
            uint dbits, aux, q;
            LOAD_U16_UNALIGNED(src0, base, dbits);
            LOAD_U32_UNALIGNED(src0, base + 66 + 4 * s, aux);
            LOAD_U16_UNALIGNED(src0, base + 2 + 8 * s + 2 * l, q);
            const float db = f16tof32(dbits) * (0.5f + (float) (aux >> 28)) * 0.5f;
            const uint  sg = KSIGNS[(aux >> (7u * l)) & 127u];
            const uint  g1 = IQ3XXS_GRID[q & 0xFFu];
            const uint  g2 = IQ3XXS_GRID[(q >> 8) & 0xFFu];
#else
            const uint base = (a_batch + a_r * stride_01 + blk) * 110;
            uint dbits, sc, qh, sgw, q;
            LOAD_U16_UNALIGNED(src0, base, dbits);
            LOAD_U32_UNALIGNED(src0, base + 106 + s / 2, sc);
            LOAD_U32_UNALIGNED(src0, base + 66 + s, qh);
            LOAD_U32_UNALIGNED(src0, base + 74 + 4 * s, sgw);
            LOAD_U16_UNALIGNED(src0, base + 2 + 8 * s + 2 * l, q);
            const float db = f16tof32(dbits) * (float) (1u + 2u * ((sc >> (4u * (s & 1u))) & 0xFu));
            const uint  sg = byte_of(sgw, l);
            const uint  g1 = IQ3S_GRID[(q & 0xFFu) | (((qh >> (2u * l)) & 1u) << 8)];
            const uint  g2 = IQ3S_GRID[((q >> 8) & 0xFFu) | (((qh >> (2u * l + 1u)) & 1u) << 8)];
#endif
            [unroll] for (uint b = 0; b < 4; b++) {
                vals[8 * gl + b]     = db * BT_IQ_SV(g1, b, sg, b);
                vals[8 * gl + 4 + b] = db * BT_IQ_SV(g2, b, sg, 4 + b);
            }
            }
#elif defined(SRC0_IQ2_XXS) || defined(SRC0_IQ2_XS) || defined(SRC0_IQ2_S)
            // exp897: group l = a_part (elements 8 l .. 8 l + 7) of sub-block s, layouts as in dequant_row.hlsli (exp844)
            const uint blk = kt / 256;
            const uint s   = (kt % 256) / 32;
            [unroll] for (uint gl = 0; gl < A_ELEMS / 8; gl++) {   // exp1565: groups of 8 weights of this thread
            const uint l   = a_part * (A_ELEMS / 8) + gl;
#if defined(SRC0_IQ2_S)
            const uint base = (a_batch + a_r * stride_01 + blk) * 82;
            uint dbits, sc, qh, qw, sgw;
            LOAD_U16_UNALIGNED(src0, base, dbits);
            LOAD_U32_UNALIGNED(src0, base + 74 + s, sc);
            LOAD_U32_UNALIGNED(src0, base + 66 + s, qh);
            LOAD_U32_UNALIGNED(src0, base + 2 + 4 * s, qw);
            LOAD_U32_UNALIGNED(src0, base + 34 + 4 * s, sgw);
            const uint  gi = byte_of(qw, l) | (((qh >> (2u * l)) & 3u) << 8);
            const uint  sg = byte_of(sgw, l);
            const float db = f16tof32(dbits) * (0.5f + (float) ((sc >> (l < 2 ? 0u : 4u)) & 0xFu)) * 0.25f;
            const uint  g1 = IQ2S_GRID_LO[gi];
            const uint  g2 = IQ2S_GRID_HI[gi];
#elif defined(SRC0_IQ2_XXS)
            const uint base = (a_batch + a_r * stride_01 + blk) * 66;
            uint dbits, a0, a1;
            LOAD_U16_UNALIGNED(src0, base, dbits);
            LOAD_U32_UNALIGNED(src0, base + 2 + 8 * s, a0);
            LOAD_U32_UNALIGNED(src0, base + 6 + 8 * s, a1);
            const float db = f16tof32(dbits) * (0.5f + (float) (a1 >> 28)) * 0.25f;
            const uint  gi = byte_of(a0, l);
            const uint  sg = KSIGNS[(a1 >> (7u * l)) & 127u];
            const uint  g1 = IQ2XXS_GRID_LO[gi];
            const uint  g2 = IQ2XXS_GRID_HI[gi];
#else
            const uint base = (a_batch + a_r * stride_01 + blk) * 74;
            uint dbits, sc, qw;
            LOAD_U16_UNALIGNED(src0, base, dbits);
            LOAD_U32_UNALIGNED(src0, base + 66 + s, sc);
            LOAD_U32_UNALIGNED(src0, base + 2 + 8 * s + 4 * (l / 2u), qw);
            const uint  q  = (qw >> (16u * (l & 1u))) & 0xFFFFu;
            const uint  gi = q & 511u;
            const uint  sg = KSIGNS[(q >> 9) & 127u];
            const float db = f16tof32(dbits) * (0.5f + (float) ((sc >> (l < 2 ? 0u : 4u)) & 0xFu)) * 0.25f;
            const uint  g1 = IQ2XS_GRID_LO[gi];
            const uint  g2 = IQ2XS_GRID_HI[gi];
#endif
            [unroll] for (uint b = 0; b < 4; b++) {
                vals[8 * gl + b]     = db * BT_IQ_SV(g1, b, sg, b);
                vals[8 * gl + 4 + b] = db * BT_IQ_SV(g2, b, sg, 4 + b);
            }
            }
#elif defined(SRC0_Q2_K)
            // exp897: elements e0 .. e0 + A_ELEMS - 1 of sub-block s (layout as in dequant_row.hlsli): scale/min byte 2s for e < 16,
            // 2s + 1 for e >= 16; quant byte 16 + 32 * (s / 4) + e, shift 2 * (s % 4)
            const uint blk  = kt / 256;
            const uint s    = (kt % 256) / 32;
            const uint e0   = a_part * A_ELEMS;
            const uint base = (a_batch + a_r * stride_01 + blk) * 84;
            uint w, scw;
            LOAD_U32_UNALIGNED(src0, base + 80, w);
            LOAD_U16_UNALIGNED(src0, base + 2 * s, scw);
            const float d     = f16tof32(w & 0xFFFFu);
            const float dmin  = f16tof32(w >> 16);
            const uint  shift = 2u * (s % 4u);
            const uint  qbase = base + 16 + 32 * (s / 4) + e0;
            [unroll] for (uint j = 0; j < A_ELEMS / 4; j++) {
                uint q;
                LOAD_U32_UNALIGNED(src0, qbase + 4 * j, q);
                const uint  scb = (e0 + 4 * j < 16) ? (scw & 0xFFu) : (scw >> 8);
                const float dl  = d * (float) (scb & 0xFu);
                const float ml  = dmin * (float) (scb >> 4);
                [unroll] for (uint b = 0; b < 4; b++) {
                    vals[j * 4 + b] = dl * (float) ((byte_of(q, b) >> shift) & 3u) - ml;
                }
            }
#elif defined(SRC0_IQ4_XS)
            // exp882: elements e0 .. e0 + 7 of sub-block s: low nibbles of bytes 0..15 are elements 0..15, high nibbles 16..31
            const uint  blk  = kt / 256;
            const uint  s    = (kt % 256) / 32;
            const uint  base = (a_batch + a_r * stride_01 + blk) * 136;
            const uint2 hd   = src0.Load2(base);
            const float d    = f16tof32(hd.x & 0xFFFFu);
            const uint  ls   = ((byte_of(hd.y, s / 2) >> (4 * (s % 2))) & 0xFu) | ((((hd.x >> 16) >> (2 * s)) & 3u) << 4);
            const float dl   = d * ((float) ls - 32.0f);
            [unroll] for (uint gl = 0; gl < A_ELEMS / 8; gl++) {   // exp1565
            const uint  e0   = (a_part * (A_ELEMS / 8) + gl) * 8;
            const bool  high = e0 >= 16;
            [unroll] for (uint j = 0; j < 2; j++) {
                const uint q = src0.Load(base + 8 + 16 * s + (e0 % 16) + 4 * j);
                [unroll] for (uint b = 0; b < 4; b++) {
                    const uint byte = byte_of(q, b);
                    vals[8 * gl + j * 4 + b] = dl * BT_KV_IQ4NL[high ? (byte >> 4) : (byte & 0xFu)];
                }
            }
            }
#elif defined(SRC0_F32)
            // exp1560: F32 weights (attention scores of vision towers), any k: elements past k are zero
            const uint e0 = a_part * A_ELEMS;
            [unroll] for (uint j = 0; j < A_ELEMS / 4; j++) {
                const float4 w = asfloat(src0.Load4((a_batch + a_r * stride_01 + kt + e0 + 4 * j) * 4));
                [unroll] for (uint b = 0; b < 4; b++) {
#if defined(K_TAIL)
                    vals[j * 4 + b] = kt + e0 + 4 * j + b < k ? w[b] : 0.0f;
#else
                    vals[j * 4 + b] = w[b];
#endif
                }
            }
#elif defined(SRC0_F16)
            // exp1177: F16 weights in the big tile (host: k % 32 == 0, no DP4a); F16_AL = every row starts 4-byte aligned
            const uint hb = (a_batch + a_r * stride_01 + kt + a_part * A_ELEMS) * 2;
#if defined(F16_AL) && (A_ELEMS % 8 == 0)
            [unroll] for (uint j = 0; j < A_ELEMS / 8; j++) {
                const uint4 w = src0.Load4(hb + 16 * j);
                vals[j * 8 + 0] = f16tof32(w.x & 0xFFFFu); vals[j * 8 + 1] = f16tof32(w.x >> 16);
                vals[j * 8 + 2] = f16tof32(w.y & 0xFFFFu); vals[j * 8 + 3] = f16tof32(w.y >> 16);
                vals[j * 8 + 4] = f16tof32(w.z & 0xFFFFu); vals[j * 8 + 5] = f16tof32(w.z >> 16);
                vals[j * 8 + 6] = f16tof32(w.w & 0xFFFFu); vals[j * 8 + 7] = f16tof32(w.w >> 16);
            }
#else
            [unroll] for (uint j = 0; j < A_ELEMS / 2; j++) {
                uint q;
                LOAD_U32_UNALIGNED(src0, hb + 4 * j, q);
                vals[2 * j]     = f16tof32(q & 0xFFFFu);
                vals[2 * j + 1] = f16tof32(q >> 16);
            }
#endif
#else
            // Q8_0 block: f16 d, 32 int8
            const uint base = (a_batch + a_r * stride_01 + kt / 32) * 34;
            uint dbits;
            LOAD_U16_UNALIGNED(src0, base, dbits);
            const float d = f16tof32(dbits);
            [unroll] for (uint j = 0; j < A_ELEMS / 4; j++) {
                uint q;
                LOAD_U32_UNALIGNED(src0, base + 2 + a_part * A_ELEMS + 4 * j, q);
                [unroll] for (uint b = 0; b < 4; b++) {
                    vals[j * 4 + b] = (float) sbyte_of(q, b) * d;
                }
            }
#endif
        } else {
            [unroll] for (uint z = 0; z < A_ELEMS; z++) {
                vals[z] = 0.0f;
            }
        }
#if defined(BT_LINALG)
        [unroll] for (uint kl = 0; kl < A_ELEMS; kl++) {
            Ala[a_row * TILE_K + a_part * A_ELEMS + kl] = LA_F16(vals[kl]);
        }
#elif HALF_ON
        [unroll] for (uint kp = 0; kp < A_ELEMS / 2; kp++) {
            Atile[a_part * (A_ELEMS / 2) + kp][a_row] = f32tof16(vals[2 * kp]) | (f32tof16(vals[2 * kp + 1]) << 16);
        }
#else
        [unroll] for (uint ki = 0; ki < A_ELEMS; ki++) {
            Atile[a_part * A_ELEMS + ki][a_row] = vals[ki];
        }
#endif
        }
#if defined(B_IDLE)
        if (b_col < TILE_N)
#endif
        {
#if BT_BVEC && !defined(SRC1_F16)
        [unroll] for (uint i4 = 0; i4 < B_ELEMS / 4; i4++) {
            const uint ki0 = b_part * B_ELEMS + 4 * i4;
            float4 bv = float4(0.0f, 0.0f, 0.0f, 0.0f);
            if (b_ok) {
                bv = asfloat(src1.Load4((b_base + kt + ki0) * 4));
#if defined(BT_PRENORM)
                bv = (bv - col_mean) * col_scale * asfloat(norm_w.Load4((offset_norm_w + kt + ki0) * 4));
#if defined(BT_NORM_B)
                bv += asfloat(norm_b.Load4((offset_norm_b + kt + ki0) * 4));
#endif
#if defined(BT_NORM_B2)
                bv += asfloat(norm_b2.Load4((offset_norm_b2 + kt + ki0) * 4));
#endif
#endif
            }
#if defined(K_TAIL)
            [unroll] for (uint b4 = 0; b4 < 4; b4++) {
                if (kt + ki0 + b4 >= k) {
                    bv[b4] = 0.0f;
                }
            }
#endif
#if defined(BT_LINALG)
            [unroll] for (uint bl = 0; bl < 4; bl++) {
                Bla[b_col * TILE_K + ki0 + bl] = LA_F16(bv[bl]);
            }
#elif HALF_ON
            Btile[ki0 / 2][b_col] = f32tof16(bv.x) | (f32tof16(bv.y) << 16);
            Btile[ki0 / 2 + 1][b_col] = f32tof16(bv.z) | (f32tof16(bv.w) << 16);
#else
            Btile[ki0][b_col] = bv.x;
            Btile[ki0 + 1][b_col] = bv.y;
            Btile[ki0 + 2][b_col] = bv.z;
            Btile[ki0 + 3][b_col] = bv.w;
#endif
        }
#else
        [unroll] for (uint i = 0; i < B_ELEMS; i++) {
            const uint ki = b_part * B_ELEMS + i;
#if defined(SRC1_F16)
            uint bits;
            LOAD_U16_UNALIGNED(src1, (b_base + kt + ki) * 2, bits);
#if defined(BT_LINALG)
            Bla[b_col * TILE_K + ki] = LA_F16(b_ok ? f16tof32(bits) : 0.0f);
#else
            Btile[ki][b_col] = b_ok ? f16tof32(bits) : 0.0f;
#endif
#elif defined(BT_LINALG)
            Bla[b_col * TILE_K + ki] = LA_F16(b_ok ? LOAD_F32(src1, b_base + kt + ki) : 0.0f);
#else
            Btile[ki][b_col] = b_ok ? LOAD_F32(src1, b_base + kt + ki) : 0.0f;
#endif
        }
#endif
        }
        GroupMemoryBarrierWithGroupSync();

#if defined(BT_LINALG)
#if defined(LA_EMU)
        for (uint la1 = 0; la1 < LA_M * LA_N / LA_WS; la1++) {
            const uint el = la1 * LA_WS + la_lane, ra = (la_r + el / LA_N) * TILE_K, cb = (la_c + el % LA_N) * TILE_K;
            for (uint kl = 0; kl < TILE_K; kl++) {
                la_acc[la1] += Ala[ra + kl] * Bla[cb + kl];
            }
        }
#else
        const LA_MA la_a = LA_MA::Load(Ala, la_r * TILE_K, TILE_K, dx::linalg::MatrixLayout::RowMajor);
        const LA_MB la_b = LA_MB::Load(Bla, la_c * TILE_K, TILE_K, dx::linalg::MatrixLayout::ColMajor);
        la_acc.MultiplyAccumulate(la_a, la_b);
#endif
#elif HALF_ON && defined(BT_FP16)
        // exp1598: the staged halves are multiplied as they are, the 32 products of a block are summed in 16 bit, the blocks in 32 bit
        float16_t4 acch[REG_N][REG_M / 4];
        [unroll] for (uint jh = 0; jh < REG_N; jh++) {
            [unroll] for (uint qh = 0; qh < REG_M / 4; qh++) {
                acch[jh][qh] = (float16_t4) 0.0f;
            }
        }
        BT_KATTR for (uint kh = 0; kh < TILE_K / 2; kh++) {
            uint4 ah[REG_M / 4];
            uint  bh[REG_N];
            [unroll] for (uint q1 = 0; q1 < REG_M / 4; q1++) {
                ah[q1] = uint4(Atile[kh][BT_ROW(4 * q1)], Atile[kh][BT_ROW(4 * q1 + 1)], Atile[kh][BT_ROW(4 * q1 + 2)], Atile[kh][BT_ROW(4 * q1 + 3)]);
            }
            [unroll] for (uint j1 = 0; j1 < REG_N; j1++) {
                bh[j1] = Btile[kh][BT_COL(j1)];
            }
            [unroll] for (uint hs = 0; hs < 2; hs++) {
                [unroll] for (uint q2 = 0; q2 < REG_M / 4; q2++) {
                    const float16_t4 av = asfloat16((uint16_t4) (hs == 0 ? ah[q2] & 0xFFFFu : ah[q2] >> 16));
                    [unroll] for (uint j2 = 0; j2 < REG_N; j2++) {
                        const float16_t bv = asfloat16((uint16_t) (hs == 0 ? bh[j2] & 0xFFFFu : bh[j2] >> 16));
                        acch[j2][q2] = mad(av, bv.xxxx, acch[j2][q2]);
                    }
                }
            }
        }
        [unroll] for (uint j3 = 0; j3 < REG_N; j3++) {
            [unroll] for (uint i3 = 0; i3 < REG_M; i3++) {
                acc[i3][j3] += (float) acch[j3][i3 / 4][i3 % 4];
            }
        }
#elif HALF_ON
        BT_KATTR for (uint kp = 0; kp < TILE_K / 2; kp++) {
            uint a2[REG_M], b2[REG_N];
            [unroll] for (uint im2 = 0; im2 < REG_M; im2++) {
                a2[im2] = Atile[kp][BT_ROW(im2)];
            }
            [unroll] for (uint in2 = 0; in2 < REG_N; in2++) {
                b2[in2] = Btile[kp][BT_COL(in2)];
            }
            [unroll] for (uint hh = 0; hh < 2; hh++) {
                float a[REG_M], b[REG_N];
                [unroll] for (uint im5 = 0; im5 < REG_M; im5++) {
                    a[im5] = f16tof32(hh == 0 ? (a2[im5] & 0xFFFFu) : (a2[im5] >> 16));
                }
                [unroll] for (uint in5 = 0; in5 < REG_N; in5++) {
                    b[in5] = f16tof32(hh == 0 ? (b2[in5] & 0xFFFFu) : (b2[in5] >> 16));
                }
                [unroll] for (uint im6 = 0; im6 < REG_M; im6++) {
                    [unroll] for (uint in6 = 0; in6 < REG_N; in6++) {
                        acc[im6][in6] += a[im6] * b[in6];
                    }
                }
            }
        }
#else
        BT_KATTR for (uint kk = 0; kk < TILE_K; kk++) {
            float a[REG_M], b[REG_N];
            [unroll] for (uint im2 = 0; im2 < REG_M; im2++) {
                a[im2] = Atile[kk][BT_ROW(im2)];
            }
            [unroll] for (uint in2 = 0; in2 < REG_N; in2++) {
                b[in2] = Btile[kk][BT_COL(in2)];
            }
            [unroll] for (uint im3 = 0; im3 < REG_M; im3++) {
                [unroll] for (uint in3 = 0; in3 < REG_N; in3++) {
                    acc[im3][in3] += a[im3] * b[in3];
                }
            }
        }
#endif
        GroupMemoryBarrierWithGroupSync();
    }

#if defined(BT_SWIGLU) || defined(BT_GEGLU)
    const uint mo = m / 2;   // rows of the result
    const uint glu_base = offset_dst + batch * (mo * n);
    [unroll] for (uint jg = 0; jg < REG_N; jg++) {
        const uint c = col0 + BT_COL(jg);
        [unroll] for (uint ig = 0; ig < REG_M / 2; ig++) {
            const uint r = row0 / 2 + BT_PAIR(BT_ROW(ig));
            if (c < n && r < mo) {
                const float a = acc[ig][jg], b = acc[ig + REG_M / 2][jg];
#if defined(BT_SWIGLU)
                STORE_F32(dst, glu_base + c * mo + r, a / (1.0f + exp(-a)) * b);
#else
                const float val = 0.79788456080286535587989211986876f * a * (1.0f + 0.044715f * a * a);
                STORE_F32(dst, glu_base + c * mo + r, 0.5f * a * (2.0f - 2.0f / (exp(2.0f * val) + 1.0f)) * b);
#endif
            }
        }
    }
#elif defined(BT_ROPE)
    [unroll] for (uint jr = 0; jr < REG_N; jr++) {
        const uint c = col0 + BT_COL(jr);
        if (c >= n) {
            continue;
        }
        const float pos = (float) LOAD_I32(rope_pos, offset_pos + c);
        [unroll] for (uint ir = 0; ir < REG_M / 2; ir++) {
            const uint p = BT_PAIR(BT_ROW(ir));
            const uint r = row0 + p / BT_ROPE * (2 * BT_ROPE) + p % BT_ROPE;
            if (r < m) {   // m is a multiple of the head size
                float2 v = float2(acc[ir][jr], acc[ir + REG_M / 2][jr]);
                if (r < rope_m) {
                    const float theta = pos * pow(theta_scale, (float) (p % BT_ROPE));
                    const float2 t    = float2(cos(theta), sin(theta));
                    v = float2(v.x * t.x - v.y * t.y, v.x * t.y + v.y * t.x);
                }
                STORE_F32(dst, offset_dst + c * m + r, v.x);
                STORE_F32(dst, offset_dst + c * m + r + BT_ROPE, v.y);
            }
        }
    }
#else
    const uint dst_base = offset_dst + dst3_idx * (m * n * ne2) + dst2_idx * (m * n);
#if defined(BT_LINALG)
#if defined(LA_EMU)
    const uint la_len = LA_M * LA_N / LA_WS;
#else
    const uint la_len = la_acc.Length();
#endif
    for (uint la2 = 0; la2 < la_len; la2++) {
#if defined(LA_EMU)
        const uint  el2   = la2 * LA_WS + la_lane;
        const uint2 la_rc = uint2(el2 / LA_N, el2 % LA_N);
        const float la_v  = la_acc[la2];
#else
        const uint2 la_rc = la_acc.GetCoordinate(la2);
        const float la_v  = (float) la_acc.Get(la2);
#endif
        const uint c = col0 + la_c + la_rc.y;
        [unroll] for (uint once = 0; once < 1; once++) {
            const uint r = row0 + la_r + la_rc.x;
            if (la_rc.x < LA_M && la_rc.y < LA_N && r < m && c < n) {   // indices without a value have the coordinate 0xFFFFFFFF
                float v = la_v;
#else
    [unroll] for (uint jn4 = 0; jn4 < REG_N; jn4++) {
        const uint c = col0 + BT_COL(jn4);
        if (c >= n) {
            continue;
        }
        [unroll] for (uint im4 = 0; im4 < REG_M; im4++) {
            const uint r = row0 + BT_ROW(im4);
            if (r < m) {
                float v = acc[im4][jn4];
#endif
#if defined(BT_BIAS)
                v += LOAD_F32(add_bias, offset_bias + r);
#endif
#if defined(BT_RES)
                v += LOAD_F32(add_res, offset_res + dst_base - offset_dst + c * m + r);
#endif
                STORE_F32(dst, dst_base + c * m + r, bt_act(v));
            }
        }
    }
#endif
}
#endif   // BT_DP4A
#else
#ifndef TILE_M
#define TILE_M 64
#endif
#define TILE_N 32
#define TILE_K 32

// 256 threads as a 16 x 16 grid; each thread owns 4 rows and 2 columns of the output tile
#define TH_X 16
#define TH_Y 16
#define REG_M (TILE_M / TH_Y)
#define REG_N (TILE_N / TH_X)
#define NTHREADS (TH_X * TH_Y)

RWByteAddressBuffer src1 : register(u0);
RWByteAddressBuffer src0 : register(u1);
RWByteAddressBuffer dst  : register(u2);
#if defined(MMID)
RWByteAddressBuffer scratch : register(u3);
#endif

cbuffer Params : register(b0) {
    uint offset_src0;
    uint offset_src1;
    uint offset_dst;
    uint m;           // rows of src0 / dst
    uint n;           // columns of src1 / dst
    uint k;           // shared dimension
    uint stride_01;   // src0 row stride, elements or blocks
    uint stride_02;
    uint stride_03;
    uint stride_11;   // src1 column stride, elements
    uint stride_12;
    uint stride_13;
    uint ne2;         // dst dim 2
    uint broadcast2;  // src1 dim 2 / src0 dim 2
    uint broadcast3;
    uint n_batches;   // dst ne2 * ne3; the dispatch is rounded up to a 2D grid, so it can overshoot
#if defined(MMID)
    uint n_used;      // ids->ne[0]
    uint ne11;        // src1->ne[1]; the src1 row of slot s is s % ne11
    uint dst_s1;      // dst->nb[1] in elements
    uint dst_s2;      // dst->nb[2] in elements
    uint list_base;   // first list entry in scratch
#endif
    uint nwg_x;
};

groupshared float Atile[TILE_K][TILE_M];
groupshared float Btile[TILE_K][TILE_N];

#if !defined(SRC0_F32) && !defined(SRC0_F16) && !defined(SRC0_BF16) && !defined(SRC0_Q8_0) && !defined(SRC0_Q4_0) && \
    !defined(SRC0_Q4_K) && !defined(SRC0_Q6_K)
// dot_row with lane = block number and a TPR above any block count runs its loop once, for that
// block only. ACC then writes each value straight into the Atile column of this thread.
#define TILED_DOT_ROW
#define TPR 0x1000000u
#define MAX_COLS 1
static uint g_row;
#define ACC(a, kidx) { Atile[(kidx) % TILE_K][g_row] = (a); }
#if defined(IQ_SPLIT_ON) && (defined(SRC0_IQ3_XXS) || defined(SRC0_IQ3_S) || defined(SRC0_IQ2_S) || defined(SRC0_IQ2_XXS) || \
                             defined(SRC0_IQ2_XS) || defined(SRC0_IQ1_S))
// exp848: 4 threads per src0 row, each decodes group g_l (8 values) of the sub-block, so all NTHREADS = 4 * TILE_M threads stage
#define IQ_SPLIT
static uint g_l;
#define IQ_L0 g_l
#define IQ_L1 (g_l + 1u)
#define IQ_LUNROLL
#endif
#include "dequant_row.hlsli"
#endif

#if defined(SRC1_F16)
float load_src1(uint i) {
    uint bits;
    LOAD_U16_UNALIGNED(src1, i * 2, bits);
    return f16tof32(bits);
}
#else
float load_src1(uint i) {
    return LOAD_F32(src1, i);
}
#endif

// Dequantize the TILE_K elements of one src0 row starting at element k0 into vals[0..TILE_K-1].
// row_base is the row's offset in elements (float types) or blocks (quant types). k0 is a multiple of
// TILE_K, so for the block types it lands exactly on a block or K-quant sub-block boundary.
void load_a_row(uint row_base, uint k0, out float vals[TILE_K]) {
#if defined(SRC0_F32)
#if defined(K_TAIL)
    if (k0 + TILE_K > k) {
        [unroll] for (uint i = 0; i < TILE_K; i++) {
            vals[i] = (k0 + i < k) ? LOAD_F32(src0, row_base + k0 + i) : 0.0f;
        }
        return;
    }
#endif
    [unroll] for (uint i = 0; i < TILE_K; i += 4) {
        const uint4 w = src0.Load4((row_base + k0 + i) * 4);
        vals[i + 0] = asfloat(w.x);
        vals[i + 1] = asfloat(w.y);
        vals[i + 2] = asfloat(w.z);
        vals[i + 3] = asfloat(w.w);
    }
#elif defined(SRC0_F16)
#if defined(K_TAIL)
    if (k0 + TILE_K > k) {
        [unroll] for (uint i = 0; i < TILE_K; i++) {
            uint bits = 0;
            if (k0 + i < k) {
                LOAD_U16_UNALIGNED(src0, (row_base + k0 + i) * 2, bits);
            }
            vals[i] = f16tof32(bits);
        }
        return;
    }
#endif
    [unroll] for (uint i = 0; i < TILE_K; i += 2) {
        uint w;
        LOAD_U32_UNALIGNED(src0, (row_base + k0 + i) * 2, w);
        vals[i + 0] = f16tof32(w & 0xFFFFu);
        vals[i + 1] = f16tof32(w >> 16);
    }
#elif defined(SRC0_BF16)
    // exp1099: bf16 = the high 16 bits of an f32; K % 32 == 0 here (no K_TAIL for BF16)
    [unroll] for (uint i = 0; i < TILE_K; i += 2) {
        uint w;
        LOAD_U32_UNALIGNED(src0, (row_base + k0 + i) * 2, w);
        vals[i + 0] = asfloat(w << 16);
        vals[i + 1] = asfloat(w & 0xFFFF0000u);
    }
#elif defined(SRC0_Q8_0)
    // block: f16 d, 32 int8
    {
        const uint base = (row_base + k0 / 32) * 34;
        uint dbits;
        LOAD_U16_UNALIGNED(src0, base, dbits);
        const float d = f16tof32(dbits);
        [unroll] for (uint j = 0; j < 8; j++) {
            uint q;
            LOAD_U32_UNALIGNED(src0, base + 2 + 4 * j, q);
            [unroll] for (uint b = 0; b < 4; b++) {
                vals[j * 4 + b] = (float) sbyte_of(q, b) * d;
            }
        }
    }
#elif defined(SRC0_Q4_0)
    // block: f16 d, 16 bytes of nibbles; low nibbles are elements 0..15, high nibbles 16..31
    {
        const uint base = (row_base + k0 / 32) * 18;
        uint dbits;
        LOAD_U16_UNALIGNED(src0, base, dbits);
        const float d = f16tof32(dbits);
        [unroll] for (uint j = 0; j < 4; j++) {
            uint q;
            LOAD_U32_UNALIGNED(src0, base + 2 + 4 * j, q);
            [unroll] for (uint b = 0; b < 4; b++) {
                const uint byte = byte_of(q, b);
                vals[j * 4 + b]      = ((float) (byte & 0xFu) - 8.0f) * d;
                vals[16 + j * 4 + b] = ((float) (byte >> 4) - 8.0f) * d;
            }
        }
    }
#elif defined(SRC0_Q4_K)
    // super-block of 256: f16 d, f16 dmin, 12 bytes of 6-bit scales/mins, 128 bytes of nibbles.
    // sub-block s (32 values): pair s/2 uses bytes 16 + 32*(s/2), low nibbles for even s, high for odd s.
    {
        const uint blk  = k0 / 256;
        const uint s    = (k0 % 256) / 32;
        const uint base = (row_base + blk) * 144;
        uint w;
        LOAD_U32_UNALIGNED(src0, base, w);
        const float d    = f16tof32(w & 0xFFFFu);
        const float dmin = f16tof32(w >> 16);
        uint sc0, sc1, sc2;
        LOAD_U32_UNALIGNED(src0, base + 4, sc0);
        LOAD_U32_UNALIGNED(src0, base + 8, sc1);
        LOAD_U32_UNALIGNED(src0, base + 12, sc2);
        uint sc, mn;
        if (s < 4) {
            sc = byte_of(sc0, s) & 63u;
            mn = byte_of(sc1, s) & 63u;
        } else {
            sc = (byte_of(sc2, s - 4) & 0xFu) | ((byte_of(sc0, s - 4) >> 6) << 4);
            mn = (byte_of(sc2, s - 4) >> 4) | ((byte_of(sc1, s - 4) >> 6) << 4);
        }
        const float dl    = d * (float) sc;
        const float ml    = dmin * (float) mn;
        const uint  shift = (s & 1u) * 4u;
        const uint  qbase = base + 16 + 32 * (s / 2);
        [unroll] for (uint j = 0; j < 8; j++) {
            uint q;
            LOAD_U32_UNALIGNED(src0, qbase + 4 * j, q);
            [unroll] for (uint b = 0; b < 4; b++) {
                vals[j * 4 + b] = dl * (float) ((byte_of(q, b) >> shift) & 0xFu) - ml;
            }
        }
    }
#elif defined(SRC0_Q6_K)
    // super-block of 256: 128 bytes ql, 64 bytes qh, 16 int8 scales, f16 d.
    // sub-block s: half h = s/4 (128 values), t = s%4 selects the quarter inside the half.
    // The 16 scales are one per 16 values, so a sub-block of 32 uses two of them.
    {
        const uint blk  = k0 / 256;
        const uint s    = (k0 % 256) / 32;
        const uint h    = s / 4;
        const uint t    = s % 4;
        const uint base = (row_base + blk) * 210;
        uint dbits;
        LOAD_U16_UNALIGNED(src0, base + 208, dbits);
        const float d = f16tof32(dbits);
        const uint  ql_base = base + 64 * h + 32 * (t & 1u);
        const uint  qh_base = base + 128 + 32 * h;
        const uint  sc_base = base + 192 + 8 * h + 2 * t;
        const uint  lshift  = (t >> 1) * 4u;
        const uint  hshift  = t * 2u;
        uint scw;
        LOAD_U32_UNALIGNED(src0, sc_base, scw);
        const float d0 = d * (float) sbyte_of(scw, 0);
        const float d1 = d * (float) sbyte_of(scw, 1);
        [unroll] for (uint j = 0; j < 8; j++) {
            uint ql, qh;
            LOAD_U32_UNALIGNED(src0, ql_base + 4 * j, ql);
            LOAD_U32_UNALIGNED(src0, qh_base + 4 * j, qh);
            const float dsc = (j < 4) ? d0 : d1;
            [unroll] for (uint b = 0; b < 4; b++) {
                const int q = (int) (((byte_of(ql, b) >> lshift) & 0xFu) | (((byte_of(qh, b) >> hshift) & 3u) << 4)) - 32;
                vals[j * 4 + b] = dsc * (float) q;
            }
        }
    }
#endif
}

// exp1165: A_STAGE4 + TILE_M ported from the DX11 kernel (ggml-d3d11 mul_mat_tiled.hlsl, v0.4.12)
// exp1170: not for F32 - its old one-thread-per-row staging is faster on DX12 (exp1169)
#if defined(SRC0_F16) || defined(SRC0_Q8_0) || defined(SRC0_Q4_0) || defined(SRC0_Q4_K) || defined(SRC0_Q6_K)
// A_STAGE4: all 256 threads stage the A tile, 4 threads per src0 row, 8 values each (instead of 64 threads
// doing a whole row alone while the other 192 wait at the barrier)
#define A_STAGE4
#define A_PER_ROW (NTHREADS / TILE_M)
#if A_PER_ROW * TILE_M != NTHREADS || (A_PER_ROW != 1 && A_PER_ROW != 2 && A_PER_ROW != 4)
#error A_STAGE4 needs NTHREADS / TILE_M to be 1, 2 or 4
#endif

// element index inside the 32-value block of value i (0..7) of part p (0..3)
uint a_elem(uint p, uint i) {
#if defined(SRC0_Q4_0)
    return (i < 4) ? (p * 4 + i) : (16 + p * 4 + (i - 4));
#else
    return p * 8 + i;
#endif
}

void load_a_part(uint row_base, uint k0, uint p, out float v[8]) {
#if defined(K_TAIL) && (defined(SRC0_F32) || defined(SRC0_F16))
    if (k0 + p * 8 + 8 > k) {
        [unroll] for (uint i = 0; i < 8; i++) {
            const uint kk = k0 + p * 8 + i;
#if defined(SRC0_F32)
            v[i] = (kk < k) ? LOAD_F32(src0, row_base + kk) : 0.0f;
#else
            uint bits = 0;
            if (kk < k) {
                LOAD_U16_UNALIGNED(src0, (row_base + kk) * 2, bits);
            }
            v[i] = f16tof32(bits);
#endif
        }
        return;
    }
#endif
#if defined(SRC0_F32)
    const uint4 w0 = src0.Load4((row_base + k0 + p * 8) * 4);
    const uint4 w1 = src0.Load4((row_base + k0 + p * 8 + 4) * 4);
    v[0] = asfloat(w0.x); v[1] = asfloat(w0.y); v[2] = asfloat(w0.z); v[3] = asfloat(w0.w);
    v[4] = asfloat(w1.x); v[5] = asfloat(w1.y); v[6] = asfloat(w1.z); v[7] = asfloat(w1.w);
#elif defined(SRC0_F16) && defined(F16_AL)
    // exp1172: the host set F16_AL only when every row starts 4-byte aligned -> one 16-byte load for the 8 values
    const uint4 w = src0.Load4((row_base + k0 + p * 8) * 2);
    v[0] = f16tof32(w.x & 0xFFFFu); v[1] = f16tof32(w.x >> 16);
    v[2] = f16tof32(w.y & 0xFFFFu); v[3] = f16tof32(w.y >> 16);
    v[4] = f16tof32(w.z & 0xFFFFu); v[5] = f16tof32(w.z >> 16);
    v[6] = f16tof32(w.w & 0xFFFFu); v[7] = f16tof32(w.w >> 16);
#elif defined(SRC0_F16)
    [unroll] for (uint i = 0; i < 8; i += 2) {
        uint w;
        LOAD_U32_UNALIGNED(src0, (row_base + k0 + p * 8 + i) * 2, w);
        v[i + 0] = f16tof32(w & 0xFFFFu);
        v[i + 1] = f16tof32(w >> 16);
    }
#elif defined(SRC0_Q8_0)
    const uint base = (row_base + k0 / 32) * 34;
    uint dbits;
    LOAD_U16_UNALIGNED(src0, base, dbits);
    const float d = f16tof32(dbits);
    [unroll] for (uint j = 0; j < 2; j++) {
        uint q;
        LOAD_U32_UNALIGNED(src0, base + 2 + 8 * p + 4 * j, q);
        [unroll] for (uint b = 0; b < 4; b++) {
            v[j * 4 + b] = (float) sbyte_of(q, b) * d;
        }
    }
#elif defined(SRC0_Q4_K)
    // same sub-block decode as load_a_row; part p covers elements p*8..p*8+7, i.e. 4-byte groups 2p and 2p+1
    const uint blk  = k0 / 256;
    const uint sb   = (k0 % 256) / 32;
    const uint base = (row_base + blk) * 144;
    uint w;
    LOAD_U32_UNALIGNED(src0, base, w);
    const float d    = f16tof32(w & 0xFFFFu);
    const float dmin = f16tof32(w >> 16);
    uint sc0, sc1, sc2;
    LOAD_U32_UNALIGNED(src0, base + 4, sc0);
    LOAD_U32_UNALIGNED(src0, base + 8, sc1);
    LOAD_U32_UNALIGNED(src0, base + 12, sc2);
    uint sc, mn;
    if (sb < 4) {
        sc = byte_of(sc0, sb) & 63u;
        mn = byte_of(sc1, sb) & 63u;
    } else {
        sc = (byte_of(sc2, sb - 4) & 0xFu) | ((byte_of(sc0, sb - 4) >> 6) << 4);
        mn = (byte_of(sc2, sb - 4) >> 4) | ((byte_of(sc1, sb - 4) >> 6) << 4);
    }
    const float dl    = d * (float) sc;
    const float ml    = dmin * (float) mn;
    const uint  shift = (sb & 1u) * 4u;
    const uint  qbase = base + 16 + 32 * (sb / 2) + 8 * p;
    [unroll] for (uint j = 0; j < 2; j++) {
        uint q;
        LOAD_U32_UNALIGNED(src0, qbase + 4 * j, q);
        [unroll] for (uint b = 0; b < 4; b++) {
            v[j * 4 + b] = dl * (float) ((byte_of(q, b) >> shift) & 0xFu) - ml;
        }
    }
#elif defined(SRC0_Q6_K)
    const uint blk  = k0 / 256;
    const uint sb   = (k0 % 256) / 32;
    const uint h    = sb / 4;
    const uint t    = sb % 4;
    const uint base = (row_base + blk) * 210;
    uint dbits;
    LOAD_U16_UNALIGNED(src0, base + 208, dbits);
    const float d = f16tof32(dbits);
    const uint  ql_base = base + 64 * h + 32 * (t & 1u) + 8 * p;
    const uint  qh_base = base + 128 + 32 * h + 8 * p;
    const uint  sc_base = base + 192 + 8 * h + 2 * t;
    const uint  lshift  = (t >> 1) * 4u;
    const uint  hshift  = t * 2u;
    uint scw;
    LOAD_U32_UNALIGNED(src0, sc_base, scw);
    const float dsc = d * (float) sbyte_of(scw, p < 2 ? 0 : 1);
    [unroll] for (uint j = 0; j < 2; j++) {
        uint ql, qh;
        LOAD_U32_UNALIGNED(src0, ql_base + 4 * j, ql);
        LOAD_U32_UNALIGNED(src0, qh_base + 4 * j, qh);
        [unroll] for (uint b = 0; b < 4; b++) {
            const int q = (int) (((byte_of(ql, b) >> lshift) & 0xFu) | (((byte_of(qh, b) >> hshift) & 3u) << 4)) - 32;
            v[j * 4 + b] = dsc * (float) q;
        }
    }
#else // SRC0_Q4_0
    const uint base = (row_base + k0 / 32) * 18;
    uint dbits;
    LOAD_U16_UNALIGNED(src0, base, dbits);
    const float d = f16tof32(dbits);
    uint q;
    LOAD_U32_UNALIGNED(src0, base + 2 + 4 * p, q);
    [unroll] for (uint b = 0; b < 4; b++) {
        const uint byte = byte_of(q, b);
        v[b]     = ((float) (byte & 0xFu) - 8.0f) * d;
        v[4 + b] = ((float) (byte >> 4) - 8.0f) * d;
    }
#endif
}
#endif

[numthreads(NTHREADS, 1, 1)]
void main(uint3 gtid : SV_GroupThreadID, uint3 gid : SV_GroupID) {
    const uint tid       = gtid.x;
    const uint tx        = tid % TH_X;          // column group
    const uint ty        = tid / TH_X;          // row group
    const uint wg_linear = gid.y * nwg_x + gid.x;

    const uint tiles_m = (m + TILE_M - 1) / TILE_M;
    // staging: threads 0..TILE_M-1 take one src0 row each, so a row is dequantized exactly once;
    // all NTHREADS threads share the src1 tile, 8 threads per column, 4 values each
    const uint b_col  = tid / 8;
    const uint b_part = tid % 8;

#if defined(MMID)
    // workgroups past the tile count do no work. They do not return early: on the MTT S80 an early
    // return before the barriers gave wrong results. Their k loop runs zero times instead.
    const uint row0    = (wg_linear % tiles_m) * TILE_M;
    const uint ct      = wg_linear / tiles_m;
    const bool active  = ct < scratch.Load(0);
    uint3      tile    = uint3(0, 0, 0);
    if (active) {
        tile = scratch.Load3((1 + 3 * ct) * 4);
    }
#if defined(GGML_D3D11)
    // FXC refuses barriers in a loop whose count comes from a buffer load (X3663); inactive workgroups
    // run the full loop on tile 0 and store nothing (n_cols is 0)
    const uint k_end   = k;
#else
    const uint k_end   = active ? k : 0;
#endif
    const bool skip_tile = (tile.x & 0x80000000u) != 0;   // pairs with id -1 (upstream #26631): computed on expert 0, stored as zero
    const uint a_batch = offset_src0 + (tile.x & 0x7fffffffu) * stride_02;
    const uint n_cols  = tile.z;
    const bool b_ok    = b_col < n_cols;
    uint       b_base  = 0;
    if (b_ok) {
        const uint pair = scratch.Load((list_base + tile.y + b_col) * 4);
        b_base = offset_src1 + ((pair % n_used) % ne11) * stride_11 + (pair / n_used) * stride_12;
    }
#else
    const uint tiles_n = (n + TILE_N - 1) / TILE_N;
    const uint tile_id = wg_linear % (tiles_m * tiles_n);
    const uint batch   = wg_linear / (tiles_m * tiles_n);

    if (batch >= n_batches) {
        return;
    }
    const uint batches2  = ne2;
    const uint dst2_idx  = batch % batches2;
    const uint dst3_idx  = batch / batches2;
    const uint src02_idx = dst2_idx / broadcast2;
    const uint src03_idx = dst3_idx / broadcast3;

    const uint row0 = (tile_id % tiles_m) * TILE_M;
    const uint col0 = (tile_id / tiles_m) * TILE_N;

    const uint a_batch = offset_src0 + src03_idx * stride_03 + src02_idx * stride_02;
    const uint b_batch = offset_src1 + dst3_idx * stride_13 + dst2_idx * stride_12;
    const uint k_end   = k;
    const bool b_ok    = col0 + b_col < n;
    const uint b_base  = b_batch + (col0 + b_col) * stride_11;
#endif

    float acc[REG_M][REG_N];
    [unroll] for (uint im = 0; im < REG_M; im++) {
        [unroll] for (uint jn = 0; jn < REG_N; jn++) {
            acc[im][jn] = 0.0f;
        }
    }

    for (uint kt = 0; kt < k_end; kt += TILE_K) {
#if defined(A_STAGE4)
        {
            const uint ar = tid / A_PER_ROW;
            const uint r  = row0 + ar;
            [unroll] for (uint ps = 0; ps < 4 / A_PER_ROW; ps++) {
                const uint ap = tid % A_PER_ROW + ps * A_PER_ROW;
                float v[8];
                if (r < m) {
                    load_a_part(a_batch + r * stride_01, kt, ap, v);
                } else {
                    [unroll] for (uint z = 0; z < 8; z++) {
                        v[z] = 0.0f;
                    }
                }
                [unroll] for (uint zi = 0; zi < 8; zi++) {
                    Atile[a_elem(ap, zi)][ar] = v[zi];
                }
            }
        }
#elif defined(IQ_SPLIT)
        {
            const uint r = row0 + tid / 4;
            if (r < m) {
                uint  src1_base[MAX_COLS];
                float unused[MAX_COLS];
                src1_base[0] = 0;
                unused[0]    = 0.0f;
                g_row        = tid / 4;
                g_l          = tid % 4;
                dot_row(src0, a_batch + r * stride_01, kt / 32, 0, src1_base, unused);
            } else {
                [unroll] for (uint z = 0; z < 8; z++) {
                    Atile[(tid % 4) * 8 + z][tid / 4] = 0.0f;
                }
            }
        }
#else
        if (tid < TILE_M) {
            const uint r = row0 + tid;
#if defined(TILED_DOT_ROW)
            if (r < m) {
                uint  src1_base[MAX_COLS];
                float unused[MAX_COLS];
                src1_base[0] = 0;
                unused[0]    = 0.0f;
                g_row        = tid;
                dot_row(src0, a_batch + r * stride_01, kt / 32, 0, src1_base, unused);
            } else {
                [unroll] for (uint z = 0; z < TILE_K; z++) {
                    Atile[z][tid] = 0.0f;
                }
            }
#else
            float vals[TILE_K];
            if (r < m) {
                load_a_row(a_batch + r * stride_01, kt, vals);
            } else {
                [unroll] for (uint z = 0; z < TILE_K; z++) {
                    vals[z] = 0.0f;
                }
            }
            [unroll] for (uint ki = 0; ki < TILE_K; ki++) {
                Atile[ki][tid] = vals[ki];
            }
#endif
        }
#endif   // IQ_SPLIT
        [unroll] for (uint i = 0; i < 4; i++) {
            const uint ki = b_part * 4 + i;
            #if defined(K_TAIL)
            Btile[ki][b_col] = (b_ok && kt + ki < k) ? load_src1(b_base + kt + ki) : 0.0f;
#else
            Btile[ki][b_col] = b_ok ? load_src1(b_base + kt + ki) : 0.0f;
#endif
        }
        GroupMemoryBarrierWithGroupSync();

        [unroll] for (uint kk = 0; kk < TILE_K; kk++) {
            float a[REG_M], b[REG_N];
            [unroll] for (uint im2 = 0; im2 < REG_M; im2++) {
                a[im2] = Atile[kk][ty * REG_M + im2];
            }
            [unroll] for (uint in2 = 0; in2 < REG_N; in2++) {
                b[in2] = Btile[kk][tx * REG_N + in2];
            }
            [unroll] for (uint im3 = 0; im3 < REG_M; im3++) {
                [unroll] for (uint in3 = 0; in3 < REG_N; in3++) {
                    acc[im3][in3] += a[im3] * b[in3];
                }
            }
        }
        GroupMemoryBarrierWithGroupSync();
    }

#if !defined(MMID)
    const uint dst_base = offset_dst + dst3_idx * (m * n * batches2) + dst2_idx * (m * n);
#endif
    [unroll] for (uint im4 = 0; im4 < REG_M; im4++) {
        const uint r = row0 + ty * REG_M + im4;
        if (r >= m) {
            continue;
        }
        [unroll] for (uint in4 = 0; in4 < REG_N; in4++) {
#if defined(MMID)
            const uint j = tx * REG_N + in4;
            if (j < n_cols) {
                const uint pair = scratch.Load((list_base + tile.y + j) * 4);
                STORE_F32(dst, offset_dst + (pair % n_used) * dst_s1 + (pair / n_used) * dst_s2 + r, skip_tile ? 0.0f : acc[im4][in4]);
            }
#else
            const uint c = col0 + tx * REG_N + in4;
            if (c < n) {
                STORE_F32(dst, dst_base + c * m + r, acc[im4][in4]);
            }
#endif
        }
    }
}
#endif   // BIG_TILE
