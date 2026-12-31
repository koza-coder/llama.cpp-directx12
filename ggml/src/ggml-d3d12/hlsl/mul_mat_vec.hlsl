#include "common.hlsli"

// dst[row, col] = sum_k src0[row, k] * src1[col, k] (+ addend[row, col]) for up to MAX_COLS columns per dispatch.
// One dispatch can serve N_MATS (1..3) matrices that share src1 (q/k/v projections, ffn up/gate): every
// matrix gets its own range of workgroups starting at wg_start_M. A workgroup handles ROWS = WG_SIZE / TPR
// rows: TPR threads share one row and stride over k in units (4 elements for float types, one block or
// sub-block of 32 for quant types). The reduction is a groupshared tree inside each TPR block, so it does
// not depend on the wave size.
// defines: MMID (indirect per-expert product, see ggml_mul_mat_id), SRC0_{F32,F16,BF16,MXFP4,IQ2_S,IQ3_S,Q4_0,Q4_1,Q5_0,Q5_1,Q8_0,IQ4_NL,Q2_K,Q3_K,Q4_K,Q5_K,Q6_K,IQ4_XS}, TPR (power of two, 1..WG_SIZE), N_MATS (1..3), ONE_COL (single-column
//          products: no per-element column loop),
//          SRC1_F16 (f16 columns instead of f32),
//          FUSE_ADD (per-matrix optional addend, broadcast over dims 1..3 like ggml_add)
// src0 offsets/strides are in elements for float types and in blocks for quant types.

#if defined(NCOLS) && NCOLS > 4
#define MAX_COLS NCOLS   // exp885: 5..8 columns in one dispatch
#else
#define MAX_COLS 4
#endif

#define ROWS (WG_SIZE / TPR)
#if defined(SPLIT_S)
#if defined(FUSE_GLU)
#define ROW_SPAN 16                // exp1564: row r = 0 is the gate matrix, r = 1 the up matrix
#else
#define ROW_SPAN (16 * SPLIT_M)   // exp1536
#endif
#elif defined(RPT2)
#define ROW_SPAN (2 * ROWS)   // exp861: each thread also computes row + ROWS
#else
#define ROW_SPAN ROWS
#endif

RWByteAddressBuffer src1   : register(u0);
RWByteAddressBuffer src0_0 : register(u1);
#if defined(FUSE_NORM)
// exp1577 (idea: gr.cu of Strata): the group that finishes last (counted in tickets) runs the RMS_NORM + MUL that follows. Matrix 1 is unused
// then, its parameters carry: offset_src0_1 = weight, offset_dst_1 = result, m_1 = ticket slot, stride_01_1 = eps (float bits)
globallycoherent RWByteAddressBuffer dst_0 : register(u2);
RWByteAddressBuffer norm_w   : register(u4);
RWByteAddressBuffer norm_out : register(u5);
globallycoherent RWByteAddressBuffer tickets : register(u6);
groupshared uint split_last;
#else
RWByteAddressBuffer dst_0  : register(u2);
#endif
RWByteAddressBuffer add_0  : register(u3);
#if defined(MMID)
// MUL_MAT_ID: one expert matrix per id, N_MATS is always 1 and the add slot is unused
RWByteAddressBuffer ids    : register(u4);
#endif
#if N_MATS >= 2
RWByteAddressBuffer src0_1 : register(u4);
RWByteAddressBuffer dst_1  : register(u5);
RWByteAddressBuffer add_1  : register(u6);
#endif
#if N_MATS >= 3
RWByteAddressBuffer src0_2 : register(u7);
RWByteAddressBuffer dst_2  : register(u8);
RWByteAddressBuffer add_2  : register(u9);
#endif

#define MAT_PARAMS(M) \
    uint offset_src0_##M; \
    uint offset_dst_##M; \
    uint m_##M; \
    uint stride_01_##M; \
    uint stride_02_##M; \
    uint stride_03_##M; \
    uint add_flag_##M; \
    uint offset_add_##M; \
    uint add_ne1_##M; \
    uint add_ne2_##M; \
    uint add_ne3_##M; \
    uint add_s1_##M; \
    uint add_s2_##M; \
    uint add_s3_##M;

cbuffer Params : register(b0) {
    uint offset_src1;
    uint n;
    uint k;
    uint stride_11;
    uint stride_12;
    uint stride_13;
    uint bs02;
    uint bs03;
    uint broadcast2;
    uint broadcast3;
    uint col0;        // first column of this chunk; a dispatch covers columns col0 .. col0 + MAX_COLS - 1
    uint wg_start_1;  // first workgroup of matrix 1 (unused when N_MATS < 2)
    uint wg_start_2;  // first workgroup of matrix 2 (unused when N_MATS < 3)
    MAT_PARAMS(0)
    MAT_PARAMS(1)
    MAT_PARAMS(2)
#if defined(MMID)
    uint offset_ids;
    uint ids_s1;      // ids->nb[1] in elements
    uint n_used;      // ids->ne[0]
    uint b_ne1;       // src1->ne[1], the id slot is taken modulo this
    uint dst_s1;      // dst->nb[1] in elements
    uint dst_s2;      // dst->nb[2] in elements
#endif
    uint nwg_x;
};

#if defined(SPLIT_S)
#if defined(SPLIT_NC)
#define SPLIT_NE (SPLIT_NC * SPLIT_M)   // exp1572: value c * SPLIT_M + r = column c of row r
#else
#define SPLIT_NE SPLIT_M
#endif
groupshared float split_part[SPLIT_NE * WG_SIZE];
#elif TPR > 1
groupshared float partial[MAX_COLS][WG_SIZE];
#if defined(RPT2)
groupshared float partial2[WG_SIZE];
#endif
#endif

// src1 columns are f32 unless SRC1_F16 is set (the vision tower multiplies two f16 tensors)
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

// accumulate one value of src0 (already dequantized) against every column of src1
#if defined(ONE_COL)
#define ACC(a, kidx) { acc[0] += (a) * load_src1(src1_base[0] + (kidx)); }
#else
#define ACC(a, kidx) { \
    [unroll] for (uint _c = 0; _c < MAX_COLS; _c++) { \
        if (_c < ncols) { acc[_c] += (a) * load_src1(src1_base[_c] + (kidx)); } \
    } \
}
#endif

#include "dequant_row.hlsli"

#if defined(SPLIT_S)
// exp1536, exp1537: one column. 128 threads cover 256 columns of 16 rows (8 threads per row, 32 weights each), the SPLIT_S groups of 128 threads
// take every SPLIT_S-th piece of 256 columns. A thread does SPLIT_M rows with the same 32 src1 values. The bits of the weights are masked but not
// shifted (shifts are slow on the MTT S80): one sum per byte position, scaled once at the end.
static const uint4  SPLIT_B  = uint4(1u, 0x100u, 0x10000u, 0x1000000u);
static const float4 SPLIT_P0 = float4(1.0f, 1.0f / 256.0f, 1.0f / 65536.0f, 1.0f / 16777216.0f);
#define SPLIT_X8 0x80808080u   // exp1608: signed bytes of Q8_0 as 0..255, value + 128
// sum of the masked bits (mask = same bits in all 4 bytes) of 16 bytes times 16 values, one sum per byte position
float4 split_sum(uint4 q, uint mask, float4 y[4]) {
    const uint4 m = SPLIT_B * mask;
    return (float4) (q.xxxx & m) * y[0] + (float4) (q.yyyy & m) * y[1] + (float4) (q.zzzz & m) * y[2] + (float4) (q.wwww & m) * y[3];
}
// one row: 32 weights of block u times the 32 src1 values ya, yc (sy0, sy1 = their sums)
float split_row(RWByteAddressBuffer src0, uint row_b, uint u, uint pc, float4 ya[4], float4 yc[4], float sy0, float sy1) {
    const uint blk = u / 8;
#if defined(SRC0_Q4_K) || defined(SRC0_Q5_K)
    const uint  pp = pc / 2, bs = 16 * (pp & 1u);
    const bool  hi = pp >= 2;
    const uint  m6 = hi ? 0xC0u : 0x3Fu, m4 = hi ? 0xFu : 0u;
    const float f6 = hi ? 0.25f : 1.0f;
#elif defined(SRC0_Q6_K)
    const uint  h16 = pc & 1u, pl = (pc >> 1) & 1u, hf = pc >> 2;    // 16 of the 32 l, ql plane, half of the block
#endif
#if defined(SRC0_Q4_K) || defined(SRC0_Q5_K)
#if defined(SRC0_Q4_K)
            const uint  base = (row_b + blk) * 144;
            const uint4 hd = src0.Load4(base), q = src0.Load4(base + 16 + 16 * pc);
#else
            const uint  base = (row_b + blk) * 176;
            const uint4 hd = src0.Load4(base), q = src0.Load4(base + 48 + 16 * pc), h = src0.Load4(base + 16 + 16 * (pc % 2));
#endif
            // the 6-bit scales and mins of the two sub-blocks 2 * pp and 2 * pp + 1
            const uint  hy = hd.y >> bs, hz = hd.z >> bs, hw = hd.w >> bs;
            const float sc0 = (float) (hy & m6) * f6 + (float) (hw & m4);
            const float sc1 = ((float) (hy & (m6 << 8)) * f6 + (float) (hw & (m4 << 8))) / 256.0f;
            const float mn0 = (float) (hz & m6) * f6 + (float) (hw & (m4 << 4)) / 16.0f;
            const float mn1 = ((float) (hz & (m6 << 8)) * f6 + (float) (hw & (m4 << 12)) / 16.0f) / 256.0f;
#if defined(SRC0_Q5_K) && defined(SPLIT_OR)
            // exp1735: fifth bit joined to the 4-bit part, whole 5-bit weights into the sums
            const uint4 hs = h >> (2 * pp);
            const float q0 = dot(split_sum((q & 0x0F0F0F0Fu) | ((hs << 4) & 0x10101010u), 0x1Fu, ya), SPLIT_P0);
            const float q1 = dot(split_sum(((q >> 4) & 0x0F0F0F0Fu) | ((hs << 3) & 0x10101010u), 0x1Fu, yc), SPLIT_P0);
#else
            float q0 = dot(split_sum(q, 0x0Fu, ya), SPLIT_P0), q1 = dot(split_sum(q, 0xF0u, yc), SPLIT_P0) / 16.0f;
#endif
#if defined(SRC0_Q5_K) && !defined(SPLIT_OR)
            // fifth bit: bit 2 * pp (2 * pp + 1) of the qh bytes, worth 16
            q0 += dot(split_sum(h, 1u << (2 * pp), ya), SPLIT_P0) * (16.0f / (float) (1u << (2 * pp)));
            q1 += dot(split_sum(h, 2u << (2 * pp), yc), SPLIT_P0) * (8.0f / (float) (1u << (2 * pp)));
#endif
            return f16tof32(hd.x & 0xFFFFu) * (sc0 * q0 + sc1 * q1) - f16tof32(hd.x >> 16) * (mn0 * sy0 + mn1 * sy1);
#elif defined(SRC0_Q6_K)
            const uint  base = (row_b + blk) * 210;
            const bool  ph = (base & 2u) != 0;   // blocks start on 2 bytes; all windows share the phase
            const uint  aq = (base + 64 * hf + 32 * pl + 16 * h16) & ~3u, ah = (base + 128 + 32 * hf + 16 * h16) & ~3u;
            uint4 q = src0.Load4(aq), h = src0.Load4(ah);
            const uint q4 = src0.Load(aq + 16), h4 = src0.Load(ah + 16);
            const uint3 ws = src0.Load3((base + 192 + 8 * hf) & ~3u);
            uint s0 = ws.x, s1 = ws.y;
            if (ph) {
                q  = (q >> 16) | (uint4(q.yzw, q4) << 16);
                h  = (h >> 16) | (uint4(h.yzw, h4) << 16);
                s0 = (ws.x >> 16) | (ws.y << 16);
                s1 = (ws.y >> 16) | (ws.z << 16);
            }
            uint dbits;
            LOAD_U16_UNALIGNED(src0, base + 208, dbits);
            // 4 bits from ql, 2 more (worth 16 and 32) from qh, minus 32
#if defined(SPLIT_OR)
            const uint4 hs = h >> (2 * pl);   // exp1735, as for Q5_K
            const float q0 = dot(split_sum((q & 0x0F0F0F0Fu) | ((hs << 4) & 0x30303030u), 0x3Fu, ya), SPLIT_P0) - 32.0f * sy0;
            const float q1 = dot(split_sum(((q >> 4) & 0x0F0F0F0Fu) | (hs & 0x30303030u), 0x3Fu, yc), SPLIT_P0) - 32.0f * sy1;
#else
            const float fh = 16.0f / (float) (1u << (2 * pl));
            const float q0 = dot(split_sum(q, 0x0Fu, ya), SPLIT_P0) + dot(split_sum(h, 3u << (2 * pl), ya), SPLIT_P0) * fh - 32.0f * sy0;
            const float q1 = (dot(split_sum(q, 0xF0u, yc), SPLIT_P0) + dot(split_sum(h, 0x30u << (2 * pl), yc), SPLIT_P0) * fh) / 16.0f - 32.0f * sy1;
#endif
            const uint  is = 2 * pl + h16;
            return f16tof32(dbits) * ((float) sbyte_of(s0, is) * q0 + (float) sbyte_of(s1, is) * q1);
#elif defined(SRC0_Q8_0)
            const uint  base = (row_b + u) * 34, a0 = base & ~3u;
            const uint4 w = src0.Load4(a0), x = src0.Load4(a0 + 16), n0 = uint4(w.yzw, x.x), n1 = uint4(x.yzw, src0.Load(a0 + 32));
            const bool  odd = (base & 2u) != 0;
            const uint4 q = odd ? n0 : ((w >> 16) | (n0 << 16)), h = odd ? n1 : ((x >> 16) | (n1 << 16));
            const float d = f16tof32(odd ? (w.x >> 16) : (w.x & 0xFFFFu));
            return d * (dot(split_sum(q ^ SPLIT_X8, 0xFFu, ya), SPLIT_P0) + dot(split_sum(h ^ SPLIT_X8, 0xFFu, yc), SPLIT_P0) - 128.0f * (sy0 + sy1));
#else   // Q4_0
            const uint  base = (row_b + u) * 18, a0 = base & ~3u;
            const uint4 w = src0.Load4(a0), n = uint4(w.yzw, src0.Load(a0 + 16));
            const bool  odd = (base & 2u) != 0;
            const uint4 q = odd ? n : ((w >> 16) | (n << 16));
            const float d = f16tof32(odd ? (w.x >> 16) : (w.x & 0xFFFFu));
            return d * (dot(split_sum(q, 0x0Fu, ya), SPLIT_P0) + dot(split_sum(q, 0xF0u, yc), SPLIT_P0) / 16.0f - 8.0f * (sy0 + sy1));
#endif
}
void split_dot(RWByteAddressBuffer src0, uint row_base[SPLIT_M], uint wv, uint pc, uint y_base, inout float acc[SPLIT_M]) {
    uint r, j;
    // the two groups of 16 values of this thread
#if defined(SRC0_Q4_K) || defined(SRC0_Q5_K)
    const uint o0 = 64 * (pc / 2) + 16 * (pc % 2), o1 = o0 + 32;
#elif defined(SRC0_Q6_K)
    const uint o0 = 128 * (pc >> 2) + 32 * ((pc >> 1) & 1u) + 16 * (pc & 1u), o1 = o0 + 64;
#else
    const uint o0 = 32 * pc, o1 = o0 + 16;
#endif
    for (uint u = wv * 8 + pc; u < k / 32; u += 8 * SPLIT_S) {
        const uint blk = u / 8, y0 = (y_base + blk * 256 + o0) * 4, y1 = (y_base + blk * 256 + o1) * 4;
        float4 ya[4], yc[4];
        float  sy0 = 0.0f, sy1 = 0.0f;
        [unroll] for (j = 0; j < 4; j++) {
            ya[j] = asfloat(src1.Load4(y0 + 16 * j));
            yc[j] = asfloat(src1.Load4(y1 + 16 * j));
            sy0 += dot(ya[j], 1.0f);
            sy1 += dot(yc[j], 1.0f);
        }
#if defined(FUSE_GLU)
        acc[0] += split_row(src0_0, row_base[0], u, pc, ya, yc, sy0, sy1);
        acc[1] += split_row(src0_1, row_base[1], u, pc, ya, yc, sy0, sy1);
#else
        [unroll] for (r = 0; r < SPLIT_M; r++) { acc[r] += split_row(src0, row_base[r], u, pc, ya, yc, sy0, sy1); }
#endif
    }
}
#if defined(SPLIT_NC)
// exp1572: 2..8 columns. The 32 weights of block u, unpacked once: value i of the two groups of 16 is d[i / 4], scale and offset included
void split_unpack(RWByteAddressBuffer src0, uint row_b, uint u, uint pc, out float4 d[8]) {
    const uint blk = u / 8;
    uint4  q, h = 0;
    uint   h0 = 0, h1 = 0;                    // masks of the extra bits, as in split_row
    float  s0, s1, m0, m1, f0 = 0.0f, f1 = 0.0f;
#if defined(SRC0_Q4_K) || defined(SRC0_Q5_K)
    const uint  pp = pc / 2, bs = 16 * (pp & 1u);
    const bool  hi = pp >= 2;
    const uint  m6 = hi ? 0xC0u : 0x3Fu, m4 = hi ? 0xFu : 0u;
    const float f6 = hi ? 0.25f : 1.0f;
#if defined(SRC0_Q4_K)
    const uint  base = (row_b + blk) * 144;
    q = src0.Load4(base + 16 + 16 * pc);
#else
    const uint  base = (row_b + blk) * 176;
    q  = src0.Load4(base + 48 + 16 * pc);
    h  = src0.Load4(base + 16 + 16 * (pc % 2));
    h0 = 1u << (2 * pp);
    h1 = 2u << (2 * pp);
    f0 = 16.0f / (float) h0;
    f1 = 256.0f / (float) h1;
#endif
    const uint4 hd = src0.Load4(base);
    const uint  hy = hd.y >> bs, hz = hd.z >> bs, hw = hd.w >> bs;
    const float ds = f16tof32(hd.x & 0xFFFFu), dm = f16tof32(hd.x >> 16);
    s0 = ds * ((float) (hy & m6) * f6 + (float) (hw & m4));
    s1 = ds * ((float) (hy & (m6 << 8)) * f6 + (float) (hw & (m4 << 8))) / 256.0f;
    m0 = dm * ((float) (hz & m6) * f6 + (float) (hw & (m4 << 4)) / 16.0f);
    m1 = dm * ((float) (hz & (m6 << 8)) * f6 + (float) (hw & (m4 << 12)) / 16.0f) / 256.0f;
#elif defined(SRC0_Q6_K)
    const uint  h16 = pc & 1u, pl = (pc >> 1) & 1u, hf = pc >> 2;
    const uint  base = (row_b + blk) * 210;
    const bool  ph = (base & 2u) != 0;
    const uint  aq = (base + 64 * hf + 32 * pl + 16 * h16) & ~3u, ah = (base + 128 + 32 * hf + 16 * h16) & ~3u;
    q = src0.Load4(aq);
    h = src0.Load4(ah);
    const uint q4 = src0.Load(aq + 16), h4 = src0.Load(ah + 16);
    const uint3 ws = src0.Load3((base + 192 + 8 * hf) & ~3u);
    uint c0 = ws.x, c1 = ws.y;
    if (ph) {
        q  = (q >> 16) | (uint4(q.yzw, q4) << 16);
        h  = (h >> 16) | (uint4(h.yzw, h4) << 16);
        c0 = (ws.x >> 16) | (ws.y << 16);
        c1 = (ws.y >> 16) | (ws.z << 16);
    }
    uint dbits;
    LOAD_U16_UNALIGNED(src0, base + 208, dbits);
    h0 = 3u << (2 * pl);
    h1 = 0x30u << (2 * pl);
    f0 = f1 = 16.0f / (float) (1u << (2 * pl));
    const uint  is = 2 * pl + h16;
    const float ds = f16tof32(dbits);
    s0 = ds * (float) sbyte_of(c0, is);
    s1 = ds * (float) sbyte_of(c1, is);
    m0 = 32.0f * s0;
    m1 = 32.0f * s1;
#elif defined(SRC0_Q8_0)
    const uint  base = (row_b + u) * 34, a0 = base & ~3u;
    const uint4 w = src0.Load4(a0), x = src0.Load4(a0 + 16), n0 = uint4(w.yzw, x.x), n1 = uint4(x.yzw, src0.Load(a0 + 32));
    const bool  odd = (base & 2u) != 0;
    q  = odd ? n0 : ((w >> 16) | (n0 << 16));
    h  = odd ? n1 : ((x >> 16) | (n1 << 16));
    s0 = s1 = f16tof32(odd ? (w.x >> 16) : (w.x & 0xFFFFu));
    m0 = m1 = 128.0f * s0;
#else   // Q4_0
    const uint  base = (row_b + u) * 18, a0 = base & ~3u;
    const uint4 w = src0.Load4(a0), n4 = uint4(w.yzw, src0.Load(a0 + 16));
    const bool  odd = (base & 2u) != 0;
    q  = odd ? n4 : ((w >> 16) | (n4 << 16));
    s0 = s1 = f16tof32(odd ? (w.x >> 16) : (w.x & 0xFFFFu));
    m0 = m1 = 8.0f * s0;
#endif
    const float4 p0 = SPLIT_P0 * s0, p1 = SPLIT_P0 * (s1 / 16.0f);
    [unroll] for (uint i = 0; i < 4; i++) {
#if defined(SRC0_Q8_0)
        d[i]     = (float4) ((q[i] ^ SPLIT_X8) & (SPLIT_B * 0xFFu)) * p0 - m0;
        d[4 + i] = (float4) ((h[i] ^ SPLIT_X8) & (SPLIT_B * 0xFFu)) * p0 - m1;
#elif defined(SRC0_Q5_K) || defined(SRC0_Q6_K)
        d[i]     = ((float4) (q[i] & (SPLIT_B * 0x0Fu)) + (float4) (h[i] & (SPLIT_B * h0)) * f0) * p0 - m0;
        d[4 + i] = ((float4) (q[i] & (SPLIT_B * 0xF0u)) + (float4) (h[i] & (SPLIT_B * h1)) * f1) * p1 - m1;
#else
        d[i]     = (float4) (q[i] & (SPLIT_B * 0x0Fu)) * p0 - m0;
        d[4 + i] = (float4) (q[i] & (SPLIT_B * 0xF0u)) * p1 - m1;
#endif
    }
}
void split_dot_nc(RWByteAddressBuffer src0, uint row_base[SPLIT_M], uint wv, uint pc, uint y_base, inout float acc[SPLIT_NE]) {
#if defined(SRC0_Q4_K) || defined(SRC0_Q5_K)
    const uint o0 = 64 * (pc / 2) + 16 * (pc % 2), o1 = o0 + 32;
#elif defined(SRC0_Q6_K)
    const uint o0 = 128 * (pc >> 2) + 32 * ((pc >> 1) & 1u) + 16 * (pc & 1u), o1 = o0 + 64;
#else
    const uint o0 = 32 * pc, o1 = o0 + 16;
#endif
    for (uint u = wv * 8 + pc; u < k / 32; u += 8 * SPLIT_S) {
        const uint y0 = (y_base + (u / 8) * 256 + o0) * 4, y1 = (y_base + (u / 8) * 256 + o1) * 4;
        float4 d[SPLIT_M][8];
        uint   r;
#if defined(FUSE_GLU)
        split_unpack(src0_0, row_base[0], u, pc, d[0]);
        split_unpack(src0_1, row_base[1], u, pc, d[1]);
#else
        [unroll] for (r = 0; r < SPLIT_M; r++) { split_unpack(src0, row_base[r], u, pc, d[r]); }
#endif
        [unroll] for (uint c = 0; c < SPLIT_NC; c++) {
            [unroll] for (uint j = 0; j < 4; j++) {
                const float4 ya = asfloat(src1.Load4(y0 + c * stride_11 * 4 + 16 * j)), yc = asfloat(src1.Load4(y1 + c * stride_11 * 4 + 16 * j));
                [unroll] for (r = 0; r < SPLIT_M; r++) { acc[c * SPLIT_M + r] += dot(d[r][j], ya) + dot(d[r][4 + j], yc); }
            }
        }
    }
}
#define split_dot split_dot_nc
#endif
#if defined(SPLIT_NOSH)
// exp1573: no shifts per block. SPLIT_NW words hold the 16 weight bytes; the bytes in front of and behind them meet a zero in src1.
#if defined(SRC0_Q4_0) || defined(SRC0_Q6_K) || defined(SRC0_Q8_0)
#define SPLIT_NW 5
#else
#define SPLIT_NW 4
#endif
// the 16 values y in the order of the bytes of the SPLIT_NW words; the phase is the same for all blocks and stored rows of a thread
void split_place(uint row_b, uint u, float4 y[4], out float4 z[SPLIT_NW]) {
    uint i;
#if SPLIT_NW == 5
#if defined(SRC0_Q4_0) || defined(SRC0_Q8_0)
    const bool   mid = ((row_b + u) & 1u) == 0;       // the first word holds the scale and 2 weight bytes, else the scale only
    const float4 a[5] = { (float4) 0.0f, y[0], y[1], y[2], y[3] };
#else
    const bool   mid = ((row_b + u / 8) & 1u) != 0;
    const float4 a[5] = { y[0], y[1], y[2], y[3], (float4) 0.0f };
#endif
    const float4 b[5] = { float4(0.0f, 0.0f, y[0].xy), float4(y[0].zw, y[1].xy), float4(y[1].zw, y[2].xy), float4(y[2].zw, y[3].xy), float4(y[3].zw, 0.0f, 0.0f) };
    [unroll] for (i = 0; i < 5; i++) { z[i] = mid ? b[i] : a[i]; }
#else
    [unroll] for (i = 0; i < 4; i++) { z[i] = y[i]; }
#endif
}
// words q (4 bits) and h (extra bits, masks h0 h1, factors f0 f1) of block u; weight = s * bits - m for the two groups of 16
void split_parts(RWByteAddressBuffer src0, uint row_b, uint u, uint pc, out uint q[SPLIT_NW], out uint h[SPLIT_NW], out uint h0, out uint h1, out float f0, out float f1,
                 out float s0, out float s1, out float m0, out float m1) {
    const uint blk = u / 8;
    uint4 w, x = 0;
    uint  i;
    h0 = h1 = 0; f0 = f1 = 0.0f;
#if defined(SRC0_Q4_K) || defined(SRC0_Q5_K)
    const uint  pp = pc / 2, bs = 16 * (pp & 1u);
    const bool  hi = pp >= 2;
    const uint  m6 = (hi ? 0xC0u : 0x3Fu) << bs, m4 = (hi ? 0xFu : 0u) << bs;
    const float g4 = (bs != 0 ? 1.0f / 65536.0f : 1.0f), g6 = hi ? 0.25f * g4 : g4;
#if defined(SRC0_Q4_K)
    const uint  base = (row_b + blk) * 144;
    w = src0.Load4(base + 16 + 16 * pc);
#else
    const uint  base = (row_b + blk) * 176;
    w  = src0.Load4(base + 48 + 16 * pc);
    x  = src0.Load4(base + 16 + 16 * (pc % 2));
    h0 = 1u << (2 * pp);
    h1 = 2u << (2 * pp);
    f0 = 16.0f / (float) h0;
    f1 = 256.0f / (float) h1;
#endif
    const uint4 hd = src0.Load4(base);
    const float ds = f16tof32(hd.x), dm = f16tof32(hd.x >> 16);
    s0 = ds * ((float) (hd.y & m6) * g6 + (float) (hd.w & m4) * g4);
    s1 = ds * ((float) (hd.y & (m6 << 8)) * g6 + (float) (hd.w & (m4 << 8)) * g4) / 256.0f;
    m0 = dm * ((float) (hd.z & m6) * g6 + (float) (hd.w & (m4 << 4)) * (g4 / 16.0f));
    m1 = dm * ((float) (hd.z & (m6 << 8)) * g6 + (float) (hd.w & (m4 << 12)) * (g4 / 16.0f)) / 256.0f;
#elif defined(SRC0_Q6_K)
    const uint h16 = pc & 1u, pl = (pc >> 1) & 1u, hf = pc >> 2;
    const uint base = (row_b + blk) * 210;
    const uint aq = (base + 64 * hf + 32 * pl + 16 * h16) & ~3u, ah = (base + 128 + 32 * hf + 16 * h16) & ~3u;
    w = src0.Load4(aq);
    x = src0.Load4(ah);
    q[4] = src0.Load(aq + 16);
    h[4] = src0.Load(ah + 16);
    h0 = 3u << (2 * pl);
    h1 = 0x30u << (2 * pl);
    f0 = f1 = pl != 0 ? 4.0f : 16.0f;
    // signed scale bytes of the two groups, 4 bytes apart, moved to the top byte
    const uint  bs = base + 192 + 8 * hf + 2 * pl + h16;
    const int2  sc = asint((src0.Load2(bs & ~3u) << (24 - 8 * (bs & 3u))) & 0xFF000000u);
    uint dbits;
    LOAD_U16_UNALIGNED(src0, base + 208, dbits);
    const float ds = f16tof32(dbits) / 16777216.0f;
    s0 = ds * (float) sc.x;
    s1 = ds * (float) sc.y;
    m0 = 32.0f * s0;
    m1 = 32.0f * s1;
#elif defined(SRC0_Q8_0)
    const uint base = (row_b + u) * 34, a0 = base & ~3u;
    w = src0.Load4(a0);
    x = src0.Load4(a0 + 16);
    q[4] = x.x;
    h[4] = src0.Load(a0 + 32);
    s0 = s1 = f16tof32((base & 2u) != 0 ? (w.x >> 16) : w.x);
    m0 = m1 = 128.0f * s0;
#else   // Q4_0
    const uint base = (row_b + u) * 18, a0 = base & ~3u;
    w = src0.Load4(a0);
    q[4] = src0.Load(a0 + 16);
    h[4] = 0;
    s0 = s1 = f16tof32((base & 2u) != 0 ? (w.x >> 16) : w.x);
    m0 = m1 = 8.0f * s0;
#endif
    [unroll] for (i = 0; i < 4; i++) { q[i] = w[i]; h[i] = x[i]; }
}
void split_dot_v2(RWByteAddressBuffer src0, uint row_base[SPLIT_M], uint wv, uint pc, uint y_base, inout float acc[SPLIT_NE]) {
#if defined(SRC0_Q4_K) || defined(SRC0_Q5_K)
    const uint o0 = 64 * (pc / 2) + 16 * (pc % 2), o1 = o0 + 32;
#elif defined(SRC0_Q6_K)
    const uint o0 = 128 * (pc >> 2) + 32 * ((pc >> 1) & 1u) + 16 * (pc & 1u), o1 = o0 + 64;
#else
    const uint o0 = 32 * pc, o1 = o0 + 16;
#endif
    for (uint u = wv * 8 + pc; u < k / 32; u += 8 * SPLIT_S) {
        const uint y0 = (y_base + (u / 8) * 256 + o0) * 4, y1 = (y_base + (u / 8) * 256 + o1) * 4;
        uint   q[SPLIT_NW], h[SPLIT_NW], h0, h1, r, i;
        float  f0, f1, s0, s1, m0, m1;
        float4 ya[4], yc[4], za[SPLIT_NW], zc[SPLIT_NW];
#if defined(SPLIT_NC)
        float4 da[SPLIT_M][SPLIT_NW], dc[SPLIT_M][SPLIT_NW];
        [unroll] for (r = 0; r < SPLIT_M; r++) {
#if defined(FUSE_GLU)
            if (r == 0) { split_parts(src0_0, row_base[0], u, pc, q, h, h0, h1, f0, f1, s0, s1, m0, m1); }
            else        { split_parts(src0_1, row_base[1], u, pc, q, h, h0, h1, f0, f1, s0, s1, m0, m1); }
#else
            split_parts(src0, row_base[r], u, pc, q, h, h0, h1, f0, f1, s0, s1, m0, m1);
#endif
            const float4 p0 = SPLIT_P0 * s0, p1 = SPLIT_P0 * (s1 / 16.0f);
            [unroll] for (i = 0; i < SPLIT_NW; i++) {
#if defined(SRC0_Q8_0)
                da[r][i] = (float4) ((q[i] ^ SPLIT_X8) & (SPLIT_B * 0xFFu)) * p0 - m0;
                dc[r][i] = (float4) ((h[i] ^ SPLIT_X8) & (SPLIT_B * 0xFFu)) * p0 - m1;
#elif defined(SRC0_Q5_K) || defined(SRC0_Q6_K)
                da[r][i] = ((float4) (q[i] & (SPLIT_B * 0x0Fu)) + (float4) (h[i] & (SPLIT_B * h0)) * f0) * p0 - m0;
                dc[r][i] = ((float4) (q[i] & (SPLIT_B * 0xF0u)) + (float4) (h[i] & (SPLIT_B * h1)) * f1) * p1 - m1;
#else
                da[r][i] = (float4) (q[i] & (SPLIT_B * 0x0Fu)) * p0 - m0;
                dc[r][i] = (float4) (q[i] & (SPLIT_B * 0xF0u)) * p1 - m1;
#endif
            }
        }
        [unroll] for (uint c = 0; c < SPLIT_NC; c++) {
            [unroll] for (i = 0; i < 4; i++) {
                ya[i] = asfloat(src1.Load4(y0 + c * stride_11 * 4 + 16 * i));
                yc[i] = asfloat(src1.Load4(y1 + c * stride_11 * 4 + 16 * i));
            }
#if !defined(FUSE_GLU)
            split_place(row_base[0], u, ya, za);
            split_place(row_base[0], u, yc, zc);
#endif
            [unroll] for (r = 0; r < SPLIT_M; r++) {
#if defined(FUSE_GLU)
                split_place(row_base[r], u, ya, za);   // the two matrices may start at different places within 16 bytes
                split_place(row_base[r], u, yc, zc);
#endif
                [unroll] for (i = 0; i < SPLIT_NW; i++) { acc[c * SPLIT_M + r] += dot(da[r][i], za[i]) + dot(dc[r][i], zc[i]); }
            }
        }
#else
        float sy0 = 0.0f, sy1 = 0.0f;
        [unroll] for (i = 0; i < 4; i++) {
            ya[i] = asfloat(src1.Load4(y0 + 16 * i));
            yc[i] = asfloat(src1.Load4(y1 + 16 * i));
            sy0 += dot(ya[i], 1.0f);
            sy1 += dot(yc[i], 1.0f);
        }
#if !defined(FUSE_GLU)
        split_place(row_base[0], u, ya, za);
        split_place(row_base[0], u, yc, zc);
#endif
        [unroll] for (r = 0; r < SPLIT_M; r++) {
#if defined(FUSE_GLU)
            split_place(row_base[r], u, ya, za);
            split_place(row_base[r], u, yc, zc);
            if (r == 0) { split_parts(src0_0, row_base[0], u, pc, q, h, h0, h1, f0, f1, s0, s1, m0, m1); }
            else        { split_parts(src0_1, row_base[1], u, pc, q, h, h0, h1, f0, f1, s0, s1, m0, m1); }
#else
            split_parts(src0, row_base[r], u, pc, q, h, h0, h1, f0, f1, s0, s1, m0, m1);
#endif
            float4 t0 = 0.0f, t1 = 0.0f;
            [unroll] for (i = 0; i < SPLIT_NW; i++) {
#if defined(SRC0_Q8_0)
                t0 += (float4) ((q[i] ^ SPLIT_X8) & (SPLIT_B * 0xFFu)) * za[i];
                t1 += (float4) ((h[i] ^ SPLIT_X8) & (SPLIT_B * 0xFFu)) * zc[i];
#else
                t0 += (float4) (q[i] & (SPLIT_B * 0x0Fu)) * za[i];
                t1 += (float4) (q[i] & (SPLIT_B * 0xF0u)) * zc[i];
#endif
            }
#if defined(SRC0_Q8_0)
            t1 *= 16.0f;   // whole bytes: takes back the 1 / 16 of the high nibbles below
#endif
#if defined(SRC0_Q5_K) || defined(SRC0_Q6_K)
            float4 e0 = 0.0f, e1 = 0.0f;
            [unroll] for (i = 0; i < SPLIT_NW; i++) {
                e0 += (float4) (h[i] & (SPLIT_B * h0)) * za[i];
                e1 += (float4) (h[i] & (SPLIT_B * h1)) * zc[i];
            }
            t0 += e0 * f0;
            t1 += e1 * f1;
#endif
            acc[r] += s0 * dot(t0, SPLIT_P0) + (s1 / 16.0f) * dot(t1, SPLIT_P0) - m0 * sy0 - m1 * sy1;
        }
#endif
    }
}
#undef split_dot
#define split_dot split_dot_v2
#endif
#endif

[numthreads(WG_SIZE, 1, 1)]
void main(uint3 gtid : SV_GroupThreadID, uint3 gid : SV_GroupID) {
    const uint tid       = gtid.x;
#if defined(IQ_GS)
    iq_gs_load(tid, WG_SIZE);   // exp838: lookup tables into groupshared (see dequant_row.hlsli)
    GroupMemoryBarrierWithGroupSync();
#endif
    const uint lane      = tid % TPR;
    const uint wg_linear = gid.y * nwg_x + gid.x;

    // which matrix does this workgroup belong to (uniform per workgroup)
    uint mat = 0, wg_local = wg_linear;
#if N_MATS >= 2
    if (wg_linear >= wg_start_1) { mat = 1; wg_local = wg_linear - wg_start_1; }
#endif
#if N_MATS >= 3
    if (wg_linear >= wg_start_2) { mat = 2; wg_local = wg_linear - wg_start_2; }
#endif
    uint mrows, o_src0, o_dst, s01, s02, s03, add_flag, o_add, add_ne1, add_ne2, add_ne3, add_s1, add_s2, add_s3;
    SELECT_MAT(0);
#if N_MATS >= 2
    if (mat == 1) SELECT_MAT(1);
#endif
#if N_MATS >= 3
    if (mat == 2) SELECT_MAT(2);
#endif

    const uint row_groups = (mrows + ROW_SPAN - 1) / ROW_SPAN;
#if defined(SPLIT_S)
    const uint row        = (wg_local % row_groups) * ROW_SPAN + (tid % 128) / 8;   // the next rows of this thread: + 16 each
#else
    const uint row        = (wg_local % row_groups) * ROW_SPAN + tid / TPR;
#endif
#if defined(MMID)
    // one (id slot, token) pair per group of row groups; the id picks the expert matrix
    // the 2D fold rounds the group count up; the extra groups have no token. Keep them in range and drop
    // only their store - returning early before the groupshared barriers below gives wrong results here.
    // N_MATS is 1 for MMID, so wg_start_1 is free and carries ids->ne[1].
    const uint pair_raw  = wg_local / row_groups;
    const bool in_range  = pair_raw < n_used * wg_start_1;
    const uint pair      = in_range ? pair_raw : 0;
    const uint id_slot   = pair % n_used;
    const uint token     = pair / n_used;
    const int  expert_i  = (int) ids.Load((offset_ids + token * ids_s1 + id_slot) * 4);
    const bool skipped   = expert_i < 0;   // an id of -1 skips the slot: its dst row is zero (upstream #26631)
    const uint expert    = skipped ? 0u : (uint) expert_i;
    const uint ncols     = 1;
    const uint src0_base = o_src0 + expert * s02 + row * s01;
    uint src1_base[MAX_COLS];
    [unroll] for (uint c = 0; c < MAX_COLS; c++) {
        src1_base[c] = offset_src1 + token * stride_12 + (id_slot % b_ne1) * stride_11;
    }
#else
    const uint batch      = wg_local / row_groups;
    const uint batches2   = bs02 * broadcast2;
    if (batch >= batches2 * bs03 * broadcast3) {
        return;
    }
    const uint dst2_idx  = batch % batches2;
    const uint dst3_idx  = batch / batches2;
    const uint src02_idx = dst2_idx / broadcast2;
    const uint src03_idx = dst3_idx / broadcast3;

#if defined(NCOLS)
    const uint ncols     = NCOLS;   // exp872: one dispatch for NCOLS columns, weights decoded once
#elif defined(ONE_COL) && !defined(MULTI_COL)
    const uint ncols     = 1;
#else
    const uint ncols     = min(MAX_COLS, n - col0);
#endif
    const uint src0_base = o_src0 + src03_idx * s03 + src02_idx * s02 + row * s01;
    uint src1_base[MAX_COLS];
    [unroll] for (uint c = 0; c < MAX_COLS; c++) {
        src1_base[c] = offset_src1 + dst3_idx * stride_13 + dst2_idx * stride_12 + (col0 + c) * stride_11;
    }
#endif
#if defined(SPLIT_S)
    const uint wv = tid / 128, pc = tid % 8;
    uint  row_base[SPLIT_M], r, o;
    float acc[SPLIT_NE];
    [unroll] for (r = 0; r < SPLIT_NE; r++) { acc[r] = 0.0f; }
    [unroll] for (r = 0; r < SPLIT_M; r++) {
        row_base[r] = src0_base + (min(row + 16 * r, mrows - 1) - row) * s01;   // rows past the end repeat the last one and are not stored
    }
#if defined(FUSE_GLU)
    row_base[0] = offset_src0_0 + min(row, mrows - 1) * stride_01_0;
    row_base[1] = offset_src0_1 + min(row, mrows - 1) * stride_01_1;
#endif
    if (mat == 0) {
        split_dot(src0_0, row_base, wv, pc, src1_base[0], acc);
    }
#if N_MATS >= 2
    else if (mat == 1) {
        split_dot(src0_1, row_base, wv, pc, src1_base[0], acc);
    }
#endif
#if N_MATS >= 3
    else {
        split_dot(src0_2, row_base, wv, pc, src1_base[0], acc);
    }
#endif
    // sum of the 8 threads of a row, then of the SPLIT_S groups
    [unroll] for (r = 0; r < SPLIT_NE; r++) { split_part[r * WG_SIZE + tid] = acc[r]; }
    GroupMemoryBarrierWithGroupSync();
    [unroll] for (o = 4; o > 0; o /= 2) {
        if (pc < o) {
            [unroll] for (r = 0; r < SPLIT_NE; r++) { split_part[r * WG_SIZE + tid] += split_part[r * WG_SIZE + tid + o]; }
        }
        GroupMemoryBarrierWithGroupSync();
    }
#if SPLIT_S > 1
    [unroll] for (o = SPLIT_S / 2; o > 0; o /= 2) {
        if (pc == 0 && wv < o) {
            [unroll] for (r = 0; r < SPLIT_NE; r++) { split_part[r * WG_SIZE + tid] += split_part[r * WG_SIZE + tid + 128 * o]; }
        }
        GroupMemoryBarrierWithGroupSync();
    }
#endif
#if defined(MMID)
    // exp1575: one expert product, rows as in the plain split kernel below
    if (tid < 128 && pc == 0 && in_range) {
        [unroll] for (r = 0; r < SPLIT_M; r++) {
            if (row + 16 * r < mrows) { STORE_F32(dst_0, o_dst + token * dst_s2 + id_slot * dst_s1 + row + 16 * r, skipped ? 0.0f : split_part[r * WG_SIZE + tid]); }
        }
    }
#else
    if (tid < 128 && pc == 0) {
        const uint dst_base = o_dst + dst3_idx * (mrows * n * batches2) + dst2_idx * (mrows * n) + col0 * mrows;
#if defined(FUSE_GLU)
        [unroll] for (uint co = 0; co < SPLIT_NE / 2 && row < mrows; co++) {   // exp1624: one round per column
            const float g = split_part[2 * co * WG_SIZE + tid], up = split_part[(2 * co + 1) * WG_SIZE + tid];
#if FUSE_GLU == 2
            const float val = 0.79788456080286535587989211986876f * g * (1.0f + 0.044715f * g * g);   // GEGLU, as in glu.hlsl
            STORE_F32(dst_0, dst_base + co * mrows + row, 0.5f * g * (2.0f - 2.0f / (exp(2.0f * val) + 1.0f)) * up);
#else
            STORE_F32(dst_0, dst_base + co * mrows + row, g / (1.0f + exp(-g)) * up);
#endif
        }
#else
        [unroll] for (r = 0; r < SPLIT_NE; r++) {
            const uint rw = row + 16 * (r % SPLIT_M), co = r / SPLIT_M;   // co = 0 with one column
            if (rw < mrows) {
                float v = split_part[r * WG_SIZE + tid];
#if defined(FUSE_ADD)
                if (add_flag != 0) {
                    const uint add_idx = o_add + rw + ((col0 + co) % add_ne1) * add_s1 + (dst2_idx % add_ne2) * add_s2 + (dst3_idx % add_ne3) * add_s3;
                    if (mat == 0) { v += LOAD_F32(add_0, add_idx); }
#if N_MATS >= 2
                    else if (mat == 1) { v += LOAD_F32(add_1, add_idx); }
#endif
#if N_MATS >= 3
                    else { v += LOAD_F32(add_2, add_idx); }
#endif
                }
#endif
                if (mat == 0) { STORE_F32(dst_0, dst_base + co * mrows + rw, v); }
#if N_MATS >= 2
                else if (mat == 1) { STORE_F32(dst_1, dst_base + co * mrows + rw, v); }
#endif
#if N_MATS >= 3
                else { STORE_F32(dst_2, dst_base + co * mrows + rw, v); }
#endif
            }
        }
#endif   // FUSE_GLU
    }
#if defined(FUSE_NORM)
    AllMemoryBarrierWithGroupSync();   // the rows of this group are visible to every group before it is counted
    if (tid == 0) {
        uint before;
        tickets.InterlockedAdd(m_1 * 4, 1, before);
        split_last = before + 1 == row_groups ? 1u : 0u;
        if (before + 1 == row_groups) { tickets.Store(m_1 * 4, 0); }
    }
    GroupMemoryBarrierWithGroupSync();
    const bool last = split_last != 0;
    uint  i, c;
#define NORM_COLS (SPLIT_NE / SPLIT_M)   // exp1624: every column has its own sum, in split_part[c * WG_SIZE ...]
    [unroll] for (c = 0; c < NORM_COLS; c++) {
        float sq = 0.0f;
        if (last) {
            for (i = tid; i < mrows; i += WG_SIZE) { const float v = LOAD_F32(dst_0, o_dst + c * mrows + i); sq += v * v; }
        }
        split_part[c * WG_SIZE + tid] = sq;
    }
    GroupMemoryBarrierWithGroupSync();
    if (last && tid < 16) {
        [unroll] for (c = 0; c < NORM_COLS; c++) {
            float sq = split_part[c * WG_SIZE + tid];
            for (i = tid + 16; i < WG_SIZE; i += 16) { sq += split_part[c * WG_SIZE + i]; }
            split_part[c * WG_SIZE + tid] = sq;
        }
    }
    GroupMemoryBarrierWithGroupSync();
    if (last) {
        [unroll] for (c = 0; c < NORM_COLS; c++) {
            float sq = 0.0f;
            for (i = 0; i < 16; i++) { sq += split_part[c * WG_SIZE + i]; }
            const float scale = 1.0f / sqrt(sq / (float) mrows + asfloat(stride_01_1));
            for (i = tid; i < mrows; i += WG_SIZE) { STORE_F32(norm_out, offset_dst_1 + c * mrows + i, LOAD_F32(dst_0, o_dst + c * mrows + i) * scale * LOAD_F32(norm_w, offset_src0_1 + i)); }
        }
    }
#endif
#endif   // MMID
}
#else   // SPLIT_S: the kernel above ends here
#if MAX_COLS > 4
    float acc[MAX_COLS];
    [unroll] for (uint c6 = 0; c6 < MAX_COLS; c6++) {
        acc[c6] = 0.0f;
    }
#else
    float acc[MAX_COLS] = { 0, 0, 0, 0 };
#endif
#if defined(RPT2)
    float acc2[MAX_COLS] = { 0, 0, 0, 0 };
    const uint row2       = row + ROWS;
    const uint src0_base2 = src0_base + ROWS * s01;
#endif

    if (row < mrows) {
        if (mat == 0) {
            dot_row(src0_0, src0_base, lane, ncols, src1_base, acc);
        }
#if N_MATS >= 2
        else if (mat == 1) {
            dot_row(src0_1, src0_base, lane, ncols, src1_base, acc);
        }
#endif
#if N_MATS >= 3
        else {
            dot_row(src0_2, src0_base, lane, ncols, src1_base, acc);
        }
#endif
    }
#if defined(RPT2)
    if (row2 < mrows) {
        if (mat == 0) {
            dot_row(src0_0, src0_base2, lane, ncols, src1_base, acc2);
        }
#if N_MATS >= 2
        else if (mat == 1) {
            dot_row(src0_1, src0_base2, lane, ncols, src1_base, acc2);
        }
#endif
#if N_MATS >= 3
        else {
            dot_row(src0_2, src0_base2, lane, ncols, src1_base, acc2);
        }
#endif
    }
#endif

#if TPR > 1
    // tree reduction inside each TPR block
    [unroll] for (uint c2 = 0; c2 < MAX_COLS; c2++) {
        partial[c2][tid] = acc[c2];
    }
#if defined(RPT2)
    partial2[tid] = acc2[0];
#endif
    GroupMemoryBarrierWithGroupSync();
    for (uint off = TPR / 2; off > 0; off /= 2) {
        if (lane < off) {
            [unroll] for (uint c3 = 0; c3 < MAX_COLS; c3++) {
                partial[c3][tid] += partial[c3][tid + off];
            }
#if defined(RPT2)
            partial2[tid] += partial2[tid + off];
#endif
        }
        GroupMemoryBarrierWithGroupSync();
    }
#if MAX_COLS > 4
    float row_result[MAX_COLS];
    [unroll] for (uint c7 = 0; c7 < MAX_COLS; c7++) {
        row_result[c7] = partial[c7][tid];
    }
#else
    const float4 row_result = float4(partial[0][tid], partial[1][tid], partial[2][tid], partial[3][tid]);
#endif
#if defined(RPT2)
    const float  row_result2 = partial2[tid];
#endif
#else
    // one thread per row: no shared memory and no barriers
#if MAX_COLS > 4
    float row_result[MAX_COLS];
    [unroll] for (uint c8 = 0; c8 < MAX_COLS; c8++) {
        row_result[c8] = acc[c8];
    }
#else
    const float4 row_result = float4(acc[0], acc[1], acc[2], acc[3]);
#endif
#if defined(RPT2)
    const float  row_result2 = acc2[0];
#endif
#endif
#if defined(MMID)
    if (lane == 0 && row < mrows && in_range) {
        STORE_F32(dst_0, o_dst + token * dst_s2 + id_slot * dst_s1 + row, skipped ? 0.0f : row_result[0]);
    }
    return;
}
#else
    if (lane == 0 && row < mrows) {
        const uint dst_base = o_dst + dst3_idx * (mrows * n * batches2) + dst2_idx * (mrows * n);
        for (uint c4 = 0; c4 < ncols; c4++) {
            float v = row_result[c4];
#if defined(FUSE_ADD)
            if (add_flag != 0) {
                const uint add_idx = o_add + row + ((col0 + c4) % add_ne1) * add_s1 + (dst2_idx % add_ne2) * add_s2 +
                                     (dst3_idx % add_ne3) * add_s3;
                if (mat == 0) {
                    v += LOAD_F32(add_0, add_idx);
                }
#if N_MATS >= 2
                else if (mat == 1) {
                    v += LOAD_F32(add_1, add_idx);
                }
#endif
#if N_MATS >= 3
                else {
                    v += LOAD_F32(add_2, add_idx);
                }
#endif
            }
#endif
            const uint dst_idx = dst_base + (col0 + c4) * mrows + row;
            if (mat == 0) {
                STORE_F32(dst_0, dst_idx, v);
            }
#if N_MATS >= 2
            else if (mat == 1) {
                STORE_F32(dst_1, dst_idx, v);
            }
#endif
#if N_MATS >= 3
            else {
                STORE_F32(dst_2, dst_idx, v);
            }
#endif
        }
    }
#if defined(RPT2)
    if (lane == 0 && row2 < mrows) {
        const uint dst_idx2 = o_dst + dst3_idx * (mrows * n * batches2) + dst2_idx * (mrows * n) + col0 * mrows + row2;
        if (mat == 0) {
            STORE_F32(dst_0, dst_idx2, row_result2);
        }
#if N_MATS >= 2
        else if (mat == 1) {
            STORE_F32(dst_1, dst_idx2, row_result2);
        }
#endif
#if N_MATS >= 3
        else {
            STORE_F32(dst_2, dst_idx2, row_result2);
        }
#endif
    }
#endif
}
#endif
#endif   // SPLIT_S
