#include "common.hlsli"

// exp1576: Q6_K output layer for one token in two stages (idea: glimmer_bitplane_head.cuh of Strata, own code).
// STAGE 0: every row with the top 2 of the 6 bits only (82 of 210 bytes per block, middle value for the 4 bits left out).
// STAGE 1: largest value, sum and sum of squares of each piece of 2048 rows. STAGE 2: lists of the rows close to the largest value, for three
// margins (margin, margin / 2, margin / 4 times the spread of all values). STAGE 3: the rows of the widest list that fits CAP, computed exactly.
// The other rows keep the value of stage 0. scratch, in uints: 3 counters, pieces from 4 on (3 each), lists from LIST on.
#define CAP 4096
#define LIST 1024
#define PIECE 2048

RWByteAddressBuffer src0    : register(u0);
RWByteAddressBuffer src1    : register(u1);
RWByteAddressBuffer dst     : register(u2);
RWByteAddressBuffer scratch : register(u3);

cbuffer Params : register(b0) {
    uint  offset_src0;   // blocks
    uint  offset_src1;
    uint  offset_dst;
    uint  rows;
    uint  k;
    uint  s01;           // blocks per row
    float margin;
    uint  nwg_x;
};

#if STAGE == 0 || STAGE == 3
static const float4 P0 = float4(1.0f, 1.0f / 256.0f, 1.0f / 65536.0f, 1.0f / 16777216.0f);
// masked, not shifted (see SPLIT_S in mul_mat_vec.hlsl): the same bits of 16 bytes times 16 values
float bits_dot(uint4 q, uint mask, float4 y[16], uint o) {
    const uint4 m = uint4(1u, 0x100u, 0x10000u, 0x1000000u) * mask;
    return dot((float4) (q.xxxx & m) * y[o] + (float4) (q.yyyy & m) * y[o + 1] + (float4) (q.zzzz & m) * y[o + 2] + (float4) (q.wwww & m) * y[o + 3], P0);
}
// 16 bytes from an address that is a multiple of 2
uint4 load16(uint a) {
    const uint4 q = src0.Load4(a & ~3u);
    if ((a & 2u) == 0) { return q; }
    return (q >> 16) | (uint4(q.yzw, src0.Load((a & ~3u) + 16)) << 16);
}
// 64 weights of a block: half hf, 16 of the 32 columns (h16), all four parts. y = the 64 values, sy = the sum of each 16
float piece_dot(uint base, uint hf, uint h16, float4 y[16], float sy[4]) {
    const uint4 h = load16(base + 128 + 32 * hf + 16 * h16);
    uint s0, s1, dbits, p;
    LOAD_U32_UNALIGNED(src0, base + 192 + 8 * hf, s0);
    LOAD_U32_UNALIGNED(src0, base + 196 + 8 * hf, s1);
    LOAD_U16_UNALIGNED(src0, base + 208, dbits);
#if STAGE == 3
    const uint4 q0 = load16(base + 64 * hf + 16 * h16), q1 = load16(base + 64 * hf + 32 + 16 * h16);
#endif
    float sum = 0.0f;
    [unroll] for (p = 0; p < 4; p++) {
        const float sc = (float) sbyte_of(p < 2 ? s0 : s1, 2 * (p & 1u) + h16);
        const float hi = bits_dot(h, 3u << (2 * p), y, 4 * p) * (16.0f / (float) (1u << (2 * p)));
#if STAGE == 3
        const float lo = p < 2 ? bits_dot((p & 1u) ? q1 : q0, 0x0Fu, y, 4 * p) : bits_dot((p & 1u) ? q1 : q0, 0xF0u, y, 4 * p) / 16.0f;
        sum += sc * (hi + lo - 32.0f * sy[p]);
#else
        sum += sc * (hi - 24.5f * sy[p]);
#endif
    }
    return f16tof32(dbits) * sum;
}
#if STAGE == 0
#define WAVES 2      // groups of 128 threads that share a row
#define RPT 2        // rows per thread
#else
#define WAVES 1
#define RPT 1
#endif
groupshared float part[RPT * WG_SIZE];

[numthreads(WG_SIZE, 1, 1)]
void main(uint tid : SV_GroupIndex, uint3 gid : SV_GroupID) {
    const uint g = gid.y * nwg_x + gid.x, wv = tid / 128, pc = tid % 8, hf = (pc >> 1) & 1u, h16 = pc & 1u, first = g * 16 * RPT + (tid % 128) / 8;
    uint row[RPT], r, j, p;
#if STAGE == 0
    const bool used = true;
    [unroll] for (r = 0; r < RPT; r++) { row[r] = min(first + 16 * r, rows - 1); }
#else
    const uint3 n = scratch.Load3(0);
    const uint  l = n.x <= CAP ? 0 : n.y <= CAP ? 1 : 2;
    const bool  used = first < min(n[l], CAP);
    row[0] = used ? scratch.Load((LIST + l * CAP + first) * 4) : 0;
#endif
    float acc[RPT];
    [unroll] for (r = 0; r < RPT; r++) { acc[r] = 0.0f; }
    for (uint blk = wv * 2 + (pc >> 2); used && blk < k / 256; blk += 2 * WAVES) {
        float4 y[16];
        float  sy[4];
        [unroll] for (p = 0; p < 4; p++) {
            sy[p] = 0.0f;
            [unroll] for (j = 0; j < 4; j++) {
                y[4 * p + j] = asfloat(src1.Load4((offset_src1 + blk * 256 + 128 * hf + 32 * p + 16 * h16 + 4 * j) * 4));
                sy[p] += dot(y[4 * p + j], 1.0f);
            }
        }
        [unroll] for (r = 0; r < RPT; r++) {
            acc[r] += piece_dot((offset_src0 + row[r] * s01 + blk) * 210, hf, h16, y, sy);
        }
    }
    [unroll] for (r = 0; r < RPT; r++) { part[r * WG_SIZE + tid] = acc[r]; }
    GroupMemoryBarrierWithGroupSync();
    [unroll] for (uint o = 4; o > 0; o /= 2) {
        if (pc < o) { [unroll] for (r = 0; r < RPT; r++) { part[r * WG_SIZE + tid] += part[r * WG_SIZE + tid + o]; } }
        GroupMemoryBarrierWithGroupSync();
    }
    if (tid < 128 && pc == 0) {
#if STAGE == 0
        [unroll] for (r = 0; r < RPT; r++) {
            if (first + 16 * r < rows) { STORE_F32(dst, offset_dst + first + 16 * r, part[r * WG_SIZE + tid] + part[r * WG_SIZE + tid + 128]); }
        }
#else
        if (used) { STORE_F32(dst, offset_dst + row[0], part[tid]); }
#endif
    }
}
#else   // STAGE 1, 2
groupshared float3 part[WG_SIZE];   // largest, sum, sum of squares
float3 join(float3 a, float3 b) { return float3(max(a.x, b.x), a.yz + b.yz); }

[numthreads(WG_SIZE, 1, 1)]
void main(uint tid : SV_GroupIndex, uint3 gid : SV_GroupID) {
    const uint g = gid.y * nwg_x + gid.x, end = min((g + 1) * PIECE, rows);
    float3 v = float3(-3.4e38f, 0.0f, 0.0f);
    uint i, l;
#if STAGE == 1
    for (i = g * PIECE + tid; i < end; i += WG_SIZE) { const float x = LOAD_F32(dst, offset_dst + i); v = join(v, float3(x, x, x * x)); }
#else
    if (tid < (rows + PIECE - 1) / PIECE) { v = asfloat(scratch.Load3((4 + 3 * tid) * 4)); }
#endif
    part[tid] = v;
    GroupMemoryBarrierWithGroupSync();
    [unroll] for (uint o = WG_SIZE / 2; o > 0; o /= 2) {
        if (tid < o) { part[tid] = join(part[tid], part[tid + o]); }
        GroupMemoryBarrierWithGroupSync();
    }
#if STAGE == 1
    if (tid == 0) {
        scratch.Store3((4 + 3 * g) * 4, asuint(part[0]));
        if (g == 0) { scratch.Store3(0, uint3(0, 0, 0)); }
    }
#else
    const float3 a = part[0];
    const float  mean = a.y / (float) rows, w = margin * sqrt(max(a.z / (float) rows - mean * mean, 0.0f));
    for (i = g * PIECE + tid; i < end; i += WG_SIZE) {
        const float x = LOAD_F32(dst, offset_dst + i);
        [unroll] for (l = 0; l < 3; l++) {
            if (x >= a.x - w / (float) (1u << l)) {
                uint at;
                scratch.InterlockedAdd(l * 4, 1, at);
                if (at < CAP) { scratch.Store((LIST + l * CAP + at) * 4, i); }
            }
        }
    }
#endif
}
#endif
