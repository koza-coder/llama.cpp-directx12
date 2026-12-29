#include "common.hlsli"

// SSM_CONV (f32): dst[i1, i2, i3] = sum_i0 src0[i2 + i0, i1, i3] * src1[i0, i1]
// src0 {d_conv - 1 + n_t, d_inner, n_s}, src1 {d_conv, d_inner}, dst {d_inner, n_t, n_s}; one thread per dst element
// FUSE_SILU: dst = silu(sum) (fused SSM_CONV + SILU)

RWByteAddressBuffer src0 : register(u0);
RWByteAddressBuffer src1 : register(u1);
RWByteAddressBuffer dst  : register(u2);

#if defined(STATE_IO)
// exp1595: one new word: the N_OLD old values of a channel come from src0 (IN_PLACE: from new_state), the new one from x;
// the last N_OLD values go to new_state. dst[ch] = conv(old values, x), one thread per channel
RWByteAddressBuffer new_state : register(u3);
RWByteAddressBuffer x_buf     : register(u4);
#if defined(IN_PLACE)
#define OLD_STATE new_state
#else
#define OLD_STATE src0
#endif

cbuffer Params : register(b0) {
    uint offset_src0;
    uint offset_src1;
    uint offset_dst;
    uint offset_new;
    uint offset_x;

    uint stride_src11;
    uint stride_dst0;
    uint stride_x1;
    uint ne;

    uint nwg_x;
};

[numthreads(WG_SIZE, 1, 1)]
void main(uint3 gid : SV_DispatchThreadID) {
    const uint ch = flat_index(gid, nwg_x);
    if (ch >= ne) {
        return;
    }
#if defined(IN_PLACE)
    const uint s_base = offset_new + ch * N_OLD;
#else
    const uint s_base = offset_src0 + ch * N_OLD;
#endif
    const uint c_base = offset_src1 + ch * stride_src11;
    float v[N_OLD + 1];
    [unroll] for (uint i0 = 0; i0 < N_OLD; i0++) {
        v[i0] = LOAD_F32(OLD_STATE, s_base + i0);
    }
    v[N_OLD] = LOAD_F32(x_buf, offset_x + ch * stride_x1);
    float sum = 0.0f;
    [unroll] for (uint i1 = 0; i1 <= N_OLD; i1++) {
        sum += v[i1] * LOAD_F32(src1, c_base + i1);
    }
    [unroll] for (uint i2 = 0; i2 < N_OLD; i2++) {
        STORE_F32(new_state, offset_new + ch * N_OLD + i2, v[i2 + 1]);
    }
#if defined(FUSE_SILU)
    sum = sum / (1.0f + exp(-sum));
#endif
    STORE_F32(dst, offset_dst + ch * stride_dst0, sum);
}
#else

cbuffer Params : register(b0) {
    uint offset_src0;
    uint offset_src1;
    uint offset_dst;

    uint stride_src01;   // = src0->ne[0]
    uint stride_src02;
    uint stride_src11;
    uint stride_dst0;
    uint stride_dst1;
    uint stride_dst2;

    uint nc;             // d_conv
    uint nr;             // d_inner
    uint n_t;
    uint ne;             // nr * n_t * n_s

    uint nwg_x;
};

[numthreads(WG_SIZE, 1, 1)]
void main(uint3 gid : SV_DispatchThreadID) {
    uint i = flat_index(gid, nwg_x);
    if (i >= ne) {
        return;
    }
    const uint i3 = i / (nr * n_t);
    i = i % (nr * n_t);
    const uint i2 = i / nr;
    const uint i1 = i % nr;

    const uint s_base = offset_src0 + i3 * stride_src02 + i1 * stride_src01 + i2;
    const uint c_base = offset_src1 + i1 * stride_src11;
    float sum = 0.0f;
    for (uint i0 = 0; i0 < nc; i0++) {
        sum += LOAD_F32(src0, s_base + i0) * LOAD_F32(src1, c_base + i0);
    }
#if defined(FUSE_SILU)
    sum = sum / (1.0f + exp(-sum));
#endif
    STORE_F32(dst, offset_dst + i3 * stride_dst2 + i2 * stride_dst1 + i1 * stride_dst0, sum);
}
#endif
