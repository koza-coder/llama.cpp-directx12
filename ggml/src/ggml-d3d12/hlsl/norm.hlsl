#include "common.hlsli"

// NORM (layer norm without weights), one workgroup per row, f32 only:
// dst = (src - mean) / sqrt(mean((src - mean)^2) + eps)
// exp1567: FUSE_MUL: times wgt, FUSE_ADD: plus bias (a layer norm in one dispatch), both broadcast over dims 1..3

RWByteAddressBuffer src : register(u0);
RWByteAddressBuffer dst : register(u1);
#if defined(FUSE_MUL)
RWByteAddressBuffer wgt  : register(u2);
RWByteAddressBuffer bias : register(u3);
#endif

cbuffer Params : register(b0) {
    uint offset_src;
    uint offset_dst;
    uint stride_src0;

    uint stride_src1;
    uint stride_src2;
    uint stride_src3;

    uint stride_dst1;
    uint stride_dst2;
    uint stride_dst3;

    uint ne0;
    uint ne1;
    uint ne2;
    uint n_rows;

    float eps;

#if defined(FUSE_MUL)
    uint offset_w, w_ne1, w_ne2, w_ne3, w_s1, w_s2, w_s3;
    uint offset_b, b_ne1, b_ne2, b_ne3, b_s1, b_s2, b_s3;
#endif
    uint nwg_x;
};

groupshared float scratch[WG_SIZE];

[numthreads(WG_SIZE, 1, 1)]
void main(uint3 gtid : SV_GroupThreadID, uint3 gid : SV_GroupID) {
    uint i = gid.y * nwg_x + gid.x;
    if (i >= n_rows) {
        return;
    }
    const uint i3 = i / (ne2 * ne1);
    i = i % (ne2 * ne1);
    const uint i2 = i / ne1;
    const uint i1 = i % ne1;
    const uint src_row = offset_src + i3 * stride_src3 + i2 * stride_src2 + i1 * stride_src1;
    const uint dst_row = offset_dst + i3 * stride_dst3 + i2 * stride_dst2 + i1 * stride_dst1;

    // pass 1: sum
    float sum = 0;
    for (uint col = gtid.x; col < ne0; col += WG_SIZE) {
        sum += LOAD_F32(src, src_row + col * stride_src0);
    }
    scratch[gtid.x] = sum;
    GroupMemoryBarrierWithGroupSync();
    for (uint off = WG_SIZE / 2; off > 0; off /= 2) {
        if (gtid.x < off) {
            scratch[gtid.x] += scratch[gtid.x + off];
        }
        GroupMemoryBarrierWithGroupSync();
    }
    const float mean = scratch[0] / (float) ne0;
    GroupMemoryBarrierWithGroupSync();   // every thread has to read the sum before thread 0 stores its part of the variance there

    // pass 2: variance around the mean
    float var = 0;
    for (uint c2 = gtid.x; c2 < ne0; c2 += WG_SIZE) {
        const float v = LOAD_F32(src, src_row + c2 * stride_src0) - mean;
        var += v * v;
    }
    scratch[gtid.x] = var;
    GroupMemoryBarrierWithGroupSync();
    for (uint off2 = WG_SIZE / 2; off2 > 0; off2 /= 2) {
        if (gtid.x < off2) {
            scratch[gtid.x] += scratch[gtid.x + off2];
        }
        GroupMemoryBarrierWithGroupSync();
    }
    const float scale = 1.0f / sqrt(scratch[0] / (float) ne0 + eps);

#if defined(FUSE_MUL)
    const uint w_row = offset_w + (i3 % w_ne3) * w_s3 + (i2 % w_ne2) * w_s2 + (i1 % w_ne1) * w_s1;
    const uint b_row = offset_b + (i3 % b_ne3) * b_s3 + (i2 % b_ne2) * b_s2 + (i1 % b_ne1) * b_s1;
#endif
    for (uint c = gtid.x; c < ne0; c += WG_SIZE) {
        float v = (LOAD_F32(src, src_row + c * stride_src0) - mean) * scale;
#if defined(FUSE_MUL)
        v *= LOAD_F32(wgt, w_row + c);
#endif
#if defined(FUSE_ADD)
        v += LOAD_F32(bias, b_row + c);
#endif
        STORE_F32(dst, dst_row + c, v);
    }
}
