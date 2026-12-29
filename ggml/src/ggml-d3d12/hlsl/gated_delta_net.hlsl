#include "common.hlsli"

// GATED_DELTA_NET (f32), following the CPU reference. Every state row j of every (sequence, head) evolves on its
// own, so there is one thread per row: for each token t in t0..t1-1
//   row *= exp(g)  (scalar g, or per element for KDA)
//   delta = (v[j] - dot(row, k)) * beta;  row += delta * k;  out[t, j] = dot(row, q) * scale
// dst holds the attention output [S_v * H * n_tokens * n_seqs] followed by K state snapshots
// [S_v * S_v * H * n_seqs each]. With K == 1 a dispatch may cover a token range: the state continues from the
// dst state area when t0 > 0. defines: S_V (multiple of 4), KDA
// The states go to st (slot s at offset_st + s * st_slot_stride): the dst state area, or the recurrent cache
// when the CPY that follows is fused (STATE_OUT: st is bound to the cache view; otherwise st is dst)

RWByteAddressBuffer q_buf : register(u0);
RWByteAddressBuffer k_buf : register(u1);
RWByteAddressBuffer v_buf : register(u2);
RWByteAddressBuffer g_buf : register(u3);
RWByteAddressBuffer b_buf : register(u4);
RWByteAddressBuffer s_buf : register(u5);
RWByteAddressBuffer dst   : register(u6);
#if defined(STATE_OUT)
RWByteAddressBuffer st    : register(u7);
#else
#define st dst
#endif
// RAW_IN (LANES only, exp1574): q and k are not normalised yet (q *= post_q / sqrt(mean(q^2) + eps_q), k alike), g_buf holds alpha
// (g = softplus(alpha) * a[head]) and b_buf the value before the sigmoid
#if defined(RAW_IN)
#if defined(STATE_OUT)
RWByteAddressBuffer a_buf : register(u8);
#else
RWByteAddressBuffer a_buf : register(u7);
#endif
#if defined(DECAY_BIAS)   // exp1595: g = softplus(alpha + dt[head]) * a[head]
#if defined(STATE_OUT)
RWByteAddressBuffer dt_buf : register(u9);
#else
RWByteAddressBuffer dt_buf : register(u8);
#endif
#endif
float softplus(float x) {   // same formula as act_mul.hlsl
    if (x > 20.0f) {
        return x;
    }
    const float e  = exp(x);
    const float y  = e / (2.0f + e);
    const float y2 = y * y;
    float p = 1.0f / 13.0f;
    p = p * y2 + 1.0f / 11.0f;
    p = p * y2 + 1.0f / 9.0f;
    p = p * y2 + 1.0f / 7.0f;
    p = p * y2 + 1.0f / 5.0f;
    p = p * y2 + 1.0f / 3.0f;
    p = p * y2 + 1.0f;
    const float r = e <= 1.0f ? 2.0f * y * p : log(1.0f + e);
    return e < 2.5e-38f ? e : r;
}
#endif

// REPLAY (exp1622): the first n_rep[seq] of n_pend pending words (pk, pv, pgb: gates, then betas) run before the new ones, without an
// output; with keep the state output is the state after them. At most 12 buffers, so not together with RAW_IN
#if defined(REPLAY)
#if defined(STATE_OUT)
#define REP_U0 u8
#define REP_U1 u9
#define REP_U2 u10
#define REP_U3 u11
#else
#define REP_U0 u7
#define REP_U1 u8
#define REP_U2 u9
#define REP_U3 u10
#endif
RWByteAddressBuffer pk_buf   : register(REP_U0);
RWByteAddressBuffer pv_buf   : register(REP_U1);
RWByteAddressBuffer pgb_buf  : register(REP_U2);
RWByteAddressBuffer nrep_buf : register(REP_U3);
#endif

cbuffer Params : register(b0) {
    uint offset_q;
    uint offset_k;
    uint offset_v;
    uint offset_g;
    uint offset_b;
    uint offset_s;
    uint offset_dst;

    uint stride_q1;
    uint stride_q2;
    uint stride_q3;
    uint stride_k1;
    uint stride_k2;
    uint stride_k3;
    uint stride_v1;
    uint stride_v2;
    uint stride_v3;
    uint stride_g1;
    uint stride_g2;
    uint stride_g3;
    uint stride_b1;
    uint stride_b2;
    uint stride_b3;

    uint n_head;
    uint n_tokens;
    uint neq1;
    uint nek1;
    uint rq3;
    uint rk3;
    uint state_seq_stride;   // src_state->nb[3] in elements
    uint n_snap;             // K
    uint t0;
    uint t1;
    uint n_rows;             // n_seqs * n_head * S_V
    float scale;
    uint offset_st;
    uint st_slot_stride;
#if defined(RAW_IN)
    uint  offset_a;
    float eps_q;
    float post_q;
    float eps_k;
    float post_k;
#if defined(DECAY_BIAS)
    uint  offset_dt;
#endif
#endif
#if defined(REPLAY)
    uint offset_pk;
    uint offset_pv;
    uint offset_pgb;
    uint offset_nrep;
    uint stride_pk1;
    uint stride_pk2;
    uint stride_pk3;
    uint stride_pv1;
    uint stride_pv2;
    uint stride_pv3;
    uint stride_pg1;
    uint stride_pg2;
    uint stride_pg3;
    uint n_pend;
    uint keep;
#endif

    uint nwg_x;
};

#if defined(LANES)
// LANES threads share one state row (S_V % (4 * LANES) == 0): lane l holds the float4 columns l, l + LANES, ...
// The two dot products per token are summed through groupshared memory; red_k and red_q alternate, so two
// barriers per token suffice (a buffer is rewritten only after the other one's barrier). Threads past n_rows
// keep running (no early return before a barrier) and skip their loads and stores.
#define NV (S_V / (4 * LANES))
#if defined(RAW_IN)
#define RED float2   // y: sum of squares of k (q)
#else
#define RED float
#endif
groupshared RED red_k[WG_SIZE];
groupshared RED red_q[WG_SIZE];

[numthreads(WG_SIZE, 1, 1)]
void main(uint3 id : SV_DispatchThreadID, uint3 lid : SV_GroupThreadID) {
    const uint gt   = flat_index(id, nwg_x);
    const uint lane = lid.x % LANES;
    const uint c0   = lid.x - lane;   // first slot of this row's lanes
    const uint r    = gt / LANES;
    const bool live = r < n_rows;
    const uint rr   = live ? r : 0;
    const uint iv3 = rr / (n_head * S_V);
    const uint iv1 = (rr / S_V) % n_head;
    const uint j   = rr % S_V;
    const uint iq1 = iv1 % neq1;
    const uint ik1 = iv1 % nek1;
    const uint iq3 = iv3 / rq3;
    const uint ik3 = iv3 / rk3;

    const uint state_row = (iv3 * n_head + iv1) * S_V * S_V + j * S_V;

    float4 row[NV];
    for (uint a = 0; a < NV; a++) {
        const uint c = 4 * (lane + LANES * a);
        row[a] = 0.0f;
        if (live) {
            row[a] = t0 == 0 ? asfloat(s_buf.Load4((offset_s + iv3 * state_seq_stride + iv1 * S_V * S_V + j * S_V + c) * 4))
                             : asfloat(st.Load4((offset_st + state_row + c) * 4));
        }
    }

#if defined(REPLAY)
    if (t0 == 0) {
        // the same number of steps for the whole group: rows of one sequence run its n_rep, a group over two sequences runs all n_pend
        const uint first  = (gt - lid.x) / LANES;
        const uint s_a    = min(first, n_rows - 1) / (n_head * S_V);
        const uint s_b    = min(first + WG_SIZE / LANES - 1, n_rows - 1) / (n_head * S_V);
        const uint n_row  = min(nrep_buf.Load((offset_nrep + iv3) * 4), n_pend);
        const uint n_loop = s_a == s_b ? min(nrep_buf.Load((offset_nrep + s_a) * 4), n_pend) : n_pend;
        for (uint tp = 0; tp < n_loop; tp++) {
            const uint  pk_base = offset_pk + iv3 * stride_pk3 + tp * stride_pk2 + ik1 * stride_pk1;
            const uint  pg_base = offset_pgb + iv3 * stride_pg3 + iv1 * stride_pg1;
            const float pv      = LOAD_F32(pv_buf, offset_pv + iv3 * stride_pv3 + tp * stride_pv2 + iv1 * stride_pv1 + j);
            const float pbeta   = LOAD_F32(pgb_buf, pg_base + (n_pend + tp) * stride_pg2);
            const bool  run     = tp < n_row;
            float4 next[NV], pkk[NV];
            float  psum = 0.0f;
            for (uint p0 = 0; p0 < NV; p0++) {
                const uint c = 4 * (lane + LANES * p0);
#if defined(KDA)
                next[p0] = row[p0] * exp(asfloat(pgb_buf.Load4((pg_base + tp * stride_pg2 + c) * 4)));
#else
                next[p0] = row[p0] * exp(LOAD_F32(pgb_buf, pg_base + tp * stride_pg2));
#endif
                pkk[p0] = asfloat(pk_buf.Load4((pk_base + c) * 4));
                psum += dot(next[p0], pkk[p0]);
            }
            // red_q and red_k in turn, red_q for the last step: the loop over the new words starts with red_k
            const bool use_q = ((n_loop - tp) & 1u) != 0u;
            if (use_q) {
                red_q[lid.x] = psum;
            } else {
                red_k[lid.x] = psum;
            }
            GroupMemoryBarrierWithGroupSync();
            float ptot = 0.0f;
            for (uint pl = 0; pl < LANES; pl++) {
                ptot += use_q ? (float) red_q[c0 + pl] : (float) red_k[c0 + pl];
            }
            for (uint p1 = 0; p1 < NV; p1++) {
                row[p1] = run ? next[p1] + (pv - ptot) * pbeta * pkk[p1] : row[p1];
            }
        }
        if (live && keep != 0) {
            for (uint p2 = 0; p2 < NV; p2++) {
                st.Store4((offset_st + state_row + 4 * (lane + LANES * p2)) * 4, asuint(row[p2]));
            }
        }
    }
#endif

    for (uint t = t0; t < t1; t++) {
        const uint q_base = offset_q + iq3 * stride_q3 + t * stride_q2 + iq1 * stride_q1;
        const uint k_base = offset_k + ik3 * stride_k3 + t * stride_k2 + ik1 * stride_k1;
        const uint g_base = offset_g + iv3 * stride_g3 + t * stride_g2 + iv1 * stride_g1;
        const float v    = LOAD_F32(v_buf, offset_v + iv3 * stride_v3 + t * stride_v2 + iv1 * stride_v1 + j);
#if defined(RAW_IN)
        const float beta  = 1.0f / (1.0f + exp(-LOAD_F32(b_buf, offset_b + iv3 * stride_b3 + t * stride_b2 + iv1 * stride_b1)));
#if defined(DECAY_BIAS)
        const float alpha = LOAD_F32(g_buf, g_base) + LOAD_F32(dt_buf, offset_dt + iv1);
#else
        const float alpha = LOAD_F32(g_buf, g_base);
#endif
        const float decay = exp(softplus(alpha) * LOAD_F32(a_buf, offset_a + iv1));
#else
        const float beta = LOAD_F32(b_buf, offset_b + iv3 * stride_b3 + t * stride_b2 + iv1 * stride_b1);
#if !defined(KDA)
        const float decay = exp(LOAD_F32(g_buf, g_base));
#endif
#endif
        float4 kk[NV];
        RED sum = 0.0f;
        for (uint a3 = 0; a3 < NV; a3++) {
            const uint c = 4 * (lane + LANES * a3);
#if defined(KDA)
            row[a3] *= exp(asfloat(g_buf.Load4((g_base + c) * 4)));
#else
            row[a3] *= decay;
#endif
            kk[a3] = asfloat(k_buf.Load4((k_base + c) * 4));
#if defined(RAW_IN)
            sum += float2(dot(row[a3], kk[a3]), dot(kk[a3], kk[a3]));
#else
            sum += dot(row[a3], kk[a3]);
#endif
        }
        red_k[lid.x] = sum;
        GroupMemoryBarrierWithGroupSync();
        RED tot = 0.0f;
        for (uint l = 0; l < LANES; l++) {
            tot += red_k[c0 + l];
        }
#if defined(RAW_IN)
        const float nk    = post_k / sqrt(tot.y / (float) S_V + eps_k);
        const float delta = (v - tot.x * nk) * beta * nk;   // one factor of the k norm here, for the update below
#else
        const float delta = (v - tot) * beta;
#endif
        RED out_v = 0.0f;
        for (uint a5 = 0; a5 < NV; a5++) {
            row[a5] += delta * kk[a5];
            const float4 qq = asfloat(q_buf.Load4((q_base + 4 * (lane + LANES * a5)) * 4));
#if defined(RAW_IN)
            out_v += float2(dot(row[a5], qq), dot(qq, qq));
#else
            out_v += dot(row[a5], qq);
#endif
        }
        red_q[lid.x] = out_v;
        GroupMemoryBarrierWithGroupSync();
        if (live && lane == 0) {
            RED oq = 0.0f;
            for (uint l2 = 0; l2 < LANES; l2++) {
                oq += red_q[c0 + l2];
            }
#if defined(RAW_IN)
            const float o = oq.x * (post_q / sqrt(oq.y / (float) S_V + eps_q));
#else
            const float o = oq;
#endif
            STORE_F32(dst, offset_dst + (iv3 * n_tokens * n_head + t * n_head + iv1) * S_V + j, o * scale);
        }

        if (live && n_snap > 1) {
            const int slot = (int) n_tokens - 1 - (int) t;
            if (slot >= 0 && slot < (int) n_snap) {
                const uint o = offset_st + (uint) slot * st_slot_stride + state_row;
                for (uint a6 = 0; a6 < NV; a6++) {
                    st.Store4((o + 4 * (lane + LANES * a6)) * 4, asuint(row[a6]));
                }
            }
        }
    }

#if defined(REPLAY)
    if (live && keep == 0) {
#else
    if (live && n_snap == 1) {
#endif
        for (uint a7 = 0; a7 < NV; a7++) {
            st.Store4((offset_st + state_row + 4 * (lane + LANES * a7)) * 4, asuint(row[a7]));
        }
    }
}
#else
[numthreads(WG_SIZE, 1, 1)]
void main(uint3 id : SV_DispatchThreadID) {
    const uint r = flat_index(id, nwg_x);
    if (r >= n_rows) {
        return;
    }
    const uint iv3 = r / (n_head * S_V);
    const uint iv1 = (r / S_V) % n_head;
    const uint j   = r % S_V;
    const uint iq1 = iv1 % neq1;
    const uint ik1 = iv1 % nek1;
    const uint iq3 = iv3 / rq3;
    const uint ik3 = iv3 / rk3;

    const uint state_row  = (iv3 * n_head + iv1) * S_V * S_V + j * S_V;

    float4 row[S_V / 4];
    if (t0 == 0) {
        const uint s_in = offset_s + iv3 * state_seq_stride + iv1 * S_V * S_V + j * S_V;
        for (uint a = 0; a < S_V / 4; a++) {
            row[a] = asfloat(s_buf.Load4((s_in + 4 * a) * 4));
        }
    } else {
        // K == 1: continue from the state written by the previous token range
        for (uint a2 = 0; a2 < S_V / 4; a2++) {
            row[a2] = asfloat(st.Load4((offset_st + state_row + 4 * a2) * 4));
        }
    }

#if defined(REPLAY)
    if (t0 == 0) {
        const uint n_row = min(nrep_buf.Load((offset_nrep + iv3) * 4), n_pend);
        for (uint tp = 0; tp < n_row; tp++) {
            const uint  pk_base = offset_pk + iv3 * stride_pk3 + tp * stride_pk2 + ik1 * stride_pk1;
            const uint  pg_base = offset_pgb + iv3 * stride_pg3 + iv1 * stride_pg1;
            const float pv      = LOAD_F32(pv_buf, offset_pv + iv3 * stride_pv3 + tp * stride_pv2 + iv1 * stride_pv1 + j);
            const float pbeta   = LOAD_F32(pgb_buf, pg_base + (n_pend + tp) * stride_pg2);
            float psum = 0.0f;
            for (uint p0 = 0; p0 < S_V / 4; p0++) {
#if defined(KDA)
                row[p0] *= exp(asfloat(pgb_buf.Load4((pg_base + tp * stride_pg2 + 4 * p0) * 4)));
#else
                row[p0] *= exp(LOAD_F32(pgb_buf, pg_base + tp * stride_pg2));
#endif
                psum += dot(row[p0], asfloat(pk_buf.Load4((pk_base + 4 * p0) * 4)));
            }
            for (uint p1 = 0; p1 < S_V / 4; p1++) {
                row[p1] += (pv - psum) * pbeta * asfloat(pk_buf.Load4((pk_base + 4 * p1) * 4));
            }
        }
        if (keep != 0) {
            for (uint p2 = 0; p2 < S_V / 4; p2++) {
                st.Store4((offset_st + state_row + 4 * p2) * 4, asuint(row[p2]));
            }
        }
    }
#endif

    for (uint t = t0; t < t1; t++) {
        const uint q_base = offset_q + iq3 * stride_q3 + t * stride_q2 + iq1 * stride_q1;
        const uint k_base = offset_k + ik3 * stride_k3 + t * stride_k2 + ik1 * stride_k1;
        const uint g_base = offset_g + iv3 * stride_g3 + t * stride_g2 + iv1 * stride_g1;
        const float v    = LOAD_F32(v_buf, offset_v + iv3 * stride_v3 + t * stride_v2 + iv1 * stride_v1 + j);
        const float beta = LOAD_F32(b_buf, offset_b + iv3 * stride_b3 + t * stride_b2 + iv1 * stride_b1);

#if defined(KDA)
        for (uint a3 = 0; a3 < S_V / 4; a3++) {
            row[a3] *= exp(asfloat(g_buf.Load4((g_base + 4 * a3) * 4)));
        }
#else
        const float decay = exp(LOAD_F32(g_buf, g_base));
        for (uint a3 = 0; a3 < S_V / 4; a3++) {
            row[a3] *= decay;
        }
#endif
        float sum = 0.0f;
        for (uint a4 = 0; a4 < S_V / 4; a4++) {
            sum += dot(row[a4], asfloat(k_buf.Load4((k_base + 4 * a4) * 4)));
        }
        const float delta = (v - sum) * beta;
        float out_v = 0.0f;
        for (uint a5 = 0; a5 < S_V / 4; a5++) {
            row[a5] += delta * asfloat(k_buf.Load4((k_base + 4 * a5) * 4));
            out_v += dot(row[a5], asfloat(q_buf.Load4((q_base + 4 * a5) * 4)));
        }
        STORE_F32(dst, offset_dst + (iv3 * n_tokens * n_head + t * n_head + iv1) * S_V + j, out_v * scale);

        if (n_snap > 1) {
            const int slot = (int) n_tokens - 1 - (int) t;
            if (slot >= 0 && slot < (int) n_snap) {
                const uint o = offset_st + (uint) slot * st_slot_stride + state_row;
                for (uint a6 = 0; a6 < S_V; a6++) {
                    STORE_F32(st, o + a6, row[a6 / 4][a6 % 4]);
                }
            }
        }
    }

#if defined(REPLAY)
    if (keep == 0) {
#else
    if (n_snap == 1) {
#endif
        const uint o1 = offset_st + state_row;
        for (uint a7 = 0; a7 < S_V; a7++) {
            STORE_F32(st, o1 + a7, row[a7 / 4][a7 % 4]);
        }
    }
}
#endif
