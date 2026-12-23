struct ResidentMoE { uint width, hidden, experts, k, normalize, flags; };
struct ResidentPlane { device const uint *gate, *up, *down; };
struct SharedGate4 {
    device const uint *words;
    device const ushort *scales;
    device const ushort *biases;
    uint enabled;
};

// Bit zero stops the grid on a miss. Higher bits identify bad router
// rows so a healthy request can finish the same layer on the host.
inline void resident_error(device atomic_uint *status, uint code) {
    atomic_fetch_or_explicit(status, code, memory_order_relaxed);
}

// Core 1-SIMD (32-thread) top-k router selection for experts == 256, k <= 8.
// Optionally computes the 1-row 4-bit shared expert gate inline (eliminating
// 40 tiny 1-SIMD router dispatches per pass) while writing the exact raw logit
// to shared[token] so cold-miss fallback remains bit-identical.
inline void resident_select_256_simd(constant ResidentMoE &s,
                                     device const float *logits,
                                     device float *shared,
                                     device const ResidentPlane *table,
                                     device uint *ids,
                                     device float *scores,
                                     device atomic_uint *status,
                                     device const uint *stop,
                                     device float *inject,
                                     device ResidentPlane *selected,
                                     constant SharedGate4 &sg_gate,
                                     device const float *x,
                                     uint token,
                                     uint lane,
                                     threadgroup uint *tg_ids) {
    if (*stop) {
        if (lane == 0) resident_error(status, 1u);
        return;
    }
    float sh_val;
    if (sg_gate.enabled) {
        Seq4Row sr = seq4_row(sg_gate.words, sg_gate.scales, sg_gate.biases, s.width, 0);
        Seq4Row st[1] = { sr };
        float ssum[1][1] = {};
        seq4_dot<1, 1>(x + ulong(token) * s.width, st, s.width, lane, ssum);
        sh_val = ssum[0][0];
        if (lane == 0) shared[token] = sh_val;
    } else {
        sh_val = shared[token];
    }
    float v[8];
    bool bad = !isfinite(sh_val);
    float local_max = -INFINITY;
    device const float *row_logits = logits + ulong(token) * 256;
    #pragma clang loop unroll(full)
    for (uint i = 0; i < 8; ++i) {
        float lv = row_logits[i * 32 + lane];
        v[i] = lv;
        bad |= !isfinite(lv);
        local_max = max(local_max, lv);
    }
    if (simd_any(bad)) {
        if (lane == 0) resident_error(status, 2u << token);
        return;
    }
    if (lane < 4) {
        uint i = token * 4 + lane;
        inject[i] = 2.0f * logistic(inject[i] * 0.25f);
    }
    float peak = simd_max(local_max);
    float e[8];
    float local_sum = 0.0f;
    #pragma clang loop unroll(full)
    for (uint i = 0; i < 8; ++i) {
        e[i] = exp(v[i] - peak);
        local_sum += e[i];
    }
    float denom = simd_sum(local_sum);

    uint my_choice = (lane == 0) ? 256u : 0u;
    float my_e = 0.0f;
    for (uint rank = 1; rank <= s.k; ++rank) {
        float best = -INFINITY;
        uint best_i = 0;
        #pragma clang loop unroll(full)
        for (uint i = 0; i < 8; ++i) {
            if (v[i] > best) {
                best = v[i];
                best_i = i;
            }
        }
        uint best_id = best_i * 32 + lane;
        float gm = simd_max(best);
        uint winner = simd_min(best == gm ? best_id : 256u);
        uint win_lane = winner & 31u;
        float cand_e = e[0];
        #pragma clang loop unroll(full)
        for (uint i = 1; i < 8; ++i) {
            if (i == best_i) cand_e = e[i];
        }
        float win_e = simd_shuffle(cand_e, ushort(win_lane));
        if (lane == win_lane) {
            #pragma clang loop unroll(full)
            for (uint i = 0; i < 8; ++i) {
                if (i == best_i) v[i] = -INFINITY;
            }
        }
        if (lane == rank) {
            my_choice = winner;
            my_e = win_e;
        }
    }
    float p = (lane >= 1 && lane <= s.k) ? (my_e / denom) : 0.0f;
    float mass = simd_sum(p);
    if (!isfinite(mass) || mass <= 0.0f) {
        if (lane == 0) resident_error(status, 2u << token);
        return;
    }
    ulong base = ulong(token) * (s.k + 1);
    if (lane <= s.k) {
        ids[base + lane] = my_choice;
        if (tg_ids != nullptr) tg_ids[base + lane] = my_choice;
        scores[base + lane] = (lane == 0) ? logistic(sh_val)
                            : (s.normalize ? (p / mass) : p);
        ResidentPlane pl = table[my_choice];
        if (pl.gate == nullptr || pl.up == nullptr || pl.down == nullptr) resident_error(status, 1u);
        else selected[base + lane] = pl;
    }
}

// Zero-barrier, zero-SRAM 1-SIMD (32-thread) top-k router selection specialized
// for experts == 256, k <= 8.
kernel void resident_select_256(constant ResidentMoE &s [[buffer(0)]],
                                device const float *logits [[buffer(1)]],
                                device float *shared [[buffer(2)]],
                                device const ResidentPlane *table [[buffer(3)]],
                                device uint *ids [[buffer(4)]],
                                device float *scores [[buffer(5)]],
                                device atomic_uint *status [[buffer(6)]],
                                device const uint *stop [[buffer(7)]],
                                device float *inject [[buffer(8)]],
                                device ResidentPlane *selected [[buffer(9)]],
                                constant SharedGate4 &sg_gate [[buffer(10)]],
                                device const float *x [[buffer(11)]],
                                uint token [[threadgroup_position_in_grid]],
                                uint lane [[thread_index_in_simdgroup]]) {
    resident_select_256_simd(s, logits, shared, table, ids, scores, status, stop,
                             inject, selected, sg_gate, x, token, lane, nullptr);
}

// Single-threadgroup fused router selection + expert matching for 2..=8 tokens
// (experts == 256, k <= 8). Eliminates the separate resident_match launch and
// its full-GPU barrier on every layer during verification and paired batches.
kernel void resident_select_match_256(constant ResidentMoE &s [[buffer(0)]],
                                      device const float *logits [[buffer(1)]],
                                      device float *shared [[buffer(2)]],
                                      device const ResidentPlane *table [[buffer(3)]],
                                      device uint *ids [[buffer(4)]],
                                      device float *scores [[buffer(5)]],
                                      device atomic_uint *status [[buffer(6)]],
                                      device const uint *stop [[buffer(7)]],
                                      device float *inject [[buffer(8)]],
                                      device ResidentPlane *selected [[buffer(9)]],
                                      constant SharedGate4 &sg_gate [[buffer(10)]],
                                      device const float *x [[buffer(11)]],
                                      device uint *matches [[buffer(12)]],
                                      uint tid [[thread_index_in_threadgroup]],
                                      uint lane [[thread_index_in_simdgroup]],
                                      uint sg [[simdgroup_index_in_threadgroup]],
                                      uint n_sg [[simdgroups_per_threadgroup]]) {
    threadgroup uint tg_ids[72];
    if (tid < 72) tg_ids[tid] = 0xFFFFFFFFu;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    resident_select_256_simd(s, logits, shared, table, ids, scores, status, stop,
                             inject, selected, sg_gate, x, sg, lane, tg_ids);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint slots = n_sg * (s.k + 1);
    if (tid < slots && !*stop) {
        uint my_id = tg_ids[tid];
        uint before = 0, after = slots, total = 0;
        for (uint i = 0; i < slots; ++i) {
            if (tg_ids[i] == my_id) {
                ++total;
                before += uint(i < tid);
                if (i > tid) after = min(after, i);
            }
        }
        uint left = total - before;
        uint owned = (before % 4 == 0) ? min(left, 4u) : 0u;
        matches[tid] = (owned << 8) | after;
    }
}

// One threadgroup per token. Uses 256 threads (8 SIMDs) when experts == 256
// for 8x parallel exp() and top-k, or 32 threads for smaller test widths.
kernel void resident_select(constant ResidentMoE &s [[buffer(0)]],
                            device const float *logits [[buffer(1)]],
                            device const float *shared [[buffer(2)]],
                            device const ResidentPlane *table [[buffer(3)]],
                            device uint *ids [[buffer(4)]],
                            device float *scores [[buffer(5)]],
                            device atomic_uint *status [[buffer(6)]],
                            device const uint *stop [[buffer(7)]],
                            device float *inject [[buffer(8)]],
                            device ResidentPlane *selected [[buffer(9)]],
                            uint token [[threadgroup_position_in_grid]],
                            uint tid [[thread_index_in_threadgroup]],
                            uint size [[threads_per_threadgroup]],
                            uint lane [[thread_index_in_simdgroup]],
                            uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float weights[256];
    threadgroup uint choices[9];
    threadgroup float sg_max[8];
    threadgroup uint sg_id[8];
    threadgroup float sg_sum[8];
    threadgroup float cand_val[64];
    threadgroup uint cand_id[64];
    if (*stop) {
        if (tid == 0) resident_error(status, 1u);
        return;
    }
    if (s.experts > 256 || s.k == 0 || s.k > 8 || s.k > s.experts) {
        if (tid == 0) resident_error(status, 2u << token);
        return;
    }

    ulong base = ulong(token) * (s.k + 1);
    if (size == 256 && s.experts == 256) {
        float val = logits[ulong(token) * 256 + tid];
        bool bad = !isfinite(val) || (tid == 0 && !isfinite(shared[token]));
        if (lane == 0) sg_id[sg] = simd_any(bad) ? 1u : 0u;
        if (tid < 4) {
            uint i = token * 4 + tid;
            inject[i] = 2.0f * logistic(inject[i] * 0.25f);
        }
        if (tid == 0) {
            choices[0] = 256u;
            scores[base] = logistic(shared[token]);
        }
        // Phase 1 (ZERO barriers): each SIMD finds its local top-k out of its 32 experts.
        float cur = val;
        for (uint r = 0; r < s.k; ++r) {
            float m = simd_max(cur);
            uint w = simd_min(cur == m ? tid : 256u);
            if (lane == 0) {
                if (r == 0) sg_max[sg] = m;
                cand_val[sg * 8 + r] = m;
                cand_id[sg * 8 + r] = w;
            }
            if (tid == w) cur = -INFINITY;
        }
        // Barrier 1: all 8 SIMDs have published bad flags, local maxima, and 64 candidates.
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint any_bad = (sg_id[0] | sg_id[1] | sg_id[2] | sg_id[3] |
                        sg_id[4] | sg_id[5] | sg_id[6] | sg_id[7]);
        if (any_bad) {
            if (tid == 0) resident_error(status, 2u << token);
            return;
        }
        float peak = max(max(max(sg_max[0], sg_max[1]), max(sg_max[2], sg_max[3])),
                         max(max(sg_max[4], sg_max[5]), max(sg_max[6], sg_max[7])));
        float e = exp(val - peak);
        weights[tid] = e;
        float ss = simd_sum(e);
        if (lane == 0) sg_sum[sg] = ss;
        // Simultaneously, SIMD 0 merges the 64 candidates (2 per lane) in ZERO barriers!
        if (sg == 0) {
            float v0 = cand_val[lane], v1 = cand_val[32 + lane];
            uint i0 = cand_id[lane], i1 = cand_id[32 + lane];
            for (uint rank = 1; rank <= s.k; ++rank) {
                float bm = (v0 >= v1) ? v0 : v1;
                uint bi = (v0 >= v1) ? i0 : i1;
                float gm = simd_max(bm);
                uint winner = simd_min(bm == gm ? bi : 256u);
                if (i0 == winner) v0 = -INFINITY;
                if (i1 == winner) v1 = -INFINITY;
                if (lane == 0) choices[rank] = winner;
            }
        }
        // Barrier 2: weights[256], sg_sum[8], and choices[1..k] are ready.
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid <= s.k) {
            uint id = choices[tid];
            ids[base + tid] = id;
            ResidentPlane p = table[id];
            if (p.gate == nullptr || p.up == nullptr || p.down == nullptr) resident_error(status, 1u);
            else selected[base + tid] = p;
        }
        if (sg == 0) {
            float denom = simd_sum(lane < 8 ? sg_sum[lane] : 0.0f);
            if (lane == 0) {
                float selected_weights[8];
                float mass = 0.0f;
                for (uint rank = 1; rank <= s.k; ++rank) {
                    float p = weights[choices[rank]] / denom;
                    selected_weights[rank - 1] = p;
                    mass += p;
                }
                if (!isfinite(mass) || mass <= 0.0f) {
                    resident_error(status, 2u << token);
                    return;
                }
                for (uint rank = 1; rank <= s.k; ++rank) {
                    float p = selected_weights[rank - 1];
                    scores[base + rank] = s.normalize ? p / mass : p;
                }
            }
        }
        return;
    }

    float candidates[8];
    bool invalid = !isfinite(shared[token]);
    for (uint i = 0; i < 8; ++i) {
        uint id = i * 32 + lane;
        candidates[i] = id < s.experts ? logits[ulong(token) * s.experts + id] : -INFINITY;
        invalid |= id < s.experts && !isfinite(candidates[i]);
    }
    if (simd_any(invalid)) {
        if (lane == 0) resident_error(status, 2u << token);
        return;
    }

    if (lane < 4) {
        uint i = token * 4 + lane;
        inject[i] = 2.0f * logistic(inject[i] * 0.25f);
    }
    if (lane == 0) {
        choices[0] = s.experts;
        scores[base] = logistic(shared[token]);
    }
    for (uint rank = 1; rank <= s.k; ++rank) {
        float best = -INFINITY;
        uint id = s.experts;
        for (uint i = 0; i < 8; ++i) {
            if (candidates[i] > best) {
                best = candidates[i];
                id = i * 32 + lane;
            }
        }
        float peak = simd_max(best);
        uint winner = simd_min(best == peak ? id : s.experts);
        // Compute full-softmax numerators before removing the first winner.
        if (rank == 1) {
            for (uint i = 0; i < 8; ++i) {
                uint j = i * 32 + lane;
                if (j < s.experts) weights[j] = exp(candidates[i] - peak);
            }
        }
        if (id == winner) candidates[id / 32] = -INFINITY;
        if (lane == 0) choices[rank] = winner;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    // Resolve each slot once, rather than doing two dependent lookups in
    // every output row of each projection. Don't bind a partial triple.
    if (lane <= s.k) {
        uint id = choices[lane];
        ids[base + lane] = id;
        ResidentPlane p = table[id];
        if (p.gate == nullptr || p.up == nullptr || p.down == nullptr) resident_error(status, 1u);
        else selected[base + lane] = p;
    }
    if (lane == 0) {
        // Match the reference's expert-order sum, then rank-order normalization.
        float denom = 0;
        #pragma clang loop unroll_count(16)
        for (uint id = 0; id < s.experts; ++id) denom += weights[id];
        float selected_weights[8];
        float mass = 0;
        for (uint rank = 1; rank <= s.k; ++rank) {
            float p = weights[choices[rank]] / denom;
            selected_weights[rank - 1] = p;
            mass += p;
        }
        if (!isfinite(mass) || mass <= 0) {
            resident_error(status, 2u << token);
            return;
        }
        for (uint rank = 1; rank <= s.k; ++rank) {
            float p = selected_weights[rank - 1];
            scores[base + rank] = s.normalize ? p / mass : p;
        }
    }
}

// Match consecutive occurrences of each expert, not consecutive tokens or
// ranks. At most 16 * 9 slots, so the low byte can link to the next slot.
// High bits count outputs owned by this slot (1..=4, or 0 for a follower).
// Match consecutive occurrences of each expert, not consecutive tokens or
// ranks. At most 16 * 9 slots, so the low byte can link to the next slot.
// High bits count outputs owned by this slot (1..=4, or 0 for a follower).
kernel void resident_match(device uint *matches [[buffer(2)]], device const uint *ids [[buffer(4)]],
                           constant uint &stop [[buffer(5)]],
                           uint slot [[threadgroup_position_in_grid]],
                           uint slots [[threadgroups_per_grid]], uint lane [[thread_index_in_simdgroup]]) {
    if (stop) return;
    uint before = 0, after = slots, count = 0;
    for (uint i = lane; i < slots; i += 32) {
        if (ids[i] == ids[slot]) {
            ++count;
            before += uint(i < slot);
            if (i > slot) after = min(after, i);
        }
    }
    uint next = simd_min(after), rank = simd_sum(before), left = simd_sum(count) - rank;
    uint owned = (rank % 4 == 0) ? min(left, 4u) : 0u;
    if (lane == 0) matches[slot] = (owned << 8) | next;
}

template <uint N>
inline void resident_tile(constant ResidentMoE &s, ResidentPlane plane, device const float *x,
                          device float *y, uint projection, device atomic_uint *invalid,
                          thread const uint (&slots)[N], uint row, uint lane) {
    uint tokens[N];
    for (uint i = 0; i < N; ++i) tokens[i] = slots[i] / (s.k + 1);
    if (projection == 2) {
        // All resident widths are multiples of 256. Reuse each short hidden
        // vector across four adjacent output rows with sequential uint4.
        row *= 4;
        Seq4Row tile[4];
        for (uint r = 0; r < 4; ++r) tile[r] = expert_row(plane.down, row + r, s.hidden, s.width);
        float sum[N][4] = {};
        seq4_dot_at<4, N>(x, slots, tile, s.hidden, lane, sum);
        if (lane == 0) for (uint i = 0; i < N; ++i) for (uint r = 0; r < 4; ++r) {
            float v = sum[i][r];
            if (!isfinite(v)) resident_error(invalid, 1u << tokens[i]);
            y[ulong(slots[i]) * s.width + row + r] = isfinite(v) ? v : 0.0f;
        }
        return;
    }
    // The two rows live in independent expert planes but use the same x.
    Seq4Row tile[2] = {expert_row(plane.up, row, s.width, s.hidden),
                       expert_row(plane.gate, row, s.width, s.hidden)};
    float sum[N][2] = {};
    if (N == 1 && s.width % 512 == 0) seq4_dot_at<2, N, 2>(x, tokens, tile, s.width, lane, sum);
    else seq4_dot_at<2, N>(x, tokens, tile, s.width, lane, sum);
    if (lane == 0) for (uint i = 0; i < N; ++i) {
        float up = sum[i][0], gate = sum[i][1];
        float v = finish_row(gate, 1.0f) * up;
        bool bad = !isfinite(up) || !isfinite(gate) || !isfinite(v);
        if (bad) resident_error(invalid, 1u << tokens[i]);
        y[ulong(slots[i]) * s.hidden + row] = bad ? 0.0f : v;
    }
}

inline float resident_no_fma_madd(float acc, float a, float b) {
    #pragma clang fp contract(off)
    return acc + a * b;
}

// Fused down projection + weighted combine + 4-stream residual inject for count == 1.
// Model-agnostic 4-cols x (s.k + 1)-SIMDs threadgroup layout (when s.width % 4 == 0
// and s.hidden == 512): halves hidden reads, TG barriers, and TG launches vs 2-col
// while keeping exact rank-order accumulation (resident_no_fma_madd).
kernel void resident_down_combine(constant ResidentMoE &s [[buffer(0)]],
                                  constant ResidentPlane *selected [[buffer(1)]],
                                  device const float *scores [[buffer(2)]],
                                  device const float *hidden [[buffer(3)]],
                                  device const float *inject [[buffer(4)]],
                                  device float *residual [[buffer(5)]],
                                  constant uint &stop [[buffer(6)]],
                                  device atomic_uint *invalid [[buffer(7)]],
                                  uint group [[threadgroup_position_in_grid]],
                                  uint lane [[thread_index_in_simdgroup]],
                                  uint rank [[simdgroup_index_in_threadgroup]]) {
    threadgroup float vals[9][4];
    threadgroup uint bad_flags[9];
    if (stop) return;
    if (s.hidden == 512 && (s.width & 1u) == 0u) {
        uint col = group * 2u;
        uint lg = lane >> 3;
        ResidentPlane plane = selected[rank];
        ulong elements = ulong(512u) * s.width;
        ulong ws = 64u, ps = 8u;
        device const uint *words = plane.down + ulong(col) * ws;
        device const ushort *sc_base = reinterpret_cast<device const ushort *>(plane.down + elements / 8);
        device const ushort *scales = sc_base + ulong(col) * ps;
        device const ushort *biases = sc_base + elements / 64 + ulong(col) * ps;
        uint pA[2] = { words[lane], words[ws + lane] };
        uint pB[2] = { words[32u + lane], words[ws + 32u + lane] };
        device const float4 *xr4 = reinterpret_cast<device const float4 *>(hidden + ulong(rank) * 512u);
        float4 x0a = xr4[lane * 2u], x0b = xr4[lane * 2u + 1u];
        float4 x1a = xr4[64u + lane * 2u], x1b = xr4[64u + lane * 2u + 1u];
        bool all_ok = true;
        #pragma clang loop unroll(full)
        for (uint r = 0; r < 2; ++r) {
            float sc0 = unpack_bf16_1(scales[r * ps + lg]), bi0 = unpack_bf16_1(biases[r * ps + lg]);
            float sc1 = unpack_bf16_1(scales[r * ps + 4u + lg]), bi1 = unpack_bf16_1(biases[r * ps + 4u + lg]);
            uint pa = pA[r], pb = pB[r];
            float4 wa0 = fma(float4(pa & 15u, (pa >> 4) & 15u, (pa >> 8) & 15u, (pa >> 12) & 15u), sc0, bi0);
            float4 wb0 = fma(float4((pa >> 16) & 15u, (pa >> 20) & 15u, (pa >> 24) & 15u, pa >> 28), sc0, bi0);
            float4 wa1 = fma(float4(pb & 15u, (pb >> 4) & 15u, (pb >> 8) & 15u, (pb >> 12) & 15u), sc1, bi1);
            float4 wb1 = fma(float4((pb >> 16) & 15u, (pb >> 20) & 15u, (pb >> 24) & 15u, pb >> 28), sc1, bi1);
            float v = simd_sum((dot(wa0, x0a) + dot(wb0, x0b)) + (dot(wa1, x1a) + dot(wb1, x1b)));
            if (lane == 0) {
                bool ok = isfinite(v);
                vals[rank][r] = ok ? v : 0.0f;
                all_ok &= ok;
            }
        }
        if (lane == 0) bad_flags[rank] = all_ok ? 0u : 1u;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (rank == 0 && lane < 2u) {
            uint c = col + lane;
            uint any_bad = 0u;
            float acc = 0.0f;
            for (uint r = 0; r <= s.k; ++r) {
                any_bad |= bad_flags[r];
                acc = resident_no_fma_madd(acc, scores[r], vals[r][lane]);
            }
            if (any_bad && lane == 0) resident_error(invalid, 1u);
            if (!isfinite(acc)) {
                resident_error(invalid, 1u);
                return;
            }
            for (uint j = 0; j < 4; ++j) {
                ulong idx = ulong(j) * s.width + c;
                float out0 = resident_no_fma_madd(residual[idx], inject[j], acc);
                if (!isfinite(out0)) {
                    resident_error(invalid, 1u);
                    return;
                }
                residual[idx] = out0;
            }
        }
        return;
    }
    uint col = group;
    ResidentPlane plane = selected[rank];
    Seq4Row tile[1] = { expert_row(plane.down, col, s.hidden, s.width) };
    uint slots[1] = {rank};
    float sum[1][1] = {};
    seq4_dot_at<1, 1>(hidden, slots, tile, s.hidden, lane, sum);
    float v0 = sum[0][0];
    if (lane == 0) {
        bool ok = isfinite(v0);
        vals[rank][0] = ok ? v0 : 0.0f;
        bad_flags[rank] = ok ? 0u : 1u;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (rank == 0 && lane == 0) {
        uint any_bad = 0u;
        float acc = 0.0f;
        for (uint r = 0; r <= s.k; ++r) {
            any_bad |= bad_flags[r];
            acc = resident_no_fma_madd(acc, scores[r], vals[r][0]);
        }
        if (any_bad) resident_error(invalid, 1u);
        if (!isfinite(acc)) {
            resident_error(invalid, 1u);
            return;
        }
        for (uint j = 0; j < 4; ++j) {
            ulong idx = ulong(j) * s.width + col;
            float out0 = resident_no_fma_madd(residual[idx], inject[j], acc);
            if (!isfinite(out0)) {
                resident_error(invalid, 1u);
                return;
            }
            residual[idx] = out0;
        }
    }
}

template <uint N>
inline void resident_gate_up_n(constant ResidentMoE &s, ResidentPlane plane, device const float *x,
                               device float *y, device atomic_uint *invalid,
                               thread const uint (&slots)[N], uint row, uint lane) {
    uint tokens[N];
    for (uint i = 0; i < N; ++i) tokens[i] = slots[i] / (s.k + 1);
    if (s.width % 512 == 0) {
        ulong elements = ulong(s.width) * s.hidden;
        ulong ws = s.width >> 3, ps = s.width >> 6;
        ulong woff = ulong(row) * ws, poff = ulong(row) * ps;
        device const uint *u_words = plane.up + woff;
        device const ushort *u_sc_base = reinterpret_cast<device const ushort *>(plane.up + elements / 8);
        device const ushort *u_scales = u_sc_base + poff;
        device const ushort *u_biases = u_sc_base + elements / 64 + poff;
        device const uint *g_words = plane.gate + woff;
        device const ushort *g_sc_base = reinterpret_cast<device const ushort *>(plane.gate + elements / 8);
        device const ushort *g_scales = g_sc_base + poff;
        device const ushort *g_biases = g_sc_base + elements / 64 + poff;
        uint lg = lane >> 3, cols4 = s.width >> 2;
        device const float4 *x4 = reinterpret_cast<device const float4 *>(x);
        float sum[N][2] = {};
        for (uint col = 0; col < s.width; col += 512) {
            uint wi0 = (col >> 3) + lane, wi1 = wi0 + 32u;
            uint gi0 = (col >> 6) + lg, gi1 = gi0 + 4u;
            uint pu0 = u_words[wi0], pg0 = g_words[wi0];
            uint pu1 = u_words[wi1], pg1 = g_words[wi1];
            uint xoff0 = (col >> 2) + lane * 2u;
            float4 xa[N], xb[N];
            #pragma clang loop unroll(full)
            for (uint i = 0; i < N; ++i) {
                xa[i] = x4[ulong(tokens[i]) * cols4 + xoff0];
                xb[i] = x4[ulong(tokens[i]) * cols4 + xoff0 + 1u];
            }
            {
                float sc = unpack_bf16_1(u_scales[gi0]), bi = unpack_bf16_1(u_biases[gi0]);
                float4 wa = fma(float4(pu0 & 15u, (pu0 >> 4) & 15u, (pu0 >> 8) & 15u, (pu0 >> 12) & 15u), sc, bi);
                float4 wb = fma(float4((pu0 >> 16) & 15u, (pu0 >> 20) & 15u, (pu0 >> 24) & 15u, pu0 >> 28), sc, bi);
                #pragma clang loop unroll(full)
                for (uint i = 0; i < N; ++i) sum[i][0] += dot(wa, xa[i]) + dot(wb, xb[i]);
            }
            {
                float sc = unpack_bf16_1(g_scales[gi0]), bi = unpack_bf16_1(g_biases[gi0]);
                float4 wa = fma(float4(pg0 & 15u, (pg0 >> 4) & 15u, (pg0 >> 8) & 15u, (pg0 >> 12) & 15u), sc, bi);
                float4 wb = fma(float4((pg0 >> 16) & 15u, (pg0 >> 20) & 15u, (pg0 >> 24) & 15u, pg0 >> 28), sc, bi);
                #pragma clang loop unroll(full)
                for (uint i = 0; i < N; ++i) sum[i][1] += dot(wa, xa[i]) + dot(wb, xb[i]);
            }
            #pragma clang loop unroll(full)
            for (uint i = 0; i < N; ++i) {
                xa[i] = x4[ulong(tokens[i]) * cols4 + xoff0 + 64u];
                xb[i] = x4[ulong(tokens[i]) * cols4 + xoff0 + 65u];
            }
            {
                float sc = unpack_bf16_1(u_scales[gi1]), bi = unpack_bf16_1(u_biases[gi1]);
                float4 wa = fma(float4(pu1 & 15u, (pu1 >> 4) & 15u, (pu1 >> 8) & 15u, (pu1 >> 12) & 15u), sc, bi);
                float4 wb = fma(float4((pu1 >> 16) & 15u, (pu1 >> 20) & 15u, (pu1 >> 24) & 15u, pu1 >> 28), sc, bi);
                #pragma clang loop unroll(full)
                for (uint i = 0; i < N; ++i) sum[i][0] += dot(wa, xa[i]) + dot(wb, xb[i]);
            }
            {
                float sc = unpack_bf16_1(g_scales[gi1]), bi = unpack_bf16_1(g_biases[gi1]);
                float4 wa = fma(float4(pg1 & 15u, (pg1 >> 4) & 15u, (pg1 >> 8) & 15u, (pg1 >> 12) & 15u), sc, bi);
                float4 wb = fma(float4((pg1 >> 16) & 15u, (pg1 >> 20) & 15u, (pg1 >> 24) & 15u, pg1 >> 28), sc, bi);
                #pragma clang loop unroll(full)
                for (uint i = 0; i < N; ++i) sum[i][1] += dot(wa, xa[i]) + dot(wb, xb[i]);
            }
        }
        #pragma clang loop unroll(full)
        for (uint i = 0; i < N; ++i) {
            float up = simd_sum(sum[i][0]);
            float gate = simd_sum(sum[i][1]);
            if (lane == 0) {
                float v = finish_row(gate, 1.0f) * up;
                bool bad = !isfinite(up) || !isfinite(gate) || !isfinite(v);
                if (bad) resident_error(invalid, 1u << tokens[i]);
                y[ulong(slots[i]) * s.hidden + row] = bad ? 0.0f : v;
            }
        }
        return;
    }
    Seq4Row tile[2] = {expert_row(plane.up, row, s.width, s.hidden),
                       expert_row(plane.gate, row, s.width, s.hidden)};
    float sum[N][2] = {};
    seq4_dot_at<2, N>(x, tokens, tile, s.width, lane, sum);
    if (lane == 0) for (uint i = 0; i < N; ++i) {
        float up = sum[i][0], gate = sum[i][1];
        float v = finish_row(gate, 1.0f) * up;
        bool bad = !isfinite(up) || !isfinite(gate) || !isfinite(v);
        if (bad) resident_error(invalid, 1u << tokens[i]);
        y[ulong(slots[i]) * s.hidden + row] = bad ? 0.0f : v;
    }
}

// High-occupancy R=1 S=4 software-prefetched gate+up+SiLU for single-token decode (M=1).
// Saturates DRAM MLP (~493 GB/s on M5 Max) with exact sequential left-to-right accumulation.
inline void resident_gate_up_1_s4(constant ResidentMoE &s, ResidentPlane plane, device const float *x,
                                  device float *y, device atomic_uint *invalid,
                                  uint slot, uint row, uint lane) {
    uint token = slot / (s.k + 1);
    ulong elements = ulong(s.width) * s.hidden;
    ulong ws = s.width >> 3, ps = s.width >> 6;
    ulong woff = ulong(row) * ws, poff = ulong(row) * ps;
    device const uint *u_words = plane.up + woff;
    device const ushort *u_sc_base = reinterpret_cast<device const ushort *>(plane.up + elements / 8);
    device const ushort *u_scales = u_sc_base + poff;
    device const ushort *u_biases = u_sc_base + elements / 64 + poff;
    device const uint *g_words = plane.gate + woff;
    device const ushort *g_sc_base = reinterpret_cast<device const ushort *>(plane.gate + elements / 8);
    device const ushort *g_scales = g_sc_base + poff;
    device const ushort *g_biases = g_sc_base + elements / 64 + poff;
    uint lg = lane >> 3, cols4 = s.width >> 2;
    device const float4 *x0 = reinterpret_cast<device const float4 *>(x) + ulong(token) * cols4;
    float sum_u = 0.0f, sum_g = 0.0f;
    for (uint col = 0; col < s.width; col += 1024) {
        uint wi = (col >> 3) + lane, gi = (col >> 6) + lg, xo = (col >> 2) + lane * 2u;
        uint pu[4] = { u_words[wi], u_words[wi + 32u], u_words[wi + 64u], u_words[wi + 96u] };
        uint pg[4] = { g_words[wi], g_words[wi + 32u], g_words[wi + 64u], g_words[wi + 96u] };
        #pragma clang loop unroll(full)
        for (uint st = 0; st < 4; ++st) {
            float us = unpack_bf16_1(u_scales[gi + st * 4u]), ub = unpack_bf16_1(u_biases[gi + st * 4u]);
            float gs = unpack_bf16_1(g_scales[gi + st * 4u]), gb = unpack_bf16_1(g_biases[gi + st * 4u]);
            float4 xa = x0[xo + st * 64u], xb = x0[xo + st * 64u + 1u];
            uint p = pu[st];
            sum_u += dot(fma(float4(p & 15u, (p >> 4) & 15u, (p >> 8) & 15u, (p >> 12) & 15u), us, ub), xa)
                   + dot(fma(float4((p >> 16) & 15u, (p >> 20) & 15u, (p >> 24) & 15u, p >> 28), us, ub), xb);
            p = pg[st];
            sum_g += dot(fma(float4(p & 15u, (p >> 4) & 15u, (p >> 8) & 15u, (p >> 12) & 15u), gs, gb), xa)
                   + dot(fma(float4((p >> 16) & 15u, (p >> 20) & 15u, (p >> 24) & 15u, p >> 28), gs, gb), xb);
        }
    }
    float up = simd_sum(sum_u);
    float gate = simd_sum(sum_g);
    if (lane == 0) {
        float v = finish_row(gate, 1.0f) * up;
        bool bad = !isfinite(up) || !isfinite(gate) || !isfinite(v);
        if (bad) resident_error(invalid, 1u << token);
        y[ulong(slot) * s.hidden + row] = bad ? 0.0f : v;
    }
}

template <uint N>
inline void resident_gate_up_4_n(constant ResidentMoE &s, ResidentPlane plane, device const float *x,
                                 device float *y, device atomic_uint *invalid,
                                 thread const uint (&slots)[N], uint row, uint lane) {
    uint tokens[N];
    for (uint i = 0; i < N; ++i) tokens[i] = slots[i] / (s.k + 1);
    row *= 2;
    ulong elements = ulong(s.width) * s.hidden;
    ulong ws = s.width >> 3, ps = s.width >> 6;
    ulong woff = ulong(row) * ws, poff = ulong(row) * ps;
    device const uint *u_words = plane.up + woff;
    device const ushort *u_sc_base = reinterpret_cast<device const ushort *>(plane.up + elements / 8);
    device const ushort *u_scales = u_sc_base + poff;
    device const ushort *u_biases = u_sc_base + elements / 64 + poff;
    device const uint *g_words = plane.gate + woff;
    device const ushort *g_sc_base = reinterpret_cast<device const ushort *>(plane.gate + elements / 8);
    device const ushort *g_scales = g_sc_base + poff;
    device const ushort *g_biases = g_sc_base + elements / 64 + poff;
    uint lg = lane >> 3, cols4 = s.width >> 2;
    device const float4 *x4 = reinterpret_cast<device const float4 *>(x);
    float sum[N][4] = {};
    if constexpr (N == 1) {
        if (s.width % 512 == 0) {
            device const float4 *x0 = x4 + ulong(tokens[0]) * cols4;
            for (uint col = 0; col < s.width; col += 512) {
                uint wi0 = (col >> 3) + lane, wi1 = wi0 + 32u;
                uint gi0 = (col >> 6) + lg, gi1 = gi0 + 4u;
                uint pu0a = u_words[wi0], pu1a = u_words[ws + wi0];
                uint pg0a = g_words[wi0], pg1a = g_words[ws + wi0];
                uint pu0b = u_words[wi1], pu1b = u_words[ws + wi1];
                uint pg0b = g_words[wi1], pg1b = g_words[ws + wi1];
                float su0a = unpack_bf16_1(u_scales[gi0]), bu0a = unpack_bf16_1(u_biases[gi0]);
                float sg0a = unpack_bf16_1(g_scales[gi0]), bg0a = unpack_bf16_1(g_biases[gi0]);
                float su1a = unpack_bf16_1(u_scales[ps + gi0]), bu1a = unpack_bf16_1(u_biases[ps + gi0]);
                float sg1a = unpack_bf16_1(g_scales[ps + gi0]), bg1a = unpack_bf16_1(g_biases[ps + gi0]);
                uint xoff0 = (col >> 2) + lane * 2u;
                float4 xa = x0[xoff0], xb = x0[xoff0 + 1u];
                { float4 wa = fma(float4(pu0a & 15u, (pu0a >> 4) & 15u, (pu0a >> 8) & 15u, (pu0a >> 12) & 15u), su0a, bu0a);
                  float4 wb = fma(float4((pu0a >> 16) & 15u, (pu0a >> 20) & 15u, (pu0a >> 24) & 15u, pu0a >> 28), su0a, bu0a);
                  sum[0][0] += dot(wa, xa) + dot(wb, xb); }
                { float4 wa = fma(float4(pg0a & 15u, (pg0a >> 4) & 15u, (pg0a >> 8) & 15u, (pg0a >> 12) & 15u), sg0a, bg0a);
                  float4 wb = fma(float4((pg0a >> 16) & 15u, (pg0a >> 20) & 15u, (pg0a >> 24) & 15u, pg0a >> 28), sg0a, bg0a);
                  sum[0][1] += dot(wa, xa) + dot(wb, xb); }
                { float4 wa = fma(float4(pu1a & 15u, (pu1a >> 4) & 15u, (pu1a >> 8) & 15u, (pu1a >> 12) & 15u), su1a, bu1a);
                  float4 wb = fma(float4((pu1a >> 16) & 15u, (pu1a >> 20) & 15u, (pu1a >> 24) & 15u, pu1a >> 28), su1a, bu1a);
                  sum[0][2] += dot(wa, xa) + dot(wb, xb); }
                { float4 wa = fma(float4(pg1a & 15u, (pg1a >> 4) & 15u, (pg1a >> 8) & 15u, (pg1a >> 12) & 15u), sg1a, bg1a);
                  float4 wb = fma(float4((pg1a >> 16) & 15u, (pg1a >> 20) & 15u, (pg1a >> 24) & 15u, pg1a >> 28), sg1a, bg1a);
                  sum[0][3] += dot(wa, xa) + dot(wb, xb); }
                su0a = unpack_bf16_1(u_scales[gi1]); bu0a = unpack_bf16_1(u_biases[gi1]);
                sg0a = unpack_bf16_1(g_scales[gi1]); bg0a = unpack_bf16_1(g_biases[gi1]);
                su1a = unpack_bf16_1(u_scales[ps + gi1]); bu1a = unpack_bf16_1(u_biases[ps + gi1]);
                sg1a = unpack_bf16_1(g_scales[ps + gi1]); bg1a = unpack_bf16_1(g_biases[ps + gi1]);
                xa = x0[xoff0 + 64u]; xb = x0[xoff0 + 65u];
                { float4 wa = fma(float4(pu0b & 15u, (pu0b >> 4) & 15u, (pu0b >> 8) & 15u, (pu0b >> 12) & 15u), su0a, bu0a);
                  float4 wb = fma(float4((pu0b >> 16) & 15u, (pu0b >> 20) & 15u, (pu0b >> 24) & 15u, pu0b >> 28), su0a, bu0a);
                  sum[0][0] += dot(wa, xa) + dot(wb, xb); }
                { float4 wa = fma(float4(pg0b & 15u, (pg0b >> 4) & 15u, (pg0b >> 8) & 15u, (pg0b >> 12) & 15u), sg0a, bg0a);
                  float4 wb = fma(float4((pg0b >> 16) & 15u, (pg0b >> 20) & 15u, (pg0b >> 24) & 15u, pg0b >> 28), sg0a, bg0a);
                  sum[0][1] += dot(wa, xa) + dot(wb, xb); }
                { float4 wa = fma(float4(pu1b & 15u, (pu1b >> 4) & 15u, (pu1b >> 8) & 15u, (pu1b >> 12) & 15u), su1a, bu1a);
                  float4 wb = fma(float4((pu1b >> 16) & 15u, (pu1b >> 20) & 15u, (pu1b >> 24) & 15u, pu1b >> 28), su1a, bu1a);
                  sum[0][2] += dot(wa, xa) + dot(wb, xb); }
                { float4 wa = fma(float4(pg1b & 15u, (pg1b >> 4) & 15u, (pg1b >> 8) & 15u, (pg1b >> 12) & 15u), sg1a, bg1a);
                  float4 wb = fma(float4((pg1b >> 16) & 15u, (pg1b >> 20) & 15u, (pg1b >> 24) & 15u, pg1b >> 28), sg1a, bg1a);
                  sum[0][3] += dot(wa, xa) + dot(wb, xb); }
            }
            for (uint r = 0; r < 4; ++r) sum[0][r] = simd_sum(sum[0][r]);
            if (lane == 0) for (uint r = 0; r < 2; ++r) {
                float up = sum[0][2 * r], gate = sum[0][2 * r + 1];
                float v = finish_row(gate, 1.0f) * up;
                bool bad = !isfinite(up) || !isfinite(gate) || !isfinite(v);
                if (bad) resident_error(invalid, 1u << tokens[0]);
                y[ulong(slots[0]) * s.hidden + row + r] = bad ? 0.0f : v;
            }
            return;
        }
    }
    if (s.width % 512 == 0) {
        for (uint col = 0; col < s.width; col += 512) {
            uint wi0 = (col >> 3) + lane, wi1 = wi0 + 32u;
            uint gi0 = (col >> 6) + lg, gi1 = gi0 + 4u;
            uint pA[4] = { u_words[wi0], g_words[wi0], u_words[ws + wi0], g_words[ws + wi0] };
            uint pB[4] = { u_words[wi1], g_words[wi1], u_words[ws + wi1], g_words[ws + wi1] };
            float scA[4] = { unpack_bf16_1(u_scales[gi0]), unpack_bf16_1(g_scales[gi0]),
                             unpack_bf16_1(u_scales[ps + gi0]), unpack_bf16_1(g_scales[ps + gi0]) };
            float biA[4] = { unpack_bf16_1(u_biases[gi0]), unpack_bf16_1(g_biases[gi0]),
                             unpack_bf16_1(u_biases[ps + gi0]), unpack_bf16_1(g_biases[ps + gi0]) };
            uint xoff4 = (col >> 2) + lane * 2u;
            #pragma clang loop unroll(full)
            for (uint r = 0; r < 4; ++r) {
                uint pk = pA[r];
                float4 wa = fma(float4(pk & 15u, (pk >> 4) & 15u, (pk >> 8) & 15u, (pk >> 12) & 15u), scA[r], biA[r]);
                float4 wb = fma(float4((pk >> 16) & 15u, (pk >> 20) & 15u, (pk >> 24) & 15u, pk >> 28), scA[r], biA[r]);
                #pragma clang loop unroll(full)
                for (uint i = 0; i < N; ++i) {
                    float4 xa = x4[ulong(tokens[i]) * cols4 + xoff4];
                    float4 xb = x4[ulong(tokens[i]) * cols4 + xoff4 + 1u];
                    sum[i][r] += dot(wa, xa) + dot(wb, xb);
                }
            }
            float scB[4] = { unpack_bf16_1(u_scales[gi1]), unpack_bf16_1(g_scales[gi1]),
                             unpack_bf16_1(u_scales[ps + gi1]), unpack_bf16_1(g_scales[ps + gi1]) };
            float biB[4] = { unpack_bf16_1(u_biases[gi1]), unpack_bf16_1(g_biases[gi1]),
                             unpack_bf16_1(u_biases[ps + gi1]), unpack_bf16_1(g_biases[ps + gi1]) };
            #pragma clang loop unroll(full)
            for (uint r = 0; r < 4; ++r) {
                uint pk = pB[r];
                float4 wa = fma(float4(pk & 15u, (pk >> 4) & 15u, (pk >> 8) & 15u, (pk >> 12) & 15u), scB[r], biB[r]);
                float4 wb = fma(float4((pk >> 16) & 15u, (pk >> 20) & 15u, (pk >> 24) & 15u, pk >> 28), scB[r], biB[r]);
                #pragma clang loop unroll(full)
                for (uint i = 0; i < N; ++i) {
                    float4 xa = x4[ulong(tokens[i]) * cols4 + xoff4 + 64u];
                    float4 xb = x4[ulong(tokens[i]) * cols4 + xoff4 + 65u];
                    sum[i][r] += dot(wa, xa) + dot(wb, xb);
                }
            }
        }
    } else {
        for (uint col = 0; col < s.width; col += 256) {
            uint wi = (col >> 3) + lane;
            uint gi = (col >> 6) + lg;
            uint p[4] = { u_words[wi], g_words[wi], u_words[ws + wi], g_words[ws + wi] };
            float sc[4] = { unpack_bf16_1(u_scales[gi]), unpack_bf16_1(g_scales[gi]),
                            unpack_bf16_1(u_scales[ps + gi]), unpack_bf16_1(g_scales[ps + gi]) };
            float bi[4] = { unpack_bf16_1(u_biases[gi]), unpack_bf16_1(g_biases[gi]),
                            unpack_bf16_1(u_biases[ps + gi]), unpack_bf16_1(g_biases[ps + gi]) };
            uint xoff4 = (col >> 2) + lane * 2u;
            #pragma clang loop unroll(full)
            for (uint r = 0; r < 4; ++r) {
                uint pk = p[r];
                float4 wa = fma(float4(pk & 15u, (pk >> 4) & 15u, (pk >> 8) & 15u, (pk >> 12) & 15u), sc[r], bi[r]);
                float4 wb = fma(float4((pk >> 16) & 15u, (pk >> 20) & 15u, (pk >> 24) & 15u, pk >> 28), sc[r], bi[r]);
                #pragma clang loop unroll(full)
                for (uint i = 0; i < N; ++i) {
                    float4 xa = x4[ulong(tokens[i]) * cols4 + xoff4];
                    float4 xb = x4[ulong(tokens[i]) * cols4 + xoff4 + 1u];
                    sum[i][r] += dot(wa, xa) + dot(wb, xb);
                }
            }
        }
    }
    for (uint i = 0; i < N; ++i)
        for (uint r = 0; r < 4; ++r) sum[i][r] = simd_sum(sum[i][r]);
    if (lane == 0) for (uint i = 0; i < N; ++i) for (uint r = 0; r < 2; ++r) {
        float up = sum[i][2 * r], gate = sum[i][2 * r + 1];
        float v = finish_row(gate, 1.0f) * up;
        bool bad = !isfinite(up) || !isfinite(gate) || !isfinite(v);
        if (bad) resident_error(invalid, 1u << tokens[i]);
        y[ulong(slots[i]) * s.hidden + row + r] = bad ? 0.0f : v;
    }
}

template <uint N>
inline void resident_down_n(constant ResidentMoE &s, ResidentPlane plane, device const float *x,
                            device float *y, device atomic_uint *invalid,
                            thread const uint (&slots)[N], uint row, uint lane) {
    uint tokens[N];
    for (uint i = 0; i < N; ++i) tokens[i] = slots[i] / (s.k + 1);
    row *= 4;
    uint lg = lane >> 3, cols4 = s.hidden >> 2;
    device const float4 *x4 = reinterpret_cast<device const float4 *>(x);
    float sum[N][4] = {};
    if (N == 1 && s.hidden == 512) {
        ulong elements = ulong(512u) * s.width;
        ulong ws = 64u, ps = 8u;
        device const uint *words = plane.down + ulong(row) * ws;
        device const ushort *sc_base = reinterpret_cast<device const ushort *>(plane.down + elements / 8);
        device const ushort *scales = sc_base + ulong(row) * ps;
        device const ushort *biases = sc_base + elements / 64 + ulong(row) * ps;
        uint p00 = words[lane], p01 = words[32u + lane];
        uint p10 = words[ws + lane], p11 = words[ws + 32u + lane];
        uint p20 = words[2u * ws + lane], p21 = words[2u * ws + 32u + lane];
        uint p30 = words[3u * ws + lane], p31 = words[3u * ws + 32u + lane];
        device const float4 *xr = x4 + ulong(slots[0]) * 128u;
        float4 x0a = xr[lane * 2u], x0b = xr[lane * 2u + 1u];
        float4 x1a = xr[64u + lane * 2u], x1b = xr[64u + lane * 2u + 1u];
        uint pA[4] = {p00, p10, p20, p30};
        uint pB[4] = {p01, p11, p21, p31};
        #pragma clang loop unroll(full)
        for (uint r = 0; r < 4; ++r) {
            float sc0 = unpack_bf16_1(scales[r * ps + lg]), bi0 = unpack_bf16_1(biases[r * ps + lg]);
            float sc1 = unpack_bf16_1(scales[r * ps + 4u + lg]), bi1 = unpack_bf16_1(biases[r * ps + 4u + lg]);
            uint pa = pA[r], pb = pB[r];
            float4 wa0 = fma(float4(pa & 15u, (pa >> 4) & 15u, (pa >> 8) & 15u, (pa >> 12) & 15u), sc0, bi0);
            float4 wb0 = fma(float4((pa >> 16) & 15u, (pa >> 20) & 15u, (pa >> 24) & 15u, pa >> 28), sc0, bi0);
            float4 wa1 = fma(float4(pb & 15u, (pb >> 4) & 15u, (pb >> 8) & 15u, (pb >> 12) & 15u), sc1, bi1);
            float4 wb1 = fma(float4((pb >> 16) & 15u, (pb >> 20) & 15u, (pb >> 24) & 15u, pb >> 28), sc1, bi1);
            float v = (dot(wa0, x0a) + dot(wb0, x0b)) + (dot(wa1, x1a) + dot(wb1, x1b));
            sum[0][r] = simd_sum(v);
        }
    } else if (N == 1 && s.hidden % 512 == 0) {
        Seq4Row tile[4];
        for (uint r = 0; r < 4; ++r) tile[r] = expert_row(plane.down, row + r, s.hidden, s.width);
        seq4_dot_at<4, N, 2>(x, slots, tile, s.hidden, lane, sum);
    } else {
        ulong elements = ulong(s.hidden) * s.width;
        ulong ws = s.hidden >> 3, ps = s.hidden >> 6;
        device const uint *words = plane.down + ulong(row) * ws;
        device const ushort *sc_base = reinterpret_cast<device const ushort *>(plane.down + elements / 8);
        device const ushort *scales = sc_base + ulong(row) * ps;
        device const ushort *biases = sc_base + elements / 64 + ulong(row) * ps;
        for (uint col = 0; col < s.hidden; col += 256) {
            uint wi = (col >> 3) + lane;
            uint gi = (col >> 6) + lg;
            uint p[4] = { words[wi], words[ws + wi], words[2 * ws + wi], words[3 * ws + wi] };
            float sv[4] = { unpack_bf16_1(scales[gi]), unpack_bf16_1(scales[ps + gi]),
                            unpack_bf16_1(scales[2 * ps + gi]), unpack_bf16_1(scales[3 * ps + gi]) };
            float bv[4] = { unpack_bf16_1(biases[gi]), unpack_bf16_1(biases[ps + gi]),
                            unpack_bf16_1(biases[2 * ps + gi]), unpack_bf16_1(biases[3 * ps + gi]) };
            uint xoff4 = (col >> 2) + lane * 2u;
            #pragma clang loop unroll(full)
            for (uint r = 0; r < 4; ++r) {
                uint pk = p[r];
                float4 wa = fma(float4(pk & 15u, (pk >> 4) & 15u, (pk >> 8) & 15u, (pk >> 12) & 15u), sv[r], bv[r]);
                float4 wb = fma(float4((pk >> 16) & 15u, (pk >> 20) & 15u, (pk >> 24) & 15u, pk >> 28), sv[r], bv[r]);
                #pragma clang loop unroll(full)
                for (uint i = 0; i < N; ++i) {
                    float4 xa = x4[ulong(slots[i]) * cols4 + xoff4];
                    float4 xb = x4[ulong(slots[i]) * cols4 + xoff4 + 1u];
                    sum[i][r] += dot(wa, xa) + dot(wb, xb);
                }
            }
        }
        for (uint i = 0; i < N; ++i)
            for (uint r = 0; r < 4; ++r) sum[i][r] = simd_sum(sum[i][r]);
    }
    if (lane == 0) for (uint i = 0; i < N; ++i) for (uint r = 0; r < 4; ++r) {
        float v = sum[i][r];
        if (!isfinite(v)) resident_error(invalid, 1u << tokens[i]);
        y[ulong(slots[i]) * s.width + row + r] = isfinite(v) ? v : 0.0f;
    }
}

template <uint N>
inline void resident_down_2_n(constant ResidentMoE &s, ResidentPlane plane, device const float *x,
                              device float *y, device atomic_uint *invalid,
                              thread const uint (&slots)[N], uint row, uint lane);

kernel void resident_expert(constant ResidentMoE &s [[buffer(0)]],
                            constant ResidentPlane *selected [[buffer(1)]],
                            device const float *x [[buffer(3)]], device float *y [[buffer(4)]],
                            constant uint &stop [[buffer(5)]], constant uint &projection [[buffer(6)]],
                            device atomic_uint *invalid [[buffer(7)]], uint3 pos [[thread_position_in_grid]],
                            uint lane [[thread_index_in_simdgroup]]) {
    if (stop) return;
    uint slots[1] = {pos.y};
    if (projection == 0) {
        if (s.width % 1024 == 0) {
            resident_gate_up_1_s4(s, selected[pos.y], x, y, invalid, pos.y, pos.x / 32, lane);
            return;
        }
        if (s.hidden % 2 == 0) {
            resident_gate_up_4_n<1>(s, selected[pos.y], x, y, invalid, slots, pos.x / 32, lane);
            return;
        }
    }
    if (projection == 2) {
        if (s.hidden == 512 && (s.width & 1u) == 0u) {
            resident_down_2_n<1>(s, selected[pos.y], x, y, invalid, slots, pos.x / 32, lane);
            return;
        }
        if (s.width % 4 == 0) {
            resident_down_n<1>(s, selected[pos.y], x, y, invalid, slots, pos.x / 32, lane);
            return;
        }
    }
    resident_tile<1>(s, selected[pos.y], x, y, projection, invalid, slots, pos.x / 32, lane);
}

kernel void resident_paired_gate_up_4(constant ResidentMoE &s [[buffer(0)]],
                                      constant ResidentPlane *selected [[buffer(1)]],
                                      constant uint *matches [[buffer(2)]],
                                      device const float *x [[buffer(3)]], device float *y [[buffer(4)]],
                                      constant uint &stop [[buffer(5)]],
                                      constant uint &skip_shared [[buffer(6)]],
                                      device atomic_uint *invalid [[buffer(7)]],
                                      uint3 pos [[thread_position_in_grid]],
                                      uint lane [[thread_index_in_simdgroup]]) {
    if (stop) return;
    if (skip_shared && (pos.y % (s.k + 1u) == 0u)) return;
    uint match = matches[pos.y], count = match >> 8, cur = match & 255;
    if (!count) return;
    uint row = pos.x / 32;
    ResidentPlane plane = selected[pos.y];
    if (count == 1) {
        uint slots[1] = {pos.y};
        resident_gate_up_4_n<1>(s, plane, x, y, invalid, slots, row, lane);
    } else if (count == 2) {
        uint slots[2] = {pos.y, cur};
        resident_gate_up_4_n<2>(s, plane, x, y, invalid, slots, row, lane);
    } else if (count == 3) {
        uint s2 = matches[cur] & 255;
        uint slots[3] = {pos.y, cur, s2};
        resident_gate_up_4_n<3>(s, plane, x, y, invalid, slots, row, lane);
    } else {
        uint s2 = matches[cur] & 255, s3 = matches[s2] & 255;
        uint slots[4] = {pos.y, cur, s2, s3};
        resident_gate_up_4_n<4>(s, plane, x, y, invalid, slots, row, lane);
    }
}

kernel void resident_paired_gate_up(constant ResidentMoE &s [[buffer(0)]],
                                    constant ResidentPlane *selected [[buffer(1)]],
                                    constant uint *matches [[buffer(2)]],
                                    device const float *x [[buffer(3)]], device float *y [[buffer(4)]],
                                    constant uint &stop [[buffer(5)]],
                                    constant uint &skip_shared [[buffer(6)]],
                                    device atomic_uint *invalid [[buffer(7)]],
                                    uint3 pos [[thread_position_in_grid]],
                                    uint lane [[thread_index_in_simdgroup]]) {
    if (stop) return;
    if (skip_shared && (pos.y % (s.k + 1u) == 0u)) return;
    uint match = matches[pos.y], count = match >> 8, cur = match & 255;
    if (!count) return;
    uint row = pos.x / 32;
    ResidentPlane plane = selected[pos.y];
    if (count == 1) {
        uint slots[1] = {pos.y};
        resident_gate_up_n<1>(s, plane, x, y, invalid, slots, row, lane);
    } else if (count == 2) {
        uint slots[2] = {pos.y, cur};
        resident_gate_up_n<2>(s, plane, x, y, invalid, slots, row, lane);
    } else if (count == 3) {
        uint s2 = matches[cur] & 255;
        uint slots[3] = {pos.y, cur, s2};
        resident_gate_up_n<3>(s, plane, x, y, invalid, slots, row, lane);
    } else {
        uint s2 = matches[cur] & 255, s3 = matches[s2] & 255;
        uint slots[4] = {pos.y, cur, s2, s3};
        resident_gate_up_n<4>(s, plane, x, y, invalid, slots, row, lane);
    }
}

// Parallel K-reduction shared-expert gate+up+SiLU executed concurrently with
// top-k router selection: K4 (4 SIMDs/row) for count==1 and K2 (2 SIMDs/row,
// single weight read up to 8 tokens) for count>=2 using exact pure-float4 S=2 prefetch.
template <uint N, uint KSplit>
inline void resident_shared_gu_k_impl(constant ResidentMoE &s, ResidentPlane plane,
                                      device const float *x, device float *y,
                                      device atomic_uint *invalid, uint first_tok, uint row,
                                      uint lane, uint sg, threadgroup float (*partials)[8][2]) {
    uint chunk = s.width / KSplit;
    uint start = sg * chunk;
    uint lg = lane >> 3, cols4 = s.width >> 2;
    Seq4Row ru = expert_row(plane.up, row, s.width, s.hidden);
    Seq4Row rg = expert_row(plane.gate, row, s.width, s.hidden);
    device const float4 *x4 = reinterpret_cast<device const float4 *>(x) + ulong(first_tok) * cols4;
    float sum[N][2] = {};
    if (chunk % 512 == 0) {
        for (uint col = start; col < start + chunk; col += 512) {
            uint wi0 = (col >> 3) + lane, wi1 = wi0 + 32u;
            uint gi0 = (col >> 6) + lg, gi1 = gi0 + 4u;
            uint pu0 = ru.words[wi0], pg0 = rg.words[wi0];
            uint pu1 = ru.words[wi1], pg1 = rg.words[wi1];
            float usc = unpack_bf16_1(ru.scales[gi0]), ubi = unpack_bf16_1(ru.biases[gi0]);
            float gsc = unpack_bf16_1(rg.scales[gi0]), gbi = unpack_bf16_1(rg.biases[gi0]);
            float4 wua = fma(float4(pu0 & 15u, (pu0 >> 4) & 15u, (pu0 >> 8) & 15u, (pu0 >> 12) & 15u), usc, ubi);
            float4 wub = fma(float4((pu0 >> 16) & 15u, (pu0 >> 20) & 15u, (pu0 >> 24) & 15u, pu0 >> 28), usc, ubi);
            float4 wga = fma(float4(pg0 & 15u, (pg0 >> 4) & 15u, (pg0 >> 8) & 15u, (pg0 >> 12) & 15u), gsc, gbi);
            float4 wgb = fma(float4((pg0 >> 16) & 15u, (pg0 >> 20) & 15u, (pg0 >> 24) & 15u, pg0 >> 28), gsc, gbi);
            uint xoff = (col >> 2) + lane * 2;
            #pragma clang loop unroll(full)
            for (uint i = 0; i < N; ++i) {
                float4 xa = x4[ulong(i) * cols4 + xoff];
                float4 xb = x4[ulong(i) * cols4 + xoff + 1];
                sum[i][0] += dot(wua, xa) + dot(wub, xb);
                sum[i][1] += dot(wga, xa) + dot(wgb, xb);
            }
            usc = unpack_bf16_1(ru.scales[gi1]); ubi = unpack_bf16_1(ru.biases[gi1]);
            gsc = unpack_bf16_1(rg.scales[gi1]); gbi = unpack_bf16_1(rg.biases[gi1]);
            wua = fma(float4(pu1 & 15u, (pu1 >> 4) & 15u, (pu1 >> 8) & 15u, (pu1 >> 12) & 15u), usc, ubi);
            wub = fma(float4((pu1 >> 16) & 15u, (pu1 >> 20) & 15u, (pu1 >> 24) & 15u, pu1 >> 28), usc, ubi);
            wga = fma(float4(pg1 & 15u, (pg1 >> 4) & 15u, (pg1 >> 8) & 15u, (pg1 >> 12) & 15u), gsc, gbi);
            wgb = fma(float4((pg1 >> 16) & 15u, (pg1 >> 20) & 15u, (pg1 >> 24) & 15u, pg1 >> 28), gsc, gbi);
            #pragma clang loop unroll(full)
            for (uint i = 0; i < N; ++i) {
                float4 xa = x4[ulong(i) * cols4 + xoff + 64u];
                float4 xb = x4[ulong(i) * cols4 + xoff + 65u];
                sum[i][0] += dot(wua, xa) + dot(wub, xb);
                sum[i][1] += dot(wga, xa) + dot(wgb, xb);
            }
        }
    } else {
        for (uint col = start; col < start + chunk; col += 256) {
            uint wi = (col >> 3) + lane, gi = (col >> 6) + lg;
            uint pu = ru.words[wi], pg = rg.words[wi];
            float usc = unpack_bf16_1(ru.scales[gi]), ubi = unpack_bf16_1(ru.biases[gi]);
            float gsc = unpack_bf16_1(rg.scales[gi]), gbi = unpack_bf16_1(rg.biases[gi]);
            float4 wua = fma(float4(pu & 15u, (pu >> 4) & 15u, (pu >> 8) & 15u, (pu >> 12) & 15u), usc, ubi);
            float4 wub = fma(float4((pu >> 16) & 15u, (pu >> 20) & 15u, (pu >> 24) & 15u, pu >> 28), usc, ubi);
            float4 wga = fma(float4(pg & 15u, (pg >> 4) & 15u, (pg >> 8) & 15u, (pg >> 12) & 15u), gsc, gbi);
            float4 wgb = fma(float4((pg >> 16) & 15u, (pg >> 20) & 15u, (pg >> 24) & 15u, pg >> 28), gsc, gbi);
            uint xoff = (col >> 2) + lane * 2;
            #pragma clang loop unroll(full)
            for (uint i = 0; i < N; ++i) {
                float4 xa = x4[ulong(i) * cols4 + xoff];
                float4 xb = x4[ulong(i) * cols4 + xoff + 1];
                sum[i][0] += dot(wua, xa) + dot(wub, xb);
                sum[i][1] += dot(wga, xa) + dot(wgb, xb);
            }
        }
    }
    #pragma clang loop unroll(full)
    for (uint i = 0; i < N; ++i) {
        float vu = simd_sum(sum[i][0]), vg = simd_sum(sum[i][1]);
        if (lane == 0) { partials[sg][i][0] = vu; partials[sg][i][1] = vg; }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0 && lane < N) {
        float up = (KSplit == 4)
            ? ((partials[0][lane][0] + partials[1][lane][0]) + (partials[2][lane][0] + partials[3][lane][0]))
            : (partials[0][lane][0] + partials[1][lane][0]);
        float gate = (KSplit == 4)
            ? ((partials[0][lane][1] + partials[1][lane][1]) + (partials[2][lane][1] + partials[3][lane][1]))
            : (partials[0][lane][1] + partials[1][lane][1]);
        float v = finish_row(gate, 1.0f) * up;
        bool bad = !isfinite(up) || !isfinite(gate) || !isfinite(v);
        uint tok = first_tok + lane;
        if (bad) resident_error(invalid, 1u << tok);
        ulong slot = ulong(tok) * (s.k + 1u);
        y[slot * s.hidden + row] = bad ? 0.0f : v;
    }
}

kernel void resident_shared_gate_up_k4(constant ResidentMoE &s [[buffer(0)]],
                                       device const ResidentPlane *table [[buffer(1)]],
                                       device const float *x [[buffer(3)]], device float *y [[buffer(4)]],
                                       device const uint *stop [[buffer(5)]],
                                       constant uint &count [[buffer(6)]],
                                       device atomic_uint *invalid [[buffer(7)]],
                                       uint2 group [[threadgroup_position_in_grid]],
                                       uint lane [[thread_index_in_simdgroup]],
                                       uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float partials[4][8][2];
    if (*stop) return;
    ResidentPlane plane = table[s.experts];
    if (plane.gate == nullptr || plane.up == nullptr || plane.down == nullptr) return;
    uint row = group.x;
    if (row >= s.hidden) return;
    uint first = group.y * 4u;
    if (first >= count) return;
    uint n = min(4u, count - first);
    if (n == 1) resident_shared_gu_k_impl<1, 4>(s, plane, x, y, invalid, first, row, lane, sg, partials);
    else if (n == 2) resident_shared_gu_k_impl<2, 4>(s, plane, x, y, invalid, first, row, lane, sg, partials);
    else if (n == 3) resident_shared_gu_k_impl<3, 4>(s, plane, x, y, invalid, first, row, lane, sg, partials);
    else resident_shared_gu_k_impl<4, 4>(s, plane, x, y, invalid, first, row, lane, sg, partials);
}

kernel void resident_shared_gate_up_k2(constant ResidentMoE &s [[buffer(0)]],
                                       device const ResidentPlane *table [[buffer(1)]],
                                       device const float *x [[buffer(3)]], device float *y [[buffer(4)]],
                                       device const uint *stop [[buffer(5)]],
                                       constant uint &count [[buffer(6)]],
                                       device atomic_uint *invalid [[buffer(7)]],
                                       uint2 group [[threadgroup_position_in_grid]],
                                       uint lane [[thread_index_in_simdgroup]],
                                       uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float partials[2][8][2];
    if (*stop) return;
    ResidentPlane plane = table[s.experts];
    if (plane.gate == nullptr || plane.up == nullptr || plane.down == nullptr) return;
    uint row = group.x;
    if (row >= s.hidden) return;
    uint first = group.y * 8u;
    if (first >= count) return;
    uint n = min(8u, count - first);
    if (n == 1) resident_shared_gu_k_impl<1, 2>(s, plane, x, y, invalid, first, row, lane, sg, partials);
    else if (n == 2) resident_shared_gu_k_impl<2, 2>(s, plane, x, y, invalid, first, row, lane, sg, partials);
    else if (n == 3) resident_shared_gu_k_impl<3, 2>(s, plane, x, y, invalid, first, row, lane, sg, partials);
    else if (n == 4) resident_shared_gu_k_impl<4, 2>(s, plane, x, y, invalid, first, row, lane, sg, partials);
    else if (n == 5) resident_shared_gu_k_impl<5, 2>(s, plane, x, y, invalid, first, row, lane, sg, partials);
    else if (n == 6) resident_shared_gu_k_impl<6, 2>(s, plane, x, y, invalid, first, row, lane, sg, partials);
    else if (n == 7) resident_shared_gu_k_impl<7, 2>(s, plane, x, y, invalid, first, row, lane, sg, partials);
    else resident_shared_gu_k_impl<8, 2>(s, plane, x, y, invalid, first, row, lane, sg, partials);
}

// Router-independent shared-expert gate+up+SiLU executed concurrently with
// top-k router selection on otherwise idle GPU cores.
kernel void resident_shared_gate_up(constant ResidentMoE &s [[buffer(0)]],
                                    device const ResidentPlane *table [[buffer(1)]],
                                    device const float *x [[buffer(3)]], device float *y [[buffer(4)]],
                                    device const uint *stop [[buffer(5)]],
                                    constant uint &count [[buffer(6)]],
                                    device atomic_uint *invalid [[buffer(7)]],
                                    uint3 pos [[thread_position_in_grid]],
                                    uint lane [[thread_index_in_simdgroup]]) {
    if (*stop) return;
    ResidentPlane plane = table[s.experts];
    if (plane.gate == nullptr || plane.up == nullptr || plane.down == nullptr) return;
    uint row = pos.x / 32;
    if (count == 1) {
        uint slots[1] = {0u};
        resident_tile<1>(s, plane, x, y, 0u, invalid, slots, row, lane);
        return;
    }
    uint first = pos.y * 4u;
    if (first >= count) return;
    uint stride = s.k + 1;
    uint n = min(4u, count - first);
    if (n == 1) {
        uint slots[1] = {first * stride};
        resident_gate_up_n<1>(s, plane, x, y, invalid, slots, row, lane);
    } else if (n == 2) {
        uint slots[2] = {first * stride, (first + 1u) * stride};
        resident_gate_up_n<2>(s, plane, x, y, invalid, slots, row, lane);
    } else if (n == 3) {
        uint slots[3] = {first * stride, (first + 1u) * stride, (first + 2u) * stride};
        resident_gate_up_n<3>(s, plane, x, y, invalid, slots, row, lane);
    } else {
        uint slots[4] = {first * stride, (first + 1u) * stride, (first + 2u) * stride, (first + 3u) * stride};
        resident_gate_up_n<4>(s, plane, x, y, invalid, slots, row, lane);
    }
}

// 2-rows-per-SIMD unrolled S=2 float4 down-projection for s.hidden == 512:
// doubles active SIMDs per expert and overlaps both 256-col weight bursts.
template <uint N>
inline void resident_down_2_n(constant ResidentMoE &s, ResidentPlane plane, device const float *x,
                              device float *y, device atomic_uint *invalid,
                              thread const uint (&slots)[N], uint row, uint lane) {
    uint tokens[N];
    for (uint i = 0; i < N; ++i) tokens[i] = slots[i] / (s.k + 1);
    row *= 2;
    uint lg = lane >> 3;
    ulong elements = ulong(512u) * s.width;
    ulong ws = 64u, ps = 8u;
    device const uint *words = plane.down + ulong(row) * ws;
    device const ushort *sc_base = reinterpret_cast<device const ushort *>(plane.down + elements / 8);
    device const ushort *scales = sc_base + ulong(row) * ps;
    device const ushort *biases = sc_base + elements / 64 + ulong(row) * ps;
    device const float4 *x4 = reinterpret_cast<device const float4 *>(x);
    uint pA[2] = { words[lane], words[ws + lane] };
    uint pB[2] = { words[32u + lane], words[ws + 32u + lane] };
    float sum[N][2] = {};
    #pragma clang loop unroll(full)
    for (uint r = 0; r < 2; ++r) {
        float sc0 = unpack_bf16_1(scales[r * ps + lg]), bi0 = unpack_bf16_1(biases[r * ps + lg]);
        float sc1 = unpack_bf16_1(scales[r * ps + 4u + lg]), bi1 = unpack_bf16_1(biases[r * ps + 4u + lg]);
        uint pa = pA[r], pb = pB[r];
        float4 wa0 = fma(float4(pa & 15u, (pa >> 4) & 15u, (pa >> 8) & 15u, (pa >> 12) & 15u), sc0, bi0);
        float4 wb0 = fma(float4((pa >> 16) & 15u, (pa >> 20) & 15u, (pa >> 24) & 15u, pa >> 28), sc0, bi0);
        float4 wa1 = fma(float4(pb & 15u, (pb >> 4) & 15u, (pb >> 8) & 15u, (pb >> 12) & 15u), sc1, bi1);
        float4 wb1 = fma(float4((pb >> 16) & 15u, (pb >> 20) & 15u, (pb >> 24) & 15u, pb >> 28), sc1, bi1);
        #pragma clang loop unroll(full)
        for (uint i = 0; i < N; ++i) {
            device const float4 *xr = x4 + ulong(slots[i]) * 128u;
            sum[i][r] = (dot(wa0, xr[lane * 2u]) + dot(wb0, xr[lane * 2u + 1u]))
                      + (dot(wa1, xr[64u + lane * 2u]) + dot(wb1, xr[64u + lane * 2u + 1u]));
        }
    }
    #pragma clang loop unroll(full)
    for (uint i = 0; i < N; ++i) {
        sum[i][0] = simd_sum(sum[i][0]);
        sum[i][1] = simd_sum(sum[i][1]);
    }
    if (lane == 0) for (uint i = 0; i < N; ++i) for (uint r = 0; r < 2; ++r) {
        float v = sum[i][r];
        if (!isfinite(v)) resident_error(invalid, 1u << tokens[i]);
        y[ulong(slots[i]) * s.width + row + r] = isfinite(v) ? v : 0.0f;
    }
}

// Non-unrolled 4-rows-per-SIMD down-projection for M >= 4 (s.hidden == 512):
// halves TG dispatches vs R=2 with identical register count and bit-exact results.
template <uint N>
inline void resident_down_4_loop(constant ResidentMoE &s, ResidentPlane plane, device const float *x,
                                 device float *y, device atomic_uint *invalid,
                                 thread const uint (&slots)[N], uint base_pair, uint lane) {
    #pragma clang loop unroll(disable)
    for (uint sub = 0; sub < 2; ++sub) {
        resident_down_2_n<N>(s, plane, x, y, invalid, slots, base_pair + sub, lane);
    }
}

kernel void resident_paired_down_r4(constant ResidentMoE &s [[buffer(0)]],
                                    constant ResidentPlane *selected [[buffer(1)]],
                                    constant uint *matches [[buffer(2)]],
                                    device const float *x [[buffer(3)]], device float *y [[buffer(4)]],
                                    constant uint &stop [[buffer(5)]],
                                    device atomic_uint *invalid [[buffer(7)]],
                                    uint3 pos [[thread_position_in_grid]],
                                    uint lane [[thread_index_in_simdgroup]]) {
    if (stop) return;
    uint match = matches[pos.y], count = match >> 8, cur = match & 255;
    if (!count) return;
    uint base_pair = (pos.x / 32) * 2u;
    ResidentPlane plane = selected[pos.y];
    if (count == 1) {
        uint slots[1] = {pos.y};
        resident_down_4_loop<1>(s, plane, x, y, invalid, slots, base_pair, lane);
    } else if (count == 2) {
        uint slots[2] = {pos.y, cur};
        resident_down_4_loop<2>(s, plane, x, y, invalid, slots, base_pair, lane);
    } else if (count == 3) {
        uint s2 = matches[cur] & 255;
        uint slots[3] = {pos.y, cur, s2};
        resident_down_4_loop<3>(s, plane, x, y, invalid, slots, base_pair, lane);
    } else {
        uint s2 = matches[cur] & 255, s3 = matches[s2] & 255;
        uint slots[4] = {pos.y, cur, s2, s3};
        resident_down_4_loop<4>(s, plane, x, y, invalid, slots, base_pair, lane);
    }
}

kernel void resident_paired_down(constant ResidentMoE &s [[buffer(0)]],
                                 constant ResidentPlane *selected [[buffer(1)]],
                                 constant uint *matches [[buffer(2)]],
                                 device const float *x [[buffer(3)]], device float *y [[buffer(4)]],
                                 constant uint &stop [[buffer(5)]],
                                 device atomic_uint *invalid [[buffer(7)]],
                                 uint3 pos [[thread_position_in_grid]],
                                 uint lane [[thread_index_in_simdgroup]]) {
    if (stop) return;
    uint match = matches[pos.y], count = match >> 8, cur = match & 255;
    if (!count) return;
    uint row = pos.x / 32;
    ResidentPlane plane = selected[pos.y];
    if (s.hidden == 512 && (s.width & 1u) == 0u) {
        if (count == 1) {
            uint slots[1] = {pos.y};
            resident_down_2_n<1>(s, plane, x, y, invalid, slots, row, lane);
        } else if (count == 2) {
            uint slots[2] = {pos.y, cur};
            resident_down_2_n<2>(s, plane, x, y, invalid, slots, row, lane);
        } else if (count == 3) {
            uint s2 = matches[cur] & 255;
            uint slots[3] = {pos.y, cur, s2};
            resident_down_2_n<3>(s, plane, x, y, invalid, slots, row, lane);
        } else {
            uint s2 = matches[cur] & 255, s3 = matches[s2] & 255;
            uint slots[4] = {pos.y, cur, s2, s3};
            resident_down_2_n<4>(s, plane, x, y, invalid, slots, row, lane);
        }
        return;
    }
    if (count == 1) {
        uint slots[1] = {pos.y};
        resident_down_n<1>(s, plane, x, y, invalid, slots, row, lane);
    } else if (count == 2) {
        uint slots[2] = {pos.y, cur};
        resident_down_n<2>(s, plane, x, y, invalid, slots, row, lane);
    } else if (count == 3) {
        uint s2 = matches[cur] & 255;
        uint slots[3] = {pos.y, cur, s2};
        resident_down_n<3>(s, plane, x, y, invalid, slots, row, lane);
    } else {
        uint s2 = matches[cur] & 255, s3 = matches[s2] & 255;
        uint slots[4] = {pos.y, cur, s2, s3};
        resident_down_n<4>(s, plane, x, y, invalid, slots, row, lane);
    }
}

kernel void resident_combine(constant ResidentMoE &s [[buffer(0)]],
                             device const float *y [[buffer(1)]],
                             device const float *scores [[buffer(2)]],
                             device const float *inject [[buffer(3)]],
                             device float *residual [[buffer(4)]],
                             constant uint &stop [[buffer(5)]],
                             device atomic_uint *invalid [[buffer(6)]],
                             uint i [[thread_position_in_grid]]) {
    // Rust's miss path rounds each weighted contribution before adding it.
    // Contracting here makes the continuation depend on cache residency.
    #pragma clang fp contract(off)
    if (stop) return;
    uint token = i / s.width, col = i % s.width;
    ulong base = ulong(token) * (s.k + 1);
    float sum = 0;
    for (uint rank = 0; rank <= s.k; ++rank) {
        ulong slot = base + rank;
        sum += scores[slot] * y[slot * s.width + col];
    }
    if (!isfinite(sum)) {
        resident_error(invalid, 1u << token);
        return;
    }
    for (uint j = 0; j < 4; ++j) {
        ulong stream = ulong(token) * 4 + j;
        ulong index = stream * s.width + col;
        float value = residual[index] + inject[stream] * sum;
        if (!isfinite(value)) {
            resident_error(invalid, 1u << token);
            return;
        }
        residual[index] = value;
    }
}

// ---------------------------------------------------------------------------
// Flexible mixed-quant resident MoE kernels (flags != 0):
//   flags bit 0: routed experts are 4-bit group-32 BF16 (else 4-bit group-64 BF16)
//   flags bit 1: shared expert is 8-bit group-64 BF16 (else 4-bit group-64 BF16)
// Keeps flags == 0 hot kernels completely untouched with zero overhead.
// ---------------------------------------------------------------------------

// Parallel 4-SIMD-per-row 8-bit group-64 BF16 shared expert gate+up+SiLU,
// overlapped concurrently with top-k router selection for count = 1..16.
template <uint N>
inline void resident_shared_gu_q8_impl(constant ResidentMoE &s, ResidentPlane plane,
                                       device const float *x, device float *y,
                                       device atomic_uint *invalid, uint first_tok, uint row,
                                       uint lane, uint sg, threadgroup float (*partials)[4][2]) {
    uint chunk = s.width >> 2; // width % 1024 == 0 -> chunk % 256 == 0
    uint start = sg * chunk;
    uint lg = lane >> 3, cols4 = s.width >> 2;
    ulong elems = ulong(s.width) * s.hidden;
    ulong ps = s.width >> 6;
    device const uchar4 *uw4 = reinterpret_cast<device const uchar4 *>(plane.up) + ulong(row) * cols4;
    device const ushort *u_sc_base = reinterpret_cast<device const ushort *>(reinterpret_cast<device const uchar *>(plane.up) + elems);
    device const ushort *u_scales = u_sc_base + ulong(row) * ps;
    device const ushort *u_biases = u_sc_base + elems / 64u + ulong(row) * ps;
    device const uchar4 *gw4 = reinterpret_cast<device const uchar4 *>(plane.gate) + ulong(row) * cols4;
    device const ushort *g_sc_base = reinterpret_cast<device const ushort *>(reinterpret_cast<device const uchar *>(plane.gate) + elems);
    device const ushort *g_scales = g_sc_base + ulong(row) * ps;
    device const ushort *g_biases = g_sc_base + elems / 64u + ulong(row) * ps;
    device const float4 *x4 = reinterpret_cast<device const float4 *>(x) + ulong(first_tok) * cols4;

    float sum[N][2] = {};
    for (uint col = start; col < start + chunk; col += 256u) {
        uint c4 = (col >> 2) + lane * 2u;
        uint gi = (col >> 6) + lg;
        uchar4 ua = uw4[c4], ub = uw4[c4 + 1u];
        uchar4 ga = gw4[c4], gb = gw4[c4 + 1u];
        float usc = unpack_bf16_1(u_scales[gi]), ubi = unpack_bf16_1(u_biases[gi]);
        float gsc = unpack_bf16_1(g_scales[gi]), gbi = unpack_bf16_1(g_biases[gi]);
        float4 wua = fma(float4(ua), usc, ubi), wub = fma(float4(ub), usc, ubi);
        float4 wga = fma(float4(ga), gsc, gbi), wgb = fma(float4(gb), gsc, gbi);
        #pragma clang loop unroll(full)
        for (uint i = 0; i < N; ++i) {
            float4 xa = x4[ulong(i) * cols4 + c4];
            float4 xb = x4[ulong(i) * cols4 + c4 + 1u];
            sum[i][0] += dot(wua, xa) + dot(wub, xb);
            sum[i][1] += dot(wga, xa) + dot(wgb, xb);
        }
    }
    #pragma clang loop unroll(full)
    for (uint i = 0; i < N; ++i) {
        float vu = simd_sum(sum[i][0]), vg = simd_sum(sum[i][1]);
        if (lane == 0u) { partials[sg][i][0] = vu; partials[sg][i][1] = vg; }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u && lane < N) {
        float up   = (partials[0][lane][0] + partials[1][lane][0]) + (partials[2][lane][0] + partials[3][lane][0]);
        float gate = (partials[0][lane][1] + partials[1][lane][1]) + (partials[2][lane][1] + partials[3][lane][1]);
        float v = finish_row(gate, 1.0f) * up;
        bool bad = !isfinite(up) || !isfinite(gate) || !isfinite(v);
        uint tok = first_tok + lane;
        if (bad) resident_error(invalid, 1u << tok);
        ulong slot = ulong(tok) * (s.k + 1u);
        y[slot * s.hidden + row] = bad ? 0.0f : v;
    }
}

kernel void resident_shared_gate_up_q8(constant ResidentMoE &s [[buffer(0)]],
                                       device const ResidentPlane *table [[buffer(1)]],
                                       device const float *x [[buffer(3)]], device float *y [[buffer(4)]],
                                       device const uint *stop [[buffer(5)]],
                                       constant uint &count [[buffer(6)]],
                                       device atomic_uint *invalid [[buffer(7)]],
                                       uint2 group [[threadgroup_position_in_grid]],
                                       uint lane [[thread_index_in_simdgroup]],
                                       uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float partials[4][4][2];
    if (*stop) return;
    ResidentPlane plane = table[s.experts];
    if (plane.gate == nullptr || plane.up == nullptr || plane.down == nullptr) return;
    uint row = group.x;
    if (row >= s.hidden) return;
    uint first = group.y * 4u;
    if (first >= count) return;
    uint n = min(4u, count - first);
    if (n == 1) resident_shared_gu_q8_impl<1>(s, plane, x, y, invalid, first, row, lane, sg, partials);
    else if (n == 2) resident_shared_gu_q8_impl<2>(s, plane, x, y, invalid, first, row, lane, sg, partials);
    else if (n == 3) resident_shared_gu_q8_impl<3>(s, plane, x, y, invalid, first, row, lane, sg, partials);
    else resident_shared_gu_q8_impl<4>(s, plane, x, y, invalid, first, row, lane, sg, partials);
}

template <uint N>
inline void resident_gate_up_flex_n(constant ResidentMoE &s, ResidentPlane plane,
                                    bool use_q8, bool use_g32,
                                    device const float *x, device float *y,
                                    device atomic_uint *invalid,
                                    thread const uint (&slots)[N], uint row, uint lane) {
    uint tokens[N];
    for (uint i = 0; i < N; ++i) tokens[i] = slots[i] / (s.k + 1u);
    uint cols4 = s.width >> 2;
    ulong elems = ulong(s.width) * s.hidden;
    device const float4 *x4 = reinterpret_cast<device const float4 *>(x);
    float sum[N][2] = {};

    if (use_q8) {
        uint lg = lane >> 3;
        ulong ps = s.width >> 6;
        device const uchar4 *uw4 = reinterpret_cast<device const uchar4 *>(plane.up) + ulong(row) * cols4;
        device const ushort *u_sb = reinterpret_cast<device const ushort *>(reinterpret_cast<device const uchar *>(plane.up) + elems);
        device const ushort *u_sc = u_sb + ulong(row) * ps, *u_bi = u_sb + elems / 64u + ulong(row) * ps;
        device const uchar4 *gw4 = reinterpret_cast<device const uchar4 *>(plane.gate) + ulong(row) * cols4;
        device const ushort *g_sb = reinterpret_cast<device const ushort *>(reinterpret_cast<device const uchar *>(plane.gate) + elems);
        device const ushort *g_sc = g_sb + ulong(row) * ps, *g_bi = g_sb + elems / 64u + ulong(row) * ps;
        for (uint col = 0; col < s.width; col += 256u) {
            uint c4 = (col >> 2) + lane * 2u;
            uint gi = (col >> 6) + lg;
            uchar4 ua = uw4[c4], ub = uw4[c4 + 1u];
            uchar4 ga = gw4[c4], gb = gw4[c4 + 1u];
            float usc = unpack_bf16_1(u_sc[gi]), ubi = unpack_bf16_1(u_bi[gi]);
            float gsc = unpack_bf16_1(g_sc[gi]), gbi = unpack_bf16_1(g_bi[gi]);
            float4 wua = fma(float4(ua), usc, ubi), wub = fma(float4(ub), usc, ubi);
            float4 wga = fma(float4(ga), gsc, gbi), wgb = fma(float4(gb), gsc, gbi);
            #pragma clang loop unroll(full)
            for (uint i = 0; i < N; ++i) {
                float4 xa = x4[ulong(tokens[i]) * cols4 + c4];
                float4 xb = x4[ulong(tokens[i]) * cols4 + c4 + 1u];
                sum[i][0] += dot(wua, xa) + dot(wub, xb);
                sum[i][1] += dot(wga, xa) + dot(wgb, xb);
            }
        }
    } else {
        ulong ws = s.width >> 3;
        uint gshift = use_g32 ? 5u : 6u;
        uint lg = use_g32 ? (lane >> 2) : (lane >> 3);
        ulong ps = s.width >> gshift;
        ulong b_stride = elems >> gshift;
        device const uint *u_words = plane.up + ulong(row) * ws;
        device const ushort *u_sb = reinterpret_cast<device const ushort *>(plane.up + elems / 8u);
        device const ushort *u_sc = u_sb + ulong(row) * ps, *u_bi = u_sb + b_stride + ulong(row) * ps;
        device const uint *g_words = plane.gate + ulong(row) * ws;
        device const ushort *g_sb = reinterpret_cast<device const ushort *>(plane.gate + elems / 8u);
        device const ushort *g_sc = g_sb + ulong(row) * ps, *g_bi = g_sb + b_stride + ulong(row) * ps;
        if (s.width % 512u == 0u) {
            uint gstep = use_g32 ? 8u : 4u;
            for (uint col = 0; col < s.width; col += 512u) {
                uint wi0 = (col >> 3) + lane, wi1 = wi0 + 32u;
                uint gi0 = (col >> gshift) + lg, gi1 = gi0 + gstep;
                uint pu0 = u_words[wi0], pg0 = g_words[wi0];
                uint pu1 = u_words[wi1], pg1 = g_words[wi1];
                uint c4 = (col >> 2) + lane * 2u;
                float4 xa[N], xb[N];
                #pragma clang loop unroll(full)
                for (uint i = 0; i < N; ++i) {
                    xa[i] = x4[ulong(tokens[i]) * cols4 + c4];
                    xb[i] = x4[ulong(tokens[i]) * cols4 + c4 + 1u];
                }
                {
                    float sc = unpack_bf16_1(u_sc[gi0]), bi = unpack_bf16_1(u_bi[gi0]);
                    float4 wa = fma(float4(pu0 & 15u, (pu0 >> 4) & 15u, (pu0 >> 8) & 15u, (pu0 >> 12) & 15u), sc, bi);
                    float4 wb = fma(float4((pu0 >> 16) & 15u, (pu0 >> 20) & 15u, (pu0 >> 24) & 15u, pu0 >> 28), sc, bi);
                    #pragma clang loop unroll(full)
                    for (uint i = 0; i < N; ++i) sum[i][0] += dot(wa, xa[i]) + dot(wb, xb[i]);
                }
                {
                    float sc = unpack_bf16_1(g_sc[gi0]), bi = unpack_bf16_1(g_bi[gi0]);
                    float4 wa = fma(float4(pg0 & 15u, (pg0 >> 4) & 15u, (pg0 >> 8) & 15u, (pg0 >> 12) & 15u), sc, bi);
                    float4 wb = fma(float4((pg0 >> 16) & 15u, (pg0 >> 20) & 15u, (pg0 >> 24) & 15u, pg0 >> 28), sc, bi);
                    #pragma clang loop unroll(full)
                    for (uint i = 0; i < N; ++i) sum[i][1] += dot(wa, xa[i]) + dot(wb, xb[i]);
                }
                #pragma clang loop unroll(full)
                for (uint i = 0; i < N; ++i) {
                    xa[i] = x4[ulong(tokens[i]) * cols4 + c4 + 64u];
                    xb[i] = x4[ulong(tokens[i]) * cols4 + c4 + 65u];
                }
                {
                    float sc = unpack_bf16_1(u_sc[gi1]), bi = unpack_bf16_1(u_bi[gi1]);
                    float4 wa = fma(float4(pu1 & 15u, (pu1 >> 4) & 15u, (pu1 >> 8) & 15u, (pu1 >> 12) & 15u), sc, bi);
                    float4 wb = fma(float4((pu1 >> 16) & 15u, (pu1 >> 20) & 15u, (pu1 >> 24) & 15u, pu1 >> 28), sc, bi);
                    #pragma clang loop unroll(full)
                    for (uint i = 0; i < N; ++i) sum[i][0] += dot(wa, xa[i]) + dot(wb, xb[i]);
                }
                {
                    float sc = unpack_bf16_1(g_sc[gi1]), bi = unpack_bf16_1(g_bi[gi1]);
                    float4 wa = fma(float4(pg1 & 15u, (pg1 >> 4) & 15u, (pg1 >> 8) & 15u, (pg1 >> 12) & 15u), sc, bi);
                    float4 wb = fma(float4((pg1 >> 16) & 15u, (pg1 >> 20) & 15u, (pg1 >> 24) & 15u, pg1 >> 28), sc, bi);
                    #pragma clang loop unroll(full)
                    for (uint i = 0; i < N; ++i) sum[i][1] += dot(wa, xa[i]) + dot(wb, xb[i]);
                }
            }
        } else {
            for (uint col = 0; col < s.width; col += 256u) {
                uint wi = (col >> 3) + lane;
                uint gi = (col >> gshift) + lg;
                uint pu = u_words[wi], pg = g_words[wi];
                float usc = unpack_bf16_1(u_sc[gi]), ubi = unpack_bf16_1(u_bi[gi]);
                float gsc = unpack_bf16_1(g_sc[gi]), gbi = unpack_bf16_1(g_bi[gi]);
                float4 wua = fma(float4(pu & 15u, (pu >> 4) & 15u, (pu >> 8) & 15u, (pu >> 12) & 15u), usc, ubi);
                float4 wub = fma(float4((pu >> 16) & 15u, (pu >> 20) & 15u, (pu >> 24) & 15u, pu >> 28), usc, ubi);
                float4 wga = fma(float4(pg & 15u, (pg >> 4) & 15u, (pg >> 8) & 15u, (pg >> 12) & 15u), gsc, gbi);
                float4 wgb = fma(float4((pg >> 16) & 15u, (pg >> 20) & 15u, (pg >> 24) & 15u, pg >> 28), gsc, gbi);
                uint c4 = (col >> 2) + lane * 2u;
                #pragma clang loop unroll(full)
                for (uint i = 0; i < N; ++i) {
                    float4 xa = x4[ulong(tokens[i]) * cols4 + c4];
                    float4 xb = x4[ulong(tokens[i]) * cols4 + c4 + 1u];
                    sum[i][0] += dot(wua, xa) + dot(wub, xb);
                    sum[i][1] += dot(wga, xa) + dot(wgb, xb);
                }
            }
        }
    }
    #pragma clang loop unroll(full)
    for (uint i = 0; i < N; ++i) {
        float up = simd_sum(sum[i][0]), gate = simd_sum(sum[i][1]);
        if (lane == 0u) {
            float v = finish_row(gate, 1.0f) * up;
            bool bad = !isfinite(up) || !isfinite(gate) || !isfinite(v);
            if (bad) resident_error(invalid, 1u << tokens[i]);
            y[ulong(slots[i]) * s.hidden + row] = bad ? 0.0f : v;
        }
    }
}

kernel void resident_gate_up_flex(constant ResidentMoE &s [[buffer(0)]],
                                  constant ResidentPlane *selected [[buffer(1)]],
                                  constant uint *matches [[buffer(2)]],
                                  device const float *x [[buffer(3)]], device float *y [[buffer(4)]],
                                  constant uint &stop [[buffer(5)]],
                                  constant uint &mode [[buffer(6)]], // bit 0: skip_shared, bit 1: use_matches
                                  device atomic_uint *invalid [[buffer(7)]],
                                  uint3 pos [[thread_position_in_grid]],
                                  uint lane [[thread_index_in_simdgroup]]) {
    if (stop) return;
    bool is_shared = (pos.y % (s.k + 1u) == 0u);
    if ((mode & 1u) && is_shared) return;
    uint row = pos.x / 32u;
    if (row >= s.hidden) return;
    ResidentPlane plane = selected[pos.y];
    bool use_q8 = is_shared && ((s.flags & 2u) != 0u);
    bool use_g32 = !is_shared && ((s.flags & 1u) != 0u);
    if (!(mode & 2u)) {
        uint slots[1] = {pos.y};
        resident_gate_up_flex_n<1>(s, plane, use_q8, use_g32, x, y, invalid, slots, row, lane);
        return;
    }
    uint match = matches[pos.y], count = match >> 8, cur = match & 255u;
    if (!count) return;
    if (count == 1u) {
        uint slots[1] = {pos.y};
        resident_gate_up_flex_n<1>(s, plane, use_q8, use_g32, x, y, invalid, slots, row, lane);
    } else if (count == 2u) {
        uint slots[2] = {pos.y, cur};
        resident_gate_up_flex_n<2>(s, plane, use_q8, use_g32, x, y, invalid, slots, row, lane);
    } else if (count == 3u) {
        uint s2 = matches[cur] & 255u;
        uint slots[3] = {pos.y, cur, s2};
        resident_gate_up_flex_n<3>(s, plane, use_q8, use_g32, x, y, invalid, slots, row, lane);
    } else {
        uint s2 = matches[cur] & 255u, s3 = matches[s2] & 255u;
        uint slots[4] = {pos.y, cur, s2, s3};
        resident_gate_up_flex_n<4>(s, plane, use_q8, use_g32, x, y, invalid, slots, row, lane);
    }
}

template <uint N>
inline void resident_down_flex_n(constant ResidentMoE &s, ResidentPlane plane,
                                 bool use_q8, bool use_g32, bool use_q5,
                                 device const float *x, device float *y,
                                 device atomic_uint *invalid,
                                 thread const uint (&slots)[N], uint row_pair, uint lane) {
    uint tokens[N];
    for (uint i = 0; i < N; ++i) tokens[i] = slots[i] / (s.k + 1u);
    uint row = row_pair * 2u;
    uint cols4 = s.hidden >> 2;
    ulong elems = ulong(s.hidden) * s.width;
    device const float4 *x4 = reinterpret_cast<device const float4 *>(x);
    float sum[N][2] = {};

    if (use_q8) {
        uint lg = lane >> 3;
        ulong ps = s.hidden >> 6;
        device const uchar4 *w4 = reinterpret_cast<device const uchar4 *>(plane.down) + ulong(row) * cols4;
        device const ushort *sb = reinterpret_cast<device const ushort *>(reinterpret_cast<device const uchar *>(plane.down) + elems);
        device const ushort *sc = sb + ulong(row) * ps, *bi = sb + elems / 64u + ulong(row) * ps;
        for (uint col = 0; col < s.hidden; col += 256u) {
            uint c4 = (col >> 2) + lane * 2u;
            uint gi = (col >> 6) + lg;
            uchar4 a0 = w4[c4], b0 = w4[c4 + 1u];
            uchar4 a1 = w4[cols4 + c4], b1 = w4[cols4 + c4 + 1u];
            float sc0 = unpack_bf16_1(sc[gi]), bi0 = unpack_bf16_1(bi[gi]);
            float sc1 = unpack_bf16_1(sc[ps + gi]), bi1 = unpack_bf16_1(bi[ps + gi]);
            float4 wa0 = fma(float4(a0), sc0, bi0), wb0 = fma(float4(b0), sc0, bi0);
            float4 wa1 = fma(float4(a1), sc1, bi1), wb1 = fma(float4(b1), sc1, bi1);
            #pragma clang loop unroll(full)
            for (uint i = 0; i < N; ++i) {
                float4 xa = x4[ulong(slots[i]) * cols4 + c4];
                float4 xb = x4[ulong(slots[i]) * cols4 + c4 + 1u];
                sum[i][0] += dot(wa0, xa) + dot(wb0, xb);
                sum[i][1] += dot(wa1, xa) + dot(wb1, xb);
            }
        }
    } else if (use_q5) {
        uint lg = lane >> 3;
        ulong ws = (ulong(s.hidden) >> 5) * 5ul;
        ulong ps = s.hidden >> 6;
        device const uint *words = plane.down + ulong(row) * ws;
        device const ushort *sb = reinterpret_cast<device const ushort *>(plane.down + (elems / 32u) * 5u);
        device const ushort *sc = sb + ulong(row) * ps, *bi = sb + (elems >> 6) + ulong(row) * ps;
        for (uint col = 0; col < s.hidden; col += 256u) {
            uint bit0 = (col + lane * 8u) * 5u;
            uint wi = bit0 >> 5;
            uint sh = bit0 & 31u; // always 0, 8, 16, or 24 -> sh + 40 <= 64
            uint gi = (col >> 6) + lg;
            ulong b0 = (ulong(words[wi]) | (ulong(words[wi + 1u]) << 32)) >> sh;
            ulong b1 = (ulong(words[ws + wi]) | (ulong(words[ws + wi + 1u]) << 32)) >> sh;
            float sc0 = unpack_bf16_1(sc[gi]), bi0 = unpack_bf16_1(bi[gi]);
            float sc1 = unpack_bf16_1(sc[ps + gi]), bi1 = unpack_bf16_1(bi[ps + gi]);
            float4 wa0 = fma(float4(uint(b0) & 31u, uint(b0 >> 5) & 31u, uint(b0 >> 10) & 31u, uint(b0 >> 15) & 31u), sc0, bi0);
            float4 wb0 = fma(float4(uint(b0 >> 20) & 31u, uint(b0 >> 25) & 31u, uint(b0 >> 30) & 31u, uint(b0 >> 35) & 31u), sc0, bi0);
            float4 wa1 = fma(float4(uint(b1) & 31u, uint(b1 >> 5) & 31u, uint(b1 >> 10) & 31u, uint(b1 >> 15) & 31u), sc1, bi1);
            float4 wb1 = fma(float4(uint(b1 >> 20) & 31u, uint(b1 >> 25) & 31u, uint(b1 >> 30) & 31u, uint(b1 >> 35) & 31u), sc1, bi1);
            uint c4 = (col >> 2) + lane * 2u;
            #pragma clang loop unroll(full)
            for (uint i = 0; i < N; ++i) {
                float4 xa = x4[ulong(slots[i]) * cols4 + c4];
                float4 xb = x4[ulong(slots[i]) * cols4 + c4 + 1u];
                sum[i][0] += dot(wa0, xa) + dot(wb0, xb);
                sum[i][1] += dot(wa1, xa) + dot(wb1, xb);
            }
        }
    } else {
        ulong ws = s.hidden >> 3;
        uint gshift = use_g32 ? 5u : 6u;
        uint lg = use_g32 ? (lane >> 2) : (lane >> 3);
        ulong ps = s.hidden >> gshift;
        ulong b_stride = elems >> gshift;
        device const uint *words = plane.down + ulong(row) * ws;
        device const ushort *sb = reinterpret_cast<device const ushort *>(plane.down + elems / 8u);
        device const ushort *sc = sb + ulong(row) * ps, *bi = sb + b_stride + ulong(row) * ps;
        for (uint col = 0; col < s.hidden; col += 256u) {
            uint wi = (col >> 3) + lane;
            uint gi = (col >> gshift) + lg;
            uint p0 = words[wi], p1 = words[ws + wi];
            float sc0 = unpack_bf16_1(sc[gi]), bi0 = unpack_bf16_1(bi[gi]);
            float sc1 = unpack_bf16_1(sc[ps + gi]), bi1 = unpack_bf16_1(bi[ps + gi]);
            float4 wa0 = fma(float4(p0 & 15u, (p0 >> 4) & 15u, (p0 >> 8) & 15u, (p0 >> 12) & 15u), sc0, bi0);
            float4 wb0 = fma(float4((p0 >> 16) & 15u, (p0 >> 20) & 15u, (p0 >> 24) & 15u, p0 >> 28), sc0, bi0);
            float4 wa1 = fma(float4(p1 & 15u, (p1 >> 4) & 15u, (p1 >> 8) & 15u, (p1 >> 12) & 15u), sc1, bi1);
            float4 wb1 = fma(float4((p1 >> 16) & 15u, (p1 >> 20) & 15u, (p1 >> 24) & 15u, p1 >> 28), sc1, bi1);
            uint c4 = (col >> 2) + lane * 2u;
            #pragma clang loop unroll(full)
            for (uint i = 0; i < N; ++i) {
                float4 xa = x4[ulong(slots[i]) * cols4 + c4];
                float4 xb = x4[ulong(slots[i]) * cols4 + c4 + 1u];
                sum[i][0] += dot(wa0, xa) + dot(wb0, xb);
                sum[i][1] += dot(wa1, xa) + dot(wb1, xb);
            }
        }
    }
    #pragma clang loop unroll(full)
    for (uint i = 0; i < N; ++i) {
        sum[i][0] = simd_sum(sum[i][0]);
        sum[i][1] = simd_sum(sum[i][1]);
    }
    if (lane == 0u) {
        for (uint i = 0; i < N; ++i) {
            for (uint r = 0; r < 2u; ++r) {
                float v = sum[i][r];
                if (!isfinite(v)) resident_error(invalid, 1u << tokens[i]);
                y[ulong(slots[i]) * s.width + row + r] = isfinite(v) ? v : 0.0f;
            }
        }
    }
}

kernel void resident_down_flex(constant ResidentMoE &s [[buffer(0)]],
                               constant ResidentPlane *selected [[buffer(1)]],
                               constant uint *matches [[buffer(2)]],
                               device const float *x [[buffer(3)]], device float *y [[buffer(4)]],
                               constant uint &stop [[buffer(5)]],
                               constant uint &use_matches [[buffer(6)]],
                               device atomic_uint *invalid [[buffer(7)]],
                               uint3 pos [[thread_position_in_grid]],
                               uint lane [[thread_index_in_simdgroup]]) {
    if (stop) return;
    uint row_pair = pos.x / 32u;
    if (row_pair * 2u >= s.width) return;
    bool is_shared = (pos.y % (s.k + 1u) == 0u);
    ResidentPlane plane = selected[pos.y];
    bool use_q8 = is_shared && ((s.flags & 2u) != 0u);
    bool use_g32 = !is_shared && ((s.flags & 1u) != 0u);
    bool use_q5 = !is_shared && ((s.flags & 4u) != 0u);
    if (!use_matches) {
        uint slots[1] = {pos.y};
        resident_down_flex_n<1>(s, plane, use_q8, use_g32, use_q5, x, y, invalid, slots, row_pair, lane);
        return;
    }
    uint match = matches[pos.y], count = match >> 8, cur = match & 255u;
    if (!count) return;
    if (count == 1u) {
        uint slots[1] = {pos.y};
        resident_down_flex_n<1>(s, plane, use_q8, use_g32, use_q5, x, y, invalid, slots, row_pair, lane);
    } else if (count == 2u) {
        uint slots[2] = {pos.y, cur};
        resident_down_flex_n<2>(s, plane, use_q8, use_g32, use_q5, x, y, invalid, slots, row_pair, lane);
    } else if (count == 3u) {
        uint s2 = matches[cur] & 255u;
        uint slots[3] = {pos.y, cur, s2};
        resident_down_flex_n<3>(s, plane, use_q8, use_g32, use_q5, x, y, invalid, slots, row_pair, lane);
    } else {
        uint s2 = matches[cur] & 255u, s3 = matches[s2] & 255u;
        uint slots[4] = {pos.y, cur, s2, s3};
        resident_down_flex_n<4>(s, plane, use_q8, use_g32, use_q5, x, y, invalid, slots, row_pair, lane);
    }
}
