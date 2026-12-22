#include <metal_stdlib>
using namespace metal;

// One 32-lane SIMD group per threadgroup. Shape is shared with the host.
struct Shape {
    uint width, hidden, experts, top_k;
};

struct Route {
    uint expert;
    float probability;
};

kernel void router_logits(device const float4 *input [[buffer(0)]],
                          device const float4 *router [[buffer(1)]],
                          device float *logits [[buffer(4)]],
                          constant Shape &s [[buffer(8)]],
                          uint expert [[threadgroup_position_in_grid]],
                          uint lane [[thread_index_in_simdgroup]]) {
    uint cols = s.width / 4;
    float sum = 0;
    for (uint j = lane; j < cols; j += 32) {
        sum += dot(input[j], router[expert * cols + j]);
    }
    float score = simd_sum(sum);
    if (lane == 0) logits[expert] = score;
}

// Each lane holds at most four candidates. Only the winning lane removes
// a candidate, and ties go to the lowest expert ID. No host readback.
kernel void select_experts(device const float *logits [[buffer(4)]],
                           device Route *routes [[buffer(5)]],
                           constant Shape &s [[buffer(8)]],
                           uint lane [[thread_index_in_simdgroup]]) {
    float scores[4];
    bool invalid = false;
    for (uint i = 0; i < 4; ++i) {
        uint id = 32 * i + lane;
        scores[i] = id < s.experts ? logits[id] : -INFINITY;
        invalid |= id < s.experts && !isfinite(scores[i]);
    }
    // Finite host inputs can still overflow a dot product. Never use an
    // invalid score to form a buffer offset; signal the error via the result.
    if (simd_any(invalid)) {
        if (lane < s.top_k) routes[lane] = Route{0, NAN};
        return;
    }

    float peak = 0, mass = 0;
    uint selected = 0;
    for (uint rank = 0; rank < s.top_k; ++rank) {
        float best = -INFINITY;
        uint id = s.experts;
        for (uint i = 0; i < 4; ++i) {
            if (scores[i] > best) {
                best = scores[i];
                id = 32 * i + lane;
            }
        }
        float score = simd_max(best);
        uint winner = simd_min(best == score ? id : s.experts);
        if (id == winner) scores[id / 32] = -INFINITY;
        if (rank == 0) peak = score;
        if (lane == rank) {
            selected = winner;
            mass = exp(score - peak);
        }
    }
    float denom = simd_sum(mass);
    if (lane < s.top_k) routes[lane] = Route{selected, mass / denom};
}

// Eight adjacent weights per word. Dequantize in registers; no expanded
// weight matrix in unified memory. Four words share a scale.
inline float dot8(uint word, float scale, float4 x0, float4 x1) {
    float4 lo = float4((uint4(word) >> uint4(0, 4, 8, 12)) & 15u) - 8.0f;
    float4 hi = float4((uint4(word) >> uint4(16, 20, 24, 28)) & 15u) - 8.0f;
    return dot(lo * scale, x0) + dot(hi * scale, x1);
}

kernel void gate_up(device const float4 *input [[buffer(0)]],
                    device const uint *codes [[buffer(2)]],
                    device const float *scales [[buffer(3)]],
                    device const Route *routes [[buffer(5)]],
                    device float *activations [[buffer(6)]],
                    constant Shape &s [[buffer(8)]],
                    uint2 group [[threadgroup_position_in_grid]],
                    uint lane [[thread_index_in_simdgroup]]) {
    uint words = s.width / 8;
    uint matrix = s.hidden * words;
    uint base = routes[group.y].expert * 3 * matrix + group.x * words;
    float g = 0, u = 0;
    for (uint j = lane; j < words; j += 32) {
        float4 x0 = input[2 * j], x1 = input[2 * j + 1];
        uint a = base + j, b = a + matrix;
        g += dot8(codes[a], scales[a / 4], x0, x1);
        u += dot8(codes[b], scales[b / 4], x0, x1);
    }
    float gate = simd_sum(g), up = simd_sum(u);
    if (lane == 0) {
        activations[group.y * s.hidden + group.x] = (gate / (1.0f + exp(-gate))) * up;
    }
}

kernel void down_mix(device const uint *codes [[buffer(2)]],
                     device const float *scales [[buffer(3)]],
                     device const Route *routes [[buffer(5)]],
                     device const float4 *activations [[buffer(6)]],
                     device float *output [[buffer(7)]],
                     constant Shape &s [[buffer(8)]],
                     uint row [[threadgroup_position_in_grid]],
                     uint lane [[thread_index_in_simdgroup]]) {
    uint words = s.hidden / 8;
    float sum = 0;
    for (uint k = 0; k < s.top_k; ++k) {
        Route route = routes[k];
        uint base = ((route.expert * 3 + 2) * s.width + row) * words;
        float partial = 0;
        for (uint j = lane; j < words; j += 32) {
            uint x = 2 * (k * words + j);
            partial += dot8(codes[base + j], scales[(base + j) / 4],
                            activations[x], activations[x + 1]);
        }
        sum += route.probability * partial;
    }
    float value = simd_sum(sum);
    if (lane == 0) output[row] = value;
}
