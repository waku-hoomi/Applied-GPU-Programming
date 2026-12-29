#pragma once

// Specializations for the FP32 trainer. Keep the original kernels available
// for other shapes and for paired measurements in the same binary.
namespace fp32_forward {
enum Mode { BASE = 0, LN = 1, SM = 2, BOTH = 3 };

inline int mode() {
    static const int selected = []() -> int {
        const char* s = getenv("FWD_MODE");
        if (!s || !strcmp(s, "both")) return BOTH;
        if (!strcmp(s, "base")) return BASE;
        if (!strcmp(s, "ln")) return LN;
        if (!strcmp(s, "sm")) return SM;
        fprintf(stderr, "FWD_MODE must be base, ln, sm or both\n");
        exit(EXIT_FAILURE);
    }();
    return selected;
}

// Each lane owns 6 float4s. Keep x live across both reductions and the
// affine transform. Center before squaring to avoid cancellation.
__global__ void layernorm_cached(float4* __restrict__ out, float* mean, float* rstd,
                                 const float4* __restrict__ in, const float4* weight,
                                 const float4* bias, int rows) {
    auto warp = cg::tiled_partition<32>(cg::this_thread_block());
    int row = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    if (row >= rows) return;
    constexpr int width = 768, packs = width / (32 * 4);
    int lane = warp.thread_rank();
    int offset = row * (width / 4) + lane;
    float4 x[packs];
    float sum = 0.f;
    #pragma unroll
    for (int j = 0; j < packs; ++j) {
        x[j] = in[offset + 32*j];
        float4 v = x[j];
        sum += (v.x + v.y) + (v.z + v.w);
    }
    // A reciprocal approximation can turn a constant row into a nonzero
    // centered signal, which is then amplified by rsqrt(epsilon).
    float m = __fdiv_rn(cg::reduce(warp, sum, cg::plus<float>{}), float(width));
    float ss = 0.f;
    #pragma unroll
    for (int j = 0; j < packs; ++j) {
        float4& v = x[j];
        v.x -= m; v.y -= m; v.z -= m; v.w -= m;
        ss += (v.x*v.x + v.y*v.y) + (v.z*v.z + v.w*v.w);
    }
    float s = rsqrtf(cg::reduce(warp, ss, cg::plus<float>{}) / width + 1e-5f);
    if (lane == 0) {
        if (mean) mean[row] = m;
        if (rstd) rstd[row] = s;
    }
    #pragma unroll
    for (int j = 0; j < packs; ++j) {
        float4 a = weight[lane + 32*j], b = bias[lane + 32*j], v = x[j];
        out[offset + 32*j] = make_float4(s*v.x*a.x + b.x, s*v.y*a.y + b.y,
                                         s*v.z*a.z + b.z, s*v.w*a.w + b.w);
    }
}

// One warp per causal row. Read each live score once, then reuse the
// exponentials for normalization. The masked half stays zero across steps.
template<int T>
__global__ void causal_softmax_cached(float* __restrict__ out, float scale,
                                      const float* __restrict__ in, int rows) {
    auto warp = cg::tiled_partition<32>(cg::this_thread_block());
    int row = ((gridDim.x - 1 - blockIdx.x) * blockDim.x + threadIdx.x) / 32;
    if (row >= rows) return;
    int lane = warp.thread_rank(), last = row % T;
    int offset = row*T + lane;
    float x[T/32];
    float m = -FLT_MAX;
    #pragma unroll
    for (int j = 0; j < T/32; ++j) {
        x[j] = lane + 32*j <= last ? in[offset + 32*j] : -INFINITY;
        m = fmaxf(m, x[j]);
    }
    m = cg::reduce(warp, m, cg::greater<float>{});
    float sum = 0.f;
    #pragma unroll
    for (int j = 0; j < T/32; ++j) {
        x[j] = expf(scale * (x[j] - m));
        sum += x[j];
    }
    float inv = 1.f / cg::reduce(warp, sum, cg::plus<float>{});
    #pragma unroll
    for (int j = 0; j < T/32; ++j) {
        if (lane + 32*j <= last) out[offset + 32*j] = x[j] * inv;
    }
}
} // namespace fp32_forward
