#include "parakeet_tdt.h"

#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cublas_v2.h>
#include <cooperative_groups.h>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cfloat>

namespace cg = cooperative_groups;

namespace {

constexpr int N_LAYERS = 24;
constexpr int D_MODEL = 1024;
constexpr int FFN_DIM = 4096;
constexpr int N_HEADS = 8;
constexpr int D_HEAD = 128;
constexpr int N_MELS = 128;
constexpr int N_FFT = 512;
constexpr int WIN_LEN = 400;
constexpr int HOP_LEN = 160;
constexpr int FREQ_BINS = 257;
constexpr int SUB_CH = 256;
constexpr int PRED_HIDDEN = 640;
constexpr int JOINT_HIDDEN = 640;
constexpr int VOCAB_SIZE = 8192;
constexpr int BLANK_IDX = 8192;
constexpr int NUM_TOKENS_WITH_BLANK = 8193;
constexpr int NUM_DURATIONS = 5;
constexpr int JOINT_OUT = 8198;
constexpr int MAX_SYM_PER_STEP = 10;
constexpr int DECODE_BLOCKS = 32;
constexpr int DECODE_THREADS = 256;

#define CUDA_CHECK(call)                                                        \
    do {                                                                        \
        cudaError_t err = (call);                                               \
        if (err != cudaSuccess) {                                               \
            fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__,       \
                    cudaGetErrorString(err));                                   \
            return -1;                                                          \
        }                                                                       \
    } while (0)

#define CUDA_CHECK_PTR(call)                                                    \
    do {                                                                        \
        cudaError_t err = (call);                                               \
        if (err != cudaSuccess) {                                               \
            fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__,       \
                    cudaGetErrorString(err));                                   \
            return nullptr;                                                     \
        }                                                                       \
    } while (0)

#define CUBLAS_CHECK(call)                                                      \
    do {                                                                        \
        cublasStatus_t _cublas_st = (call);                                     \
        if (_cublas_st != CUBLAS_STATUS_SUCCESS) {                              \
            fprintf(stderr, "cuBLAS error %s:%d: code %d\n", __FILE__, __LINE__, \
                    (int)_cublas_st);                                           \
            return -2;                                                          \
        }                                                                       \
    } while (0)

struct LayerWeights {
    const float* norm_ff1_w;
    const float* norm_ff1_b;
    const __nv_bfloat16* ff1_l1;
    const __nv_bfloat16* ff1_l2;

    const float* norm_att_w;
    const float* norm_att_b;
    const __nv_bfloat16* att_qkv;
    const __nv_bfloat16* att_pos;
    const __nv_bfloat16* att_out;
    const float* att_pos_u;
    const float* att_pos_v;

    const float* norm_conv_w;
    const float* norm_conv_b;
    const __nv_bfloat16* conv_pw1;
    const float* conv_dw_w;
    const float* conv_dw_b;
    const __nv_bfloat16* conv_pw2;

    const float* norm_ff2_w;
    const float* norm_ff2_b;
    const __nv_bfloat16* ff2_l1;
    const __nv_bfloat16* ff2_l2;

    const float* norm_out_w;
    const float* norm_out_b;
};

struct ModelWeights {
    const float* mel_window;
    const float* mel_fb;

    const float* conv0_w;
    const float* conv0_b;
    const float* conv2_w;
    const float* conv2_b;
    const float* conv3_w;
    const float* conv3_b;
    const float* conv5_w;
    const float* conv5_b;
    const float* conv6_w;
    const float* conv6_b;
    const __nv_bfloat16* pre_out_w;
    const float* pre_out_b;

    LayerWeights layers[N_LAYERS];

    const float* dec_embed;
    const __nv_bfloat16* lstm_w_ih_l0;
    const __nv_bfloat16* lstm_w_hh_l0;
    const float* lstm_b_l0;
    const __nv_bfloat16* lstm_w_ih_l1;
    const __nv_bfloat16* lstm_w_hh_l1;
    const float* lstm_b_l1;

    const __nv_bfloat16* joint_enc_w;
    const float* joint_enc_b;
    const __nv_bfloat16* joint_pred_w;
    const float* joint_pred_b;
    const __nv_bfloat16* joint_net_w;
    const float* joint_net_b;
};

// ============================================================================
// Stage 0: Fused GPU Mel Spectrogram (Pre-emphasis -> 512 FFT -> Mel -> Log -> Norm)
// ============================================================================

__device__ __forceinline__ unsigned int bitrev9(unsigned int x) {
    unsigned int r = __brev(x);
    return r >> (32 - 9);
}

// Grid: T_mel blocks, Block: 256 threads (2 elements/thread for 512-point radix-2 FFT)
// Writes log-mel [N_MELS, T_mel] (col-major per mel bin, or row-major [128, T_mel]).
__global__ void mel_stft_log_kernel(
    const float* __restrict__ pcm,
    int num_samples,
    int T_mel,
    const float* __restrict__ window400,
    const float* __restrict__ fb_128x257,
    float* __restrict__ mel_out // [128, T_mel]
) {
    const int t = blockIdx.x;
    const int tid = threadIdx.x; // 0..255
    if (t >= T_mel) return;

    __shared__ float s_re[N_FFT];
    __shared__ float s_im[N_FFT];

    // Load 2 windowed, pre-emphasized samples per thread with center padding (pad = 256)
    // Window of length 400 is centered inside 512: offset 56..455
    const int base = t * HOP_LEN - (N_FFT / 2);
    #pragma unroll
    for (int p = 0; p < 2; ++p) {
        int k = tid + p * 256;
        float w = 0.0f;
        if (k >= 56 && k < 456) {
            w = window400[k - 56];
        }
        float val = 0.0f;
        if (w != 0.0f) {
            int idx = base + k;
            if (idx >= 0 && idx < num_samples) {
                float cur = pcm[idx];
                float prev = (idx > 0) ? pcm[idx - 1] : 0.0f;
                float pe = (idx > 0) ? (cur - 0.97f * prev) : cur;
                val = pe * w;
            }
        }
        unsigned int br = bitrev9((unsigned int)k);
        s_re[br] = val;
        s_im[br] = 0.0f;
    }
    __syncthreads();

    // 9-stage in-place Cooley-Tukey radix-2 FFT (size 512)
    #pragma unroll
    for (int stage = 0; stage < 9; ++stage) {
        int half = 1 << stage;
        int span = half << 1;
        int group = tid >> stage;
        int pos = tid & (half - 1);
        int i0 = group * span + pos;
        int i1 = i0 + half;

        float angle = -6.2831853071795864769f * (float)pos / (float)span;
        float wr, wi;
        __sincosf(angle, &wi, &wr);

        float r0 = s_re[i0], m0 = s_im[i0];
        float r1 = s_re[i1], m1 = s_im[i1];

        float tr = wr * r1 - wi * m1;
        float ti = wr * m1 + wi * r1;

        s_re[i0] = r0 + tr;
        s_im[i0] = m0 + ti;
        s_re[i1] = r0 - tr;
        s_im[i1] = m0 - ti;
        __syncthreads();
    }

    // Power spectrum (257 bins) stored in s_re[0..256]
    // Note: tid 0..255 covers bins 0..255; tid 0 also covers bin 256
    float re = s_re[tid];
    float im = s_im[tid];
    float pow_val = re * re + im * im;
    float pow_256 = 0.0f;
    if (tid == 0) {
        float r256 = s_re[256];
        float m256 = s_im[256];
        pow_256 = r256 * r256 + m256 * m256;
    }
    __syncthreads();
    s_re[tid] = pow_val;
    if (tid == 0) s_re[256] = pow_256;
    __syncthreads();

    // Threads 0..127 compute mel bins 0..127
    if (tid < N_MELS) {
        const float* fb_row = fb_128x257 + tid * FREQ_BINS;
        float acc = 0.0f;
        #pragma unroll 4
        for (int k = 0; k < FREQ_BINS; ++k) {
            acc = fmaf(fb_row[k], s_re[k], acc);
        }
        // log_zero_guard = 2^-24 = 5.960464477539063e-08
        mel_out[tid * T_mel + t] = logf(acc + 5.960464477539063e-8f);
    }
}

// Per-feature normalization (unbiased std over valid frames T_mel) + transpose to [T_mel, 128]
// Also keeps normalized [128, T_mel] in mel_in for debug validation!
// Grid: 128 blocks, Block: 256 threads
__global__ void mel_normalize_transpose_kernel(
    float* __restrict__ mel_128xT,      // [128, T_mel] normalized in-place
    float* __restrict__ mel_Tx128_out,  // [T_mel, 128] output for pre_encode
    int T_mel
) {
    const int m = blockIdx.x;
    const int tid = threadIdx.x;
    float* row = mel_128xT + m * T_mel;

    __shared__ float s_sum[8];

    // Pass 1: mean
    float local_sum = 0.0f;
    for (int t = tid; t < T_mel; t += blockDim.x) {
        local_sum += row[t];
    }
    // Warp reduce
    for (int off = 16; off > 0; off >>= 1) {
        local_sum += __shfl_down_sync(0xffffffff, local_sum, off);
    }
    if ((tid & 31) == 0) s_sum[tid >> 5] = local_sum;
    __syncthreads();
    if (tid < 8) {
        float v = s_sum[tid];
        for (int off = 4; off > 0; off >>= 1) {
            v += __shfl_down_sync(0xff, v, off);
        }
        if (tid == 0) s_sum[0] = v / (float)T_mel;
    }
    __syncthreads();
    float mean = s_sum[0];

    // Pass 2: variance (unbiased: / (T_mel - 1))
    float local_var = 0.0f;
    for (int t = tid; t < T_mel; t += blockDim.x) {
        float d = row[t] - mean;
        local_var += d * d;
    }
    for (int off = 16; off > 0; off >>= 1) {
        local_var += __shfl_down_sync(0xffffffff, local_var, off);
    }
    if ((tid & 31) == 0) s_sum[tid >> 5] = local_var;
    __syncthreads();
    if (tid < 8) {
        float v = s_sum[tid];
        for (int off = 4; off > 0; off >>= 1) {
            v += __shfl_down_sync(0xff, v, off);
        }
        if (tid == 0) {
            float denom = (T_mel > 1) ? (float)(T_mel - 1) : 1.0f;
            s_sum[0] = 1.0f / (sqrtf(v / denom) + 1e-5f);
        }
    }
    __syncthreads();
    float inv_std = s_sum[0];

    for (int t = tid; t < T_mel; t += blockDim.x) {
        float norm_v = (row[t] - mean) * inv_std;
        row[t] = norm_v;
        mel_Tx128_out[t * N_MELS + m] = norm_v;
    }
}

// ============================================================================
// Stage 1: FastConformer 8x ConvSubsampling (dw_striding) + RelPositionalEncoding
// ============================================================================

// Conv0: [1, T_in, 128] -> [256, T1, 64], k=3x3, s=2, p=1 + bias + ReLU
// Output layout: [C=256, T1, F1=64] (NCHW)
__global__ void conv2d_in1_s2_relu_kernel(
    const float* __restrict__ in_TF,     // [T_in, F_in=128]
    const float* __restrict__ w,         // [256, 1, 3, 3]
    const float* __restrict__ b,         // [256]
    float* __restrict__ out_CTF,         // [256, T_out, 64]
    int T_in, int F_in, int T_out, int F_out
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = SUB_CH * T_out * F_out;
    if (idx >= total) return;

    int fo = idx % F_out;
    int tmp = idx / F_out;
    int to = tmp % T_out;
    int c = tmp / T_out;

    const float* wc = w + c * 9;
    float acc = b[c];
    int ti_base = to * 2 - 1;
    int fi_base = fo * 2 - 1;

    #pragma unroll
    for (int kt = 0; kt < 3; ++kt) {
        int ti = ti_base + kt;
        if (ti >= 0 && ti < T_in) {
            const float* row = in_TF + ti * F_in;
            #pragma unroll
            for (int kf = 0; kf < 3; ++kf) {
                int fi = fi_base + kf;
                if (fi >= 0 && fi < F_in) {
                    acc = fmaf(row[fi], wc[kt * 3 + kf], acc);
                }
            }
        }
    }
    out_CTF[idx] = fmaxf(acc, 0.0f);
}

// Depthwise Conv2d: [256, T_in, F_in] -> [256, T_out, F_out], k=3x3, s=2, p=1 + bias
__global__ void conv2d_dw256_s2_kernel(
    const float* __restrict__ in_CTF,
    const float* __restrict__ w,     // [256, 3, 3]
    const float* __restrict__ b,     // [256]
    float* __restrict__ out_CTF,
    int T_in, int F_in, int T_out, int F_out
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = SUB_CH * T_out * F_out;
    if (idx >= total) return;

    int fo = idx % F_out;
    int tmp = idx / F_out;
    int to = tmp % T_out;
    int c = tmp / T_out;

    const float* in_c = in_CTF + c * (T_in * F_in);
    const float* wc = w + c * 9;
    float acc = b[c];
    int ti_base = to * 2 - 1;
    int fi_base = fo * 2 - 1;

    #pragma unroll
    for (int kt = 0; kt < 3; ++kt) {
        int ti = ti_base + kt;
        if (ti >= 0 && ti < T_in) {
            const float* row = in_c + ti * F_in;
            #pragma unroll
            for (int kf = 0; kf < 3; ++kf) {
                int fi = fi_base + kf;
                if (fi >= 0 && fi < F_in) {
                    acc = fmaf(row[fi], wc[kt * 3 + kf], acc);
                }
            }
        }
    }
    out_CTF[idx] = acc;
}

// Add channel bias + ReLU to [256, S] tensor (after 1x1 conv GEMM)
__global__ void add_bias_relu_chw_kernel(
    float* __restrict__ data,
    const float* __restrict__ bias,
    int C, int S
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = C * S;
    if (idx >= total) return;
    int c = idx / S;
    float v = data[idx] + bias[c];
    data[idx] = fmaxf(v, 0.0f);
}

// Fuse bias + ReLU + transpose [C=256, T3, F3=16] -> [T3, 256*16=4096] BF16 for pre_encode.out!
__global__ void pre_encode_pack_bf16_kernel(
    const float* __restrict__ in_CTF, // [256, T3, 16]
    const float* __restrict__ bias,   // [256]
    __nv_bfloat16* __restrict__ out_TCF, // [T3, 256 * 16]
    int T3
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = SUB_CH * T3 * 16;
    if (idx >= total) return;

    int f = idx & 15;
    int tmp = idx >> 4;
    int t = tmp % T3;
    int c = tmp / T3;

    float v = fmaxf(in_CTF[idx] + bias[c], 0.0f);
    out_TCF[t * 4096 + c * 16 + f] = __float2bfloat16(v);
}

// Add bias [D] to [T, D] FP32 tensor
__global__ void add_row_bias_f32_kernel(
    float* __restrict__ data,
    const float* __restrict__ bias,
    int T, int D
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = T * D;
    if (idx >= total) return;
    int d = idx % D;
    data[idx] += bias[d];
}

// RelPositionalEncoding: generates [2*T-1, 1024] in BF16 (and optional FP32 copy for debug)
// pos[k] corresponds to p = (T - 1) - k: [sin(p * div), cos(p * div), ...]
__global__ void rel_pos_emb_kernel(
    __nv_bfloat16* __restrict__ out_bf16,
    int T
) {
    int k = blockIdx.x;       // 0 .. 2*T - 2
    int d2 = threadIdx.x;     // 0 .. 511 (pair index -> dims 2*d2, 2*d2+1)
    int pos_len = 2 * T - 1;
    if (k >= pos_len || d2 >= D_MODEL / 2) return;

    float p = (float)((T - 1) - k);
    float div_term = expf(-9.210340371976184f * (float)(2 * d2) / (float)D_MODEL);
    float angle = p * div_term;
    float s, c;
    __sincosf(angle, &s, &c);

    __nv_bfloat16* row = out_bf16 + k * D_MODEL;
    row[2 * d2] = __float2bfloat16(s);
    row[2 * d2 + 1] = __float2bfloat16(c);
}

// ============================================================================
// Stage 2: FastConformer Fused Kernels
// ============================================================================

// Warp-parallel LayerNorm [T, 1024] FP32 -> BF16 (Block = 256 threads, 4 elems/thread)
__global__ void layernorm_f32_to_bf16_kernel(
    const float* __restrict__ x,
    const float* __restrict__ w,
    const float* __restrict__ b,
    __nv_bfloat16* __restrict__ out,
    int T
) {
    const int t = blockIdx.x;
    const int tid = threadIdx.x; // 0..255
    if (t >= T) return;

    const float* xrow = x + t * D_MODEL;
    __nv_bfloat16* orow = out + t * D_MODEL;

    // Vectorized float4 load (256 threads * 4 = 1024)
    float4 v = reinterpret_cast<const float4*>(xrow)[tid];
    float sum = v.x + v.y + v.z + v.w;

    __shared__ float s_buf[8];
    for (int off = 16; off > 0; off >>= 1) sum += __shfl_down_sync(0xffffffff, sum, off);
    if ((tid & 31) == 0) s_buf[tid >> 5] = sum;
    __syncthreads();
    if (tid < 8) {
        float s = s_buf[tid];
        for (int off = 4; off > 0; off >>= 1) s += __shfl_down_sync(0xff, s, off);
        if (tid == 0) s_buf[0] = s / (float)D_MODEL;
    }
    __syncthreads();
    float mean = s_buf[0];

    float d0 = v.x - mean, d1 = v.y - mean, d2 = v.z - mean, d3 = v.w - mean;
    float var = d0 * d0 + d1 * d1 + d2 * d2 + d3 * d3;
    for (int off = 16; off > 0; off >>= 1) var += __shfl_down_sync(0xffffffff, var, off);
    if ((tid & 31) == 0) s_buf[tid >> 5] = var;
    __syncthreads();
    if (tid < 8) {
        float s = s_buf[tid];
        for (int off = 4; off > 0; off >>= 1) s += __shfl_down_sync(0xff, s, off);
        if (tid == 0) s_buf[0] = rsqrtf(s / (float)D_MODEL + 1e-5f);
    }
    __syncthreads();
    float rstd = s_buf[0];

    float4 w4 = reinterpret_cast<const float4*>(w)[tid];
    float4 b4 = reinterpret_cast<const float4*>(b)[tid];

    __nv_bfloat162 o0 = __floats2bfloat162_rn(d0 * rstd * w4.x + b4.x, d1 * rstd * w4.y + b4.y);
    __nv_bfloat162 o1 = __floats2bfloat162_rn(d2 * rstd * w4.z + b4.z, d3 * rstd * w4.w + b4.w);
    __nv_bfloat162* orow2 = reinterpret_cast<__nv_bfloat162*>(orow);
    orow2[tid * 2] = o0;
    orow2[tid * 2 + 1] = o1;
}

// Warp-parallel LayerNorm [T, 1024] FP32 in-place (for norm_out)
__global__ void layernorm_f32_inplace_kernel(
    float* __restrict__ x,
    const float* __restrict__ w,
    const float* __restrict__ b,
    int T
) {
    const int t = blockIdx.x;
    const int tid = threadIdx.x;
    if (t >= T) return;

    float4* xrow4 = reinterpret_cast<float4*>(x + t * D_MODEL);
    float4 v = xrow4[tid];
    float sum = v.x + v.y + v.z + v.w;

    __shared__ float s_buf[8];
    for (int off = 16; off > 0; off >>= 1) sum += __shfl_down_sync(0xffffffff, sum, off);
    if ((tid & 31) == 0) s_buf[tid >> 5] = sum;
    __syncthreads();
    if (tid < 8) {
        float s = s_buf[tid];
        for (int off = 4; off > 0; off >>= 1) s += __shfl_down_sync(0xff, s, off);
        if (tid == 0) s_buf[0] = s / (float)D_MODEL;
    }
    __syncthreads();
    float mean = s_buf[0];

    float d0 = v.x - mean, d1 = v.y - mean, d2 = v.z - mean, d3 = v.w - mean;
    float var = d0 * d0 + d1 * d1 + d2 * d2 + d3 * d3;
    for (int off = 16; off > 0; off >>= 1) var += __shfl_down_sync(0xffffffff, var, off);
    if ((tid & 31) == 0) s_buf[tid >> 5] = var;
    __syncthreads();
    if (tid < 8) {
        float s = s_buf[tid];
        for (int off = 4; off > 0; off >>= 1) s += __shfl_down_sync(0xff, s, off);
        if (tid == 0) s_buf[0] = rsqrtf(s / (float)D_MODEL + 1e-5f);
    }
    __syncthreads();
    float rstd = s_buf[0];

    float4 w4 = reinterpret_cast<const float4*>(w)[tid];
    float4 b4 = reinterpret_cast<const float4*>(b)[tid];

    float4 out4;
    out4.x = d0 * rstd * w4.x + b4.x;
    out4.y = d1 * rstd * w4.y + b4.y;
    out4.z = d2 * rstd * w4.z + b4.z;
    out4.w = d3 * rstd * w4.w + b4.w;
    xrow4[tid] = out4;
}

// Vectorized in-place SiLU (Swish) on BF16 tensor (2 elems/thread)
__global__ void silu_bf16_inplace_kernel(__nv_bfloat16* __restrict__ data, int n) {
    int i2 = blockIdx.x * blockDim.x + threadIdx.x;
    int idx = i2 * 2;
    if (idx + 1 < n) {
        __nv_bfloat162 v = reinterpret_cast<__nv_bfloat162*>(data)[i2];
        float x = __bfloat162float(v.x);
        float y = __bfloat162float(v.y);
        x = x / (1.0f + expf(-x));
        y = y / (1.0f + expf(-y));
        reinterpret_cast<__nv_bfloat162*>(data)[i2] = __floats2bfloat162_rn(x, y);
    } else if (idx < n) {
        float x = __bfloat162float(data[idx]);
        data[idx] = __float2bfloat16(x / (1.0f + expf(-x)));
    }
}

// Vectorized residual add: dst_f32[i] += scale * bf16_to_f32(src_bf16[i])
__global__ void residual_add_scale_kernel(
    float* __restrict__ dst_f32,
    const __nv_bfloat16* __restrict__ src_bf16,
    float scale,
    int n
) {
    int i2 = blockIdx.x * blockDim.x + threadIdx.x;
    int idx = i2 * 2;
    if (idx + 1 < n) {
        __nv_bfloat162 s = reinterpret_cast<const __nv_bfloat162*>(src_bf16)[i2];
        float2 d = reinterpret_cast<float2*>(dst_f32)[i2];
        d.x = fmaf(scale, __bfloat162float(s.x), d.x);
        d.y = fmaf(scale, __bfloat162float(s.y), d.y);
        reinterpret_cast<float2*>(dst_f32)[i2] = d;
    } else if (idx < n) {
        dst_f32[idx] = fmaf(scale, __bfloat162float(src_bf16[idx]), dst_f32[idx]);
    }
}

// Convert FP32 -> BF16
__global__ void f32_to_bf16_kernel(
    const float* __restrict__ src,
    __nv_bfloat16* __restrict__ dst,
    int n
) {
    int i2 = blockIdx.x * blockDim.x + threadIdx.x;
    int idx = i2 * 2;
    if (idx + 1 < n) {
        float2 f = reinterpret_cast<const float2*>(src)[i2];
        reinterpret_cast<__nv_bfloat162*>(dst)[i2] = __floats2bfloat162_rn(f.x, f.y);
    } else if (idx < n) {
        dst[idx] = __float2bfloat16(src[idx]);
    }
}

// Hand-tuned Fused Relative-Positional Multi-Head Attention (FlashAttention-style online softmax)
// Inputs:
//   qkv: [T, 3 * 1024] BF16 (row t has Q[0..1024), K[1024..2048), V[2048..3072))
//   pos: [2*T-1, 1024] BF16 (linear_pos(pos_emb))
//   pos_u, pos_v: [8, 128] FP32
// Output:
//   out: [T, 1024] BF16
// Grid: (T, N_HEADS=8), Block: 128 threads (1 thread per d_head=128)
__global__ void fused_rel_pos_attn_kernel(
    const __nv_bfloat16* __restrict__ qkv,
    const __nv_bfloat16* __restrict__ pos,
    const float* __restrict__ pos_u,
    const float* __restrict__ pos_v,
    __nv_bfloat16* __restrict__ out,
    int T
) {
    const int i = blockIdx.x; // query frame 0..T-1
    const int h = blockIdx.y; // head 0..7
    const int d = threadIdx.x; // 0..127
    if (i >= T || h >= N_HEADS) return;

    const int head_off = h * D_HEAD + d;
    const float q_val = __bfloat162float(qkv[i * (3 * D_MODEL) + head_off]);
    const float q_u = q_val + pos_u[head_off];
    const float q_v = q_val + pos_v[head_off];
    const float inv_sqrt_d = 0.08838834764831845f; // 1 / sqrt(128)

    __shared__ float s_warp[4];

    float m_max = -FLT_MAX;
    float l_sum = 0.0f;
    float acc = 0.0f;

    const int warp_id = d >> 5;
    const int lane_id = d & 31;

    for (int j = 0; j < T; ++j) {
        const __nv_bfloat16* kv_row = qkv + j * (3 * D_MODEL);
        const float k_val = __bfloat162float(kv_row[D_MODEL + head_off]);
        const int pos_idx = (T - 1) - i + j;
        const float p_val = __bfloat162float(pos[pos_idx * D_MODEL + head_off]);

        float dot = fmaf(q_u, k_val, q_v * p_val);
        // Warp reduction
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            dot += __shfl_xor_sync(0xffffffff, dot, off);
        }
        if (lane_id == 0) s_warp[warp_id] = dot;
        __syncthreads();

        float score = (s_warp[0] + s_warp[1] + s_warp[2] + s_warp[3]) * inv_sqrt_d;
        __syncthreads();

        // Online softmax update
        float m_new = fmaxf(m_max, score);
        float alpha = expf(m_max - m_new);
        float p_weight = expf(score - m_new);
        l_sum = fmaf(l_sum, alpha, p_weight);

        const float v_val = __bfloat162float(kv_row[2 * D_MODEL + head_off]);
        acc = fmaf(acc, alpha, p_weight * v_val);
        m_max = m_new;
    }

    out[i * D_MODEL + head_off] = __float2bfloat16(acc / l_sum);
}

// GLU: [T, 2048] BF16 -> [T, 1024] FP32 (coalesced over C=1024)
__global__ void glu_bf16_to_f32_kernel(
    const __nv_bfloat16* __restrict__ in_pw1, // [T, 2048]
    float* __restrict__ out_glu,              // [T, 1024]
    int T
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = T * D_MODEL;
    if (idx >= total) return;
    int t = idx / D_MODEL;
    int c = idx % D_MODEL;
    const __nv_bfloat16* row = in_pw1 + t * (2 * D_MODEL);
    float a = __bfloat162float(row[c]);
    float b = __bfloat162float(row[c + D_MODEL]);
    out_glu[idx] = a / (1.0f + expf(-b));
}

// Fused DepthwiseConv1d(k=9, pad=4) + Pre-Folded BatchNorm + Swish -> BF16
// Input: [T, 1024] FP32, Output: [T, 1024] BF16
__global__ void dwconv1d_k9_bn_swish_bf16_kernel(
    const float* __restrict__ in_glu, // [T, 1024]
    const float* __restrict__ dw_w,   // [1024, 9] (BN folded)
    const float* __restrict__ dw_b,   // [1024] (BN folded)
    __nv_bfloat16* __restrict__ out,  // [T, 1024]
    int T
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = T * D_MODEL;
    if (idx >= total) return;

    int t = idx / D_MODEL;
    int c = idx % D_MODEL;
    const float* wc = dw_w + c * 9;
    float acc = dw_b[c];

    #pragma unroll
    for (int k = 0; k < 9; ++k) {
        int ti = t + k - 4;
        if (ti >= 0 && ti < T) {
            acc = fmaf(in_glu[ti * D_MODEL + c], wc[k], acc);
        }
    }
    // Swish
    float y = acc / (1.0f + expf(-acc));
    out[idx] = __float2bfloat16(y);
}

// ============================================================================
// Stage 4: Single-Launch Cooperative GPU-Resident TDT Greedy Decode Kernel
// ============================================================================

struct TdtDecodeScratch {
    float* h0;             // [640]
    float* c0;             // [640]
    float* h1;             // [640]
    float* c1;             // [640]
    float* gates;          // [2560]
    float* pred;           // [640]
    float* hj;             // [640]
    float* blk_tok_val;    // [DECODE_BLOCKS]
    int32_t* blk_tok_idx;  // [DECODE_BLOCKS]
    float* blk_dur_val;    // [DECODE_BLOCKS]
    int32_t* blk_dur_idx;  // [DECODE_BLOCKS]
    int32_t* ctrl;         // [6]: 0=t, 1=sym, 2=y, 3=need_pred, 4=out_count, 5=done
    ParakeetEmittedToken* out_tokens;
    int max_out_tokens;
};

__device__ __forceinline__ float sigmoidf_fast(float x) {
    return 1.0f / (1.0f + expf(-x));
}

// Warp-vectorized BF16 dot product of length 640 (32 threads * 20 elems = 10 bfloat162 per thread)
__device__ __forceinline__ float dot640_bf16_f32(
    const __nv_bfloat16* __restrict__ w_row,
    const float* __restrict__ x,
    int lane
) {
    const __nv_bfloat162* w2 = reinterpret_cast<const __nv_bfloat162*>(w_row);
    const float2* x2 = reinterpret_cast<const float2*>(x);
    float acc = 0.0f;
    #pragma unroll
    for (int k = lane; k < 320; k += 32) {
        __nv_bfloat162 wv = w2[k];
        float2 xv = x2[k];
        acc = fmaf(__bfloat162float(wv.x), xv.x, acc);
        acc = fmaf(__bfloat162float(wv.y), xv.y, acc);
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        acc += __shfl_down_sync(0xffffffff, acc, off);
    }
    return acc;
}

// Single cooperative kernel running the ENTIRE TDT greedy decode loop on-device!
// Grid: DECODE_BLOCKS (128), Block: DECODE_THREADS (256 = 8 warps/block -> 1024 warps total!)
__global__ void tdt_greedy_decode_cooperative_kernel(
    const float* __restrict__ jenc,         // [T, 640]
    int T,
    const float* __restrict__ dec_embed,    // [8193, 640]
    const __nv_bfloat16* __restrict__ w_ih_l0, // [2560, 640]
    const __nv_bfloat16* __restrict__ w_hh_l0, // [2560, 640]
    const float* __restrict__ b_l0,         // [2560]
    const __nv_bfloat16* __restrict__ w_ih_l1, // [2560, 640]
    const __nv_bfloat16* __restrict__ w_hh_l1, // [2560, 640]
    const float* __restrict__ b_l1,         // [2560]
    const __nv_bfloat16* __restrict__ w_pred,  // [640, 640]
    const float* __restrict__ b_pred,       // [640]
    const __nv_bfloat16* __restrict__ w_jnet,  // [8198, 640]
    const float* __restrict__ b_jnet,       // [8198]
    TdtDecodeScratch s
) {
    cg::grid_group grid = cg::this_grid();
    const int bid = blockIdx.x;
    const int tid = threadIdx.x;
    const int gtid = bid * blockDim.x + tid;
    const int warp_in_block = tid >> 5;
    const int lane = tid & 31;
    const int global_warp = bid * 8 + warp_in_block; // 0..1023
    const int total_warps = DECODE_BLOCKS * 8;       // 1024

    // Initialize state
    if (gtid < PRED_HIDDEN) {
        s.h0[gtid] = 0.0f;
        s.c0[gtid] = 0.0f;
        s.h1[gtid] = 0.0f;
        s.c1[gtid] = 0.0f;
    }
    if (gtid == 0) {
        s.ctrl[0] = 0;         // t
        s.ctrl[1] = 0;         // sym
        s.ctrl[2] = BLANK_IDX; // y
        s.ctrl[3] = 1;         // need_pred_update
        s.ctrl[4] = 0;         // out_count
        s.ctrl[5] = (T <= 0) ? 1 : 0; // done
    }
    grid.sync();

    __shared__ float s_tok_val[8];
    __shared__ int32_t s_tok_idx[8];
    __shared__ float s_dur_val[8];
    __shared__ int32_t s_dur_idx[8];

    while (s.ctrl[5] == 0) {
        int t = s.ctrl[0];
        int need_pred = s.ctrl[3];

        if (need_pred) {
            int y = s.ctrl[2];
            const float* emb_row = dec_embed + y * PRED_HIDDEN;

            // LSTM Layer 0: 2560 gate rows across 1024 warps (2-3 rows per warp)
            for (int row = global_warp; row < 4 * PRED_HIDDEN; row += total_warps) {
                float acc = dot640_bf16_f32(w_ih_l0 + row * PRED_HIDDEN, emb_row, lane)
                          + dot640_bf16_f32(w_hh_l0 + row * PRED_HIDDEN, s.h0, lane);
                if (lane == 0) {
                    s.gates[row] = acc + b_l0[row];
                }
            }
            grid.sync();

            // Update c0, h0
            if (gtid < PRED_HIDDEN) {
                float gi = sigmoidf_fast(s.gates[gtid]);
                float gf = sigmoidf_fast(s.gates[PRED_HIDDEN + gtid]);
                float gg = tanhf(s.gates[2 * PRED_HIDDEN + gtid]);
                float go = sigmoidf_fast(s.gates[3 * PRED_HIDDEN + gtid]);
                float c_new = fmaf(gf, s.c0[gtid], gi * gg);
                s.c0[gtid] = c_new;
                s.h0[gtid] = go * tanhf(c_new);
            }
            grid.sync();

            // LSTM Layer 1: 2560 gate rows
            for (int row = global_warp; row < 4 * PRED_HIDDEN; row += total_warps) {
                float acc = dot640_bf16_f32(w_ih_l1 + row * PRED_HIDDEN, s.h0, lane)
                          + dot640_bf16_f32(w_hh_l1 + row * PRED_HIDDEN, s.h1, lane);
                if (lane == 0) {
                    s.gates[row] = acc + b_l1[row];
                }
            }
            grid.sync();

            // Update c1, h1
            if (gtid < PRED_HIDDEN) {
                float gi = sigmoidf_fast(s.gates[gtid]);
                float gf = sigmoidf_fast(s.gates[PRED_HIDDEN + gtid]);
                float gg = tanhf(s.gates[2 * PRED_HIDDEN + gtid]);
                float go = sigmoidf_fast(s.gates[3 * PRED_HIDDEN + gtid]);
                float c_new = fmaf(gf, s.c1[gtid], gi * gg);
                s.c1[gtid] = c_new;
                s.h1[gtid] = go * tanhf(c_new);
            }
            grid.sync();

            // Joint Predictor projection: 640 rows
            for (int row = global_warp; row < JOINT_HIDDEN; row += total_warps) {
                float acc = dot640_bf16_f32(w_pred + row * PRED_HIDDEN, s.h1, lane);
                if (lane == 0) {
                    s.pred[row] = acc + b_pred[row];
                }
            }
            grid.sync();
        }

        // Compute joint hidden: hj = ReLU(jenc[t] + pred)
        if (gtid < JOINT_HIDDEN) {
            s.hj[gtid] = fmaxf(0.0f, jenc[t * JOINT_HIDDEN + gtid] + s.pred[gtid]);
        }
        grid.sync();

        // Joint Net (8198 x 640) + fused argmax over tokens [0..8193) and durations [8193..8198)
        float w_best_tok = -FLT_MAX;
        int32_t w_best_tok_idx = BLANK_IDX;
        float w_best_dur = -FLT_MAX;
        int32_t w_best_dur_idx = 0;

        for (int row = global_warp; row < JOINT_OUT; row += total_warps) {
            float acc = dot640_bf16_f32(w_jnet + row * JOINT_HIDDEN, s.hj, lane);
            if (lane == 0) {
                float logit = acc + b_jnet[row];
                if (row < NUM_TOKENS_WITH_BLANK) {
                    if (logit > w_best_tok) {
                        w_best_tok = logit;
                        w_best_tok_idx = row;
                    }
                } else {
                    if (logit > w_best_dur) {
                        w_best_dur = logit;
                        w_best_dur_idx = row - NUM_TOKENS_WITH_BLANK;
                    }
                }
            }
        }

        if (lane == 0) {
            s_tok_val[warp_in_block] = w_best_tok;
            s_tok_idx[warp_in_block] = w_best_tok_idx;
            s_dur_val[warp_in_block] = w_best_dur;
            s_dur_idx[warp_in_block] = w_best_dur_idx;
        }
        __syncthreads();

        if (tid == 0) {
            float b_tv = s_tok_val[0];
            int32_t b_ti = s_tok_idx[0];
            float b_dv = s_dur_val[0];
            int32_t b_di = s_dur_idx[0];
            #pragma unroll
            for (int w = 1; w < 8; ++w) {
                if (s_tok_val[w] > b_tv) { b_tv = s_tok_val[w]; b_ti = s_tok_idx[w]; }
                if (s_dur_val[w] > b_dv) { b_dv = s_dur_val[w]; b_di = s_dur_idx[w]; }
            }
            s.blk_tok_val[bid] = b_tv;
            s.blk_tok_idx[bid] = b_ti;
            s.blk_dur_val[bid] = b_dv;
            s.blk_dur_idx[bid] = b_di;
        }
        grid.sync();

        // Block 0 thread 0 reduces across DECODE_BLOCKS=128 and updates TDT state machine
        if (gtid == 0) {
            float g_tv = s.blk_tok_val[0];
            int32_t best_k = s.blk_tok_idx[0];
            float g_dv = s.blk_dur_val[0];
            int32_t best_d = s.blk_dur_idx[0];
            for (int b = 1; b < DECODE_BLOCKS; ++b) {
                if (s.blk_tok_val[b] > g_tv) { g_tv = s.blk_tok_val[b]; best_k = s.blk_tok_idx[b]; }
                if (s.blk_dur_val[b] > g_dv) { g_dv = s.blk_dur_val[b]; best_d = s.blk_dur_idx[b]; }
            }
            // durations = [0, 1, 2, 3, 4] -> dur == best_d
            int dur = best_d;
            int sym = s.ctrl[1];

            if (best_k == BLANK_IDX) {
                t += (dur > 0) ? dur : 1;
                sym = 0;
                s.ctrl[3] = 0; // no pred update on blank
            } else {
                int cnt = s.ctrl[4];
                if (cnt < s.max_out_tokens) {
                    s.out_tokens[cnt].token_id = best_k;
                    s.out_tokens[cnt].frame = t;
                    s.out_tokens[cnt].duration = dur;
                    s.ctrl[4] = cnt + 1;
                }
                s.ctrl[2] = best_k; // y = k
                s.ctrl[3] = 1;      // need_pred_update = true
                if (dur > 0) {
                    t += dur;
                    sym = 0;
                } else {
                    sym += 1;
                    if (sym >= MAX_SYM_PER_STEP) {
                        t += 1;
                        sym = 0;
                    }
                }
            }
            s.ctrl[0] = t;
            s.ctrl[1] = sym;
            if (t >= T) {
                s.ctrl[5] = 1;
            }
        }
        grid.sync();
    }
}

// Helper: Row-major BF16 GEMM: C [M, N] = A [M, K] @ B [N, K]^T
static inline cublasStatus_t gemm_bf16(
    cublasHandle_t cublas,
    int M, int N, int K,
    const __nv_bfloat16* A,
    const __nv_bfloat16* B,
    void* C,
    cudaDataType_t c_type
) {
    float alpha = 1.0f;
    float beta = 0.0f;
    return cublasGemmEx(
        cublas,
        CUBLAS_OP_T, CUBLAS_OP_N,
        N, M, K,
        &alpha,
        B, CUDA_R_16BF, K,
        A, CUDA_R_16BF, K,
        &beta,
        C, c_type, N,
        CUBLAS_COMPUTE_32F,
        CUBLAS_GEMM_DEFAULT_TENSOR_OP
    );
}

// Helper: Row-major FP32 GEMM for small 1x1 convs: Y [C_out, S] = W [C_out, C_in] @ X [C_in, S]
// In col-major: Y^T [S, C_out] = X^T [S, C_in] @ W^T [C_in, C_out]
static inline cublasStatus_t gemm_f32_nn(
    cublasHandle_t cublas,
    int C_out, int S, int C_in,
    const float* W,
    const float* X,
    float* Y
) {
    float alpha = 1.0f;
    float beta = 0.0f;
    return cublasSgemm(
        cublas,
        CUBLAS_OP_N, CUBLAS_OP_N,
        S, C_out, C_in,
        &alpha,
        X, S,
        W, C_in,
        &beta,
        Y, S
    );
}

} // namespace

struct ParakeetCudaHandle {
    int device_id;
    uint8_t* d_weights_blob;
    size_t weights_blob_bytes;
    ModelWeights w;
};

struct ParakeetCudaStream {
    ParakeetCudaHandle* handle;
    cudaStream_t stream;
    cublasHandle_t cublas;
    int max_pcm_samples;
    int max_mel_frames;
    int max_enc_frames;

    // Preallocated GPU scratch buffers (zero malloc per request!)
    float* d_pcm;
    float* d_mel_128xT;
    float* d_mel_Tx128;

    float* d_sub0;  // [256, T1, 64]
    float* d_sub1;  // [256, T2, 32]
    float* d_sub2;  // [256, T2, 32]
    float* d_sub3;  // [256, T3, 16]
    float* d_sub4;  // [256, T3, 16]
    __nv_bfloat16* d_pre_pack; // [T3, 4096]

    float* d_x;            // [T, 1024] FP32 residual stream
    __nv_bfloat16* d_norm; // [T, 1024]
    __nv_bfloat16* d_ff;   // [T, 4096]
    __nv_bfloat16* d_tmp;  // [T, 1024]
    __nv_bfloat16* d_qkv;  // [T, 3072]
    __nv_bfloat16* d_pos_emb; // [2*T-1, 1024]
    __nv_bfloat16* d_pos;  // [2*T-1, 1024]
    __nv_bfloat16* d_attn; // [T, 1024]
    __nv_bfloat16* d_pw1;  // [T, 2048]
    float* d_glu;          // [T, 1024]
    __nv_bfloat16* d_conv; // [T, 1024]

    float* d_jenc;         // [T, 640]

    // Debug snapshots (optional, tiny)
    float* d_dbg_pre;      // [T, 1024]
    float* d_dbg_l0;       // [T, 1024]
    int last_mel_frames;
    int last_enc_frames;

    TdtDecodeScratch dec;
    int max_out_tokens;

    cudaEvent_t ev0, ev1, ev2, ev3, ev4, ev5;
};

extern "C" {

ParakeetCudaHandle* parakeet_cuda_create(
    int device_id,
    const uint8_t* weights_blob,
    size_t weights_blob_bytes,
    const uint64_t* tensor_offsets,
    size_t num_tensors
) {
    if (num_tensors != 579) {
        fprintf(stderr, "parakeet_cuda_create: expected 579 tensors, got %zu\n", num_tensors);
        return nullptr;
    }
    CUDA_CHECK_PTR(cudaSetDevice(device_id));

    auto* h = new ParakeetCudaHandle();
    h->device_id = device_id;
    h->weights_blob_bytes = weights_blob_bytes;
    CUDA_CHECK_PTR(cudaMalloc(&h->d_weights_blob, weights_blob_bytes));
    CUDA_CHECK_PTR(cudaMemcpy(h->d_weights_blob, weights_blob, weights_blob_bytes, cudaMemcpyHostToDevice));

    auto ptr_f32 = [&](size_t idx) -> const float* {
        return reinterpret_cast<const float*>(h->d_weights_blob + tensor_offsets[idx]);
    };
    auto ptr_bf16 = [&](size_t idx) -> const __nv_bfloat16* {
        return reinterpret_cast<const __nv_bfloat16*>(h->d_weights_blob + tensor_offsets[idx]);
    };

    size_t idx = 0;
    h->w.mel_window = ptr_f32(idx++);
    h->w.mel_fb     = ptr_f32(idx++);

    h->w.conv0_w = ptr_f32(idx++); h->w.conv0_b = ptr_f32(idx++);
    h->w.conv2_w = ptr_f32(idx++); h->w.conv2_b = ptr_f32(idx++);
    h->w.conv3_w = ptr_f32(idx++); h->w.conv3_b = ptr_f32(idx++);
    h->w.conv5_w = ptr_f32(idx++); h->w.conv5_b = ptr_f32(idx++);
    h->w.conv6_w = ptr_f32(idx++); h->w.conv6_b = ptr_f32(idx++);
    h->w.pre_out_w = ptr_bf16(idx++);
    h->w.pre_out_b = ptr_f32(idx++);

    for (int l = 0; l < N_LAYERS; ++l) {
        auto& lw = h->w.layers[l];
        lw.norm_ff1_w = ptr_f32(idx++);
        lw.norm_ff1_b = ptr_f32(idx++);
        lw.ff1_l1     = ptr_bf16(idx++);
        lw.ff1_l2     = ptr_bf16(idx++);

        lw.norm_att_w = ptr_f32(idx++);
        lw.norm_att_b = ptr_f32(idx++);
        lw.att_qkv    = ptr_bf16(idx++);
        lw.att_pos    = ptr_bf16(idx++);
        lw.att_out    = ptr_bf16(idx++);
        lw.att_pos_u  = ptr_f32(idx++);
        lw.att_pos_v  = ptr_f32(idx++);

        lw.norm_conv_w = ptr_f32(idx++);
        lw.norm_conv_b = ptr_f32(idx++);
        lw.conv_pw1    = ptr_bf16(idx++);
        lw.conv_dw_w   = ptr_f32(idx++);
        lw.conv_dw_b   = ptr_f32(idx++);
        lw.conv_pw2    = ptr_bf16(idx++);

        lw.norm_ff2_w = ptr_f32(idx++);
        lw.norm_ff2_b = ptr_f32(idx++);
        lw.ff2_l1     = ptr_bf16(idx++);
        lw.ff2_l2     = ptr_bf16(idx++);

        lw.norm_out_w = ptr_f32(idx++);
        lw.norm_out_b = ptr_f32(idx++);
    }

    h->w.dec_embed   = ptr_f32(idx++);
    h->w.lstm_w_ih_l0 = ptr_bf16(idx++);
    h->w.lstm_w_hh_l0 = ptr_bf16(idx++);
    h->w.lstm_b_l0    = ptr_f32(idx++);
    h->w.lstm_w_ih_l1 = ptr_bf16(idx++);
    h->w.lstm_w_hh_l1 = ptr_bf16(idx++);
    h->w.lstm_b_l1    = ptr_f32(idx++);

    h->w.joint_enc_w  = ptr_bf16(idx++);
    h->w.joint_enc_b  = ptr_f32(idx++);
    h->w.joint_pred_w = ptr_bf16(idx++);
    h->w.joint_pred_b = ptr_f32(idx++);
    h->w.joint_net_w  = ptr_bf16(idx++);
    h->w.joint_net_b  = ptr_f32(idx++);

    return h;
}

void parakeet_cuda_destroy(ParakeetCudaHandle* h) {
    if (!h) return;
    cudaSetDevice(h->device_id);
    if (h->d_weights_blob) cudaFree(h->d_weights_blob);
    delete h;
}

ParakeetCudaStream* parakeet_cuda_stream_create(
    ParakeetCudaHandle* handle,
    int max_pcm_samples
) {
    if (!handle || max_pcm_samples < 1600) return nullptr;
    CUDA_CHECK_PTR(cudaSetDevice(handle->device_id));

    auto* st = new ParakeetCudaStream();
    std::memset(st, 0, sizeof(*st));
    st->handle = handle;
    st->max_pcm_samples = max_pcm_samples;
    st->max_mel_frames = max_pcm_samples / HOP_LEN + 4;
    int max_t1 = (st->max_mel_frames - 1) / 2 + 1;
    int max_t2 = (max_t1 - 1) / 2 + 1;
    int max_t3 = (max_t2 - 1) / 2 + 1;
    st->max_enc_frames = max_t3;
    st->max_out_tokens = 2048;

    CUDA_CHECK_PTR(cudaStreamCreateWithFlags(&st->stream, cudaStreamNonBlocking));
    if (cublasCreate(&st->cublas) != CUBLAS_STATUS_SUCCESS) return nullptr;
    cublasSetStream(st->cublas, st->stream);
    cublasSetMathMode(st->cublas, CUBLAS_DEFAULT_MATH);

    size_t Tmel = (size_t)st->max_mel_frames;
    size_t Tenc = (size_t)st->max_enc_frames;

    CUDA_CHECK_PTR(cudaMalloc(&st->d_pcm, (size_t)max_pcm_samples * sizeof(float)));
    CUDA_CHECK_PTR(cudaMalloc(&st->d_mel_128xT, N_MELS * Tmel * sizeof(float)));
    CUDA_CHECK_PTR(cudaMalloc(&st->d_mel_Tx128, Tmel * N_MELS * sizeof(float)));

    CUDA_CHECK_PTR(cudaMalloc(&st->d_sub0, (size_t)SUB_CH * max_t1 * 64 * sizeof(float)));
    CUDA_CHECK_PTR(cudaMalloc(&st->d_sub1, (size_t)SUB_CH * max_t2 * 32 * sizeof(float)));
    CUDA_CHECK_PTR(cudaMalloc(&st->d_sub2, (size_t)SUB_CH * max_t2 * 32 * sizeof(float)));
    CUDA_CHECK_PTR(cudaMalloc(&st->d_sub3, (size_t)SUB_CH * max_t3 * 16 * sizeof(float)));
    CUDA_CHECK_PTR(cudaMalloc(&st->d_sub4, (size_t)SUB_CH * max_t3 * 16 * sizeof(float)));
    CUDA_CHECK_PTR(cudaMalloc(&st->d_pre_pack, Tenc * 4096 * sizeof(__nv_bfloat16)));

    CUDA_CHECK_PTR(cudaMalloc(&st->d_x,       Tenc * D_MODEL * sizeof(float)));
    CUDA_CHECK_PTR(cudaMalloc(&st->d_norm,    Tenc * D_MODEL * sizeof(__nv_bfloat16)));
    CUDA_CHECK_PTR(cudaMalloc(&st->d_ff,      Tenc * FFN_DIM * sizeof(__nv_bfloat16)));
    CUDA_CHECK_PTR(cudaMalloc(&st->d_tmp,     Tenc * D_MODEL * sizeof(__nv_bfloat16)));
    CUDA_CHECK_PTR(cudaMalloc(&st->d_qkv,     Tenc * (3 * D_MODEL) * sizeof(__nv_bfloat16)));
    CUDA_CHECK_PTR(cudaMalloc(&st->d_pos_emb, (2 * Tenc) * D_MODEL * sizeof(__nv_bfloat16)));
    CUDA_CHECK_PTR(cudaMalloc(&st->d_pos,     (2 * Tenc) * D_MODEL * sizeof(__nv_bfloat16)));
    CUDA_CHECK_PTR(cudaMalloc(&st->d_attn,    Tenc * D_MODEL * sizeof(__nv_bfloat16)));
    CUDA_CHECK_PTR(cudaMalloc(&st->d_pw1,     Tenc * (2 * D_MODEL) * sizeof(__nv_bfloat16)));
    CUDA_CHECK_PTR(cudaMalloc(&st->d_glu,     Tenc * D_MODEL * sizeof(float)));
    CUDA_CHECK_PTR(cudaMalloc(&st->d_conv,    Tenc * D_MODEL * sizeof(__nv_bfloat16)));
    CUDA_CHECK_PTR(cudaMalloc(&st->d_jenc,    Tenc * JOINT_HIDDEN * sizeof(float)));

    CUDA_CHECK_PTR(cudaMalloc(&st->d_dbg_pre, Tenc * D_MODEL * sizeof(float)));
    CUDA_CHECK_PTR(cudaMalloc(&st->d_dbg_l0,  Tenc * D_MODEL * sizeof(float)));

    st->dec.max_out_tokens = st->max_out_tokens;
    CUDA_CHECK_PTR(cudaMalloc(&st->dec.h0, PRED_HIDDEN * sizeof(float)));
    CUDA_CHECK_PTR(cudaMalloc(&st->dec.c0, PRED_HIDDEN * sizeof(float)));
    CUDA_CHECK_PTR(cudaMalloc(&st->dec.h1, PRED_HIDDEN * sizeof(float)));
    CUDA_CHECK_PTR(cudaMalloc(&st->dec.c1, PRED_HIDDEN * sizeof(float)));
    CUDA_CHECK_PTR(cudaMalloc(&st->dec.gates, 4 * PRED_HIDDEN * sizeof(float)));
    CUDA_CHECK_PTR(cudaMalloc(&st->dec.pred, JOINT_HIDDEN * sizeof(float)));
    CUDA_CHECK_PTR(cudaMalloc(&st->dec.hj, JOINT_HIDDEN * sizeof(float)));
    CUDA_CHECK_PTR(cudaMalloc(&st->dec.blk_tok_val, DECODE_BLOCKS * sizeof(float)));
    CUDA_CHECK_PTR(cudaMalloc(&st->dec.blk_tok_idx, DECODE_BLOCKS * sizeof(int32_t)));
    CUDA_CHECK_PTR(cudaMalloc(&st->dec.blk_dur_val, DECODE_BLOCKS * sizeof(float)));
    CUDA_CHECK_PTR(cudaMalloc(&st->dec.blk_dur_idx, DECODE_BLOCKS * sizeof(int32_t)));
    CUDA_CHECK_PTR(cudaMalloc(&st->dec.ctrl, 6 * sizeof(int32_t)));
    CUDA_CHECK_PTR(cudaMalloc(&st->dec.out_tokens, (size_t)st->max_out_tokens * sizeof(ParakeetEmittedToken)));

    CUDA_CHECK_PTR(cudaEventCreate(&st->ev0));
    CUDA_CHECK_PTR(cudaEventCreate(&st->ev1));
    CUDA_CHECK_PTR(cudaEventCreate(&st->ev2));
    CUDA_CHECK_PTR(cudaEventCreate(&st->ev3));
    CUDA_CHECK_PTR(cudaEventCreate(&st->ev4));
    CUDA_CHECK_PTR(cudaEventCreate(&st->ev5));

    return st;
}

void parakeet_cuda_stream_destroy(ParakeetCudaStream* st) {
    if (!st) return;
    cudaSetDevice(st->handle->device_id);
    cudaEventDestroy(st->ev0);
    cudaEventDestroy(st->ev1);
    cudaEventDestroy(st->ev2);
    cudaEventDestroy(st->ev3);
    cudaEventDestroy(st->ev4);
    cudaEventDestroy(st->ev5);
    cublasDestroy(st->cublas);
    cudaStreamDestroy(st->stream);

    cudaFree(st->d_pcm);
    cudaFree(st->d_mel_128xT);
    cudaFree(st->d_mel_Tx128);
    cudaFree(st->d_sub0);
    cudaFree(st->d_sub1);
    cudaFree(st->d_sub2);
    cudaFree(st->d_sub3);
    cudaFree(st->d_sub4);
    cudaFree(st->d_pre_pack);
    cudaFree(st->d_x);
    cudaFree(st->d_norm);
    cudaFree(st->d_ff);
    cudaFree(st->d_tmp);
    cudaFree(st->d_qkv);
    cudaFree(st->d_pos_emb);
    cudaFree(st->d_pos);
    cudaFree(st->d_attn);
    cudaFree(st->d_pw1);
    cudaFree(st->d_glu);
    cudaFree(st->d_conv);
    cudaFree(st->d_jenc);
    cudaFree(st->d_dbg_pre);
    cudaFree(st->d_dbg_l0);
    cudaFree(st->dec.h0);
    cudaFree(st->dec.c0);
    cudaFree(st->dec.h1);
    cudaFree(st->dec.c1);
    cudaFree(st->dec.gates);
    cudaFree(st->dec.pred);
    cudaFree(st->dec.hj);
    cudaFree(st->dec.blk_tok_val);
    cudaFree(st->dec.blk_tok_idx);
    cudaFree(st->dec.blk_dur_val);
    cudaFree(st->dec.blk_dur_idx);
    cudaFree(st->dec.ctrl);
    cudaFree(st->dec.out_tokens);
    delete st;
}

int parakeet_cuda_transcribe(
    ParakeetCudaStream* st,
    const float* pcm_f32,
    int num_samples,
    ParakeetEmittedToken* out_tokens,
    int max_out_tokens,
    ParakeetTimings* out_timings
) {
    if (!st || !pcm_f32 || num_samples <= 0) return -10;
    if (num_samples > st->max_pcm_samples) return -11;

    auto* h = st->handle;
    const auto& w = h->w;
    cudaStream_t stream = st->stream;
    CUDA_CHECK(cudaSetDevice(h->device_id));

    int T_mel = num_samples / HOP_LEN;
    if (T_mel < 8) {
        if (out_timings) std::memset(out_timings, 0, sizeof(*out_timings));
        return 0;
    }
    int T1 = (T_mel - 1) / 2 + 1;
    int T2 = (T1 - 1) / 2 + 1;
    int T3 = (T2 - 1) / 2 + 1;
    int T = T3;
    st->last_mel_frames = T_mel;
    st->last_enc_frames = T;

    bool record_events = (out_timings != nullptr);
    if (record_events) CUDA_CHECK(cudaEventRecord(st->ev0, stream));

    // ---- Stage 0: H2D PCM + Fused GPU Mel Spectrogram ----
    CUDA_CHECK(cudaMemcpyAsync(st->d_pcm, pcm_f32, (size_t)num_samples * sizeof(float), cudaMemcpyHostToDevice, stream));
    mel_stft_log_kernel<<<T_mel, 256, 0, stream>>>(
        st->d_pcm, num_samples, T_mel, w.mel_window, w.mel_fb, st->d_mel_128xT
    );
    mel_normalize_transpose_kernel<<<N_MELS, 256, 0, stream>>>(
        st->d_mel_128xT, st->d_mel_Tx128, T_mel
    );
    if (record_events) CUDA_CHECK(cudaEventRecord(st->ev1, stream));

    // ---- Stage 1: FastConformer 8x ConvSubsampling + RelPositionalEncoding ----
    {
        int n0 = SUB_CH * T1 * 64;
        conv2d_in1_s2_relu_kernel<<<(n0 + 255) / 256, 256, 0, stream>>>(
            st->d_mel_Tx128, w.conv0_w, w.conv0_b, st->d_sub0, T_mel, 128, T1, 64
        );
        int n1 = SUB_CH * T2 * 32;
        conv2d_dw256_s2_kernel<<<(n1 + 255) / 256, 256, 0, stream>>>(
            st->d_sub0, w.conv2_w, w.conv2_b, st->d_sub1, T1, 64, T2, 32
        );
        CUBLAS_CHECK(gemm_f32_nn(st->cublas, SUB_CH, T2 * 32, SUB_CH, w.conv3_w, st->d_sub1, st->d_sub2));
        add_bias_relu_chw_kernel<<<(n1 + 255) / 256, 256, 0, stream>>>(
            st->d_sub2, w.conv3_b, SUB_CH, T2 * 32
        );
        int n2 = SUB_CH * T3 * 16;
        conv2d_dw256_s2_kernel<<<(n2 + 255) / 256, 256, 0, stream>>>(
            st->d_sub2, w.conv5_w, w.conv5_b, st->d_sub3, T2, 32, T3, 16
        );
        CUBLAS_CHECK(gemm_f32_nn(st->cublas, SUB_CH, T3 * 16, SUB_CH, w.conv6_w, st->d_sub3, st->d_sub4));
        pre_encode_pack_bf16_kernel<<<(n2 + 255) / 256, 256, 0, stream>>>(
            st->d_sub4, w.conv6_b, st->d_pre_pack, T3
        );
        CUBLAS_CHECK(gemm_bf16(st->cublas, T, D_MODEL, 4096, st->d_pre_pack, w.pre_out_w, st->d_x, CUDA_R_32F));
        int nx = T * D_MODEL;
        add_row_bias_f32_kernel<<<(nx + 255) / 256, 256, 0, stream>>>(st->d_x, w.pre_out_b, T, D_MODEL);

        rel_pos_emb_kernel<<<2 * T - 1, D_MODEL / 2, 0, stream>>>(st->d_pos_emb, T);

        // Save pre_encode snapshot only when timings/debug requested
        if (record_events) {
            CUDA_CHECK(cudaMemcpyAsync(st->d_dbg_pre, st->d_x, (size_t)nx * sizeof(float), cudaMemcpyDeviceToDevice, stream));
        }
    }
    if (record_events) CUDA_CHECK(cudaEventRecord(st->ev2, stream));

    // ---- Stage 2: 24x FastConformer Blocks ----
    const int nx = T * D_MODEL;
    const int nff = T * FFN_DIM;
    const int pos_len = 2 * T - 1;
    const int blk_x2 = ((nx + 1) / 2 + 255) / 256;
    const int blk_ff2 = ((nff + 1) / 2 + 255) / 256;
    const int blk_x = (nx + 255) / 256;

    for (int l = 0; l < N_LAYERS; ++l) {
        const auto& lw = w.layers[l];

        // 1. FFN1 (0.5x residual)
        layernorm_f32_to_bf16_kernel<<<T, 256, 0, stream>>>(st->d_x, lw.norm_ff1_w, lw.norm_ff1_b, st->d_norm, T);
        CUBLAS_CHECK(gemm_bf16(st->cublas, T, FFN_DIM, D_MODEL, st->d_norm, lw.ff1_l1, st->d_ff, CUDA_R_16BF));
        silu_bf16_inplace_kernel<<<blk_ff2, 256, 0, stream>>>(st->d_ff, nff);
        CUBLAS_CHECK(gemm_bf16(st->cublas, T, D_MODEL, FFN_DIM, st->d_ff, lw.ff1_l2, st->d_tmp, CUDA_R_16BF));
        residual_add_scale_kernel<<<blk_x2, 256, 0, stream>>>(st->d_x, st->d_tmp, 0.5f, nx);

        // 2. RelPos Multi-Head Self-Attention (1x stacked QKV GEMM + Pos GEMM + Fused Flash RelPos Attn + Out GEMM)
        layernorm_f32_to_bf16_kernel<<<T, 256, 0, stream>>>(st->d_x, lw.norm_att_w, lw.norm_att_b, st->d_norm, T);
        CUBLAS_CHECK(gemm_bf16(st->cublas, T, 3 * D_MODEL, D_MODEL, st->d_norm, lw.att_qkv, st->d_qkv, CUDA_R_16BF));
        CUBLAS_CHECK(gemm_bf16(st->cublas, pos_len, D_MODEL, D_MODEL, st->d_pos_emb, lw.att_pos, st->d_pos, CUDA_R_16BF));
        dim3 attn_grid(T, N_HEADS);
        fused_rel_pos_attn_kernel<<<attn_grid, D_HEAD, 0, stream>>>(
            st->d_qkv, st->d_pos, lw.att_pos_u, lw.att_pos_v, st->d_attn, T
        );
        CUBLAS_CHECK(gemm_bf16(st->cublas, T, D_MODEL, D_MODEL, st->d_attn, lw.att_out, st->d_tmp, CUDA_R_16BF));
        residual_add_scale_kernel<<<blk_x2, 256, 0, stream>>>(st->d_x, st->d_tmp, 1.0f, nx);

        // 3. Conformer Conv Module (PW1 -> GLU -> Fused DWConv1d(k=9)+FoldedBN+Swish -> PW2)
        layernorm_f32_to_bf16_kernel<<<T, 256, 0, stream>>>(st->d_x, lw.norm_conv_w, lw.norm_conv_b, st->d_norm, T);
        CUBLAS_CHECK(gemm_bf16(st->cublas, T, 2 * D_MODEL, D_MODEL, st->d_norm, lw.conv_pw1, st->d_pw1, CUDA_R_16BF));
        glu_bf16_to_f32_kernel<<<blk_x, 256, 0, stream>>>(st->d_pw1, st->d_glu, T);
        dwconv1d_k9_bn_swish_bf16_kernel<<<blk_x, 256, 0, stream>>>(
            st->d_glu, lw.conv_dw_w, lw.conv_dw_b, st->d_conv, T
        );
        CUBLAS_CHECK(gemm_bf16(st->cublas, T, D_MODEL, D_MODEL, st->d_conv, lw.conv_pw2, st->d_tmp, CUDA_R_16BF));
        residual_add_scale_kernel<<<blk_x2, 256, 0, stream>>>(st->d_x, st->d_tmp, 1.0f, nx);

        // 4. FFN2 (0.5x residual) + Final LayerNorm
        layernorm_f32_to_bf16_kernel<<<T, 256, 0, stream>>>(st->d_x, lw.norm_ff2_w, lw.norm_ff2_b, st->d_norm, T);
        CUBLAS_CHECK(gemm_bf16(st->cublas, T, FFN_DIM, D_MODEL, st->d_norm, lw.ff2_l1, st->d_ff, CUDA_R_16BF));
        silu_bf16_inplace_kernel<<<blk_ff2, 256, 0, stream>>>(st->d_ff, nff);
        CUBLAS_CHECK(gemm_bf16(st->cublas, T, D_MODEL, FFN_DIM, st->d_ff, lw.ff2_l2, st->d_tmp, CUDA_R_16BF));
        residual_add_scale_kernel<<<blk_x2, 256, 0, stream>>>(st->d_x, st->d_tmp, 0.5f, nx);
        layernorm_f32_inplace_kernel<<<T, 256, 0, stream>>>(st->d_x, lw.norm_out_w, lw.norm_out_b, T);

        if (l == 0 && record_events) {
            CUDA_CHECK(cudaMemcpyAsync(st->d_dbg_l0, st->d_x, (size_t)nx * sizeof(float), cudaMemcpyDeviceToDevice, stream));
        }
    }
    if (record_events) CUDA_CHECK(cudaEventRecord(st->ev3, stream));

    // ---- Stage 3: Joint Encoder Projection ----
    f32_to_bf16_kernel<<<blk_x2, 256, 0, stream>>>(st->d_x, st->d_norm, nx);
    CUBLAS_CHECK(gemm_bf16(st->cublas, T, JOINT_HIDDEN, D_MODEL, st->d_norm, w.joint_enc_w, st->d_jenc, CUDA_R_32F));
    int nj = T * JOINT_HIDDEN;
    add_row_bias_f32_kernel<<<(nj + 255) / 256, 256, 0, stream>>>(st->d_jenc, w.joint_enc_b, T, JOINT_HIDDEN);
    if (record_events) CUDA_CHECK(cudaEventRecord(st->ev4, stream));

    // ---- Stage 4: Single-Launch Cooperative GPU-Resident TDT Greedy Decode ----
    {
        void* kargs[] = {
            (void*)&st->d_jenc,
            (void*)&T,
            (void*)&w.dec_embed,
            (void*)&w.lstm_w_ih_l0,
            (void*)&w.lstm_w_hh_l0,
            (void*)&w.lstm_b_l0,
            (void*)&w.lstm_w_ih_l1,
            (void*)&w.lstm_w_hh_l1,
            (void*)&w.lstm_b_l1,
            (void*)&w.joint_pred_w,
            (void*)&w.joint_pred_b,
            (void*)&w.joint_net_w,
            (void*)&w.joint_net_b,
            (void*)&st->dec
        };
        CUDA_CHECK(cudaLaunchCooperativeKernel(
            (void*)tdt_greedy_decode_cooperative_kernel,
            dim3(DECODE_BLOCKS),
            dim3(DECODE_THREADS),
            kargs,
            0,
            stream
        ));
    }
    if (record_events) CUDA_CHECK(cudaEventRecord(st->ev5, stream));

    // Single synchronization point at the very end!
    int32_t h_ctrl[6] = {0};
    CUDA_CHECK(cudaMemcpyAsync(h_ctrl, st->dec.ctrl, sizeof(h_ctrl), cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));

    int num_tok = h_ctrl[4];
    if (num_tok > max_out_tokens) num_tok = max_out_tokens;
    if (num_tok > 0 && out_tokens) {
        CUDA_CHECK(cudaMemcpy(
            out_tokens,
            st->dec.out_tokens,
            (size_t)num_tok * sizeof(ParakeetEmittedToken),
            cudaMemcpyDeviceToHost
        ));
    }

    if (record_events && out_timings) {
        float t_mel = 0, t_pre = 0, t_enc = 0, t_je = 0, t_dec = 0, t_tot = 0;
        cudaEventElapsedTime(&t_mel, st->ev0, st->ev1);
        cudaEventElapsedTime(&t_pre, st->ev1, st->ev2);
        cudaEventElapsedTime(&t_enc, st->ev2, st->ev3);
        cudaEventElapsedTime(&t_je,  st->ev3, st->ev4);
        cudaEventElapsedTime(&t_dec, st->ev4, st->ev5);
        cudaEventElapsedTime(&t_tot, st->ev0, st->ev5);
        out_timings->mel_ms = t_mel;
        out_timings->pre_encode_ms = t_pre;
        out_timings->encoder_ms = t_enc;
        out_timings->joint_enc_ms = t_je;
        out_timings->decode_ms = t_dec;
        out_timings->total_ms = t_tot;
        out_timings->mel_frames = T_mel;
        out_timings->enc_frames = T;
        out_timings->num_tokens = num_tok;
    }

    return num_tok;
}

int parakeet_cuda_copy_debug_stage(
    ParakeetCudaStream* st,
    int stage_id,
    float* dst_host,
    size_t dst_floats
) {
    if (!st || !dst_host) return -1;
    CUDA_CHECK(cudaSetDevice(st->handle->device_id));
    const float* src = nullptr;
    size_t n = 0;
    if (stage_id == 0) {
        src = st->d_mel_128xT;
        n = (size_t)N_MELS * (size_t)st->last_mel_frames;
    } else if (stage_id == 1) {
        src = st->d_dbg_pre;
        n = (size_t)st->last_enc_frames * D_MODEL;
    } else if (stage_id == 3) {
        src = st->d_dbg_l0;
        n = (size_t)st->last_enc_frames * D_MODEL;
    } else if (stage_id == 4) {
        src = st->d_x;
        n = (size_t)st->last_enc_frames * D_MODEL;
    } else if (stage_id == 5) {
        src = st->d_jenc;
        n = (size_t)st->last_enc_frames * JOINT_HIDDEN;
    } else {
        return -2;
    }
    if (dst_floats < n) return -3;
    CUDA_CHECK(cudaMemcpy(dst_host, src, n * sizeof(float), cudaMemcpyDeviceToHost));
    return (int)n;
}

} // extern "C"
