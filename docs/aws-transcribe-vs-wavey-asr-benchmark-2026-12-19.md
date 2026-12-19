# AWS Transcribe vs. Wavey ASR (Parakeet TDT Zero-ONNX CUDA) Benchmark

Measured on **2026-12-19** in AWS `us-west-2c` using a two-EC2 setup so all
network traffic stayed inside a single region and availability zone.

## Environment & Corpus

| Component | Configuration |
| --- | --- |
| **ASR Service Host** | AWS EC2 `g6e.8xlarge` (1× NVIDIA L40S 46 GB, `sm_89`, CUDA 12.8) |
| **Benchmark Runner Host** | Separate AWS EC2 `c7i.2xlarge` in the same `us-west-2c` VPC/subnet |
| **Client** | `asr-load` (`--benchmark --warmup --no-traceroute`, native `aws-transcribe://` + HTTP/2 `/v1/listen`) |
| **Corpus** | University of Salford Harvard Speech Corpus (72 lists, 720 sentences), segmented to 16 kHz mono s16le PCM with `harvard-lines` + `mel-spec` VAD |
| **Stratified Subset** | `HARVARD_72`: 1 clip from every list across all 72 lists (`575` words, `2,757` chars) |
| **Full Corpus** | `HARVARD_720`: all 720 clips (`5,745` words, `27,588` chars) |

## Zero-ONNX Hand-Tuned CUDA Parakeet TDT Architecture

`crates/asr-cuda` replaces ONNX Runtime and TensorRT for `nvidia/parakeet-tdt-0.6b-v3`
with native Rust + CUDA (`sm_89`, `cuBLAS` BF16 Tensor Cores + fused `.cu` kernels).
`ldd target/release/asr-api` links only `libcudart`, `libcublas`, and `libcublasLt`
(zero `libonnxruntime`, zero Python at runtime).

- **Weights (`weights.bin`):** `1,266 MB` single binary (BF16 GEMMs, stacked QKV `[3072, 1024]`,
  BatchNorm pre-folded into depthwise conv weights/biases, pre-summed LSTM biases). Cold load
  from disk to GPU VRAM takes **`886 ms`**.
- **Stage 0 — GPU Mel Spectrogram:** fused pre-emphasis, 512-point shared-memory radix-2 FFT,
  Slaney 128-mel projection, log, and unbiased per-feature normalization.
- **Stage 1 — 8× ConvSubsampling + RelPosEmb:** fused stride-2 convs + BF16 pack.
- **Stage 2 — 24× FastConformer Blocks:** warp-parallel LayerNorm, cuBLAS BF16 GEMMs, stacked
  QKV, FlashAttention-style online-softmax relative-positional attention (no materialized
  `rel_shift` buffer), and fused `DWConv1d(k=9) + Folded-BN + Swish`.
- **Stage 3 — Joint Encoder Projection:** single BF16 GEMM + bias.
- **Stage 4 — Single-Launch Cooperative GPU TDT Greedy Decode:** entire 2-layer LSTM (`640`),
  predictor projection, 8,198-way joint network, and token/duration argmax loop runs in one
  `cudaLaunchCooperativeKernel` (all `24.1 MB` of decoder + joint weights stay resident in the
  L40S 96 MB L2 cache; zero CPU↔GPU synchronization until utterance completion).

### Stage-by-Stage Numerical Parity & Standalone GPU Latency

Measured on `001_the_birch_canoe_slid_on_the_smooth_planks.pcm` (`2.470 s` audio) against NeMo
PyTorch FP32 reference tensors (20 warm runs after 5 warmups):

| Stage | Cosine Similarity vs. NeMo FP32 | Mean Abs Diff | Warm L40S Time |
| --- | ---: | ---: | ---: |
| Stage 0: GPU Mel FFT + Norm | `1.000000` | `0.00000` | **0.066 ms** |
| Stage 1: 8× Pre-Encode | `0.999999` | `0.42079` | **0.081 ms** |
| Stage 2: 24× FastConformer | `0.999971` | `0.00012` | **3.861 ms** |
| Stage 3: Joint Encoder Proj | `0.999974` | `0.00121` | **0.015 ms** |
| Stage 4: Cooperative GPU TDT Decode | 16 / 16 identical tokens, frames & durations | — | **0.554 ms** |
| **Total GPU** | — | — | **4.577 ms (539.6× realtime)** |
| **Total Wall (incl. H2D + D2H)** | — | — | **4.622 ms (534.4× realtime)** |

## End-to-End EC2-to-EC2 Comparison (`HARVARD_72`)

Single-stream deterministic benchmark (`concurrency = 1`, 72 clips, `575` words):

| Metric | Wavey Zero-ONNX CUDA (`standalone`, 8 streams) | Wavey Zero-ONNX CUDA (3-proc, 4 streams) | Wavey ONNX/CUDA (3-proc, 2 sessions) | AWS Transcribe Streaming (`us-west-2`, burst) |
| --- | ---: | ---: | ---: | ---: |
| **OK / Total** | 72 / 72 | 72 / 72 | 72 / 72 | 72 / 72 |
| **GPU VRAM Footprint** | 3,483 MiB | **2,561 MiB** | 7,069 MiB | Managed |
| **Total Wall Time (72 clips)** | **1.00 s** (**55× faster than AWS**) | 6.01 s (9.2× faster) | 9.01 s | 55.06 s |
| **Single-Stream Run RTFx** | **205.0×** | 34.18× | 22.78× | 3.73× |
| **Mean Response Latency** | **6.00 ms** (5–7 ms) | 63.6 ms (45–104 ms) | 98.1 ms (49–161 ms) | 437.7 ms (175–810 ms) |
| **Mean TTFB** | **~6 ms** | 30.8 ms (4–90 ms) | 26.7 ms (6–85 ms) | 225.1 ms (175–321 ms) |
| **WER** | 3.48% (20 / 575) | 3.48% (20 / 575) | 3.65% (21 / 575) | **1.57%** (9 / 575) |
| **CER** | 1.67% (46 / 2,757) | 1.67% (46 / 2,757) | 1.70% (47 / 2,757) | **0.91%** (25 / 2,757) |
| **Exact Sentence Match** | 60 / 72 (83.3%) | 60 / 72 (83.3%) | 60 / 72 (83.3%) | **67 / 72** (93.1%) |
| **Mean Normalized Edit Distance** | 0.65 chars | 0.65 chars | 0.67 chars | **0.35** chars |

*Note: 4 of the word errors on every engine came from clip `441`, where the VAD split clipped the first three words. Excluding `441`, WER on `HARVARD_72` was `2.78%` for Wavey CUDA vs. `0.87%` for AWS Transcribe. Across the full 720-clip `HARVARD_720` corpus (`5,745` words), Wavey Zero-ONNX CUDA achieved **`2.61%` WER** (`86.8%` exact sentence match).*

## Saturation & Scaling on 1× NVIDIA L40S (`ASR_API_ROLE=standalone`)

NVIDIA L40S (`AD102` / Ada Lovelace) does **not** support hardware MIG
(`mig.mode.current = [N/A]`). Saturation on L40S is achieved via multi-stream
in-process concurrency (or CUDA MPS across processes).

### Raw Multi-Stream vs. CUDA MPS (`crates/asr-cuda`, `DECODE_BLOCKS = 32`)

Lowering the cooperative TDT decode grid from `128 → 32` blocks allows up to 4
cooperative decode kernels to execute concurrently across L40S's 142 SMs:

| Mode | Parallelism | Clips/sec | Aggregate RTFx | Mean Latency | p95 Latency |
| --- | --- | ---: | ---: | ---: | ---: |
| Single-process multi-stream | 1 stream | 183.8 | 519.0× | 5.44 ms | 5.73 ms |
| Single-process multi-stream | 4 streams | 491.1 | 1,391.1× | 8.14 ms | 8.75 ms |
| **Single-process multi-stream** | **8 streams** | **597.8** | **1,694.6×** | **13.38 ms** | **15.02 ms** |
| Multi-process CUDA MPS | 4 procs × 2 streams | 470.4 | 1,328.4× | 17.0 ms | 28.6 ms |

Single-process 8-stream beats 4-process CUDA MPS by **+27.6%** while using
less VRAM because all 8 streams share one `1.26 GB` weights copy in VRAM and
L2 cache.

### Maxed-Out Networked EC2-to-EC2 (`ASR_API_ROLE=standalone`, 8 CUDA Streams)

Removing the 3-process localhost HTTP polling handoff via `ASR_API_ROLE=standalone`
dropped single-stream EC2-to-EC2 HTTPS/HTTP2 latency from **`63.6 ms` → `6.00 ms`**
(**73× faster than AWS Transcribe**) and saturated the L40S at **`99%` GPU
utilization / `307.9 W` / `3,483 MiB` VRAM**:

| Run (EC2-to-EC2 HTTPS/HTTP2) | Completed | Wall Time | Aggregate RTFx | Mean Latency | Mean Edit Dist |
| --- | ---: | ---: | ---: | ---: | ---: |
| **`HARVARD_72` (`c = 1`)** | 72 / 72 OK | **1.00 s** (**55× faster than AWS**) | **205.0×** | **6.00 ms** (5–7 ms) | **0.65** |
| **All `720` Harvard clips (`c = 1`)** | 720 / 720 OK | **5.01 s** | **407.7×** | **5.98 ms** (5–7 ms) | **0.45** |
| **Concurrency `c = 4`** | 800 / 800 OK | **3.00 s** | **753.0×** | **9.11 ms** (7–11 ms) | **0.43** |
| **Concurrency `c = 8`** | 1,600 / 1,600 OK | **4.00 s** | **1,130.5×** | **13.47 ms** (11–17 ms) | **0.57** |
| **Concurrency `c = 16`** | 3,200 / 3,200 OK | **7.01 s** | **1,292.9×** | **25.34 ms** (12–42 ms) | **0.56** |
| **Concurrency `c = 32`** | 3,200 / 3,200 OK | **7.01 s** | **1,292.4×** | **51.71 ms** (12–95 ms) | **0.52** |
