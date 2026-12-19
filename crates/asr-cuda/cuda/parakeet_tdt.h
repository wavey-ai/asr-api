#pragma once

#include <stdint.h>
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct ParakeetCudaHandle ParakeetCudaHandle;
typedef struct ParakeetCudaStream ParakeetCudaStream;

typedef struct {
    int32_t token_id;
    int32_t frame;
    int32_t duration;
} ParakeetEmittedToken;

typedef struct {
    double mel_ms;
    double pre_encode_ms;
    double encoder_ms;
    double joint_enc_ms;
    double decode_ms;
    double total_ms;
    int32_t mel_frames;
    int32_t enc_frames;
    int32_t num_tokens;
} ParakeetTimings;

// Load packed weights.bin onto CUDA device `device_id`.
// `weights_blob` points to the 64-byte aligned raw tensor blob in host RAM,
// `offsets` are byte offsets into `weights_blob` in fixed tensor index order (see parakeet_tdt.cu).
ParakeetCudaHandle* parakeet_cuda_create(
    int device_id,
    const uint8_t* weights_blob,
    size_t weights_blob_bytes,
    const uint64_t* tensor_offsets,
    size_t num_tensors
);

void parakeet_cuda_destroy(ParakeetCudaHandle* handle);

// Create a reusable execution stream + preallocated GPU scratch workspace supporting up to
// `max_pcm_samples` (e.g., 35 * 16000 = 560,000 samples).
ParakeetCudaStream* parakeet_cuda_stream_create(
    ParakeetCudaHandle* handle,
    int max_pcm_samples
);

void parakeet_cuda_stream_destroy(ParakeetCudaStream* stream);

// End-to-end GPU transcription: PCM f32 -> Mel -> PreEncode -> 24x Conformer -> JointEnc -> GPU TDT Decode.
// Returns number of emitted tokens (>= 0), or negative error code on failure.
int parakeet_cuda_transcribe(
    ParakeetCudaStream* stream,
    const float* pcm_f32,
    int num_samples,
    ParakeetEmittedToken* out_tokens,
    int max_out_tokens,
    ParakeetTimings* out_timings
);

// Debug/validation helpers: copy intermediate stage outputs from the last transcribe() call back to host.
int parakeet_cuda_copy_debug_stage(
    ParakeetCudaStream* stream,
    int stage_id, // 0=mel [128, T_mel], 1=pre_out [T, 1024], 2=pos_emb [2T-1, 1024], 3=l0 [T, 1024], 4=enc [T, 1024], 5=jenc [T, 640]
    float* dst_host,
    size_t dst_floats
);

#ifdef __cplusplus
}
#endif
