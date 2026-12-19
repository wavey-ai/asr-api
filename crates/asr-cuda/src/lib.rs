use anyhow::{Context, Result, anyhow, bail};
use serde::Deserialize;
use std::fs;
use std::path::Path;
use std::sync::{Arc, Condvar, Mutex};
use tracing::info;

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct EmittedToken {
    pub token_id: i32,
    pub frame: i32,
    pub duration: i32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct StageTimings {
    pub mel_ms: f64,
    pub pre_encode_ms: f64,
    pub encoder_ms: f64,
    pub joint_enc_ms: f64,
    pub decode_ms: f64,
    pub total_ms: f64,
    pub mel_frames: i32,
    pub enc_frames: i32,
    pub num_tokens: i32,
}

#[derive(Debug, Clone)]
pub struct TimedWord {
    pub word: String,
    pub start_ms: u32,
    pub end_ms: u32,
}

#[derive(Debug, Clone)]
pub struct TranscriptionOutput {
    pub text: String,
    pub words: Vec<TimedWord>,
    pub tokens: Vec<EmittedToken>,
    pub timings: StageTimings,
}

#[repr(C)]
struct ParakeetCudaHandle {
    _private: [u8; 0],
}

#[repr(C)]
struct ParakeetCudaStream {
    _private: [u8; 0],
}

unsafe extern "C" {
    fn parakeet_cuda_create(
        device_id: i32,
        weights_blob: *const u8,
        weights_blob_bytes: usize,
        tensor_offsets: *const u64,
        num_tensors: usize,
    ) -> *mut ParakeetCudaHandle;

    fn parakeet_cuda_destroy(handle: *mut ParakeetCudaHandle);

    fn parakeet_cuda_stream_create(
        handle: *mut ParakeetCudaHandle,
        max_pcm_samples: i32,
    ) -> *mut ParakeetCudaStream;

    fn parakeet_cuda_stream_destroy(stream: *mut ParakeetCudaStream);

    fn parakeet_cuda_transcribe(
        stream: *mut ParakeetCudaStream,
        pcm_f32: *const f32,
        num_samples: i32,
        out_tokens: *mut EmittedToken,
        max_out_tokens: i32,
        out_timings: *mut StageTimings,
    ) -> i32;

    fn parakeet_cuda_copy_debug_stage(
        stream: *mut ParakeetCudaStream,
        stage_id: i32,
        dst_host: *mut f32,
        dst_floats: usize,
    ) -> i32;
}

#[derive(Debug, Deserialize)]
struct TensorHeaderEntry {
    #[allow(dead_code)]
    name: String,
    offset: u64,
}

#[derive(Debug, Deserialize)]
struct WeightsHeader {
    tensors: Vec<TensorHeaderEntry>,
}

struct SendHandle(*mut ParakeetCudaHandle);
unsafe impl Send for SendHandle {}
unsafe impl Sync for SendHandle {}

impl Drop for SendHandle {
    fn drop(&mut self) {
        if !self.0.is_null() {
            unsafe { parakeet_cuda_destroy(self.0) };
        }
    }
}

struct SendStream(*mut ParakeetCudaStream);
unsafe impl Send for SendStream {}

impl Drop for SendStream {
    fn drop(&mut self) {
        if !self.0.is_null() {
            unsafe { parakeet_cuda_stream_destroy(self.0) };
        }
    }
}

pub struct ParakeetCudaEngine {
    _handle: Arc<SendHandle>,
    streams: Mutex<Vec<SendStream>>,
    avail: Condvar,
    vocab: Vec<String>,
}

impl ParakeetCudaEngine {
    /// Load `weights.bin` and `tokens.txt` from `model_dir` onto GPU `device_id`,
    /// allocating `num_streams` independent CUDA streams + preallocated workspaces.
    pub fn load(
        model_dir: &Path,
        device_id: i32,
        num_streams: usize,
        max_audio_seconds: usize,
    ) -> Result<Self> {
        let weights_path = model_dir.join("weights.bin");
        let tokens_path = model_dir.join("tokens.txt");
        let raw = fs::read(&weights_path)
            .with_context(|| format!("reading {}", weights_path.display()))?;
        if raw.len() < 16 || &raw[0..8] != b"WPKTDT01" {
            bail!("invalid weights.bin magic in {}", weights_path.display());
        }
        let header_len = u64::from_le_bytes(raw[8..16].try_into()?) as usize;
        let data_start = 16 + header_len;
        if data_start > raw.len() {
            bail!("truncated weights.bin header");
        }
        let header: WeightsHeader = serde_json::from_slice(&raw[16..data_start])
            .context("parsing weights.bin JSON header")?;
        let offsets: Vec<u64> = header.tensors.iter().map(|t| t.offset).collect();
        let blob = &raw[data_start..];

        let handle_ptr = unsafe {
            parakeet_cuda_create(
                device_id,
                blob.as_ptr(),
                blob.len(),
                offsets.as_ptr(),
                offsets.len(),
            )
        };
        if handle_ptr.is_null() {
            bail!("parakeet_cuda_create failed on device {device_id}");
        }
        let handle = Arc::new(SendHandle(handle_ptr));

        let max_pcm_samples = (max_audio_seconds.max(10) * 16_000) as i32;
        let count = num_streams.max(1);
        let mut streams = Vec::with_capacity(count);
        for _ in 0..count {
            let sp = unsafe { parakeet_cuda_stream_create(handle.0, max_pcm_samples) };
            if sp.is_null() {
                bail!("parakeet_cuda_stream_create failed");
            }
            streams.push(SendStream(sp));
        }

        let vocab = load_vocab(&tokens_path)?;
        info!(
            device_id,
            num_streams = count,
            weights_mb = raw.len() as f64 / 1e6,
            vocab_len = vocab.len(),
            "initialized native CUDA Parakeet TDT engine (zero-ONNX)"
        );

        Ok(Self {
            _handle: handle,
            streams: Mutex::new(streams),
            avail: Condvar::new(),
            vocab,
        })
    }

    fn checkout_stream(&self) -> SendStream {
        let mut guard = self.streams.lock().expect("stream pool mutex poisoned");
        loop {
            if let Some(s) = guard.pop() {
                return s;
            }
            guard = self.avail.wait(guard).expect("stream pool condvar poisoned");
        }
    }

    fn checkin_stream(&self, s: SendStream) {
        let mut guard = self.streams.lock().expect("stream pool mutex poisoned");
        guard.push(s);
        self.avail.notify_one();
    }

    pub fn transcribe(&self, pcm_f32: &[f32]) -> Result<TranscriptionOutput> {
        self.transcribe_internal(pcm_f32, false, None)
    }

    pub fn transcribe_timed(&self, pcm_f32: &[f32]) -> Result<TranscriptionOutput> {
        self.transcribe_internal(pcm_f32, true, None)
    }

    pub fn transcribe_with_debug(
        &self,
        pcm_f32: &[f32],
        debug_capture: Option<&mut DebugStages>,
    ) -> Result<TranscriptionOutput> {
        self.transcribe_internal(pcm_f32, true, debug_capture)
    }

    fn transcribe_internal(
        &self,
        pcm_f32: &[f32],
        record_timings: bool,
        mut debug_capture: Option<&mut DebugStages>,
    ) -> Result<TranscriptionOutput> {
        if pcm_f32.is_empty() {
            return Ok(TranscriptionOutput {
                text: String::new(),
                words: Vec::new(),
                tokens: Vec::new(),
                timings: StageTimings::default(),
            });
        }
        let stream = self.checkout_stream();
        let mut tokens = vec![EmittedToken::default(); 2048];
        let mut timings = StageTimings::default();

        let rc = unsafe {
            parakeet_cuda_transcribe(
                stream.0,
                pcm_f32.as_ptr(),
                pcm_f32.len() as i32,
                tokens.as_mut_ptr(),
                tokens.len() as i32,
                if record_timings || debug_capture.is_some() {
                    &mut timings
                } else {
                    std::ptr::null_mut()
                },
            )
        };

        if rc >= 0 {
            if let Some(dbg) = debug_capture.as_deref_mut() {
                let mel_n = 128 * (timings.mel_frames as usize);
                let enc_n = 1024 * (timings.enc_frames as usize);
                let jenc_n = 640 * (timings.enc_frames as usize);
                dbg.mel = vec![0.0f32; mel_n];
                dbg.pre_out = vec![0.0f32; enc_n];
                dbg.l0_out = vec![0.0f32; enc_n];
                dbg.enc_out = vec![0.0f32; enc_n];
                dbg.jenc = vec![0.0f32; jenc_n];
                unsafe {
                    parakeet_cuda_copy_debug_stage(stream.0, 0, dbg.mel.as_mut_ptr(), mel_n);
                    parakeet_cuda_copy_debug_stage(stream.0, 1, dbg.pre_out.as_mut_ptr(), enc_n);
                    parakeet_cuda_copy_debug_stage(stream.0, 3, dbg.l0_out.as_mut_ptr(), enc_n);
                    parakeet_cuda_copy_debug_stage(stream.0, 4, dbg.enc_out.as_mut_ptr(), enc_n);
                    parakeet_cuda_copy_debug_stage(stream.0, 5, dbg.jenc.as_mut_ptr(), jenc_n);
                }
            }
        }

        self.checkin_stream(stream);

        if rc < 0 {
            return Err(anyhow!("parakeet_cuda_transcribe failed with code {rc}"));
        }
        tokens.truncate(rc as usize);
        let (text, words) = decode_tokens_to_words(&tokens, &self.vocab);

        Ok(TranscriptionOutput {
            text,
            words,
            tokens,
            timings,
        })
    }
}

#[derive(Default)]
pub struct DebugStages {
    pub mel: Vec<f32>,
    pub pre_out: Vec<f32>,
    pub l0_out: Vec<f32>,
    pub enc_out: Vec<f32>,
    pub jenc: Vec<f32>,
}

fn load_vocab(tokens_path: &Path) -> Result<Vec<String>> {
    let raw = fs::read_to_string(tokens_path)
        .with_context(|| format!("reading {}", tokens_path.display()))?;
    let mut vocab = Vec::new();
    for line in raw.lines() {
        if line.is_empty() {
            continue;
        }
        // tokens.txt format: "<piece> <id>"
        let piece = line.rsplit_once(' ').map(|(p, _)| p).unwrap_or(line);
        vocab.push(piece.to_string());
    }
    Ok(vocab)
}

/// Convert TDT `(token_id, frame, duration)` emissions into text and timed words.
/// Frame step = 80 ms (hop 160 samples @ 16 kHz = 10 ms, 8x subsampling = 80 ms/frame).
fn decode_tokens_to_words(tokens: &[EmittedToken], vocab: &[String]) -> (String, Vec<TimedWord>) {
    const FRAME_MS: u32 = 80;
    let mut words: Vec<TimedWord> = Vec::new();
    let mut cur_word = String::new();
    let mut cur_start_ms: u32 = 0;
    let mut cur_end_ms: u32 = 0;

    for tok in tokens {
        let id = tok.token_id as usize;
        let Some(piece) = vocab.get(id) else {
            continue;
        };
        if piece.starts_with("<|") && piece.ends_with("|>") {
            continue;
        }
        if piece == "<unk>" || piece == "<pad>" {
            continue;
        }
        let start_ms = (tok.frame.max(0) as u32) * FRAME_MS;
        let dur_frames = tok.duration.max(1) as u32;
        let end_ms = start_ms + dur_frames * FRAME_MS;

        let starts_new_word = piece.starts_with('\u{2581}');
        let cleaned = piece.trim_start_matches('\u{2581}');

        if starts_new_word && !cur_word.is_empty() {
            words.push(TimedWord {
                word: std::mem::take(&mut cur_word),
                start_ms: cur_start_ms,
                end_ms: cur_end_ms.max(cur_start_ms + 1),
            });
        }
        if cur_word.is_empty() {
            cur_start_ms = start_ms;
        }
        cur_word.push_str(cleaned);
        cur_end_ms = end_ms;
    }
    if !cur_word.is_empty() {
        words.push(TimedWord {
            word: cur_word,
            start_ms: cur_start_ms,
            end_ms: cur_end_ms.max(cur_start_ms + 1),
        });
    }

    let text = words
        .iter()
        .map(|w| w.word.as_str())
        .collect::<Vec<_>>()
        .join(" ");
    (text, words)
}
