use crate::asr::WindowTranscription;
use crate::chunking::TimedWord;
use anyhow::{Context, Result};
use asr_cuda::ParakeetCudaEngine;
use std::path::Path;
use std::sync::Arc;
use std::time::Instant;
use tracing::info;

pub struct ParakeetBackend {
    engine: Arc<ParakeetCudaEngine>,
}

impl ParakeetBackend {
    pub fn new(model_dir: &Path, device_ids: &[usize], sessions: usize) -> Result<Self> {
        validate_model_dir(model_dir)?;
        let device_id = device_ids.first().copied().unwrap_or(0) as i32;
        let num_streams = sessions.max(1);
        let max_audio_seconds = env_usize("ASR_PARAKEET_MAX_SECONDS").unwrap_or(35);

        let engine = ParakeetCudaEngine::load(model_dir, device_id, num_streams, max_audio_seconds)
            .context("failed to initialize native CUDA Parakeet TDT engine")?;

        info!(
            model_dir = %model_dir.display(),
            device_id,
            num_streams,
            max_audio_seconds,
            "initialized native zero-ONNX CUDA Parakeet TDT backend"
        );

        Ok(Self {
            engine: Arc::new(engine),
        })
    }

    pub async fn transcribe_window(
        &self,
        samples: Vec<f32>,
        _seq: u32,
    ) -> Result<WindowTranscription> {
        let started = Instant::now();
        let audio_seconds = samples.len() as f64 / 16_000.0;
        let engine = Arc::clone(&self.engine);

        let out = tokio::task::spawn_blocking(move || engine.transcribe(&samples))
            .await
            .context("Parakeet CUDA worker task panicked")??;

        if env_var_truthy("ASR_PARAKEET_TIMINGS") {
            let elapsed_s = started.elapsed().as_secs_f64();
            eprintln!(
                "parakeet_cuda_timing total_ms={:.2} audio_seconds={:.3} rtfx={:.1}",
                elapsed_s * 1000.0,
                audio_seconds,
                if elapsed_s > 0.0 {
                    audio_seconds / elapsed_s
                } else {
                    0.0
                }
            );
        }

        Ok(WindowTranscription {
            text: out.text,
            words: out
                .words
                .into_iter()
                .map(|w| TimedWord {
                    word: w.word,
                    start_ms: w.start_ms,
                    end_ms: w.end_ms,
                })
                .collect(),
            stitch_words: None,
        })
    }
}

fn validate_model_dir(model_dir: &Path) -> Result<()> {
    for file in ["weights.bin", "tokens.txt"] {
        anyhow::ensure!(
            model_dir.join(file).is_file(),
            "Parakeet CUDA backend requires {}",
            model_dir.join(file).display()
        );
    }
    Ok(())
}

fn env_usize(name: &str) -> Option<usize> {
    std::env::var(name).ok()?.trim().parse().ok()
}

fn env_var_truthy(name: &str) -> bool {
    std::env::var(name)
        .map(|value| matches!(value.as_str(), "1" | "true" | "TRUE" | "True"))
        .unwrap_or(false)
}
