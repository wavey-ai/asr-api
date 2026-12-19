use anyhow::{Context, Result};
use asr_cuda::{DebugStages, ParakeetCudaEngine};
use std::env;
use std::fs;
use std::path::PathBuf;
use std::time::Instant;

fn read_f32_bin(path: &PathBuf) -> Result<Vec<f32>> {
    let bytes = fs::read(path).with_context(|| format!("reading {}", path.display()))?;
    let mut out = Vec::with_capacity(bytes.len() / 4);
    for chunk in bytes.chunks_exact(4) {
        out.push(f32::from_le_bytes(chunk.try_into()?));
    }
    Ok(out)
}

fn compare(name: &str, got: &[f32], golden: &[f32]) {
    let n = got.len().min(golden.len());
    let mut max_abs = 0.0f32;
    let mut sum_abs = 0.0f64;
    let mut dot = 0.0f64;
    let mut n1 = 0.0f64;
    let mut n2 = 0.0f64;
    for i in 0..n {
        let a = got[i];
        let b = golden[i];
        let d = (a - b).abs();
        if d > max_abs {
            max_abs = d;
        }
        sum_abs += d as f64;
        dot += (a as f64) * (b as f64);
        n1 += (a as f64) * (a as f64);
        n2 += (b as f64) * (b as f64);
    }
    let cos = if n1 > 0.0 && n2 > 0.0 {
        dot / (n1.sqrt() * n2.sqrt())
    } else {
        0.0
    };
    println!(
        "  [parity] {:10} len={}/{} | cos={:.6} | mean_abs={:.5} | max_abs={:.5}",
        name,
        got.len(),
        golden.len(),
        cos,
        sum_abs / (n.max(1) as f64),
        max_abs
    );
}

fn main() -> Result<()> {
    let model_dir = PathBuf::from(
        env::args()
            .nth(1)
            .unwrap_or_else(|| "/home/ubuntu/models/parakeet-tdt-0.6b-v3-cuda".into()),
    );
    let pcm_path = env::args()
        .nth(2)
        .map(PathBuf::from)
        .unwrap_or_else(|| model_dir.join("clip001.pcm"));

    let t_load = Instant::now();
    let engine = ParakeetCudaEngine::load(&model_dir, 0, 2, 35)?;
    println!("Loaded ParakeetCudaEngine in {:.1} ms", t_load.elapsed().as_secs_f64() * 1000.0);

    let pcm_bytes = fs::read(&pcm_path)?;
    let pcm_f32: Vec<f32> = pcm_bytes
        .chunks_exact(2)
        .map(|c| i16::from_le_bytes([c[0], c[1]]) as f32 / 32768.0)
        .collect();
    let audio_s = pcm_f32.len() as f64 / 16_000.0;
    println!("Input audio: {} samples ({:.3}s)", pcm_f32.len(), audio_s);

    // First run with debug stage capture
    let mut dbg = DebugStages::default();
    let out = engine.transcribe_with_debug(&pcm_f32, Some(&mut dbg))?;
    println!("\n=== TRANSCRIPT ===");
    println!("Text: {:?}", out.text);
    println!("Words ({}): {:?}", out.words.len(), out.words);
    println!("Tokens ({}): {:?}", out.tokens.len(), out.tokens.iter().map(|t| (t.token_id, t.frame, t.duration)).collect::<Vec<_>>());

    // Stage-by-stage parity vs NeMo golden
    println!("\n=== STAGE PARITY vs NeMo PyTorch FP32 ===");
    for (name, got, fname) in [
        ("mel", &dbg.mel, "golden_mel.f32"),
        ("pre_out", &dbg.pre_out, "golden_pre.f32"),
        ("l0_out", &dbg.l0_out, "golden_l0.f32"),
        ("enc_out", &dbg.enc_out, "golden_enc.f32"),
        ("jenc", &dbg.jenc, "golden_jenc.f32"),
    ] {
        let gp = model_dir.join(fname);
        if gp.is_file() {
            let golden = read_f32_bin(&gp)?;
            compare(name, got, &golden);
        }
    }

    // Warm benchmark: 20 iterations
    println!("\n=== WARM LATENCY PROFILE (20 runs on {:.3}s audio) ===", audio_s);
    for _ in 0..5 {
        let _ = engine.transcribe(&pcm_f32)?;
    }
    let mut sum_mel = 0.0;
    let mut sum_pre = 0.0;
    let mut sum_enc = 0.0;
    let mut sum_je = 0.0;
    let mut sum_dec = 0.0;
    let mut sum_tot = 0.0;
    let iters = 20;
    let wall_start = Instant::now();
    for _ in 0..iters {
        let r = engine.transcribe_timed(&pcm_f32)?;
        sum_mel += r.timings.mel_ms;
        sum_pre += r.timings.pre_encode_ms;
        sum_enc += r.timings.encoder_ms;
        sum_je += r.timings.joint_enc_ms;
        sum_dec += r.timings.decode_ms;
        sum_tot += r.timings.total_ms;
    }
    let wall_ms = wall_start.elapsed().as_secs_f64() * 1000.0 / (iters as f64);
    println!("  Stage 0 (GPU Mel FFT+Norm): {:6.3} ms", sum_mel / iters as f64);
    println!("  Stage 1 (Pre-Encode 8x):    {:6.3} ms", sum_pre / iters as f64);
    println!("  Stage 2 (24x Conformer):    {:6.3} ms", sum_enc / iters as f64);
    println!("  Stage 3 (Joint Enc Proj):   {:6.3} ms", sum_je / iters as f64);
    println!("  Stage 4 (GPU TDT Decode):   {:6.3} ms", sum_dec / iters as f64);
    println!("  ----------------------------------------");
    println!("  GPU Total:                  {:6.3} ms ({:.1}x realtime!)", sum_tot / iters as f64, (audio_s * 1000.0) / (sum_tot / iters as f64));
    println!("  Wall End-to-End:            {:6.3} ms ({:.1}x realtime!)", wall_ms, (audio_s * 1000.0) / wall_ms);

    Ok(())
}
