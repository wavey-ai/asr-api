use anyhow::Result;
use asr_cuda::ParakeetCudaEngine;
use std::env;
use std::fs;
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::thread;
use std::time::{Duration, Instant};

fn main() -> Result<()> {
    let model_dir = PathBuf::from(
        env::args()
            .nth(1)
            .unwrap_or_else(|| "/home/ubuntu/models/parakeet-tdt-0.6b-v3-cuda".into()),
    );
    let pcm_dir = PathBuf::from(
        env::args()
            .nth(2)
            .unwrap_or_else(|| "/home/ubuntu/bench/HARVARD_lines_pcm".into()),
    );
    let threads_arg = env::args().nth(3).unwrap_or_else(|| "1,2,4,8,16,24".into());
    let duration_s: u64 = env::args()
        .nth(4)
        .and_then(|s| s.parse().ok())
        .unwrap_or(8);

    // Load all PCM clips into RAM once
    let mut clips: Vec<(Vec<f32>, f64)> = Vec::new();
    let mut paths: Vec<PathBuf> = fs::read_dir(&pcm_dir)?
        .filter_map(|e| {
            let p = e.ok()?.path();
            (p.extension().and_then(|x| x.to_str()) == Some("pcm")).then_some(p)
        })
        .collect();
    paths.sort();
    for p in paths {
        let bytes = fs::read(&p)?;
        let pcm: Vec<f32> = bytes
            .chunks_exact(2)
            .map(|c| i16::from_le_bytes([c[0], c[1]]) as f32 / 32768.0)
            .collect();
        let secs = pcm.len() as f64 / 16_000.0;
        clips.push((pcm, secs));
    }
    let clips = Arc::new(clips);
    let avg_s: f64 = clips.iter().map(|c| c.1).sum::<f64>() / (clips.len() as f64);
    println!(
        "Loaded {} clips (avg {:.2}s, total {:.1}s audio)",
        clips.len(),
        avg_s,
        clips.iter().map(|c| c.1).sum::<f64>()
    );

    let thread_counts: Vec<usize> = threads_arg
        .split(',')
        .filter_map(|s| s.trim().parse().ok())
        .collect();
    let max_streams = thread_counts.iter().copied().max().unwrap_or(16);

    let t_load = Instant::now();
    let engine = Arc::new(ParakeetCudaEngine::load(&model_dir, 0, max_streams, 35)?);
    println!(
        "Loaded ParakeetCudaEngine ({} streams) in {:.1} ms\n",
        max_streams,
        t_load.elapsed().as_secs_f64() * 1000.0
    );

    // Warmup all streams
    for i in 0..max_streams {
        let _ = engine.transcribe(&clips[i % clips.len()].0)?;
    }

    println!(
        "| Threads/Streams | Clips Done | Audio (s) | Wall (s) | Clips/sec | Aggregate RTFx | Mean Lat (ms) | p95 Lat (ms) |"
    );
    println!("| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |");

    for &n_threads in &thread_counts {
        let counter = Arc::new(AtomicUsize::new(0));
        let stop_at = Instant::now() + Duration::from_secs(duration_s);
        let t_start = Instant::now();

        let mut handles = Vec::with_capacity(n_threads);
        for tid in 0..n_threads {
            let eng = Arc::clone(&engine);
            let cls = Arc::clone(&clips);
            let cnt = Arc::clone(&counter);
            handles.push(thread::spawn(move || {
                let mut lats = Vec::with_capacity(512);
                let mut audio_sum = 0.0f64;
                let mut i = tid;
                while Instant::now() < stop_at {
                    let (ref pcm, secs) = cls[i % cls.len()];
                    let t0 = Instant::now();
                    let _ = eng.transcribe(pcm).expect("transcribe failed");
                    lats.push(t0.elapsed().as_secs_f64() * 1000.0);
                    audio_sum += secs;
                    cnt.fetch_add(1, Ordering::Relaxed);
                    i += n_threads;
                }
                (lats, audio_sum)
            }));
        }

        let mut all_lats = Vec::new();
        let mut total_audio = 0.0f64;
        for h in handles {
            let (lats, a) = h.join().expect("thread panicked");
            all_lats.extend(lats);
            total_audio += a;
        }
        let wall_s = t_start.elapsed().as_secs_f64();
        let n_done = all_lats.len();
        all_lats.sort_by(|a, b| a.total_cmp(b));
        let mean_ms = all_lats.iter().sum::<f64>() / (n_done.max(1) as f64);
        let p95_ms = all_lats[((n_done.saturating_sub(1)) as f64 * 0.95) as usize];
        let rtfx = total_audio / wall_s;
        let cps = (n_done as f64) / wall_s;
        println!(
            "| {:>15} | {:>10} | {:>9.1} | {:>8.2} | {:>9.1} | {:>13.1}x | {:>13.2} | {:>12.2} |",
            n_threads, n_done, total_audio, wall_s, cps, rtfx, mean_ms, p95_ms
        );
    }

    Ok(())
}
