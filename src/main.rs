use metil::{Analyzer, Onset};
use std::{f32::consts::TAU, hint::black_box, time::Instant};

const MAX_FRAMES: usize = 512;
const WARMUP: usize = 1_024;
const BLOCKS: usize = 10_000;

fn main() {
    if cfg!(debug_assertions) {
        eprintln!("Debug build. Use cargo run --release for timing.");
    }
    println!(
        "Rust Analyzer::process, stereo, {BLOCKS} blocks after {WARMUP} warmup blocks, times in us"
    );
    println!("   Hz  frames       p50       p95       p99       max   misses   dropped");
    for rate in [44_100, 48_000] {
        let pcm = signal(rate);
        for frames in [64, 128, 256, 512] {
            measure(rate, &pcm, &[frames]);
        }
        measure(rate, &pcm, &[64, 173, 512, 255, 128, 401]);
    }
}

// A looping second of stereo tones and percussive attacks, extended for wraparound.
fn signal(rate: u32) -> Vec<f32> {
    let mut pcm = Vec::with_capacity((rate as usize + MAX_FRAMES) * 2);
    for i in 0..rate {
        let t = i as f32 / rate as f32;
        let kick = 0.6 * (-24.0 * (t % 0.5)).exp() * (TAU * 80.0 * t).sin();
        pcm.push(kick + 0.2 * (TAU * 440.0 * t).sin());
        pcm.push(kick + 0.2 * (TAU * 660.0 * t).sin());
    }
    pcm.extend_from_within(..MAX_FRAMES * 2);
    pcm
}

fn measure(rate: u32, pcm: &[f32], sizes: &[usize]) {
    let (mut analyzer, mut reader) = Analyzer::new(rate, 2, MAX_FRAMES).unwrap();
    let mut timings = Vec::with_capacity(BLOCKS);
    let mut first = 0_u64;
    let mut misses = 0;
    let mut warmup_drops = 0;
    let mut render_frames = 0;
    for i in 0..WARMUP + BLOCKS {
        if i == WARMUP {
            warmup_drops = reader.read(&mut []).0.dropped_onsets;
        }
        let frames = sizes[i % sizes.len()];
        let offset = (first % u64::from(rate)) as usize * 2;
        let block = &pcm[offset..offset + frames * 2];
        let start = Instant::now();
        let snapshot = analyzer.process(block, first).unwrap();
        let elapsed = start.elapsed();
        black_box(snapshot);
        if i >= WARMUP {
            let deadline = (frames as f64 / f64::from(rate)).min(0.002);
            if elapsed.as_secs_f64() >= deadline {
                misses += 1;
            }
            timings.push(elapsed.as_secs_f64() * 1e6);
        }
        first += frames as u64;
        render_frames += frames;
        if render_frames >= rate as usize / 60 {
            render_frames -= rate as usize / 60;
            let mut events = [Onset::default(); 16];
            black_box(reader.read(&mut events));
            black_box(events);
        }
    }
    timings.sort_unstable_by(f64::total_cmp);
    let percentile = |p: usize| timings[BLOCKS * p / 100 - 1];
    let label = if sizes.len() == 1 {
        sizes[0].to_string()
    } else {
        "mixed".into()
    };
    println!(
        "{rate:5} {label:>7} {:9.2} {:9.2} {:9.2} {:9.2} {misses:8} {:9}",
        percentile(50),
        percentile(95),
        percentile(99),
        percentile(100),
        reader.read(&mut []).0.dropped_onsets - warmup_drops
    );
}
