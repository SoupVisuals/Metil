use crate::{capture::Capture, mood::Live};
use anyhow::{Context, Result, ensure};
use cpal::traits::{DeviceTrait, HostTrait, StreamTrait};
use metil::cache::HOP;
use std::{
    process::Command,
    sync::{
        Arc,
        atomic::{AtomicU64, Ordering},
    },
    time::Instant,
};
use std::{thread, time::Duration};

// Explicit opt-in even for --include-ignored: this test plays audible music.
#[test]
#[ignore = "Requires Windows audio output, Careful Now, FFmpeg and MERT"]
fn wasapi_replay() -> Result<()> {
    if std::env::var("METIL_PLAY_TEST").as_deref() != Ok("1") {
        return Ok(());
    }
    ensure!(std::env::var_os("METIL_MEMORY_ONLY").is_some());
    let device = cpal::default_host()
        .default_output_device()
        .context("No output")?;
    let config = device.default_output_config()?;
    let rate = config.sample_rate();
    let channels = config.channels() as usize;
    println!("WASAPI {rate} Hz, {channels} channels");
    let stride = rate as usize * channels;
    let pcm = sequence(rate, channels)?;
    play(device, config, pcm, stride, channels, rate)
}

fn sequence(rate: u32, channels: usize) -> Result<Vec<f32>> {
    let stride = rate as usize * channels;
    let decoded = Command::new("ffmpeg")
        .args([
            "-nostdin",
            "-v",
            "error",
            "-i",
            "../music/Careful Now.mp3",
            "-t",
            "52",
            "-ar",
            &rate.to_string(),
            "-ac",
            &channels.to_string(),
            "-f",
            "f32le",
            "pipe:1",
        ])
        .output()?;
    ensure!(
        decoded.status.success(),
        "{}",
        String::from_utf8_lossy(&decoded.stderr)
    );
    let track: Vec<_> = decoded
        .stdout
        .as_chunks::<4>()
        .0
        .iter()
        .copied()
        .map(f32::from_le_bytes)
        .collect();
    ensure!(track.len() >= 52 * stride);
    let mut pcm = Vec::new();
    for (start, end) in [(0, 12), (45, 52), (0, 8), (45, 51)] {
        pcm.extend(track[start * stride..end * stride].iter().map(|s| s * 0.12));
    }
    // Overlay an 80 ms chime five seconds into the repeat.
    for (i, frame) in pcm[24 * stride..]
        .chunks_exact_mut(channels)
        .take(rate as usize * 8 / 100)
        .enumerate()
    {
        let t = i as f32 / rate as f32;
        let tone = 0.032
            * (std::f32::consts::TAU * 880. * t).sin()
            * (std::f32::consts::PI * t / 0.08).sin();
        for x in frame {
            *x += tone;
        }
    }
    Ok(pcm)
}

#[test]
#[ignore = "Requires Careful Now and FFmpeg"]
fn offline_replay_with_chime() -> Result<()> {
    for rate in [44100, 48000] {
        let pcm = sequence(rate, 2)?;
        let mut cache = crate::system_cache::StreamCache::open(None, rate, 2)?;
        let mut counts = [(0, 0); 4];
        for (i, block) in pcm.as_chunks::<{ 2 * HOP }>().0.iter().enumerate() {
            let (_, hit) = cache.process(block);
            let t = (i * HOP) as f32 / rate as f32;
            let window = match t {
                19.5..24.0 => 0,
                24.02..24.08 => 1,
                24.3..27.0 => 2,
                27.3..32.9 => 3,
                _ => continue,
            };
            counts[window].0 += usize::from(hit);
            counts[window].1 += 1;
        }
        println!("{rate} Hz cache hits/blocks {counts:?}");
        for (i, (hits, total)) in counts.into_iter().enumerate() {
            if i == 1 {
                assert!(hits * 2 < total);
            } else {
                assert!(hits * 10 > total * 9);
            }
        }
    }
    Ok(())
}

fn play(
    device: cpal::Device,
    config: cpal::SupportedStreamConfig,
    pcm: Vec<f32>,
    stride: usize,
    channels: usize,
    rate: u32,
) -> Result<()> {
    let pcm = Arc::new(pcm);
    let output = pcm.clone();
    let mut capture = Capture::open()?;
    let mut peak = 0.0_f32;
    for _ in 0..100 {
        thread::sleep(Duration::from_millis(20));
        peak = peak.max(capture.sample().rms);
    }
    println!("Preflight max block RMS: {peak:.6}");
    ensure!(peak < 0.0001, "Other audio present before playback");
    let mut reference = Live::open(rate).context("MERT unavailable")?;
    let progress = Arc::new(AtomicU64::new(0));
    let sent = progress.clone();
    let mut pos = 0;
    let stream = device.build_output_stream(
        config.into(),
        move |dst: &mut [f32], _| {
            let n = dst.len().min(output.len() - pos);
            dst[..n].copy_from_slice(&output[pos..pos + n]);
            dst[n..].fill(0.);
            pos += n;
            sent.store(pos as u64, Ordering::Release);
        },
        |e| eprintln!("output: {e}"),
        None,
    )?;
    stream.play()?;
    let start = Instant::now();
    let mut fed = 0;
    let mut direct = None;
    let mut cached = false;
    let mut next = stride;
    let mut matches = 0;
    let mut compared = 0;
    let mut hits = 0;
    while fed + HOP * channels <= pcm.len() {
        ensure!(start.elapsed().as_secs() < 45 && !capture.failed.load(Ordering::Relaxed));
        let limit = progress.load(Ordering::Acquire) as usize;
        while fed + HOP * channels <= limit {
            direct = reference.feed(&pcm[fed..fed + HOP * channels], channels);
            fed += HOP * channels;
        }
        let s = capture.sample();
        let t = fed as f32 / stride as f32;
        if cached != capture.cached {
            cached = capture.cached;
            println!("{t:.3}s cached={cached}");
        }
        if fed >= next {
            next += stride;
            let a = direct.map(|e| e.label().0);
            let b = capture.emotion.map(|e| e.label().0);
            println!(
                "{t:.2}s gen={} rms={:.4} bpm={:.2} beats={} file={a:?} loopback={b:?}",
                s.generation,
                s.rms,
                s.rhythm.map_or(0., |r| r.bpm),
                s.beat_count
            );
            if a.is_some() && b.is_some() {
                compared += 1;
                matches += usize::from(a == b);
            }
            hits += usize::from(cached && t >= 20.);
        }
        thread::sleep(Duration::from_millis(5));
    }
    println!("labels {matches}/{compared}, cached samples {hits}");
    ensure!(compared > 0 && hits > 0);
    Ok(())
}
