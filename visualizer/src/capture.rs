use crate::{
    mood::{Emotion, Live},
    system_cache::StreamCache,
};
use anyhow::{Context, Result, ensure};
use cpal::traits::{DeviceTrait, HostTrait, StreamTrait};
use metil::{Snapshot, cache::HOP};
use std::{
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    },
    thread::{self, JoinHandle},
    time::{Duration, Instant},
};

struct Packet {
    pcm: [f32; HOP * 2],
    gap: bool,
}

// Only the indicator has hysteresis. A cache miss still uses live PCM
// immediately, including notifications and seeks. Measure in audio frames,
// so dropping UI frames cannot change the decision.
struct CacheStatus {
    weight: f32,
    coverage: f32,
    shown: bool,
    generation: Option<u64>,
}

impl CacheStatus {
    fn new(rate: u32) -> Self {
        Self {
            weight: 1. - (-(HOP as f32) / (0.16 * rate as f32)).exp(),
            coverage: 0.,
            shown: false,
            generation: None,
        }
    }

    fn update(&mut self, snapshot: &Snapshot, hit: bool) -> bool {
        if snapshot.end_frame.is_some() && self.generation != Some(snapshot.generation) {
            self.generation = Some(snapshot.generation);
            self.coverage = 0.;
            self.shown = false;
        }
        self.coverage += self.weight * (f32::from(hit) - self.coverage);
        self.shown = self.coverage >= if self.shown { 0.30 } else { 0.80 };
        self.shown
    }
}

pub struct Capture {
    stream: Option<cpal::Stream>,
    worker: Option<JoinHandle<()>>,
    output: triple_buffer::Output<(Snapshot, bool, f32, Option<Emotion>)>,
    pub emotion: Option<Emotion>,
    pub failed: Arc<AtomicBool>,
    pub timings: rtrb::Consumer<f32>,
    pub cached: bool,
    pub buildup: f32,
    pub rate: u32,
}

impl Capture {
    pub fn open() -> Result<Self> {
        let device = cpal::default_host()
            .default_output_device()
            .context("No output device")?;
        let config = device.default_output_config()?;
        let rate = config.sample_rate();
        let channels = config.channels() as usize;
        ensure!(
            config.sample_format() == cpal::SampleFormat::F32,
            "Expected float output"
        );
        let dir = std::env::var_os("LOCALAPPDATA")
            .filter(|_| std::env::var_os("METIL_MEMORY_ONLY").is_none())
            .map(|root| {
                std::path::PathBuf::from(root)
                    .join("Metil")
                    .join("system-cache")
                    .join(format!("{rate}-{channels}"))
            });
        let mut cache = StreamCache::open(dir, rate, channels)?;
        let (mut sender, mut receiver) = rtrb::RingBuffer::<Packet>::new(128);
        let (mut measurements, timings) = rtrb::RingBuffer::new(512);
        let (mut publisher, output) =
            triple_buffer::triple_buffer(&(Snapshot::default(), false, 0., None));
        let failed = Arc::new(AtomicBool::new(false));
        let error = failed.clone();
        let xrun = Arc::new(AtomicBool::new(false));
        let discontinuity = xrun.clone();
        let mut buffer = [0.; HOP * 2];
        let mut used = 0;
        let mut gap = false;
        let mut last = Instant::now();
        let timeout = Duration::from_millis(150);
        let stream = device.build_input_stream(
            config.into(),
            move |mut pcm: &[f32], _: &_| {
                let now = Instant::now();
                if xrun.swap(false, Ordering::Relaxed) || now.duration_since(last) > timeout {
                    gap = true;
                    used = 0;
                }
                last = now;
                while !pcm.is_empty() {
                    let len = (HOP * channels - used).min(pcm.len());
                    buffer[used..used + len].copy_from_slice(&pcm[..len]);
                    pcm = &pcm[len..];
                    used += len;
                    if used == HOP * channels {
                        gap = sender.push(Packet { pcm: buffer, gap }).is_err();
                        used = 0;
                    }
                }
            },
            move |err| {
                if err.kind() == cpal::ErrorKind::Xrun {
                    discontinuity.store(true, Ordering::Relaxed)
                } else {
                    error.store(true, Ordering::Relaxed)
                }
            },
            None,
        )?;
        stream.play()?;
        let worker = thread::Builder::new()
            .name("metil-loopback".into())
            .spawn(move || {
                let mut mood = Live::open(rate);
                let mut status = CacheStatus::new(rate);
                let mut generation = None;
                let mut active = None::<Instant>;
                loop {
                    if let Ok(packet) = receiver.pop() {
                        if packet.gap {
                            cache.gap();
                            status = CacheStatus::new(rate);
                        }
                        let start = Instant::now();
                        let (snapshot, hit) = cache.process(&packet.pcm[..HOP * channels]);
                        // Dropping diagnostics must never stall the capture worker.
                        let _ = measurements.push(start.elapsed().as_secs_f32() * 1e6);
                        let emotion = mood.as_mut().and_then(|model| {
                            snapshot.end_frame?;
                            if packet.gap || generation != Some(snapshot.generation) {
                                model.reset();
                                generation = Some(snapshot.generation);
                            }
                            model.feed(&packet.pcm[..HOP * channels], channels)
                        });
                        let cached = status.update(&snapshot, hit);
                        publisher.write((snapshot, cached, cache.buildup, emotion));
                        active = Some(Instant::now());
                    } else if receiver.is_abandoned() {
                        cache.gap();
                        break;
                    } else {
                        if active.is_some_and(|t| t.elapsed() > timeout) {
                            publisher.write((Snapshot::default(), false, 0., None));
                            cache.gap();
                            status = CacheStatus::new(rate);
                            active = None;
                        }
                        thread::sleep(Duration::from_millis(1));
                    }
                }
            })?;
        Ok(Self {
            stream: Some(stream),
            emotion: None,
            worker: Some(worker),
            output,
            failed,
            timings,
            cached: false,
            buildup: 0.,
            rate,
        })
    }

    pub fn sample(&mut self) -> Snapshot {
        let (snapshot, cached, buildup, emotion) = *self.output.read();
        self.emotion = emotion;
        self.buildup = buildup;
        self.cached = cached;
        snapshot
    }
}
impl Drop for Capture {
    fn drop(&mut self) {
        drop(self.stream.take());
        if let Some(worker) = self.worker.take() {
            let _ = worker.join();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn status_requires_sustained_matches_and_resets_on_discontinuity() {
        for rate in [44100, 48000] {
            let mut status = CacheStatus::new(rate);
            let mut sample = Snapshot {
                end_frame: Some(HOP as u64),
                ..Default::default()
            };
            let second = rate as usize / HOP;
            for i in 0..second {
                assert!(!status.update(&sample, i % 2 == 0));
            }
            for _ in 0..second {
                status.update(&sample, true);
            }
            for i in 0..second {
                assert!(status.update(&sample, i % 20 >= 4));
            }
            for _ in 0..second / 10 {
                assert!(status.update(&sample, false));
            }
            for _ in 0..second / 6 {
                status.update(&sample, false);
            }
            assert!(!status.shown);
            for _ in 0..second {
                status.update(&sample, true);
            }
            sample.generation += 1;
            assert!(!status.update(&sample, true));
        }
    }
}
