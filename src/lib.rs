//! Streaming PCM analysis. Move the returned Reader to the render thread.
#![doc = include_str!("../README.md")]
#[cfg(feature = "cache")]
pub mod cache;
mod ffi;
mod fft;
mod music;
#[cfg(feature = "tuning")]
pub use music::Tuning;
mod onset;

use fft::{Bands, Window};
use onset::Detector;
use rtrb::{Consumer, Producer, RingBuffer};
use triple_buffer::{Input, Output, triple_buffer};

pub const EVENT_CAPACITY: usize = 256;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    InvalidConfig,
    InvalidBlock,
    NonFinite,
    Discontinuity,
    FrameOverflow,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Self::InvalidConfig => {
                "expected 44100 or 48000 Hz, mono or stereo and a positive block limit"
            }
            Self::InvalidBlock => {
                "expected a nonempty block of complete frames within the configured limit"
            }
            Self::NonFinite => "non-finite PCM sample",
            Self::Discontinuity => "reset before changing the stream position",
            Self::FrameOverflow => "frame index overflow",
        })
    }
}
impl std::error::Error for Error {}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Rhythm {
    pub bpm: f32,
    /// Fraction of a beat since the last pulse.
    pub phase: f32,
    pub confidence: f32,
}

/// Smoothed spectral descriptors in [0, 1] for choosing a visual palette.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Mood {
    pub brightness: f32,
    pub intensity: f32,
}

#[derive(Default, Clone, Copy, Debug, PartialEq)]
pub struct Snapshot {
    pub generation: u64,
    /// Exclusive end of the last block. None before the first block or after reset.
    pub end_frame: Option<u64>,
    pub peak: f32,
    pub rms: f32,
    /// Mean square across all samples in this block.
    pub energy: f32,
    pub spectrum: [f32; 32],
    pub bass: f32,
    pub mid: f32,
    pub high: f32,
    /// Most recent spectral flux, updated every 128 frames.
    pub attack: f32,
    pub dropped_onsets: u64,
    pub rhythm: Option<Rhythm>,
    pub mood: Option<Mood>,
    /// Cumulative within this generation, including predicted beats.
    pub beat_count: u64,
    pub last_beat_frame: Option<u64>,
}

#[derive(Default, Clone, Copy, Debug, PartialEq)]
pub struct Onset {
    pub generation: u64,
    /// Index of the last frame used for detection.
    pub frame: u64,
    pub strength: f32,
}

pub struct Reader {
    snapshots: Output<Snapshot>,
    events: Consumer<Onset>,
}

impl Reader {
    /// Copy a coherent snapshot and up to out.len() events. Excess events stay queued.
    pub fn read(&mut self, out: &mut [Onset]) -> (Snapshot, usize) {
        let snapshot = *self.snapshots.read();
        let mut count = 0;
        while let Ok(&event) = self.events.peek() {
            if event.generation == snapshot.generation {
                if count == out.len() || snapshot.end_frame.is_none_or(|end| event.frame >= end) {
                    break;
                }
                out[count] = event;
                count += 1;
            } else if event.generation > snapshot.generation {
                break;
            }
            // Only this consumer can remove the item we peeked.
            let _ = self.events.pop();
        }
        (snapshot, count)
    }
}

fn rhythm_bins<'a>(bins: &[f32], gain: f32, dst: &'a mut [f32]) -> &'a [f32] {
    for (out, &bin) in dst.iter_mut().zip(bins) {
        *out = bin * gain;
    }
    dst
}

pub struct Analyzer {
    channels: usize,
    max_frames: usize,
    short: Window<512>,
    long: Window<2048>,
    bands: Bands,
    detector: Detector,
    rhythm_gain: music::RhythmGain,
    tracker: music::Tracker,
    correlation: music::Correlation,
    reserve: music::Tracker,
    last_from_reserve: bool,
    filtered: music::FilteredAttacks,
    percussion: music::Percussion,
    atmosphere: music::Atmosphere,
    spectrum_dt: f32,
    phase: usize,
    hop_energy: f32,
    hop_peak: f32,
    latest: Snapshot,
    snapshots: Input<Snapshot>,
    events: Producer<Onset>,
}

impl Analyzer {
    /// Offline calibration only. Configure before processing the first block.
    #[cfg(feature = "tuning")]
    pub fn set_tuning(&mut self, tuning: Tuning) {
        self.tracker.tuning = tuning;
    }

    pub fn new(
        sample_rate: u32,
        channels: usize,
        max_frames: usize,
    ) -> Result<(Self, Reader), Error> {
        if !matches!(sample_rate, 44100 | 48000) || !matches!(channels, 1 | 2) || max_frames == 0 {
            return Err(Error::InvalidConfig);
        }
        let latest = Snapshot::default();
        let (input, snapshots) = triple_buffer(&latest);
        let (producer, events) = RingBuffer::new(EVENT_CAPACITY);
        Ok((
            Self {
                channels,
                max_frames,
                short: Window::new(channels),
                long: Window::new(channels),
                bands: Bands::new(sample_rate),
                detector: Detector::new(sample_rate),
                rhythm_gain: Default::default(),
                tracker: music::Tracker::new(sample_rate),
                correlation: Default::default(),
                reserve: music::Tracker::new(sample_rate),
                last_from_reserve: false,
                filtered: Default::default(),
                percussion: Default::default(),
                atmosphere: Default::default(),
                spectrum_dt: 512. / sample_rate as f32,
                phase: 0,
                hop_energy: 0.,
                hop_peak: 0.,
                latest,
                snapshots: input,
                events: producer,
            },
            Reader { snapshots, events },
        ))
    }

    /// Start a fresh timeline. Reader discards old events on its next read.
    pub fn reset(&mut self) {
        self.short.reset();
        self.long.reset();
        self.detector.reset();
        self.rhythm_gain = Default::default();
        self.tracker.reset();
        self.correlation = Default::default();
        self.reserve.reset();
        self.last_from_reserve = false;
        self.filtered = Default::default();
        self.percussion = Default::default();
        self.atmosphere = Default::default();
        self.hop_energy = 0.;
        self.hop_peak = 0.;
        self.phase = 0;
        self.latest = Snapshot {
            generation: self.latest.generation.wrapping_add(1),
            ..Snapshot::default()
        };
        self.snapshots.write(self.latest);
    }

    /// Feed normalized interleaved PCM. Rejected blocks leave all state unchanged.
    pub fn process(&mut self, pcm: &[f32], first_frame: u64) -> Result<Snapshot, Error> {
        let frames = pcm.len() / self.channels;
        if frames == 0 || frames > self.max_frames || !pcm.len().is_multiple_of(self.channels) {
            return Err(Error::InvalidBlock);
        }
        let end = first_frame
            .checked_add(frames as u64)
            .ok_or(Error::FrameOverflow)?;
        if self
            .latest
            .end_frame
            .is_some_and(|expected| expected != first_frame)
        {
            return Err(Error::Discontinuity);
        }
        if pcm.iter().any(|x| !x.is_finite()) {
            return Err(Error::NonFinite);
        }
        let mut peak = 0.0_f32;
        let mut sum = 0.0_f64;
        for (index, frame) in pcm.chunks_exact(self.channels).enumerate() {
            for &x in frame {
                peak = peak.max(x.abs());
                sum += f64::from(x) * f64::from(x);
                self.hop_energy += x * x;
                self.hop_peak = self.hop_peak.max(x.abs());
            }
            self.short.push(frame);
            self.long.push(frame);
            self.phase += 1;
            if self.phase.is_multiple_of(128) {
                let short = self.short.magnitudes();
                let level =
                    (std::mem::take(&mut self.hop_energy) / (128 * self.channels) as f32).sqrt();
                let gain = self.rhythm_gain.update(
                    level,
                    std::mem::take(&mut self.hop_peak),
                    self.spectrum_dt * 0.25,
                );
                let (strength, triggered, rhythm_onset) = self.detector.analyze(short, gain);
                self.latest.attack = strength;
                self.tracker
                    .observe_flux(&mut self.correlation, strength * gain);
                let long = (self.phase == 512).then(|| self.long.magnitudes());
                let mut scaled_short = [0.; 129];
                let mut scaled_long = [0.; 400];
                let short = rhythm_bins(short, gain, &mut scaled_short);
                let rhythm_long = long.map(|bins| rhythm_bins(bins, gain, &mut scaled_long));
                let percussion = self.percussion.advance(
                    short,
                    rhythm_long,
                    rhythm_onset,
                    self.detector.high_flux,
                    self.tracker.parameters(),
                    self.spectrum_dt * 0.25,
                );
                let level = level * gain;
                let primary = self
                    .tracker
                    .advance(percussion, &self.percussion, level, false);
                let (rhythm, beat) = self.filtered.advance(
                    &mut self.reserve,
                    rhythm_long,
                    &self.percussion,
                    level,
                    self.spectrum_dt,
                    primary,
                );
                self.latest.rhythm = rhythm;
                if beat {
                    let frame = first_frame + index as u64;
                    let from_reserve = primary.0.is_none();
                    // Only suppress duplicates across a handover. The primary
                    // grid retains its own timing through tempo changes.
                    let duplicate = from_reserve != self.last_from_reserve
                        && self.latest.last_beat_frame.is_some_and(|last| {
                            (frame - last) as f32 * (self.spectrum_dt / 512.) < 0.18
                        });
                    if !duplicate {
                        self.last_from_reserve = from_reserve;
                        self.latest.beat_count += 1;
                        self.latest.last_beat_frame = Some(frame);
                    }
                }
                if triggered {
                    let event = Onset {
                        generation: self.latest.generation,
                        frame: first_frame + index as u64,
                        strength,
                    };
                    if self.events.push(event).is_err() {
                        self.latest.dropped_onsets += 1;
                    }
                }
                if let Some(bins) = long {
                    self.phase = 0;
                    (
                        self.latest.spectrum,
                        self.latest.bass,
                        self.latest.mid,
                        self.latest.high,
                    ) = self.bands.measure(bins);
                    self.latest.mood = self
                        .atmosphere
                        .update(&self.latest.spectrum, self.spectrum_dt);
                }
            }
        }
        self.latest.end_frame = Some(end);
        self.latest.peak = peak;
        self.latest.energy = (sum / pcm.len() as f64) as f32;
        self.latest.rms = self.latest.energy.sqrt();
        self.snapshots.write(self.latest);
        Ok(self.latest)
    }
}
