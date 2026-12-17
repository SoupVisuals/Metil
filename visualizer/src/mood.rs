//! Optional MERT music emotion model. All model I/O, resampling and inference
//! run outside the render thread and CPAL callbacks.
use anyhow::{Result, ensure};
use ort::{session::Session, value::TensorRef};
use std::{
    path::{Path, PathBuf},
    sync::OnceLock,
};

const RATE: usize = 24_000;
const WINDOW: usize = 4;
const STEP: usize = 1;
const MODEL: &str = "mert_emotion_int8.onnx";
const DLL: &str = "onnxruntime.dll";

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Emotion {
    pub valence: f32,
    pub arousal: f32,
    // Separate from the neural outputs. Detached, short notes can be
    // playful even when the model rates the recording as low energy.
    pub detached: bool,
}

impl Emotion {
    // Articulation alone cannot distinguish a light motif from sad staccato.
    // Share the boundary with the radar instead of voting twice.
    pub fn playful_margin(self) -> f32 {
        if !self.detached {
            return -1.;
        }
        (self.valence - 0.54)
            .min(self.arousal - 0.30)
            .min(0.72 - self.arousal)
    }

    pub fn label(self) -> (&'static str, u32) {
        if self.playful_margin() > 0. {
            return ("Playful", 0x85e5b0);
        }
        match (self.valence, self.arousal) {
            (v, a) if (v - 0.5).hypot(a - 0.5) < 0.085 => ("Neutral", 0x98a9c4),
            (v, a) if v >= 0.5 && a >= 0.5 => ("Upbeat", 0xffbc78),
            (_, a) if a >= 0.5 => ("Tense", 0xf48da2),
            (v, _) if v >= 0.5 => ("Calm", 0x63ebdc),
            _ => ("Melancholy", 0x98aaff),
        }
    }
}

fn assets() -> PathBuf {
    if let Ok(exe) = std::env::current_exe()
        && let Some(dir) = exe.parent()
    {
        let local = dir.join("models");
        if local.is_dir() {
            return local;
        }
    }
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap()
        .join("models")
}
fn available() -> bool {
    std::env::var_os("METIL_NO_MERT").is_none()
        && assets().join(MODEL).is_file()
        && assets().join(DLL).is_file()
}
fn check(path: &Path, expected: &str) -> Result<()> {
    let hash = blake3::Hasher::new()
        .update_reader(std::fs::File::open(path)?)?
        .finalize();
    ensure!(
        hash.to_hex().as_str() == expected,
        "Unexpected file {}",
        path.display()
    );
    Ok(())
}

// MERT's V/A estimates can move together. Measure activity separately
// from gain-normalized spectral changes on the same mono input.
struct Activity {
    fft: Arc<dyn realfft::RealToComplex<f32>>,
    window: [f32; 1024],
}
impl Activity {
    fn new() -> Self {
        Self {
            fft: realfft::RealFftPlanner::new().plan_fft_forward(1024),
            window: std::array::from_fn(|i| {
                0.5 - 0.5 * (std::f32::consts::TAU * i as f32 / 1023.).cos()
            }),
        }
    }

    fn measure(&self, input: &[f32]) -> f32 {
        let mut work = self.fft.make_input_vec();
        let mut bins = self.fft.make_output_vec();
        let mut scratch = self.fft.make_scratch_vec();
        let mut prev = [0.; 380];
        let (mut energy, mut change, mut treble) = (0., 0., 0.);
        for (i, frame) in input.windows(1024).step_by(RATE / 50).enumerate() {
            for ((y, x), w) in work.iter_mut().zip(frame).zip(&self.window) {
                *y = x * w;
            }
            self.fft
                .process_with_scratch(&mut work, &mut bins, &mut scratch)
                .unwrap();
            let (mut total, mut flux, mut high) = (0., 0., 0.);
            // 47 Hz to 8.9 kHz, with extra weight for attacks above 2.5 kHz.
            for k in 2..380 {
                let mag = bins[k].norm();
                let rise = (mag - prev[k]).max(0.).powi(2);
                total += mag * mag;
                flux += rise;
                if k >= 107 {
                    high += rise;
                }
                prev[k] = mag;
            }
            energy += total.sqrt();
            if i > 0 {
                change += flux.sqrt();
                treble += high.sqrt();
            }
        }
        if energy < 1e-5 {
            return 0.5;
        }
        // Reference flux ratios for moderate activity. No track-specific state.
        (0.5 + 2. * (change / energy - 0.29) + 3. * (treble / energy - 0.063)).clamp(0., 1.)
    }
}

fn combine(valence: f32, arousal: f32, activity: f32, detached: bool) -> Emotion {
    // Percussion is evidence of energy, but not necessarily of negative
    // valence. Only disambiguate near-neutral model outputs.
    Emotion {
        valence: (valence - (activity - 0.5) * 0.12 * (1. - (valence - 0.5).abs() / 0.12).max(0.))
            .clamp(0., 1.),
        arousal: 0.60 * arousal + 0.40 * activity,
        detached,
    }
}

struct Model(Session, Activity);
impl Model {
    fn open() -> Result<Self> {
        static INIT: OnceLock<Result<(), String>> = OnceLock::new();
        INIT.get_or_init(|| Self::init().map_err(|e| e.to_string()))
            .as_ref()
            .map_err(|e| anyhow::anyhow!("{e}"))?;
        let builder = Session::builder()?
            .with_intra_threads(2)?
            .with_inter_threads(1)?
            .with_intra_op_spinning(false)?;
        Ok(Self(
            builder.commit_from_file(assets().join(MODEL))?,
            Activity::new(),
        ))
    }
    fn init() -> Result<()> {
        let dll = assets().join(DLL);
        check(
            &dll,
            "6c046f82c64eac25a813b5d15a5888d556690ec33507314ee00b2b92a4ddfe3c",
        )?;
        check(
            &assets().join(MODEL),
            "9a4938b2e0dd858e7b750e1b8a69605661181ae0d4cb3f449e15af1ddb34ffb7",
        )?;
        ort::init_from(dll)?.with_telemetry(false).commit();
        Ok(())
    }
    fn predict(&mut self, mono: &[f32], rate: usize) -> Result<Option<Emotion>> {
        let input = resample(mono, rate);
        let power = input.iter().map(|x| x * x).sum::<f32>() / input.len() as f32;
        if !power.is_finite() || power < 1e-6 {
            return Ok(None);
        }
        let tensor = TensorRef::from_array_view(([1, input.len()], &input[..]))?;
        let outputs = self.0.run(ort::inputs!["audio_waveform"=>tensor])?;
        let (_, values) = outputs["valence_arousal"].try_extract_tensor::<f32>()?;
        ensure!(
            values.len() == 2 && values.iter().all(|x| (0.0..=1.).contains(x)),
            "Invalid MERT result"
        );
        Ok(Some(combine(
            values[0],
            values[1],
            self.1.measure(&input),
            detached_notes(&input),
        )))
    }
}

// Count short attacks surrounded by quieter gaps using a gain-relative
// threshold. Demand a recurring pulse to reject a single break or fade.
fn detached_notes(input: &[f32]) -> bool {
    let envelope: Vec<f32> = input
        .as_chunks::<{ RATE / 50 }>()
        .0
        .iter()
        .map(|block| (block.iter().map(|x| x * x).sum::<f32>() / block.len() as f32).sqrt())
        .collect();
    let n = envelope.len();
    if n < 150 {
        return false;
    }
    let mut sorted = envelope.clone();
    sorted.sort_unstable_by(f32::total_cmp);
    let peak = sorted[n * 9 / 10];
    if peak < 0.001 || sorted[n / 5] > 0.26 * peak {
        return false;
    }
    let mut start = None;
    let mut hits = Vec::new();
    for (i, w) in envelope.windows(3).enumerate() {
        let level = (w[0] + 2. * w[1] + w[2]) * 0.25;
        if level < 0.30 * peak {
            if let Some(at) = start.take()
                && (2..=18).contains(&(i - at))
            {
                hits.push(at);
            }
        } else if level > 0.70 * peak && start.is_none() {
            start = Some(i);
        }
    }
    if hits.len() < 4 || hits.len() * 75 < n {
        return false;
    }
    // Candidate periods 340–900 ms, accepting rests between attacks.
    (17..=45).any(|period| {
        let regular = hits
            .windows(2)
            .filter(|w| {
                let gap = w[1] - w[0];
                let steps = (gap + period / 2) / period;
                (1..=3).contains(&steps) && gap.abs_diff(steps * period) <= 3
            })
            .count();
        regular * 3 >= (hits.len() - 1) * 2
    })
}

// Windowed sinc low-pass, precomputed for the 80 possible 44.1 kHz
// fractional offsets (44100/24000 = 147/80), or one for 48 kHz.
fn resample(mono: &[f32], rate: usize) -> Vec<f32> {
    use std::f32::consts::PI;
    let phases = if rate == 48000 { 1 } else { 80 };
    let cutoff = 0.92 * RATE as f32 / rate as f32;
    let mut kernel = vec![[0.; 32]; phases];
    for (p, row) in kernel.iter_mut().enumerate() {
        for (i, tap) in row.iter_mut().enumerate() {
            let x = i as f32 - 15. - p as f32 / phases as f32;
            let sinc = if x == 0. {
                cutoff
            } else {
                (PI * x * cutoff).sin() / (PI * x)
            };
            *tap = sinc * (0.5 + 0.5 * (PI * x / 16.).cos());
        }
        let sum = row.iter().sum::<f32>();
        for tap in row {
            *tap /= sum;
        }
    }
    let n = mono.len() * RATE / rate;
    let mut padded = vec![0.; mono.len() + 32];
    padded[15..15 + mono.len()].copy_from_slice(mono);
    let mut dst = Vec::with_capacity(n);
    for i in 0..n {
        let at = i * rate / RATE;
        let p = (i * rate % RATE) * phases / RATE;
        dst.push(
            padded[at..at + 32]
                .iter()
                .zip(&kernel[p])
                .map(|(x, w)| x * w)
                .sum(),
        );
    }
    dst
}

use metil::cache::HOP;
use std::{
    collections::VecDeque,
    sync::{
        Arc,
        atomic::{AtomicU64, Ordering},
    },
    thread,
    time::Duration,
};

fn spawn(task: impl FnOnce() -> Result<()> + Send + 'static) -> Option<()> {
    thread::Builder::new()
        .name("metil-mert".into())
        .spawn(move || {
            if let Err(error) = task() {
                eprintln!("MERT unavailable, using spectrum: {error:#}");
            }
        })
        .map_err(|e| eprintln!("MERT thread unavailable: {e}"))
        .ok()
        .map(|_| ())
}

fn mono(frame: &[f32]) -> f32 {
    if frame.len() == 1 {
        frame[0]
    } else {
        (frame[0] + frame[1]) * 0.5
    }
}

#[derive(Clone, Copy, Default)]
struct Prediction {
    generation: u64,
    frame: u64,
    emotion: Option<Emotion>,
}

struct Packet {
    generation: u64,
    frame: u64,
    samples: [f32; HOP],
}

pub struct Live {
    send: rtrb::Producer<Packet>,
    result: triple_buffer::Output<Prediction>,
    generation: u64,
    frame: u64,
    rate: usize,
}

impl Live {
    pub fn open(rate: u32) -> Option<Self> {
        if !available() {
            return None;
        }
        let rate = rate as usize;
        let (send, mut input) = rtrb::RingBuffer::<Packet>::new(8 * rate / HOP);
        let (mut output, result) = triple_buffer::triple_buffer(&Prediction::default());
        spawn(move || {
            let mut model = Model::open()?;
            let capacity = rate * WINDOW;
            let mut history = VecDeque::with_capacity(capacity + HOP);
            let mut predictions = [None; 9];
            let mut generation = 0;
            let mut frame = 0;
            let mut next = rate * 3;
            while !input.is_abandoned() {
                while let Ok(packet) = input.pop() {
                    if generation != packet.generation {
                        generation = packet.generation;
                        history.clear();
                        predictions.fill(None);
                        next = rate * 3;
                    }
                    frame = packet.frame;
                    history.extend(packet.samples);
                    if history.len() > capacity {
                        history.drain(..history.len() - capacity);
                    }
                }
                if frame >= next as u64 && !history.is_empty() {
                    next = frame as usize + rate * STEP;
                    predictions.rotate_left(1);
                    predictions[8] = model.predict(history.make_contiguous(), rate)?;
                    let emotion = contextual(&predictions, 8);
                    output.write(Prediction {
                        generation,
                        frame,
                        emotion,
                    });
                } else {
                    thread::sleep(Duration::from_millis(20));
                }
            }
            Ok(())
        })?;
        Some(Self {
            send,
            result,
            generation: 0,
            frame: 0,
            rate,
        })
    }
    pub fn reset(&mut self) {
        self.generation = self.generation.wrapping_add(1);
        self.frame = 0;
    }
    pub fn feed(&mut self, pcm: &[f32], channels: usize) -> Option<Emotion> {
        if self.send.is_abandoned() {
            return None;
        }
        self.frame += HOP as u64;
        let samples = std::array::from_fn(|i| mono(&pcm[i * channels..(i + 1) * channels]));
        if self
            .send
            .push(Packet {
                generation: self.generation,
                frame: self.frame,
                samples,
            })
            .is_err()
        {
            self.reset();
            return None;
        }
        let p = *self.result.read();
        if p.generation == self.generation
            && self.frame.saturating_sub(p.frame) < (self.rate * 4) as u64
        {
            p.emotion
        } else {
            None
        }
    }
}

const VERSION: &[u8; 8] = b"MERTVA05";
type Timeline = Vec<Option<Emotion>>;

fn read_timeline(path: &Path, count: usize) -> Option<Timeline> {
    let len = 8 + count * 9;
    if std::fs::metadata(path).ok()?.len() != (len + 32) as u64 {
        return None;
    }
    let bytes = std::fs::read(path).ok()?;
    if bytes.len() != len + 32
        || &bytes[..8] != VERSION
        || blake3::hash(&bytes[..len]).as_bytes() != &bytes[len..]
    {
        return None;
    }
    bytes[8..len]
        .as_chunks::<9>()
        .0
        .iter()
        .map(|b| {
            let v = f32::from_le_bytes(b[..4].try_into().ok()?);
            let a = f32::from_le_bytes(b[4..8].try_into().ok()?);
            if v == -1. && a == -1. {
                Some(None)
            } else if (0.0..=1.).contains(&v) && (0.0..=1.).contains(&a) {
                Some(Some(Emotion {
                    valence: v,
                    arousal: a,
                    detached: b[8] != 0,
                }))
            } else {
                None
            }
        })
        .collect()
}

fn save_timeline(path: &Path, values: &Timeline) -> Result<()> {
    use std::io::Write;
    let mut bytes = VERSION.to_vec();
    for value in values {
        let (v, a) = value.map_or((-1., -1.), |m| (m.valence, m.arousal));
        bytes.extend(v.to_le_bytes());
        bytes.extend(a.to_le_bytes());
        bytes.push(u8::from(value.is_some_and(|v| v.detached)));
    }
    bytes.extend(blake3::hash(&bytes).as_bytes());
    let mut file = tempfile::NamedTempFile::new_in(path.parent().unwrap())?;
    file.write_all(&bytes)?;
    file.persist(path)?;
    Ok(())
}

pub struct Local {
    position: Arc<AtomicU64>,
    values: triple_buffer::Output<Timeline>,
    step: usize,
}

impl Local {
    pub fn open(
        pcm: Arc<Vec<f32>>,
        rate: u32,
        channels: usize,
        path: Option<PathBuf>,
    ) -> Option<Self> {
        if !available() {
            return None;
        }
        let rate = rate as usize;
        let step = rate * STEP;
        let frames = pcm.len() / channels;
        let count = frames.div_ceil(step);
        let position = Arc::new(AtomicU64::new(0));
        let cursor = position.clone();
        let (mut publish, values) = triple_buffer::triple_buffer(&vec![None; count]);
        spawn(move || {
            let mut timeline = path
                .as_deref()
                .and_then(|p| read_timeline(p, count))
                .unwrap_or_else(|| vec![None; count]);
            publish.write(timeline.clone());
            if timeline.iter().all(Option::is_some) {
                return Ok(());
            }
            let mut model = Model::open()?;
            let mut tried: Vec<_> = timeline.iter().map(Option::is_some).collect();
            let mut ahead = 0;
            let mut remaining = tried.iter().filter(|v| !**v).count();
            while remaining > 0 && Arc::strong_count(&cursor) > 1 {
                let slot = cursor.load(Ordering::Relaxed) as usize;
                // Start ahead when prediction takes longer than a slot.
                // Otherwise every result can arrive after playback passed it.
                let slot = (slot + ahead).min(count);
                // Prioritize playback, then fill the rest even while paused.
                let Some(i) = (slot..count.min(slot + 4))
                    .chain((0..slot).rev())
                    .chain(slot + 4..count)
                    .find(|&i| !tried[i])
                else {
                    break;
                };
                tried[i] = true;
                remaining -= 1;
                let window = rate * WINDOW;
                let start = (step * i + step / 2).saturating_sub(window / 2);
                let end = frames.min((step * i + step / 2 + window / 2).max(3 * rate));
                let mut samples: Vec<_> = pcm[start * channels..end * channels]
                    .chunks_exact(channels)
                    .map(mono)
                    .collect();
                samples.resize(samples.len().max(rate * 3), 0.);
                let start_time = std::time::Instant::now();
                timeline[i] = model.predict(&samples, rate)?;
                ahead = (start_time.elapsed().as_secs() as usize).min(3);
                publish.write(timeline.clone());
                if let Some(path) = path.as_deref()
                    && let Err(e) = save_timeline(path, &timeline)
                {
                    eprintln!("MERT cache: {e}");
                }
            }
            Ok(())
        })?;
        Some(Self {
            position,
            values,
            step,
        })
    }
    pub fn at(&mut self, frame: u64) -> Option<Emotion> {
        let slot = frame as usize / self.step;
        self.position.store(slot as u64, Ordering::Relaxed);
        interpolate(self.values.read(), frame as f64 / self.step as f64)
    }
}

// One vote per inference, regardless of render FPS. Use up to four
// neighbors on each side for files and only past windows on live input.
fn contextual(values: &[Option<Emotion>], i: usize) -> Option<Emotion> {
    let mut result = values.get(i).copied().flatten()?;
    let mut left = i;
    let mut right = i;
    while left > 0 && i - left < 8 && values[left - 1].is_some() {
        left -= 1;
    }
    while right + 1 < values.len() && right - i < 4 && values[right + 1].is_some() {
        right += 1;
    }
    left = left.max(right.saturating_sub(8));
    let notes = &values[left..=right];
    let detached = notes.iter().flatten().filter(|v| v.detached).count();
    // A repeated motif can contain rests. A single detached window
    // surrounded by sustained music is not evidence of a motif.
    result.detached = detached >= 3;

    let end = right.min(i + 2);
    let begin = left.max(end.saturating_sub(4));
    let recent = &values[begin..=end];
    if recent.len() < 3 {
        return Some(result);
    }
    // Two consistent strong observations can confirm a new live section
    // without waiting for a third vote. A single outlier cannot.
    if end == i
        && let Some(prev) = values[i - 1]
        && (prev.valence - result.valence).hypot(prev.arousal - result.arousal) < 0.10
        && (result.valence - 0.5).hypot(result.arousal - 0.5) > 0.30
    {
        result.valence = (result.valence + prev.valence) * 0.5;
        result.arousal = (result.arousal + prev.arousal) * 0.5;
        return Some(result);
    }
    let median = |field: fn(&Emotion) -> f32| {
        let mut buf = [0.; 5];
        for (dst, e) in buf.iter_mut().zip(recent.iter().flatten()) {
            *dst = field(e);
        }
        let n = recent.len();
        buf[..n].sort_unstable_by(f32::total_cmp);
        (buf[(n - 1) / 2] + buf[n / 2]) * 0.5
    };
    result.valence = median(|e| e.valence);
    result.arousal = median(|e| e.arousal);
    Some(result)
}

// Predictions refer to slot centers. Never bridge an unknown or silent slot.
fn interpolate(values: &[Option<Emotion>], position: f64) -> Option<Emotion> {
    let i = position.floor() as usize;
    let mut current = contextual(values, i)?;
    let delta = position - i as f64 - 0.5;
    let other = if delta < 0. {
        i.saturating_sub(1)
    } else {
        i + 1
    };
    if let Some(next) = contextual(values, other) {
        let t = delta.abs() as f32;
        current.valence += (next.valence - current.valence) * t;
        current.arousal += (next.arousal - current.arousal) * t;
    }
    Some(current)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn activity_distinguishes_sustained_and_percussive_sound_at_any_gain() {
        let meter = Activity::new();
        let tone: Vec<_> = (0..RATE)
            .map(|i| (i as f32 * std::f32::consts::TAU * 330. / RATE as f32).sin())
            .collect();
        let mut attacks = vec![0.; RATE];
        for burst in attacks.chunks_mut(RATE / 8) {
            burst[0] = 1.;
        }
        let calm = meter.measure(&tone);
        let tense = meter.measure(&attacks);
        assert_eq!(combine(0.5, 0.5, calm, false).label().0, "Calm");
        assert_eq!(combine(0.5, 0.5, tense, false).label().0, "Tense");
        for x in &mut attacks {
            *x *= 0.05;
        }
        assert!((meter.measure(&attacks) - tense).abs() < 1e-4);
    }
    #[test]
    fn stable_motif_survives_rests_and_a_single_outlier() {
        let motif = Emotion {
            valence: 0.35,
            arousal: 0.32,
            detached: true,
        };
        let note = Some(motif);
        let rest = Some(Emotion {
            detached: false,
            ..motif
        });
        let spike = Some(Emotion {
            valence: 0.82,
            arousal: 0.9,
            detached: false,
        });
        let values = [note, note, note, rest, rest, spike, rest, note, note, note];
        for i in 0..values.len() {
            let local = contextual(&values, i).unwrap();
            let live = contextual(&values[..=i], i).unwrap();
            assert!(local.detached);
            assert_eq!(live.detached, i >= 2);
            assert_eq!(local.label().0, "Melancholy");
            assert_eq!(live.label().0, "Melancholy");
        }
        assert_eq!(contextual(&[rest, rest, note, rest, rest], 2), rest);
        assert_eq!(contextual(&[rest, rest, rest, spike, spike], 4), spike);
        assert_eq!(contextual(&[note, note, note, None, rest], 4), rest);
    }

    #[test]
    fn articulation_needs_positive_valence_and_repeated_evidence() {
        let note = Some(Emotion {
            valence: 0.68,
            arousal: 0.45,
            detached: true,
        });
        assert_eq!(contextual(&[note, note], 1).unwrap().label().0, "Calm");
        assert_eq!(contextual(&[note; 3], 2).unwrap().label().0, "Playful");
        assert_eq!(combine(0.68, 0.8, 1., true).label().0, "Upbeat");
        assert_eq!(combine(0.25, 0.25, 0., true).label().0, "Melancholy");
        assert_eq!(combine(0.68, 0.8, 1., true).valence, 0.68);
    }

    #[test]
    fn transition_is_symmetric_and_respects_silence() {
        let low = Some(Emotion {
            valence: 0.1,
            arousal: 0.1,
            detached: false,
        });
        let high = Some(Emotion {
            valence: 0.9,
            arousal: 0.9,
            detached: false,
        });
        for time in [0.5, 0.8, 1., 1.2, 1.5] {
            let a = interpolate(&[low, high], time).unwrap();
            let b = interpolate(&[high, low], time).unwrap();
            assert!((a.valence + b.valence - 1.).abs() < 1e-5);
        }
        assert_eq!(interpolate(&[low, None, high], 1.5), None);
    }
    #[test]
    fn detached_notes_require_repeated_short_attacks() {
        let mut samples = vec![0.; RATE * 6];
        assert!(!detached_notes(&samples));
        samples[..RATE / 6].fill(0.2);
        assert!(!detached_notes(&samples));
        for beat in samples.chunks_mut(RATE / 2) {
            beat[..RATE / 6].fill(0.2);
        }
        assert!(detached_notes(&samples));
        samples.fill(0.2);
        assert!(!detached_notes(&samples));
    }

    #[test]
    fn resampling_and_alias_rejection() {
        for rate in [44100, 48000] {
            let samples = resample(&vec![0.3; rate], rate);
            assert_eq!(samples.len(), 24000);
            assert!(
                samples[16..samples.len() - 16]
                    .iter()
                    .all(|x| (x - 0.3).abs() < 1e-5)
            );
            let high: Vec<_> = (0..rate)
                .map(|i| (i as f32 * std::f32::consts::TAU * 17000. / rate as f32).sin())
                .collect();
            assert!(resample(&high, rate).iter().map(|x| x * x).sum::<f32>() < 2.);
        }
    }
    #[test]
    fn partial_timeline_and_checksum() {
        let dir = tempfile::tempdir().unwrap();
        let file = dir.path().join("song.mert");
        let values = vec![
            None,
            Some(Emotion {
                valence: 0.2,
                arousal: 0.8,
                detached: false,
            }),
        ];
        save_timeline(&file, &values).unwrap();
        assert_eq!(read_timeline(&file, 2), Some(values));
        assert!(read_timeline(&file, 3).is_none());
        let mut bytes = std::fs::read(&file).unwrap();
        bytes[15] ^= 1;
        std::fs::write(&file, bytes).unwrap();
        assert!(read_timeline(&file, 2).is_none());
    }
    #[test]
    fn live_results_expire_after_reset() {
        let (send, _rx) = rtrb::RingBuffer::new(8);
        let (mut tx, result) = triple_buffer::triple_buffer(&Prediction::default());
        let mut live = Live {
            send,
            result,
            frame: 0,
            generation: 0,
            rate: 48000,
        };
        let emotion = Some(Emotion {
            valence: 0.8,
            arousal: 0.8,
            detached: false,
        });
        tx.write(Prediction {
            generation: 0,
            frame: 0,
            emotion,
        });
        assert_eq!(live.feed(&[0.1; HOP], 1), emotion);
        live.reset();
        assert!(live.feed(&[0.1; HOP], 1).is_none());
    }
    #[test]
    #[ignore = "Requires setup-mood.ps1 and METIL_TEST_PCM (stereo 48 kHz f32le)"]
    fn run_mert() {
        let mut model = Model::open().unwrap();
        let data = std::fs::read(std::env::var_os("METIL_TEST_PCM").unwrap()).unwrap();
        let pcm: Vec<f32> = data
            .as_chunks::<8>()
            .0
            .iter()
            .map(|b| {
                (f32::from_le_bytes(b[..4].try_into().unwrap())
                    + f32::from_le_bytes(b[4..].try_into().unwrap()))
                    * 0.5
            })
            .collect();
        assert_eq!(model.predict(&vec![0.; 48000], 48000).unwrap(), None);
        for (offset, len) in [(0, 4), (50, 4), (100, 4)] {
            let start = std::time::Instant::now();
            let result = model
                .predict(&pcm[offset * 48000..(offset + len) * 48000], 48000)
                .unwrap()
                .unwrap();
            println!(
                "{offset}s + {len}s {result:?} {:?} {:?}",
                result.label(),
                start.elapsed()
            );
        }
        drop(model);
        // Exercise both worker paths and reopen the persisted local result.
        let clip = Arc::new(pcm[50 * 48000..60 * 48000].to_vec());
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("test.mert");
        let mut local = Local::open(clip.clone(), 48000, 1, Some(path.clone())).unwrap();
        let deadline = std::time::Instant::now() + Duration::from_secs(60);
        while !read_timeline(&path, 10).is_some_and(|v| v.iter().all(Option::is_some)) {
            assert!(std::time::Instant::now() < deadline);
            thread::sleep(Duration::from_millis(30));
        }
        let expected = local.at(0).unwrap();
        drop(local);
        let mut replay = Local::open(clip.clone(), 48000, 1, Some(path)).unwrap();
        for _ in 0..100 {
            if replay.at(0).is_some() {
                break;
            }
            thread::sleep(Duration::from_millis(10));
        }
        assert_eq!(replay.at(0), Some(expected));
        let mut live = Live::open(48000).unwrap();
        for samples in clip.as_chunks::<HOP>().0.iter().take(950) {
            live.feed(samples, 1);
        }
        let mut observed = None;
        for samples in clip.as_chunks::<HOP>().0.iter().skip(950) {
            thread::sleep(Duration::from_millis(20));
            observed = live.feed(samples, 1);
            if observed.is_some() {
                break;
            }
        }
        assert!(observed.is_some());
        live.reset();
        assert!(live.feed(&clip[..HOP], 1).is_none());
    }
}
