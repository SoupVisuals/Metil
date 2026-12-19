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
    // MERT's V and A tend to move together. Require clearer positive
    // valence for energetic Upbeat than for quiet Calm.
    pub fn valence_boundary(self) -> f32 {
        0.50 - 0.14 * ((0.50 - self.arousal) / 0.10).clamp(0., 1.)
            + 0.07 * ((self.arousal - 0.50) / 0.20).clamp(0., 1.)
    }

    pub fn neutral_distance(self) -> f32 {
        ((self.valence - 0.50) / 0.12).hypot((self.arousal - 0.50) / 0.09)
    }

    // Articulation alone cannot distinguish a light motif from sad staccato.
    // Share the boundary with the radar instead of voting twice.
    pub fn playful_margin(self) -> f32 {
        if !self.detached {
            return -1.;
        }
        (self.valence - (self.valence_boundary() + 0.04).max(0.43))
            .min(self.arousal - 0.22)
            .min(0.82 - self.arousal)
            .min((self.neutral_distance() - 1.) * 0.10)
    }

    pub fn label(self) -> &'static str {
        if self.playful_margin() > 0. {
            return "Playful";
        }
        match (self.valence, self.arousal) {
            _ if self.neutral_distance() < 1. => "Neutral",
            (v, a) if v >= self.valence_boundary() && a >= 0.5 => "Upbeat",
            (_, a) if a >= 0.5 => "Tense",
            (v, _) if v >= self.valence_boundary() => "Calm",
            _ => "Melancholy",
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

    fn measure(&self, input: &[f32]) -> Sound {
        let mut work = self.fft.make_input_vec();
        let mut bins = self.fft.make_output_vec();
        let mut scratch = self.fft.make_scratch_vec();
        let mut prev = [0.; 380];
        let mut melody = Vec::with_capacity(input.len() / (RATE / 50));
        let mut bass = Vec::with_capacity(melody.capacity());
        let mut pitches = Vec::with_capacity(melody.capacity());
        let mut history = [[0.; 104]; 5];
        let (mut sustain, mut brightness, mut mids) = (0., 0., 0.);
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
            let level = total.sqrt();
            energy += level;
            let band = |bins: &[f32]| bins.iter().map(|x| x * x).sum::<f32>().sqrt();
            bass.push(band(&prev[2..8]));
            mids += band(&prev[11..86]);
            brightness += band(&prev[107..]);
            // Cosine similarity of the low and middle spectrum 100 ms apart.
            let scale = band(&prev[2..106]).max(1e-8).recip();
            for (old, mag) in history[i % 5].iter_mut().zip(&prev[2..106]) {
                let normalized = mag * scale;
                sustain += *old * normalized;
                *old = normalized;
            }
            // Follow narrow peaks at 258–1992 Hz above their surroundings.
            // A steady bass or broadband drum hit shouldn't mask note gaps.
            let mut peak = 0.;
            let mut bin = 0;
            for k in 11..=85 {
                let mag = prev[k] - 0.5 * (prev[k - 3] + prev[k + 3]);
                if mag > peak {
                    peak = mag;
                    bin = k;
                }
            }
            if peak > 0.20 * level {
                pitches.push((i, bin, peak / 256.));
            }
            melody.push(peak / 256.);
            if i > 0 {
                change += flux.sqrt();
                treble += high.sqrt();
            }
        }
        if energy < 1e-5 || melody.len() < 6 {
            return Sound {
                activity: 0.5,
                ..Default::default()
            };
        }
        // Reference flux ratios for moderate activity. No track-specific state.
        let activity =
            (0.5 + 2. * (change / energy - 0.29) + 3. * (treble / energy - 0.063)).clamp(0., 1.);
        let n = melody.len();
        let detached = detached_notes(input) || recurring_attacks(&melody, true);
        // Ignore weak partials and one-bin drift of the dominant peak.
        let threshold = *melody.select_nth_unstable_by(n * 9 / 10, f32::total_cmp).1 * 0.5;
        pitches.retain(|p| p.2 > threshold);
        let changes = pitches
            .windows(2)
            .filter(|w| w[1].0 - w[0].0 < 12 && w[0].1.abs_diff(w[1].1) >= 2)
            .count();
        let gaps = pitches
            .windows(2)
            .filter(|w| (3..12).contains(&(w[1].0 - w[0].0)))
            .count();
        let rate = 50. / n as f32;
        Sound {
            activity,
            detached,
            sustain: sustain / (n - 5) as f32,
            bass: bass.iter().sum::<f32>() / energy,
            mids: mids / energy,
            pulse: periodicity(&mut bass),
            brightness: brightness / energy,
            changes: changes as f32 * rate,
            gaps: gaps as f32 * rate,
        }
    }
}

// Normalized bass autocorrelation for pulse periods of 320–700 ms.
fn periodicity(bass: &mut [f32]) -> f32 {
    if bass.len() < 100 {
        return 0.;
    }
    let mean = bass.iter().sum::<f32>() / bass.len() as f32;
    for x in bass.iter_mut() {
        *x -= mean;
    }
    (16..=35)
        .map(|lag| {
            let (mut xx, mut yy, mut xy) = (0., 0., 0.);
            for (&a, &b) in bass.iter().zip(&bass[lag..]) {
                xx += a * a;
                yy += b * b;
                xy += a * b;
            }
            xy / (xx * yy).sqrt().max(1e-8)
        })
        .fold(0., f32::max)
}

#[derive(Default)]
struct Sound {
    activity: f32,
    detached: bool,
    sustain: f32,
    bass: f32,
    mids: f32,
    pulse: f32,
    brightness: f32,
    changes: f32,
    gaps: f32,
}

impl Sound {
    fn estimate(&self, v: f32, a: f32) -> Emotion {
        let mut e = combine(v, a, self.activity, self.detached);
        let ramp = |x: f32, low: f32, high: f32| ((x - low) / (high - low)).clamp(0., 1.);
        // Without a sustained bass, changing notes lower spectral similarity
        // and inflate relative flux. Trust the model's low energy more when
        // the midrange carries the phrase and the high end remains soft.
        let gentle = ramp(self.mids, 0.35, 0.55)
            * (1. - ramp(self.bass, 0.50, 0.70))
            * ramp(self.sustain, 0.62, 0.74)
            * (1. - ramp(self.brightness, 0.12, 0.22))
            * (1. - ramp(a, 0.38, 0.50));
        e.arousal -= gentle * (e.arousal - a).max(0.);
        let calm = ramp(self.sustain, 0.85, 0.92).max(gentle)
            * (1. - ramp(e.arousal, 0.38, 0.50))
            * ramp(v, 0.19, 0.28);
        e.valence += calm * (0.42 - e.valence).max(0.);
        // A dominant bass with little pitch movement is poor evidence for
        // a playful tune, even when the amplitude envelope has short hits.
        let bass_pattern = ramp(self.bass, 0.40, 0.60) * (1. - ramp(self.changes, 1.5, 4.0));
        let drive = bass_pattern * ramp(e.arousal, 0.50, 0.65) * ramp(self.activity, 0.40, 0.58);
        e.valence -= 0.26 * drive * ramp(v, 0.40, 0.65);
        // A subdued, very repetitive accompaniment favours the center.
        let background = ramp(self.pulse, 0.75, 0.93)
            * (1. - drive)
            * (1. - ramp((v - 0.5).abs(), 0.20, 0.30))
            * (1. - ramp(self.brightness, 0.13, 0.20))
            * (1. - ramp((e.arousal - 0.5).abs(), 0.17, 0.25));
        e.valence += 0.75 * background * (0.5 - e.valence);
        e.arousal += 0.75 * background * (0.5 - e.arousal);
        // Short, separated pitches can be faster than the beat. Reject
        // erratic peak changes from broadband noise and dense percussion.
        let quick = self.brightness > 0.20 && self.gaps > 1.5 && (2.0..7.0).contains(&self.changes);
        let bass_hits = bass_pattern > 0.65 && self.gaps < 1.5;
        e.detached = (self.detached || quick) && !bass_hits && drive < 0.35 && background < 0.5;
        e
    }
}

fn combine(valence: f32, arousal: f32, activity: f32, detached: bool) -> Emotion {
    // Very low spectral motion also pulls MERT valence down. Extend the
    // correction into the quiet range, tapering to zero for dark passages.
    let center = (1. - (valence - 0.5).abs() / 0.12).max(0.);
    let quiet =
        ((0.30 - activity) / 0.20).clamp(0., 1.) * (1. - (valence - 0.36).abs() / 0.10).max(0.);
    Emotion {
        valence: (valence - (activity - 0.5) * 0.12 * center.max(quiet)).clamp(0., 1.),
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
        Ok(Some(self.1.measure(&input).estimate(values[0], values[1])))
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
    recurring_attacks(&envelope, false)
}

fn recurring_attacks(envelope: &[f32], melodic: bool) -> bool {
    let n = envelope.len();
    if n < 150 {
        return false;
    }
    let mut sorted = envelope.to_vec();
    sorted.sort_unstable_by(f32::total_cmp);
    let peak = sorted[n * 9 / 10];
    let floor = sorted[n / 5];
    if peak < 0.001 || floor > (if melodic { 0.55 } else { 0.26 }) * peak {
        return false;
    }
    let baseline = if melodic { floor } else { 0. };
    let peak = peak - baseline;
    let mut start = None;
    let mut hits = Vec::new();
    for (i, w) in envelope.windows(3).enumerate() {
        let level = (w[0] + 2. * w[1] + w[2]) * 0.25 - baseline;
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
    // Give a motif room for rests and one outlier, but expire evidence
    // older than one model window. A sad staccato preceding a new, brighter
    // phrase must not supply that phrase's Playful votes.
    let nearby = &values[left.max(i.saturating_sub(WINDOW))..=right.min(i + WINDOW)];
    let articulation = |mut e: Emotion| {
        e.detached = true;
        let playful = e.playful_margin() > 0.;
        let supports = |v: &Emotion| v.detached && (!playful || v.playful_margin() > 0.);
        e.detached = notes
            .iter()
            .flatten()
            .filter(|v| supports(v))
            .nth(2)
            .is_some()
            && nearby.iter().flatten().any(supports);
        e
    };

    let end = right.min(i + 2);
    let begin = left.max(end.saturating_sub(4));
    let recent = &values[begin..=end];
    if recent.len() < 3 {
        return Some(articulation(result));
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
        return Some(articulation(result));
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
    Some(articulation(result))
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
    fn soft_midrange_survives_bass_dropouts() {
        // Rounded measurements from the intro, break and outro of Lofi Chill.
        for (v, a, activity, bass, mids, sustain, brightness) in [
            (0.30, 0.27, 0.30, 0.15, 0.62, 0.85, 0.02),
            (0.31, 0.28, 0.72, 0.46, 0.56, 0.73, 0.10),
            (0.29, 0.26, 0.33, 0.11, 0.85, 0.84, 0.05),
            (0.31, 0.29, 0.59, 0.07, 0.86, 0.72, 0.09),
        ] {
            let sound = Sound {
                activity,
                bass,
                mids,
                sustain,
                brightness,
                ..Default::default()
            };
            let e = sound.estimate(v, a);
            assert_eq!(e.label(), "Calm");
            assert_eq!(sound.estimate(0.15, a).label(), "Melancholy");
            assert!(e.arousal <= combine(v, a, activity, false).arousal);
        }
        let heavy = Sound {
            activity: 0.60,
            bass: 0.78,
            mids: 0.48,
            sustain: 0.76,
            brightness: 0.14,
            ..Default::default()
        };
        assert_eq!(heavy.estimate(0.35, 0.32).label(), "Melancholy");
    }

    #[test]
    fn same_model_scores_different_accompaniment() {
        let mut sound = Sound {
            activity: 0.7,
            bass: 0.8,
            changes: 1.,
            detached: true,
            ..Default::default()
        };
        assert_eq!(sound.estimate(0.74, 0.75).label(), "Tense");
        sound.activity = 0.38;
        assert_eq!(sound.estimate(0.77, 0.80).label(), "Upbeat");
        sound.activity = 0.70;
        sound.detached = false;
        sound.changes = 5.;
        assert_eq!(sound.estimate(0.74, 0.75).label(), "Upbeat");
        sound.brightness = 0.3;
        sound.gaps = 3.;
        assert_eq!(sound.estimate(0.74, 0.75).label(), "Playful");
        let mut soft = Sound {
            activity: 0.2,
            sustain: 0.94,
            ..Default::default()
        };
        assert_eq!(soft.estimate(0.30, 0.26).label(), "Calm");
        assert_eq!(soft.estimate(0.15, 0.26).label(), "Melancholy");
        soft.sustain = 0.75;
        assert_eq!(soft.estimate(0.30, 0.26).label(), "Melancholy");
    }

    #[test]
    fn regular_background_reduces_apparent_energy_without_muting_strong_moods() {
        let mut bass: Vec<_> = (0..200)
            .map(|i| if i % 25 < 4 { 1. } else { 0.1 })
            .collect();
        let sound = Sound {
            activity: 0.58,
            pulse: periodicity(&mut bass),
            brightness: 0.10,
            changes: 5.,
            detached: true,
            ..Default::default()
        };
        assert_eq!(sound.estimate(0.65, 0.65).label(), "Neutral");
        assert_eq!(sound.estimate(0.92, 0.98).label(), "Upbeat");
        assert_eq!(periodicity(&mut [0.; 200]), 0.);
    }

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
        assert_eq!(calm.estimate(0.5, 0.5).label(), "Calm");
        assert_eq!(tense.estimate(0.5, 0.5).label(), "Tense");
        for x in &mut attacks {
            *x *= 0.05;
        }
        assert!((meter.measure(&attacks).activity - tense.activity).abs() < 1e-4);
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
            assert_eq!(local.label(), "Melancholy");
            assert_eq!(live.label(), "Melancholy");
        }
        assert_eq!(contextual(&[rest, rest, note, rest, rest], 2), rest);
        assert_eq!(contextual(&[rest, rest, rest, spike, spike], 4), spike);
        assert_eq!(contextual(&[note, note, note, None, rest], 4), rest);
    }

    #[test]
    fn old_articulation_cannot_turn_the_next_phrase_playful() {
        let motif = Emotion {
            valence: 0.7,
            arousal: 0.61,
            detached: true,
        };
        let note = Some(motif);
        let sustained = Some(Emotion {
            detached: false,
            ..motif
        });
        let values = [
            note, note, note, sustained, sustained, sustained, sustained, sustained,
        ];
        assert_eq!(contextual(&values, 2).unwrap().label(), "Playful");
        assert_eq!(contextual(&values, 7).unwrap().label(), "Upbeat");
        let sad = Some(Emotion {
            valence: 0.25,
            ..motif
        });
        let changed = [sad, sad, sad, sustained, sustained, sustained];
        assert_eq!(contextual(&changed, 5).unwrap().label(), "Upbeat");
    }

    #[test]
    fn articulation_needs_positive_valence_and_repeated_evidence() {
        let note = Some(Emotion {
            valence: 0.68,
            arousal: 0.45,
            detached: true,
        });
        assert_eq!(contextual(&[note, note], 1).unwrap().label(), "Calm");
        assert_eq!(contextual(&[note; 3], 2).unwrap().label(), "Playful");
        assert_eq!(combine(0.68, 0.8, 1., true).label(), "Upbeat");
        assert_eq!(combine(0.25, 0.25, 0., true).label(), "Melancholy");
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
    fn neutral_background_and_energetic_motifs() {
        let background = Emotion {
            valence: 0.59,
            arousal: 0.52,
            detached: true,
        };
        assert_eq!(
            contextual(&[Some(background); 5], 2).unwrap().label(),
            "Neutral"
        );
        let motif = Emotion {
            valence: 0.71,
            arousal: 0.78,
            detached: true,
        };
        assert_eq!(contextual(&[Some(motif); 5], 2).unwrap().label(), "Playful");
        assert_eq!(
            Emotion {
                detached: false,
                ..motif
            }
            .label(),
            "Upbeat"
        );
        assert_eq!(combine(0.33, 0.3, 0.1, false).label(), "Calm");
        assert_eq!(combine(0.25, 0.3, 0.1, false).label(), "Melancholy");
    }

    #[test]
    fn gentle_music_can_be_calm_or_playful_without_bright_valence() {
        for (v, a, label) in [
            (0.40, 0.35, "Calm"),
            (0.37, 0.39, "Calm"),
            (0.46, 0.39, "Calm"),
            (0.35, 0.32, "Melancholy"),
            (0.34, 0.45, "Melancholy"),
            (0.49, 0.48, "Neutral"),
            (0.42, 0.70, "Tense"),
        ] {
            let e = Emotion {
                valence: v,
                arousal: a,
                detached: false,
            };
            assert_eq!(e.label(), label);
        }
        let meter = Activity::new();
        let tone = |i: usize, hz: f32| (std::f32::consts::TAU * hz * i as f32 / RATE as f32).sin();
        let mut samples: Vec<_> = (0..RATE * WINDOW)
            .map(|i| 0.3 * tone(i, 90.) + 0.05 * tone(i, 330.))
            .collect();
        assert!(!meter.measure(&samples).detached);
        for (i, x) in samples.iter_mut().enumerate() {
            if i % (RATE / 2) < RATE / 6 {
                *x += 0.15 * tone(i, 660.);
            }
        }
        assert!(!detached_notes(&samples));
        let detached = meter.measure(&samples).detached;
        let note = Some(Emotion {
            valence: 0.46,
            arousal: 0.29,
            detached,
        });
        assert_eq!(contextual(&[note; 2], 1).unwrap().label(), "Calm");
        assert_eq!(contextual(&[note; 3], 2).unwrap().label(), "Playful");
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
