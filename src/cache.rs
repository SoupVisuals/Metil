//! Optional offline analysis for a host with a known track and playback position.
//! Build and validate away from audio callbacks. Lookup never performs I/O.
mod context;
use crate::{Analyzer, Mood, Onset, Rhythm, Snapshot};
pub use context::{Cue, analyze_context};
use std::io::{self, ErrorKind, Write};

pub const HOP: usize = 256;
// Bump on changes to the layout, analysis or decoder settings.
const MAGIC: &[u8; 8] = b"METIL\0\0\x03";
const HEADER: usize = 8 + 32 + 4 + 4 + 8;
const RECORD: usize = 32 * 4 + 12 * 4 + 8 + 8 + 8 + 4;
const CHECKSUM: usize = 32;

pub struct Track {
    rate: u32,
    channels: usize,
    frames: u64,
    snapshots: Vec<Snapshot>,
    attacks: Vec<Onset>,
}

fn invalid() -> io::Error {
    io::Error::new(ErrorKind::InvalidData, "invalid or stale Metil cache")
}

impl Analyzer {
    /// Preserve the original grid for offline refinement and calibration.
    pub fn for_context(rate: u32, channels: usize) -> Result<(Self, crate::Reader), crate::Error> {
        let (mut analyzer, reader) = Self::new(rate, channels, HOP)?;
        analyzer.tracker.offline = true;
        analyzer.reserve.offline = true;
        Ok((analyzer, reader))
    }
}

impl Track {
    /// Freeze a contiguous run of full analysis blocks without retaining PCM.
    /// The first block can have any absolute offset. Rebase all event clocks.
    pub fn from_blocks(
        mut snapshots: Vec<Snapshot>,
        mut attacks: Vec<Onset>,
        rate: u32,
        channels: usize,
    ) -> Result<Self, crate::Error> {
        if !matches!(rate, 44100 | 48000) || !matches!(channels, 1 | 2) {
            return Err(crate::Error::InvalidConfig);
        }
        let Some(first) = snapshots.first() else {
            return Err(crate::Error::InvalidBlock);
        };
        let generation = first.generation;
        let base = first
            .end_frame
            .and_then(|end| end.checked_sub(HOP as u64))
            .ok_or(crate::Error::InvalidBlock)?;
        let mut last = None;
        let mut count = 0;
        for (i, s) in snapshots.iter_mut().enumerate() {
            let end = ((i + 1) * HOP) as u64;
            if s.generation != generation
                || s.end_frame.and_then(|f| f.checked_sub(base)) != Some(end)
            {
                return Err(crate::Error::Discontinuity);
            }
            let beat = s.last_beat_frame.and_then(|f| f.checked_sub(base));
            if beat != last {
                if !beat.is_some_and(|f| (end - HOP as u64..end).contains(&f)) {
                    return Err(crate::Error::Discontinuity);
                }
                count += 1;
                last = beat;
            }
            s.end_frame = Some(end);
            s.generation = 0;
            s.last_beat_frame = last;
            s.beat_count = count;
        }
        let frames = (snapshots.len() * HOP) as u64;
        let mut previous = None;
        for o in &mut attacks {
            let f = o
                .frame
                .checked_sub(base)
                .ok_or(crate::Error::Discontinuity)?;
            if o.generation != generation
                || f >= frames
                || previous.is_some_and(|p| p >= f / HOP as u64)
            {
                return Err(crate::Error::Discontinuity);
            }
            previous = Some(f / HOP as u64);
            o.generation = 0;
            o.frame = f;
        }
        let mut track = Self {
            snapshots,
            attacks,
            frames,
            rate,
            channels,
        };
        // Backfill only the beginning of an analysis run, never a file boundary.
        if base == 0 {
            track.refine();
        }
        Ok(track)
    }

    pub fn analyze(pcm: &[f32], rate: u32, channels: usize) -> Result<Self, crate::Error> {
        let (mut analyzer, mut reader) = Analyzer::for_context(rate, channels)?;
        if pcm.is_empty() || !pcm.len().is_multiple_of(channels) {
            return Err(crate::Error::InvalidBlock);
        }
        // Full-track alignment uses both past and future accents. A live
        // phase switch would split an otherwise continuous run in two.
        let frames = (pcm.len() / channels) as u64;
        let mut snapshots = Vec::with_capacity((frames as usize).div_ceil(HOP));
        let mut attacks = Vec::new();
        let mut buf = [Onset::default(); 2];
        for (i, block) in pcm.chunks(HOP * channels).enumerate() {
            let s = analyzer.process(block, (i * HOP) as u64)?;
            snapshots.push(s);
            let (_, n) = reader.read(&mut buf);
            attacks.extend_from_slice(&buf[..n]);
        }
        let mut track = Self {
            rate,
            channels,
            frames,
            snapshots,
            attacks,
        };
        track.refine();
        Ok(track)
    }

    /// Apply the same contextual pass as loopback to an entire local track.
    pub fn refine_context(&mut self) -> Result<Vec<f32>, crate::Error> {
        let cues = analyze_context(&[self])?;
        self.apply_rhythm(&cues);
        for (s, c) in self.snapshots.iter_mut().zip(&cues) {
            s.mood = c.mood;
        }
        Ok(cues.into_iter().map(|c| c.buildup).collect())
    }

    fn apply_rhythm(&mut self, cues: &[Cue]) {
        let mut count = 0;
        let mut last = None;
        for (i, (s, c)) in self.snapshots.iter_mut().zip(cues).enumerate() {
            if let Some(b) = c.beat {
                count += 1;
                last = Some((i * HOP + b as usize) as u64);
            }
            s.last_beat_frame = last;
            s.beat_count = count;
            s.rhythm = c.rhythm;
        }
    }

    pub fn frames(&self) -> u64 {
        self.frames
    }

    /// First frame is zero. The host can seek in either direction.
    pub fn at(&self, frame: u64) -> Option<Snapshot> {
        if frame >= self.frames {
            return None;
        }
        let i = (frame / HOP as u64) as usize;
        let mut s = self.snapshots[i];
        // Do not fire an event early when the playhead is inside this block.
        if s.last_beat_frame.is_some_and(|f| f > frame) {
            s.beat_count -= 1;
            s.last_beat_frame = i
                .checked_sub(1)
                .and_then(|prev| self.snapshots[prev].last_beat_frame);
        }
        if let Some(r) = s.rhythm.as_mut() {
            let offset = (s.end_frame.unwrap() - 1 - frame) as f32;
            r.phase = (r.phase - offset * r.bpm / (60. * self.rate as f32)).rem_euclid(1.);
        }
        Some(s)
    }

    /// Return all onsets in [start, end) without allocating.
    pub fn onsets(&self, start: u64, end: u64) -> &[Onset] {
        let a = self.attacks.partition_point(|o| o.frame < start);
        let b = self.attacks.partition_point(|o| o.frame < end);
        &self.attacks[a..b.max(a)]
    }

    fn nearby_peak(&self, frame: u64) -> f32 {
        let margin = self.rate as u64 / 50;
        let start = frame.saturating_sub(margin) as usize / HOP;
        let end = ((frame + margin).min(self.frames - 1) as usize) / HOP;
        self.snapshots[start..=end]
            .iter()
            .map(|s| s.rms)
            .fold(0., f32::max)
    }

    fn refine(&mut self) {
        self.apply_rhythm(&context::startup(self));
        let mut beats = Vec::new();
        for s in &self.snapshots {
            if let Some(f) = s.last_beat_frame
                && beats.last() != Some(&f)
            {
                beats.push(f);
            }
        }
        if beats.len() < 4 {
            return;
        }
        let period = (beats[1] - beats[0]) as f64;
        let mut repaired = Vec::new();
        // Bridge isolated missing hits only when the following run confirms
        // the same period and phase and the intervening audio is active.
        for (i, &f) in beats.iter().enumerate() {
            if i >= 2 && i + 1 < beats.len() {
                let prev = beats[i - 1];
                let p = (prev - beats[i - 2]) as f64;
                let gap = (f - prev) as f64;
                let steps = (gap / p).round();
                if (2. ..=4.).contains(&steps)
                    && (gap / p - steps).abs() < 0.08
                    && ((beats[i + 1] - f) as f64 / p - 1.).abs() < 0.05
                {
                    for k in 1..steps as usize {
                        let frame = prev + (gap * k as f64 / steps).round() as u64;
                        let floor = 0.05 * self.nearby_peak(prev).max(self.nearby_peak(f));
                        if self.nearby_peak(frame) > floor.max(0.001) {
                            repaired.push(frame);
                        }
                    }
                }
            }
            repaired.push(f);
        }
        let mut count = 0;
        for s in &mut self.snapshots {
            let frame = s.end_frame.unwrap() - 1;
            while count < repaired.len() && repaired[count] <= frame {
                count += 1;
            }
            s.beat_count = count as u64;
            s.last_beat_frame = count.checked_sub(1).map(|i| repaired[i]);
            if let Some(&next) = repaired.get(count) {
                let span = s
                    .last_beat_frame
                    .map_or(period, |prev| (next - prev) as f64);
                let bpm = 60. * self.rate as f64 / span;
                if (58. ..=185.).contains(&bpm)
                    && (next - frame) as f64 <= span
                    && (count > 0 || s.rms > 0.001)
                {
                    let r = s.rhythm.get_or_insert(Rhythm {
                        bpm: bpm as f32,
                        phase: 0.,
                        confidence: 0.6,
                    });
                    r.phase = (1. - (next - frame) as f64 / span) as f32;
                }
            }
        }
    }

    /// Fixed-width little-endian records. No Rust padding or native enum layout.
    pub fn write(&self, key: &[u8; 32], mut out: impl Write) -> io::Result<()> {
        let mut bytes = Vec::with_capacity(HEADER + self.snapshots.len() * RECORD);
        bytes.extend(MAGIC);
        bytes.extend(key);
        bytes.extend(self.rate.to_le_bytes());
        bytes.extend((self.channels as u32).to_le_bytes());
        bytes.extend(self.frames.to_le_bytes());
        let mut attacks = self.attacks.iter().peekable();
        for s in &self.snapshots {
            let (bpm, phase, confidence) = s
                .rhythm
                .map_or((0., 0., 0.), |r| (r.bpm, r.phase, r.confidence));
            let (brightness, intensity) =
                s.mood.map_or((-1., -1.), |m| (m.brightness, m.intensity));
            for x in s.spectrum.into_iter().chain([
                s.peak, s.rms, s.energy, s.bass, s.mid, s.high, s.attack, bpm, phase, confidence,
                brightness, intensity,
            ]) {
                bytes.extend(x.to_le_bytes());
            }
            bytes.extend(s.beat_count.to_le_bytes());
            bytes.extend(s.last_beat_frame.unwrap_or(u64::MAX).to_le_bytes());
            let o = attacks.next_if(|o| o.frame < s.end_frame.unwrap());
            bytes.extend(o.map_or(u64::MAX, |o| o.frame).to_le_bytes());
            bytes.extend(o.map_or(0., |o| o.strength).to_le_bytes());
        }
        out.write_all(&bytes)?;
        out.write_all(blake3::hash(&bytes).as_bytes())
    }

    pub fn read(bytes: &[u8], key: &[u8; 32], rate: u32, channels: usize) -> io::Result<Self> {
        if bytes.len() < HEADER + CHECKSUM
            || &bytes[..8] != MAGIC
            || &bytes[8..40] != key
            || bytes[40..44] != rate.to_le_bytes()
            || !matches!(channels, 1 | 2)
            || bytes[44..48] != (channels as u32).to_le_bytes()
        {
            return Err(invalid());
        }
        let (data, checksum) = bytes.split_at(bytes.len() - CHECKSUM);
        let frames = u64::from_le_bytes(data[48..56].try_into().unwrap());
        let (records, tail) = data[HEADER..].as_chunks::<RECORD>();
        if frames == 0
            || !tail.is_empty()
            || frames.div_ceil(HOP as u64) != records.len() as u64
            || blake3::hash(data).as_bytes() != checksum
        {
            return Err(invalid());
        }
        let mut snapshots = Vec::with_capacity(records.len());
        let mut attacks = Vec::new();
        let mut count = 0;
        for (i, record) in records.iter().enumerate() {
            let start = (i * HOP) as u64;
            let end = (start + HOP as u64).min(frames);
            let mut input = record.as_slice();
            let mut float = || f32::from_le_bytes(take(&mut input));
            let spectrum = std::array::from_fn(|_| float());
            let [
                peak,
                rms,
                energy,
                bass,
                mid,
                high,
                attack,
                bpm,
                phase,
                confidence,
                brightness,
                intensity,
            ] = std::array::from_fn(|_| float());
            let mut integer = || u64::from_le_bytes(take(&mut input));
            let beat_count = integer();
            let last = integer();
            let onset = integer();
            let strength = f32::from_le_bytes(input.try_into().unwrap());
            let last_beat_frame = (last != u64::MAX).then_some(last);
            if beat_count < count
                || beat_count > count + 1
                || (beat_count == 0) != last_beat_frame.is_none()
                || last_beat_frame.is_some_and(|f| f >= end || (beat_count > count && f < start))
            {
                return Err(invalid());
            }
            count = beat_count;
            if onset != u64::MAX {
                if !(start..end).contains(&onset) {
                    return Err(invalid());
                }
                attacks.push(Onset {
                    generation: 0,
                    frame: onset,
                    strength,
                });
            }
            snapshots.push(Snapshot {
                end_frame: Some(end),
                peak,
                rms,
                energy,
                bass,
                mid,
                high,
                attack,
                spectrum,
                beat_count,
                last_beat_frame,
                rhythm: (bpm > 0.).then_some(Rhythm {
                    bpm,
                    phase,
                    confidence,
                }),
                mood: (brightness >= 0.).then_some(Mood {
                    brightness,
                    intensity,
                }),
                ..Default::default()
            });
        }
        Ok(Self {
            rate,
            channels,
            frames,
            snapshots,
            attacks,
        })
    }
}

fn take<const N: usize>(input: &mut &[u8]) -> [u8; N] {
    let (head, tail) = input.split_first_chunk::<N>().unwrap();
    *input = tail;
    *head
}
