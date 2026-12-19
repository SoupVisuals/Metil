//! Loopback has no track id or transport clock. Confirm a position from
//! the sound itself, then verify every block before using its snapshot.
mod background;
mod retention;
use background::Background;
use metil::{
    Analyzer, Onset, Reader, Snapshot,
    cache::{Cue, HOP, Track},
};
use retention::Retention;
use std::sync::Arc;
use std::{
    collections::{HashMap, VecDeque},
    fs,
    io::{self, Read, Write},
    path::{Path, PathBuf},
    time::{SystemTime, UNIX_EPOCH},
};
use tempfile::NamedTempFile;

const CHUNK: usize = 2048;
const MIN_RUN: usize = 64;
const MAX_BLOCKS: usize = 256 * 1024;
const RECENT: usize = 14 * CHUNK;
const MAGIC: &[u8; 8] = b"MSYS0003";
const HEADER: usize = 8 + 4 + 32;

#[derive(Clone, Copy)]
struct Print {
    anchor: u64,
    offset: u16,
    check: u64,
    rms: f32,
}

// Compare pairs instead of absolute samples. The key survives a gain
// change. The loudest point gives us a frame-accurate anchor even when
// WASAPI splits the replay at different offsets.
fn signature(samples: &[f32]) -> u64 {
    let mut bits = 0;
    for i in 0..64 {
        let a = (i * 73) % HOP;
        let b = (a + 11 + 17 * i) % HOP;
        bits |= u64::from(samples[a] > samples[b]) << i;
    }
    bits
}

fn mono_rms(samples: &[f32]) -> f32 {
    (samples.iter().map(|x| x * x).sum::<f32>() / HOP as f32).sqrt()
}

#[derive(Default, Clone, Copy)]
struct Position {
    segment: u64,
    block: usize,
    lag: usize,
}

struct Segment {
    id: u64,
    path: Option<PathBuf>,
    prev: u64,
    next: u64,
    prints: Vec<Print>,
    track: Track,
}
type SegmentHeader = (u64, u64, u64, Vec<Print>, fs::File, blake3::Hash);

impl Segment {
    fn cue(&self, block: usize, background: &mut Option<Background>) -> Cue {
        if let Some(q) = background.as_mut().and_then(|bg| bg.get(self.id, block)) {
            return q;
        }
        let end = ((block + 1) * HOP - 1) as u64;
        let s = self.track.at(end).unwrap();
        Cue {
            rhythm: s.rhythm,
            mood: s.mood,
            buildup: 0.,
            beat: s
                .last_beat_frame
                .filter(|&f| end - f < HOP as u64)
                .map(|f| (f % HOP as u64) as u16),
        }
    }
    fn save(&self, dir: &Path) -> io::Result<PathBuf> {
        fs::create_dir_all(dir)?;
        let mut prints = Vec::with_capacity(16 + self.prints.len() * 22);
        prints.extend(self.prev.to_le_bytes());
        prints.extend(self.next.to_le_bytes());
        for p in &self.prints {
            prints.extend(p.anchor.to_le_bytes());
            prints.extend(p.offset.to_le_bytes());
            prints.extend(p.check.to_le_bytes());
            prints.extend(p.rms.to_le_bytes());
        }
        let key = blake3::hash(&prints);
        let mut temp = NamedTempFile::new_in(dir)?;
        temp.write_all(MAGIC)?;
        temp.write_all(&(self.prints.len() as u32).to_le_bytes())?;
        temp.write_all(key.as_bytes())?;
        temp.write_all(&prints)?;
        self.track.write(key.as_bytes(), &mut temp)?;
        let path = dir.join(format!("{:020}.bin", self.id));
        temp.persist_noclobber(&path)?;
        Ok(path)
    }

    // Startup reads only the checksummed fingerprints. Decode the much
    // larger Track payload on the background thread after recognition.
    fn header(path: &Path) -> Option<SegmentHeader> {
        let id: u64 = path.file_stem()?.to_str()?.parse().ok()?;
        if id == u64::MAX || path.file_stem()? != format!("{id:020}").as_str() {
            return None;
        }
        if path.metadata().ok()?.len() > 600_000 {
            return None;
        }
        let mut file = fs::File::open(path).ok()?;
        let mut data = [0; HEADER];
        file.read_exact(&mut data).ok()?;
        let links = match data.get(..8)? {
            b"MSYS0002" => 0, // Original fragments carry no continuity information.
            magic if magic == MAGIC => 16,
            _ => return None,
        };
        let n = u32::from_le_bytes(data.get(8..12)?.try_into().ok()?) as usize;
        if !(MIN_RUN..=CHUNK).contains(&n) {
            return None;
        }
        let mut raw = vec![0; links + 22 * n];
        file.read_exact(&mut raw).ok()?;
        let key = blake3::hash(&raw);
        if key.as_bytes() != data.get(12..HEADER)? {
            return None;
        }
        let mut prints = Vec::with_capacity(n);
        let (prev, next) = if links == 0 {
            (0, 0)
        } else {
            (
                u64::from_le_bytes(raw[..8].try_into().ok()?),
                u64::from_le_bytes(raw[8..16].try_into().ok()?),
            )
        };
        if id == 0 || prev >= id || next >= id {
            return None;
        }
        for row in raw[links..].as_chunks::<22>().0 {
            let p = Print {
                anchor: u64::from_le_bytes(row[..8].try_into().ok()?),
                offset: u16::from_le_bytes(row[8..10].try_into().ok()?),
                check: u64::from_le_bytes(row[10..18].try_into().ok()?),
                rms: f32::from_le_bytes(row[18..].try_into().ok()?),
            };
            if p.offset as usize >= HOP || !p.rms.is_finite() || p.rms < 0. {
                return None;
            }
            prints.push(p);
        }
        Some((id, prev, next, prints, file, key))
    }

    fn load(path: PathBuf, rate: u32, channels: usize) -> Option<Self> {
        let (id, prev, next, prints, file, key) = Self::header(&path)?;
        let mut data = Vec::new();
        file.take(600_000).read_to_end(&mut data).ok()?;
        let track = Track::read(&data, key.as_bytes(), rate, channels).ok()?;
        if track.frames() != (prints.len() * HOP) as u64 {
            return None;
        }
        Some(Self {
            id,
            path: Some(path),
            prev,
            next,
            prints,
            track,
        })
    }
}

#[derive(Default)]
struct Library {
    segments: HashMap<u64, Arc<Segment>>,
    order: VecDeque<u64>,
    index: HashMap<u64, Vec<(u64, usize)>>,
    blocks: usize,
}
impl Library {
    fn insert(&mut self, s: Segment) -> Vec<Arc<Segment>> {
        let mut expired = Vec::new();
        while self.blocks + s.prints.len() > RECENT {
            let id = self.order.pop_front().unwrap();
            let old = self.segments.remove(&id).unwrap();
            self.blocks -= old.prints.len();
            for p in &old.prints {
                if let Some(entries) = self.index.get_mut(&p.anchor) {
                    entries.retain(|&(k, _)| k != id);
                    if entries.is_empty() {
                        self.index.remove(&p.anchor);
                    }
                }
            }
            expired.push(old);
        }
        self.blocks += s.prints.len();
        for (i, p) in s.prints.iter().enumerate() {
            if p.rms > 0.0001 {
                self.index.entry(p.anchor).or_default().push((s.id, i));
            }
        }
        self.order.push_back(s.id);
        self.segments.insert(s.id, Arc::new(s));
        expired
    }
}

pub struct StreamCache {
    rate: u32,
    channels: usize,
    background: Option<Background>,
    prev: u64,
    prefix: u64,
    matched: usize,
    recent_tempo: Option<(f32, usize)>,
    pub buildup: f32,
    library: Library,
    retention: Retention,
    analyzer: Analyzer,
    reader: Reader,
    live: Vec<Snapshot>,
    prints: Vec<Print>,
    attacks: Vec<Onset>,
    history: [f32; HOP * 4],
    seen: usize,
    cursor: Option<Position>,
    first: u64,
    beats: u64,
    last_beat: Option<u64>,
    generation: u64,
    silent: usize,
}

impl StreamCache {
    pub fn open(dir: Option<PathBuf>, rate: u32, channels: usize) -> Result<Self, metil::Error> {
        let (analyzer, reader) = Analyzer::new(rate, channels, HOP)?;
        let dir = dir.filter(|path| match crate::manifest::Cache::System.prepare(path) {
            Ok(()) => true,
            Err(e) => {
                eprintln!("System cache disabled: {e}");
                false
            }
        });
        let retention = Retention::open(dir.as_deref());
        let background = Background::new(dir, rate, channels)
            .map_err(|e| eprintln!("Context worker unavailable: {e}"))
            .ok();
        Ok(Self {
            background,
            prev: 0,
            prefix: 0,
            matched: 0,
            recent_tempo: None,
            buildup: 0.,
            rate,
            channels,
            library: Library::default(),
            retention,
            analyzer,
            reader,
            live: Vec::new(),
            prints: Vec::new(),
            attacks: Vec::new(),
            history: [0.; HOP * 4],
            seen: 0,
            cursor: None,
            first: 0,
            beats: 0,
            last_beat: None,
            generation: 0,
            silent: 0,
        })
    }
    fn insert(&mut self, segment: Segment) {
        if self.library.segments.contains_key(&segment.id) {
            return;
        }
        let expired = self.library.insert(segment);
        if self.background.as_ref().is_some_and(Background::persistent) {
            for old in expired {
                self.retention.forget(&old);
            }
        }
    }

    fn commit(&mut self) {
        let prev = std::mem::take(&mut self.prev);
        let next = if self.matched >= 32 { self.prefix } else { 0 };
        self.prefix = 0;
        if self.live.len() < MIN_RUN {
            self.live.clear();
            self.prints.clear();
            self.attacks.clear();
            return;
        }
        let prints = std::mem::take(&mut self.prints);
        let Ok(track) = Track::from_blocks(
            std::mem::take(&mut self.live),
            std::mem::take(&mut self.attacks),
            self.rate,
            self.channels,
        ) else {
            return;
        };
        let now = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default()
            .as_nanos() as u64;
        let id = now.max(
            self.library
                .order
                .back()
                .copied()
                .unwrap_or(0)
                .saturating_add(1),
        );
        if self.library.segments.contains_key(&id) {
            return;
        }
        let segment = Segment {
            id,
            prints,
            track,
            path: None,
            prev,
            next,
        };
        let repeated = self.retention.repeated(&segment.prints);
        self.insert(segment);
        if repeated && let Some(bg) = &self.background {
            self.retention.promote(&self.library.segments[&id], bg);
        }
        self.prev = id;
    }
    pub fn gap(&mut self) {
        self.retention.reset();
        self.recent_tempo = None;
        self.commit();
        self.prev = 0;
        self.matched = 0;
        self.buildup = 0.;
        self.cursor = None;
        self.history.fill(0.);
        self.seen = 0;
        self.silent = 0;
        self.reset();
    }
    fn reset(&mut self) {
        self.analyzer.reset();
        self.first = 0;
        self.beats = 0;
        self.last_beat = None;
        self.generation += 1;
    }
    fn fingerprint(&mut self, pcm: &[f32]) -> Print {
        self.history.copy_within(HOP.., 0);
        let mut offset = 0;
        let mut peak = 0.;
        for (i, frame) in pcm.chunks_exact(self.channels).enumerate() {
            let x = if self.channels == 1 {
                frame[0]
            } else {
                0.6 * frame[0] + 0.4 * frame[1]
            };
            self.history[3 * HOP + i] = x;
            if x.abs() > peak {
                peak = x.abs();
                offset = i;
            }
        }
        let end = 3 * HOP + offset + 1;
        Print {
            anchor: signature(&self.history[end - HOP..end]),
            offset: offset as u16,
            check: signature(&self.history[3 * HOP..]),
            rms: mono_rms(&self.history[3 * HOP..]),
        }
    }
    fn matches(&self, prints: &[Print], pos: Position, back: usize) -> bool {
        let Some(p) = pos.block.checked_sub(back).and_then(|i| prints.get(i)) else {
            return false;
        };
        let end = self.history.len() - pos.lag - back * HOP;
        let actual = signature(&self.history[end - HOP..end]);
        p.rms > 0.00001 && (actual ^ p.check).count_ones() <= 3
    }
    fn candidate(&self, prints: &[Print], segment: u64, i: usize, p: Print) -> Option<Position> {
        let delta = prints[i].offset as isize - p.offset as isize;
        let pos = Position {
            segment,
            block: i.checked_sub(usize::from(delta < 0))?,
            lag: delta.rem_euclid(HOP as isize) as usize,
        };
        // Similar sustained notes can share all three sign signatures.
        // Require the aligned RMS envelope to agree up to a common gain
        // before a candidate can split the live recording.
        let mut gain = 0.;
        for back in 0..3 {
            if !self.matches(prints, pos, back) {
                return None;
            }
            let end = self.history.len() - pos.lag - back * HOP;
            let ratio = mono_rms(&self.history[end - HOP..end]) / prints[pos.block - back].rms;
            if back == 0 {
                gain = ratio;
            } else if (ratio - gain).abs() > 0.01 * gain {
                return None;
            }
        }
        Some(pos)
    }
    fn pending_match(&self, p: Print) -> bool {
        self.prints.len() >= MIN_RUN
            && p.rms >= 0.0001
            && self.prints[..self.prints.len() - 32]
                .iter()
                .enumerate()
                .any(|(i, stored)| {
                    stored.anchor == p.anchor && self.candidate(&self.prints, 0, i, p).is_some()
                })
    }
    fn locate(&self, p: Print) -> Option<Position> {
        if self.seen < 4 || p.rms < 0.0001 {
            return None;
        }
        let candidates = self.library.index.get(&p.anchor)?;
        // A constant tone or a repeated loop may not identify a unique position.
        if candidates.len() > 32 {
            return None;
        }
        let mut found = None;
        for &(segment, i) in candidates {
            if let Some(pos) =
                self.candidate(&self.library.segments[&segment].prints, segment, i, p)
            {
                if found.is_some() {
                    return None;
                }
                found = Some(pos);
            }
        }
        found
    }

    pub fn process(&mut self, pcm: &[f32]) -> (Snapshot, bool) {
        self.buildup = 0.;
        let pause = (self.rate as usize).div_ceil(12 * HOP);
        if self.silent >= pause && pcm.iter().all(|x| x.abs() < 0.00001) {
            return (Snapshot::default(), false);
        }
        let Ok(mut snapshot) = self.analyzer.process(pcm, self.first) else {
            self.gap();
            return (Snapshot::default(), false);
        };
        let mut events = [Onset::default(); 2];
        let (_, n) = self.reader.read(&mut events);
        if snapshot.rms < 0.00001 {
            self.silent += 1;
            if self.silent >= pause {
                self.gap();
                self.silent = pause;
                return (Snapshot::default(), false);
            }
        } else {
            self.silent = 0;
        }
        let print = self.fingerprint(pcm);
        self.seen += 1;
        if let Some(bg) = &self.background
            && let Ok((id, loaded)) = bg.loaded.try_recv()
            && self.retention.received(id, loaded.is_some())
            && let Some(s) = loaded
        {
            self.insert(s);
        }
        self.cursor = self
            .cursor
            .filter(|p| self.library.segments.contains_key(&p.segment));
        let mut next = self.cursor.and_then(|mut c| {
            c.block += 1;
            let old = &self.library.segments[&c.segment];
            if c.block == old.prints.len() {
                let mut links = self
                    .library
                    .segments
                    .values()
                    .filter(|s| s.prev == old.id || old.next == s.id);
                let successor = links.next()?;
                if links.next().is_some() {
                    return None;
                }
                c.segment = successor.id;
                c.block = 0;
            }
            self.matches(&self.library.segments[&c.segment].prints, c, 0)
                .then_some(c)
        });
        if next.is_none() {
            if let Some(old) = self.cursor {
                self.retention.reset();
                // A replay that reached the known end can extend that timeline.
                // Losing a match in the middle (seek, notification) cannot.
                let tail = old.block + 1 == self.library.segments[&old.segment].prints.len()
                    && self.matched >= 32;
                if self.prefix != 0 {
                    self.commit();
                }
                self.prev = if tail { old.segment } else { 0 };
            }
            self.matched = 0;
            if self.pending_match(print) {
                self.commit();
            }
            next = self.locate(print);
            if next.is_none()
                && let Some(bg) = &self.background
                && let Some(id) = self.retention.lookup(print)
                && !self.library.segments.contains_key(&id)
            {
                self.retention.load(id, bg);
            }
            if let Some(c) = next {
                // Remove the recognition window already present at the start
                // of the known suffix. Wait for sustained overlap before linking.
                if c.block <= 12 && self.live.len() >= MIN_RUN + c.block && self.prev != c.segment {
                    self.live.truncate(self.live.len() - c.block);
                    self.prints.truncate(self.live.len());
                    let end = self.live.last().unwrap().end_frame.unwrap();
                    self.attacks.retain(|a| a.frame < end);
                    self.prefix = c.segment;
                } else {
                    self.commit();
                    self.prev = 0;
                }
            }
        }
        if next.is_some() {
            self.matched += 1;
            if self.matched == 32 && self.prefix != 0 {
                self.commit();
                self.prev = 0;
            }
            next = next.filter(|c| self.library.segments.contains_key(&c.segment));
        }
        if let Some(c) = next {
            if let Some(bg) = &mut self.background {
                if self.cursor.is_none_or(|old| old.segment != c.segment) {
                    self.library.order.retain(|&id| id != c.segment);
                    self.library.order.push_back(c.segment);
                }
                if self.matched == 16
                    || (self.matched > 16
                        && self.cursor.is_some_and(|old| old.segment != c.segment))
                {
                    bg.submit(&self.library, c.segment);
                }
                if let Some(id) = self
                    .retention
                    .observe(&self.library.segments[&c.segment], bg)
                    && !self.library.segments.contains_key(&id)
                {
                    self.retention.load(id, bg);
                }
            }
        } else {
            self.retention.reset();
        }
        self.cursor = next;
        let event = self.resolve(&mut snapshot, next);
        if next.is_none() {
            self.attacks.extend_from_slice(&events[..n]);
            self.live.push(snapshot);
            self.prints.push(print);
            if self.live.len() == CHUNK {
                self.commit();
            }
        }
        // Both clocks are continuous across cache acquisition/loss. Suppress
        // double flashes when two estimators disagree near the handover.
        if let Some(f) = event
            && self.silent == 0
            && self
                .last_beat
                .is_none_or(|last| f >= last + self.rate as u64 / 5)
        {
            self.beats += 1;
            self.last_beat = Some(f);
        }
        snapshot.last_beat_frame = self.last_beat;
        self.first += HOP as u64;
        snapshot.generation = self.generation;
        snapshot.beat_count = self.beats;
        snapshot.end_frame = Some(self.first);
        // Only adjust published BPM, never the live history used to build segments.
        self.guard_tempo(&mut snapshot, next.is_some());
        if self.silent > 0 {
            return (Snapshot::default(), false);
        }
        (snapshot, next.is_some())
    }

    fn guard_tempo(&mut self, snapshot: &mut Snapshot, hit: bool) {
        // Allow two fingerprint windows for recognition after a short interruption.
        // A single accidental match must not extend the grace period.
        const WINDOW: usize = 8;
        if hit && self.matched >= WINDOW {
            self.recent_tempo = snapshot.rhythm.map(|r| (r.bpm, WINDOW));
        } else if let Some((bpm, left)) = self.recent_tempo {
            self.recent_tempo = (left > 1).then_some((bpm, left - 1));
            if !hit
                && let Some(r) = &mut snapshot.rhythm
                && (r.bpm - bpm).abs() > 0.10 * bpm
            {
                r.bpm = bpm;
            }
        }
    }

    // Keep levels, spectrum and attacks from live PCM. All event timestamps
    // returned here are in the live generation, including after a seek.
    fn resolve(&mut self, snapshot: &mut Snapshot, next: Option<Position>) -> Option<u64> {
        let mut event = snapshot.last_beat_frame.filter(|&f| f >= self.first);
        if let Some(c) = next {
            let segment = &self.library.segments[&c.segment];
            let cue = segment.cue(c.block, &mut self.background);
            let mut rhythm = cue.rhythm;
            // Recognition itself takes several packets. Reconcile only the
            // recent edge, not the whole beat counter before a seek.
            let mut pending = None;
            if self.matched <= 8 {
                for back in 1..=c.block.min(self.matched + 3).min(8) {
                    let block = c.block - back;
                    let previous = segment.cue(block, &mut self.background);
                    if let Some(b) = previous.beat {
                        let age = back * HOP + c.lag - b as usize;
                        pending = self.first.checked_sub(age as u64);
                        if rhythm.is_none() && pending.is_some() {
                            rhythm = previous.rhythm.map(|mut r| {
                                r.phase = (r.phase
                                    + (back * HOP) as f32 * r.bpm / (60. * self.rate as f32))
                                    .fract();
                                r
                            });
                        }
                        break;
                    }
                }
            }
            self.buildup = cue.buildup;
            if let Some(m) = cue.mood {
                snapshot.mood = Some(snapshot.mood.map_or(m, |live| metil::Mood {
                    brightness: 0.7 * m.brightness + 0.3 * live.brightness,
                    intensity: 0.7 * m.intensity + 0.3 * live.intensity,
                }));
            }
            // A verified timeline owns both phase and events. The old live
            // confidence can dip for a single block precisely on a cached beat.
            if let Some(mut r) = rhythm {
                r.phase = (r.phase + c.lag as f32 * r.bpm / (60. * self.rate as f32)).fract();
                snapshot.rhythm = Some(r);
                let offset = cue.beat;
                // The incoming block ends lag frames later than the
                // aligned block. Include early beats of the following block.
                let following = if c.lag > 0 && c.block + 1 < segment.prints.len() {
                    segment
                        .cue(c.block + 1, &mut self.background)
                        .beat
                        .filter(|&b| (b as usize) < c.lag)
                        .map(|b| HOP + b as usize)
                } else {
                    None
                };
                event = offset
                    .map(usize::from)
                    .filter(|&b| b >= c.lag)
                    .or(following)
                    .map(|b| self.first + (b - c.lag) as u64);
                if c.block == 0
                    && let Some(b) = offset
                    && (b as usize) < c.lag
                {
                    // The preceding segment could not look into this one yet.
                    event = self.first.checked_sub((c.lag - b as usize) as u64);
                }
                event = event.or(pending);
            }
        }
        event
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tempfile::tempdir;

    fn signal(mut seed: u32, blocks: usize) -> Vec<f32> {
        stream(&mut seed, blocks)
    }
    fn stream(state: &mut u32, blocks: usize) -> Vec<f32> {
        (0..blocks * HOP)
            .map(|_| {
                let mut x = *state;
                x ^= x << 13;
                x ^= x >> 17;
                x ^= x << 5;
                *state = x;
                x as i32 as f32 / i32::MAX as f32 * 0.2
            })
            .collect()
    }
    fn feed(cache: &mut StreamCache, pcm: &[f32]) -> usize {
        pcm.as_chunks::<HOP>()
            .0
            .iter()
            .filter(|b| cache.process(&b[..]).1)
            .count()
    }

    fn files(dir: &Path) -> Vec<PathBuf> {
        fs::read_dir(dir)
            .unwrap()
            .flatten()
            .map(|e| e.path())
            .filter(|p| p.extension().is_some_and(|e| e == "bin"))
            .collect()
    }

    // Seed an existing disk library independently of the admission rules.
    // Random samples used in seek tests deliberately have no musical grid.
    fn seed(c: &StreamCache, dir: &Path) {
        for s in c.library.segments.values() {
            s.save(dir).unwrap();
        }
    }

    fn warm(c: &mut StreamCache, pcm: &[f32]) {
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(3);
        for b in pcm.as_chunks::<HOP>().0 {
            let (_, hit) = c.process(b);
            if hit && c.matched >= 16 {
                return;
            }
            assert!(std::time::Instant::now() < deadline);
            std::thread::sleep(std::time::Duration::from_millis(2));
        }
        panic!("cold segment was not recognized");
    }

    #[test]
    fn first_pass_is_bounded_and_never_persisted() {
        first_pass(36);
    }

    #[test]
    #[ignore = "one hour of synthetic 48 kHz audio"]
    fn hour_of_unrepeated_audio() {
        first_pass((3600_usize * 48000).div_ceil(CHUNK * HOP));
    }

    fn first_pass(chunks: usize) {
        let dir = tempdir().unwrap();
        let mut c = StreamCache::open(Some(dir.path().into()), 48000, 1).unwrap();
        let mut state = 1;
        for i in 0..chunks {
            let mut pcm = stream(&mut state, CHUNK);
            for x in &mut pcm {
                *x *= 0.01;
            }
            for n in ((24000 - i * CHUNK * HOP % 24000) % 24000..pcm.len()).step_by(24000) {
                pcm[n] = 1.;
            }
            assert_eq!(feed(&mut c, &pcm), 0);
            assert!(c.library.blocks <= RECENT);
        }
        c.gap();
        assert_eq!(
            c.retention.repeated(&signal_prints(1)),
            chunks * CHUNK <= MAX_BLOCKS + RECENT
        );
        drop(c);
        assert!(files(dir.path()).is_empty());
    }

    fn signal_prints(seed: u32) -> Vec<Print> {
        let mut cache = StreamCache::open(None, 48000, 1).unwrap();
        signal(seed, CHUNK)
            .as_chunks::<HOP>()
            .0
            .iter()
            .map(|p| cache.fingerprint(p))
            .collect()
    }

    #[test]
    fn long_song_is_admitted_from_sparse_history_only_on_replay() {
        let dir = tempdir().unwrap();
        let mut c = StreamCache::open(Some(dir.path().into()), 48000, 1).unwrap();
        let mut song = signal(1899, CHUNK);
        for v in &mut song {
            *v *= 0.01;
        }
        for i in (0..song.len()).step_by(24000) {
            song[i] = 1.;
        }
        feed(&mut c, &song);
        let mut state = 77;
        for _ in 0..RECENT / CHUNK {
            feed(&mut c, &stream(&mut state, CHUNK));
        }
        c.gap();
        assert!(files(dir.path()).is_empty());
        assert_eq!(feed(&mut c, &song[73..]), 0);
        c.gap();
        drop(c);
        assert_eq!(files(dir.path()).len(), 1);
    }

    #[test]
    fn repeated_music_survives_stream_and_loads_only_on_demand() {
        let dir = tempdir().unwrap();
        let mut music = signal(293, CHUNK);
        for v in &mut music {
            *v *= 0.01;
        }
        for i in (0..music.len()).step_by(24000) {
            music[i] = 1.;
        }
        let mut c = StreamCache::open(Some(dir.path().into()), 48000, 1).unwrap();
        feed(&mut c, &music);
        c.gap();
        assert!(files(dir.path()).is_empty());
        for _ in 0..3 {
            assert!(feed(&mut c, &music[..400 * HOP]) > 380);
            c.gap();
        }
        assert!(files(dir.path()).is_empty());
        assert!(feed(&mut c, &music) > 2000);
        c.gap();
        drop(c);
        let saved = files(dir.path());
        assert_eq!(saved.len(), 1);
        let mut c = StreamCache::open(Some(dir.path().into()), 48000, 1).unwrap();
        assert_eq!(c.library.blocks, 0);
        let mut state = 1;
        for _ in 0..18 {
            feed(&mut c, &stream(&mut state, CHUNK));
        }
        c.gap();
        warm(&mut c, &music);
        assert!(c.library.segments.values().any(|s| s.path.is_some()));
        drop(c);
        assert_eq!(files(dir.path()), saved);
    }

    #[test]
    fn repeated_quiet_noise_does_not_qualify_for_disk() {
        let dir = tempdir().unwrap();
        let mut c = StreamCache::open(Some(dir.path().into()), 48000, 1).unwrap();
        let mut noise = signal(983, CHUNK);
        for v in &mut noise {
            *v *= 0.003;
        }
        feed(&mut c, &noise);
        c.gap();
        assert!(feed(&mut c, &noise) > 2000);
        c.gap();
        drop(c);
        assert!(files(dir.path()).is_empty());
    }
    #[test]
    fn tempo_guard_expires_without_changing_phase_or_events() {
        let mut c = StreamCache::open(None, 48000, 1).unwrap();
        let mut s = Snapshot {
            rhythm: Some(metil::Rhythm {
                bpm: 105.,
                phase: 0.5,
                confidence: 0.67,
            }),
            ..Default::default()
        };
        c.matched = 32;
        c.guard_tempo(&mut s, true);
        c.matched = 0;
        let live = metil::Rhythm {
            bpm: 84.,
            phase: 0.02,
            confidence: 0.68,
        };
        s.last_beat_frame = Some(123);
        for i in 0..9 {
            s.rhythm = Some(live);
            c.guard_tempo(&mut s, false);
            assert_eq!(
                s.rhythm,
                Some(metil::Rhythm {
                    bpm: if i < 8 { 105. } else { 84. },
                    ..live
                })
            );
            assert_eq!(s.last_beat_frame, Some(123));
        }
        c.matched = 32;
        c.guard_tempo(&mut s, true);
        c.gap();
        s.rhythm.as_mut().unwrap().bpm = 155.;
        c.guard_tempo(&mut s, false);
        assert_eq!(s.rhythm.unwrap().bpm, 155.);
    }

    #[test]
    fn a_confidence_dip_on_the_beat_cannot_switch_the_clock() {
        let mut c = StreamCache::open(None, 48000, 1).unwrap();
        let rhythm = metil::Rhythm {
            bpm: 155.,
            phase: 0.,
            confidence: 0.44,
        };
        let beat = Snapshot {
            rhythm: Some(rhythm),
            last_beat_frame: Some(255),
            beat_count: 1,
            end_frame: Some(256),
            ..Default::default()
        };
        let track = Track::from_blocks(vec![beat], vec![], 48000, 1).unwrap();
        c.library.insert(Segment {
            id: 1,
            path: None,
            prev: 0,
            next: 0,
            prints: vec![],
            track,
        });
        let mut live = Snapshot {
            rhythm: Some(metil::Rhythm {
                confidence: 0.9,
                phase: 0.58,
                ..rhythm
            }),
            ..Default::default()
        };
        assert_eq!(
            c.resolve(
                &mut live,
                Some(Position {
                    segment: 1,
                    ..Default::default()
                })
            ),
            Some(255)
        );
        assert_eq!(live.rhythm, Some(rhythm));
    }

    #[test]
    fn replay_recovers_lock_history_including_first_packet() {
        let mut pcm = signal(927, 454);
        for x in &mut pcm {
            *x *= 0.002;
        }
        for i in 0..5 {
            pcm[i * 24000 + 32] = 1.;
        }
        let mut c = StreamCache::open(None, 48000, 1).unwrap();
        feed(&mut c, &pcm);
        assert!(c.beats < 5);
        c.gap();
        let mut pulses = vec![];
        for (i, block) in pcm.as_chunks::<HOP>().0.iter().enumerate() {
            let (s, hit) = c.process(block);
            if s.beat_count > pulses.len() as u64 {
                assert!(hit && s.rhythm.is_some());
                pulses.push((i * HOP, s.last_beat_frame.unwrap() as usize));
            }
        }
        assert_eq!(pulses.len(), 5, "{pulses:?}");
        for (i, (arrival, stamp)) in pulses.into_iter().enumerate() {
            assert!(arrival.abs_diff(i * 24000) < 1800);
            assert!(stamp.abs_diff(i * 24000) < 800);
        }
    }
    #[test]
    fn continuous_switch_and_notification_in_memory() {
        let mut cache = StreamCache::open(None, 48000, 1).unwrap();
        let a = signal(33, 220);
        let b = signal(18, 200);
        // No pause, track metadata or explicit reset between tracks.
        assert_eq!(feed(&mut cache, &a), 0);
        assert_eq!(feed(&mut cache, &b), 0);
        assert!(feed(&mut cache, &a[..60 * HOP]) > 50);
        let mixed: Vec<_> = a[60 * HOP..90 * HOP]
            .iter()
            .zip(&b)
            .map(|(x, y)| x + y)
            .collect();
        assert_eq!(feed(&mut cache, &mixed), 0);
        assert!(feed(&mut cache, &a[90 * HOP..]) > 120);
        assert!(feed(&mut cache, &b[80 * HOP..]) > 110);
        assert!(cache.library.segments.values().all(|s| s.path.is_none()));
    }

    #[test]
    fn restart_before_first_flush() {
        let dir = tempdir().unwrap();
        let a = signal(31, 100);
        let mut c = StreamCache::open(Some(dir.path().into()), 48000, 1).unwrap();
        assert_eq!(feed(&mut c, &a), 0);
        assert!(c.library.order.is_empty());
        assert!(feed(&mut c, &a) >= 95);
    }
    #[test]
    fn seeks_pause_gain_and_partial_switch() {
        let dir = tempdir().unwrap();
        let a = signal(155, 750);
        let b = signal(77, 450);
        let mut c = StreamCache::open(Some(dir.path().into()), 48000, 1).unwrap();
        assert_eq!(feed(&mut c, &a[..420 * HOP]), 0);
        c.gap();
        assert_eq!(feed(&mut c, &b[..240 * HOP]), 0);
        c.gap();
        seed(&c, dir.path());
        drop(c);
        let mut c = StreamCache::open(Some(dir.path().into()), 48000, 1).unwrap();
        assert_eq!(c.library.blocks, 0);
        warm(&mut c, &a);
        c.gap();
        warm(&mut c, &b);
        c.gap();
        assert_eq!(c.library.order.len(), 2);
        for start in [12, 255, 100 * HOP + 137, 3 * HOP, 220 * HOP + 17] {
            let fragment: Vec<_> = a[start..start + 60 * HOP]
                .iter()
                .map(|x| 0.73 * x)
                .collect();
            assert!(feed(&mut c, &fragment) >= 50, "position {start}");
        }
        for _ in 0..100 {
            assert_eq!(c.process(&[0.; HOP]), (Snapshot::default(), false));
        }
        assert!(feed(&mut c, &a[91..HOP * 60 + 91]) >= 50);
        assert!(!c.process(&b[..HOP]).1);
        assert!(feed(&mut c, &b[HOP..HOP * 90]) >= 80);
        assert_eq!(feed(&mut c, &b[HOP * 260..]), 0);
        c.gap();
        assert!(feed(&mut c, &a[..200 * HOP]) >= 190);
    }

    #[test]
    fn overlapping_replays_join_both_ends_and_survive_restart() {
        let dir = tempdir().unwrap();
        let pcm = signal(347, 720);
        let mut c = StreamCache::open(Some(dir.path().into()), 48000, 1).unwrap();
        feed(&mut c, &pcm[200 * HOP..450 * HOP]);
        c.gap();
        let center = c.library.order[0];
        assert!(feed(&mut c, &pcm[300 * HOP..]) > 140);
        c.gap();
        assert!(feed(&mut c, &pcm[..380 * HOP]) > 170);
        c.gap();
        seed(&c, dir.path());
        drop(c);
        let mut c = StreamCache::open(Some(dir.path().into()), 48000, 1).unwrap();
        warm(&mut c, &pcm[200 * HOP..]);
        c.gap();
        warm(&mut c, &pcm[450 * HOP..]);
        c.gap();
        warm(&mut c, &pcm);
        c.gap();
        assert_eq!(c.library.blocks, 720);
        assert_eq!(c.library.order.len(), 3);
        assert_eq!(c.library.segments[&c.library.order[1]].prev, center);
        assert_eq!(c.library.segments[&c.library.order[2]].next, center);
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(4);
        while c.background.as_mut().unwrap().get(center, 0).is_none() {
            assert!(std::time::Instant::now() < deadline);
            std::thread::sleep(std::time::Duration::from_millis(2));
        }
        assert!(feed(&mut c, &pcm) > 710);
    }

    #[test]
    fn cached_and_uncached_pcm_have_identical_live_features() {
        let pcm = signal(234, 300);
        let mut c = StreamCache::open(None, 48000, 1).unwrap();
        feed(&mut c, &pcm);
        c.gap();
        let (mut live, _reader) = Analyzer::new(48000, 1, HOP).unwrap();
        let mut hits = 0;
        let mut previous = 0;
        for (i, block) in pcm.as_chunks::<HOP>().0.iter().enumerate() {
            let mut actual = block.to_vec();
            if (150..156).contains(&i) {
                actual.fill(0.7);
            }
            let expected = live.process(&actual, (i * HOP) as u64).unwrap();
            let (s, hit) = c.process(&actual);
            hits += usize::from(hit);
            assert_eq!(s.end_frame, expected.end_frame);
            assert_eq!(s.generation, 1);
            assert_eq!(s.spectrum, expected.spectrum);
            assert_eq!(s.peak, expected.peak);
            assert_eq!(s.attack, expected.attack);
            assert!(s.beat_count >= previous);
            previous = s.beat_count;
        }
        assert!(hits > 280);
    }

    #[test]
    fn unversioned_library_is_not_reused() {
        let dir = tempdir().unwrap();
        let pcm = signal(943, 150);
        let mut c = StreamCache::open(None, 48000, 1).unwrap();
        feed(&mut c, &pcm);
        c.gap();
        let segment = &c.library.segments[&c.library.order[0]];
        let path = segment.save(dir.path()).unwrap();
        let data = fs::read(&path).unwrap();
        let raw = &data[HEADER + 16..HEADER + 16 + 22 * 150];
        let key = blake3::hash(raw);
        let mut legacy = b"MSYS0002".to_vec();
        legacy.extend(150u32.to_le_bytes());
        legacy.extend(key.as_bytes());
        legacy.extend(raw);
        segment.track.write(key.as_bytes(), &mut legacy).unwrap();
        fs::write(path, legacy).unwrap();
        let mut c = StreamCache::open(Some(dir.path().into()), 48000, 1).unwrap();
        assert_eq!(feed(&mut c, &pcm), 0);
    }

    #[test]
    fn corrupted_chunk_is_ignored() {
        let dir = tempdir().unwrap();
        let a = signal(111, 130);
        let mut c = StreamCache::open(Some(dir.path().into()), 44100, 1).unwrap();
        feed(&mut c, &a);
        c.gap();
        seed(&c, dir.path());
        drop(c);
        let path = fs::read_dir(dir.path())
            .unwrap()
            .flatten()
            .map(|e| e.path())
            .find(|p| p.extension().is_some_and(|ext| ext == "bin"))
            .unwrap();
        let mut b = fs::read(&path).unwrap();
        b[200] ^= 1;
        fs::write(path, b).unwrap();
        let mut c = StreamCache::open(Some(dir.path().into()), 44100, 1).unwrap();
        assert_eq!(feed(&mut c, &a), 0);
    }

    #[test]
    #[ignore = "Set METIL_TEST_PCM to stereo f32le at 48 kHz"]
    fn track_replay() {
        let dir = tempdir().unwrap();
        let input = fs::read(std::env::var_os("METIL_TEST_PCM").unwrap()).unwrap();
        let pcm: Vec<f32> = input
            .as_chunks::<4>()
            .0
            .iter()
            .map(|b| f32::from_le_bytes(*b))
            .collect();
        let mut c = StreamCache::open(Some(dir.path().into()), 48000, 2).unwrap();
        for b in pcm.as_chunks::<512>().0 {
            c.process(b);
        }
        c.gap();
        assert!(files(dir.path()).is_empty());
        for b in pcm.as_chunks::<512>().0 {
            c.process(b);
        }
        c.gap();
        drop(c);
        println!("saved {} fragments", files(dir.path()).len());
        let mut c = StreamCache::open(Some(dir.path().into()), 48000, 2).unwrap();
        for offset in [0, 45 * 48000 + 73, 12 * 48000 + 183, 98 * 48000 + 1] {
            let mut hits = 0;
            let mut total = 0;
            let mut early = Vec::new();
            let mut beats = 0;
            let mut bpms = Vec::new();
            let mut previews = 0;
            let mut last = (c.generation, c.beats);
            for chunk in pcm[offset * 2..]
                .as_chunks::<512>()
                .0
                .iter()
                .take(if offset == 0 { usize::MAX } else { 3000 })
            {
                let (s, hit) = c.process(chunk);
                if let Some(r) = s.rhythm {
                    bpms.push(r.bpm);
                }
                if c.buildup > 0. {
                    previews += 1;
                }
                if hit {
                    hits += 1;
                }
                if s.beat_count > 0 && last != (s.generation, s.beat_count) {
                    if total < 560 {
                        early.push(total);
                    }
                    beats += 1;
                }
                if s.end_frame.is_some() {
                    last = (s.generation, s.beat_count);
                }
                total += 1;
            }
            println!("opening events {early:?}");
            bpms.sort_by(f32::total_cmp);
            let median = bpms[bpms.len() / 2];
            let half = bpms.iter().filter(|&&b| b < 90.).count();
            println!(
                "offset {offset} {hits}/{total} hits, {beats} beats, median {median:.2} BPM, below 90: {half}, buildup blocks {previews}"
            );
            assert!(hits * 100 > total * 95);
        }
    }
}
