//! Loopback has no track id or transport clock. Confirm a position from
//! the sound itself, then verify every block before using its snapshot.
use metil::{
    Analyzer, Onset, Reader, Snapshot,
    cache::{HOP, Track},
};
use std::{
    collections::{HashMap, VecDeque},
    fs,
    io::{self, Write},
    path::{Path, PathBuf},
    time::{SystemTime, UNIX_EPOCH},
};
use tempfile::NamedTempFile;

const CHUNK: usize = 2048;
const MIN_RUN: usize = 64;
const MAX_BLOCKS: usize = 256 * 1024;
const MAGIC: &[u8; 8] = b"MSYS0002";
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
    prints: Vec<Print>,
    track: Track,
}

impl Segment {
    fn save(&self, dir: &Path) -> io::Result<PathBuf> {
        fs::create_dir_all(dir)?;
        let mut prints = Vec::with_capacity(self.prints.len() * 22);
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

    fn load(path: PathBuf, rate: u32, channels: usize) -> Option<Self> {
        let id: u64 = path.file_stem()?.to_str()?.parse().ok()?;
        if id == u64::MAX || path.file_stem()? != format!("{id:020}").as_str() {
            return None;
        }
        if path.metadata().ok()?.len() > 600_000 {
            return None;
        }
        let data = fs::read(&path).ok()?;
        if data.get(..8)? != MAGIC {
            return None;
        }
        let n = u32::from_le_bytes(data.get(8..12)?.try_into().ok()?) as usize;
        if !(MIN_RUN..=CHUNK).contains(&n) {
            return None;
        }
        let raw = data.get(HEADER..HEADER + 22 * n)?;
        let key = blake3::hash(raw);
        if key.as_bytes() != data.get(12..HEADER)? {
            return None;
        }
        let track = Track::read(&data[HEADER + 22 * n..], key.as_bytes(), rate, channels).ok()?;
        if track.frames() != (n * HOP) as u64 {
            return None;
        }
        let mut prints = Vec::with_capacity(n);
        for row in raw.as_chunks::<22>().0 {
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
        Some(Self {
            id,
            path: Some(path),
            prints,
            track,
        })
    }
}

#[derive(Default)]
struct Library {
    segments: HashMap<u64, Segment>,
    order: VecDeque<u64>,
    index: HashMap<u64, Vec<(u64, usize)>>,
    blocks: usize,
}
impl Library {
    fn open(dir: &Path, rate: u32, channels: usize) -> Self {
        let mut lib = Self::default();
        let mut files: Vec<_> = fs::read_dir(dir)
            .into_iter()
            .flatten()
            .flatten()
            .map(|e| e.path())
            .filter(|p| p.extension().is_some_and(|x| x == "bin"))
            .collect();
        files.sort();
        for path in files {
            if let Some(s) = Segment::load(path, rate, channels) {
                lib.insert(s);
            }
        }
        lib
    }
    fn insert(&mut self, s: Segment) {
        while self.blocks + s.prints.len() > MAX_BLOCKS {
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
            if let Some(path) = old.path {
                let _ = fs::remove_file(path);
            }
        }
        self.blocks += s.prints.len();
        for (i, p) in s.prints.iter().enumerate() {
            if p.rms > 0.0001 {
                self.index.entry(p.anchor).or_default().push((s.id, i));
            }
        }
        self.order.push_back(s.id);
        self.segments.insert(s.id, s);
    }
}

pub struct StreamCache {
    rate: u32,
    channels: usize,
    dir: Option<PathBuf>,
    library: Library,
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
        let library = dir
            .as_ref()
            .map(|path| Library::open(path, rate, channels))
            .unwrap_or_default();
        Ok(Self {
            dir,
            rate,
            channels,
            library,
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
    fn commit(&mut self) {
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
        let mut s = Segment {
            id,
            prints,
            track,
            path: None,
        };
        if let Some(dir) = &self.dir {
            match s.save(dir) {
                Ok(path) => s.path = Some(path),
                Err(err) => {
                    eprintln!("System cache switched to memory only: {err}");
                    self.dir = None;
                }
            }
        }
        self.library.insert(s);
    }
    pub fn gap(&mut self) {
        self.commit();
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
        (0..3)
            .all(|back| self.matches(prints, pos, back))
            .then_some(pos)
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
        let energy = pcm.iter().map(|x| x * x).sum::<f32>() / pcm.len() as f32;
        let rms = energy.sqrt();
        if !rms.is_finite() {
            self.gap();
            return (Snapshot::default(), false);
        }
        if rms < 0.00001 {
            let pause = (self.rate as usize).div_ceil(12 * HOP);
            self.silent += 1;
            if self.silent == pause {
                self.gap();
                self.silent = pause;
            }
            if self.silent >= pause {
                return (Snapshot::default(), false);
            }
        } else {
            self.silent = 0;
        }
        let print = self.fingerprint(pcm);
        self.seen += 1;
        let mut next = self.cursor.and_then(|mut c| {
            c.block += 1;
            // Only follow a neighbouring file if the audio continues to match.
            if c.block == CHUNK {
                let i = self.library.order.iter().position(|&id| id == c.segment)?;
                c.segment = *self.library.order.get(i + 1)?;
                c.block = 0;
            }
            self.matches(&self.library.segments[&c.segment].prints, c, 0)
                .then_some(c)
        });
        if self.cursor.is_some() && next.is_none() {
            self.reset();
        }
        if next.is_none() {
            if self.pending_match(print) {
                self.commit();
            }
            next = self.locate(print);
            if next.is_some() {
                self.commit();
                next = next.filter(|c| self.library.segments.contains_key(&c.segment));
                self.reset();
            }
        }
        self.cursor = next;
        let mut snapshot = if let Some(c) = next {
            let s = &self.library.segments[&c.segment];
            let frame = ((c.block + 1) * HOP - 1) as u64;
            let mut snap = s.track.at(frame).unwrap();
            let end = self.history.len() - c.lag;
            let gain = mono_rms(&self.history[end - HOP..end]) / s.prints[c.block].rms;
            for band in &mut snap.spectrum {
                *band *= gain;
            }
            snap.bass *= gain;
            snap.mid *= gain;
            snap.high *= gain;
            snap.rms = rms;
            snap.energy = energy;
            snap.peak = pcm.iter().fold(0_f32, |peak, x| peak.max(x.abs()));
            snap.attack *= gain;
            if snap.last_beat_frame.is_some_and(|b| frame - b < HOP as u64) {
                self.beats += 1;
                self.last_beat = snap.last_beat_frame.map(|b| self.first + b % HOP as u64);
            }
            snap.last_beat_frame = self.last_beat;
            snap
        } else {
            let Ok(s) = self.analyzer.process(pcm, self.first) else {
                self.gap();
                return (Snapshot::default(), false);
            };
            let mut events = [Onset::default(); 2];
            let (_, n) = self.reader.read(&mut events);
            self.attacks.extend_from_slice(&events[..n]);
            self.live.push(s);
            self.prints.push(print);
            if self.live.len() == CHUNK {
                self.commit();
            }
            self.beats = s.beat_count;
            s
        };
        self.first += HOP as u64;
        snapshot.generation = self.generation;
        snapshot.beat_count = self.beats;
        snapshot.end_frame = Some(self.first);
        if self.silent > 0 {
            return (Snapshot::default(), false);
        }
        (snapshot, next.is_some())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tempfile::tempdir;

    fn signal(seed: u32, blocks: usize) -> Vec<f32> {
        let mut x = seed;
        (0..blocks * HOP)
            .map(|_| {
                x ^= x << 13;
                x ^= x >> 17;
                x ^= x << 5;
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
        drop(c);
        let mut c = StreamCache::open(Some(dir.path().into()), 48000, 1).unwrap();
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
    fn corrupted_chunk_is_ignored() {
        let dir = tempdir().unwrap();
        let a = signal(111, 130);
        let mut c = StreamCache::open(Some(dir.path().into()), 44100, 1).unwrap();
        feed(&mut c, &a);
        c.gap();
        let path = fs::read_dir(dir.path())
            .unwrap()
            .next()
            .unwrap()
            .unwrap()
            .path();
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
        drop(c);
        let mut c = StreamCache::open(Some(dir.path().into()), 48000, 2).unwrap();
        for offset in [0, 45 * 48000 + 73, 12 * 48000 + 183, 98 * 48000 + 1] {
            let mut hits = 0;
            let mut total = 0;
            let mut beats = 0;
            let mut last = (0, 0);
            for chunk in pcm[offset * 2..]
                .as_chunks::<512>()
                .0
                .iter()
                .take(if offset == 0 { usize::MAX } else { 3000 })
            {
                let (s, hit) = c.process(chunk);
                if hit {
                    hits += 1;
                }
                if s.beat_count > 0 && last != (s.generation, s.beat_count) {
                    beats += 1;
                }
                last = (s.generation, s.beat_count);
                total += 1;
            }
            println!("offset {offset} {hits}/{total} hits, {beats} beats");
            assert!(hits * 100 > total * 95);
        }
    }
}
