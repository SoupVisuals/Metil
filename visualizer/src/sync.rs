use metil::Snapshot;
use std::{collections::VecDeque, path::Path};

#[cfg(test)]
mod benchmark;

// A cache miss can clear rhythm while the counter still contains a fresh pulse.
pub fn fresh_beat(s: &Snapshot, rate: u32, previous: (u64, u64)) -> bool {
    (s.generation, s.beat_count) != previous
        && s.last_beat_frame
            .zip(s.end_frame)
            .is_some_and(|(beat, end)| end.saturating_sub(beat) <= rate as u64 / 8)
}

pub const THRESHOLD: f32 = 0.14;
pub const SPAN: f64 = 3.;

#[derive(Default, Clone, Copy)]
pub struct Frame {
    pub time: f64,
    pub sample: Snapshot,
    pub meter: Option<&'static str>,
    pub decay: f32,
    pub wave: f32,
    pub edges: [crate::bass::Edge; 6],
    pub scores: [f32; 4],
    pub accent: f32,
    pub gap_ms: u32,
    pub remaining_ms: f32,
    pub fired: bool,
    pub impact: f32,
    pub beat: Option<f64>,
}

#[derive(Default, Clone)]
pub struct Trace {
    pub frames: VecDeque<Frame>,
    pub now: f64,
}

impl Trace {
    // Thin marks extend rightward from the sample. Prefer a hit under the pointer.
    pub fn pick(&self, fraction: f32, width: f32) -> Option<usize> {
        let t = self.now - SPAN * (1. - fraction as f64);
        let count = self.frames.partition_point(|f| f.time <= t);
        if let Some(i) = count.checked_sub(1) {
            let f = self.frames[i];
            if f.accent >= THRESHOLD && (t - f.time) * width as f64 <= 2. * SPAN {
                return Some(i);
            }
        }
        self.nearest(fraction)
    }

    pub fn nearest(&self, fraction: f32) -> Option<usize> {
        let t = self.now - SPAN * (1. - fraction.clamp(0., 1.) as f64);
        let i = self.frames.partition_point(|f| f.time < t);
        match (i.checked_sub(1), self.frames.get(i)) {
            (Some(prev), Some(next)) if next.time - t < t - self.frames[prev].time => Some(i),
            (Some(prev), _) => Some(prev),
            (None, Some(_)) => Some(i),
            _ => None,
        }
    }
}

#[derive(Default)]
pub struct SyncView {
    pub visible: bool,
    pub impact: f32,
    percussion: crate::bass::Percussion,
    pub reference: Vec<f64>,
    pub trace: Trace,
    pub held: Option<(Trace, usize)>,
    previous: Option<u64>,
    last_flash: Option<u64>,
    last_supported: bool,
    rms_mean: f32,
    rms_power: f32,
}

pub fn reference(path: &Path) -> Option<Vec<f64>> {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).parent()?;
    let file = std::fs::read(root.join("music/calibration/references.json")).ok()?;
    let refs: std::collections::HashMap<String, Vec<f64>> = serde_json::from_slice(&file).ok()?;
    let path = path.canonicalize().ok()?;
    refs.into_iter()
        .find_map(|(name, beats)| (Path::new(&name).canonicalize().ok()? == path).then_some(beats))
}

impl SyncView {
    pub fn new(reference: Vec<f64>) -> Self {
        Self {
            reference,
            ..Default::default()
        }
    }
    pub fn reset(&mut self) {
        self.percussion = Default::default();
        self.impact = 0.;
        self.trace.frames.clear();
        self.trace.now = 0.;
        self.held = None;
        self.previous = None;
        self.last_flash = None;
        self.last_supported = false;
        self.rms_mean = 0.;
        self.rms_power = 0.;
    }

    pub fn update(&mut self, s: &Snapshot, rate: u32, pos: u64, actual: bool) -> bool {
        let hz = rate as f64;

        self.trace.now = pos as f64 / hz;
        let dt = self.previous.map_or(1. / 60., |prev| {
            pos.saturating_sub(prev) as f32 / rate as f32
        });
        // Compression flattens the envelope. Measure relative variation,
        // independent of the playback gain, before admitting masked attacks.
        let k = 1. - (-dt / 0.55).exp();
        self.rms_mean += k * (s.rms - self.rms_mean);
        self.rms_power += k * (s.rms * s.rms - self.rms_power);
        let spread = (self.rms_power - self.rms_mean * self.rms_mean)
            .max(0.)
            .sqrt();
        let dense = self.rms_mean > 0.005 && spread < self.rms_mean * 0.20;
        let supported = dense
            && s.rhythm.is_some_and(|r| {
                let phase = r.phase * 60. / r.bpm;
                r.confidence >= 0.7 && (phase <= 0.045 || 60. / r.bpm - phase <= 0.025)
            });
        let burst_gate = dense.then_some(if supported { 0.075 } else { 0.32 });
        let accent = self.percussion.accent(&s.spectrum, dt, burst_gate);
        // Treat the FFT attack and the following crossover as one hit.
        let gap_ms = if supported && !self.last_supported && self.percussion.burst.score >= 0.45 {
            65
        } else if !self.last_supported && self.impact < 0.3 && accent > 0.5 {
            45
        } else {
            105
        };
        let gap_frames = rate as f32 * (gap_ms as f32 / 1000.);
        let remaining = self
            .last_flash
            .map_or(0., |t| (gap_frames - pos.saturating_sub(t) as f32).max(0.));
        let fire = accent >= THRESHOLD && dt > 0. && remaining == 0.;
        if fire {
            let aligned = actual
                || s.last_beat_frame
                    .is_some_and(|b| pos.abs_diff(b) < rate as u64 * 7 / 100)
                || s.rhythm.is_some_and(|r| {
                    r.confidence >= 0.6 && r.phase.min(1. - r.phase) * 60. <= 0.07 * r.bpm
                });
            self.impact = if aligned { accent } else { 0.68 * accent };
        }
        self.previous = Some(pos);
        if fire {
            self.last_flash = Some(pos);
            self.last_supported = supported;
        }
        if dt == 0. {
            return false;
        }
        let trace = &mut self.trace;
        trace.frames.push_back(Frame {
            time: trace.now,
            sample: *s,
            scores: self.percussion.scores,
            edges: self.percussion.edges(),
            accent,
            gap_ms,
            remaining_ms: remaining * 1000. / rate as f32,
            fired: fire,
            impact: if fire { self.impact } else { 0. },
            beat: s.last_beat_frame.filter(|_| actual).map(|b| b as f64 / hz),
            ..Frame::default()
        });

        while trace
            .frames
            .front()
            .is_some_and(|f| f.time < trace.now - SPAN)
            || trace.frames.len() > 1200
        {
            trace.frames.pop_front();
        }
        fire
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn decisions_and_selected_frames_match_live_detector() {
        let mut sync = SyncView::default();
        let mut s = Snapshot {
            end_frame: Some(0),
            ..Default::default()
        };
        s.spectrum[28] = 0.4;
        assert!(sync.update(&s, 48000, 0, false));
        let hat = sync.trace.frames[0];
        assert_eq!(hat.scores, [0., 0., 0.25, 0.]);
        assert_eq!(hat.impact, 0.68 * hat.accent);
        s.spectrum[2] = 0.3;
        assert!(!sync.update(&s, 48000, 960, false));
        let blocked = sync.trace.frames[1];
        assert_eq!(blocked.gap_ms, 45);
        assert!((blocked.remaining_ms - 25.).abs() < 0.01);
        assert!(blocked.edges[0].rise > blocked.edges[0].threshold);
        assert!(blocked.accent > THRESHOLD && !blocked.fired);
        s.spectrum.fill(0.);
        sync.update(&s, 48000, 1600, false);
        s.spectrum[2] = 0.4;
        s.last_beat_frame = Some(2400);
        assert!(sync.update(&s, 48000, 2400, true));
        let kick = sync.trace.frames[3];
        assert_eq!(kick.impact, kick.accent);
        assert_eq!(kick.beat, Some(0.05));
        assert_eq!(sync.trace.pick(0.99, 300.), Some(1));
        sync.held = Some((sync.trace.clone(), 1));
        sync.update(&s, 48000, 192000, false);
        assert_eq!(sync.trace.frames.len(), 1);
        assert_eq!(sync.held.as_ref().unwrap().0.frames.len(), 4);
        sync.reset();
        assert!(sync.held.is_none() && sync.trace.frames.is_empty());
    }
}
