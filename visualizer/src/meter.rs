//! Rolling accent profiles in the visualizer. A bar estimate never creates a hit.
use metil::Snapshot;
mod context;
use context::Hint;
pub use context::Timeline;

#[derive(Clone, Copy, Default)]
struct Beat {
    accent: f32,
    harmony: [f32; 12],
    thirds: u8,
    midpoint: f32,
    low: f32,
}

impl Beat {
    // Cosine distance between mid-band envelopes, insensitive to level.
    fn change(self, other: Self) -> f32 {
        let dot = |a: Self, b: Self| {
            a.harmony
                .iter()
                .zip(b.harmony)
                .map(|(x, y)| x * y)
                .sum::<f32>()
        };
        let norm = (dot(self, self) * dot(other, other)).sqrt();
        if norm < 1e-6 {
            0.
        } else {
            (1. - dot(self, other) / norm).clamp(0., 1.)
        }
    }
}

#[derive(Default)]
pub struct Meter {
    history: [Beat; 24],
    len: usize,
    current: Beat,
    number: Option<u64>,
    tempo: f32,
    last_high: f32,
    last_low: f32,
    last_bar: Option<u64>,
    last_phrase: Option<u64>,
    // A 6/8 bar may be reported as three pairs, then two triplets.
    regrouped_at: Option<u64>,
    // Preserve salient section entries beyond the short bar window.
    anchors: [Option<u64>; 8],
    section: Option<(u64, u64)>,
    pub label: Option<&'static str>,
}

impl Meter {
    fn signature(&self, size: usize, phase: usize) -> &'static str {
        // A six-eighth pattern can be tracked as three pairs. In that
        // representation the second group starts halfway through pulse two.
        if size == 3 && self.len >= 9 {
            let middle = (phase + 2) % 3;
            let grouped = self.history[..9]
                .as_chunks::<3>()
                .0
                .iter()
                .filter(|bar| {
                    let secondary = bar[middle].midpoint;
                    secondary > 0.035
                        && secondary
                            > 2. * bar[(middle + 1) % 3]
                                .midpoint
                                .max(bar[(middle + 2) % 3].midpoint)
                })
                .count();
            if grouped >= 2 {
                return "6/8";
            }
        }
        match size {
            3 => "3/4",
            4 => "4/4",
            _ => "6/8",
        }
    }

    fn advance(&mut self, number: u64, bpm: f32) {
        if let Some(prev) = self.number {
            if number != prev + 1 || (bpm - self.tempo).abs() > self.tempo * 0.1 {
                let regroup = number == prev + 1
                    && (bpm * 1.5 - self.tempo).abs() < self.tempo * 0.03
                    && self.label == Some("6/8")
                    && self.estimate() == Some((3, 1));
                *self = Self::default();
                if regroup {
                    self.regrouped_at = Some(number);
                }
            } else {
                self.history.rotate_right(1);
                self.history[0] = std::mem::take(&mut self.current);
                self.len = (self.len + 1).min(self.history.len());
            }
        }
        self.number = Some(number);
        self.tempo = bpm;
    }

    fn record_anchor(&mut self, number: u64) {
        if self.anchors[0] != Some(number)
            && self.len >= 4
            && self.current.accent > 0.4
            && self.history[..4]
                .iter()
                .all(|b| self.current.accent > b.accent + 0.08)
        {
            self.anchors.rotate_right(1);
            self.anchors[0] = Some(number);
            // Three distinct section entries an equal number of
            // four-beat bars apart can outlast changing drum patterns.
            for span in [16, 32] {
                if number >= 2 * span
                    && self.anchors.contains(&Some(number - span))
                    && self.anchors.contains(&Some(number - 2 * span))
                {
                    self.section = Some((number, span));
                }
            }
        }
    }

    fn estimate(&self) -> Option<(usize, usize)> {
        let mut top = 0.;
        let mut runner = 0.;
        let mut choice = None;
        for size in [2, 3, 4, 6] {
            let n = size * 3;
            if self.len < n {
                continue;
            }
            let beats = &self.history[..n];
            // Two dotted-quarter pulses only count as 6/8 with recurring thirds.
            if size == 2 && beats.iter().filter(|b| b.thirds == 3).count() < 4 {
                continue;
            }
            for phase in 0..size {
                let mut score = 0.;
                let mut wins = 0;
                let mut weakest = f32::MAX;
                for bar in beats.chunks_exact(size) {
                    let weight = |b: &Beat| b.accent.max(b.low);
                    let strong = weight(&bar[phase]);
                    let others = (bar.iter().map(weight).sum::<f32>() - strong) / (size - 1) as f32;
                    let margin = strong - others;
                    if strong > 0.33 && margin > 0.11 {
                        wins += 1;
                    }
                    weakest = weakest.min(margin);
                    score += margin;
                }
                if wins != 3 {
                    continue;
                }
                // Penalize alternating primary and secondary accents in 6/8.
                score = 0.5 * (score / 3. + weakest);
                if score > top {
                    runner = top;
                    top = score;
                    choice = Some((size, phase));
                } else {
                    runner = runner.max(score);
                }
            }
        }
        if top > 0.18 && top - runner > 0.065 {
            return choice;
        }
        // Carry only the bar phase, and only until three fresh bars are
        // available. Drop the bridge as soon as subdivisions disagree.
        if let Some(start) = self.regrouped_at {
            let elapsed = self.number? - start;
            if elapsed < 6
                && self.history[..self.len].iter().all(|b| b.thirds != 0)
                && self.history[..self.len]
                    .iter()
                    .filter(|b| b.thirds == 3)
                    .count()
                    * 2
                    >= self.len
            {
                return Some((2, ((elapsed + 1) % 2) as usize));
            }
        }
        let (anchor, span) = self.section?;
        let elapsed = self.number? - anchor;
        (elapsed <= span + 4).then_some((4, ((elapsed + 3) % 4) as usize))
    }

    // Return the amplitude of a new downbeat wave. Zero leaves normal
    // transient-driven sparks and flashes untouched.
    #[cfg(test)]
    fn update(&mut self, s: &Snapshot, hit: bool, strength: f32) -> f32 {
        self.with_context(s, hit, strength, None)
    }

    pub fn with_context(
        &mut self,
        s: &Snapshot,
        hit: bool,
        strength: f32,
        hint: Option<Hint>,
    ) -> f32 {
        let Some(r) = s.rhythm.filter(|r| r.confidence >= 0.5 && r.bpm > 0.) else {
            *self = Self::default();
            return 0.;
        };
        if self.number != Some(s.beat_count) {
            self.advance(s.beat_count, r.bpm);
            self.label = hint.map(|_| "4/4").or_else(|| {
                self.estimate()
                    .map(|(size, phase)| self.signature(size, phase))
            });
        }
        let bass_rise = (s.bass - self.last_low).max(0.);
        let treble_rise = s.high > 0.00025 && s.high > self.last_high * 2.;
        self.last_low = s.bass;
        self.last_high = s.high;
        if (r.phase - 0.5).abs() < 0.11 {
            self.current.midpoint = self.current.midpoint.max(bass_rise);
        }
        if hit || treble_rise {
            for k in 1..=2 {
                if (r.phase - k as f32 / 3.).abs() < 0.08 {
                    self.current.thirds |= 1 << (k - 1);
                }
            }
        }
        if r.phase * 60. > 0.16 * r.bpm {
            return 0.;
        }
        for (v, &bin) in self.current.harmony.iter_mut().zip(&s.spectrum[6..18]) {
            *v = v.max(bin);
        }
        let change = self.current.change(self.history[0]);
        let bass = (s.bass * 3.).min(1.);
        if hit {
            self.current.accent = self
                .current
                .accent
                .max(0.68 * strength + 0.18 * bass + 0.14 * change);
        }
        // A kick can peak a few frames after its initial click. Count that
        // rise as evidence for the same attack, never as another event.
        if self.current.accent > 0. && r.phase * 60. < 0.09 * r.bpm {
            self.current.low = self.current.low.max((bass_rise * 3.).min(0.85));
        }
        if !hit
            || (hint.is_some() && r.phase * 60. > 0.085 * r.bpm)
            || self.last_bar == self.number
            || strength < if hint.is_some() { 0.20 } else { 0.30 }
        {
            return 0.;
        }
        self.record_anchor(s.beat_count);
        let Some((size, phase)) = hint.map(|h| (4, h.phase)).or_else(|| self.estimate()) else {
            return 0.;
        };
        // Index zero is the immediately preceding pulse.
        if phase != size - 1 {
            return 0.;
        }
        self.last_bar = self.number;
        self.label = Some(self.signature(size, phase));
        let boundary = self
            .section
            .is_some_and(|(anchor, span)| s.beat_count == anchor || s.beat_count == anchor + span);
        let phrase = hint.map_or(change > 0.45 || boundary, |h| h.phrase)
            && self
                .last_phrase
                .is_none_or(|last| s.beat_count - last >= (4 * size) as u64);
        if phrase {
            self.last_phrase = self.number;
        }
        strength * if phrase { 1. } else { 0.7 }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use metil::Rhythm;

    fn snap(n: u64, phase: f32) -> Snapshot {
        Snapshot {
            beat_count: n,
            rhythm: Some(Rhythm {
                phase,
                confidence: 0.96,
                bpm: 120.,
            }),
            ..Default::default()
        }
    }

    #[test]
    fn meters_need_repetition_and_an_actual_downbeat() {
        for (size, label) in [(3, "3/4"), (4, "4/4"), (6, "6/8"), (2, "6/8")] {
            let mut meter = Meter::default();
            for n in 0..size * 8 {
                let accent = if n % size == 0 {
                    1.
                } else if size == 6 && n % 6 == 3 {
                    0.55
                } else {
                    0.24
                };
                let wave = meter.update(&snap(n, 0.), true, accent);
                if n >= 3 * size {
                    assert_eq!(meter.label, Some(label), "{size} {n}");
                    assert_eq!(wave > 0., n % size == 0);
                }
                if size == 2 {
                    meter.update(&snap(n, 0.33), true, 0.2);
                    meter.update(&snap(n, 0.67), true, 0.2);
                }
            }
            assert_eq!(meter.update(&snap(8 * size, 0.), false, 1.), 0.);
            assert_eq!(meter.update(&snap(100, 0.), true, 1.), 0.);
            assert_eq!(meter.label, None);
        }
    }

    #[test]
    fn regrouping_expires_without_triplets_and_never_survives_a_gap() {
        let mut meter = Meter::default();
        for n in 0..15 {
            meter.update(&snap(n, 0.), true, if n % 3 == 0 { 1. } else { 0.2 });
            if n % 3 == 1 {
                let mut secondary = snap(n, 0.5);
                secondary.bass = 0.12;
                meter.update(&secondary, true, 0.4);
            }
        }
        assert_eq!(meter.label, Some("6/8"));
        for n in 15..=17 {
            let mut s = snap(n, 0.);
            s.rhythm.as_mut().unwrap().bpm = 80.;
            let wave = meter.update(&s, true, 0.9);
            if n == 15 {
                assert!(wave > 0.);
            } else {
                assert_eq!(wave, 0.);
                assert_eq!(meter.label, None);
            }
        }
        meter.update(&snap(25, 0.), true, 1.);
        assert_eq!(meter.regrouped_at, None);
    }

    #[test]
    fn harmonic_boundary_strengthens_a_downbeat_only_once() {
        let mut meter = Meter::default();
        for n in 0..16 {
            let mut s = snap(n, 0.);
            s.spectrum[7] = 0.4;
            meter.update(&s, true, if n % 4 == 0 { 1. } else { 0.2 });
        }
        let mut changed = snap(16, 0.);
        changed.spectrum[13] = 0.4;
        assert_eq!(meter.update(&changed, true, 1.), 1.);
        assert_eq!(meter.update(&changed, true, 1.), 0.);
        assert_eq!(meter.last_phrase, Some(16));
    }

    #[test]
    fn uniform_beats_do_not_invent_bars() {
        let mut meter = Meter::default();
        for n in 0..64 {
            assert_eq!(meter.update(&snap(n, 0.), true, 0.9), 0.);
            assert_eq!(meter.label, None);
        }
    }
}

#[cfg(test)]
mod annotated {
    use super::*;
    use crate::sync::{SyncView, fresh_beat};
    use metil::cache::Track;

    fn load(path: &std::path::Path, rate: u32) -> Track {
        let audio = std::process::Command::new("ffmpeg")
            .args(["-v", "error", "-i"])
            .arg(path)
            .args(["-ar", &rate.to_string(), "-ac", "2", "-f", "f32le", "-"])
            .output()
            .unwrap();
        assert!(audio.status.success());
        let pcm: Vec<_> = audio
            .stdout
            .as_chunks::<4>()
            .0
            .iter()
            .copied()
            .map(f32::from_le_bytes)
            .collect();
        let mut track = Track::analyze(&pcm, rate, 2).unwrap();
        track.refine_context().unwrap();
        track
    }

    #[test]
    #[ignore = "local Careful Now and Chill Bill files and ffmpeg"]
    fn full_tracks_require_attacks() {
        for name in ["Careful Now.mp3", "Rob tone - Chill Bill.mp3"] {
            let track = load(&std::path::Path::new("../music").join(name), 48000);
            let timeline = Timeline::analyze(&track, 48000);
            let mut meter = Meter::default();
            let mut view = SyncView::default();
            let mut last = (0, 0);
            let mut waves = 0;
            let mut last_wave = None;
            let mut hints = 0;
            for pos in (0..track.frames()).step_by(800) {
                let s = track.at(pos).unwrap();
                let actual = fresh_beat(&s, 48000, last);
                last = (s.generation, s.beat_count);
                let hit = view.update(&s, 48000, pos, actual);
                let hint = timeline.at(s.beat_count);
                if actual && hint.is_some() {
                    hints += 1;
                }
                if meter.with_context(&s, hit, view.impact, hint) > 0. {
                    assert!(hit);
                    assert_ne!(last_wave, Some(s.beat_count));
                    last_wave = Some(s.beat_count);
                    waves += 1;
                }
            }
            assert!(waves > 0);
            println!("{name} hints={hints}, waves={waves}");
        }
    }

    #[test]
    #[ignore = "local annotated Maddix excerpt and ffmpeg"]
    fn compare_bars() {
        let annotations: serde_json::Value =
            serde_json::from_str(include_str!("../../tests/bars.json")).unwrap();
        let path = std::path::Path::new("../music").join(annotations["file"].as_str().unwrap());
        for rate in [44100, 48000] {
            let track = load(&path, rate);
            let timeline = Timeline::analyze(&track, rate);
            for fps in [30, 60, 120] {
                let mut meter = Meter::default();
                let mut view = SyncView::default();
                let mut last = (0, 0);
                let mut waves = Vec::new();
                let mut phrases = Vec::new();
                let mut recognized = 0;
                for pos in (0u64..)
                    .map(|i| i * rate as u64 / fps)
                    .take_while(|&pos| pos < track.frames().min(50 * rate as u64))
                {
                    let s = track.at(pos).unwrap();
                    let actual = fresh_beat(&s, rate, last);
                    last = (s.generation, s.beat_count);
                    let hit = view.update(&s, rate, pos, actual);
                    let prior = meter.last_phrase;
                    let wave = meter.with_context(&s, hit, view.impact, timeline.at(s.beat_count));
                    if actual && meter.label == Some("4/4") {
                        recognized += 1;
                    }
                    if wave > 0. {
                        assert!(hit);
                        waves.push(pos as f64 / rate as f64);
                        if meter.last_phrase != prior {
                            phrases.push(pos as f64 / rate as f64);
                        }
                    }
                }
                for (key, events) in [("bars_s", waves), ("phrases_s", phrases)] {
                    let reference = annotations[key].as_array().unwrap();
                    let mut ticks = reference.iter().map(|v| v.as_f64().unwrap()).peekable();
                    let mut matches = 0;
                    for &t in &events {
                        while ticks.next_if(|&b| b < t - 0.10).is_some() {}
                        if ticks.next_if(|&b| b <= t + 0.10).is_some() {
                            matches += 1;
                        } else {
                            println!("extra {t}");
                        }
                    }

                    let minimum = match (key, fps) {
                        ("bars_s", 60) => 20,
                        ("bars_s", _) => 18,
                        ("phrases_s", 60) => 4,
                        _ => 3,
                    };
                    assert!(matches >= minimum, "{rate} {fps} {key} matches={matches}");
                    assert_eq!(matches, events.len(), "{rate} {fps} {key}");
                    println!(
                        "{rate} {fps} {key} matches={matches}/{} events={} 4/4 beats={recognized}",
                        reference.len(),
                        events.len()
                    );
                }
            }
        }
    }
}

#[cfg(test)]
mod rendered;
