//! Propagate repeated accents back through the beats that confirmed them.
//! Precompute on the playback thread before opening the audio stream.

use metil::cache::Track;

#[derive(Clone, Copy, Debug)]
pub struct Hint {
    pub phase: usize,
    pub phrase: bool,
}

#[derive(Clone, Copy, Default)]
enum Evidence {
    #[default]
    Unknown,
    Agreed(Hint),
    Conflict,
}

#[derive(Default)]
pub struct Timeline(Vec<Evidence>);

impl Timeline {
    pub fn at(&self, beat: u64) -> Option<Hint> {
        match self.0.get(beat as usize)? {
            Evidence::Agreed(hint) => Some(*hint),
            _ => None,
        }
    }

    fn record(&mut self, first: u64, end: u64, span: u64) {
        self.0
            .resize(self.0.len().max(end as usize + 1), Evidence::Unknown);
        for beat in first..=end {
            let distance = beat - first;
            let phase = ((distance + 3) % 4) as usize;
            let phrase = distance.is_multiple_of(span);
            let slot = &mut self.0[beat as usize];
            *slot = match *slot {
                Evidence::Unknown => Evidence::Agreed(Hint { phase, phrase }),
                Evidence::Agreed(old) if old.phase == phase => Evidence::Agreed(Hint {
                    phrase: old.phrase || phrase,
                    ..old
                }),
                _ => Evidence::Conflict,
            };
        }
    }

    fn segment(&mut self, first: u64, levels: &[f32]) {
        // Require three isolated entries into a louder passage, each
        // stronger than the preceding bar. Don't infer meter from BPM.
        let entry = |i: usize| {
            i >= 4 && levels[i] > 0.12 && levels[i - 4..i].iter().all(|&v| levels[i] > v + 0.09)
        };
        for span in [16, 32] {
            for i in 2 * span + 4..levels.len() {
                if !entry(i) || !entry(i - span) || !entry(i - 2 * span) {
                    continue;
                }
                let origin = first + (i - 2 * span) as u64;
                let end = first + (i + span).min(levels.len() - 1) as u64;
                self.record(origin, end, span as u64);
            }
        }
    }

    pub fn analyze(track: &Track, rate: u32) -> Self {
        let mut out = Self::default();
        let mut levels = Vec::new();
        let mut first = 0;
        let mut previous = None;
        let mut last_count = 0;
        let mut period = None;
        let mut weak = 0;
        for pos in (0..track.frames()).step_by(metil::cache::HOP) {
            let Some(s) = track.at(pos) else { continue };
            if s.beat_count == last_count {
                continue;
            }
            last_count = s.beat_count;
            let Some(frame) = s.last_beat_frame else {
                continue;
            };
            // A short confidence dip is harmless if every measured interval
            // still fits the last reliable clock. Never bridge missing pulses.
            if let Some(r) = s.rhythm.filter(|r| r.bpm > 0. && r.confidence >= 0.5) {
                period = Some(rate as f32 * 60. / r.bpm);
                weak = 0;
            } else {
                weak += 1;
                if weak > 2 {
                    period = None;
                }
            }
            let Some(spacing) = period else {
                previous = None;
                continue;
            };
            if previous.is_none_or(|last| {
                (frame.saturating_sub(last) as f32 - spacing).abs() > spacing * 0.10
            }) || s.beat_count != first + levels.len() as u64
            {
                out.segment(first, &levels);
                levels.clear();
                first = s.beat_count;
            }
            previous = Some(frame);
            // Maxima are independent of the renderer and the FFT hop phase.
            let end = (pos + (spacing * 0.55).min(rate as f32 * 0.20) as u64).min(track.frames());
            let (mut bass, mut rms) = (0f32, 0f32);
            for t in (pos..end).step_by(metil::cache::HOP) {
                if let Some(sample) = track.at(t) {
                    bass = bass.max(sample.bass);
                    rms = rms.max(sample.rms);
                }
            }
            levels.push(bass + 0.4 * rms);
        }
        out.segment(first, &levels);
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::meter::Meter;
    use metil::{Rhythm, Snapshot};

    #[test]
    fn only_three_consistent_accents_can_extend_phase() {
        let mut levels = [0.2; 80];
        let mut timeline = Timeline::default();
        levels[7] = 0.55;
        levels[23] = 0.6;
        timeline.segment(1, &levels);
        assert!(timeline.at(8).is_none());
        levels[39] = 0.58;
        timeline.segment(1, &levels);
        assert!(timeline.at(7).is_none());
        assert!(timeline.at(8).unwrap().phrase);
        assert_eq!(timeline.at(12).unwrap().phase, 3);
        assert!(!timeline.at(12).unwrap().phrase);
        assert!(timeline.at(57).is_none());
        // Competing phases invalidate the overlap, independently of order.
        timeline.record(13, 60, 16);
        assert!(timeline.at(24).is_none());
        assert!(timeline.at(57).is_some());
    }

    #[test]
    fn local_hint_never_supplies_the_attack() {
        let mut meter = Meter::default();
        let mut s = Snapshot {
            beat_count: 8,
            rhythm: Some(Rhythm {
                phase: 0.,
                bpm: 120.,
                confidence: 1.,
            }),
            ..Default::default()
        };
        let hint = Some(Hint {
            phase: 3,
            phrase: true,
        });
        assert_eq!(meter.with_context(&s, false, 1., hint), 0.);
        assert!(meter.with_context(&s, true, 0.7, hint) > 0.);
        assert_eq!(meter.with_context(&s, true, 0.7, hint), 0.);
        s.beat_count += 4;
        s.rhythm.as_mut().unwrap().phase = 0.25;
        assert_eq!(meter.with_context(&s, true, 0.7, hint), 0.);
    }
}
