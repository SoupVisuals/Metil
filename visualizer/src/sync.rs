use gpui::{prelude::*, *};
use metil::Snapshot;
use std::{collections::VecDeque, path::Path};

#[derive(Default)]
pub struct SyncView {
    pub visible: bool,
    pub lead: u32,
    pub reference: Vec<f64>,
    frames: VecDeque<(f64, f32)>,
    beats: VecDeque<f64>,
    flashes: VecDeque<f64>,
    previous: Option<u64>,
    predicted: Option<u64>,
    last_flash: Option<u64>,
    now: f64,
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
            lead: 10,
            ..Default::default()
        }
    }
    pub fn reset(&mut self) {
        self.frames.clear();
        self.beats.clear();
        self.flashes.clear();
        self.previous = None;
        self.predicted = None;
        self.last_flash = None;
    }

    pub fn update(
        &mut self,
        s: &Snapshot,
        rate: u32,
        pos: u64,
        local: Option<bool>,
        actual: bool,
    ) -> bool {
        let hz = rate as f64;
        self.now = pos as f64 / hz;
        let mut fire = actual && self.predicted != Some(s.beat_count);
        if actual {
            self.beats.push_back(s.last_beat_frame.unwrap() as f64 / hz);
        }
        if self.predicted.is_some_and(|n| n <= s.beat_count) {
            self.predicted = None;
        }
        let forecast = local.unwrap_or_else(|| {
            s.rhythm.is_some_and(|r| {
                r.confidence >= 0.85
                    && r.bpm > 0.
                    && (1. - r.phase) * 60000. / r.bpm <= self.lead as f32
            })
        });
        if self.lead > 0
            && forecast
            && !actual
            && self.predicted.is_none()
            && self.previous.is_some_and(|prev| pos > prev)
            && self
                .last_flash
                .is_none_or(|t| pos.saturating_sub(t) > rate as u64 / 5)
        {
            self.predicted = Some(s.beat_count + 1);
            fire = true;
        }
        if !forecast
            && !actual
            && self
                .last_flash
                .is_some_and(|t| pos.saturating_sub(t) > rate as u64 / 8)
        {
            self.predicted = None;
        }
        self.previous = Some(pos);
        if fire {
            self.last_flash = Some(pos);
            self.flashes.push_back(self.now);
        }
        if self.visible {
            self.frames.push_back((self.now, s.rms));
        }
        while self.frames.front().is_some_and(|x| x.0 < self.now - 3.) || self.frames.len() > 1200 {
            self.frames.pop_front();
        }
        for q in [&mut self.beats, &mut self.flashes] {
            while q.front().is_some_and(|x| *x < self.now - 3.) {
                q.pop_front();
            }
        }
        fire
    }

    pub fn view(&self) -> impl IntoElement {
        let now = self.now;
        let start = self.reference.partition_point(|&t| t < now - 3.);
        let end = self.reference.partition_point(|&t| t <= now);
        let ticks = self.reference[start..end].to_vec();
        let frames = self.frames.clone();
        let beats = self.beats.clone();
        let flashes = self.flashes.clone();
        let delay = beats
            .back()
            .zip(flashes.back())
            .map(|(b, f)| (f - b) * 1000.)
            .filter(|d| d.abs() < 150.)
            .map_or("--".into(), |d| format!("{d:+.0} ms"));
        let label = if self.reference.is_empty() {
            "Ref --"
        } else {
            "Essentia"
        };
        div()
            .flex()
            .items_center()
            .gap_3()
            .flex_1()
            .child(
                div().flex().flex_col().children(
                    ["RMS", label, "Metil", "Flash"]
                        .into_iter()
                        .map(|s| div().h(px(21.)).child(s)),
                ),
            )
            .child(
                canvas(
                    |_, _, _| (),
                    move |bounds, (), window, _| {
                        let mut bar = |t: f64, row: f32, height: f32, tint: u32| {
                            let x = bounds.left()
                                + (bounds.size.width - px(2.)) * ((t - now + 3.) / 3.) as f32;
                            window.paint_quad(fill(
                                Bounds::new(
                                    point(x, bounds.top() + px(row * 21. + 18. - height)),
                                    size(px(2.), px(height)),
                                ),
                                rgb(tint),
                            ));
                        };
                        for &(t, v) in &frames {
                            bar(t, 0., (v * 32.).min(18.), 0x7691ad);
                        }
                        for &t in &ticks {
                            bar(t, 1., 15., 0xfdbc76);
                        }
                        for &t in &beats {
                            bar(t, 2., 15., 0x50efd2);
                        }
                        for &t in &flashes {
                            bar(t, 3., 15., 0xc69aff);
                        }
                    },
                )
                .flex_1()
                .h(px(84.)),
            )
            .child(div().flex().flex_col().child("Flash - beat").child(delay))
    }
}
#[cfg(test)]
mod tests {
    use super::{Snapshot, SyncView};
    use metil::Rhythm;
    #[test]
    fn forecast_and_confirmation_flash_once() {
        for local in [true, false] {
            let mut v = SyncView::new(vec![]);
            let mut s = Snapshot::default();
            assert!(!v.update(&s, 48000, 0, Some(false), false));
            s.rhythm = Some(Rhythm {
                confidence: 0.96,
                bpm: 120.,
                phase: 0.99,
            });
            assert!(v.update(&s, 48000, 23760, local.then_some(true), false));
            assert!(!v.update(&s, 48000, 23800, local.then_some(true), false));
            s.beat_count = 1;
            s.last_beat_frame = Some(24000);
            assert!(!v.update(&s, 48000, 24100, Some(false), true));
            assert_eq!(v.flashes.len(), 1);
            v.reset();
            assert!(v.update(&s, 48000, 24100, Some(false), true));
        }
    }

    #[test]
    fn uncertain_or_disabled_predictions_wait_for_actual_event() {
        let mut v = SyncView::new(vec![]);
        let mut s = Snapshot::default();
        s.rhythm = Some(Rhythm {
            confidence: 0.4,
            bpm: 120.,
            phase: 0.99,
        });
        for pos in [100, 200, 300] {
            assert!(!v.update(&s, 44100, pos, None, false));
        }
        v.lead = 0;
        assert!(!v.update(&s, 44100, 400, Some(true), false));
    }
}
