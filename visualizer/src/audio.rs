use crate::{capture::Capture, monitor::Monitor};
use anyhow::Result;
use metil::{Analyzer, Onset, Reader, Snapshot};
use std::time::Instant;
use std::{f32::consts::TAU, sync::atomic::Ordering};
pub struct Source {
    reader: Option<Reader>,
    input: Input,
    pub rate: u32,
}

enum Input {
    Local(crate::player::Player),
    System(Capture),
    Demo { audio: Box<Analyzer>, first: u64 },
}

impl Source {
    pub fn local(player: crate::player::Player) -> Self {
        Self {
            rate: player.rate,
            input: Input::Local(player),
            reader: None,
        }
    }
    pub fn player(&mut self) -> Option<&mut crate::player::Player> {
        match &mut self.input {
            Input::Local(player) => Some(player),
            _ => None,
        }
    }
    pub fn system() -> Result<Self> {
        let capture = Capture::open()?;
        Ok(Self {
            reader: None,
            rate: capture.rate,
            input: Input::System(capture),
        })
    }
    pub fn emotion(&self) -> Option<crate::mood::Emotion> {
        match &self.input {
            Input::Local(p) => p.emotion,
            Input::System(c) => c.emotion,
            Input::Demo { .. } => None,
        }
    }
    pub fn buildup(&self) -> f32 {
        match &self.input {
            Input::Local(p) => p.buildup,
            Input::System(c) => c.buildup,
            _ => 0.,
        }
    }
    pub fn cached(&self) -> bool {
        matches!(&self.input,Input::System(c) if c.cached)
    }
    pub fn demo() -> Self {
        let (audio, reader) = Analyzer::new(48000, 1, 512).unwrap();
        Self {
            reader: Some(reader),
            input: Input::Demo {
                audio: Box::new(audio),
                first: 0,
            },
            rate: 48000,
        }
    }

    pub fn is_demo(&self) -> bool {
        matches!(self.input, Input::Demo { .. })
    }
    pub fn failed(&self) -> bool {
        if let Input::Local(player) = &self.input {
            return player.failed();
        }
        matches!(&self.input,Input::System(c) if c.failed.load(Ordering::Relaxed))
    }

    pub fn sample(&mut self, dt: f32, monitor: &mut Monitor) -> Snapshot {
        if let Input::Local(player) = &mut self.input {
            let start = Instant::now();
            let s = player.sample();
            if s.end_frame.is_some() {
                monitor.record(start.elapsed().as_secs_f32() * 1e6);
            }
            return s;
        }
        if let Input::System(c) = &mut self.input {
            while let Ok(us) = c.timings.pop() {
                monitor.record(us);
            }
            return c.sample();
        }
        if let Input::Demo { audio, first } = &mut self.input {
            let mut remaining = (dt * 48000.).round() as usize;
            while remaining > 0 {
                let mut pcm = [0.; 512];
                let n = remaining.min(512);
                for (i, x) in pcm[..n].iter_mut().enumerate() {
                    let index = *first + i as u64;
                    let k = index % 192000;
                    // Alternate the timbre every eight beats, keeping the same kick grid.
                    let bright = index / 192000 % 2 == 1;
                    let t = k as f32 / 48000.;
                    let beat = t % 0.5;
                    let note =
                        [220., 330., 440., 660., 294., 392., 523., 784.][(k / 12000 % 8) as usize];
                    let note = if bright { note * 3. } else { note };
                    let noise = (k as u32).wrapping_mul(0x45d9f3b).rotate_left(13) as i32 as f32
                        / i32::MAX as f32;
                    *x = 0.53
                        * (-9. * beat).exp()
                        * (TAU * (58. * beat - 1.8 * (-32. * beat).exp())).sin()
                        + 0.23
                            * (-7. * (t % 0.25)).exp()
                            * ((TAU * note * t).sin() + 0.35 * (TAU * 3. * note * t).sin())
                        + (if bright { 0.22 } else { 0.06 }) * noise * (-60. * (t % 0.125)).exp();
                    if !bright {
                        *x *= 0.65;
                    }
                }
                let start = Instant::now();
                audio.process(&pcm[..n], *first).unwrap();
                monitor.record(start.elapsed().as_secs_f32() * 1e6);
                *first += n as u64;
                remaining -= n;
            }
        }
        let mut events = [Onset::default(); 32];
        let (frame, _) = self.reader.as_mut().unwrap().read(&mut events);
        frame
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn demo_tracks_kicks_instead_of_subdivisions() {
        let mut source = Source::demo();
        let mut monitor = Monitor::new();
        for i in 0..480 {
            let snapshot = source.sample(1. / 60., &mut monitor);
            if i == 239 || i == 479 {
                let mood = snapshot.mood.unwrap();
                assert_eq!(mood.brightness >= 0.48, i == 479, "{mood:?}");
                assert_eq!(mood.intensity >= 0.54, i == 479, "{mood:?}");
            }
            if i >= 240 {
                assert!(
                    (snapshot.rhythm.unwrap().bpm - 120.).abs() < 2.,
                    "{i} {:?}",
                    snapshot.rhythm
                );
            }
        }
    }
}
