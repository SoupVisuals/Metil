/// The first four 2048-point FFT bins cover the sub and low bass at
/// both supported rates. Use linear levels before the display log curve.
#[derive(Default)]
pub struct Bass {
    reference: f32,
    pub level: f32,
    pub attack: f32,
}

impl Bass {
    pub fn update(&mut self, spectrum: &[f32; 32], dt: f32) {
        let energy = spectrum[..4].iter().map(|v| v * v).sum::<f32>().sqrt();
        // Slow peak release adapts to playback volume. Keep a floor so
        // leakage in quiet introductions cannot drive a full-scale effect.
        self.reference = (self.reference * (-dt / 5.).exp()).max(energy).max(0.15);
        let target = ((energy - 0.009) / (self.reference - 0.009)).clamp(0., 1.);
        let rise = (target - self.level).max(0.);
        self.attack = (self.attack * (-dt / 0.095).exp()).max(rise);
        let tau = if target > self.level { 0.025 } else { 0.13 };
        self.level += (target - self.level) * (1. - (-dt / tau).exp());
    }
}

#[cfg(test)]
mod tests {
    use super::Bass;
    use metil::Analyzer;
    #[test]
    fn sustained_low_tone_has_one_attack_and_releases() {
        for rate in [44100, 48000] {
            let (mut analyzer, _) = Analyzer::new(rate, 1, 512).unwrap();
            let mut bass = Bass::default();
            let mut peak = 0f32;
            for i in 0..240 {
                let hz = if i < 80 { 440. } else { 40. };
                let pcm: [f32; 512] = std::array::from_fn(|k| {
                    if i >= 160 {
                        0.
                    } else {
                        0.4 * (std::f32::consts::TAU * hz * (i * 512 + k) as f32 / rate as f32)
                            .sin()
                    }
                });
                let s = analyzer.process(&pcm, (i * 512) as u64).unwrap();
                bass.update(&s.spectrum, 512. / rate as f32);
                if i == 79 {
                    assert!(bass.level < 0.02);
                }
                peak = peak.max(bass.attack);
                if i == 159 {
                    assert!(bass.level > 0.85 && bass.attack < 0.1 && peak > 0.5);
                }
            }
            assert!(bass.level < 0.01);
        }
    }

    #[test]
    #[ignore = "Requires ffmpeg and music/Rob tone - Chill Bill.mp3"]
    fn chill_bill() {
        let output = std::process::Command::new("ffmpeg")
            .args([
                "-v",
                "error",
                "-i",
                "../music/Rob tone - Chill Bill.mp3",
                "-t",
                "39",
                "-ar",
                "48000",
                "-ac",
                "2",
                "-f",
                "f32le",
                "-",
            ])
            .output()
            .unwrap();
        assert!(output.status.success());
        let pcm: Vec<_> = output
            .stdout
            .as_chunks::<4>()
            .0
            .iter()
            .map(|b| f32::from_le_bytes(*b))
            .collect();
        let track = metil::cache::Track::analyze(&pcm, 48000, 2).unwrap();
        let mut bass = Bass::default();
        let mut levels = Vec::new();
        for i in 0..39 * 60 {
            bass.update(&track.at(i * 800).unwrap().spectrum, 1. / 60.);
            levels.push(bass.level);
        }
        let first = levels.iter().position(|&v| v > 0.5).unwrap() as f32 / 60.;
        let at = |t: f32| levels[(t * 60.) as usize];
        println!(
            "onset {first:.3}s, sustain {:.3}, break {:.3}, next {:.3}",
            at(36.5),
            at(37.2),
            at(37.7)
        );
        assert!((35.7..36.).contains(&first));
        assert!(at(36.5) > 0.55 && at(37.2) < 0.2 && at(37.7) > 0.65);
    }
}

// Use the leading edge, never a decaying envelope, to trigger a flash.
#[derive(Default, Clone, Copy)]
pub struct Edge {
    pub rise: f32,
    pub threshold: f32,
    pub score: f32,
}

#[derive(Default)]
struct Transient {
    edge: Edge,
    last: f32,
    floor: f32,
}

impl Transient {
    fn sample(&mut self, value: f32, dt: f32, scale: f32) -> f32 {
        let rise = (value - self.last).max(0.);
        let threshold = (self.last * 0.35).max(2.5 * self.floor);
        self.last = value;
        self.floor += (rise - self.floor) * (1. - (-dt / 0.35).exp());
        let score = ((rise - threshold) / (scale + 3. * self.floor)).clamp(0., 1.);
        self.edge = Edge {
            rise,
            threshold,
            score,
        };
        score
    }
}

#[derive(Default)]
pub struct Percussion {
    pub scores: [f32; 4],
    previous: [f32; 32],
    pub burst: Edge,
    low: Transient,
    body: Transient,
    noise: Transient,
    treble: Transient,
    broadband: Transient,
}

impl Percussion {
    pub fn edges(&self) -> [Edge; 6] {
        [
            self.low.edge,
            self.body.edge,
            self.noise.edge,
            self.treble.edge,
            self.broadband.edge,
            self.burst,
        ]
    }

    // A clipped attack can lift many partials without increasing the loudest
    // bin. Cap each contribution so a pitched note cannot stand in for a drum.
    fn burst(&mut self, spectrum: &[f32; 32], burst_gate: Option<f32>) -> f32 {
        let change = |i: usize| ((spectrum[i] + 0.003) / (self.previous[i] + 0.003)).ln();
        let band = |range: std::ops::Range<usize>, floor: f32| {
            let n = range.len() as f32;
            let mut count = 0;
            let mut total = 0.;
            for i in range {
                let v = change(i);
                count += usize::from(v > 0.06);
                total += v.clamp(floor, 0.65);
            }
            if count >= 3 { total / n } else { 0. }
        };
        // Allow a changing bass note, but discount falling high partials
        // so that a spectral reshuffle alone is not a new attack.
        let body = band(5..16, 0.);
        let high = band(16..30, -0.3);
        let change = high.min(1.6 * body).max(0.);
        // With no compression the peak detectors keep their original dynamics.
        let gate = burst_gate.unwrap_or(f32::INFINITY);
        let score = ((change - gate) * 5.).clamp(0., 0.9).sqrt();
        self.burst = Edge {
            rise: change,
            threshold: gate,
            score,
        };
        self.previous = *spectrum;
        score
    }

    pub fn accent(&mut self, spectrum: &[f32; 32], dt: f32, burst_gate: Option<f32>) -> f32 {
        let peak = |bins: &[f32]| bins.iter().copied().fold(0., f32::max);
        let kick = self.low.sample(peak(&spectrum[1..4]), dt, 0.065);
        let body = self.body.sample(peak(&spectrum[5..12]), dt, 0.035);
        let noise = self.noise.sample(peak(&spectrum[17..25]), dt, 0.018);
        let hat = self.treble.sample(peak(&spectrum[26..]), dt, 0.02);
        // Very short clicks spread their energy across many quiet bins.
        // A sustained tone can cancel the transient in a few FFT bins.
        let mut bands = *spectrum;
        let wide = *bands[1..].select_nth_unstable_by(4, f32::total_cmp).1;
        let click = self.broadband.sample(wide, dt, 0.0012);
        let burst = self.burst(spectrum, burst_gate);
        let snare = (body * noise).sqrt();
        self.scores = [kick, 0.85 * snare, 0.25 * hat, (0.65 * click).max(burst)];
        self.scores.into_iter().fold(0., f32::max)
    }
}

#[test]
fn isolated_hat_does_not_mask_the_next_kick() {
    let mut p = Percussion::default();
    let mut bins = [0.; 32];
    bins[28] = 0.4;
    assert!(p.accent(&bins, 0.016, None) <= 0.25);
    bins[2] = 0.2;
    assert!(p.accent(&bins, 0.016, None) > 0.6);
    assert_eq!(p.accent(&bins, 0.016, None), 0.);
}

#[test]
fn snare_needs_both_body_and_noise() {
    let mut bins = [0.; 32];
    bins[8] = 0.25;
    assert_eq!(Percussion::default().accent(&bins, 0.016, None), 0.);
    bins[20] = 0.12;
    let snare = Percussion::default().accent(&bins, 0.016, None);
    assert!((0.7..=0.9).contains(&snare));
    bins[8] = 0.;
    assert_eq!(Percussion::default().accent(&bins, 0.016, None), 0.);
}

#[test]
fn masked_attack_requires_growth_across_both_ranges() {
    let mut p = Percussion::default();
    let mut bins = [0.02; 32];
    // Stable loud partials keep the peak and the fifth quietest bin fixed.
    for i in [2, 8, 18, 27] {
        bins[i] = 0.2;
    }
    p.accent(&bins, 0.014, Some(0.32));
    assert_eq!(p.accent(&bins, 0.014, Some(0.075)), 0.);
    bins[16..24].fill(0.033);
    bins[18] = 0.2;
    assert_eq!(p.accent(&bins, 0.014, Some(0.075)), 0.);
    bins[16..24].fill(0.02);
    bins[18] = 0.2;
    p.accent(&bins, 0.014, Some(0.32));
    for i in [6, 7, 9, 10, 11, 16, 17, 19, 20, 21, 22, 23] {
        bins[i] = 0.033;
    }
    assert!(p.accent(&bins, 0.014, Some(0.075)) > 0.6);
    assert_eq!(p.scores[3], p.burst.score);
    assert_eq!(p.accent(&bins, 0.014, Some(0.075)), 0.);
    assert_eq!(p.accent(&bins, 0.014, Some(0.32)), 0.);
}
