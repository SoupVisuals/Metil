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

// Independent envelopes keep a bright subdivision from resetting a kick.
// These are band-based proxies, not source separation.
#[derive(Default)]
struct Transient {
    last: f32,
    floor: f32,
    peak: f32,
}

impl Transient {
    fn sample(&mut self, value: f32, dt: f32, release: f32) -> f32 {
        let rise = (value - self.last).max(0.);
        self.last = value;
        self.floor += (rise - self.floor) * (1. - (-dt / 0.35).exp());
        let strength = ((rise - 2. * self.floor) / (0.015 + 4. * self.floor)).clamp(0., 1.);
        self.peak = strength.max(self.peak * (-dt / release).exp());
        self.peak
    }
}

#[derive(Default)]
pub struct Percussion {
    low: Transient,
    body: Transient,
    noise: Transient,
    treble: Transient,
}

impl Percussion {
    pub fn accent(&mut self, spectrum: &[f32; 32], dt: f32) -> f32 {
        let peak = |bins: &[f32]| bins.iter().copied().fold(0., f32::max);
        let kick = self.low.sample(peak(&spectrum[1..4]), dt, 0.09);
        let body = self.body.sample(peak(&spectrum[5..12]), dt, 0.06);
        let noise = self.noise.sample(peak(&spectrum[17..25]), dt, 0.05);
        let hat = self.treble.sample(peak(&spectrum[26..]), dt, 0.035);
        let snare = (body * noise).sqrt();
        (0.65 * kick + 0.45 * snare + 0.08 * hat).min(1.)
    }
}

#[test]
fn isolated_hat_does_not_mask_the_next_kick() {
    let mut p = Percussion::default();
    let mut bins = [0.; 32];
    bins[28] = 0.4;
    assert!(p.accent(&bins, 0.016) < 0.1);
    bins[2] = 0.2;
    assert!(p.accent(&bins, 0.016) > 0.6);
    for _ in 0..60 {
        p.accent(&bins, 0.016);
    }
    assert!(p.accent(&bins, 0.016) < 0.01);
}
