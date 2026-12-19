const BINS: usize = 512 / 2 + 1;
const HOP: f32 = 128.0;

/// Spectral flux sampled once per 128 audio frames.
pub(crate) struct Detector {
    previous: [f32; BINS],
    mean: f32,
    deviation: f32,
    smoothing: f32,
    hold_hops: u32,
    remaining: u32,
    rhythm_remaining: u32,
    pub(crate) high_flux: f32,
}

impl Detector {
    pub(crate) fn new(sample_rate: u32) -> Self {
        let hops_per_second = sample_rate as f32 / HOP;
        Self {
            previous: [0.0; BINS],
            mean: 0.0,
            deviation: 0.0,
            smoothing: 1.0 - (-1.0 / (0.15 * hops_per_second)).exp(),
            hold_hops: (0.040 * hops_per_second).ceil() as u32,
            remaining: 0,
            rhythm_remaining: 0,
            high_flux: 0.,
        }
    }

    pub(crate) fn reset(&mut self) {
        self.previous.fill(0.0);
        self.mean = 0.0;
        self.deviation = 0.0;
        self.remaining = 0;
        self.rhythm_remaining = 0;
        self.high_flux = 0.;
    }

    /// Returns the L2 norm of positive magnitude changes (excluding DC)
    /// and a one-hop trigger. Strength is unbounded and remains live during hold.
    #[cfg(test)]
    fn update(&mut self, magnitudes: &[f32]) -> (f32, bool) {
        let (strength, onset, _) = self.analyze(magnitudes, 1.);
        (strength, onset)
    }

    pub(crate) fn analyze(&mut self, magnitudes: &[f32], gain: f32) -> (f32, bool, bool) {
        debug_assert_eq!(magnitudes.len(), BINS);
        // Apply the same gain to both sides of each difference. Changing
        // sensitivity alone must never create a transient.
        let floor = 0.0026 / gain;
        let mut power = 0.0;
        let mut high = 0.;
        for (i, (prev, &current)) in self.previous.iter_mut().zip(magnitudes).enumerate().skip(1) {
            let rise = (current - *prev).max(0.0);
            // Relative changes across many high bins reveal short drum
            // transients even when the bass is compressed or sustained.
            if (16..180).contains(&i) && rise > 0. {
                high += ((current + floor) / (*prev + floor)).ln();
            }
            power += rise * rise;
            *prev = current;
        }
        let strength = power.sqrt();
        self.high_flux = high / 164.;
        // Compare against earlier hops only. Keep learning through the 40 ms
        // hold so a single attack's tail contributes to the next threshold.
        let threshold = self.mean + 3.0 * self.deviation;
        self.remaining = self.remaining.saturating_sub(1);
        let onset = self.remaining == 0 && strength > threshold.max(0.004);
        if onset {
            self.remaining = self.hold_hops;
        }
        self.rhythm_remaining = self.rhythm_remaining.saturating_sub(1);
        let rhythm = self.rhythm_remaining == 0 && strength > threshold.max(0.004 / gain);
        if rhythm {
            self.rhythm_remaining = self.hold_hops;
        }
        let delta = strength - self.mean;
        self.mean += self.smoothing * delta;
        self.deviation += self.smoothing * (delta.abs() - self.deviation);
        (strength, onset, rhythm)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ignores_silence_dc_and_falling_energy() {
        let mut detector = Detector::new(48_000);
        let mut frame = [0.0; BINS];
        assert_eq!(detector.update(&frame), (0.0, false));
        frame[0] = 1.0;
        assert_eq!(detector.update(&frame), (0.0, false));
        frame[10] = 0.5;
        assert_eq!(detector.update(&frame), (0.5, true));
        for _ in 0..50 {
            assert_eq!(detector.update(&frame), (0.0, false));
        }
        frame[10] = 0.0;
        assert_eq!(detector.update(&frame), (0.0, false));
    }

    #[test]
    fn separates_impulses_but_merges_nearby_peaks() {
        for rate in [44_100, 48_000] {
            let mut detector = Detector::new(rate);
            let peak = [1.0 / 128.0; BINS];
            assert!(detector.update(&peak).1);
            detector.update(&[0.0; BINS]);
            assert_eq!(detector.update(&peak), (0.125, false));
            for _ in 0..20 {
                detector.update(&[0.0; BINS]);
            }
            assert!(detector.update(&peak).1);
            detector.reset();
            assert!(detector.update(&peak).1);
        }
    }

    #[test]
    fn adapts_to_regular_fluctuations() {
        let mut detector = Detector::new(48_000);
        let mut tone = [0.0; BINS];
        tone[8] = 0.05;
        for _ in 0..100 {
            detector.update(&tone);
            detector.update(&[0.0; BINS]);
        }
        assert!(!detector.update(&tone).1);
        tone[8] = 0.5;
        assert!(detector.update(&tone).1);
    }
}
