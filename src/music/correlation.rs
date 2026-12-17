//! Rolling autocorrelation of spectral flux. The detector already produces
//! one value per 128 frames. Pool four hops before updating the lag sums.
const SIZE: usize = 1024;
// 8 s plus two 60 BPM periods at 48 kHz fit in SIZE.
const LAGS: usize = 192;

pub(crate) struct Correlation {
    history: [f32; SIZE],
    products: [f64; LAGS],
    sum: f64,
    cursor: usize,
    filled: usize,
    pooled: f32,
    hops: u8,
    next: usize,
    previous: f32,
    repeats: u8,
    estimate: Option<Estimate>,
}

impl Default for Correlation {
    fn default() -> Self {
        Self {
            history: [0.; SIZE],
            products: [0.; LAGS],
            sum: 0.,
            cursor: 0,
            filled: 0,
            pooled: 0.,
            hops: 0,
            next: 0,
            previous: 0.,
            repeats: 0,
            estimate: None,
        }
    }
}

#[derive(Clone, Copy)]
pub(super) struct Estimate {
    pub period: f32,
    pub strength: f32,
    pub current: f32,
}

impl Correlation {
    pub(super) fn update(&mut self, flux: f32, rate: f32, period: f32) -> Option<Estimate> {
        self.pooled = self.pooled.max(flux);
        self.hops += 1;
        if self.hops < 4 {
            return self.estimate;
        }
        self.hops = 0;
        let value = std::mem::take(&mut self.pooled).min(1.).sqrt();
        let hz = rate * 0.25;
        let window = (hz * 8.).round() as usize;
        let head = self.cursor;
        self.history[head] = value;
        let at = |age: usize| self.history[head.wrapping_sub(age) & (SIZE - 1)] as f64;
        let old = at(window);
        self.sum += at(0) - old;
        // Each lag only gains the newest product and loses the oldest.
        for (lag, sum) in self.products.iter_mut().enumerate() {
            *sum += at(0) * at(lag) - old * at(window + lag);
        }
        self.cursor = (head + 1) & (SIZE - 1);
        self.filled = (self.filled + 1).min(window);
        if self.filled < window || self.next > 0 {
            self.next = self.next.saturating_sub(1);
            return self.estimate;
        }
        self.estimate = None;
        self.next = (hz * 0.25).round() as usize - 1;
        let n = window as f64;
        let variance = self.products[0] - self.sum * self.sum / n;
        if variance < n * 1e-6 {
            self.repeats = 0;
            return self.estimate;
        }
        // Reconstruct the mean and variance of each shifted window.
        let mut ac = [0f32; LAGS];
        let mut sum = self.sum;
        let mut power = self.products[0];
        for (lag, value) in ac.iter_mut().enumerate().skip(1) {
            let a = at(lag - 1);
            let b = at(window + lag - 1);
            sum += b - a;
            power += b * b - a * a;
            let v = power - sum * sum / n;
            if v > n * 1e-6 {
                *value = ((self.products[lag] - self.sum * sum / n) / (variance * v).sqrt()) as f32;
            }
        }
        let score =
            |k: usize| ac[k] + 0.5 * ac[2 * k - 1..=2 * k + 1].iter().copied().fold(0., f32::max);
        let first = (hz * 60. / 184.).round() as usize;
        let last = hz.round() as usize;
        let mut best = first;
        let mut current = 0f32;
        for k in first..=last {
            if score(k) > score(best) {
                best = k;
            }
            if (k as f32 * 4. - period).abs() < period * 0.04 {
                current = current.max(score(k));
            }
        }
        // Sub-bin interpolation avoids integer-lag tempo quantization.
        let (a, b, c) = (ac[best - 1], ac[best], ac[best + 1]);
        if b < 0.20 || b < a || b <= c {
            self.repeats = 0;
            return self.estimate;
        }
        let p = 4. * (best as f32 + 0.5 * (c - a) / (2. * b - a - c));
        if (p - self.previous).abs() > 0.025 * p {
            self.repeats = 0;
        }
        self.previous = p;
        self.repeats = self.repeats.saturating_add(1);
        self.estimate = (self.repeats >= 4).then_some(Estimate {
            period: p,
            strength: score(best),
            current,
        });
        self.estimate
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn finds_a_pulse_at_both_sample_rates_and_forgets_it_in_silence() {
        for hz in [44100, 48000] {
            let rate = hz as f32 / 128.;
            for bpm in [80., 110., 137., 165.] {
                let mut ac = Correlation::default();
                let mut last = None;
                let period = rate * 60. / bpm;
                for i in 0..(rate * 15.) as usize {
                    let phase = i as f32 / period;
                    let distance = (phase - phase.round()).abs() * period;
                    let flux = (1. - distance / 6.).max(0.);
                    if let Some(e) = ac.update(flux, rate, 0.) {
                        assert!(i as f32 >= rate * 8.);
                        last = Some(e.period);
                    }
                }
                let actual = 60. * rate / last.expect("no stable estimate");
                assert!((actual - bpm).abs() < 2., "{hz} {bpm} -> {actual}");
                for i in 0..(rate * 12.) as usize {
                    let e = ac.update(0., rate, period);
                    if i as f32 > rate * 9. {
                        assert!(e.is_none());
                    }
                }
            }
        }
    }

    #[test]
    fn sliding_products_match_direct_sums_after_wraparound() {
        let mut ac = Correlation::default();
        let mut values = Vec::new();
        for i in 0..3100 {
            let x = ((i * 37 % 101) as f32) / 100.;
            values.push(x.sqrt() as f64);
            for _ in 0..4 {
                ac.update(x, 375., 0.);
            }
        }
        for lag in 0..LAGS {
            let expected: f64 = (values.len() - 750..values.len())
                .map(|i| values[i] * values[i - lag])
                .sum();
            assert!((ac.products[lag] - expected).abs() < 1e-8);
        }
    }

    #[test]
    fn only_a_weak_grid_can_move_to_a_corroborated_pulse() {
        use super::super::{Percussion, Tracker};
        for hz in [44100, 48000] {
            let rate = hz as f32 / 128.;
            let old = rate * 0.5;
            let target = rate * 60. / 137.;
            let mut ac = Correlation::default();
            let mut tracker = Tracker::new(hz);
            tracker.period = old;
            for i in 0..(rate * 12.) as usize {
                let phase = i as f32 / target;
                tracker.observe_flux(
                    &mut ac,
                    (1. - (phase - phase.round()).abs() * target / 6.).max(0.),
                );
            }
            let p = tracker.proposal.unwrap();
            assert!((60. * rate / p - 137.).abs() < 2.);
            assert!(tracker.correlated_period().is_none());
            tracker.len = 6;
            for i in 0..6 {
                tracker.ages[i] = ((i + 1) as f32 * target).round() as u16 - 1;
            }
            tracker.tracked = 16;
            tracker.confirmed = 0xffff;
            tracker.since_match = old * 1.7;
            tracker.elapsed = old * 0.7;
            let input = Percussion::default();
            tracker.advance(true, &input, 0.3, false);
            assert_eq!(tracker.period, old);
            tracker.confirmed = 0;
            tracker.advance(true, &input, 0.3, false);
            assert_eq!(tracker.period, p);
            tracker.reset();
            assert_eq!(tracker.proposal, None);
        }
    }
    #[test]
    fn recovering_a_sparse_grid_requires_the_previous_tempo() {
        use super::super::{Percussion, Tracker};
        for previous in [0., 130., 188.] {
            let mut tracker = Tracker::new(48000);
            tracker.proposal = Some(188.);
            tracker.previous_period = previous;
            tracker.len = 4;
            tracker.ages[..4].copy_from_slice(&[187, 563, 939, 1127]);
            assert!(tracker.candidate().is_none());
            let (rhythm, beat) = tracker.advance(true, &Percussion::default(), 0.4, false);
            assert_eq!(rhythm.is_some(), previous == 188.);
            assert_eq!(beat, previous == 188.);
        }
    }
}
