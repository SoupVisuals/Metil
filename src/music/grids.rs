//! Short-window alternatives to the long-term support counter.
use super::Tracker;

#[derive(Clone, Copy, Default)]
pub(super) struct Grid {
    period: f32,
    // Absolute phase is implicit: each candidate ends on the last onset.
    confidence: f32,
}

impl Tracker {
    // The silent timeout is 2.5 old beats. A slower clock may have
    // supplied only one off-grid attack before the timeout. Require the
    // pair of new intervals to start on the last supported old beat.
    pub(super) fn slower_after_timeout(&self, filtered: bool) -> Option<(f32, f32)> {
        let old = self.previous_period;
        if filtered || self.offline || old == 0. || self.len < 3 {
            return None;
        }
        let [last, anchor, before, ..] = self.ages;
        let period = anchor as f32 / 2.;
        let tolerance = self.rate * 0.014;
        ((1.25..1.8).contains(&(period / old))
            && period <= self.rate
            && (last as f32 - period).abs() <= tolerance
            && (anchor as f32 - self.since_match).abs() <= tolerance
            && (before as f32 - anchor as f32 - old).abs() <= tolerance)
            .then_some((period, 0.8))
    }

    pub(super) fn transition(&mut self) -> Option<(f32, f32)> {
        // A detector echo cannot validate the preceding attack.
        if self.len > 0 && self.ages[0] <= 4 {
            return None;
        }
        let previous = std::mem::take(&mut self.grids);
        if self.offline || self.tracked < 4 || self.len < 2 {
            return None;
        }
        let params = self.parameters();
        let tolerance = self.rate * params.tolerance;
        let mut ages = [0.; 5];
        let mut n = 1;
        for &age in &self.ages[..self.len] {
            let age = age as f32;
            if age - ages[n - 1] <= 4. {
                continue;
            }
            if age - ages[n - 1] < self.rate * 0.30 {
                break;
            }
            ages[n] = age;
            n += 1;
            if n == ages.len() {
                break;
            }
        }
        if n < 3 {
            return None;
        }
        let p = self.period;
        let phase = self.elapsed;
        let old_error = |age: f32| {
            let delta = age - phase;
            (delta - (delta / p).round() * p).abs()
        };
        let mut best = Grid::default();
        // Score two intervals first. On the next attack require the same
        // period AND phase over a longer window. No per-hop clock updates.
        // One missed attack produces a 2:1 pair. Keep the original
        // hypothesis alive without inventing a beat in the gap.
        let short = ages[1].min(ages[2] - ages[1]);
        let measured = if (ages[2] - 3. * short).abs() < tolerance {
            ages[2] / 3.
        } else {
            ages[2] / 2.
        };
        for (slot, period) in
            self.grids
                .iter_mut()
                .zip([p, p * 2., p * 0.5, p * 1.5, p * 2. / 3., measured])
        {
            if !(self.rate / 3.05..=self.rate * 1.01).contains(&period) {
                continue;
            }
            let ratio = period / p;
            let near = |k: f32| (ratio - k).abs() < 0.04;
            if near(1.) && (old_error(0.) - p * 0.5).abs() > tolerance {
                continue;
            }
            let alias = near(1.) || near(2.) || near(0.5) || near(1.5) || near(2. / 3.);
            let required = if alias { 4 } else { 3 };
            let mut score = 0.;
            let mut wins = 0;
            let mut skipped = 0;
            for (i, &age) in ages[..n].iter().enumerate().take(required + 1) {
                let mut residual = age - (i + skipped) as f32 * period;
                if !alias && skipped == 0 && (residual - period).abs() < tolerance {
                    skipped = 1;
                    residual -= period;
                    score -= 0.15;
                }
                let residual = residual.abs();
                if residual > tolerance {
                    break;
                }
                score += 1. - (residual / tolerance).powi(2);
                if old_error(age) > 2. * tolerance {
                    wins += 1;
                }
                if i < 2 {
                    continue;
                }
                let confidence = score / (i + 1) as f32;
                if confidence < params.switch {
                    break;
                }
                *slot = Grid { period, confidence };
                // At half tempo every attack fits the old grid, but all
                // intervening slots have gone unconfirmed.
                if i == required
                    && (wins >= 2 || near(2.))
                    && previous.iter().any(|g| {
                        g.confidence >= params.switch
                            && (g.period - period).abs() < tolerance
                            && ((g.period - ages[1]).abs() < tolerance
                                || (skipped == 1 && (2. * g.period - ages[1]).abs() < tolerance))
                    })
                    && confidence > best.confidence
                {
                    best = *slot;
                }
            }
        }
        (best.period > 0.).then_some((best.period, best.confidence))
    }
}

#[cfg(test)]
mod tests {
    use super::Tracker;

    #[test]
    fn recovery_requires_a_supported_anchor_and_two_equal_intervals() {
        let mut t = Tracker::new(48000);
        t.previous_period = 187.5;
        t.len = 3;
        t.since_match = 500.;
        t.ages[..3].copy_from_slice(&[250, 500, 688]);
        assert_eq!(t.slower_after_timeout(false), Some((250., 0.8)));
        assert!(t.slower_after_timeout(true).is_none());
        t.ages[0] = 235;
        assert!(t.slower_after_timeout(false).is_none());
        t.ages[0] = 250;
        t.since_match = 520.;
        assert!(t.slower_after_timeout(false).is_none());
    }

    #[test]
    fn one_missing_attack_preserves_a_challenger_but_two_do_not() {
        for (ages, accept) in [
            ([150, 450, 600], true),
            ([300, 450, 600], true),
            ([300, 450, 750], false),
            ([150, 470, 620], false),
        ] {
            let mut t = Tracker::new(48000);
            t.period = 188.;
            t.tracked = 8;
            t.len = 2;
            t.ages[..2].copy_from_slice(&[ages[1] - ages[0], ages[2] - ages[0]]);
            assert!(t.transition().is_none());
            t.len = 3;
            t.ages[..3].copy_from_slice(&ages);
            t.elapsed = (ages[2] % 188) as f32;
            assert_eq!(t.transition().is_some(), accept, "{ages:?}");
        }
    }

    #[test]
    fn alternatives_require_separate_attacks_and_consistent_phase() {
        for (old, new, offset) in [
            (140, 280, 0),
            (280, 140, 0),
            (150, 225, 0),
            (225, 150, 0),
            (180, 180, 90),
            (188, 150, 0),
        ] {
            let mut t = Tracker::new(48000);
            t.period = old as f32;
            t.tracked = 10;
            let mut switched = false;
            for i in 1..=4 {
                t.elapsed = ((i * new + offset) % old) as f32;
                t.len = i;
                for j in 0..i {
                    t.ages[j] = ((j + 1) * new) as u16;
                }
                if let Some((period, _)) = t.transition() {
                    assert!(i >= 3);
                    assert_eq!(period, new as f32);
                    switched = true;
                    break;
                }
            }
            assert!(switched, "{old} -> {new}");
            t.reset();
            assert!(t.grids.iter().all(|grid| grid.confidence == 0.));
        }
    }
}
