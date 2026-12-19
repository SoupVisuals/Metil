use crate::{Mood, Rhythm};
mod correlation;
mod grids;
pub(crate) use correlation::Correlation;

// Follow loud 128-frame RMS peaks rather than lifting every gap between notes.
// This gain belongs only to the rhythm estimators, never the playback signal.
#[derive(Default)]
pub(crate) struct RhythmGain {
    envelope: f32,
    peak: f32,
    quiet: f32,
    boost: f32,
}

impl RhythmGain {
    pub fn update(&mut self, rms: f32, peak: f32, dt: f32) -> f32 {
        self.envelope = rms.max(self.envelope * (1. - dt / 6.));
        self.peak = peak.max(self.peak * (1. - dt / 6.));
        // Keep short rests intact, but release boost over sustained room noise.
        const FLOOR: f32 = 0.0015;
        self.quiet = if rms < FLOOR { self.quiet + dt } else { 0. };
        let target = if self.envelope < FLOOR || self.quiet > 0.25 {
            1.
        } else {
            // Leave strong percussion and full-level music alone. Fade out
            // compensation across the 0.15..0.20 RMS range.
            let headroom = (1. / self.peak).max(1.);
            let mix = ((0.20 - self.envelope) / 0.05).clamp(0., 1.);
            1. + mix * ((0.42 / self.envelope).clamp(1., 48.).min(headroom) - 1.)
        };
        let tau = if target > 1. + self.boost {
            0.075
        } else {
            0.020
        };
        self.boost += (target - 1. - self.boost) * (dt / tau);
        1. + self.boost
    }
}

#[test]
fn gain_respects_noise_floor_pauses_and_full_scale() {
    let mut gain = RhythmGain::default();
    let dt = 128. / 48000.;
    for _ in 0..500 {
        assert_eq!(gain.update(0.0008, 0.002, dt), 1.);
    }
    for _ in 0..500 {
        assert!((1.0..=48.).contains(&gain.update(0.005, 0.015, dt)));
    }
    assert!(gain.update(0.005, 0.015, dt) > 40.);
    for _ in 0..300 {
        gain.update(0.0008, 0.002, dt);
    }
    assert!(gain.update(0., 0., dt) < 1.001);
    for _ in 0..500 {
        assert!(gain.update(0.3, 1., dt) < 1.001);
    }
}

/// Independent percussion input. A vocal onset must not consume the cooldown
/// of a quieter kick arriving a few milliseconds later.
#[derive(Default)]
pub(crate) struct Percussion {
    last_low: f32,
    floor: f32,
    hold: u32,
    high_mean: f32,
    attack: f32,
    high_hold: u32,
    history: [f32; 2],
    since_attack: f32,
    cluster: u16,
    overtones: f32,
    pluck: bool,
    onset: bool,
}

// Strong low-pass filtering removes the usual hi-hat and snare cues.
// Look for simultaneous rises across the remaining midrange. A single
// sinusoid and its Hann side lobes must not become a drum hit.
#[derive(Default)]
pub(crate) struct FilteredAttacks {
    previous: [f32; 32],
    cooldown: f32,
    texture: f32,
    recent: f32,
    running: bool,
    hold: u32,
}

impl FilteredAttacks {
    // The reserve grid never contributes candidates to the primary tracker.
    pub fn advance(
        &mut self,
        tracker: &mut Tracker,
        long: Option<&[f32]>,
        percussion: &Percussion,
        level: f32,
        dt: f32,
        primary: (Option<Rhythm>, bool),
    ) -> (Option<Rhythm>, bool) {
        let hit = long.is_some_and(|bins| self.update(bins, dt));
        if primary.0.is_some() || self.cooldown > 0. {
            if self.running {
                tracker.reset();
                self.running = false;
            }
            return primary;
        }
        self.running |= hit;
        if !self.running {
            return primary;
        }
        tracker.advance(hit, percussion, level, self.recent > 0.)
    }

    fn update(&mut self, bins: &[f32], dt: f32) -> bool {
        self.hold = self.hold.saturating_sub(1);
        self.recent = (self.recent - dt).max(0.);
        self.cooldown = (self.cooldown - dt).max(0.);
        if bins[160..400].iter().any(|&x| x >= 0.0005) {
            // A short breakdown in full-band music is not a new source.
            // A filtered track from a fresh reset can still start immediately.
            self.cooldown = 4.;
            self.recent = 0.;
        }
        // A pitched voice can spread into several bins during vibrato.
        // Require some residual noise above its lower harmonics as well.
        let upper = (2000. * 4. * dt).round() as usize;
        self.texture = (self.texture - dt).max(0.);
        if self.cooldown == 0.
            && bins[upper..upper + 32]
                .iter()
                .filter(|&&v| v > 0.0002)
                .nth(3)
                .is_some()
        {
            self.texture = 0.4;
        }
        // The 2048-point window spans four long hops.
        let start = (700. * 4. * dt).round() as usize;
        let band = &bins[start..start + 32];
        let mut sum = 0.;
        let mut power = 0.;
        if self.cooldown == 0. && self.hold == 0 && self.texture > 0. {
            for (&x, &prev) in band.iter().zip(&self.previous) {
                let rise = (x - prev).max(0.);
                sum += rise;
                power += rise * rise;
            }
        }
        self.previous.copy_from_slice(band);
        if power > 0.008 * 0.008 && sum * sum > 6.25 * power {
            self.recent = 0.7;
            self.hold = (0.14 / dt).ceil() as u32;
            return true;
        }
        false
    }
}

impl Percussion {
    fn onset_recent(&self) -> bool {
        self.since_attack < 0.65 && self.overtones > 0.009 && self.high_mean > 0.002
    }

    pub fn advance(
        &mut self,
        short: &[f32],
        long: Option<&[f32]>,
        onset: bool,
        high: f32,
        params: Tuning,
        dt: f32,
    ) -> bool {
        // A plucked note often produces a group of flux peaks as its harmonics
        // develop. Only the leading edge counts, and only after a similar group.
        self.since_attack += dt;
        self.overtones *= 1. - dt / 0.8;
        self.overtones = self.overtones.max(short[24..96].iter().sum::<f32>());
        self.onset = onset && self.overtones > 0.009 && short[1..48].iter().any(|&x| x > 0.006);
        self.pluck = false;
        if onset {
            if self.since_attack > 0.15 {
                self.pluck = self.cluster >= 2 && self.since_attack < 1.4 && self.onset;
                self.cluster = 0;
            }
            self.cluster = self.cluster.saturating_add(1);
            self.since_attack = 0.;
        }
        let attack = (self.history[0] + 2. * self.history[1] + high) * 0.25;
        self.attack = attack;
        self.history = [self.history[1], high];
        self.high_hold = self.high_hold.saturating_sub(1);
        let treble =
            self.high_hold == 0 && attack > (1.48 * self.high_mean + 0.008).max(params.treble);
        if treble {
            self.high_hold = (0.037 / dt).ceil() as u32;
        }
        self.high_mean += (high - self.high_mean) * (dt / 0.18);
        self.hold = self.hold.saturating_sub(1);
        // The long FFT resolves the kick fundamental. Compare the 43–94 Hz
        // bins with nearby harmonics to reject leakage from pitched voices.
        let mut kick = false;
        if let Some(bins) = long {
            let peak = |xs: &[f32]| xs.iter().copied().fold(0_f32, f32::max);
            let low = peak(&bins[2..=3]).max(params.low_weight * bins[4]);
            let mid = peak(&bins[5..=16]);
            let rise = (low - self.last_low).max(0.);
            kick = rise > (self.floor * params.kick_ratio).max(0.003)
                && low > mid * 0.38
                && low > self.last_low * 1.3;
            self.floor += (rise - self.floor) * (dt * 4. / 0.18);
            self.last_low = low;
        }
        if self.hold > 0 {
            return treble;
        }
        // Short broadband clicks have a low spectral crest factor, unlike
        // a harmonic stack. Require simultaneous low and high frequencies.
        let click = if onset && short[1] > 0.0002 {
            let mut sum = 0.;
            let mut peak = 0_f32;
            for &bin in &short[1..=128] {
                sum += bin;
                peak = peak.max(bin);
            }
            let mean = sum / 128.;
            mean > 0.0002 && peak < mean * 4. && short[1] > mean * 0.7
        } else {
            false
        };
        if kick || click || treble {
            self.hold = (0.11 / dt).ceil() as u32;
            true
        } else {
            false
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct Tuning {
    pub treble: f32,
    pub kick_ratio: f32,
    pub low_weight: f32,
    pub phase_gain: f32,
    pub tempo_gain: f32,
    pub coast: f32,
    pub tolerance: f32,
    pub switch: f32,
}

impl Default for Tuning {
    fn default() -> Self {
        Self {
            treble: 0.088,
            kick_ratio: 3.5,
            low_weight: 0.55,
            phase_gain: 0.23,
            tempo_gain: 0.015,
            coast: 2.5,
            tolerance: 0.018,
            switch: 0.88,
        }
    }
}

#[derive(Default)]
pub(crate) struct Tracker {
    #[cfg(feature = "tuning")]
    pub(crate) tuning: Tuning,
    rate: f32,
    proposal: Option<f32>,
    // Ages in FFT hops keep the clock precise even for long streams.
    ages: [u16; 32],
    accents: [f32; 32],
    len: usize,
    period: f32,
    elapsed: f32,
    confidence: f32,
    since_match: f32,
    previous_period: f32,
    confirmed: u32,
    grids: [grids::Grid; 6],
    challenger: f32,
    challenge_age: f32,
    tracked: u8,
    alignment: Accents,
    pub offline: bool,
}

enum Roll {
    Undetermined,
    Waiting,
    Downbeat(f32),
}

impl Tracker {
    pub(crate) fn parameters(&self) -> Tuning {
        #[cfg(feature = "tuning")]
        {
            self.tuning
        }
        #[cfg(not(feature = "tuning"))]
        {
            Tuning::default()
        }
    }

    pub fn new(rate: u32) -> Self {
        Self {
            rate: rate as f32 / 128.,
            ..Self::default()
        }
    }

    pub fn reset(&mut self) {
        *self = Self {
            offline: self.offline,
            #[cfg(feature = "tuning")]
            tuning: self.tuning,
            rate: self.rate,
            ..Self::default()
        };
    }

    pub fn observe_flux(&mut self, ac: &mut Correlation, flux: f32) {
        if self.offline {
            return;
        }
        self.proposal = ac
            .update(flux, self.rate, self.period)
            .filter(|e| e.strength > 0.42 && e.current < e.strength * 0.55)
            .map(|e| e.period);
    }

    // Only propose a switch at an attack. Existing grouping logic handles
    // 3:2 and 2:1 aliases, which can be strong peaks even at the right tempo.
    fn correlated_period(&self) -> Option<f32> {
        let p = self.proposal?;
        if self.period == 0. {
            // Only recover a previously established clock across a short gap.
            if (p - self.previous_period).abs() > 0.04 * p {
                return None;
            }
        } else {
            let ratio = p / self.period;
            if (ratio - 1.).abs() <= 0.12
                || [1.5, 2.].iter().any(|&k| (ratio - k).abs() <= 0.04 * k)
            {
                return None;
            }
        }
        let hits = (1..=6)
            .filter(|&k| {
                self.ages[..self.len]
                    .iter()
                    .any(|&age| (age as f32 - k as f32 * p).abs() < self.rate * 0.032)
            })
            .count();
        (hits >= 4).then_some(p)
    }

    fn support(&self) -> u32 {
        ((self.confirmed >> 1) & 0xffff).count_ones()
    }

    // A regular roll can support several grids. Use repeated accents
    // to locate the downbeats before scoring every subdivision as a beat.
    fn roll(&self) -> Roll {
        if self.len < 6 {
            return Roll::Undetermined;
        }
        // Merge neighboring click and treble detections just for the roll.
        let mut ages = [0u16; 24];
        let mut accents = [0f32; 24];
        let mut run = 0;
        let mut peak = 0_f32;
        let mut last = 0;
        for i in 0..self.len {
            let age = self.ages[i];
            if age - last <= 4 {
                continue;
            }
            if run > 0 && ((age - last) as f32 - last as f32 / run as f32).abs() > self.rate * 0.010
            {
                break;
            }
            ages[run] = age;
            accents[run] = self.accents[i];
            peak = peak.max(accents[run]);
            last = age;
            run += 1;
            if run == ages.len() {
                break;
            }
        }
        let spacing = last as f32 / run.max(1) as f32;
        if spacing > self.rate * 0.28 || run < 6 || peak < 0.08 {
            return Roll::Undetermined;
        }
        let strong = |i: usize| accents[i] >= peak * 0.78;
        if !(0..run).any(|i| accents[i] < peak * 0.70) {
            return Roll::Undetermined;
        }
        for n in 2..=8 {
            if run < 3 * n {
                break;
            }
            let period = ages[3 * n - 1] as f32 / 3.;
            if !(self.rate / 3.05..=self.rate * 1.01).contains(&period) {
                continue;
            }
            let phase = (0..n).find(|&i| strong(i) && strong(i + n) && strong(i + 2 * n));
            if let Some(p) = phase
                && (0..3 * n).all(|i| strong(i) == (i % n == p))
            {
                return if p == n - 1 {
                    Roll::Downbeat(period)
                } else {
                    Roll::Waiting
                };
            }
        }
        // Wait only if accents already form a plausible repeating pattern.
        // Uneven loudness on an ordinary offbeat must not delay acquisition.
        let quietest = accents[..run].iter().copied().fold(peak, f32::min);
        let phase = (0..run).find(|&i| strong(i)).unwrap();
        if (0..run).any(|i| !strong(i) && accents[i] > (peak * 0.70).min(quietest * 1.35)) {
            return Roll::Undetermined;
        }
        if (3..=8).any(|n| {
            run < 3 * n
                && phase < n
                && spacing * n as f32 <= self.rate * 1.01
                && (0..run).all(|i| strong(i) == (i % n == phase))
        }) {
            Roll::Waiting
        } else {
            Roll::Undetermined
        }
    }

    // Score a grid by its occupied slots, favouring repeated evidence
    // across a longer span over a short coincidence of three attacks.
    fn candidate(&self) -> Option<(f32, f32)> {
        match self.roll() {
            Roll::Downbeat(period) => return Some((period, 0.85)),
            Roll::Waiting => return None,
            Roll::Undetermined => {}
        }
        let mut best = None;
        let mut score = 0.;
        for &age in &self.ages[..self.len] {
            for divisor in 3..=8 {
                let period = age as f32 / divisor as f32;
                if !(self.rate / 3.05..=self.rate * 1.01).contains(&period) {
                    continue;
                }
                let mut hits = [0.0_f32; 8];
                for &past in &self.ages[..self.len] {
                    let step = (past as f32 / period).round() as usize;
                    if step > 8 {
                        break;
                    }
                    if step > 0 {
                        let error =
                            (past as f32 - period * step as f32).abs() / (self.rate * 0.028);
                        hits[step - 1] = hits[step - 1].max(1. - error * error);
                    }
                }
                let count = hits.iter().filter(|&&h| h > 0.5).count();
                let quality = hits.iter().sum::<f32>() / 8.;
                if count < 3 || hits[..4].iter().sum::<f32>() < 2.55 {
                    continue;
                }
                let bpm = 60. * self.rate / period;
                // Dense subdivisions can support several tempos. Prefer the
                // grid with binary subdivisions over every third/fifth hit.
                let mut off_grid = 0;
                let mut half = 0;
                let mut thirds = 0;
                for &past in &self.ages[..self.len] {
                    let steps = past as f32 / period;
                    if steps > 4.1 {
                        break;
                    }
                    let offset = (steps - steps.round()).abs();
                    if (offset - 1. / 3.).abs() < 0.055 {
                        thirds += 1;
                    }
                    if (offset - 0.5).abs() < 0.04 {
                        half += 1;
                    }
                    if (offset * 4. - (offset * 4.).round()).abs() > 0.20 {
                        off_grid += 1;
                    }
                }
                if (off_grid >= 5 || thirds >= 2) && half == 0 {
                    continue;
                }
                let prior = if (period - self.previous_period).abs() < period * 0.035 {
                    0.32
                } else {
                    0.
                };
                let weight = quality - 0.003 * (bpm - 125.).abs() + prior - 0.045 * off_grid as f32;
                if weight > score {
                    best = Some((period, quality));
                    score = weight;
                }
            }
        }
        best
    }

    // At startup the first regular series can be offbeats. Compare the
    // strongest transients near both phases over three complete periods.
    fn stronger_between(&self, period: f32, minimum: f32) -> bool {
        let mut on = [0_f32; 3];
        let mut between = [0_f32; 3];
        for (&age, &accent) in self.ages[..self.len].iter().zip(&self.accents) {
            let step = age as f32 / period;
            let half = (step * 2.).round();
            if !(1.0..=6.).contains(&half) || (step - half * 0.5).abs() > 0.065 {
                continue;
            }
            let i = (half as usize - 1) / 2;
            let slot = if (half as usize).is_multiple_of(2) {
                &mut on[i]
            } else {
                &mut between[i]
            };
            *slot = slot.max(accent);
        }
        between.iter().all(|&v| v > minimum)
            && between.iter().sum::<f32>() > 1.3 * on.iter().sum::<f32>()
    }

    pub fn advance(
        &mut self,
        onset: bool,
        percussion: &Percussion,
        level: f32,
        filtered: bool,
    ) -> (Option<Rhythm>, bool) {
        self.challenge_age += 1.;
        self.elapsed += 1.;
        self.since_match += 1.;
        for age in &mut self.ages[..self.len] {
            *age += 1;
        }
        if self.len > 0 && self.ages[0] <= 4 {
            self.accents[0] = self.accents[0].max(percussion.attack);
        }
        while self.len > 0 && self.ages[self.len - 1] as f32 > self.rate * 5. {
            self.len -= 1;
        }
        let active = self.len >= 4 && (self.ages[3] as f32) < self.period * 3.5;
        // Coast over short breakdowns only after a firm lock and while
        // spectral activity continues. Silence always uses the short timeout.
        let limit = if self.confidence > 0.85 && (percussion.high_mean > 0.014 || filtered) {
            12.
        } else if self.confidence > 0.85 && percussion.onset_recent() {
            4.5
        } else {
            self.parameters().coast
        };
        if self.period > 0. && self.since_match > self.period * limit {
            if self.confidence > 0.85 {
                self.previous_period = self.period;
            }
            self.period = 0.;
            self.grids = Default::default();
            self.tracked = 0;
            self.confirmed = 0;
            self.challenger = 0.;
        }
        if self.len == 0 {
            self.previous_period = 0.;
        }
        let mut beat = false;
        // Avoid moving a crisp drum grid toward the strings or voice behind it.
        let acoustic = percussion.high_mean < 0.035;
        let pluck = percussion.pluck && acoustic;
        let onset = onset || pluck;
        if acoustic
            && self.since_match > self.rate * 0.45
            && self.period > 0.
            && percussion.onset
            && self.confidence >= 0.6
            && self.elapsed.min((self.elapsed - self.period).abs()) < self.rate * 0.04
        {
            // A softer attack can confirm the clock, without pulling its phase.
            self.since_match = 0.;
        }
        if onset {
            // A subdivision can occasionally agree with a false clock for
            // minutes. Reacquire only when few recent pulses have support
            // and a substantially different grid has repeated evidence.
            let mut candidate = None;
            if self.period == 0. {
                candidate = self
                    .slower_after_timeout(filtered)
                    .or_else(|| self.candidate())
                    .or_else(|| self.correlated_period().map(|p| (p, 0.7)));
            } else if !filtered && let Some(grid) = self.transition() {
                candidate = Some(grid);
                self.alignment = Accents::default();
            } else if self.tracked >= 12
                && self.support() <= 6
                && self.since_match > self.period * 1.5
                && let Some(p) = self.correlated_period()
            {
                candidate = Some((p, 0.75));
                self.alignment = Accents::default();
            } else if self.tracked >= 16
                && self.support() <= 5
                && self.since_match > self.period * 1.5
                && let Some((p, q)) = self.candidate()
                && q >= 0.68
                && (self.period - p).abs() > 0.15 * self.period
            {
                // Compare estimates from separate attacks, not adjacent FFT peaks.
                if (p - self.challenger).abs() > p * 0.035 || self.challenge_age > p * 6. {
                    self.challenger = p;
                    self.challenge_age = 0.;
                } else if self.challenge_age >= p * 0.90 {
                    // A phase shift can lower support for the current grid.
                    // Re-anchor instead of halving the tempo if the attacks
                    // still support the intervening ticks of the slower grid.
                    let fast = p * 0.5;
                    let keep_tempo = (fast - self.period).abs() < self.period * 0.035
                        && fast >= self.rate / 3.05
                        && self.midpoint_hits(p) >= 3;
                    candidate = Some((if keep_tempo { fast } else { p }, q));
                    self.alignment = Accents::default();
                }
            }
            if let Some((period, quality)) = candidate {
                let early = self.period > 0. && self.elapsed < self.rate * 0.24;
                self.challenger = 0.;
                self.confirmed = 0;
                self.tracked = 0;
                self.grids = Default::default();
                self.period = period;
                self.confidence = quality.max(0.6);
                self.since_match = 0.;
                let upbeat = self.stronger_between(period, 0.16);
                self.elapsed = if upbeat { period * 0.5 } else { 0. };
                beat = !upbeat && !early;
            } else if self.period > 0. {
                // A single matched attack can confirm an established grid.
                // Nudge phase faster than tempo so jitter cannot halve the BPM.
                let error = if self.elapsed > self.period * 0.5 {
                    self.elapsed - self.period
                } else {
                    self.elapsed
                };
                let tolerance = if pluck {
                    0.042
                } else if filtered {
                    0.032
                } else if active && self.confidence > 0.85 {
                    0.015
                } else {
                    0.026
                };
                if error.abs() < self.rate * tolerance {
                    self.period += error
                        * if pluck {
                            0.045
                        } else {
                            self.parameters().tempo_gain
                        };
                    self.elapsed -= error * self.parameters().phase_gain;
                    self.since_match = 0.;
                    self.confidence += (1. - self.confidence) * 0.2;
                    // A single syncopation must not double the tempo.
                    if self.period >= self.rate * (2. / 3.) && self.has_midpoints() {
                        self.period *= 0.5;
                        beat = self.elapsed > self.period;
                        self.elapsed = 0.;
                    } else if self.confidence < 0.9 && self.stronger_between(self.period, 0.22) {
                        self.elapsed = self.period * 0.5;
                    }
                }
            }
            self.remember(percussion.attack);
        }
        let (mut rhythm, raw) = self.tick(beat);
        if raw {
            self.confirmed <<= 1;
            self.tracked = self.tracked.saturating_add(1);
        }
        if self.period > 0. && self.since_match == 0. {
            // Bit zero is reserved for an attack ahead of the next pulse.
            // Once the clock wraps it moves to bit one, where a slightly
            // late transient can confirm the same pulse only once.
            self.confirmed |= if self.elapsed > self.period * 0.5 {
                1
            } else {
                2
            };
        }
        if self.offline {
            return (rhythm, raw);
        }
        let pulse = self.alignment.update(level, self.rate, &mut rhythm, raw);
        (rhythm, pulse)
    }

    fn has_midpoints(&self) -> bool {
        // A fill with several additional notes per beat also hits all
        // midpoints. Doubling requires a predominantly binary pattern.
        let extras = self.ages[..self.len]
            .iter()
            .take_while(|&&age| (age as f32) < self.period * 3.0)
            .filter(|&&age| {
                let half = 2. * age as f32 / self.period;
                (half - half.round()).abs() > 0.15
            })
            .count();
        if extras >= 4 {
            return false;
        }
        self.midpoint_hits(self.period) >= 3
    }

    fn midpoint_hits(&self, period: f32) -> usize {
        (0..4)
            .filter(|&i| {
                let midpoint = (i as f32 + 0.5) * period;
                self.ages[..self.len]
                    .iter()
                    .any(|&age| (age as f32 - midpoint).abs() < 0.016 * self.rate)
            })
            .count()
    }

    fn remember(&mut self, accent: f32) {
        self.len = (self.len + 1).min(self.ages.len());
        self.ages.copy_within(..self.len - 1, 1);
        self.accents.copy_within(..self.len - 1, 1);
        self.accents[0] = accent;
        self.ages[0] = 0;
    }

    fn tick(&mut self, mut beat: bool) -> (Option<Rhythm>, bool) {
        if self.period == 0. {
            return (None, false);
        }
        if self.elapsed >= self.period {
            self.elapsed -= self.period;
            beat = true;
        }
        let confidence = self.confidence * (-0.16 * self.since_match / self.period).exp();
        (
            Some(Rhythm {
                bpm: 60. * self.rate / self.period,
                phase: self.elapsed / self.period,
                confidence,
            }),
            beat,
        )
    }
}

#[derive(Default)]
pub(crate) struct Atmosphere {
    active: f32,
    quiet: f32,
    brightness: f32,
    intensity: f32,
}

impl Atmosphere {
    // A descriptive audio proxy only. Use fixed FFT hops, independent of host blocks.
    pub fn update(&mut self, bands: &[f32; 32], dt: f32) -> Option<Mood> {
        let mut total = 0.;
        let mut weighted = 0.;
        for (i, &amp) in bands.iter().enumerate() {
            total += amp;
            weighted += amp * i as f32;
        }
        if total < 0.003 {
            self.quiet += dt;
            if self.quiet > 0.35 {
                *self = Self::default();
                return None;
            }
        } else {
            self.quiet = 0.;
            let brightness = ((weighted / total - 4.) / 16.).clamp(0., 1.);
            let intensity = ((total.log10() + 1.8) / 2.3).clamp(0., 1.);
            self.active = (self.active + dt).min(2.);
            let mix = dt / self.active;
            self.brightness += mix * (brightness - self.brightness);
            self.intensity += mix * (intensity - self.intensity);
        }
        (self.active >= 0.65).then_some(Mood {
            brightness: self.brightness,
            intensity: self.intensity,
        })
    }
}

// A fast grid can follow a subdivision, including one displaced by half
// a tick. Compare both parities on both phases. Allow syncopated exceptions,
// but require the winning phase to dominate across the entire window.
pub(crate) fn binary_accent(
    mut pairs: impl Iterator<Item = (f32, f32)>,
    previous: Option<usize>,
) -> Option<usize> {
    let mut sums = [0.; 4];
    let mut wins = [0; 4];
    let mut groups = 0;
    while let (Some((a, b)), Some((c, d))) = (pairs.next(), pairs.next()) {
        let group = [a, b, c, d];
        for j in 0..4 {
            sums[j] += group[j];
            wins[j] += usize::from(group[j] > 1.5 * group[j ^ 2]);
        }
        groups += 1;
    }
    (0..4).find(|&j| {
        let keep = previous == Some(j);
        let other = sums[j ^ 1] + sums[j ^ 3];
        groups >= 8
            && wins[j] * 6 >= groups * if keep { 3 } else { 4 }
            && sums[j] > sums[j ^ 2] * if keep { 1.25 } else { 1.8 }
            && sums[j] + sums[j ^ 2] > 1.35 * other
    })
}

// The tempo estimator can lock onto every second subdivision in compound
// meter. Require a repeating accent every third subdivision before switching.
// Each input pair contains rises at a pulse and its following midpoint.
pub(crate) fn triple_accent(pairs: impl Iterator<Item = (f32, f32)>) -> Option<usize> {
    let mut sums = [0.; 3];
    let mut binary = [0.; 2];
    let mut wins = [0; 3];
    let mut group = [0.; 3];
    let mut groups = 0;
    for (i, value) in pairs.flat_map(|(a, b)| [a, b]).enumerate() {
        group[i % 3] = value;
        if i % 3 == 2 {
            for j in 0..3 {
                sums[j] += group[j];
                binary[(i - 2 + j) % 2] += group[j];
                if group[j] > 0.005 + group[(j + 1) % 3].max(group[(j + 2) % 3]) {
                    wins[j] += 1;
                }
            }
            groups += 1;
        }
    }
    (0..3).find(|&j| {
        groups >= 16
            && wins[j] * 16 >= groups * 9
            && sums[j] > 1.5 * sums[(j + 1) % 3].max(sums[(j + 2) % 3])
            && sums[j] * 1.5 > 1.20 * binary[0].max(binary[1])
    })
}

#[derive(Default)]
struct Compound {
    pairs: [(f32, f32); 24],
    count: usize,
    phase: Option<usize>,
    last_support: usize,
    enter: usize,
}

impl Compound {
    fn push(&mut self, pair: (f32, f32)) {
        self.pairs[self.count % 24] = pair;
        self.count += 1;
        if self.count >= 24 && self.count.is_multiple_of(3) {
            let choice = triple_accent(self.pairs.iter().copied());
            if let Some(j) = choice
                && (self.phase.is_none() || choice == self.phase)
            {
                if self.phase.is_none() {
                    self.enter = self.count + (j * 2) % 3;
                }
                self.phase = Some(j);
                self.last_support = self.count;
            }
        }
    }
}

// Compare the two possible phases without changing the tempo estimator.
// One entry per 128 samples. 512 entries cover a 60 BPM beat plus its lead-in.
struct Accents {
    history: [f32; 512],
    cursor: usize,
    since: usize,
    pairs: [(f32, f32); 16],
    count: usize,
    shifted: bool,
    half: Option<usize>,
    compound: Compound,
    previous: f32,
}

impl Default for Accents {
    fn default() -> Self {
        Self {
            history: [0.; 512],
            cursor: 0,
            since: 0,
            pairs: [(0., 0.); 16],
            count: 0,
            shifted: false,
            half: None,
            compound: Compound::default(),
            previous: 0.,
        }
    }
}

impl Accents {
    fn rise(&self, age: usize, rate: f32) -> f32 {
        let level = |i: usize| self.history[self.cursor.wrapping_sub(i) & 511];
        let start = age + (rate * 0.04) as usize;
        let n = (rate * 0.06) as usize;
        let base = (start..start + n).map(level).sum::<f32>() / n as f32;
        let peak = (age - (rate * 0.06) as usize..start)
            .map(|i| (level(i) + level(i + 1) + level(i + 2)) / 3.)
            .fold(0., f32::max);
        (peak - base).max(0.)
    }

    fn update(&mut self, level: f32, rate: f32, rhythm: &mut Option<Rhythm>, beat: bool) -> bool {
        self.cursor = (self.cursor + 1) & 511;
        self.history[self.cursor] = level;
        self.since = self.since.saturating_add(1);
        let Some(r) = rhythm else {
            self.count = 0;
            self.since = 0;
            self.shifted = false;
            self.half = None;
            self.compound.count = 0;
            self.compound.phase = None;
            self.previous = 0.;
            return false;
        };
        let crossing = self.previous < 0.5 && r.phase >= 0.5;
        self.previous = r.phase;
        let mut emit = if self.shifted { crossing } else { beat };
        if beat {
            let span = std::mem::take(&mut self.since);
            let period = 60. * rate / r.bpm;
            if !(rate * 0.30..=rate * 1.05).contains(&(span as f32))
                || (span as f32 - period).abs() > period * 0.05
            {
                self.count = 0;
                self.shifted = false;
                self.half = None;
                self.compound.count = 0;
                self.compound.phase = None;
            } else {
                let pair = (self.rise(span, rate), self.rise(span / 2, rate));
                self.pairs[self.count % 16] = pair;
                if r.bpm >= 90. && !self.shifted && self.half.is_none() {
                    self.compound.push(pair);
                } else {
                    self.compound.count = 0;
                    self.compound.phase = None;
                }
                self.count += 1;
                if self.count >= 16 && self.compound.phase.is_none() {
                    let (mut on, mut off, mut wins) = (0., 0., 0);
                    for &(a, b) in &self.pairs {
                        let (a, b) = if self.shifted { (b, a) } else { (a, b) };
                        on += a;
                        off += b;
                        wins += usize::from(b > a + 0.005);
                    }
                    // A double-time lock needs eight alternating pairs of
                    // accents. Never halve a grid on the strength of a fill.
                    let previous = self.half.map(|i| i * 2 + usize::from(self.shifted));
                    let grouped = (r.bpm >= 124.)
                        .then(|| binary_accent(self.pairs.iter().copied(), previous))
                        .flatten();
                    if let Some(slot) = grouped {
                        self.half = Some(slot / 2);
                        self.shifted = slot % 2 == 1;
                        emit = beat && !self.shifted;
                    } else if !self.shifted && r.bpm >= 124. {
                        let mut votes = [0; 2];
                        for pair in self.pairs.as_chunks::<2>().0 {
                            for i in 0..2 {
                                if pair[i].0 > 0.04 + 4. * pair[1 - i].0 {
                                    votes[i] += 1;
                                }
                            }
                        }
                        self.half = (0..2)
                            .find(|&i| votes[i] >= 7 || (self.half == Some(i) && votes[i] >= 5));
                    } else {
                        self.half = None;
                    }
                    if grouped.is_none() && wins >= MIN_WINS && off > on * MIN_RATIO {
                        // Skip one pulse at the transition to avoid a double flash.
                        self.half = None;
                        self.shifted = !self.shifted;
                        self.count = 0;
                        emit = false;
                    }
                }
            }
        }
        if let Some(j) = self.compound.phase {
            let slot = (self.compound.count * 2 + 3 - j) % 3;
            if beat && slot == 0 && self.compound.count > self.compound.last_support + 12 {
                self.compound.phase = None;
            } else if self.compound.count >= self.compound.enter {
                // Enter and exit only on a shared pulse, keeping both clocks continuous.
                emit = (beat && slot == 0) || (crossing && slot == 2);
                r.bpm *= 2. / 3.;
                r.phase = ((slot as f32 + 2. * r.phase) / 3.).fract();
            }
        } else if let Some(strong) = self.half {
            let late = self.shifted && r.phase < 0.5;
            let weak = (self.count + usize::from(late)) % 2 != strong;
            if self.shifted {
                r.phase = (r.phase + 0.5).fract();
            }
            r.bpm *= 0.5;
            r.phase = (r.phase + if weak { 1. } else { 0. }) * 0.5;
            emit &= !weak;
        } else if self.shifted {
            r.phase = (r.phase + 0.5).fract();
        }
        emit
    }
}
const MIN_WINS: usize = 12;
const MIN_RATIO: f32 = 1.35;

#[cfg(test)]
mod alignment_tests {
    use super::{Accents, Rhythm};

    #[test]
    fn syncopation_keeps_the_main_pulse_on_either_phase() {
        for offset in [0, 72, 144, 216] {
            let mut grid = Accents::default();
            for hop in 0..40 * 144 {
                let mut rhythm = Some(Rhythm {
                    bpm: 150.,
                    phase: (hop % 144) as f32 / 144.,
                    confidence: 1.,
                });
                let level = match (hop + 1152 - offset) % 1152 {
                    0 | 288 | 576 | 864 => 0.5,
                    144 => 0.6,
                    432 | 720 | 1008 => 0.08,
                    _ => 0.,
                };
                let pulse = grid.update(level, 360., &mut rhythm, hop % 144 == 0);
                if hop >= 18 * 144 {
                    assert_eq!(rhythm.unwrap().bpm, 75.);
                    assert_eq!(pulse, hop % 288 == offset);
                    if pulse {
                        assert_eq!(rhythm.unwrap().phase, 0.);
                    }
                }
            }
        }
    }

    #[test]
    fn repeated_midpoints_shift_phase_without_double_flashes() {
        let mut grid = Accents::default();
        let mut last = None;
        for hop in 0..25 * 180 {
            let mut r = Some(Rhythm {
                bpm: 120.,
                phase: (hop % 180) as f32 / 180.,
                confidence: 1.,
            });
            let loud = hop % 180 == 90;
            if grid.update(if loud { 0.8 } else { 0. }, 360., &mut r, hop % 180 == 0) {
                if let Some(prev) = last {
                    assert!(hop - prev >= 180);
                }
                last = Some(hop);
            }
        }
        assert_eq!(last, Some(24 * 180 + 90));
        grid.update(0., 360., &mut None, false);
        assert!(!grid.shifted);
    }

    #[test]
    fn alternating_accents_reject_double_time_and_recover() {
        let mut grid = Accents::default();
        for hop in 0..48 * 144 {
            let mut r = Some(Rhythm {
                bpm: 150.,
                phase: (hop % 144) as f32 / 144.,
                confidence: 1.,
            });
            let strong = hop % 288 == 0 || (hop >= 24 * 144 && hop % 144 == 0);
            let pulse = grid.update(if strong { 0.8 } else { 0. }, 360., &mut r, hop % 144 == 0);
            if (18 * 144..24 * 144).contains(&hop) {
                assert_eq!(r.unwrap().bpm, 75.);
                assert_eq!(pulse, hop % 288 == 0);
            }
            if hop >= 42 * 144 {
                assert_eq!(r.unwrap().bpm, 150.);
            }
        }
    }
    #[test]
    fn compound_meter_enters_and_leaves_on_shared_pulses() {
        for offset in 0..3 {
            let mut grid = Accents::default();
            let mut last = None;
            for hop in 0..84 * 144 {
                let mut r = Some(Rhythm {
                    bpm: 150.,
                    phase: (hop % 144) as f32 / 144.,
                    confidence: 1.,
                });
                let accent = if (9 * 144..48 * 144).contains(&hop) {
                    hop % 216 == offset * 72
                } else {
                    hop % 144 == 0
                };
                let pulse =
                    grid.update(if accent { 0.8 } else { 0. }, 360., &mut r, hop % 144 == 0);
                if pulse {
                    if let Some(prev) = last {
                        assert!([144, 216].contains(&(hop - prev)));
                    }
                    last = Some(hop);
                }
                if (36 * 144..48 * 144).contains(&hop) {
                    assert_eq!(r.unwrap().bpm, 100.);
                    assert_eq!(pulse, hop % 216 == offset * 72);
                }
                if hop >= 76 * 144 {
                    assert_eq!(r.unwrap().bpm, 150.);
                }
            }
        }
    }
    #[test]
    fn a_sparse_old_grid_yields_to_a_persistent_new_tempo() {
        use super::{Percussion, Tracker};
        let mut tracker = Tracker::new(48000);
        let percussion = Percussion {
            high_mean: 0.02,
            ..Default::default()
        };
        // Both grids share one pulse every two seconds. That is frequent
        // enough to keep the old high-confidence clock alive indefinitely.
        for hop in 0..375 * 36 {
            let old = hop < 375 * 12;
            let period = if old { 187.5 } else { 150. };
            let beat = ((hop as f64 / period).round() * period).round() as usize == hop;
            let (r, _) = tracker.advance(beat, &percussion, if beat { 0.5 } else { 0. }, false);
            if (375 * 8..375 * 12).contains(&hop) {
                assert!((r.unwrap().bpm - 120.).abs() < 1.);
            }
            if hop > 375 * 30 {
                assert!((r.unwrap().bpm - 150.).abs() < 1.);
            }
        }
    }
}

#[cfg(test)]
mod filtered_tests {
    use super::{FilteredAttacks, Percussion, Tracker};

    #[test]
    fn filtered_grid_needs_distributed_attacks_and_yields_to_full_band_audio() {
        for rate in [44100, 48000] {
            let dt = 512. / rate as f32;
            let period = (0.5 / dt).round() as usize;
            let mut tracker = Tracker::new(rate);
            let mut detector = FilteredAttacks::default();
            let percussion = Percussion::default();
            let mut beats = 0;
            for i in 0..period * 4 * 20 {
                let mut bins = [0.; 1025];
                if i % (period * 4) == 0 {
                    bins[40..52].fill(0.006);
                    bins[96..108].fill(0.0005);
                }
                let (r, beat) = detector.advance(
                    &mut tracker,
                    (i % 4 == 0).then_some(&bins),
                    &percussion,
                    0.,
                    dt,
                    (None, false),
                );
                if beat {
                    beats += 1;
                    assert!((r.unwrap().bpm - 120.).abs() < 2.);
                }
            }
            assert!(beats >= 15);
            let mut bins = [0.; 1025];
            bins[220] = 0.01;
            assert_eq!(
                detector.advance(
                    &mut tracker,
                    Some(&bins),
                    &percussion,
                    0.,
                    dt,
                    (None, false)
                ),
                (None, false)
            );
            assert!(!detector.running);
            assert_eq!(tracker.period, 0.);
        }
    }

    #[test]
    fn narrow_harmonics_and_broadband_audio_do_not_activate_reserve() {
        let mut d = FilteredAttacks::default();
        for i in 0..400 {
            let mut bins = [0.; 1025];
            if i % 40 == 0 {
                bins[96..108].fill(0.0005);
                bins[40..43].copy_from_slice(&[0.05, 0.1, 0.05]);
                if i >= 200 {
                    bins[30..60].fill(0.01);
                    bins[180] = 0.01;
                }
            }
            assert!(!d.update(&bins, 512. / 48000.));
        }
    }
}
