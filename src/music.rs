use crate::{Mood, Rhythm};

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
        let treble = self.high_hold == 0 && attack > (1.48 * self.high_mean + 0.008).max(0.088);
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
            let low = peak(&bins[2..=3]).max(0.55 * bins[4]);
            let mid = peak(&bins[5..=16]);
            let rise = (low - self.last_low).max(0.);
            kick = rise > (self.floor * 3.5).max(0.003)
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

#[derive(Default)]
pub(crate) struct Tracker {
    rate: f32,
    // Ages in FFT hops keep the clock precise even for long streams.
    ages: [u16; 32],
    accents: [f32; 32],
    len: usize,
    period: f32,
    elapsed: f32,
    confidence: f32,
    since_match: f32,
    previous_period: f32,
}

enum Roll {
    Undetermined,
    Waiting,
    Downbeat(f32),
}

impl Tracker {
    pub fn new(rate: u32) -> Self {
        Self {
            rate: rate as f32 / 128.,
            ..Self::default()
        }
    }

    pub fn reset(&mut self) {
        *self = Self {
            rate: self.rate,
            ..Self::default()
        };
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

    pub fn advance(&mut self, onset: bool, percussion: &Percussion) -> (Option<Rhythm>, bool) {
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
        let limit = if self.confidence > 0.85 && percussion.high_mean > 0.014 {
            12.
        } else if self.confidence > 0.85 && percussion.onset_recent() {
            4.5
        } else {
            2.5
        };
        if self.period > 0. && self.since_match > self.period * limit {
            if self.confidence > 0.85 {
                self.previous_period = self.period;
            }
            self.period = 0.;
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
            if self.period == 0. {
                if let Some((period, quality)) = self.candidate() {
                    self.period = period;
                    self.confidence = quality.max(0.6);
                    self.since_match = 0.;
                    let upbeat = self.stronger_between(period, 0.16);
                    self.elapsed = if upbeat { period * 0.5 } else { 0. };
                    beat = !upbeat;
                }
            } else {
                // A single matched attack can confirm an established grid.
                // Nudge phase faster than tempo so jitter cannot halve the BPM.
                let error = if self.elapsed > self.period * 0.5 {
                    self.elapsed - self.period
                } else {
                    self.elapsed
                };
                let tolerance = if pluck {
                    0.042
                } else if active && self.confidence > 0.85 {
                    0.015
                } else {
                    0.026
                };
                if error.abs() < self.rate * tolerance {
                    self.period += error * if pluck { 0.045 } else { 0.015 };
                    self.elapsed -= error * 0.23;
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
        self.tick(beat)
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
        (0..4)
            .filter(|&i| {
                let midpoint = (i as f32 + 0.5) * self.period;
                self.ages[..self.len]
                    .iter()
                    .any(|&age| (age as f32 - midpoint).abs() < 0.016 * self.rate)
            })
            .count()
            >= 3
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
