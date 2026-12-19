//! Offline pass over a verified, contiguous run. Time is measured in PCM frames.
use super::{HOP, Track};
use crate::{Mood, Rhythm, Snapshot};

#[derive(Clone, Copy, Default, Debug)]
pub struct Cue {
    pub rhythm: Option<Rhythm>,
    pub mood: Option<Mood>,
    /// Offset within the block. No cumulative counters cross fragment boundaries.
    pub beat: Option<u16>,
    /// Ramp during the second preceding a sustained increase in bass and energy.
    pub buildup: f32,
}

#[derive(Clone, Copy)]
struct Feature {
    rms: f32,
    bass: f32,
    accent: f32,
    kick: f32,
    cue: Cue,
}

impl Feature {
    fn new(s: &Snapshot, previous: f32) -> Self {
        let beat = s
            .last_beat_frame
            .filter(|&f| f / HOP as u64 == (s.end_frame.unwrap() - 1) / HOP as u64);
        Self {
            rms: s.rms,
            bass: s.bass,
            kick: (s.bass - previous).max(0.),
            accent: (s.bass - previous).max(0.) + 0.1 * s.attack,
            cue: Cue {
                beat: beat.map(|f| (f % HOP as u64) as u16),
                rhythm: s.rhythm,
                mood: s.mood,
                buildup: 0.,
            },
        }
    }
}

/// All fragments must use the same format, only the final block may be short.
/// Split the output at the original block counts to retain seekable positions.
pub fn analyze_context(tracks: &[&Track]) -> Result<Vec<Cue>, crate::Error> {
    let Some(first) = tracks.first() else {
        return Ok(vec![]);
    };
    let mut data = Vec::new();
    let mut bass = 0.;
    for (i, t) in tracks.iter().enumerate() {
        if t.rate != first.rate
            || t.channels != first.channels
            || (i + 1 < tracks.len() && !t.frames.is_multiple_of(HOP as u64))
        {
            return Err(crate::Error::InvalidConfig);
        }
        append(&mut data, t, &mut bass);
    }
    let rate = first.rate as usize;
    restore_history(&mut data, rate);
    correct_octave(&mut data, rate);
    repair(&mut data, rate);
    align_accents(&mut data, rate);
    stabilize(&mut data, rate);
    describe(&mut data, rate);
    Ok(data.into_iter().map(|f| f.cue).collect())
}

// Recover the attacks that trained the live tracker before its first pulse.
// Process the entire timeline so the later lock may be in a different file.
fn restore_history(data: &mut [Feature], rate: usize) {
    let mut previous = None;
    for i in 0..data.len() {
        let Some(offset) = data[i].cue.beat else {
            continue;
        };
        let anchor = i * HOP + offset as usize;
        let prior = previous.replace(anchor);
        let Some(r) = data[i].cue.rhythm else {
            continue;
        };
        if !(58.0..=185.).contains(&r.bpm) || r.confidence < 0.5 {
            continue;
        }
        let period = 60. * rate as f64 / r.bpm as f64;
        // Never overwrite an established slower section or double an existing hit.
        let separation = (period * 0.75) as usize;
        if prior.is_some_and(|p| anchor - p < separation * 2) {
            continue;
        }
        let margin = rate / 32;
        let mut right = anchor;
        let mut missed = false;
        for k in 1.. {
            let predicted = anchor as f64 - k as f64 * period;
            if predicted < -(margin as f64) {
                break;
            }
            let frame = predicted.round().max(0.) as usize;
            if prior.is_some_and(|p| frame < p + separation) {
                break;
            }
            let block = frame / HOP;
            if data[block]
                .cue
                .rhythm
                .is_some_and(|local| (local.bpm - r.bpm).abs() > r.bpm * 0.06)
            {
                break;
            }
            let nearby = &data[frame.saturating_sub(margin) / HOP..=(frame + margin) / HOP];
            let audible = nearby.iter().any(|f| f.rms > 0.001);
            let transient = nearby.iter().any(|f| f.kick > 0.002 || f.accent > 0.004);
            if !audible || !transient {
                // A rest can be part of the opening motif. Keep looking one
                // step further without adding a pulse on the rest itself.
                if prior.is_some() || missed || k > 8 {
                    break;
                }
                missed = true;
                right = frame;
                continue;
            }
            missed = false;
            data[block].cue.beat = Some((frame % HOP) as u16);
            for (j, f) in data[block..right / HOP].iter_mut().enumerate() {
                let elapsed = ((block + j + 1) * HOP - 1 - frame) as f64;
                f.cue.rhythm = Some(Rhythm {
                    bpm: r.bpm,
                    phase: (elapsed / period).fract() as f32,
                    confidence: r.confidence.clamp(0.6, 0.85),
                });
            }
            right = frame;
        }
    }
}

fn append(data: &mut Vec<Feature>, track: &Track, bass: &mut f32) {
    let start = data.len();
    for s in &track.snapshots {
        data.push(Feature::new(s, *bass));
        *bass = s.bass;
    }
    for a in &track.attacks {
        let f = &mut data[start + a.frame as usize / HOP];
        f.accent = f.accent.max(a.strength);
    }
}

pub(super) fn startup(track: &Track) -> Vec<Cue> {
    let mut data = Vec::with_capacity(track.snapshots.len());
    append(&mut data, track, &mut 0.);
    restore_history(&mut data, track.rate as usize);
    data.into_iter().map(|f| f.cue).collect()
}

// Use the tempo distribution of the whole run as a prior, never as a
// replacement for local evidence. A genuine slow section can coexist with
// a fast one. Doubling requires repeated low-frequency attacks in between.
fn correct_octave(data: &mut [Feature], rate: usize) {
    let mut votes = [0usize; 186];
    for f in data.iter() {
        if let Some(r) = f.cue.rhythm
            && r.confidence >= 0.75
            && (110.0..=185.).contains(&r.bpm)
        {
            votes[r.bpm.round() as usize] += 1;
        }
    }
    let beats: Vec<_> = data
        .iter()
        .enumerate()
        .filter_map(|(i, f)| f.cue.beat.map(|b| i * HOP + b as usize))
        .collect();
    for run in beats.windows(5) {
        let p = (run[4] - run[0]) as f64 / 8.;
        let bpm = 60. * rate as f64 / p;
        if !(110.0..=185.).contains(&bpm)
            || run
                .windows(2)
                .any(|w| (((w[1] - w[0]) as f64 / p) - 2.).abs() > 0.09)
        {
            continue;
        }
        let center = bpm.round() as usize;
        if votes[center - 3..=(center + 3).min(185)]
            .iter()
            .sum::<usize>()
            < rate * 2 / HOP
        {
            continue;
        }
        let accent = |pos: usize| {
            data[pos.saturating_sub(rate / 40) / HOP
                ..=((pos + rate / 24) / HOP).min(data.len() - 1)]
                .iter()
                .map(|f| f.kick)
                .fold(0_f32, f32::max)
        };
        let mids: Vec<_> = run.windows(2).map(|w| (w[0] + w[1]) / 2).collect();
        if mids
            .iter()
            .zip(run)
            .filter(|(m, b)| accent(**m) > 0.003_f32.max(0.45 * accent(**b)))
            .count()
            < 3
        {
            continue;
        }
        let evidence = mids.iter().map(|&m| accent(m)).collect::<Vec<_>>();
        for ((w, &mid), strength) in run.windows(2).zip(&mids).zip(evidence) {
            if strength <= 0.002 {
                continue;
            }
            let span = (w[1] - w[0]) as f32 / 2.;
            for (i, f) in data
                .iter_mut()
                .enumerate()
                .take(w[1] / HOP)
                .skip(w[0] / HOP)
            {
                f.cue.rhythm = Some(Rhythm {
                    bpm: 60. * rate as f32 / span,
                    phase: (((i + 1) * HOP - 1 - w[0]) as f32 / span).fract(),
                    confidence: 0.85,
                });
                if i == mid / HOP {
                    f.cue.beat = Some((mid % HOP) as u16);
                }
            }
        }
    }
}

// A regular accompaniment can lock the tracker halfway between strong beats.
// Compare broadband rises over a whole stable run, including the quiet lead-in.
fn align_accents(data: &mut [Feature], rate: usize) {
    let beats: Vec<_> = data
        .iter()
        .enumerate()
        .filter_map(|(i, f)| f.cue.beat.map(|b| i * HOP + b as usize))
        .collect();
    // Require at least 12 bars of 4/4 before replacing an established phase.
    const MIN_INTERVALS: usize = 48;
    let mut start = 0;
    while start + MIN_INTERVALS < beats.len() {
        let period = beats[start + 1] - beats[start];
        let mut end = start + 1;
        while end + 1 < beats.len() && (beats[end + 1] - beats[end]).abs_diff(period) <= period / 20
        {
            end += 1;
        }
        let run = &beats[start..=end];
        start = end;
        if run.len() <= MIN_INTERVALS || period < rate / 3 || period > rate {
            continue;
        }
        let rise = |pos: usize| {
            let slice = &data[(pos - rate / 10) / HOP..(pos + rate / 16) / HOP];
            let (before, after) = slice.split_at(rate * 6 / 100 / HOP);
            let base = before.iter().map(|f| f.rms).sum::<f32>() / before.len() as f32;
            (after
                .windows(2)
                .map(|w| (w[0].rms + w[1].rms) * 0.5)
                .fold(0., f32::max)
                - base)
                .max(0.)
        };
        // A long, stable 3:2 mismatch can be corrected back to its first
        // shared pulse. Leave the edges on the original clock.
        if period * 3 <= rate * 2 {
            let triples = run[3..]
                .windows(2)
                .take((run.len() - 4) / 3 * 3)
                .map(|w| (rise(w[0]), rise((w[0] + w[1]) / 2)));
            if let Some(j) = crate::music::triple_accent(triples) {
                for group in run[(j * 2) % 3..].windows(4).step_by(3) {
                    let left = group[0];
                    let right = group[3];
                    let mid = (left + right) / 2;
                    let p = (right - left) as f32 / 2.;
                    for (offset, f) in data[left / HOP..right / HOP].iter_mut().enumerate() {
                        let frame = (left / HOP + offset + 1) * HOP - 1;
                        f.cue.beat = if frame / HOP == left / HOP {
                            Some((left % HOP) as u16)
                        } else if frame / HOP == mid / HOP {
                            Some((mid % HOP) as u16)
                        } else {
                            None
                        };
                        if let Some(r) = &mut f.cue.rhythm {
                            r.bpm = 60. * rate as f32 / p;
                            r.phase = ((frame - left) as f32 / p).fract();
                        }
                    }
                }
                continue;
            }
        }
        // The strongest pulse may lie on either parity of the grid or
        // between ticks. Skip the first two ticks to leave room for rise().
        if period * 124 <= rate * 60
            && let Some(slot) = crate::music::binary_accent(
                run[2..]
                    .windows(2)
                    .map(|w| (rise(w[0]), rise((w[0] + w[1]) / 2))),
                None,
            )
        {
            let shifted = slot % 2 == 1;
            let parity = slot / 2;
            for (i, w) in run.windows(2).enumerate() {
                let span = w[1] - w[0];
                let anchor = w[0] + if shifted { span / 2 } else { 0 };
                let strong = i % 2 == parity;
                for (j, f) in data[w[0] / HOP..w[1] / HOP].iter_mut().enumerate() {
                    let block = w[0] / HOP + j;
                    f.cue.beat = (strong && block == anchor / HOP).then_some((anchor % HOP) as u16);
                    if let Some(r) = &mut f.cue.rhythm {
                        let elapsed = ((block + 1) * HOP - 1) as f32 - anchor as f32;
                        r.phase = (elapsed / (2 * span) as f32 + if strong { 0. } else { 0.5 })
                            .rem_euclid(1.);
                        r.bpm *= 0.5;
                    }
                }
            }
            let last = run.len() - 1;
            let end = run[last] / HOP;
            let weak = last % 2 != parity;
            if shifted || weak {
                data[end].cue.beat = None;
            }
            if let Some(r) = &mut data[end].cue.rhythm {
                r.phase = (r.phase * 0.5 + if weak { 0.5 } else { 0. }
                    - if shifted { 0.25 } else { 0. })
                .rem_euclid(1.);
                r.bpm *= 0.5;
            }
            // A short opening grid can end with a half-tick phase correction.
            // Revisit it only when its ticks fit this same subdivision. Reuse
            // the onset check so extrapolation cannot fill an opening rest.
            let prefix = start + 1 - run.len();
            let first = run[parity]
                + if shifted {
                    (run[parity + 1] - run[parity]) / 2
                } else {
                    0
                };
            if prefix <= 8
                && first < 6 * rate
                && beats[..prefix].iter().all(|&t| {
                    let steps = (first - t) as f32 / period as f32;
                    (steps - steps.round()).abs() < 0.10
                })
            {
                let opening = &mut data[..=first / HOP];
                for f in &mut opening[..first / HOP] {
                    f.cue.beat = None;
                    f.cue.rhythm = None;
                }
                restore_history(opening, rate);
            }
            start += 1;
            continue;
        }
        let mut on = 0.;
        let mut off = 0.;
        let mut wins = 0;
        for w in run[1..].windows(2) {
            let a = rise(w[0]);
            let b = rise((w[0] + w[1]) / 2);
            on += a;
            off += b;
            wins += usize::from(b > a + 0.005);
        }
        if off < 1.15 * on || wins * 20 < (run.len() - 2) * 11 {
            continue;
        }
        start += 1; // The last anchor also belongs to the corrected run.
        for f in &mut data[run[0] / HOP..=run[run.len() - 1] / HOP] {
            f.cue.beat = None;
            if let Some(r) = &mut f.cue.rhythm {
                r.phase = (r.phase + 0.5).fract();
            }
        }
        for w in run.windows(2) {
            let mid = (w[0] + w[1]) / 2;
            data[mid / HOP].cue.beat = Some((mid % HOP) as u16);
        }
    }
}

fn repair(data: &mut [Feature], rate: usize) {
    let beats: Vec<usize> = data
        .iter()
        .enumerate()
        .filter_map(|(i, f)| f.cue.beat.map(|b| i * HOP + b as usize))
        .collect();
    // Extend a stable grid in both directions only across missing or integer-divided
    // intervals. A different stable tempo, phase change or quiet gap stops the fit.
    let mut until = 0;
    for i in 3..beats.len().saturating_sub(1) {
        let left = beats[i];
        if left < until {
            continue;
        }
        let period = (left - beats[i - 3]) as f64 / 3.;
        if !(58.0..=185.).contains(&(60. * rate as f64 / period))
            || beats[i - 3..=i]
                .windows(2)
                .any(|w| ((w[1] - w[0]) as f64 / period - 1.).abs() > 0.045)
        {
            continue;
        }
        let steps = |span: usize| span as f64 / period;
        if steps(beats[i + 1] - left) < 1.8 {
            continue;
        }
        for j in i + 1..beats.len().saturating_sub(3) {
            let right = beats[j];
            let span = steps(right - left);
            if span > 64. || (span - span.round()).abs() > 0.095 {
                break;
            }
            if !beats[j..=j + 3]
                .windows(2)
                .all(|w| (steps(w[1] - w[0]) - 1.).abs() < 0.045)
            {
                continue;
            }
            let n = span.round() as usize;
            let p = (right - left) as f64 / n as f64;
            let at = |k: usize| left + (k as f64 * p).round() as usize;
            let mut supported = 0;
            let mut missing = 0;
            let mut active = true;
            let local_peak = |frame: usize| {
                data[frame.saturating_sub(rate / 20) / HOP
                    ..=((frame + rate / 20) / HOP).min(data.len() - 1)]
                    .iter()
                    .map(|f| f.rms)
                    .fold(0., f32::max)
            };
            let floor = 0.05 * local_peak(left).max(local_peak(right));
            for k in 1..n {
                let pos = at(k);
                if beats[i + 1..j].iter().any(|&b| b.abs_diff(pos) < rate / 24) {
                    continue;
                }
                missing += 1;
                let nearby = &data[pos.saturating_sub(rate / 40) / HOP
                    ..=((pos + rate / 24) / HOP).min(data.len() - 1)];
                active &= nearby.iter().any(|f| f.rms > floor.max(0.001));
                if nearby.iter().any(|f| f.accent > 0.002) {
                    supported += 1
                }
            }
            if !active || missing == 0 || (n > 4 && supported * 2 < missing) {
                break;
            }
            for (block, f) in data
                .iter_mut()
                .enumerate()
                .take(right / HOP)
                .skip(left / HOP)
            {
                let frame = (block + 1) * HOP - 1;
                let k = ((frame - left) as f64 / p).floor() as usize;
                f.cue.beat = (at(k) / HOP == block).then_some((at(k) % HOP) as u16);
                f.cue.rhythm = Some(Rhythm {
                    bpm: (60. * rate as f64 / p) as f32,
                    phase: ((frame - left) as f64 / p).fract() as f32,
                    confidence: 0.85,
                });
            }
            until = right;
            break;
        }
    }
}

fn describe(data: &mut [Feature], rate: usize) {
    // Symmetric context for mood, and contrast on either side of an actual beat.
    let second = rate / HOP;
    let mut prefix = vec![[0_f64; 5]];
    for f in data.iter() {
        let mut sums = *prefix.last().unwrap();
        sums[0] += f.rms as f64;
        sums[1] += f.bass as f64;
        if let Some(m) = f.cue.mood {
            sums[2] += m.brightness as f64;
            sums[3] += m.intensity as f64;
            sums[4] += 1.;
        }
        prefix.push(sums);
    }
    let mut next = None;
    for i in (0..data.len()).rev() {
        let before = prefix[i.saturating_sub(second)];
        let after = prefix[(i + second).min(data.len())];
        let now = prefix[i];
        let count = after[4] - before[4];
        let f = &mut data[i];
        if f.rms > 0.0001 && count >= (second / 3) as f64 {
            f.cue.mood = Some(Mood {
                brightness: ((after[2] - before[2]) / count) as f32,
                intensity: ((after[3] - before[3]) / count) as f32,
            });
        }
        if i >= second
            && i + second < prefix.len()
            && f.cue.beat.is_some()
            && after[0] - now[0] > 1.7 * (now[0] - before[0]).max(0.005 * second as f64)
            && after[1] - now[1] > 2.5 * (now[1] - before[1]).max(0.001 * second as f64)
        {
            next = Some(i);
        }
        if let Some(target) = next
            && target > i
            && target - i <= second
        {
            f.cue.buildup = 1. - (target - i) as f32 / second as f32;
        }
    }
}

// Estimate a common clock only for long passages with periodic RMS rises.
// This FFT runs on the downsampled envelope in the context worker.
fn stabilize(data: &mut [Feature], rate: usize) {
    let step = 2 * HOP;
    if data.len() < rate * 40 / HOP || data.len() > 131072 {
        return;
    }
    let beats: Vec<_> = data
        .iter()
        .enumerate()
        .filter_map(|(i, f)| f.cue.beat.map(|b| i * HOP + b as usize))
        .collect();
    if beats.len() < 60 {
        return;
    }
    // Leave a coherent clock alone even if the loudest peaks are syncopated.
    let span = (beats[beats.len() - 1] - beats[0]) as f64 / (beats.len() - 1) as f64;
    let regular = beats
        .iter()
        .enumerate()
        .filter(|&(i, t)| ((*t - beats[0]) as f64 - i as f64 * span).abs() < span * 0.08)
        .count();
    if regular * 10 >= beats.len() * 9 {
        return;
    }
    let n = (data.len() * 2).next_power_of_two();
    let mut envelope = vec![0f32; n];
    let mut previous = [0.; 2];
    for (i, pair) in data.as_chunks::<2>().0.iter().enumerate() {
        let rms = (pair[0].rms + pair[1].rms) * 0.5;
        envelope[i] = (rms - previous[i % 2]).max(0.);
        previous[i % 2] = rms;
    }
    let total: f32 = envelope.iter().sum();
    if total < 1. {
        return;
    }
    let fft = realfft::RealFftPlanner::new().plan_fft_forward(n);
    let mut spectrum = fft.make_output_vec();
    fft.process(&mut envelope, &mut spectrum).unwrap();
    let unit = 60. * rate as f64 / (step * n) as f64;
    let strength = |i: usize| spectrum[i].norm() / total;
    let mut best = 0.16;
    let mut clock = None;
    for i in (60. / unit).ceil() as usize..=(184. / unit) as usize {
        let peak = strength(i);
        if peak < 0.10 || peak < strength(i - 1) || peak <= strength(i + 1) {
            continue;
        }
        // A comparable double-time peak makes the phase ambiguous.
        if i as f64 * unit < 92. && strength(2 * i) > 0.75 * peak {
            continue;
        }
        let l = strength(i - 1);
        let r = strength(i + 1);
        let shift = 0.5 * (r - l) / (2. * peak - l - r);
        let period = 60. * rate as f64 / ((i as f64 + shift as f64) * unit);
        let support = beats
            .windows(2)
            .filter(|w| (((w[1] - w[0]) as f64 / period) - 1.).abs() < 0.04)
            .count() as f32
            / (beats.len() - 1) as f32;
        let score = peak * (0.3 + support) + 0.2 * strength(2 * i);
        if support > 0.40 && score > best {
            best = score;
            clock = Some((period, i, shift));
        }
    }
    let Some((period, i, shift)) = clock else {
        return;
    };
    // Interpolate phase between FFT bins after unwrapping the angle.
    let near = if shift < 0. { i - 1 } else { i + 1 };
    let angle = spectrum[i].arg() + shift.abs() * (spectrum[near] * spectrum[i].conj()).arg();
    let anchor = -angle as f64 / std::f64::consts::TAU * period;
    let offset = |frame: usize| {
        let cycles = (frame as f64 - anchor) / period;
        (cycles - cycles.round()) * period
    };
    let aligned = beats
        .iter()
        .filter(|&&t| offset(t).abs() < rate as f64 * 0.07)
        .count();
    if aligned * 10 < beats.len() * 3 || aligned * 10 > beats.len() * 9 {
        return;
    }
    // Retain gaps, handovers and explicit tempo changes. Only regularize
    // consecutive beats close to the same tempo.
    let mut start = 0;
    while start + 1 < beats.len() {
        let mut end = start;
        while end + 1 < beats.len()
            && ((beats[end + 1] - beats[end]) as f64 / period - 1.).abs() < 0.065
        {
            end += 1;
        }
        let prior = start.checked_sub(1).map(|k| beats[k]);
        let run = &beats[start..=end];
        start = end + 1;
        if run.len() < 12 {
            continue;
        }
        let first = run[0];
        let last = run[run.len() - 1];
        let begin = first as f64 - offset(first);
        let begin = if begin.abs() < HOP as f64 { 0. } else { begin };
        let finish = last as f64 - offset(last);
        if begin < 0. || finish >= (data.len() - 1) as f64 * HOP as f64 {
            continue;
        }
        if prior.is_some_and(|t| begin - (t as f64) < 0.65 * period)
            || beats
                .get(end + 1)
                .is_some_and(|&t| t as f64 - finish < 0.65 * period)
        {
            continue;
        }
        let left = first.min(begin.round() as usize) / HOP;
        let right = last.max(finish.round() as usize) / HOP;
        if data[left..=right]
            .iter()
            .filter(|f| f.cue.beat.is_some())
            .count()
            != run.len()
        {
            continue;
        }
        for (j, f) in data[left..=right].iter_mut().enumerate() {
            f.cue.beat = None;
            if let Some(r) = &mut f.cue.rhythm {
                r.phase =
                    ((((left + j + 1) * HOP - 1) as f64 - anchor) / period).rem_euclid(1.) as f32;
                r.bpm = (60. * rate as f64 / period) as f32;
            }
        }
        let count = ((finish - begin) / period).round() as usize;
        for k in 0..=count {
            let frame = (begin + k as f64 * period).round() as usize;
            data[frame / HOP].cue.beat = Some((frame % HOP) as u16);
        }
    }
}
