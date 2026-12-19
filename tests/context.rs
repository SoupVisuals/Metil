#![cfg(feature = "cache")]
use metil::{
    Rhythm, Snapshot,
    cache::{HOP, Track, analyze_context},
};
const RATE: usize = 48000;
const STEP: usize = 75; // 150 BPM

#[test]
#[ignore = "requires ffmpeg and music/Mockingbird.mp3"]
fn mockingbird_groups_syncopated_subdivisions() {
    // Approximate main accents measured on this recording. Check phase as
    // well as tempo: an offset of one eighth note is still the wrong grid.
    let period = 60. / 84.6;
    for rate in [44100, 48000] {
        let decoded = std::process::Command::new("ffmpeg")
            .args([
                "-v",
                "error",
                "-i",
                "music/Mockingbird.mp3",
                "-ar",
                &rate.to_string(),
                "-ac",
                "2",
                "-f",
                "f32le",
                "-",
            ])
            .output()
            .unwrap();
        assert!(decoded.status.success());
        let mut pcm: Vec<_> = decoded
            .stdout
            .as_chunks::<4>()
            .0
            .iter()
            .copied()
            .map(f32::from_le_bytes)
            .collect();
        drop(decoded);
        for gain in [1., 0.12] {
            for v in &mut pcm {
                *v *= gain;
            }
            let (mut analyzer, _) = metil::Analyzer::new(rate, 2, HOP).unwrap();
            let mut track = Track::analyze(&pcm, rate, 2).unwrap();
            track.refine_context().unwrap();
            let mut counts = [0; 2];
            let mut pulses = [Vec::new(), Vec::new()];
            for (i, block) in pcm.chunks(2 * HOP).enumerate() {
                let live = analyzer.process(block, (i * HOP) as u64).unwrap();
                let local = track.at(live.end_frame.unwrap() - 1).unwrap();
                for (j, s) in [live, local].iter().enumerate() {
                    if s.beat_count != counts[j] {
                        counts[j] = s.beat_count;
                        pulses[j].push(s.last_beat_frame.unwrap() as f64 / rate as f64);
                    }
                }
            }
            for (j, p) in pulses.iter().enumerate() {
                let stable: Vec<_> = p
                    .iter()
                    .copied()
                    .filter(|&t| (10.0..248.).contains(&t))
                    .collect();
                let aligned = stable
                    .iter()
                    .filter(|&&t| {
                        let n = (t - 0.30) / period;
                        (n - n.round()).abs() * period < 0.05
                    })
                    .count();
                println!(
                    "{rate} {gain} path {j}: {} pulses, {aligned}/{} aligned",
                    p.len(),
                    stable.len(),
                );
                assert!((330..=340).contains(&stable.len()) && aligned >= 330);
                if j == 1 {
                    assert!((p[0] - 0.30).abs() < 0.05);
                    assert!(p.windows(2).all(|w| (w[1] - w[0] - period).abs() < 0.05));
                }
            }
        }
    }
}

#[test]
#[ignore = "requires ffmpeg and music/Careful Now.mp3"]
fn careful_now() {
    for rate in [44100u32, 48000] {
        let decoded = std::process::Command::new("ffmpeg")
            .args([
                "-v",
                "error",
                "-i",
                "music/Careful Now.mp3",
                "-ar",
                &rate.to_string(),
                "-ac",
                "2",
                "-f",
                "f32le",
                "-",
            ])
            .output()
            .unwrap();
        assert!(
            decoded.status.success(),
            "{}",
            String::from_utf8_lossy(&decoded.stderr)
        );
        let pcm: Vec<_> = decoded
            .stdout
            .as_chunks::<4>()
            .0
            .iter()
            .map(|b| f32::from_le_bytes(*b))
            .collect();
        // Sensitivity must not depend on the mixer volume. Verify both
        // acquisition time and pulse count, including the quiet intro.
        for gain in [0.03, 0.06, 0.12, 0.25, 0.5, 1.] {
            let (mut analyzer, _) = metil::Analyzer::new(rate, 2, 256).unwrap();
            let mut first = None;
            let mut beats = 0;
            for (i, samples) in pcm[..12 * rate as usize * 2].chunks(512).enumerate() {
                let block: Vec<_> = samples.iter().map(|x| x * gain).collect();
                let s = analyzer.process(&block, (i * 256) as u64).unwrap();
                if let Some(r) = s.rhythm {
                    first.get_or_insert((s.end_frame.unwrap() as f32 / rate as f32, r.bpm));
                }
                beats = s.beat_count;
            }
            println!("{rate} Hz gain {gain}: {first:?}, {beats} beats");
            // At the lowest level some introductory notes approach the noise floor.
            let (deadline, minimum) = if gain < 0.05 { (5., 13) } else { (3., 16) };
            assert!(first.is_some_and(|(t, bpm)| t < deadline && (bpm - 105.).abs() < 2.));
            assert!((minimum..=18).contains(&beats));
        }
        let (mut live, _) = metil::Analyzer::new(rate, 2, 256).unwrap();
        let mut track = Track::analyze(&pcm, rate, 2).unwrap();
        track.refine_context().unwrap();
        let mut correct = [0usize; 2];
        let mut last = [None; 2];
        for (i, block) in pcm.chunks(512).enumerate() {
            let s = live.process(block, (i * 256) as u64).unwrap();
            let cached = track.at(s.end_frame.unwrap() - 1).unwrap();
            for (j, snap) in [s, cached].iter().enumerate() {
                if snap.rhythm.is_some_and(|r| (r.bpm - 105.).abs() < 2.) {
                    correct[j] += 1;
                }
                let Some(frame) = snap.last_beat_frame else {
                    continue;
                };
                let t = frame as f64 / rate as f64;
                if let Some(prev) = last[j].replace(t) {
                    if t != prev && !(50.0..55.0).contains(&t) {
                        assert!(
                            (0.5..0.65).contains(&(t - prev)),
                            "rate {rate}, path {j}, {prev} to {t}"
                        );
                    }
                } else {
                    assert!(t < [3.0, 0.1][j]);
                }
                assert!(!(51.9..52.2).contains(&t));
            }
        }
        let total = pcm.chunks(512).len();
        assert!(correct[0] * 100 > total * 90 && correct[1] * 100 > total * 98);
        assert!(last.iter().all(|t| t.is_some_and(|end| end > 133.)));
    }
}

fn fragment(range: std::ops::Range<usize>, half: bool, kicks: bool, quiet: bool) -> Track {
    let mut last = None;
    let blocks = range
        .map(|i| {
            let beat = i.is_multiple_of(STEP);
            let audible = !quiet;
            if beat && (!half || i.is_multiple_of(STEP * 2)) {
                last = Some((i * HOP) as u64);
            }
            Snapshot {
                end_frame: Some(((i + 1) * HOP) as u64),
                last_beat_frame: last,
                bass: if audible && beat && (kicks || !half || i.is_multiple_of(STEP * 2)) {
                    0.15
                } else if audible {
                    0.02
                } else {
                    0.
                },
                rms: if audible { 0.1 } else { 0. },
                rhythm: Some(Rhythm {
                    bpm: if half { 75. } else { 150. },
                    confidence: 0.95,
                    phase: 0.,
                }),
                ..Snapshot::default()
            }
        })
        .collect();
    Track::from_blocks(blocks, vec![], RATE as u32, 1).unwrap()
}

#[test]
fn earlier_half_time_needs_both_context_and_percussion() {
    let a = fragment(0..STEP * 10, true, true, false);
    let b = fragment(STEP * 10..STEP * 20, false, true, false);
    let standalone = analyze_context(&[&a]).unwrap();
    assert_eq!(standalone[STEP].rhythm.unwrap().bpm, 75.);
    let together = analyze_context(&[&a, &b]).unwrap();
    assert_eq!(together[STEP].rhythm.unwrap().bpm, 150.);
    assert_eq!(together.iter().filter(|c| c.beat.is_some()).count(), 20);
    for quiet in [true, false] {
        let slow = fragment(0..STEP * 10, true, false, quiet);
        let cues = analyze_context(&[&slow, &b]).unwrap();
        assert_eq!(cues[STEP].rhythm.unwrap().bpm, 75.);
        assert!(cues[STEP].beat.is_none());
    }
}
#[test]
fn future_energy_cue_precedes_change() {
    let a = fragment(0..STEP * 8, false, false, true);
    let b = fragment(STEP * 8..STEP * 16, false, true, false);
    let together = analyze_context(&[&a, &b]).unwrap();
    assert!(together[STEP * 8 - 10].buildup > 0.8);
    assert_eq!(together[STEP * 8].buildup, 0.);
    assert_eq!(together[0].buildup, 0.);
}

#[test]
fn repair_missing_beats_only_between_agreeing_runs() {
    let first = fragment(0..STEP * 6, false, true, false);
    let last = fragment(STEP * 8..STEP * 14, false, true, false);
    for (rms, expected) in [(0., false), (0.002, false), (0.1, true)] {
        let blocks = (0..STEP * 2)
            .map(|i| Snapshot {
                end_frame: Some(((i + 1) * HOP) as u64),
                rms,
                ..Snapshot::default()
            })
            .collect();
        let middle = Track::from_blocks(blocks, vec![], RATE as u32, 1).unwrap();
        let cues = analyze_context(&[&first, &middle, &last]).unwrap();
        assert_eq!(cues[STEP * 6].beat.is_some(), expected);
        assert_eq!(cues[STEP * 7].beat.is_some(), expected);
        assert!(
            analyze_context(&[&first, &middle]).unwrap()[STEP * 6]
                .beat
                .is_none()
        );
    }
}

#[test]
fn a_later_fragment_supplies_the_clock_for_the_opening_attacks() {
    let opening = (0..3 * STEP)
        .map(|i| Snapshot {
            end_frame: Some(((i + 1) * HOP) as u64),
            bass: if i.is_multiple_of(STEP) { 0.1 } else { 0. },
            rms: 0.1,
            ..Default::default()
        })
        .collect();
    let opening = Track::from_blocks(opening, vec![], RATE as u32, 1).unwrap();
    let lock = fragment(3 * STEP..5 * STEP, false, true, false);
    assert!(
        analyze_context(&[&opening])
            .unwrap()
            .iter()
            .all(|f| f.beat.is_none())
    );
    let full = analyze_context(&[&opening, &lock]).unwrap();
    for (i, f) in full.iter().enumerate() {
        assert_eq!(f.beat.is_some(), i.is_multiple_of(STEP));
        assert_eq!(f.rhythm.unwrap().bpm, 150.);
    }
}

#[test]
fn sustained_offbeat_accents_realign_the_grid_but_a_fill_does_not() {
    for sustained in [true, false] {
        let blocks = (0..STEP * 65)
            .map(|i| {
                let accent = i % STEP == STEP / 2 && (sustained || i / STEP == 8);
                Snapshot {
                    end_frame: Some(((i + 1) * HOP) as u64),
                    last_beat_frame: Some((i / STEP * STEP * HOP) as u64),
                    rms: if accent { 0.5 } else { 0.02 },
                    rhythm: Some(Rhythm {
                        bpm: 150.,
                        confidence: 0.95,
                        phase: (i % STEP) as f32 / STEP as f32,
                    }),
                    ..Snapshot::default()
                }
            })
            .collect();
        let track = Track::from_blocks(blocks, vec![], RATE as u32, 1).unwrap();
        let cues = analyze_context(&[&track]).unwrap();
        let events: Vec<_> = cues
            .iter()
            .enumerate()
            .filter_map(|(i, c)| c.beat.map(|b| i * HOP + b as usize))
            .collect();
        assert_eq!(events.len(), if sustained { 64 } else { 65 });
        assert_eq!(events[0], if sustained { STEP * HOP / 2 } else { 0 });
        assert!(events.windows(2).all(|w| w[1] - w[0] == STEP * HOP));
        let within_block = (HOP - 1) as f32 / (STEP * HOP) as f32;
        let expected = within_block + if sustained { 0.5 } else { 0. };
        assert!((cues[STEP].rhythm.unwrap().phase - expected).abs() < 1e-5);
    }
}

#[test]
fn steady_audio_corrects_gradual_drift_without_filling_a_break() {
    let mut last = None;
    let mut next = 0;
    let mut count = 0;
    let blocks = (0..11200)
        .map(|i| {
            let silent = (5000..6000).contains(&i);
            if i == next {
                if !silent {
                    last = Some((i * HOP) as u64);
                }
                count += 1;
                next = 100 * count + count / 3;
            }
            Snapshot {
                end_frame: Some(((i + 1) * HOP) as u64),
                last_beat_frame: last,
                rms: if silent {
                    0.
                } else if i % 100 < 2 {
                    0.35
                } else {
                    0.02
                },
                rhythm: (!silent).then_some(Rhythm {
                    bpm: 112.1,
                    phase: 0.,
                    confidence: 0.9,
                }),
                ..Snapshot::default()
            }
        })
        .collect();
    let track = Track::from_blocks(blocks, vec![], RATE as u32, 1).unwrap();
    let cues = analyze_context(&[&track]).unwrap();
    let mut pulses = 0;
    for (i, c) in cues.iter().enumerate() {
        if let Some(b) = c.beat {
            let frame = i * HOP + b as usize;
            let step = 100 * HOP;
            assert!(
                frame.abs_diff((frame + step / 2) / step * step) < 2 * HOP,
                "{frame}"
            );
            assert!(!(5000..6000).contains(&i));
            pulses += 1;
        }
    }
    assert_eq!(pulses, 102);
}

#[test]
fn compound_grid_preserves_the_shared_anchors() {
    const INTERVAL: usize = 80;
    for offset in 0..3 {
        let blocks = (0..INTERVAL * 73)
            .map(|i| {
                let half = i / (INTERVAL / 2);
                let accent = half % 3 == offset && i % (INTERVAL / 2) < 2;
                Snapshot {
                    end_frame: Some(((i + 1) * HOP) as u64),
                    last_beat_frame: Some((i / INTERVAL * INTERVAL * HOP) as u64),
                    rms: if accent { 0.45 } else { 0.01 },
                    rhythm: Some(Rhythm {
                        bpm: 140.625,
                        phase: (i % INTERVAL) as f32 / INTERVAL as f32,
                        confidence: 0.95,
                    }),
                    ..Snapshot::default()
                }
            })
            .collect();
        let track = Track::from_blocks(blocks, vec![], RATE as u32, 1).unwrap();
        let cues = analyze_context(&[&track]).unwrap();
        for (i, c) in cues
            .iter()
            .enumerate()
            .take(69 * INTERVAL)
            .skip(3 * INTERVAL)
        {
            assert_eq!(
                c.beat.is_some(),
                i % (3 * INTERVAL / 2) == offset * INTERVAL / 2
            );
            assert!((c.rhythm.unwrap().bpm - 93.75).abs() < 0.01);
        }
    }
}
