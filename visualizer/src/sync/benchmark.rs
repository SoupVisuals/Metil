//! Deterministic live replay. Times are sample frames, including the simulated UI clock.
use super::{SyncView, fresh_beat};
use metil::{Analyzer, Onset};

const RATE: usize = 48000;
const START: usize = 8 * RATE;
const END: usize = START + 16 * RATE;
const BLOCK: usize = 256;
const RENDER: usize = RATE / 60;

#[derive(Default, Debug)]
struct Score {
    capture_ms: Option<usize>,
    missed: usize,
    extra: usize,
}

fn score(reference: &[usize], events: &[usize], ms: usize) -> Score {
    let tolerance = ms * RATE / 1000;
    let mut result = Score::default();
    let mut beats = reference.iter().copied().peekable();
    let mut run = 0;
    for (i, &time) in events.iter().enumerate() {
        while beats.next_if(|&b| b + tolerance < time).is_some() {
            result.missed += 1;
            run = 0;
        }
        if beats.next_if(|&b| b <= time + tolerance).is_none() {
            result.extra += 1;
            run = 0;
        } else {
            run += 1;
            if run == 4 && result.capture_ms.is_none() {
                result.capture_ms = Some(events[i - 3].saturating_sub(START) * 1000 / RATE);
            }
        }
    }
    result.missed += beats.count();
    result
}

#[test]
fn duplicate_and_missing_events_break_capture() {
    let beats: Vec<_> = (0..8).map(|i| START + i * RATE).collect();
    let events: Vec<_> = [0, 1, 1, 2, 4, 5, 6, 7]
        .into_iter()
        .map(|b| beats[b])
        .collect();
    let s = score(&beats, &events, 30);
    assert_eq!((s.extra, s.missed), (1, 1));
    assert_eq!(s.capture_ms, Some(4000));
}

#[test]
fn recovery_and_flashes() {
    for (case, bpm) in [
        ("reset", 120),
        ("sustained", 120),
        ("slower", 90),
        ("faster", 150),
        ("pause", 120),
        ("syncopation", 120),
    ] {
        let mut pcm = vec![0.; END];
        if case == "sustained" {
            for (i, sample) in pcm.iter_mut().enumerate() {
                *sample = 0.001 * (std::f32::consts::TAU * (i % 240) as f32 / 240.).sin();
            }
        }
        for t in (0..START).step_by(RATE / 2) {
            pcm[t] = 1.;
        }
        let step = RATE * 60 / bpm;
        let pause = START + RATE * 4..START + RATE * 6;
        let mut reference = vec![];
        for t in (START..END).step_by(step) {
            if case == "pause" && pause.contains(&t) {
                continue;
            }
            reference.push(t);
            pcm[t] = 1.;
            if case == "syncopation" && t % (2 * RATE) == RATE / 2 {
                pcm[t + step / 2] = 0.8;
            }
        }

        let (mut audio, mut reader) = Analyzer::new(RATE as u32, 1, BLOCK).unwrap();
        let mut views = [0, RENDER / 4, RENDER / 2, 3 * RENDER / 4]
            .map(|offset| (offset, (0, 0), SyncView::default(), Vec::new()));
        let mut attacks = reference.clone();
        if case == "syncopation" {
            attacks.extend(
                reference
                    .iter()
                    .filter(|&&t| t % (2 * RATE) == RATE / 2)
                    .map(|t| t + step / 2),
            );
            attacks.sort_unstable();
        }
        let mut pulses = vec![];
        let mut count = 0;
        let mut origin = 0;
        for (i, block) in pcm.as_chunks::<BLOCK>().0.iter().enumerate() {
            let first = i * BLOCK;
            if first == START && case == "reset" {
                audio.reset();
                origin = START;
                count = 0;
            }
            let s = audio.process(block, (first - origin) as u64).unwrap();
            reader.read(&mut [Onset::default(); 2]);
            let end = first + BLOCK;
            if s.beat_count != count && end >= START && end < END - step / 2 {
                pulses.push(end);
            }
            count = s.beat_count;
            // At each render, read the latest completed audio block.
            for (offset, previous, view, flashes) in &mut views {
                let render = (end + RENDER - *offset).next_multiple_of(RENDER) + *offset - RENDER;
                if render >= end + BLOCK || render >= END - step / 2 {
                    continue;
                }
                let actual = fresh_beat(&s, RATE as u32, *previous);
                if s.generation != previous.0 {
                    view.reset();
                }
                if view.update(&s, RATE as u32, s.end_frame.unwrap(), actual) && render >= START {
                    flashes.push(render);
                }
                *previous = (s.generation, s.beat_count);
            }
        }
        for ms in [70, 30] {
            let live = score(&reference, &pulses, ms);
            println!("{case} {ms}ms live {live:?}");
            assert!(live.capture_ms.is_some());
            if matches!(case, "faster" | "slower") {
                assert!(live.capture_ms.unwrap() <= 2000 && live.extra <= 2);
            }
            for (offset, _, _, flashes) in &views {
                let result = score(&attacks, flashes, ms);
                let n = flashes.len();
                println!("{case} {ms}ms offset={offset} n={n} {result:?}");
                assert!(result.capture_ms.is_some());
                if case == "pause" {
                    assert!(!flashes.iter().any(|t| pause.contains(t)));
                }
                assert_eq!((result.extra, result.missed), (0, 0), "{case} {offset}");
                assert_eq!(n - result.extra, attacks.len() - result.missed);
            }
        }
    }
}

#[test]
fn hits_follow_kicks_and_syncopation_instead_of_the_clock() {
    use metil::cache::Track;
    let step = RATE / 2;
    let mut pcm: Vec<_> = (0..step * 20)
        .map(|i| 0.04 * (std::f32::consts::TAU * (i % 120) as f32 / 120.).sin())
        .collect();
    let mut hits: Vec<_> = (1..20).filter(|&i| i != 14).map(|i| i * step).collect();
    hits.insert(11, step * 11 + step / 2);
    for &start in &hits {
        for (i, x) in pcm[start..start + RATE / 5].iter_mut().enumerate() {
            let t = i as f32 / RATE as f32;
            *x += 0.65 * (-23. * t).exp() * (std::f32::consts::TAU * 65. * t).sin();
        }
    }
    let mut track = Track::analyze(&pcm, RATE as u32, 1).unwrap();
    track.refine_context().unwrap();
    for local in [false, true] {
        for fps in [30, 60, 120] {
            let mut view = SyncView::new(vec![]);
            let mut events = vec![];
            let (mut audio, mut reader) = Analyzer::new(RATE as u32, 1, RATE / fps).unwrap();
            let mut previous = (0, 0);
            let mut empty_beat = false;
            for (i, block) in pcm.chunks_exact(RATE / fps).enumerate() {
                let end = (i + 1) * block.len();
                let s = if local {
                    track.at((end - 1) as u64).unwrap()
                } else {
                    let s = audio.process(block, (end - block.len()) as u64).unwrap();
                    reader.read(&mut [Onset::default(); 4]);
                    s
                };
                let actual = fresh_beat(&s, RATE as u32, previous);
                if actual && end.abs_diff(14 * step) < RATE / 10 {
                    empty_beat = true;
                }
                if view.update(&s, RATE as u32, end as u64, actual) {
                    events.push(end);
                }
                previous = (s.generation, s.beat_count);
            }
            println!("local={local} fps={fps} empty_beat={empty_beat} events={events:?}");
            assert!(empty_beat);
            assert_eq!(events.len(), hits.len());
            for (event, &hit) in events.iter().zip(&hits) {
                assert!(event.abs_diff(hit) < RATE * 60 / 1000);
            }
        }
    }
}

#[test]
fn hits_ignore_prediction_and_weight_attacks_by_phase() {
    let mut v = SyncView::new(vec![]);
    let mut s = metil::Snapshot {
        rhythm: Some(metil::Rhythm {
            phase: 0.99,
            confidence: 1.,
            bpm: 120.,
        }),
        ..Default::default()
    };
    assert!(!v.update(&s, 48000, 0, false));
    assert!(!v.update(&s, 48000, 800, false));
    s.spectrum[2] = 0.4;
    assert!(v.update(&s, 48000, 1600, false));
    let aligned = v.impact;
    assert!(!v.update(&s, 48000, 2400, false));
    v.reset();
    s.rhythm.as_mut().unwrap().phase = 0.5;
    assert!(v.update(&s, 48000, 12000, false));
    assert!(v.impact > 0. && v.impact < aligned);
    s.last_beat_frame = Some(24000);
    assert!(!v.update(&s, 48000, 24000, true));
}

#[test]
#[ignore = "Local firearms - kraizer.mp3 and ffmpeg"]
fn firearms_distorted_attacks() {
    // Offline proxies, not hand labels. Around the 178 BPM pulse, locate
    // high-band energy rises over 15 ms on a separate 5 ms PCM analysis.
    // Exclude pulses without a clear attack. Times in ms, unrelated to render FPS.
    let first = [
        53006, 53343, 53676, 54018, 54692, 55029, 55366, 55703, 56040, 56377, 57388, 57725, 58063,
        58400, 58737, 59074, 59411, 59748, 60085, 60422, 60759, 61096, 61433, 61770, 62107, 62445,
        62782, 63119, 63456, 63793, 64130, 64467, 64804, 65141, 65478, 66152, 66489, 66827, 67169,
        67501,
    ];
    let second = [
        185166, 185463, 185800, 186137, 186474, 186812, 187149, 187486, 187823, 188160, 188497,
        188834, 189171, 189508, 190182, 190857, 191194, 191511, 191868, 192205, 192542, 192879,
        193211, 193553, 193870, 194564, 194901, 195234, 195576, 195913, 196250, 196587, 196924,
        197261, 197598, 197930,
    ];
    let output = std::process::Command::new("ffmpeg")
        .args([
            "-v",
            "error",
            "-i",
            "../music/firearms - kraizer.mp3",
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
        .copied()
        .map(f32::from_le_bytes)
        .collect();
    let mut track = metil::cache::Track::analyze(&pcm, RATE as u32, 2).unwrap();
    track.refine_context().unwrap();
    for fps in [40, 60, 72, 144] {
        let mut view = SyncView::default();
        let mut prev = (0, 0);
        let mut events = vec![];
        for i in 0..199 * fps {
            let pos = (i * RATE / fps) as u64;
            let Some(s) = track.at(pos) else { continue };
            if view.update(&s, RATE as u32, pos, fresh_beat(&s, RATE as u32, prev)) {
                events.push((pos / 48, view.impact));
            }
            prev = (s.generation, s.beat_count);
        }
        for (start, end, refs) in [(53000, 68000, &first[..]), (185000, 198000, &second[..])] {
            let count = events
                .iter()
                .filter(|(t, _)| (start..end).contains(t))
                .count();
            let hits = refs
                .iter()
                .filter(|&&t| events.iter().any(|&(e, _)| e + 25 >= t && e <= t + 60))
                .count();
            let strong = refs
                .iter()
                .filter(|&&t| {
                    events
                        .iter()
                        .any(|&(e, v)| e + 25 >= t && e <= t + 60 && v >= 0.4)
                })
                .count();
            println!(
                "{fps} fps at {start}: {hits}/{} strong={strong} total={count}",
                refs.len()
            );
            assert!(hits * 4 >= 3 * refs.len() && strong * 2 >= refs.len());
            assert!(count as u64 * 1000 <= (end - start) * 6);
        }
    }
}
