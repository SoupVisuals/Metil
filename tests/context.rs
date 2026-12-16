#![cfg(feature = "cache")]
use metil::{
    Rhythm, Snapshot,
    cache::{HOP, Track, analyze_context},
};
const RATE: usize = 48000;
const STEP: usize = 75; // 150 BPM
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
    for rms in [0., 0.1] {
        let blocks = (0..STEP * 2)
            .map(|i| Snapshot {
                end_frame: Some(((i + 1) * HOP) as u64),
                rms,
                ..Snapshot::default()
            })
            .collect();
        let middle = Track::from_blocks(blocks, vec![], RATE as u32, 1).unwrap();
        let cues = analyze_context(&[&first, &middle, &last]).unwrap();
        assert_eq!(cues[STEP * 6].beat.is_some(), rms > 0.);
        assert_eq!(cues[STEP * 7].beat.is_some(), rms > 0.);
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
