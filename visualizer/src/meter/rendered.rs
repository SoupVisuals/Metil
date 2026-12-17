use super::{Meter, Timeline};
use crate::sync::{SyncView, fresh_beat};
use metil::{Analyzer, Onset, cache::Track};

fn pattern(rate: usize, slots: usize, bpm: usize) -> (Vec<f32>, usize) {
    let step = rate * 60 / bpm / if slots == 6 { 3 } else { 1 };
    let bar = step * slots;
    let mut pcm = vec![0.; bar * 16];
    for j in 0..16 * slots {
        let start = step * j;
        let strong = j % slots == 0;
        let secondary = slots == 6 && j % 6 == 3;
        pcm[start] = if strong {
            0.9
        } else if secondary {
            0.55
        } else {
            0.30
        };
        if strong || secondary {
            for (i, v) in pcm[start..start + rate / 6].iter_mut().enumerate() {
                let t = i as f32 / rate as f32;
                *v += if strong { 0.65 } else { 0.18 }
                    * (-22. * t).exp()
                    * (std::f32::consts::TAU * 64. * t).sin();
            }
        }
    }
    (pcm, bar)
}

#[test]
fn rendered_bars_from_pcm() {
    for rate in [44100, 48000] {
        for (slots, bpm, expected) in [(3, 120, "3/4"), (4, 120, "4/4"), (6, 80, "6/8")] {
            let (pcm, bar) = pattern(rate, slots, bpm);
            let mut track = Track::analyze(&pcm, rate as u32, 1).unwrap();
            track.refine_context().unwrap();
            let timeline = Timeline::analyze(&track, rate as u32);
            for local in [false, true] {
                let mut meter = Meter::default();
                let mut view = SyncView::default();
                let mut previous = (0, 0);
                let mut events = vec![];
                let mut labels = vec![];
                let (mut audio, mut reader) = Analyzer::new(rate as u32, 1, rate / 60).unwrap();
                for (i, block) in pcm.chunks(rate / 60).enumerate() {
                    let first = i * rate / 60;
                    let pos = (first + block.len() - 1) as u64;
                    let s = if local {
                        track.at(pos).unwrap()
                    } else {
                        let s = audio.process(block, first as u64).unwrap();
                        reader.read(&mut [Onset::default(); 4]);
                        s
                    };
                    let actual = fresh_beat(&s, rate as u32, previous);
                    previous = (s.generation, s.beat_count);
                    let hit = view.update(&s, rate as u32, pos, actual);
                    let hint = if local {
                        timeline.at(s.beat_count)
                    } else {
                        None
                    };
                    let wave = meter.with_context(&s, hit, view.impact, hint);
                    if actual && first >= bar * 5 {
                        labels.push((meter.label, s.rhythm.map(|r| r.bpm.round() as usize)));
                    }
                    if wave > 0. {
                        assert!(hit);
                        let nearest = (pos as usize + bar / 2) / bar;
                        assert!(
                            nearest < 16 && (pos as usize).abs_diff(nearest * bar) <= rate / 12
                        );
                        assert_ne!(events.last(), Some(&nearest));
                        events.push(nearest);
                    }
                }
                let correct = labels.iter().filter(|x| x.0 == Some(expected)).count();
                assert!(labels.len() >= 20);
                assert!(correct * 10 >= labels.len() * if local { 9 } else { 7 });
                assert!(events.len() >= if local { 12 } else { 6 });
                if slots == 6 && !local {
                    // Regrouping preserves the bar while the pulse changes.
                    for pulse in [120, 80] {
                        assert!(labels.contains(&(Some("6/8"), Some(pulse))));
                    }
                    assert!(events.contains(&9));
                }
                println!(
                    "{rate} {expected} local={local} correct={}/{} last={:?} waves={events:?}",
                    correct,
                    labels.len(),
                    labels.last()
                );
            }
        }
    }
}
