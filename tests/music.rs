use metil::{Analyzer, Snapshot};

#[test]
#[ignore = "requires ffmpeg and music/firearms - kraizer.mp3"]
fn firearms_retains_fast_pulse_across_syncopation() {
    let decoded = std::process::Command::new("ffmpeg")
        .args([
            "-v",
            "error",
            "-i",
            "music/firearms - kraizer.mp3",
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
    assert!(decoded.status.success());
    for gain in [1., 0.12] {
        let (mut analyzer, _) = Analyzer::new(48000, 2, 256).unwrap();
        let mut pcm = [0.; 512];
        let mut checked = 0;
        let mut count = 0;
        for (i, bytes) in decoded.stdout.as_chunks::<2048>().0.iter().enumerate() {
            for (x, b) in pcm.iter_mut().zip(bytes.as_chunks::<4>().0) {
                *x = f32::from_le_bytes(*b) * gain;
            }
            let frame = (i * 256) as u64;
            let s = analyzer.process(&pcm, frame).unwrap();
            if frame < 40 * 48000 {
                count = s.beat_count;
            } else if frame < 240 * 48000 {
                checked += 1;
                assert!(
                    s.rhythm.is_some_and(|r| (r.bpm - 178.).abs() < 3.),
                    "gain {gain}, frame {frame}, {:?}",
                    s.rhythm
                );
            } else {
                let pulses = s.beat_count - count;
                assert!((588..=598).contains(&pulses), "{gain}: {pulses}");
                break;
            }
        }
        assert_eq!(checked, 37500);
    }
}

#[test]
fn quiet_clicks_set_tempo_without_boosting_public_levels_or_onsets() {
    let mut audio = Analyzer::new(48000, 1, 256).unwrap();
    let mut pcm = vec![0.; 48000 * 8];
    for x in pcm.iter_mut().step_by(24000) {
        *x = 0.03;
    }
    let mut last = Snapshot::default();
    for (i, block) in pcm.chunks(256).enumerate() {
        last = audio.0.process(block, (i * 256) as u64).unwrap();
        assert_eq!(last.peak, block.iter().copied().fold(0., f32::max));
        assert_eq!(last.rms, last.peak / 16.);
        assert!(last.attack < 0.004);
        assert!(last.spectrum.iter().all(|&x| x < 0.001));
        assert_eq!(audio.1.read(&mut [Default::default(); 4]).1, 0);
    }
    assert!(last.rhythm.is_some_and(|r| (r.bpm - 120.).abs() < 1.));
}

fn clicks(rate: u32, bpm: u32, size: usize) -> Snapshot {
    let mut pcm = vec![0.; rate as usize * 9];
    let step = (60 * rate / bpm) as usize;
    for (i, x) in pcm.iter_mut().step_by(step).enumerate() {
        if i != 6 {
            *x = 1.;
        }
    }
    let (mut audio, _) = Analyzer::new(rate, 1, size).unwrap();
    let mut last = Snapshot::default();
    for (i, block) in pcm.chunks(size).enumerate() {
        let s = audio.process(block, (i * size) as u64).unwrap();
        if s.beat_count != last.beat_count {
            let frame = s.last_beat_frame.unwrap() as usize;
            assert!(frame.abs_diff((frame + step / 2) / step * step) < 512);
            if let Some(prev) = last.last_beat_frame {
                assert!((frame - prev as usize).abs_diff(step) < 512);
            }
        }
        last = s;
    }
    assert!(last.beat_count >= 5);
    assert!((last.rhythm.unwrap().bpm - bpm as f32).abs() < 1.);
    last
}

#[test]
fn beats_follow_sample_clock_through_missing_click() {
    for (rate, bpm) in [(44100, 90), (48000, 120), (48000, 160)] {
        let a = clicks(rate, bpm, 173);
        let b = clicks(rate, bpm, 512);
        assert_eq!(a.rhythm, b.rhythm);
        assert_eq!(a.last_beat_frame, b.last_beat_frame);
        assert_eq!(a.beat_count, b.beat_count);
    }
}

#[test]
fn tempo_change_silence_and_reset() {
    let (mut audio, _) = Analyzer::new(48000, 1, 32000).unwrap();
    let mut first = 0;
    for step in [24000, 32000] {
        let mut block = vec![0.; step];
        block[0] = 1.;
        for i in 0..12 {
            let s = audio.process(&block, first).unwrap();
            if i == 11 {
                assert!(
                    (s.rhythm.unwrap().bpm - 2880000. / step as f32).abs() < 1.,
                    "{step} {:?}",
                    s.rhythm
                );
            }
            first += step as u64;
        }
    }
    for _ in 0..4 {
        audio.process(&[0.; 24000], first).unwrap();
        first += 24000;
    }
    let s = audio.process(&[0.; 256], first).unwrap();
    assert!(s.rhythm.is_none() && s.mood.is_none());
    audio.reset();
    let s = audio.process(&[0.; 256], 0).unwrap();
    assert_eq!(s.beat_count, 0);
    assert!(s.last_beat_frame.is_none());
}

#[test]
fn mood_tracks_spectrum_after_warmup() {
    let tone = |bin: f32, amp: f32| {
        let (mut audio, _) = Analyzer::new(48000, 1, 2048).unwrap();
        let pcm: [f32; 2048] =
            std::array::from_fn(|i| amp * (std::f32::consts::TAU * bin * i as f32 / 2048.).sin());
        assert!(audio.process(&pcm, 0).unwrap().mood.is_none());
        for i in 1..20 {
            audio.process(&pcm, i * 2048).unwrap();
        }
        audio.process(&pcm, 20 * 2048).unwrap().mood.unwrap()
    };
    let dark = tone(4., 0.02);
    let bright = tone(300., 0.6);
    assert!(bright.brightness > dark.brightness + 0.5);
    assert!(bright.intensity > dark.intensity + 0.4);
}

// A pulsed harmonic voice at 150 syllables/minute, mixed with softer 120 BPM kicks.
fn vocal_mix(rate: u32, pitch: f32, kicks: bool) -> (Snapshot, usize) {
    use std::f32::consts::TAU;
    let (mut audio, mut reader) = Analyzer::new(rate, 1, 256).unwrap();
    let mut last = Snapshot::default();
    let mut attacks = 0;
    for block in 0..(rate * 10 / 256) {
        let pcm: [f32; 256] = std::array::from_fn(|i| {
            let t = (block * 256 + i as u32) as f32 / rate as f32;
            let age = t % 0.4;
            let phase = TAU * (pitch * t + 0.22 * (TAU * 5. * t).sin());
            let voice = 0.38
                * (1. - (-70. * age).exp())
                * (-8. * age).exp()
                * (phase.sin() + 0.55 * (3. * phase).sin() + 0.24 * (7. * phase).sin());
            let k = (t + 0.30) % 0.5;
            let kick = 0.22 * (-22. * k).exp() * (TAU * 64. * k).sin();
            voice + if kicks { kick } else { 0. }
        });
        last = audio.process(&pcm, u64::from(block) * 256).unwrap();
        attacks += reader.read(&mut [Default::default(); 4]).1;
        if kicks && block * 256 > rate * 4 {
            let r = last
                .rhythm
                .unwrap_or_else(|| panic!("lost kick grid at {rate} {pitch} {block}"));
            assert!((r.bpm - 120.).abs() < 2., "{r:?}");
            let offset = last.last_beat_frame.unwrap() as f64 / rate as f64 % 0.5;
            assert!((offset - 0.20).abs() < 0.045, "{offset}");
        }
    }
    (last, attacks)
}

#[test]
fn periodic_vowels_are_onsets_but_do_not_set_the_tempo() {
    for rate in [44100, 48000] {
        for pitch in [130., 185., 250.] {
            let (s, attacks) = vocal_mix(rate, pitch, false);
            assert!(attacks >= 20);
            assert_eq!(s.beat_count, 0, "{pitch} Hz at {rate}");
        }
    }
}

#[test]
fn kicks_hold_tempo_and_phase_under_louder_vowels() {
    for rate in [44100, 48000] {
        for pitch in [130., 185., 250.] {
            vocal_mix(rate, pitch, true);
        }
    }
}

#[test]
fn resolves_half_tempo_only_after_repeated_midpoints() {
    let (mut audio, _) = Analyzer::new(48000, 1, 18000).unwrap();
    let mut block = [0.; 18000];
    for i in 0..32 {
        block[0] = if i % 2 == 0 || i == 9 || i >= 16 {
            1.
        } else {
            0.
        };
        let s = audio.process(&block, i * 18000).unwrap();
        if (8..16).contains(&i) {
            assert!((s.rhythm.unwrap().bpm - 80.).abs() < 1.);
        }
        if i >= 26 {
            assert!((s.rhythm.unwrap().bpm - 160.).abs() < 1.);
        }
    }
}

#[test]
fn fast_eighth_notes_do_not_lock_to_every_third_hit() {
    for tempo in [142., 155., 170.] {
        let mut pcm = vec![0_f32; 48000 * 12];
        let spacing = 48000. * 30. / tempo;
        for i in 0.. {
            let frame = (i as f64 * spacing).round() as usize;
            if frame >= pcm.len() {
                break;
            }
            pcm[frame] = if i % 2 == 0 { 0.9 } else { 0.25 };
        }
        let (mut audio, _) = Analyzer::new(48000, 1, 256).unwrap();
        for (i, block) in pcm.chunks(256).enumerate() {
            let s = audio.process(block, (i * 256) as u64).unwrap();
            if i * 256 >= 48000 * 3 {
                let r = s.rhythm.unwrap();
                assert!((r.bpm - tempo as f32).abs() < 1.5, "{tempo} {r:?}");
            }
        }
    }
}

#[test]
fn accented_rolls_preserve_the_main_pulse() {
    // Start in a roll, or play a fill over an already established tempo.
    for (rate, bpm, division, start) in [
        (48000, 80, 4, 10),
        (44100, 90, 8, 10),
        (48000, 80, 6, 10),
        (44100, 80, 4, 0),
        (48000, 155, 3, 0),
        (44100, 120, 6, 0),
        (48000, 175, 8, 0),
    ] {
        let step = rate as f64 * 60. / bpm as f64;
        let mut pcm = vec![0.; (step * 24.) as usize];
        for i in 0..24 {
            let count = if (start..start + 8).contains(&i) {
                division
            } else {
                1
            };
            for j in 0..count {
                let pos = ((i as f64 + j as f64 / count as f64) * step).round() as usize;
                pcm[pos] = if j == 0 { 1. } else { 0.38 };
            }
        }
        let (mut audio, _) = Analyzer::new(rate, 1, 256).unwrap();
        let mut last = None;
        for (i, block) in pcm.chunks(256).enumerate() {
            let snap = audio.process(block, (i * 256) as u64).unwrap();
            if ((i * 256) as f64) < step * 5. {
                continue;
            }
            let r = snap
                .rhythm
                .unwrap_or_else(|| panic!("lost {bpm}/{division} at {i}"));
            assert!(
                (r.bpm - bpm as f32).abs() < 2.,
                "{bpm}/{division} at {i}: {r:?}"
            );
            let beat = snap.last_beat_frame.unwrap() as f64;
            if let Some(prev) = last.replace(beat)
                && beat != prev
            {
                assert!(
                    (beat - prev - step).abs() < 0.04 * step,
                    "{bpm}/{division} {prev} -> {beat}"
                );
            }
        }
        assert!(last.unwrap() > step * 22.);
    }
}
