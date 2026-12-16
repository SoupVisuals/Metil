#![cfg(feature = "cache")]

use metil::cache::Track;

#[test]
fn restores_startup_beats_and_seeks_without_replaying_history() {
    let mut pcm = vec![0.; 48000 * 6 + 37];
    for x in pcm.iter_mut().skip(2000).step_by(24000) {
        *x = 1.;
    }
    let t = Track::analyze(&pcm, 48000, 1).unwrap();
    assert_eq!(t.at(0).unwrap().beat_count, 0);
    assert_eq!(t.at(3000).unwrap().beat_count, 1);
    assert_eq!(t.at(t.frames() - 1).unwrap().beat_count, 12);
    assert!(t.at(t.frames()).is_none());
    let first = t.at(3000).unwrap().last_beat_frame.unwrap();
    assert_eq!(t.at(first - 1).unwrap().beat_count, 0);
    assert_eq!(t.at(first).unwrap().beat_count, 1);
    assert!(t.at(first).unwrap().rhythm.is_some());
    let mut bytes = Vec::new();
    t.write(&[7; 32], &mut bytes).unwrap();
    let cached = Track::read(&bytes, &[7; 32], 48000, 1).unwrap();
    for pos in (0..t.frames()).rev().step_by(53) {
        assert_eq!(cached.at(pos), t.at(pos));
    }
    assert_eq!(cached.onsets(0, t.frames()), t.onsets(0, t.frames()));
    assert_eq!(cached.onsets(0, t.frames()).len(), 12);
}

#[test]
fn rejects_stale_or_corrupt_data() {
    let mut bytes = Vec::new();
    Track::analyze(&[0.; 514], 44100, 2)
        .unwrap()
        .write(&[1; 32], &mut bytes)
        .unwrap();
    assert!(Track::read(&bytes, &[0; 32], 44100, 2).is_err());
    assert!(Track::read(&bytes, &[1; 32], 48000, 2).is_err());
    assert!(Track::read(&bytes, &[1; 32], 44100, 1).is_err());
    for n in 0..bytes.len() {
        assert!(Track::read(&bytes[..n], &[1; 32], 44100, 2).is_err());
    }
    bytes[80] ^= 1;
    assert!(Track::read(&bytes, &[1; 32], 44100, 2).is_err());
}

#[test]
fn short_recording_recovers_the_beats_used_to_lock() {
    for rate in [44100, 48000] {
        let step = rate / 2;
        let mut pcm = vec![0.; step * 5];
        for i in 0..5 {
            pcm[i * step + 400] = 1.;
        }
        let t = Track::analyze(&pcm, rate as u32, 1).unwrap();
        for i in 0..5 {
            let at = t.at((i * step + 1700) as u64).unwrap();
            assert_eq!(at.beat_count, i as u64 + 1, "rate {rate}, beat {i}");
            assert!((at.rhythm.unwrap().bpm - 120.).abs() < 1.);
        }
    }
}
