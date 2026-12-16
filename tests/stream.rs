use metil::{Analyzer, EVENT_CAPACITY, Error, Onset, Snapshot};

#[test]
fn invalid_input_is_transactional() {
    for cfg in [(8000, 1, 64), (48000, 0, 64), (44100, 3, 64), (44100, 1, 0)] {
        assert!(matches!(
            Analyzer::new(cfg.0, cfg.1, cfg.2),
            Err(Error::InvalidConfig)
        ));
    }
    let (mut audio, mut reader) = Analyzer::new(48000, 2, 2).unwrap();
    for bad in [&[][..], &[0.], &[0.; 6]] {
        assert_eq!(audio.process(bad, 0), Err(Error::InvalidBlock));
    }
    assert_eq!(
        audio.process(&[0., 0.], u64::MAX),
        Err(Error::FrameOverflow)
    );
    let first = audio.process(&[-1., 0., 0., 0.], 99).unwrap();
    assert_eq!((first.peak, first.rms, first.energy), (1., 0.5, 0.25));
    assert_eq!(audio.process(&[0., 0.], 100), Err(Error::Discontinuity));
    assert_eq!(audio.process(&[f32::NAN, 0.], 101), Err(Error::NonFinite));
    assert_eq!(reader.read(&mut []).0, first);
    audio.process(&[0., 0.], 101).unwrap();
}

fn run(rate: u32, sizes: &[usize]) -> (Snapshot, Vec<Onset>) {
    let (mut audio, mut reader) = Analyzer::new(rate, 1, 512).unwrap();
    let mut pcm = [0.; 8192];
    let impulses = [0, 3178, 7654];
    for i in impulses {
        pcm[i] = 1.;
    }
    let mut start = 0;
    for &size in sizes.iter().cycle() {
        let end = (start + size).min(pcm.len());
        audio
            .process(&pcm[start..end], 10000 + start as u64)
            .unwrap();
        start = end;
        if start == pcm.len() {
            break;
        }
    }
    let mut buf = [Onset::default(); 1];
    let mut events = Vec::new();
    let snapshot = loop {
        let (s, n) = reader.read(&mut buf);
        if n == 0 {
            break s;
        }
        events.push(buf[0]);
    };
    assert_eq!(events.len(), impulses.len());
    for (event, i) in events.iter().zip(impulses) {
        let delay = event.frame - 10000 - i as u64;
        assert!(delay < 256);
    }
    (snapshot, events)
}

#[test]
fn sample_clock_is_independent_of_block_boundaries() {
    for rate in [44100, 48000] {
        let (reference, events) = run(rate, &[256]);
        for sizes in [&[64][..], &[128], &[512], &[1, 173, 512, 27, 405]] {
            let (s, e) = run(rate, sizes);
            assert_eq!(e, events);
            assert_eq!(s.spectrum, reference.spectrum);
            assert_eq!(s.attack, reference.attack);
            assert_eq!(s.end_frame, Some(18192));
        }
    }
}

#[test]
fn reset_invalidates_unread_events_and_history() {
    let (mut audio, mut reader) = Analyzer::new(44100, 1, 2048).unwrap();
    audio.process(&[1.; 2048], 123).unwrap();
    audio.reset();
    let mut out = [Onset::default(); 4];
    assert_eq!(
        reader.read(&mut out),
        (
            Snapshot {
                generation: 1,
                ..Default::default()
            },
            0
        )
    );
    let silence = audio.process(&[0.; 2048], 0).unwrap();
    assert_eq!(
        silence,
        Snapshot {
            generation: 1,
            end_frame: Some(2048),
            ..Default::default()
        }
    );
    assert_eq!(reader.read(&mut out), (silence, 0));
}

#[test]
fn stalled_reader_drops_newest_without_blocking_audio() {
    let (mut audio, mut reader) = Analyzer::new(48000, 1, 4096).unwrap();
    let mut block = [0.; 4096];
    block[0] = 1.;
    for i in 0..EVENT_CAPACITY + 3 {
        audio.process(&block, (i * 4096) as u64).unwrap();
    }
    let mut events = [Onset::default(); EVENT_CAPACITY];
    let (s, n) = reader.read(&mut events);
    assert_eq!(n, EVENT_CAPACITY);
    assert_eq!(s.dropped_onsets, 3);
    assert!(events.windows(2).all(|w| w[0].frame < w[1].frame));
}

#[test]
fn impulse_latency_across_all_hop_offsets() {
    for rate in [44100, 48000] {
        let (mut audio, mut reader) = Analyzer::new(rate, 1, 512).unwrap();
        let mut delays = [0; 128];
        for (offset, delay) in delays.iter_mut().enumerate() {
            audio.reset();
            let mut block = [0.; 512];
            block[offset] = 1.;
            audio.process(&block, 0).unwrap();
            let mut events = [Onset::default(); 2];
            let (snapshot, count) = reader.read(&mut events);
            assert_eq!(count, 1);
            assert_eq!(events[0].generation, snapshot.generation);
            *delay = events[0].frame - offset as u64;
            assert!(*delay < 256);
        }
        delays.sort_unstable();
        println!(
            "{rate} Hz impulse delay in frames: {}..={}",
            delays[0], delays[127]
        );
    }
}
