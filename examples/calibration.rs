//! Emit live publication times and local player beat positions for scripts/score.py.
use metil::{
    Analyzer, Onset,
    cache::{HOP, Track},
};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let raw = std::fs::read(std::env::args_os().nth(1).unwrap())?;
    let pcm: Vec<_> = raw
        .as_chunks::<4>()
        .0
        .iter()
        .copied()
        .map(f32::from_le_bytes)
        .collect();
    let rate = 44100;
    for (label, (mut analyzer, mut reader)) in [
        ("live", Analyzer::new(rate, 2, HOP)?),
        ("raw", Analyzer::for_context(rate, 2)?),
    ] {
        let mut count = 0;
        for (i, block) in pcm.chunks(HOP * 2).enumerate() {
            let s = analyzer.process(block, (i * HOP) as u64)?;
            reader.read(&mut [Onset::default(); 2]);
            if s.beat_count != count {
                println!("{label} {}", s.end_frame.unwrap());
                count = s.beat_count;
            }
        }
    }
    let mut track = Track::analyze(&pcm, rate, 2)?;
    track.refine_context()?;
    let mut count = 0;
    for first in (0..pcm.len() / 2).step_by(HOP) {
        let s = track
            .at(((first + HOP).min(pcm.len() / 2) - 1) as u64)
            .unwrap();
        if s.beat_count != count {
            println!("local {}", s.last_beat_frame.unwrap());
            count = s.beat_count;
        }
    }
    Ok(())
}
