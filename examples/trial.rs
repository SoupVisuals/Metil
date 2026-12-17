//! Measure the actual stream tracker on cached 44.1 kHz stereo f32 PCM.
use metil::{Analyzer, Onset, Tuning};
use std::time::Instant;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut args = std::env::args().skip(1);
    let mut param = || args.next().expect("missing parameter").parse::<f32>();
    let tuning = Tuning {
        treble: param()?,
        kick_ratio: param()?,
        low_weight: param()?,
        phase_gain: param()?,
        tempo_gain: param()?,
        coast: param()?,
        tolerance: param()?,
        switch: param()?,
    };
    for path in args {
        let data = std::fs::read(path)?;
        let pcm: Vec<_> = data
            .as_chunks::<4>()
            .0
            .iter()
            .copied()
            .map(f32::from_le_bytes)
            .collect();
        let (mut audio, mut reader) = Analyzer::new(44100, 2, 256)?;
        audio.set_tuning(tuning);
        let mut count = 0;
        let mut costs = Vec::new();
        let mut beats = Vec::new();
        for (i, block) in pcm.chunks(512).enumerate() {
            let start = Instant::now();
            let s = audio.process(block, (i * 256) as u64)?;
            costs.push(start.elapsed().as_nanos());
            reader.read(&mut [Onset::default(); 4]);
            if s.beat_count != count {
                beats.push(s.end_frame.unwrap());
                count = s.beat_count;
            }
        }
        costs.sort_unstable();
        println!(
            "[{},{},{beats:?}]",
            costs[costs.len() / 2],
            costs[costs.len() * 99 / 100]
        );
    }
    Ok(())
}
