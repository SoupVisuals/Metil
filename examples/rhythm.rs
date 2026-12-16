//! Stream interleaved stereo f32le through the same analyzer as the visualizer.
use metil::{Analyzer, Onset};
use std::{
    env,
    fs::File,
    io::{BufReader, BufWriter, Read, Write},
};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut args = env::args().skip(1);
    let file = args
        .next()
        .ok_or("usage: rhythm <stereo.f32> [sample_rate]")?;
    let rate = args.next().map(|s| s.parse()).transpose()?.unwrap_or(48000);
    let file = File::open(file)?;
    let mut remaining = file.metadata()?.len();
    if !remaining.is_multiple_of(8) {
        return Err("incomplete stereo frame".into());
    }
    let mut input = BufReader::new(file);
    let mut out = BufWriter::new(std::io::stdout().lock());
    let (mut analyzer, mut reader) = Analyzer::new(rate, 2, 256)?;
    let mut first = 0;
    let mut count = 0;
    let mut buf = [0u8; 2048];
    let mut pcm = [0f32; 512];
    writeln!(out, "end_frame,bpm,confidence,beat_frame")?;
    while remaining > 0 {
        let n = remaining.min(buf.len() as u64) as usize;
        input.read_exact(&mut buf[..n])?;
        remaining -= n as u64;
        for (dst, bytes) in pcm.iter_mut().zip(buf[..n].as_chunks::<4>().0) {
            *dst = f32::from_le_bytes(*bytes);
        }
        analyzer.process(&pcm[..n / 4], first)?;
        let (s, _) = reader.read(&mut [Onset::default(); 4]);
        first += n as u64 / 8;
        let (bpm, confidence) = s.rhythm.map_or((0., 0.), |r| (r.bpm, r.confidence));
        let event = if s.beat_count != count {
            s.last_beat_frame.unwrap()
        } else {
            0
        };
        count = s.beat_count;
        writeln!(out, "{first},{bpm:.3},{confidence:.3},{event}")?;
    }
    out.flush()?;
    Ok(())
}
