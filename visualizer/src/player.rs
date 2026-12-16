//! Local file host. Only this path knows both track identity and playback position.
use anyhow::{Context, Result, ensure};
use cpal::traits::{DeviceTrait, HostTrait, StreamTrait};
use metil::{Snapshot, cache::Track};
use std::{
    fs,
    io::Read,
    path::Path,
    process::{Command, Stdio},
    sync::{
        Arc,
        atomic::{AtomicBool, AtomicU64, Ordering},
    },
    time::Instant,
};
use tempfile::NamedTempFile;

fn decode(path: &Path, rate: u32, channels: usize) -> Result<Vec<f32>> {
    let mut child = Command::new("ffmpeg")
        .args([
            "-nostdin",
            "-v",
            "error",
            "-xerror",
            "-protocol_whitelist",
            "file,pipe",
            "-i",
        ])
        .arg(path)
        .args([
            "-map",
            "0:a:0",
            "-vn",
            "-ac",
            &channels.to_string(),
            "-ar",
            &rate.to_string(),
            "-f",
            "f32le",
            "pipe:1",
        ])
        .stdout(Stdio::piped())
        .spawn()
        .context("Install FFmpeg to play local audio")?;
    // Hold the current track in memory for instant replay, never in the cache file.
    let mut pcm = Vec::<f32>::new();
    let mut stdout = child.stdout.take().unwrap();
    let mut block = [0_f32; 16384];
    let result = (|| -> Result<()> {
        loop {
            let bytes = bytemuck::cast_slice_mut(&mut block);
            let mut n = 0;
            while n < bytes.len() {
                let read = stdout.read(&mut bytes[n..])?;
                if read == 0 {
                    break;
                }
                n += read;
            }
            ensure!(n.is_multiple_of(4 * channels), "Truncated PCM");
            if n == 0 {
                break;
            }
            ensure!(
                pcm.len() + n / 4 <= 128 * 1024 * 1024,
                "Local playback supports up to 512 MiB of decoded audio"
            );
            pcm.extend_from_slice(&block[..n / 4]);
        }
        Ok(())
    })();
    drop(stdout);
    let status = child.wait()?;
    result?;
    ensure!(
        status.success() && !pcm.is_empty(),
        "FFmpeg could not decode the track"
    );
    Ok(pcm)
}

pub struct Prepared {
    mood_file: Option<std::path::PathBuf>,
    track: Track,
    pcm: Vec<f32>,
    hit: bool,
    buildup: Vec<f32>,
}

pub fn prepare(path: &Path, rate: u32, channels: usize, playback: bool) -> Result<Prepared> {
    ensure!(path.is_file(), "Track not found: {}", path.display());
    let mut hash = blake3::Hasher::new();
    hash.update_reader(fs::File::open(path)?)?;
    let key = hash.finalize();
    let dir = path.parent().unwrap_or(Path::new(".")).join(".metil-cache");
    let file = dir.join(format!("{}-{rate}-{channels}.bin", key.to_hex()));
    let mut pcm = if playback {
        decode(path, rate, channels)?
    } else {
        Vec::new()
    };
    let start = Instant::now();
    let disk = match crate::manifest::Cache::Local.prepare(&dir) {
        Ok(()) => true,
        Err(err) if playback => {
            eprintln!("Local cache disabled: {err}");
            false
        }
        Err(err) => return Err(err.into()),
    };
    let cached = disk
        .then(|| fs::read(&file).ok())
        .flatten()
        .and_then(|b| Track::read(&b, key.as_bytes(), rate, channels).ok())
        .filter(|t| !playback || t.frames() == (pcm.len() / channels) as u64);
    let hit = cached.is_some();
    let mut track = if let Some(track) = cached {
        track
    } else {
        if !playback {
            pcm = decode(path, rate, channels)?;
        }
        let track = Track::analyze(&pcm, rate, channels)?;
        let save = (|| -> Result<()> {
            if !disk {
                return Ok(());
            }
            let mut tmp = NamedTempFile::new_in(&dir)?;
            track.write(key.as_bytes(), &mut tmp)?;
            tmp.as_file().sync_all()?;
            tmp.persist(&file)?;
            Ok(())
        })();
        if let Err(err) = save {
            if !playback {
                return Err(err);
            }
            eprintln!("Cache write failed: {err}");
        }
        track
    };
    let buildup = track.refine_context()?;
    let frames = track.frames();
    println!(
        "{} in {:?}, {} frames, {} beats, first beat {:?} ms, {}",
        if hit { "Cache hit" } else { "Analyzed" },
        start.elapsed(),
        track.frames(),
        track.at(frames - 1).unwrap().beat_count,
        (0..frames)
            .step_by(256)
            .find_map(|f| track.at(f)?.last_beat_frame)
            .map(|f| f * 1000 / rate as u64),
        file.display()
    );
    Ok(Prepared {
        mood_file: disk.then(|| file.with_extension("mert")),
        track,
        pcm,
        hit,
        buildup,
    })
}

#[derive(Default)]
struct Clock {
    ready: AtomicBool,
    restart: AtomicBool,
    failed: AtomicBool,
    // Time of the first audible sample, relative to our monotonic clock.
    start_ns: AtomicU64,
    submitted: AtomicU64,
}

pub struct Player {
    model: Option<crate::mood::Local>,
    pub emotion: Option<crate::mood::Emotion>,
    _stream: cpal::Stream,
    clock: Arc<Clock>,
    track: Track,
    pub position: u64,
    epoch: Instant,
    preview: Vec<f32>,
    pub buildup: f32,
    pub hit: bool,
    pub rate: u32,
    pub name: String,
}

impl Player {
    pub fn open(path: &Path) -> Result<Self> {
        let device = cpal::default_host()
            .default_output_device()
            .context("No output device")?;
        let config = device.default_output_config()?;
        let rate = config.sample_rate();
        let channels = config.channels() as usize;
        ensure!(
            config.sample_format() == cpal::SampleFormat::F32
                && matches!(rate, 44100 | 48000)
                && matches!(channels, 1 | 2),
            "Expected mono/stereo f32 at 44.1 or 48 kHz"
        );
        let Prepared {
            mood_file,
            track,
            pcm,
            hit,
            buildup,
        } = prepare(path, rate, channels, true)?;
        let pcm = Arc::new(pcm);
        let model = crate::mood::Local::open(pcm.clone(), rate, channels, mood_file);
        let clock = Arc::new(Clock::default());
        let output = clock.clone();
        let error = clock.clone();
        let epoch = Instant::now();
        let mut pos = 0;
        let stream = device.build_output_stream(
            config.into(),
            move |dst: &mut [f32], info: &cpal::OutputCallbackInfo| {
                if !output.ready.load(Ordering::Acquire) {
                    dst.fill(0.);
                    return;
                }
                let restart = output.restart.load(Ordering::Acquire);
                if restart {
                    pos = 0;
                }
                if pos < pcm.len() {
                    let ts = info.timestamp();
                    let latency = ts.playback.duration_since(ts.callback);
                    let audible = (epoch.elapsed() + latency).as_nanos() as u64;
                    let offset = (pos / channels) as u64 * 1_000_000_000 / rate as u64;
                    output
                        .start_ns
                        .store(audible.saturating_sub(offset), Ordering::Release);
                    let n = dst.len().min(pcm.len() - pos);
                    dst[..n].copy_from_slice(&pcm[pos..pos + n]);
                    dst[n..].fill(0.);
                    pos += n;
                    output
                        .submitted
                        .store((pos / channels) as u64, Ordering::Release);
                    if restart {
                        output.restart.store(false, Ordering::Release);
                    }
                } else {
                    dst.fill(0.);
                }
            },
            move |err| {
                if err.kind() != cpal::ErrorKind::Xrun {
                    error.failed.store(true, Ordering::Release)
                }
            },
            None,
        )?;
        stream.play()?;
        Ok(Self {
            model,
            emotion: None,
            _stream: stream,
            clock,
            track,
            position: 0,
            preview: buildup,
            buildup: 0.,
            epoch,
            hit,
            rate,
            name: path
                .file_stem()
                .unwrap_or_default()
                .to_string_lossy()
                .into_owned(),
        })
    }
    pub fn upcoming(&self, lead: u32, count: u64) -> bool {
        let frame =
            (self.position + lead as u64 * self.rate as u64 / 1000).min(self.track.frames() - 1);
        self.track.at(frame).is_some_and(|s| s.beat_count > count)
    }
    pub fn replay(&mut self) {
        self.hit = true;
        self.clock.restart.store(true, Ordering::Release);
    }
    pub fn failed(&self) -> bool {
        self.clock.failed.load(Ordering::Acquire)
    }
    pub fn sample(&mut self) -> Snapshot {
        self.emotion = None;
        self.buildup = 0.;
        self.clock.ready.store(true, Ordering::Release);
        if self.clock.restart.load(Ordering::Acquire) {
            return Snapshot::default();
        }
        let submitted = self.clock.submitted.load(Ordering::Acquire);
        let start = self.clock.start_ns.load(Ordering::Acquire);
        let now = self.epoch.elapsed().as_nanos() as u64;
        if submitted == 0 || now < start {
            return Snapshot::default();
        }
        let frame = ((now - start) as u128 * self.rate as u128 / 1_000_000_000) as u64;
        let pos = frame.min(submitted);
        self.position = pos;
        self.buildup = self
            .preview
            .get(pos as usize / metil::cache::HOP)
            .copied()
            .unwrap_or_default();
        let snapshot = self.track.at(pos).unwrap_or_default();
        self.emotion = self.model.as_mut().and_then(|m| m.at(pos));
        snapshot
    }
}
