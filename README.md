<div align="center">
  <img src="assets/readme/banner.svg" alt="Metil by padej_ — Real-time music analysis for visuals" width="900">
</div>

Metil turns a stream of audio samples into timing and level data for games, music players, and visualizers. Feed it PCM from your audio callback and read the latest spectrum, beat phase, and onset events on the render thread.

## Features

- Drive an equalizer with 32 frequency bands, or follow the bass, midrange, and treble separately.
- Trigger effects on audible attacks. Use tempo, beat phase, and confidence to control how strongly those effects land.
- Inspect a missed flash in the Windows visualizer while the music keeps playing.
- Reuse analysis when a track repeats. The system audio cache keeps a bounded history and never writes captured PCM to disk.
- Color the scene with six mood palettes. Optional local MERT inference adds valence and arousal estimates.

## Quick Start

Use a Rust toolchain that supports the 2024 edition. Run commands from the repository root.

### See the visualizer on Windows

The visualizer uses GPUI and Direct3D 11. Start with the silent demo to check the graphics without setting up audio capture or downloading a model.

```sh
cargo run --manifest-path visualizer/Cargo.toml -- --demo
```

The spectrum should move to a synthetic 120 BPM signal. Select **Use system audio** and play music in another app. Metil listens to the default Windows output through WASAPI loopback. It accepts mono or stereo `float32` at 44.1 or 48 kHz and falls back to the demo if capture is unavailable.

![Metil spectrum with glowing particles and audio diagnostics](visualizer/orbs.png)

### Try the Rust library

Run `cargo test --lib` to check the core. If the repositories are siblings, run `cargo add --path ../metil` from your host project's directory. The host owns capture and playback.

```rust
use metil::{Analyzer, Onset};

fn main() -> Result<(), metil::Error> {
    let (mut audio, mut render) = Analyzer::new(48_000, 2, 512)?;
    let mut events = [Onset::default(); 16];

    // Feed 256 interleaved stereo frames from the audio callback.
    let pcm = [0.0_f32; 512];
    audio.process(&pcm, 0)?;

    // Read the snapshot and drain pending attacks on the render thread.
    let (snapshot, count) = render.read(&mut events);
    assert_eq!(snapshot.end_frame, Some(256));
    assert!(events[..count].is_empty());
    Ok(())
}
```

Pass the previous `end_frame` as the next block's starting position. Call `audio.reset()` after a seek or discontinuity.

## Documentation

- [Host integration](docs/integration.md) covers the Rust API, [C ABI](include/metil.h), [Java 25 FFM bindings](java/Metil.java), and RenderTest.
- [Visualizer guide](docs/visualizer.md) explains the controls, Sync diagnostics, mood radar, and cache limits.
- [Testing and beat calibration](docs/calibration.md) explains the [rhythm example](examples/rhythm.rs), replay tests, Essentia comparisons, and Optuna trials.
- The [development plan](PLAN.md) outlines the roadmap in Russian.

## Configuration

Pass one mode after `cargo run --manifest-path visualizer/Cargo.toml --`. Omit the separator and mode to start with system audio.

| Mode | What happens |
| --- | --- |
| `--demo` | Generate a silent test signal. |
| `--play FILE` | Decode a local track with FFmpeg, analyze it, and start playback. |
| `--cache-only FILE` | Prepare the stereo 48 kHz analysis cache without playback or MERT inference. Requires FFmpeg. |

On Windows x64, run `.\scripts\setup-mood.ps1` in PowerShell to install the optional model and runtime. Review the [model terms](docs/visualizer.md#optional-mood-model) before distributing the weights.

| Setting | Effect |
| --- | --- |
| `METIL_MEMORY_ONLY=1` | Skip disk reads and writes for the system audio cache. |
| `METIL_NO_MERT=1` | Use the spectral mood estimate even when model files are present. |
| Cargo feature `cache` | Enable track analysis, serialization, and position lookup in the library. |
| Cargo feature `tuning` | Expose tracker parameters for calibration experiments. |

## Architecture

The [Rust core](src/lib.rs) produces an `rlib` and a `cdylib`. A triple buffer gives the renderer the newest snapshot, while a separate queue preserves up to 256 onset events between reads. This lets a slower render loop catch short attacks even when it skips intermediate snapshots.

The [Windows host](visualizer/src/main.rs) connects [system capture](visualizer/src/capture.rs) or [local playback](visualizer/src/player.rs) to the same renderer. Background workers refine beat grids and estimate mood. The [Sync logic](visualizer/src/sync.rs) decides which attacks trigger a flash.

## Performance

A recorded Windows x64 run measured processing time per 256-frame stereo block at 48 kHz on an Intel Core i5-10400 with Corretto 25.0.3 and a Rust 1.99.0 release build.

| Java input | p50 | p95 | p99 |
| --- | ---: | ---: | ---: |
| `float[]` | 17.2 µs | 20.3 µs | 24.5 µs |
| `MemorySegment` | 17.2 µs | 28.5 µs | 33.3 µs |

Each path ran for 2,500 warm-up blocks and 10,000 measured blocks. Capture, signal generation, HUD integration, and rendering were outside the timed region. See the [full benchmark conditions](docs/integration.md#java-benchmark) or run `cargo run --release --bin metil-bench` for a separate Rust-only measurement.
