# Integrating Metil

[Back to Metil](../README.md) · [Calibration](calibration.md)

Build the library from the repository root with `cargo build --release --lib`. Rust callers use the `rlib`. C and Java callers load the native shared library, `target/release/metil.dll` on Windows. The host provides audio and owns the playback clock. ABI 1 leaves the samples unchanged.

## Streaming contract

Create an [Analyzer and Reader](../src/lib.rs) with the sample rate, channel count, and maximum frames per callback. See the [working example](../README.md#try-the-rust-library). Use normalized, finite, interleaved `f32` PCM at 44,100 or 48,000 Hz with one or two channels.

- On one writer thread, call `process` with complete frames. A stereo frame has two samples. The first frame index is arbitrary. Each later block starts at the previous exclusive `end_frame`. An invalid block leaves state unchanged.
- On a single reader thread, call `read` once per render frame. Process only `events[..count]`. The latest snapshot replaces older snapshots, but unread onsets stay queued. The queue holds 256 events. Overflow drops new events and increments `dropped_onsets`.
- Call `reset` on the writer after a seek or gap. It advances the generation, clears analysis history and the drop counter, and sets `end_frame` to `None` until the next block. Old events can occupy queue space until the next read. Check generation when reconciling previously saved data.

## Reading a snapshot

| Data | Interpretation |
| --- | --- |
| `peak`, `rms`, `energy` | Peak, RMS, and mean square across all channels in the latest block. |
| `spectrum` | 32 peak linear amplitudes from 20 Hz to 20 kHz. Bands are logarithmic with at least one FFT bin per band. The 2,048-frame Hann window advances by 512 frames and starts with zero padding. Channels combine by power. |
| `bass`, `mid`, `high` | Band groups split at 250 Hz and 4 kHz. |
| `attack`, `Onset` | Spectral growth measured every 128 frames with a 512-frame Hann window. An adaptive threshold separates attacks by about 40 ms or more. An event points to the last frame of its detection window. |
| `rhythm` | Optional BPM, beat phase from 0 to 1, and confidence. A beat can be predicted without an audible onset. |
| `beat_count`, `last_beat_frame` | Cumulative beats since reset and the latest beat position. Slow readers can recover the count but only the newest timestamp. |
| `mood` | Optional spectral brightness and intensity in the range 0–1. Unavailable during the first 650 ms and after the signal fades. The Windows host runs [MERT](visualizer.md#optional-mood-model) separately. |

The tracker measures RMS and peak every 128 frames. It raises internal sensitivity by up to 48× for quiet passages. After 250 ms below 0.0015 RMS, gain gradually returns to unity. Reset clears level history. This affects rhythm detection only. The PCM, reported levels, spectrum, attack strength, public onsets, and model input keep their original gain.

## C ABI

Use [metil.h](../include/metil.h) with the [native implementation](../src/ffi.rs). Check `metil_abi()` against `METIL_ABI` and check every status code.

1. Create a handle with `metil_create`. Keep buffers aligned, live, disjoint, and large enough for each call.
2. Pass the number of accessible floats as `samples` to `metil_process`. Pass the audio frame count separately. Use `metil_reset` for discontinuities.
3. Pass `sizeof(MetilSnapshot)` and `sizeof(MetilOnset)` to `metil_read`. Inspect the snapshot flags for optional values and `event_count` for the returned event count. A null event buffer is valid at zero capacity.
4. Stop writer and reader before calling `metil_destroy` exactly once. After `METIL_PANIC` stop both threads and destroy the handle.

## Java 25 and RenderTest

On Windows x64, point `JAVA_HOME` at a JDK 25 installation. Run the [PowerShell check](../scripts/check-java.ps1) from the repository root. It builds the release library, compiles the [FFM wrapper](../java/Metil.java), and runs a smoke test. Add `-Bench` for measurements.

```powershell
.\scripts\check-java.ps1
```

For your own host, pass `--enable-native-access=ALL-UNNAMED` and `-Dmetil.library=<absolute-library-path>` to Java. Use one writer for `process` and `reset`. On the reader, consume fields and events before the next `read`. Stop both threads before `close`.

For the optional Breeze3D comparison and RenderTest HUD, set `$rt` to your RenderTest checkout. This example also needs Python and the host's Gradle wrapper.

```powershell
$rt = 'D:\prog\RenderTest'
.\scripts\check-java.ps1 -RenderTest $rt -Bench
python scripts/render-overlay.py $rt
& "$rt\gradlew.bat" -p $rt -I "$PWD\java\rendertest\metil.gradle" "-PmetilRoot=$PWD" runClient
```

The [generator](../scripts/render-overlay.py) copies the HUD capture class into `target/render-overlay` and leaves the original sources intact. Regenerate it after source changes. Only builds using the [init script](../java/rendertest/metil.gradle) substitute the class. Add `-PmetilEnabled=false` for a control run.

Look for `[Metil] HUD using existing WASAPI capture`. If DLL loading fails or the format is unsupported, the host keeps its Java analyzer. All HUD consumers, including DeepFieldRenderer, share one MusicState. Attacks trigger flashes independently of BPM and phase.

## Java benchmark

Recorded on Windows x64, Intel Core i5-10400, Corretto 25.0.3, rustc 1.99.0 release. Times are microseconds per 256-frame stereo block at 48 kHz. The last column repeats the comparison with the execution order reversed.

| Input | p50 | p95 | p99 | Maximum | Reverse order p99 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Metil `float[]` | 17.2 | 20.3 | 24.5 | 69.1 | 26.7 |
| Metil `MemorySegment` | 17.2 | 28.5 | 33.3 | 281.6 | 33.9 |
| Breeze3D AudioAnalysis | 151.5 | 160.5 | 196.1 | 376.7 | 216.7 |

Each case used 2,500 warm-up blocks and 10,000 timed blocks. The same thread read results about 60 times per second. Both algorithms received the same input but performed different analyses. AudioAnalysis includes mid/side conversion. The array path includes copying to native memory. Signal generation, WASAPI, HUD adaptation, and drawing were excluded.

Across both recorded Metil runs at 44.1 and 48 kHz, fixed blocks of 64–512 frames and variable blocks had no queued event drops or processing overruns against the smaller of 2 ms and the block duration.
