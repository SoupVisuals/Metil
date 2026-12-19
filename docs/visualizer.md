# Windows visualizer

[Back to Metil](../README.md) · [Testing and calibration](calibration.md)

The GPUI window renders a 32-band equalizer, a bass wave, and particles with Direct3D 11. Run commands from the repository root.

## Choose an input

```powershell
cargo run --manifest-path visualizer/Cargo.toml
```

**System audio** follows the default Windows output through WASAPI loopback. The mix includes browser tabs, notifications, and other apps. Use mono or stereo float32 at 44.1 or 48 kHz. If capture fails, Metil falls back to the demo.

**Play demo** runs a silent, synthetic 120 BPM signal that changes timbre every four seconds. Use **Use system audio** to return to capture. Pass `-- --demo` to start in demo mode.

For local files, install FFmpeg on `PATH` and put an MP3 in `music`. The example picks the first file. Replace `$track` with an absolute path to choose another file.

```powershell
$track = (Get-ChildItem music -Filter *.mp3 -File | Select-Object -First 1).FullName
cargo run --manifest-path visualizer/Cargo.toml -- --play $track
```

**Replay** restarts the decoded track from memory. Reopening a track decodes the audio again and reuses compatible analysis. Local playback keeps up to 512 MiB of decoded PCM in memory. To prepare the stereo 48 kHz cache without playback, run the following with the same `$track`.

```powershell
cargo run --manifest-path visualizer/Cargo.toml -- --cache-only $track
```

## Read the scene

The [equalizer](../visualizer/src/spectrum.hlsl) runs from low to high frequencies. The lower wave follows bass even while the header shows `-- BPM`. An attack lights the crest. Sustained notes stretch its reflection. **BASS** measures the first four FFT bands relative to the recording level.

**FX on / FX off** toggles the background particles. Nearby band energy lights the [orbs](../visualizer/src/orbs.hlsl). Three layers of [sparks](../visualizer/src/sparks.hlsl) accelerate on beats and return to their base speed. Cached rises in bass and energy can slow and gather the sparks up to a second in advance. Windows reduced motion keeps the background stationary and suppresses downbeat waves.

Flashes require a spectral attack. The beat grid weights an attack at 100% within 70 ms of a beat and at 68% between beats. Flashes work before tempo lock. Tempo and the decay of bass and RMS affect their duration. Strong notes can resemble drums.

## Inspect a missed flash

Click a peak in the **Sync** chart. The white cursor selects a frame in the last three seconds of audio. While **HELD**, inspect neighboring frames without pausing the music, scene, mood, or performance monitor. **Resume** returns to live data. The **Sync** button in the header swaps the mood radar for **Transients**.

| Display | What to check |
| --- | --- |
| Signal | RMS, peak, band levels in dB, tempo, meter, confidence, phase, and dropped onset events. |
| Attack | Kick, Snare, Hat and Click are weighted responses. The strongest must reach 0.14. One sound may activate several detectors. |
| Locked | A red attack was blocked by a preceding flash. The usual 105 ms lock can shorten to 45 ms after a weak offbeat flash or 65 ms for a strong broadband attack near a beat. |
| Last | Latest attempt over threshold, including blocked attempts. Release shows decay time and Bar wave marks a downbeat effect. |
| Beat and Flash | Compare grid pulses with actual flash commands. Negative Flash − beat means the effect led the beat. This uses the audio clock and excludes display and speaker latency. |
| Transients | Rise is amplitude growth, Gate is its adaptive threshold, and Score is normalized excess. A Body rise alone cannot trigger Snare without enough Noise. Brief peaks can fall between UI frames. |
| Essentia | Reference beats from `references.json` appear for annotated local files opened with `--play`. System capture has no file path. Refresh annotations after replacing a track. |

**Burst** looks for relative increases in two groups of at least three bands when RMS variation stays below 20% of the mean with 550 ms smoothing. Falling highs reduce the score. Its logarithmic gate drops from 0.32 to 0.075 between 25 ms before and 45 ms after a beat at confidence of at least 70%. Click takes the maximum of Burst and weighted Wide. Last identifies the source.

The diagnostics move to the right at widths of at least 840 logical pixels and aspect ratios of at least 1.65. Scroll when space is tight. Header charts show 20 seconds in 500 ms intervals. Gaps mean no samples. Narrow windows keep the primary timing chart.

- **ANALYSIS** measures mean block time including live analysis, fingerprint matching, and result selection. It excludes queueing, background refinement, and rendering. Demo timing excludes signal generation.
- **LOOKUP** measures local snapshot lookup by playback position. **P99** is the 99th percentile of the selected operation in the latest interval.
- **BEAT CONF** indicates tracker confidence. **FPS** measures GPUI window updates.

## Optional mood model

On Windows x64, run the [setup script](../scripts/setup-mood.ps1) once from the repository root.

```powershell
.\scripts\setup-mood.ps1
```

It verifies SHA-256 hashes and installs [MERT Music Emotion INT8](https://huggingface.co/huyleit/mert-v1-95m-music-emotion-int8) and [ONNX Runtime 1.23.2](https://pypi.org/project/onnxruntime/1.23.2/) in the ignored `models` directory. Copy this directory beside the executable when moving the app. Inference runs locally and offline. Set `$env:METIL_NO_MERT = '1'` before startup to disable it.

The project records Apache-2.0 for the derivative model, CC BY-NC 4.0 for [MERT-v1-95M](https://huggingface.co/m-a-p/MERT-v1-95M), and MIT for ONNX Runtime. Keep weights for noncommercial use until the upstream terms are clarified. The runtime distribution includes its license and third-party notices.

**MOOD ~** uses spectral brightness and intensity during the demo or while neural results are unavailable. **MERT+** shows valence (V, dark to positive) and arousal (A, calm to intense) on a 0–1 scale. Radar lengths show heuristic affinity scores for each category. The model provides no confidence estimate.

- Live capture collects three seconds before inference. A worker then analyzes the latest 3–4 seconds roughly once per second. Estimates stay in memory. A capture gap discards old results. Two songs can share a window during a seamless transition.
- Local playback prioritizes windows near the playhead and interpolates between one-second positions. It stores checksummed predictions in `.metil-cache/*.mert`. The model runs during playback. Cache-only mode prepares the base analysis.

### How the palette changes

The [estimator](../visualizer/src/mood.rs) starts with 60% model arousal and 40% spectral activity. It samples spectral growth every 20 ms, including attacks above 2.5 kHz. Activity initially adjusts V by up to 0.06 in either direction. Sustained low-energy passages can lift V toward 0.42. Soft midrange notes with little bass give the model's low energy estimate more weight. A strong, active bass with few pitch changes can reduce V by up to 0.26. Repetitive, subdued accompaniment pulls both scores toward the center.

Metil takes a median over up to five windows. Two consistent, pronounced estimates can confirm a change sooner at the live edge. Files can use future context. The [radar](../visualizer/src/radar.rs) smooths both values more strongly near the center.

| Mood | Palette | Decision after smoothing |
| --- | --- | --- |
| Neutral | Frost | Inside the ellipse centered at (0.50, 0.50) with radii 0.12 for V and 0.09 for A. |
| Playful | Lemonade | Outside Neutral, a recurring short motif with 0.22 < A < 0.82 and sufficiently positive V takes priority. |
| Upbeat | Sunset | At A ≥ 0.50, the V threshold rises linearly from 0.50 to 0.57 as A reaches 0.70 and stays there. |
| Tense | Charcoal and gold | A ≥ 0.50 and V below the Upbeat threshold. |
| Calm | Lagoon | At A ≤ 0.40, start at V ≥ 0.34. Stay Calm until V falls below 0.32. |
| Melancholy | Orchid | Below the initial Calm threshold, stay Melancholy until V reaches 0.38. All three low-energy thresholds converge linearly to 0.50 as A rises from 0.40 to 0.50. |

Playful needs at least three supporting windows out of nine, including one within four steps. V must exceed both 0.43 and the baseline valence split plus 0.04. The baseline rises from 0.36 at A ≤ 0.40 to 0.50 at A = 0.50, then follows the Upbeat threshold. Detection considers the full envelope and peaks from 258 to 1,992 Hz, including gaps and pitch changes in fast motifs. Bass hits alone can be rejected.

A new category normally needs 0.2 seconds of confirmation. A lead below 7.5% of full scale or a V/A displacement below 0.14 extends that to 2.5 seconds. The raw and smoothed categories must agree. A change updates the reading, highlighted axis, label, and target gradient together. The first neural estimate replaces the spectral guess immediately. Missing neural results are held for up to 1.2 seconds.

## System audio cache

**System · cached** means the current mix matches a known fragment, possibly in RAM. Metil smooths the matching fraction over 160 ms, turns the indicator on at 80%, and clears it below 30% or on a capture gap. Silence or a 150 ms data gap stops beat display. Other apps can keep the mix active.

| Storage | Limit and policy at 48 kHz |
| --- | --- |
| Recent RAM | 28,672 completed blocks, about 153 seconds or 166 seconds at 44.1 kHz, plus the current fragment. |
| Sparse history | Every eighth fingerprint over another 262,144 blocks. This session-only index can recognize an earlier section of a long track. |
| Disk | 262,144 blocks per audio format, about 23 minutes or 59 MB. Less frequently repeated fragments leave first, then older ones. |

Fragments normally contain 2,048 blocks of 256 frames. A pause or gap can finish one after 64 blocks. Disk admission needs at least half a fragment and at least 256 repeated blocks, about 5.46 seconds for a full fragment. Sparse matching needs 12 consistent offsets plus attack and rhythm checks. WASAPI cannot identify content types. A repeated stream intro can qualify while beatless music may stay in RAM. Captured PCM is never saved.

Metil loads fingerprints at startup and fetches full analysis on demand. The [matcher](../visualizer/src/system_cache.rs) compares three blocks of RMS changes with 1% gain-ratio tolerance. Seeking, re-encoding, speed changes, effects, and overlapping audio can break a match. Live levels, spectrum, and attacks always follow the current mix. A matching grid supplies beat timing. Spectral estimates mix 70% context with 30% live data when both exist.

After eight matched blocks, a lost match can hold the previous BPM for up to eight blocks (43 ms) if the live estimate differs by more than 10%. Phase and events immediately follow live analysis. A gap cancels the hold. Continuous fragments or 32 matching blocks at a known edge can link timelines. Ambiguous links are excluded. Background refinement uses the matched fragment and at most two linked neighbors. It can restore earlier beats from saved attacks, compare half-time grids, and fill gaps using neighboring tempo and phase.

Set `$env:METIL_MEMORY_ONLY = '1'` before launch to skip system cache disk access. To clear it, close Metil and remove the relevant format directory under `%LOCALAPPDATA%\Metil\system-cache`.

## Local cache and invalidation

Local files use `.metil-cache` beside the track, independently of system capture. Metil refines the grid on each open. The [cache API](../src/cache.rs) requires `--features cache`. Call `Track::analyze`, `write`, `read`, and `refine_context` off the audio thread. Use `analyze_context` for linked tracks. The host handles fingerprint matching.

Each `.bin` header records format and analysis versions, a 32-byte key, sample rate, channel count, and PCM length. The player uses the source file's BLAKE3 digest. Little-endian records use 204 bytes per 256 frames followed by a BLAKE3 checksum. `Track::at(frame)` returns a snapshot in constant time. `Track::onsets(start, end)` returns the attacks in the half-open frame interval. Incompatible or damaged files are rebuilt.

The [build script](../visualizer/build.rs) fingerprints the source. The [manifest](../visualizer/src/manifest.rs) invalidates `.bin` after core changes, `.mert` after model code changes, both local types after player changes, and system fragments after capture changes. A missing or corrupt `manifest.json` causes matching cache files to be removed on the next open. To force a rebuild, close the app and remove only that manifest. Playback can continue without disk caching if cleanup fails. Cache-only mode reports an error.
