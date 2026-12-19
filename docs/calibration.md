# Testing and beat calibration

[Back to Metil](../README.md) · [Visualizer diagnostics](visualizer.md#inspect-a-missed-flash)

Run the checks from the repository root. The core tests include the Rust example in the README. The visualizer uses its own Cargo manifest and requires Windows.

```sh
cargo test --release --all-features -- --nocapture
cargo clippy --all-targets --all-features -- -D warnings
cargo run --release --bin metil-bench
cargo test --manifest-path visualizer/Cargo.toml
cargo test --manifest-path visualizer/Cargo.toml sync::benchmark -- --nocapture
```

The [Rust benchmark](../src/main.rs) times `process` including publication on synthetic stereo input. It runs 1,024 warm-up blocks and 10,000 measured blocks per case. Times are in microseconds. A miss means the block took at least 2 ms or at least the duration of the block. The benchmark excludes reading, capture, Java FFM, and rendering.

## Inspect a local track

Install FFmpeg on `PATH`. The [rhythm example](../examples/rhythm.rs) reads stereo PCM in 256-frame blocks. The example below replaces `target/check.f32` and `target/beats.csv`.

```powershell
cargo build --release --example rhythm
$track = (Get-ChildItem music -Filter *.mp3 -File | Select-Object -First 1).FullName
ffmpeg -v error -i $track -vn -ac 2 -ar 48000 -f f32le -y target/check.f32
target/release/examples/rhythm.exe target/check.f32 48000 | Set-Content target/beats.csv -Encoding ascii
```

Each CSV row represents a block. A zero `bpm` means there is no estimate. A zero `beat_frame` indicates no new beat. Divide frame indices by the sample rate for seconds.

For a half-time and phase regression, supply the 251.4-second recording at `music/Mockingbird.mp3`.

```sh
cargo test --release --features cache --test context mockingbird -- --ignored --nocapture
```

The test compares streaming and refined local results with an 84.6 BPM grid at two input levels and both supported sample rates. The stream accumulates 16 intervals to examine alternating accents. Local analysis can use later beats to refine the intro.

## Check system audio replay

`offline_replay_with_chime` checks replay at 44.1 and 48 kHz without output. The following optional Windows test **plays audio**. Install FFmpeg and the [mood model](visualizer.md#optional-mood-model), provide `music/Careful Now.mp3`, and pause other audio. Expect two seconds of silence and 33 seconds of music with a seek and a short chime. The system cache stays in RAM.

```powershell
cmd.exe /c "set METIL_MEMORY_ONLY=1&& set METIL_PLAY_TEST=1&& cargo test --manifest-path visualizer/Cargo.toml wasapi_replay -- --ignored --nocapture"
```

Once a second, the log compares MERT labels from the original samples and the Windows mix. Agreement measures consistency between input paths. It does not measure emotional accuracy.

## Generate reference beats

Install Node.js, Python 3.10+, FFmpeg, and FFprobe on `PATH`. Choose folders containing music you can use. Reference data stays under the ignored `music/calibration` directory.

```powershell
npm.cmd install --prefix target/ess-js --ignore-scripts essentia.js@0.1.3
python -X utf8 scripts/calibrate.py music "$HOME\Music"
cargo build --release --features cache --example calibration
python -X utf8 scripts/score.py
python -m unittest discover -s scripts
```

[Calibration](../scripts/calibrate.py) records paths, SHA-256 hashes, and skip reasons in `index.json`. It skips audio shorter than ten seconds and MP4 files without audio. [Essentia.js](../scripts/essentia.cjs) runs RhythmExtractor2013 in multifeature mode on a 44.1 kHz mono mix. Each unique recording gets a reusable JSON file named by its hash. Source audio stays intact.

- `beats_s` contains beat times in seconds. `local_bpm`, `strength`, and `jitter_ms` align with those times. Tempo and RMS interval variation use up to eight intervals. Strength is the largest positive spectral flux within 50 ms.
- `onsets_s` contains Essentia OnsetRate events. `rms` and `flux` use the `hop_ms` interval.
- [Scoring](../scripts/score.py) records 44.1 kHz stereo results in `scores.csv`. The `live` mode measures publication in 256-frame blocks. The `local` mode uses positions after `Track::refine_context`. The `raw` mode reports results before online correction.

### Interpret scores

Each beat can match once. The scorer matches in time order independently at ±70 ms and ±30 ms. Columns ending in `_30` use the narrower window. F1 is twice the number of matches divided by the combined number of detected and reference beats.

| Field | Interpretation |
| --- | --- |
| `missed`, `extra` | Unmatched reference beats and extra Metil pulses. |
| `median_ms` | Positive values indicate late Metil events among matches. |
| `median_abs_ms`, `p95_abs_ms` | Absolute timing error among matches. The 95th percentile uses one-based rank ⌈0.95 × N⌉. |
| `capture_s` | Time from file start to the first Metil pulse in the first four consecutive matches with no extra or missing events. Blank if no run qualifies. |

Compare `times_s` with `beats_s` whenever F1 is low. Matched-event timing hides misses and large phase offsets. Automatic references can be wrong on syncopation and tempo changes. Playback decisions never use reference beats. Measurements exclude hardware and display latency.

## Understand tempo changes

The [tracker](../src/music.rs) searches roughly 60–180 BPM using bass hits, clicks, and synchronized high-frequency rises. Vocals or bass notes can resemble beats. Unsupported predictions can last 2.5 periods, or up to 12 with high confidence and continuing high-band activity. Confidence decays. Half-time and double-time errors remain possible.

- Support comes from the last 16 pulses. With weak support, a tempo change needs two consistent estimates on different attacks. Over 24 intervals the tracker compares groups of two and three, allowing a switch on a shared beat.
- The [short grid search](../src/music/grids.rs) checks up to six candidates per attack, including half-beat shifts, period ratios 2, ½, 3/2 and 2/3, and recent intervals. A switch usually needs three intervals, or four for nearby or related tempos. It allows 18 ms error and needs confirmation on the previous attack. The first new pulse is suppressed within 240 ms of the old beat. Unrelated tempos can tolerate one missed attack with a penalty. After losing lock, two equal intervals can signal a slowdown.
- For muted highs, a fallback looks for simultaneous growth near 700–1,400 Hz with upper partials above 2 kHz to reduce vocal triggers. The primary grid takes precedence. Strong highs disable the fallback for four seconds. Reset clears both histories.
- [Streaming autocorrelation](../src/music/correlation.rs) tracks maximum flux every 512 frames over eight seconds. It updates about four times per second across roughly 60–184 BPM using fixed storage. A switch needs four consistent estimates, weak support for the old grid, and attacks within 32 ms at four of the last six proposed positions. After a short gap it also requires proximity to the previous tempo. Local preanalysis skips this step.
- [Context refinement](../src/cache/context.rs) checks periodic RMS drift with a 512-frame hop outside the audio thread. It runs on tracks from 40 seconds to 131,072 blocks of 256 frames. A stable grid, weak periodicity, or insufficient support skips correction.

## Tune thresholds

Run `python -X utf8 scripts/tune.py` after scoring. The [threshold sweep](../scripts/tune.py) uses 16 intervals and holds out tracks whose first eight hexadecimal SHA-256 digits form an integer divisible by four. Its simplified mono RMS model uses a 10 ms step. Check recommendations against `live` scores because the stereo tracker runs every 128 frames and can reject tempo doubling. The sweep leaves source files unchanged.

For [Optuna](../scripts/optimize.py), keep the indexed MP3 files available and install `uv`. Decoded stereo uses about 21 MB per minute under `target`. The `tuning` feature is off by default.

```powershell
python -m venv target/optuna
uv pip install --python target/optuna/Scripts/python.exe optuna==5.1.0
cargo build --release --features tuning --example trial
target/optuna/Scripts/python.exe -X utf8 scripts/optimize.py --trials 16 --seconds 0 --seed 1702
```

The search verifies hashes, uses the same holdout split, and feeds 256-frame stereo blocks at 44.1 kHz to the Rust tracker. Positive `--seconds` limits training excerpts. Final evaluation uses whole tracks. The objective averages F1 at both tolerances and subtracts a quarter of the mean per-track F1 loss at ±70 ms. Improvements cannot cancel individual losses in that penalty.

`music/calibration/optuna-1702.json` records settings, versions, hashes, groups, trials, regressions, and timing. Repeating a seed replaces its report. Defaults remain unchanged. Check the 48 kHz budget separately with `metil-bench`.

## Check meter and downbeats

[Meter detection](../visualizer/src/meter.rs) compares accents and midrange changes over three bars. The Sync panel shows the estimated meter or `--`. For 6/8, Metil checks for six pulses or two beats subdivided into triplets. A repeated bass accent on the fourth eighth note helps separate 6/8 from 3/4. A change in grouping can retain phase for up to three bars with evidence of triple subdivision. Bass growth in the first 90 ms refines an attack without another flash.

An attack on the downbeat can launch a wave. A spectral change or returning section can strengthen a phrase opening. Three strong entries 16 or 32 beats apart support 4/4. [Local analysis](../visualizer/src/meter/context.rs) checks bass and RMS entries before playback. It follows the inferred phase through one further interval, allows two brief confidence dips, and stops on a missing beat or interval deviation over 10%. The stream wins phase conflicts. A wave needs an attack within 85 ms after the confirmed beat. This refinement leaves cache contents, audio, and ordinary flash times unchanged.

```sh
cargo test --manifest-path visualizer/Cargo.toml rendered_bars_from_pcm -- --nocapture
cargo test --manifest-path visualizer/Cargo.toml meter:: -- --include-ignored --nocapture
```

The first test generates 16 bars each of 3/4, 4/4, and 6/8. It checks streaming and cached PCM at both sample rates with a simulated 60 FPS renderer. Meter checks start after five bars. Waves must match bar starts within 1/12 second without duplicates.

The second command also needs the Maddix recording in [bars.json](../tests/bars.json), `music/Careful Now.mp3`, and `music/Rob tone - Chill Bill.mp3`. It tests the first 50 seconds of Maddix at 30, 60, and 120 FPS and both rates. Reference entries come from RMS, with bars interpolated at 155 BPM and no listening verification. Matching is one-to-one within ±100 ms. The other tracks check for duplicate waves and waves without attacks.
