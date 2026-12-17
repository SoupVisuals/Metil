"""Compare ordered pulse timestamps one-to-one with Essentia ticks."""
import concurrent.futures
import csv
import json
from math import ceil
from pathlib import Path
import statistics
import subprocess
import tempfile

from calibrate import OUT, RATE


def metrics(ref, times, tolerance_ms):
    errors = []
    i = streak = 0
    capture = None
    for j, t in enumerate(times):
        # Allow for floating-point subtraction at the inclusive boundary.
        limit = tolerance_ms / 1000 + 1e-10
        while i < len(ref) and ref[i] < t - limit:
            i += 1
            streak = 0
        if i == len(ref) or ref[i] > t + limit:
            streak = 0
            continue
        errors.append((t - ref[i]) * 1000)
        i += 1
        streak += 1
        if streak == 4 and capture is None:
            capture = round(times[j - 3], 4)

    n = len(errors)
    absolute = sorted(map(abs, errors))
    return {
        "matches": n,
        "f1": round(2 * n / max(1, len(ref) + len(times)), 3),
        "median_ms": round(statistics.median(errors), 1) if n else "",
        "median_abs_ms": round(statistics.median(absolute), 1) if n else "",
        "missed": len(ref) - n,
        "extra": len(times) - n,
        "p95_abs_ms": round(absolute[ceil(.95 * n) - 1], 1) if n else "",
        "capture_s": capture,
    }


def compare(data):
    ref = data["beats_s"]
    with tempfile.TemporaryDirectory() as tmp:
        pcm = Path(tmp) / "stereo.f32"
        subprocess.run(["ffmpeg", "-v", "error", "-i", data["path"], "-vn", "-ac", "2",
                        "-ar", str(RATE), "-f", "f32le", pcm], check=True)
        lines = subprocess.check_output(["target/release/examples/calibration", pcm], text=True)
    for mode in ("live", "local", "raw"):
        times = [int(line.split()[1])/RATE for line in lines.splitlines() if line.startswith(mode)]
        yield dict(file=Path(data["path"]).name, mode=mode, bpm=round(data["bpm"], 1),
                   confidence=round(data["confidence"], 2), reference=len(ref), pulses=len(times),
                   times_s=json.dumps(times), sha256=data["sha256"], **metrics(ref, times, 70),
                   **{k + "_30": v for k, v in metrics(ref, times, 30).items()})


if __name__ == "__main__":
    index = json.loads((OUT / "index.json").read_text(encoding="utf8"))
    data = [d for d in index if "beats_s" in d]
    fields = "file mode bpm confidence reference pulses matches f1 median_ms times_s sha256 median_abs_ms".split()
    keys = metrics([], [], 70)
    fields.extend(k for k in keys if k not in fields)
    fields.extend(k + "_30" for k in keys)
    with concurrent.futures.ThreadPoolExecutor(4) as pool, (OUT/"scores.tmp").open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for rows in pool.map(lambda d: list(compare(d)), data):
            writer.writerows(rows)
            f.flush()

    (OUT/"scores.tmp").replace(OUT/"scores.csv")
