"""Compare pulse timestamps one-to-one within 70 ms of Essentia ticks."""
import concurrent.futures
import json
from pathlib import Path
import subprocess
import tempfile
from calibrate import OUT, RATE
import csv
import statistics


def compare(data):
    ref = data["beats_s"]
    with tempfile.TemporaryDirectory() as tmp:
        pcm = Path(tmp) / "stereo.f32"
        subprocess.run(["ffmpeg", "-v", "error", "-i", data["path"], "-vn", "-ac", "2",
                        "-ar", str(RATE), "-f", "f32le", pcm], check=True)
        lines = subprocess.check_output(["target/release/examples/calibration", pcm], text=True)
    for mode in ("live", "local", "raw"):
        times = [int(line.split()[1])/RATE for line in lines.splitlines() if line.startswith(mode)]
        errors = []
        i = 0
        for t in times:
            while i < len(ref) and ref[i] < t - .070:
                i += 1
            if i < len(ref) and ref[i] <= t + .070:
                errors.append((t-ref[i])*1000)
                i += 1
        yield [Path(data["path"]).name, mode, round(data["bpm"], 1), round(data["confidence"], 2),
               len(ref), len(times), len(errors), round(2*len(errors)/max(1,len(ref)+len(times)),3),
               round(statistics.median(errors),1) if errors else "", json.dumps(times), data["sha256"],
               round(statistics.median(map(abs,errors)),1) if errors else ""]


if __name__ == "__main__":
    index = json.loads((OUT / "index.json").read_text(encoding="utf8"))
    data = [d for d in index if "beats_s" in d]
    with concurrent.futures.ThreadPoolExecutor(4) as pool, (OUT/"scores.tmp").open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        writer.writerow("file mode bpm confidence reference pulses matches f1 median_ms times_s sha256 median_abs_ms".split())
        for rows in pool.map(lambda d: list(compare(d)), data):
            writer.writerows(rows)
            f.flush()

    (OUT/"scores.tmp").replace(OUT/"scores.csv")
