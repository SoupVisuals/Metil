"""Run from repository root after installing Essentia.js."""
import concurrent.futures
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile

OUT = Path("music/calibration")
OUT.mkdir(exist_ok=True)
RATE = 44100


def analyze(path):
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024*1024), b""):
            digest.update(chunk)
    key = digest.hexdigest()
    dest = OUT / (key + ".json")
    try:
        if dest.exists():
            data = json.loads(dest.read_text(encoding="utf8"))
            if "flux" in data:
                return dict(data, path=str(path))
        if path.suffix.lower() == ".mp4":
            audio = subprocess.check_output(["ffprobe", "-v", "error", "-select_streams", "a",
                                             "-show_entries", "stream=index", "-of", "csv=p=0", path])
            if not audio.strip():
                return dict(path=str(path), sha256=key, skip="no audio")
        with tempfile.TemporaryDirectory() as tmp:
            pcm = Path(tmp) / "stereo.f32"
            subprocess.run(["ffmpeg", "-v", "error", "-i", path, "-vn", "-ac", "2",
                            "-ar", str(RATE), "-f", "f32le", pcm], check=True)
            duration = pcm.stat().st_size / (8 * RATE)
            data = dict(path=str(path), sha256=key, duration_s=duration)
            if duration < 10:
                data["skip"] = "short"
            else:
                data.update(json.loads(subprocess.check_output(["node", "scripts/essentia.cjs", pcm])))
                dest.write_text(json.dumps(data, ensure_ascii=False), encoding="utf8")
            print(path.name, duration, data.get("bpm"), flush=True)
            return data
    except Exception as exc:
        print(path, exc, flush=True)
        return dict(path=str(path), error=str(exc))


if __name__ == "__main__":
    paths = [p for root in sys.argv[1:] for p in Path(root).rglob("*")
             if p.suffix.lower() in {".mp3", ".ogg", ".wav", ".mp4", ".flac", ".m4a"}]
    with concurrent.futures.ThreadPoolExecutor(4) as pool:
        results = list(pool.map(analyze, paths))
    (OUT / "index.json").write_text(json.dumps(results, ensure_ascii=False), encoding="utf8")

    refs = {str(Path(d["path"]).resolve()): d["beats_s"] for d in results if "beats_s" in d}
    (OUT / "references.json").write_text(json.dumps(refs, ensure_ascii=False), encoding="utf8")
