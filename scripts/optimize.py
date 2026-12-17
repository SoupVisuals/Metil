"""Offline Optuna search on actual Rust tracker output. Never edits runtime defaults."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
from statistics import mean, median
import subprocess
import sys

from score import metrics, OUT, RATE

PARAMS = {
    "treble": (.088, .06, .12),
    "kick_ratio": (3.5, 2.8, 4.5),
    "low_weight": (.55, .35, .8),
    "phase_gain": (.23, .12, .36),
    "tempo_gain": (.015, .008, .026),
    "coast": (2.5, 2.1, 3.1),
    "tolerance": (.018, .012, .025),
    "switch": (.88, .82, .95),
}
DEFAULT = {k: v[0] for k, v in PARAMS.items()}
ROOT = Path("target/optuna-pcm")
EXE = Path("target/release/examples/trial" + (".exe" if sys.platform == "win32" else ""))


def corpus():
    rows = json.loads((OUT / "index.json").read_text(encoding="utf8"))
    return {r["sha256"]: r for r in rows if "beats_s" in r and Path(r["path"]).suffix.lower() == ".mp3"}


def split(keys):
    ordered = sorted(keys)
    return [[k for k in ordered if (int(k[:8], 16) % 4 == 0) == test] for test in (False, True)]


def prepare(row, seconds):
    key = row["sha256"]
    if sha256(Path(row["path"]).read_bytes()).hexdigest() != key:
        raise ValueError("Rebuild Essentia index for " + row["path"])
    path = ROOT / f"{key}-{seconds}.f32"
    tmp = path.with_suffix(".tmp")
    subprocess.run(["ffmpeg", "-v", "error", "-i", row["path"], "-vn",
                    *(["-t", str(seconds)] if seconds else []), "-ar", str(RATE),
                    "-ac", "2", "-f", "f32le", "-y", tmp], check=True)
    tmp.replace(path)
    return path


def evaluate(rows, paths, params, jobs):
    def batch(keys):
        args = [EXE, *(str(params[k]) for k in PARAMS), *(paths[k] for k in keys)]
        lines = subprocess.check_output(args, text=True).splitlines()
        for key, line in zip(keys, lines, strict=True):
            p50, p99, frames = json.loads(line)
            duration = paths[key].stat().st_size / (8 * RATE)
            ref = [t for t in rows[key]["beats_s"] if t < duration]
            times = [f / RATE for f in frames]
            yield key, dict(f70=metrics(ref, times, 70)["f1"], f30=metrics(ref, times, 30)["f1"],
                            median_us=p50 / 1000, p99_us=p99 / 1000)

    keys = sorted(paths)
    with ThreadPoolExecutor(jobs) as pool:
        batches = [keys[i::jobs] for i in range(min(jobs, len(keys)))]
        return dict(pair for chunk in pool.map(lambda b: list(batch(b)), batches) for pair in chunk)


def summary(results, keys):
    return {k: agg(results[key][k] for key in keys) for k, agg in
            [("f70", mean), ("f30", mean), ("median_us", median), ("p99_us", median)]}


def main():
    import optuna
    parser = argparse.ArgumentParser()
    parser.add_argument("--trials", type=int, default=16)
    parser.add_argument("--seconds", type=int, default=45, help="training prefix, 0 for full tracks")
    parser.add_argument("--jobs", type=int, default=4)
    parser.add_argument("--seed", type=int, default=1701)
    args = parser.parse_args()
    if args.trials < 2 or args.jobs < 1 or args.seconds < 0:
        parser.error("need >=2 trials, >=1 workers and non-negative seconds")
    rows = corpus()
    train, test = split(rows)
    if not train or not test:
        parser.error("need tracks in both hash groups")
    ROOT.mkdir(parents=True, exist_ok=True)
    report = dict(settings=vars(args), optuna=optuna.__version__, train=train, test=test,
                  executable=sha256(EXE.read_bytes()).hexdigest(),
                  corpus=sha256(json.dumps([(k, rows[k]["beats_s"]) for k in sorted(rows)]).encode()).hexdigest(),
                  trials=[])
    def decode(keys, seconds):
        with ThreadPoolExecutor(args.jobs) as pool:
            return dict(zip(keys, pool.map(lambda k: prepare(rows[k], seconds), keys)))
    paths = decode(train, args.seconds)
    baseline = {}

    def objective(trial):
        params = {k: trial.suggest_float(k, lo, hi) for k, (_, lo, hi) in PARAMS.items()}
        scores = evaluate(rows, paths, params, args.jobs)
        if trial.number == 0:
            baseline.update(scores)
        stats = summary(scores, train)
        loss = mean(max(0, baseline[k]["f70"] - scores[k]["f70"]) for k in train)
        value = (stats["f70"] + stats["f30"]) / 2 - 0.25 * loss
        report["trials"].append(dict(params=params, stats=stats, objective=value, tracks=scores))
        return value

    study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=args.seed, n_startup_trials=5))
    study.enqueue_trial(DEFAULT)
    study.optimize(objective, n_trials=args.trials)
    report["best"] = study.best_params
    # Evaluate the held-out tracks only after freezing the selected parameters.
    paths = decode(sorted(rows), 0)
    for label, params in [("default", DEFAULT), ("candidate", study.best_params)]:
        scores = evaluate(rows, paths, params, args.jobs)
        report[label] = dict(tracks=scores, train=summary(scores, train), test=summary(scores, test))
        print(label, report[label]["train"], report[label]["test"], flush=True)
    report["regressions"] = {metric: [k for k in sorted(rows) if
        report["candidate"]["tracks"][k][metric] < report["default"]["tracks"][k][metric]]
        for metric in ("f70", "f30")}
    dest = OUT / f"optuna-{args.seed}.json"
    dest.with_suffix(".tmp").write_text(json.dumps(report, indent=2), encoding="utf8")
    dest.with_suffix(".tmp").replace(dest)


if __name__ == "__main__":
    main()
