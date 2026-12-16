"""Estimate phase thresholds from the uncorrected live run and 10 ms RMS envelope."""
import csv
import json
from itertools import product
from pathlib import Path
from statistics import mean
from calibrate import OUT


def replay(data, beats, wins, ratio):
    env = data["rms"]

    def rise(t):
        k = round(t * 100)
        if k < 10 or k + 6 > len(env):
            return 0
        return max(0, max(env[k-4:k+6]) - sum(env[k-10:k-4])/6)

    pulses = beats[:1]
    shifted = False
    pairs = []
    last = 0
    for a, b in zip(beats, beats[1:]):
        span = b-a
        mid = (a+b)/2
        if shifted:
            pulses.append(mid)
        if not .30 <= span <= 1.05 or abs(span-last) > span*.05:
            pairs.clear()
            shifted = False
        else:
            pairs.append((rise(a), rise(mid)))
            if len(pairs) >= 16:
                window = pairs[-16:]
                if shifted:
                    window = [(y, x) for x, y in window]
                if (sum(y > x+.005 for x, y in window) >= wins and
                        sum(y for x, y in window) > ratio*sum(x for x, y in window)):
                    shifted = not shifted
                    pairs.clear()
        if not shifted and pulses[-1] != mid:
            pulses.append(b)
        last = span
    return pulses


def score(ref, times):
    i = hits = 0
    for t in times:
        while i < len(ref) and ref[i] < t-.070:
            i += 1
        if i < len(ref) and ref[i] <= t+.070:
            hits += 1
            i += 1
    return 2*hits/max(1, len(ref)+len(times))


if __name__ == "__main__":
    index = json.loads((OUT/"index.json").read_text(encoding="utf8"))
    with (OUT/"scores.csv").open(encoding="utf-8-sig") as f:
        raw = {r["sha256"]: json.loads(r["times_s"]) for r in csv.DictReader(f) if r["mode"]=="raw"}
    train, test = [], []
    for d in index:
        p = Path(d["path"])
        if "flux" in d and p.suffix.lower()==".mp3":
            group = test if int(d["sha256"][:8],16)%4==0 else train
            group.append((d,raw[d["sha256"]]))

    def evaluate(group, params):
        return mean(score(d["beats_s"],replay(d,t,*params)) for d,t in group)

    grid = product(range(10,15), [1.15,1.25,1.35,1.5,1.75,2.0])
    best = max(grid,key=lambda params:evaluate(train,params))
    print("wins, ratio",best)
    for name, group in [("train",train),("test",test)]:
        print(name,len(group),mean(score(d["beats_s"],t) for d,t in group),evaluate(group,best))
    with (OUT/"scores.csv").open(encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    for name, group in [("train", train), ("test", test), ("all", train+test)]:
        ids = {d["sha256"] for d, _ in group}
        for mode in ("raw", "live", "local"):
            subset = [r for r in rows if r["sha256"] in ids and r["mode"] == mode]
            print("Rust", name, mode, len(subset), round(mean(float(r["f1"]) for r in subset), 4))
