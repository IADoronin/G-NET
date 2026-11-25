import argparse
import json
import os
import time
import traceback
from . import grids
from .train import run


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--grid", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--data", default="/content/data")
    ap.add_argument("--part", default="0/1")
    ap.add_argument("--filter", default="")
    ap.add_argument("--hours", type=float, default=1e9)
    ap.add_argument("--device", default=None)
    ap.add_argument("--list", action="store_true")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    runs = grids.get(a.grid, a.out)
    if a.filter:
        runs = [r for r in runs if a.filter in r["name"]]
    i, n = [int(v) for v in a.part.split("/")]
    runs = runs[i::n]
    done = [r for r in runs if os.path.exists(os.path.join(a.out, r["name"], "result.json"))]
    print("grid %s: %d runs, %d already done, %d to go" % (a.grid, len(runs), len(done), len(runs) - len(done)), flush=True)
    if a.list:
        for r in runs:
            st = "done" if r in done else ("partial" if os.path.exists(os.path.join(a.out, r["name"], "ckpt.pt")) else "todo")
            print("%-48s %-7s %s %g %d ep" % (r["name"], st, r["opt"], r["lr"], r["epochs"]))
        return
    t0 = time.time()
    for k, r in enumerate(runs):
        if (time.time() - t0) / 3600 > a.hours:
            print("time budget reached, stopping before %s" % r["name"], flush=True)
            break
        if r in done:
            continue
        print("=== run %d/%d: %s" % (k + 1, len(runs), r["name"]), flush=True)
        try:
            run(r, a.out, a.data, a.device, log=lambda s: print(s, flush=True))
        except Exception:
            err = traceback.format_exc()
            print(err, flush=True)
            with open(os.path.join(a.out, "errors.log"), "a") as f:
                f.write("%s\n%s\n" % (r["name"], err))
    left = [r for r in runs if not os.path.exists(os.path.join(a.out, r["name"], "result.json"))]
    print("finished: %d of %d runs done, %d left" % (len(runs) - len(left), len(runs), len(left)), flush=True)


if __name__ == "__main__":
    main()
