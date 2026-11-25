import json
import os
import time


def _atomic(obj, path):
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=1, default=str)
    os.replace(tmp, path)


class Run:
    def __init__(self, root, name, config=None):
        self.dir = os.path.join(os.path.expanduser(root), name)
        os.makedirs(self.dir, exist_ok=True)
        self.t0 = time.time()
        self.offset = 0.0
        rows = self._rows("log.jsonl")
        if rows and "time" in rows[-1]:
            self.offset = rows[-1]["time"]
        _atomic(dict(config or {}, name=name), os.path.join(self.dir, "config.json"))

    def _rows(self, f):
        p = os.path.join(self.dir, f)
        if not os.path.exists(p):
            return []
        out = []
        for line in open(p):
            try:
                out.append(json.loads(line))
            except ValueError:
                pass
        return out

    def elapsed(self):
        return self.offset + time.time() - self.t0

    def _write(self, f, row):
        row = dict(row)
        row.setdefault("time", self.elapsed())
        with open(os.path.join(self.dir, f), "a") as fh:
            fh.write(json.dumps(row, default=float) + "\n")

    def log(self, row=None, **kw):
        self._write("log.jsonl", dict(row or {}, **kw))

    def step(self, row=None, **kw):
        self._write("steps.jsonl", dict(row or {}, **kw))

    def finish(self, diverged=False, **summary):
        _atomic(dict(summary, done=True, diverged=diverged, time=self.elapsed()), os.path.join(self.dir, "result.json"))
