import argparse
import json
import math
import os
import re
import threading
import time
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlparse, parse_qs

RUN_DIR_FILES = ("log.jsonl", "steps.jsonl", "result.json", "config.json", "ckpt.pt")
SKIP_JSONL = ("progress.jsonl",)
MAX_POINTS = 3000
MAX_FILE = 64 * 2 ** 20


def is_num(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)


def numbers(rec, prefix="", out=None, depth=0):
    out = {} if out is None else out
    for k, v in rec.items():
        key = prefix + str(k)
        if is_num(v):
            out[key] = v
        elif isinstance(v, dict) and depth < 2:
            numbers(v, key + "/", out, depth + 1)
    return out


def scalars(d, prefix="", out=None, depth=0):
    out = {} if out is None else out
    for k, v in d.items():
        key = prefix + str(k)
        if isinstance(v, (str, int, float, bool)) or v is None:
            out[key] = v
        elif isinstance(v, dict) and depth < 2:
            scalars(v, key + "/", out, depth + 1)
        elif isinstance(v, list) and len(v) <= 8 and all(isinstance(x, (str, int, float, bool)) for x in v):
            out[key] = json.dumps(v)
    return out


def read_jsonl(path):
    rows = []
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                r = json.loads(line)
            except ValueError:
                continue
            if isinstance(r, dict):
                rows.append(r)
    return rows


def read_json(path):
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        return json.load(f)


def curve_rows(curve):
    if not isinstance(curve, dict):
        return []
    columns = {k: v for k, v in curve.items() if isinstance(v, list)}
    count = max((len(v) for v in columns.values()), default=0)
    return [{k: v[i] for k, v in columns.items() if i < len(v)} for i in range(count)]


def read_log_tail(path, max_bytes=65536, max_lines=200):
    try:
        with open(path, "rb") as f:
            f.seek(0, os.SEEK_END)
            size = f.tell()
            offset = max(0, size - max_bytes)
            f.seek(offset)
            if offset:
                f.readline()
            text = f.read(max_bytes).decode("utf-8", errors="replace")
    except FileNotFoundError:
        return ""
    return "\n".join(text.splitlines()[-max_lines:])


class Cache:
    def __init__(self):
        self.files = {}
        self.lock = threading.Lock()

    def get(self, path, parser):
        try:
            st = os.stat(path)
        except OSError:
            return None
        if st.st_size > MAX_FILE:
            return None
        key = (st.st_mtime_ns, st.st_size)
        with self.lock:
            hit = self.files.get(path)
        if hit is not None and hit[0] == key:
            return hit[1]
        try:
            val = parser(path)
        except Exception:
            val = None
        with self.lock:
            self.files[path] = (key, val)
        return val


def mtime(path):
    try:
        return os.stat(path).st_mtime
    except OSError:
        return 0.0


def dedupe(rows):
    keyname = next((k for k in ("step", "iter", "epoch") if rows and all(k in r for r in rows)), None)
    if keyname is None:
        return rows
    last = {}
    for r in rows:
        last[r[keyname]] = r
    return [last[k] for k in sorted(last)]


def thin(rows):
    if len(rows) <= MAX_POINTS:
        return rows
    stride = len(rows) / MAX_POINTS
    out = [rows[int(i * stride)] for i in range(MAX_POINTS)]
    if out[-1] is not rows[-1]:
        out.append(rows[-1])
    return out


class Store:
    def __init__(self, roots, stale):
        self.roots = [os.path.abspath(os.path.expanduser(r)) for r in roots]
        self.stale = stale
        self.cache = Cache()
        self.index = {}
        self.lock = threading.Lock()

    def discover(self):
        found = []
        for ri, root in enumerate(self.roots):
            if os.path.isfile(root):
                found += self.file_runs(ri, os.path.dirname(root), [os.path.basename(root)], os.path.dirname(root))
                continue
            base = root.rstrip(os.sep).count(os.sep)
            for d, dirs, files in os.walk(root):
                dirs[:] = sorted(x for x in dirs if not x.startswith(".") and x != "__pycache__")
                if d.count(os.sep) - base >= 5:
                    dirs[:] = []
                fs = set(files)
                if "log.jsonl" in fs or "steps.jsonl" in fs or ("result.json" in fs and "config.json" in fs):
                    found.append(self.dir_run(ri, root, d, fs))
                    continue
                found += self.file_runs(ri, root, sorted(files), d)
        with self.lock:
            self.index = {r["id"]: r for r in found}
        return found

    def dir_run(self, ri, root, d, fs):
        rel = os.path.relpath(d, root)
        rel = os.path.basename(root) if rel == "." else rel
        return {"id": "%d:%s" % (ri, rel), "root": root, "name": rel, "kind": "dir", "path": d}

    def file_runs(self, ri, root, files, d):
        out = []
        for f in files:
            p = os.path.join(d, f)
            rel = os.path.relpath(p, root)
            if f.endswith(".jsonl") and f not in SKIP_JSONL:
                out.append({"id": "%d:%s" % (ri, rel), "root": root, "name": rel[:-6], "kind": "jsonl", "path": p})
            elif f.endswith(".json") and f not in ("config.json", "result.json"):
                data = self.cache.get(p, read_json)
                if isinstance(data, dict):
                    has_log = isinstance(data.get("log"), list) and data["log"] and isinstance(data["log"][0], dict)
                    curve = data.get("curve")
                    has_curve = isinstance(curve, dict) and any(isinstance(v, list) for v in curve.values())
                    if has_log or has_curve:
                        run = {"id": "%d:%s" % (ri, rel), "root": root, "name": rel[:-5], "kind": "json", "path": p}
                        log_path = os.path.join(d, os.path.splitext(f)[0] + ".log")
                        if os.path.isfile(log_path):
                            run["log_path"] = log_path
                        out.append(run)
        return out

    def load(self, run):
        now = time.time()
        cfg, rows, steps, done, diverged, mt = {}, [], [], False, False, 0.0
        if run["kind"] == "dir":
            d = run["path"]
            c = self.cache.get(os.path.join(d, "config.json"), read_json)
            res = self.cache.get(os.path.join(d, "result.json"), read_json)
            if isinstance(c, dict):
                cfg = c
            elif isinstance(res, dict) and isinstance(res.get("cfg"), dict):
                cfg = res["cfg"]
            rows = self.cache.get(os.path.join(d, "log.jsonl"), read_jsonl) or []
            if not rows and isinstance(res, dict) and isinstance(res.get("curve"), list):
                rows = [r for r in res["curve"] if isinstance(r, dict)]
            steps = self.cache.get(os.path.join(d, "steps.jsonl"), read_jsonl) or []
            if isinstance(res, dict):
                done = bool(res.get("done", True))
                diverged = bool(res.get("diverged", False))
            done = done or os.path.exists(os.path.join(d, "done"))
            mt = max(mtime(os.path.join(d, f)) for f in RUN_DIR_FILES)
        elif run["kind"] == "json":
            data = self.cache.get(run["path"], read_json) or {}
            curve = data.get("curve")
            rows = curve_rows(curve) if isinstance(curve, dict) else [r for r in data.get("log", []) if isinstance(r, dict)]
            cfg = {k: v for k, v in data.items() if k not in ("config", "log", "curve")}
            if isinstance(data.get("config"), dict):
                cfg.update(data["config"])
            if not is_num(cfg.get("epochs")):
                match = re.search(r"_(\d+)ep$", run["name"])
                if match:
                    cfg["epochs"] = int(match.group(1))
            done = bool(data.get("done", False)) or os.path.exists(run["path"] + ".done")
            last_epoch = max((r["epoch"] for r in rows if is_num(r.get("epoch"))), default=None)
            if is_num(cfg.get("epochs")) and last_epoch is not None:
                done = done or last_epoch >= cfg["epochs"]
            diverged = bool(data.get("diverged", False))
            mt = max(mtime(run["path"]), mtime(run.get("log_path", "")))
        else:
            rows = self.cache.get(run["path"], read_jsonl) or []
            done = os.path.exists(run["path"] + ".done")
            mt = mtime(run["path"])
        rows = dedupe([numbers(r) for r in rows])
        steps = thin(dedupe([numbers(r) for r in steps]))
        if diverged:
            status = "diverged"
        elif done:
            status = "done"
        else:
            status = "running" if now - mt < self.stale else "stopped"
        return {"cfg": scalars(cfg), "rows": rows, "steps": steps, "status": status, "mtime": mt}

    def summary(self):
        out = []
        for run in self.discover():
            info = self.load(run)
            rows, cfg = info["rows"], info["cfg"]
            last = dict(rows[-1]) if rows else (dict(info["steps"][-1]) if info["steps"] else {})
            progress, eta = None, None
            ep_total = cfg.get("epochs")
            if is_num(ep_total) and ep_total > 0 and "epoch" in last:
                progress = min(1.0, last["epoch"] / ep_total)
                if "time" in last and last["epoch"] > 0 and info["status"] == "running":
                    eta = last["time"] / last["epoch"] * (ep_total - last["epoch"])
            out.append({"id": run["id"], "name": run["name"], "root": run["root"], "status": info["status"], "mtime": info["mtime"],
                        "n": len(rows) + len(info["steps"]), "last": last, "config": cfg, "progress": progress, "eta": eta})
        out.sort(key=lambda r: (int(r["id"].split(":", 1)[0]), r["name"]))
        return {"now": time.time(), "roots": self.roots, "runs": out}

    def data(self, ids):
        with self.lock:
            idx = dict(self.index)
        if any(i not in idx for i in ids):
            self.discover()
            with self.lock:
                idx = dict(self.index)
        out = {}
        for i in ids:
            if i in idx:
                run = idx[i]
                info = self.load(run)
                log_path = run.get("log_path")
                out[i] = {"rows": info["rows"], "steps": info["steps"],
                          "log": read_log_tail(log_path) if log_path else ""}
        return out


def make_handler(store):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def send(self, code, body, ctype):
            b = body.encode("utf-8") if isinstance(body, str) else body
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(b)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(b)

        def do_GET(self):
            u = urlparse(self.path)
            q = parse_qs(u.query)
            try:
                if u.path in ("/", "/index.html"):
                    self.send(200, PAGE, "text/html; charset=utf-8")
                elif u.path == "/favicon.ico":
                    self.send(204, b"", "image/x-icon")
                elif u.path == "/api/runs":
                    self.send(200, json.dumps(store.summary()), "application/json")
                elif u.path == "/api/data":
                    self.send(200, json.dumps(store.data(q.get("id", []))), "application/json")
                else:
                    self.send(404, "not found", "text/plain")
            except (BrokenPipeError, ConnectionResetError):
                pass
            except Exception as e:
                self.send(500, json.dumps({"error": repr(e)}), "application/json")

    return Handler


def bind(host, port, store):
    for p in range(port, port + 20):
        try:
            srv = ThreadingHTTPServer((host, p), make_handler(store))
            srv.daemon_threads = True
            return srv
        except OSError:
            continue
    raise OSError("no free port in %d-%d" % (port, port + 19))


def start(roots, port=8765, host="127.0.0.1", stale=600):
    roots = [roots] if isinstance(roots, str) else roots
    srv = bind(host, port, Store(roots, stale))
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    print("dashboard: http://%s:%d  (%s)" % ("localhost" if host in ("127.0.0.1", "0.0.0.0") else host, srv.server_address[1], ", ".join(roots)), flush=True)
    return srv


def main():
    ap = argparse.ArgumentParser(description="local live dashboard for training runs")
    ap.add_argument("roots", nargs="*", default=["."])
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--stale", type=float, default=600)
    ap.add_argument("--open", action="store_true")
    a = ap.parse_args()
    store = Store(a.roots, a.stale)
    srv = bind(a.host, a.port, store)
    url = "http://%s:%d" % ("localhost" if a.host in ("127.0.0.1", "0.0.0.0") else a.host, srv.server_address[1])
    print("dashboard: %s  (%s)" % (url, ", ".join(store.roots)), flush=True)
    if a.open:
        webbrowser.open(url)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass


PAGE = r"""<!doctype html>
<html lang="ru"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Запуски</title>
<style>
:root{--bg:#ffffff;--surface:#fcfcfb;--text:#0b0b0b;--text2:#52514e;--muted:#898781;--grid:#e1e0d9;--axis:#c3c2b7;--border:rgba(11,11,11,0.12);--hover:rgba(11,11,11,0.04);--sel:rgba(42,120,214,0.08);--good:#0ca30c;--warn:#b07800;--crit:#d03b3b;--info:#2a78d6}
@media (prefers-color-scheme:dark){:root{--bg:#141413;--surface:#1a1a19;--text:#f0efec;--text2:#c3c2b7;--muted:#898781;--grid:#2c2c2a;--axis:#383835;--border:rgba(255,255,255,0.12);--hover:rgba(255,255,255,0.05);--sel:rgba(57,135,229,0.14);--good:#0ca30c;--warn:#fab219;--crit:#e66767;--info:#3987e5}}
*{box-sizing:border-box}html,body{margin:0;height:100%}body{display:flex;flex-direction:column;background:var(--bg);color:var(--text);font:14px/1.45 system-ui,-apple-system,"Segoe UI",Roboto,sans-serif}
header{flex:none;display:flex;flex-wrap:wrap;gap:10px 18px;align-items:center;padding:10px 16px;border-bottom:1px solid var(--border);background:var(--bg);z-index:5}
header label{display:flex;align-items:center;gap:6px;color:var(--text2);font-size:13px}
input[type=text],select{font:inherit;font-size:13px;color:var(--text);background:var(--surface);border:1px solid var(--border);border-radius:6px;padding:4px 8px}
button{font:inherit;font-size:12px;color:var(--text2);background:transparent;border:1px solid var(--border);border-radius:6px;padding:3px 8px;cursor:pointer}button:hover{background:var(--hover)}
#app{flex:1;min-height:0;display:grid;grid-template-columns:340px minmax(0,1fr)}
#side{border-right:1px solid var(--border);overflow:auto;padding:8px 0}
#main{overflow:auto;padding:12px 16px 40px}
.root{font-size:12px;color:var(--muted);padding:10px 12px 4px;word-break:break-all}
.run{display:grid;grid-template-columns:16px 12px minmax(0,1fr) auto;gap:6px;align-items:center;padding:4px 12px;cursor:pointer;font-size:13px}
.run:hover{background:var(--hover)}.run.on{background:var(--sel)}
.run input{margin:0}.sw{width:10px;height:10px;border-radius:2px}
.nm{overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
.st{font-size:11px;white-space:nowrap}.st.running{color:var(--info)}.st.done{color:var(--good)}.st.stopped{color:var(--warn)}.st.diverged{color:var(--crit)}
.sub{grid-column:3/5;display:flex;gap:8px;align-items:center;font-size:11px;color:var(--muted)}
.bar{flex:1;height:3px;background:var(--grid);border-radius:2px;overflow:hidden}.bar i{display:block;height:100%;background:var(--info)}
.tools{display:flex;gap:6px;flex-wrap:wrap;padding:4px 12px 8px}
#charts{display:grid;grid-template-columns:repeat(auto-fill,minmax(400px,1fr));gap:14px}
.card{position:relative;background:var(--surface);border:1px solid var(--border);border-radius:10px;padding:8px 10px 6px}
.card.big{grid-column:1/-1}.card h3{margin:0 0 4px;font-size:13px;font-weight:500;cursor:pointer;color:var(--text)}
.card canvas{display:block;width:100%;height:230px}.card.big canvas{height:420px}
.tip{position:absolute;pointer-events:none;background:var(--bg);border:1px solid var(--border);border-radius:8px;padding:6px 8px;font-size:12px;z-index:3;min-width:160px;max-width:340px}
.tip .r{display:flex;gap:6px;align-items:center;white-space:nowrap}.tip .r span:nth-child(2){flex:1;overflow:hidden;text-overflow:ellipsis;color:var(--text2)}
.legend{display:flex;flex-wrap:wrap;gap:6px 14px;font-size:12px;color:var(--text2);margin:2px 0 10px}.legend span{display:flex;align-items:center;gap:5px}
.empty{color:var(--muted);padding:40px 0;text-align:center}
.log-entry{margin-top:16px;background:var(--surface);border:1px solid var(--border);border-radius:10px;padding:8px 10px}
.log-entry h3{margin:0 0 6px;font-size:13px;font-weight:500}
.log-entry pre{margin:0;max-height:300px;overflow:auto;white-space:pre-wrap;overflow-wrap:anywhere;font:12px/1.45 ui-monospace,SFMono-Regular,Menlo,monospace;color:var(--text2)}
.configs{margin-top:16px}.configs h3{font-size:13px;font-weight:500;margin:0 0 8px}
.config-entry{margin:6px 0;background:var(--surface);border:1px solid var(--border);border-radius:8px;padding:8px 10px}
.config-entry summary{cursor:pointer;font-size:13px}.config-entry summary span{color:var(--muted);font-size:11px;margin-left:6px}
.config-entry dl{display:grid;grid-template-columns:minmax(120px,auto) minmax(0,1fr);gap:3px 12px;margin:10px 0 0;font-size:12px}
.config-entry dt{color:var(--text2)}.config-entry dd{margin:0;overflow-wrap:anywhere;font-family:ui-monospace,SFMono-Regular,Menlo,monospace}
.config-empty{font-size:12px;color:var(--muted);margin:10px 0 0}
table{border-collapse:collapse;font-size:12px;margin-top:22px;width:100%}th,td{border-bottom:1px solid var(--border);padding:4px 8px;text-align:right;white-space:nowrap}
th{color:var(--text2);font-weight:500;cursor:pointer;position:sticky;top:0;background:var(--bg)}td:nth-child(2),th:nth-child(2){text-align:left}
.mono{font-variant-numeric:tabular-nums}#upd{margin-left:auto;font-size:12px;color:var(--muted)}#upd.err{color:var(--crit)}
</style></head><body>
<header>
<label>Поиск <input type="text" id="q" placeholder="часть имени" size="16"></label>
<label>Метрики <input type="text" id="mq" placeholder="фильтр" size="10"></label>
<label>Ось X <select id="x"></select></label>
<label>Цвет по <select id="grp"></select></label>
<label>Сглаживание <input type="range" id="sm" min="0" max="0.99" step="0.01" value="0"><span id="smv" class="mono">0</span></label>
<label><input type="checkbox" id="logy"> лог. шкала Y</label>
<label><input type="checkbox" id="auto" checked> обновлять каждые 5 с</label>
<span id="upd"></span>
</header>
<div id="app"><div id="side"><div class="tools"><button id="selvis">выбрать видимые</button><button id="selrun">только идущие</button><button id="selnone">снять всё</button></div><div id="list"></div></div>
<div id="main"><div class="legend" id="legend"></div><div id="charts"></div><div id="table"></div><div id="configs" class="configs"></div><div id="logs"></div></div></div>
<script>
const PAL_L=['#2a78d6','#eb6834','#1baf7a','#eda100','#e87ba4','#008300','#6250d6','#e34948'];
const PAL_D=['#3987e5','#d95926','#199e70','#c98500','#d55181','#0ca30c','#9085e9','#e66767'];
const dark=()=>matchMedia('(prefers-color-scheme: dark)').matches;
const pal=()=>dark()?PAL_D:PAL_L;
const OTHER='#8a8985';
const ST={running:'● идёт',done:'✓ готов',stopped:'‖ стоп',diverged:'✕ разошёлся'};
const PREF=['eval_acc','test_acc','acc','acc_innate','eval_loss','test_loss','train_loss','train_loss_step','train_acc','eval_auroc','auroc','val_miou','val_miou_digits','val_fg_auroc'];
const XKEYS=['epoch','step','iter','time'];
const S={runs:[],sel:new Set(),data:{},slot:new Map(),x:'epoch',grp:'',sm:0,logy:false,q:'',mq:'',auto:true,hl:null,big:new Set(),sort:null,first:true,timer:null};
function load(){try{const o=JSON.parse(localStorage.getItem('gdash')||'{}');if(o.sel)S.sel=new Set(o.sel);['x','grp','sm','logy','q','mq','auto'].forEach(k=>{if(o[k]!==undefined)S[k]=o[k]});if(o.big)S.big=new Set(o.big);if(o.sel&&o.sel.length)S.first=false}catch(e){}}
function save(){try{localStorage.setItem('gdash',JSON.stringify({sel:[...S.sel],x:S.x,grp:S.grp,sm:S.sm,logy:S.logy,q:S.q,mq:S.mq,auto:S.auto,big:[...S.big]}))}catch(e){}}
function fmt(v){if(v===undefined||v===null||Number.isNaN(v))return '';if(typeof v!=='number')return String(v);const a=Math.abs(v);if(a===0)return '0';if(a>=1e5||a<1e-3)return v.toExponential(2);if(a>=100)return String(+v.toFixed(1));return String(+v.toPrecision(4))}
function dur(s){if(s==null)return '';s=Math.round(s);if(s<60)return s+' с';if(s<3600)return Math.round(s/60)+' мин';return (s/3600).toFixed(1)+' ч'}
function ago(t){return dur(Date.now()/1000-t)+' назад'}
const runById=id=>S.runs.find(r=>r.id===id);
function groupOf(r){if(!S.grp)return r.id;if(S.grp==='__root')return r.root;const v=r.config[S.grp];return v===undefined?'—':String(v)}
function assignColors(){const live=new Set([...S.sel].map(id=>{const r=runById(id);return r?groupOf(r):null}).filter(v=>v!==null));for(const k of [...S.slot.keys()])if(!live.has(k))S.slot.delete(k);const used=new Set(S.slot.values());for(const g of live){if(S.slot.has(g))continue;let i=0;while(used.has(i))i++;if(i<8){S.slot.set(g,i);used.add(i)}}}
function colorOf(r){const g=groupOf(r);return S.slot.has(g)?pal()[S.slot.get(g)]:OTHER}
function dashed(r){return !S.slot.has(groupOf(r))}
function visible(){const terms=S.q.toLowerCase().split(/\s+/).filter(Boolean);return S.runs.filter(r=>terms.every(t=>(r.name+' '+r.root).toLowerCase().includes(t)))}
function mainMetric(r){for(const k of PREF)if(r.last&&r.last[k]!==undefined)return k;return null}
function renderList(){const el=document.getElementById('list');const vis=visible();if(!S.runs.length){el.innerHTML='<div class="empty">Запусков пока нет.<br>Ищу log.jsonl, steps.jsonl, result.json<br>и JSON с полями log или curve.</div>';return}
let html='',root=null;for(const r of vis){if(r.root!==root){root=r.root;html+='<div class="root">'+esc(root)+'</div>'}const on=S.sel.has(r.id);const mm=mainMetric(r);const c=on?colorOf(r):'transparent';const sw=on?(dashed(r)?'border:1px dashed '+OTHER+';':'background:'+c+';'):'';
const prog=r.progress!=null?'<span class="bar"><i style="width:'+Math.round(r.progress*100)+'%"></i></span>':'<span style="flex:1"></span>';
const ep=r.last&&r.last.epoch!==undefined&&r.config.epochs?('эп. '+fmt(Math.round(r.last.epoch*10)/10)+'/'+r.config.epochs):(r.n+' зап.');
html+='<div class="run'+(on?' on':'')+'" data-id="'+esc(r.id)+'" title="'+esc(r.root+'/'+r.name)+'"><input type="checkbox" '+(on?'checked':'')+' tabindex="-1"><span class="sw" style="'+sw+'"></span><span class="nm">'+esc(r.name)+'</span><span class="st '+r.status+'">'+ST[r.status]+'</span><div class="sub"><span>'+ep+'</span>'+prog+'<span>'+(mm?mm+' '+fmt(r.last[mm]):'')+'</span><span>'+(r.status==='running'&&r.eta!=null?'≈'+dur(r.eta):ago(r.mtime))+'</span></div></div>'}
el.innerHTML=html||'<div class="empty">Ничего не найдено</div>';
el.querySelectorAll('.run').forEach(d=>{d.onclick=()=>{const id=d.dataset.id;S.sel.has(id)?S.sel.delete(id):S.sel.add(id);changedSel()};d.onmouseenter=()=>{if(S.sel.has(d.dataset.id)){S.hl=d.dataset.id;drawAll()}};d.onmouseleave=()=>{if(S.hl){S.hl=null;drawAll()}}})}
function esc(s){return String(s).replace(/[&<>"]/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}[c]))}
function changedSel(){assignColors();save();renderList();fetchData()}
function rowsOf(id){const d=S.data[id];if(!d)return [];return d.rows.concat(d.steps)}
function xv(rec,i){if(S.x==='#')return i;const v=rec[S.x];if(v===undefined)return null;return S.x==='time'?v/60:v}
function seriesFor(key){const out=[];for(const id of S.sel){const r=runById(id);if(!r||!S.data[id])continue;const d=S.data[id];const src=d.rows.some(q=>q[key]!==undefined)?d.rows:d.steps;const pts=[];src.forEach((q,i)=>{const x=xv(q,i),y=q[key];if(x===null||y===undefined)return;if(S.logy&&y<=0)return;pts.push([x,y])});pts.sort((a,b)=>a[0]-b[0]);if(pts.length)out.push({r,pts,sm:ema(pts,S.sm),c:colorOf(r),dash:dashed(r)})}return out}
function ema(p,a){if(!a)return p;let m=0,n=0;return p.map(([x,y])=>{m=m*a+(1-a)*y;n++;return [x,m/(1-Math.pow(a,n))]})}
function metricKeys(){const ks=new Set();for(const id of S.sel)for(const q of rowsOf(id))for(const k in q)ks.add(k);ks.delete(S.x);for(const k of XKEYS)if(k!=='time')ks.delete(k);const mq=S.mq.toLowerCase();const arr=[...ks].filter(k=>!mq||k.toLowerCase().includes(mq));arr.sort((a,b)=>{const ia=PREF.indexOf(a),ib=PREF.indexOf(b);return (ia<0?99:ia)-(ib<0?99:ib)||a.localeCompare(b)});return arr}
function ticks(lo,hi,n){if(!isFinite(lo)||!isFinite(hi)||!(n>0))return [];if(hi-lo<=Math.abs(lo)*1e-9){const d=Math.abs(lo)*0.05||0.5;lo-=d;hi+=d}const span=hi-lo,step0=span/n,mag=Math.pow(10,Math.floor(Math.log10(step0))),f=step0/mag,step=(f<1.5?1:f<3?2:f<7?5:10)*mag;const s0=Math.ceil(lo/step),cnt=Math.min(200,Math.floor(hi/step+1e-9)-s0),t=[];for(let k=0;k<=cnt;k++)t.push(+((s0+k)*step).toPrecision(12));return t}
function css(n){return getComputedStyle(document.documentElement).getPropertyValue(n).trim()}
function draw(card,hover){const cv=card.querySelector('canvas'),key=card.dataset.key;const dpr=devicePixelRatio||1,w=cv.clientWidth,h=cv.clientHeight;if(!w)return;cv.width=w*dpr;cv.height=h*dpr;const g=cv.getContext('2d');g.scale(dpr,dpr);
const ser=seriesFor(key);const L=54,R=14,T=8,B=24;const pw=w-L-R,ph=h-T-B;let x0=Infinity,x1=-Infinity,y0=Infinity,y1=-Infinity;
for(const s of ser){for(const p of (S.sm?s.pts.concat(s.sm):s.pts)){if(p[0]<x0)x0=p[0];if(p[0]>x1)x1=p[0];if(p[1]<y0)y0=p[1];if(p[1]>y1)y1=p[1]}}
g.font='11px system-ui,sans-serif';if(!ser.length||!isFinite(x0)){g.fillStyle=css('--muted');g.fillText('нет данных',L,T+20);card._geo=null;return}
const ty=v=>S.logy?Math.log10(v):v;let a0=ty(y0),a1=ty(y1);if(a1-a0<=Math.abs(a0)*1e-9){const d=Math.abs(a0)*0.05||0.5;a0-=d;a1+=d}const pad=(a1-a0)*0.06;a0-=pad;a1+=pad;if(x1-x0<=Math.abs(x0)*1e-9){x0-=0.5;x1+=0.5}const xr=x1;x1+=(x1-x0)*0.015;
const X=x=>L+(x-x0)/(x1-x0)*pw,Y=y=>T+ph-(ty(y)-a0)/(a1-a0)*ph;
g.strokeStyle=css('--grid');g.lineWidth=1;g.fillStyle=css('--muted');g.textAlign='right';g.textBaseline='middle';
const yt=S.logy?ticks(a0,a1,5).filter(v=>Number.isInteger(v)).map(v=>Math.pow(10,v)):ticks(a0,a1,5);
for(const v of yt){const yy=Math.round(Y(v))+0.5;if(yy<T||yy>T+ph)continue;g.beginPath();g.moveTo(L,yy);g.lineTo(L+pw,yy);g.stroke();g.fillText(fmt(v),L-6,yy)}
g.strokeStyle=css('--axis');g.beginPath();g.moveTo(L,T+ph+0.5);g.lineTo(L+pw,T+ph+0.5);g.stroke();g.textAlign='center';g.textBaseline='top';
for(const v of ticks(x0,xr,Math.max(3,Math.floor(pw/90))))if(v<=xr)g.fillText(fmt(v),X(v),T+ph+6);
g.save();g.beginPath();g.rect(L,T-2,pw,ph+4);g.clip();g.lineJoin='round';g.lineCap='round';
const order=ser.slice().sort((a,b)=>(a.r.id===S.hl)-(b.r.id===S.hl));
for(const s of order){const dim=S.hl&&s.r.id!==S.hl;g.setLineDash(s.dash?[5,4]:[]);
if(S.sm){g.globalAlpha=dim?0.06:0.22;g.strokeStyle=s.c;g.lineWidth=1;line(g,s.pts,X,Y)}
g.globalAlpha=dim?0.15:1;g.strokeStyle=s.c;g.lineWidth=s.r.id===S.hl?2.5:2;line(g,S.sm?s.sm:s.pts,X,Y);
const lp=(S.sm?s.sm:s.pts).slice(-1)[0];g.setLineDash([]);if(s.r.status==='running'&&!dim){g.beginPath();g.arc(X(lp[0]),Y(lp[1]),4,0,7);g.fillStyle=s.c;g.fill();g.lineWidth=2;g.strokeStyle=css('--surface');g.stroke()}}
g.globalAlpha=1;g.setLineDash([]);
if(hover){const hx=hover.x;g.strokeStyle=css('--axis');g.lineWidth=1;g.beginPath();g.moveTo(Math.round(X(hx))+0.5,T);g.lineTo(Math.round(X(hx))+0.5,T+ph);g.stroke();for(const it of hover.items){g.beginPath();g.arc(X(it.p[0]),Y(it.p[1]),4,0,7);g.fillStyle=it.s.c;g.fill();g.lineWidth=2;g.strokeStyle=css('--surface');g.stroke()}}
g.restore();card._geo={X,Y,L,R,T,B,pw,ph,x0,x1,ser}}
function line(g,p,X,Y){g.beginPath();p.forEach(([x,y],i)=>{const a=X(x),b=Y(y);i?g.lineTo(a,b):g.moveTo(a,b)});if(p.length===1){g.arc(X(p[0][0]),Y(p[0][1]),2,0,7)}g.stroke()}
function nearest(p,x){let lo=0,hi=p.length-1;while(hi-lo>1){const m=Math.floor((lo+hi)/2);p[m][0]<x?lo=m:hi=m}return Math.abs(p[lo][0]-x)<=Math.abs(p[hi][0]-x)?p[lo]:p[hi]}
function onMove(card,ev){const geo=card._geo;if(!geo)return;const rect=card.querySelector('canvas').getBoundingClientRect();const mx=ev.clientX-rect.left;if(mx<geo.L||mx>geo.L+geo.pw){hideTip(card);return}
const x=geo.x0+(mx-geo.L)/geo.pw*(geo.x1-geo.x0);let items=geo.ser.map(s=>({s,p:nearest(S.sm?s.sm:s.pts,x),raw:nearest(s.pts,x)})).filter(it=>Math.abs(geo.X(it.p[0])-mx)<40);
if(!items.length){hideTip(card);return}const hx=items.reduce((a,it)=>Math.abs(it.p[0]-x)<Math.abs(a-x)?it.p[0]:a,items[0].p[0]);const tol=(geo.x1-geo.x0)*0.01;items=items.filter(it=>Math.abs(it.p[0]-hx)<=tol);draw(card,{x:hx,items});
items.sort((a,b)=>b.p[1]-a.p[1]);let tip=card.querySelector('.tip');if(!tip){tip=document.createElement('div');tip.className='tip';card.appendChild(tip)}
const xl=S.x==='time'?'мин':S.x==='#'?'№':S.x;tip.innerHTML='<div style="color:var(--muted);margin-bottom:3px">'+xl+' = '+fmt(hx)+'</div>'+items.map(it=>'<div class="r"><span class="sw" style="'+(it.s.dash?'border:1px dashed '+OTHER:'background:'+it.s.c)+'"></span><span>'+esc(it.s.r.name)+'</span><b class="mono">'+fmt(it.p[1])+'</b></div>').join('');
const cr=card.getBoundingClientRect();let left=ev.clientX-cr.left+14;if(left+tip.offsetWidth>cr.width)left=ev.clientX-cr.left-tip.offsetWidth-14;tip.style.left=Math.max(0,left)+'px';tip.style.top=(ev.clientY-cr.top+12)+'px'}
function hideTip(card){const t=card.querySelector('.tip');if(t)t.remove();draw(card)}
function renderCharts(){const el=document.getElementById('charts');if(!S.sel.size){el.innerHTML='<div class="empty" style="grid-column:1/-1">Выберите запуски слева</div>';document.getElementById('legend').innerHTML='';document.getElementById('table').innerHTML='';renderConfigs();renderLogs();return}
const keys=metricKeys();const have=new Set([...el.querySelectorAll('.card')].map(c=>c.dataset.key));const want=new Set(keys);
el.querySelectorAll('.card').forEach(c=>{if(!want.has(c.dataset.key))c.remove()});const emp=el.querySelector('.empty');if(emp)emp.remove();
keys.forEach((k,i)=>{let c=el.querySelector('.card[data-key="'+CSS.escape(k)+'"]');if(!c){c=document.createElement('div');c.className='card';c.dataset.key=k;c.innerHTML='<h3 title="нажмите, чтобы развернуть">'+esc(k)+'</h3><canvas role="img" aria-label="'+esc(k)+'"></canvas>';c.querySelector('h3').onclick=()=>{S.big.has(k)?S.big.delete(k):S.big.add(k);save();c.classList.toggle('big');draw(c)};const cv=c.querySelector('canvas');cv.onmousemove=e=>onMove(c,e);cv.onmouseleave=()=>hideTip(c)}c.classList.toggle('big',S.big.has(k));el.appendChild(c)});
drawAll();renderLegend();renderTable(keys);renderConfigs();renderLogs()}
function drawAll(){document.querySelectorAll('#charts .card').forEach(c=>draw(c))}
function renderLegend(){const seen=new Map();for(const id of S.sel){const r=runById(id);if(!r)continue;const g=groupOf(r);if(!seen.has(g))seen.set(g,{c:colorOf(r),d:dashed(r),name:S.grp?(S.grp==='__root'?g:S.grp+' = '+g):r.name})}
document.getElementById('legend').innerHTML=[...seen.values()].map(v=>'<span><span class="sw" style="'+(v.d?'border:1px dashed '+OTHER:'background:'+v.c)+'"></span>'+esc(v.name)+'</span>').join('')+(([...seen.values()].some(v=>v.d))?'<span style="color:var(--muted)">серый пунктир - больше 8 цветов, наведите на запуск слева</span>':'')}
function renderTable(keys){const runs=[...S.sel].map(runById).filter(Boolean);if(!runs.length){document.getElementById('table').innerHTML='';return}
const ck=new Set();runs.forEach(r=>Object.keys(r.config).forEach(k=>ck.add(k)));const diff=[...ck].filter(k=>new Set(runs.map(r=>JSON.stringify(r.config[k]))).size>1&&k!=='name').slice(0,12);
const mk=keys.filter(k=>runs.some(r=>r.last&&r.last[k]!==undefined)).slice(0,8);const cols=[{k:'__s',t:'статус'},{k:'__n',t:'запуск'}].concat(diff.map(k=>({k:'c:'+k,t:k}))).concat(mk.map(k=>({k:'m:'+k,t:k+' (посл.)'})));
const val=(r,k)=>k==='__s'?r.status:k==='__n'?r.name:k.startsWith('c:')?r.config[k.slice(2)]:(r.last||{})[k.slice(2)];
if(S.sort){const{k,d}=S.sort;runs.sort((a,b)=>{const x=val(a,k),y=val(b,k);if(x===y)return 0;if(x===undefined)return 1;if(y===undefined)return -1;return (x<y?-1:1)*d})}
let h='<table><thead><tr>'+cols.map(c=>'<th data-k="'+esc(c.k)+'">'+esc(c.t)+(S.sort&&S.sort.k===c.k?(S.sort.d>0?' ▲':' ▼'):'')+'</th>').join('')+'</tr></thead><tbody>';
for(const r of runs)h+='<tr>'+cols.map(c=>{const v=val(r,c.k);if(c.k==='__s')return '<td class="st '+r.status+'">'+ST[r.status]+'</td>';if(c.k==='__n')return '<td><span class="sw" style="display:inline-block;margin-right:6px;'+(dashed(r)?'border:1px dashed '+OTHER:'background:'+colorOf(r))+'"></span>'+esc(r.name)+'</td>';return '<td class="mono">'+esc(fmt(v))+'</td>'}).join('')+'</tr>';
document.getElementById('table').innerHTML=h+'</tbody></table>';document.querySelectorAll('#table th').forEach(th=>th.onclick=()=>{const k=th.dataset.k;S.sort=S.sort&&S.sort.k===k?{k,d:-S.sort.d}:{k,d:-1};renderTable(metricKeys())})}
function renderLogs(){const el=document.getElementById('logs');const items=[...S.sel].map(id=>({run:runById(id),data:S.data[id]})).filter(x=>x.run&&x.data&&x.data.log);if(!items.length){el.innerHTML='';return}
el.innerHTML=items.map(x=>'<section class="log-entry"><h3>'+esc(x.run.name)+'</h3><pre></pre></section>').join('');el.querySelectorAll('pre').forEach((pre,i)=>{pre.textContent=items[i].data.log})}
function renderConfigs(){const el=document.getElementById('configs');const opened=new Set([...el.querySelectorAll('details[open]')].map(d=>d.dataset.id));const runs=[...S.sel].map(runById).filter(Boolean);if(!runs.length){el.innerHTML='';return}
el.innerHTML='<h3>Конфиги выбранных запусков</h3>'+runs.map(r=>{const entries=Object.entries(r.config||{}).sort(([a],[b])=>a.localeCompare(b));const body=entries.length?'<dl>'+entries.map(([k,v])=>'<dt>'+esc(k)+'</dt><dd>'+esc(fmt(v))+'</dd>').join('')+'</dl>':'<p class="config-empty">Параметры запуска не сохранены в файле результатов.</p>';return '<details class="config-entry" data-id="'+esc(r.id)+'"'+(opened.has(r.id)?' open':'')+'><summary>'+esc(r.name)+'<span>'+entries.length+' сохранённых полей</span></summary>'+body+'</details>'}).join('')}
function controls(){const xs=new Set(['epoch']);S.runs.forEach(r=>Object.keys(r.last||{}).forEach(k=>{if(XKEYS.includes(k))xs.add(k)}));const xsel=document.getElementById('x');const xo=[...xs].map(k=>[k,k==='time'?'время, мин':k]).concat([['#','номер записи']]);
if(!xo.some(o=>o[0]===S.x))S.x='epoch';xsel.innerHTML=xo.map(([k,t])=>'<option value="'+esc(k)+'"'+(k===S.x?' selected':'')+'>'+esc(t)+'</option>').join('');
const ck=new Map();S.runs.forEach(r=>Object.entries(r.config).forEach(([k,v])=>{if(!ck.has(k))ck.set(k,new Set());ck.get(k).add(JSON.stringify(v))}));const gk=[...ck].filter(([k,s])=>s.size>1&&s.size<=40&&k!=='name').map(([k])=>k).sort();
const gsel=document.getElementById('grp');gsel.innerHTML='<option value="">каждый запуск</option><option value="__root"'+(S.grp==='__root'?' selected':'')+'>папка</option>'+gk.map(k=>'<option value="'+esc(k)+'"'+(k===S.grp?' selected':'')+'>'+esc(k)+'</option>').join('')}
async function fetchRuns(){const r=await fetch('api/runs');const j=await r.json();S.runs=j.runs;const ids=new Set(S.runs.map(r=>r.id));for(const id of [...S.sel])if(!ids.has(id))S.sel.delete(id);
if(S.first&&S.runs.length){S.first=false;const run=S.runs.filter(r=>r.status==='running');const pick=(run.length?run:S.runs.slice().sort((a,b)=>b.mtime-a.mtime)).slice(0,8);pick.forEach(r=>S.sel.add(r.id))}
assignColors();controls();renderList()}
async function fetchData(){const ids=[...S.sel];if(!ids.length){S.data={};renderCharts();return}const r=await fetch('api/data?'+ids.map(i=>'id='+encodeURIComponent(i)).join('&'));S.data=await r.json();renderCharts()}
async function tick(){clearTimeout(S.timer);const u=document.getElementById('upd');try{await fetchRuns();await fetchData();u.className='';u.textContent='обновлено '+new Date().toLocaleTimeString()}catch(e){u.className='err';u.textContent='нет связи с сервером'}if(S.auto)S.timer=setTimeout(tick,5000)}
function bind(){const q=document.getElementById('q'),mq=document.getElementById('mq'),sm=document.getElementById('sm'),smv=document.getElementById('smv'),lg=document.getElementById('logy'),au=document.getElementById('auto');
q.value=S.q;mq.value=S.mq;sm.value=S.sm;smv.textContent=S.sm;lg.checked=S.logy;au.checked=S.auto;
q.oninput=()=>{S.q=q.value;save();renderList()};mq.oninput=()=>{S.mq=mq.value;save();renderCharts()};sm.oninput=()=>{S.sm=+sm.value;smv.textContent=S.sm.toFixed(2);save();renderCharts()};
lg.onchange=()=>{S.logy=lg.checked;save();renderCharts()};au.onchange=()=>{S.auto=au.checked;save();if(S.auto)tick();else clearTimeout(S.timer)};
document.getElementById('x').onchange=e=>{S.x=e.target.value;save();renderCharts()};document.getElementById('grp').onchange=e=>{S.grp=e.target.value;S.slot.clear();assignColors();save();renderList();renderCharts()};
document.getElementById('selvis').onclick=()=>{visible().forEach(r=>S.sel.add(r.id));changedSel()};document.getElementById('selrun').onclick=()=>{S.sel=new Set(S.runs.filter(r=>r.status==='running').map(r=>r.id));changedSel()};document.getElementById('selnone').onclick=()=>{S.sel.clear();changedSel()};
window.addEventListener('resize',drawAll);matchMedia('(prefers-color-scheme: dark)').addEventListener('change',()=>{renderList();renderCharts()})}
load();bind();tick();
</script></body></html>"""


if __name__ == "__main__":
    main()
