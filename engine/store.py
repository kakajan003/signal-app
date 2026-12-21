"""Storage on the 'data' branch (a plain folder checked out by the workflow).

Every collection tick writes ONE new file  delta/YYYYMMDD/HHMMSS.json.gz  (append
only, so pushes never conflict and git history stays small). Deltas of
finished days are compacted into per-coin daily files, finished months into
monthly files. The branch history is squashed once a day.

Layout
  c1/<COIN>/<YYYY-MM>.csv.gz        1m candles, closed months
  c1/<COIN>/d/<YYYY-MM-DD>.csv.gz   1m candles, days of the current month
  c5/<KEY>/<YYYY-MM>.csv.gz         5m closes (basis, Coinbase premium)
  ser/<COIN>/<kind>.csv.gz          small series: fund, oi, ls_acct, ls_top, taker, liq
  snap/<COIN>/<YYYY-MM>.jsonl.gz    order book / trade snapshot metrics
  dvol/<CUR>.csv.gz, news/<YYYY-MM>.jsonl.gz, macro/live.json
  preds/<YYYY-MM>.jsonl.gz          every logged prediction (shown or shadow)
  live/*.json                       state the phone and the next tick read
  meta.json                         canonical venues, coverage starts
"""
import csv
import glob
import gzip
import io
import json
import math
import os
import time
from datetime import datetime, timezone

NAN = float("nan")


def ymd(ms):
    return datetime.fromtimestamp(ms / 1000, tz=timezone.utc).strftime("%Y-%m-%d")


def ym(ms):
    return datetime.fromtimestamp(ms / 1000, tz=timezone.utc).strftime("%Y-%m")


def _num(x):
    if x is None or x == "" or x == "nan":
        return NAN
    return float(x)


def _fmt(x):
    if x is None:
        return ""
    if isinstance(x, float):
        if math.isnan(x):
            return ""
        return repr(x)
    return str(x)


def read_csv_gz(path):
    if not os.path.exists(path):
        return []
    with gzip.open(path, "rt", newline="") as f:
        r = csv.reader(f)
        next(r, None)
        return [[_num(v) for v in row] for row in r if row]


def write_csv_gz(path, header, rows):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    buf = io.StringIO()
    w = csv.writer(buf, lineterminator="\n")
    w.writerow(header)
    for r in rows:
        w.writerow([_fmt(v) for v in r])
    tmp = path + ".tmp"
    with gzip.GzipFile(tmp, "wb", mtime=0) as f:   # mtime=0: same bytes -> same git blob
        f.write(buf.getvalue().encode())
    os.replace(tmp, path)


def read_jsonl_gz(path):
    if not os.path.exists(path):
        return []
    with gzip.open(path, "rt") as f:
        return [json.loads(line) for line in f if line.strip()]


def write_jsonl_gz(path, rows):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    with gzip.GzipFile(tmp, "wb", mtime=0) as f:
        for r in rows:
            f.write((json.dumps(r, separators=(",", ":"), allow_nan=False, default=_jsafe) + "\n").encode())
    os.replace(tmp, path)


def _jsafe(o):
    try:
        import numpy as np
        if isinstance(o, np.integer):
            return int(o)
        if isinstance(o, np.floating):
            return None if math.isnan(float(o)) else float(o)
        if isinstance(o, np.ndarray):
            return [_jsafe(x) for x in o.tolist()]
    except ImportError:
        pass
    raise TypeError(type(o))


def clean(o):
    """NaN -> None recursively (JSON has no NaN)."""
    if isinstance(o, float):
        return None if (math.isnan(o) or math.isinf(o)) else o
    if isinstance(o, dict):
        return {k: clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [clean(v) for v in o]
    try:
        import numpy as np
        if isinstance(o, np.integer):
            return int(o)
        if isinstance(o, np.floating):
            return clean(float(o))
        if isinstance(o, np.ndarray):
            return clean(o.tolist())
    except ImportError:
        pass
    return o


def read_json(path, default=None):
    if not os.path.exists(path):
        return default
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def write_json(path, obj, indent=None):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(clean(obj), f, ensure_ascii=False, indent=indent, separators=None if indent else (",", ":"))
    os.replace(tmp, path)


C1_HEAD = ["T", "O", "H", "L", "C", "V", "TB"]


class Store:
    def __init__(self, root):
        self.root = root
        self._dcache = None
        os.makedirs(root, exist_ok=True)

    def p(self, *a):
        return os.path.join(self.root, *a)

    # ---------------- meta
    def meta(self):
        return read_json(self.p("meta.json"), {"canonical": {}, "perp": {}, "coverage": {}, "created": int(time.time())})

    def save_meta(self, m):
        write_json(self.p("meta.json"), m, indent=1)

    # ---------------- deltas
    def write_delta(self, delta, now_ms):
        d = datetime.fromtimestamp(now_ms / 1000, tz=timezone.utc)
        path = self.p("delta", d.strftime("%Y%m%d"), d.strftime("%H%M%S") + ".json.gz")
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with gzip.GzipFile(path, "wb", mtime=0) as f:
            f.write(json.dumps(clean(delta), separators=(",", ":")).encode())
        if self._dcache is not None:
            self._dcache.append((d.strftime("%Y%m%d"), json.loads(json.dumps(clean(delta)))))
        return path

    def deltas(self, since_day=None):
        if since_day is None and self._dcache is not None:
            return self._dcache
        out = []
        for path in sorted(glob.glob(self.p("delta", "*", "*.json.gz"))):
            day = os.path.basename(os.path.dirname(path))
            if since_day and day < since_day:
                continue
            with gzip.open(path, "rt") as f:
                out.append((day, json.load(f)))
        if since_day is None:
            self._dcache = out
        return out

    def forget_deltas(self):
        self._dcache = None

    # ---------------- candles
    def c1_paths(self, coin):
        return sorted(glob.glob(self.p("c1", coin, "*.csv.gz"))) + sorted(glob.glob(self.p("c1", coin, "d", "*.csv.gz")))

    def load_c1(self, coin, since_ms=0, include_deltas=True):
        rows = {}
        for path in self.c1_paths(coin):
            base = os.path.basename(path)[:-7]
            # monthly files are YYYY-MM, daily YYYY-MM-DD; skip whole files before since_ms
            try:
                if len(base) == 7:
                    end = datetime.strptime(base + "-28", "%Y-%m-%d").replace(tzinfo=timezone.utc).timestamp() * 1000 + 4 * 86400000
                else:
                    end = datetime.strptime(base, "%Y-%m-%d").replace(tzinfo=timezone.utc).timestamp() * 1000 + 86400000
                if end < since_ms:
                    continue
            except ValueError:
                pass
            for r in read_csv_gz(path):
                if r[0] >= since_ms:
                    rows[int(r[0])] = r
        if include_deltas:
            for _, d in self.deltas():
                for r in (d.get("c1", {}).get(coin) or []):
                    if r[0] >= since_ms:
                        rows[int(r[0])] = [_num(x) for x in r]
        return [rows[k] for k in sorted(rows)]

    def write_c1_bulk(self, coin, rows):
        """backfill: write rows into monthly / daily files (merging with existing)."""
        by = {}
        cur_month = ym(time.time() * 1000)
        for r in rows:
            m = ym(r[0])
            key = ("d", ymd(r[0])) if m == cur_month else ("m", m)
            by.setdefault(key, []).append(r)
        for (kind, name), rr in by.items():
            path = self.p("c1", coin, "d", name + ".csv.gz") if kind == "d" else self.p("c1", coin, name + ".csv.gz")
            old = {int(x[0]): x for x in read_csv_gz(path)}
            for r in rr:
                old[int(r[0])] = r
            write_csv_gz(path, C1_HEAD, [old[k] for k in sorted(old)])

    # ---------------- small series (csv, whole file)
    def load_series(self, coin, kind, include_deltas=True):
        rows = {}
        for r in read_csv_gz(self.p("ser", coin, kind + ".csv.gz")):
            rows[tuple(r[:2]) if kind == "liq" else int(r[0])] = r
        if include_deltas:
            for _, d in self.deltas():
                for r in (d.get("ser", {}).get(coin, {}).get(kind) or []):
                    r = [_num(x) for x in r]
                    rows[tuple(r[:2]) if kind == "liq" else int(r[0])] = r
        return [rows[k] for k in sorted(rows)]

    def write_series(self, coin, kind, rows, header):
        path = self.p("ser", coin, kind + ".csv.gz")
        old = {}
        for r in read_csv_gz(path):
            old[tuple(r[:2]) if kind == "liq" else int(r[0])] = r
        for r in rows:
            old[tuple(r[:2]) if kind == "liq" else int(r[0])] = r
        write_csv_gz(path, header, [old[k] for k in sorted(old)])

    def load_c5(self, key, include_deltas=True):
        rows = {}
        for path in sorted(glob.glob(self.p("c5", key.replace(":", "_"), "*.csv.gz"))):
            for r in read_csv_gz(path):
                rows[int(r[0])] = r
        if include_deltas:
            for _, d in self.deltas():
                for r in (d.get("c5", {}).get(key) or []):
                    rows[int(r[0])] = [_num(x) for x in r]
        return [rows[k] for k in sorted(rows)]

    def write_c5_bulk(self, key, rows):
        by = {}
        for r in rows:
            by.setdefault(ym(r[0]), []).append(r)
        for m, rr in by.items():
            path = self.p("c5", key.replace(":", "_"), m + ".csv.gz")
            old = {int(x[0]): x for x in read_csv_gz(path)}
            for r in rr:
                old[int(r[0])] = r
            write_csv_gz(path, ["T", "C"], [old[k] for k in sorted(old)])

    def load_snaps(self, coin, include_deltas=True):
        rows = {}
        for path in sorted(glob.glob(self.p("snap", coin, "*.jsonl.gz"))):
            for r in read_jsonl_gz(path):
                rows[int(r["ts"])] = r
        if include_deltas:
            for _, d in self.deltas():
                s = d.get("snap", {}).get(coin)
                if s:
                    rows[int(s["ts"])] = s
        return [rows[k] for k in sorted(rows)]

    def load_dvol(self, cur, include_deltas=True):
        rows = {int(r[0]): r for r in read_csv_gz(self.p("dvol", cur + ".csv.gz"))}
        if include_deltas:
            for _, d in self.deltas():
                for r in (d.get("dvol", {}).get(cur) or []):
                    rows[int(r[0])] = r
        return [rows[k] for k in sorted(rows)]

    def load_news(self, include_deltas=True):
        rows = {}
        for path in sorted(glob.glob(self.p("news", "*.jsonl.gz"))):
            for r in read_jsonl_gz(path):
                rows[(int(r[0]), r[1])] = r
        if include_deltas:
            for _, d in self.deltas():
                for r in (d.get("news") or []):
                    rows[(int(r[0]), r[1])] = r
        return [rows[k] for k in sorted(rows)]

    def load_preds(self, include_deltas=True):
        rows = []
        for path in sorted(glob.glob(self.p("preds", "*.jsonl.gz"))):
            rows += read_jsonl_gz(path)
        if include_deltas:
            for _, d in self.deltas():
                rows += d.get("preds") or []
        return rows

    # ---------------- compaction
    def compact(self, today):
        """fold deltas of days < today into daily / monthly / series files."""
        days = sorted({os.path.basename(os.path.dirname(p)) for p in glob.glob(self.p("delta", "*", "*.json.gz"))})
        done = []
        for day in days:
            if day >= today.replace("-", ""):
                continue
            files = sorted(glob.glob(self.p("delta", day, "*.json.gz")))
            agg = {"c1": {}, "c5": {}, "ser": {}, "snap": {}, "dvol": {}, "news": [], "preds": []}
            for path in files:
                with gzip.open(path, "rt") as f:
                    d = json.load(f)
                for coin, rows in (d.get("c1") or {}).items():
                    agg["c1"].setdefault(coin, []).extend(rows)
                for key, rows in (d.get("c5") or {}).items():
                    agg["c5"].setdefault(key, []).extend(rows)
                for coin, kinds in (d.get("ser") or {}).items():
                    for kind, rows in kinds.items():
                        agg["ser"].setdefault(coin, {}).setdefault(kind, []).extend(rows)
                for coin, s in (d.get("snap") or {}).items():
                    if s:
                        agg["snap"].setdefault(coin, []).append(s)
                for cur, rows in (d.get("dvol") or {}).items():
                    agg["dvol"].setdefault(cur, []).extend(rows)
                agg["news"].extend(d.get("news") or [])
                agg["preds"].extend(d.get("preds") or [])
            for coin, rows in agg["c1"].items():
                self.write_c1_bulk(coin, [[_num(x) for x in r] for r in rows])
            for key, rows in agg["c5"].items():
                self.write_c5_bulk(key, [[_num(x) for x in r] for r in rows])
            for coin, kinds in agg["ser"].items():
                for kind, rows in kinds.items():
                    self.write_series(coin, kind, [[_num(x) for x in r] for r in rows], SER_HEAD[kind])
            for coin, snaps in agg["snap"].items():
                by = {}
                for s in snaps:
                    by.setdefault(ym(s["ts"]), []).append(s)
                for m, ss in by.items():
                    path = self.p("snap", coin, m + ".jsonl.gz")
                    old = {int(r["ts"]): r for r in read_jsonl_gz(path)}
                    for s in ss:
                        old[int(s["ts"])] = s
                    write_jsonl_gz(path, [old[k] for k in sorted(old)])
            for cur, rows in agg["dvol"].items():
                path = self.p("dvol", cur + ".csv.gz")
                old = {int(r[0]): r for r in read_csv_gz(path)}
                for r in rows:
                    old[int(r[0])] = [_num(x) for x in r]
                write_csv_gz(path, ["T", "C"], [old[k] for k in sorted(old)])
            if agg["news"]:
                by = {}
                for r in agg["news"]:
                    by.setdefault(ym(r[0]), []).append(r)
                for m, rr in by.items():
                    path = self.p("news", m + ".jsonl.gz")
                    old = {(int(r[0]), r[1]): r for r in read_jsonl_gz(path)}
                    for r in rr:
                        old[(int(r[0]), r[1])] = r
                    write_jsonl_gz(path, [old[k] for k in sorted(old)])
            if agg["preds"]:
                by = {}
                for r in agg["preds"]:
                    by.setdefault(ym(r["t"]), []).append(r)
                for m, rr in by.items():
                    path = self.p("preds", m + ".jsonl.gz")
                    write_jsonl_gz(path, read_jsonl_gz(path) + rr)
            self._dcache = None
            for path in files:
                os.remove(path)
            try:
                os.rmdir(self.p("delta", day))
            except OSError:
                pass
            done.append(day)
        # month roll-up of daily candle files
        cur_month = today[:7]
        for path in glob.glob(self.p("c1", "*", "d", "*.csv.gz")):
            name = os.path.basename(path)[:-7]
            if name[:7] < cur_month:
                coin = path.split(os.sep)[-3]
                rows = read_csv_gz(path)
                mpath = self.p("c1", coin, name[:7] + ".csv.gz")
                old = {int(x[0]): x for x in read_csv_gz(mpath)}
                for r in rows:
                    old[int(r[0])] = r
                write_csv_gz(mpath, C1_HEAD, [old[k] for k in sorted(old)])
                os.remove(path)
        return done

    def prune(self, keep_days, now_ms):
        """drop snapshot / news files older than keep_days (candles are kept)."""
        cut = ym(now_ms - keep_days * 86400000)
        for pat in ("snap/*/*.jsonl.gz", "news/*.jsonl.gz"):
            for path in glob.glob(self.p(pat)):
                if os.path.basename(path)[:7] < cut:
                    os.remove(path)


SER_HEAD = {"fund": ["T", "rate"], "oi": ["T", "oi"], "ls_acct": ["T", "ratio"], "ls_top": ["T", "ratio"],
            "taker": ["T", "buy", "sell"], "liq": ["T", "side", "usd"]}
