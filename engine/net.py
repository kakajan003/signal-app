"""HTTP helper: timeouts, retries with backoff, per-host pacing, health log.
Standard library only (runs on a bare GitHub runner)."""
import gzip
import json
import threading
import time
import urllib.error
import urllib.parse
import urllib.request

UA = "Mozilla/5.0 (X11; Linux x86_64) KakacanSignal/1.0 (+github actions; personal research)"
_lock = threading.Lock()
_last_call = {}
MIN_GAP = {"okx:rubik": 0.45, "okx:liq": 0.1, "api.kraken.com": 1.05, "www.okx.com": 0.11, "aws.okx.com": 0.11, "my.okx.com": 0.11,
           "app.okx.com": 0.11, "api.exchange.coinbase.com": 0.12, "api-pub.bitfinex.com": 2.1,
           "api.hyperliquid.xyz": 0.06, "api.gateio.ws": 0.06, "www.deribit.com": 0.1,
           "api.kucoin.com": 0.12, "api.mexc.com": 0.06}
HEALTH = {}   # key -> dict(ok, fail, last_error, last_ok, ms)


class HttpError(Exception):
    def __init__(self, status, msg=""):
        super().__init__(f"HTTP {status} {msg}".strip())
        self.status = status


def _pace(host, key=None):
    for k in ([key] if key in MIN_GAP else []) + [host]:
        gap = MIN_GAP.get(k, 0.05)
        with _lock:
            now = time.time()
            wait = _last_call.get(k, 0) + gap - now
            _last_call[k] = max(now, _last_call.get(k, 0) + gap)
        if wait > 0:
            time.sleep(wait)


def _record(key, ok, err=None, ms=None):
    with _lock:
        h = HEALTH.setdefault(key, {"ok": 0, "fail": 0, "last_error": None, "last_ok": None, "ms": None})
        if ok:
            h["ok"] += 1
            h["last_ok"] = int(time.time())
            h["ms"] = ms
        else:
            h["fail"] += 1
            h["last_error"] = str(err)[:200]


def fetch(url, key=None, method="GET", body=None, timeout=15, retries=2, raw=False):
    """GET/POST url, return parsed JSON (or text if raw). Raises on final failure.
    4xx (except 429) are not retried: they mean blocked / wrong symbol."""
    host = urllib.parse.urlparse(url).netloc
    key = key or host
    data = None
    headers = {"User-Agent": UA, "Accept": "application/json, text/plain, */*", "Accept-Encoding": "gzip"}
    if body is not None:
        data = json.dumps(body).encode()
        headers["Content-Type"] = "application/json"
    err = None
    for attempt in range(retries + 1):
        _pace(host, key)
        t0 = time.time()
        try:
            req = urllib.request.Request(url, data=data, headers=headers, method=method)
            with urllib.request.urlopen(req, timeout=timeout) as r:
                b = r.read()
                if r.headers.get("Content-Encoding") == "gzip":
                    b = gzip.decompress(b)
            ms = int((time.time() - t0) * 1000)
            txt = b.decode("utf-8", "replace")
            out = txt if raw else json.loads(txt)
            _record(key, True, ms=ms)
            return out
        except urllib.error.HTTPError as e:
            err = HttpError(e.code, e.reason)
            if e.code != 429 and 400 <= e.code < 500:
                break
        except Exception as e:  # timeout, DNS, reset, bad JSON
            err = e
        time.sleep(min(8, 0.8 * (2 ** attempt)))
    _record(key, False, err=err)
    raise err


def health_snapshot():
    with _lock:
        return json.loads(json.dumps(HEALTH))
